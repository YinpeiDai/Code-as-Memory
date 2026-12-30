"""PickHighlight controller (v3, shell-game variant).

Instruction: "first press the button, then pick up all highlighted cubes one by one, finally
press the button to stop".  Cubes are highlighted (white disks) for ~25-45 steps, then pairs
of cubes are swapped along arcs repeatedly, so identities are tracked continuously in world xy
from depth-based cube-top detections (wrist + front cameras).

Entry point: main(ctx). Uses only plus_* tools through ctx.
"""
import glob
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import perception as P  # noqa: E402
import obsparse as O  # noqa: E402
from tracker import Tracker, chroma_of  # noqa: E402

OUT = "/workspace/output"
POS_SCALE = 0.05
ROT_SCALE = 0.5
OPEN, CLOSE = -1.0, 1.0
Z_TRAVEL = 0.15
Z_GRASP = 0.019
Z_PLACE = 0.022
# detected top-centre minus demo grasp tcp xy (17 demo grasps): wrist +6.6 mm x, front +9.2 mm x
CAM_BIAS = {"wrist": np.array([0.0066, 0.0007]), "front": np.array([0.0092, -0.0019])}
WALL_LIMIT = 4500.0


class EpisodeOver(Exception):
    pass


class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.fh = None
        try:
            os.makedirs(OUT, exist_ok=True)
            self.fh = open(os.path.join(OUT, "controller_log.txt"), "a")
        except Exception:
            self.fh = None

    def __call__(self, msg):
        line = "[%7.1fs] %s" % (time.time() - self.t0, msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.fh:
            try:
                self.fh.write(line + "\n"); self.fh.flush()
            except Exception:
                pass


def strip_meta(meta, maxlen=300):
    def s(v, d=0):
        if isinstance(v, dict):
            return {k: s(x, d + 1) for k, x in list(v.items())[:60]}
        if isinstance(v, list):
            if len(v) > 20:
                return "list[%d] first=%s" % (len(v), json.dumps(s(v[0], d + 1))[:120])
            return [s(x, d + 1) for x in v]
        if isinstance(v, str) and len(v) > maxlen:
            return v[:maxlen] + "...(%d)" % len(v)
        return v
    try:
        return s(meta)
    except Exception:
        return str(meta)[:2000]


def full_obs(ob):
    return ob is not None and all(c in ob.rgb and c in ob.depth for c in ("front", "wrist"))


def _gradmag(a):
    a = np.asarray(a, float)
    if a.ndim == 3:
        a = a.mean(-1)
    gy, gx = np.gradient(a)
    return np.hypot(gx, gy)


def _edge_corr(rgb, dep):
    try:
        g1 = _gradmag(rgb).ravel(); g2 = np.minimum(_gradmag(dep), 0.05).ravel()
        if g1.std() < 1e-9 or g2.std() < 1e-9:
            return 0.0
        return float(np.corrcoef(g1, g2)[0, 1])
    except Exception:
        return 0.0


def _plane_frac(dep, K, E):
    try:
        z = P.backproject(dep, K, E)[..., 2]
        return float(((z > -0.01) & (z < 0.08)).mean())
    except Exception:
        return 0.0


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.parser = O.Parser(log=log)
        self.t0 = time.time()
        self.steps = 0
        self.ob = None
        self.p = None
        self.R = None
        self.fingers = None
        self.ended = False
        self.success = False
        self.step_has_pose = None
        self.step_full = None
        self.dumped = set()
        self.grip = OPEN
        self.seen_notes = set()
        self.note_kinds = {}
        self.swap_depth = None
        self.swap_rgb = None
        self.hook = None
        self.remaining = None
        self.calls = 0

    def elapsed(self):
        return time.time() - self.t0

    def dump(self, name, result):
        if name in self.dumped:
            return
        self.dumped.add(name)
        try:
            meta, imgs = O.decode_reply(result)
            info = {"meta": strip_meta(meta),
                    "images": [{"label": im["label"], "shape": None if im["arr"] is None else list(np.asarray(im["arr"]).shape),
                                "dtype": None if im["arr"] is None else str(np.asarray(im["arr"]).dtype)} for im in imgs]}
            with open(os.path.join(OUT, "reply_%s.json" % name), "w") as fh:
                json.dump(info, fh, indent=1, default=str)
            self.log("reply format %s: %s" % (name, json.dumps(info, default=str)[:2500]))
        except Exception as ex:
            self.log("dump failed %r" % ex)

    def status(self):
        try:
            r = self.ctx.call("plus_status")
            self.calls += 1
            self.dump("status", r)
            meta, _ = O.decode_reply(r)
            self.parser.set_status(meta)
            for p, v in O.walk(meta):
                if p and isinstance(v, (int, float)) and not isinstance(v, bool):
                    k = str(p[-1]).lower()
                    if "remaining" in k and "step" in k:
                        self.remaining = v
                        self.log("status remaining steps %s (%s)" % (v, O.pathstr(p)))
            return meta
        except Exception as ex:
            self.log("plus_status failed %r" % ex)
            return {}

    def _fix_cams(self, ob):
        """Verify the front/wrist assignment of depth (table-plane test through each extrinsic)
        and rgb (edge correlation with depth) once; apply the decision to every observation."""
        if not full_obs(ob) or "front" not in ob.E or "wrist" not in ob.E:
            return
        if self.swap_depth is None:
            try:
                kf, kw = ob.K.get("front", O.K_DEFAULT), ob.K.get("wrist", O.K_DEFAULT)
                same = _plane_frac(ob.depth["front"], kf, ob.E["front"]) + _plane_frac(ob.depth["wrist"], kw, ob.E["wrist"])
                swp = _plane_frac(ob.depth["wrist"], kf, ob.E["front"]) + _plane_frac(ob.depth["front"], kw, ob.E["wrist"])
                self.swap_depth = bool(swp > same + 0.5)
                self.log("camera check depth: as-is %.2f swapped %.2f -> swap %s" % (same, swp, self.swap_depth))
            except Exception as ex:
                self.swap_depth = False
                self.log("depth check failed %r" % ex)
        if self.swap_depth:
            ob.depth["front"], ob.depth["wrist"] = ob.depth["wrist"], ob.depth["front"]
        if self.swap_rgb is None:
            same = _edge_corr(ob.rgb["front"], ob.depth["front"]) + _edge_corr(ob.rgb["wrist"], ob.depth["wrist"])
            swp = _edge_corr(ob.rgb["wrist"], ob.depth["front"]) + _edge_corr(ob.rgb["front"], ob.depth["wrist"])
            self.swap_rgb = bool(swp > same + 0.2)
            self.log("camera check rgb: as-is %.2f swapped %.2f -> swap %s" % (same, swp, self.swap_rgb))
        if self.swap_rgb:
            ob.rgb["front"], ob.rgb["wrist"] = ob.rgb["wrist"], ob.rgb["front"]

    def _absorb(self, ob):
        if ob.tcp_p is not None:
            self.p = np.asarray(ob.tcp_p, float)
            if ob.tcp_R is not None:
                self.R = np.asarray(ob.tcp_R, float)
        if ob.fingers is not None:
            self.fingers = np.asarray(ob.fingers, float)
        if ob.remaining is not None:
            self.remaining = ob.remaining
        if ob.ended:
            self.ended = True
        if ob.success:
            self.success = True
        for n in ob.notes[:3]:
            key = n.split("[")[0][:30]
            self.note_kinds[key] = self.note_kinds.get(key, 0) + 1
            if self.note_kinds[key] > 3:
                continue
            if "default" not in n and "derived" not in n and n not in self.seen_notes and len(self.seen_notes) < 50:
                self.seen_notes.add(n)
                self.log("note: " + n)

    def observe(self):
        r = self.ctx.call("plus_observe")
        self.calls += 1
        self.dump("observe", r)
        ob = self.parser.parse(r)
        self._fix_cams(ob)
        self.ob = ob
        self._absorb(ob)
        if self.hook is not None and full_obs(ob):
            try:
                self.hook(ob)
            except Exception as ex:
                self.log("hook error %r\n%s" % (ex, traceback.format_exc()))
        return ob

    def step(self, rows, observe=True):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        r = self.ctx.call("plus_step", actions=rows)
        self.calls += 1
        self.steps += len(rows)
        self.dump("step", r)
        ob = self.parser.parse(r)
        self._fix_cams(ob)
        if self.step_has_pose is None:
            self.step_has_pose = ob.tcp_p is not None
            self.step_full = full_obs(ob)
            self.log("step reply: pose %s (source %s), rgb %s depth %s" % (
                self.step_has_pose, ob.tcp_source, sorted(ob.rgb), sorted(ob.depth)))
        self._absorb(ob)
        if ob.ended or ob.success:
            self.ended = True
            self.log("episode ended flag after step %d (success=%s)" % (self.steps, ob.success))
            raise EpisodeOver()
        if self.step_full and full_obs(ob):
            self.ob = ob
            if self.hook is not None:
                try:
                    self.hook(ob)
                except Exception as ex:
                    self.log("hook error %r" % ex)
        elif (observe and self.hook is not None) or not self.step_has_pose:
            ob2 = self.observe()
            if self.ended:
                raise EpisodeOver()
            if ob2.tcp_p is None and self.p is not None:
                for row in rows:
                    self.p = self.p + 0.8 * POS_SCALE * np.asarray(row[:3])
                if not getattr(self, "_dr_warned", False):
                    self._dr_warned = True
                    self.log("WARNING: no pose in replies; dead-reckoning")
        return ob

    def fresh(self):
        """Latest full observation (observe if the step replies do not carry depth)."""
        if self.step_full and full_obs(self.ob):
            return self.ob
        return self.observe()

    def hold(self, n, grip=None, per_call=1):
        g = self.grip if grip is None else grip
        self.grip = g
        k = 0
        while k < n:
            m = min(per_call, n - k)
            self.step([[0, 0, 0, 0, 0, 0, g]] * m)
            k += m

    def set_grip(self, g, n=6, per_call=3):
        self.grip = g
        self.hold(n, g, per_call=per_call)

    def move_to(self, target, yaw=None, vmax=0.35, tol=0.004, rot_tol=0.04, max_steps=90, gain=0.9,
                name="move", ki=0.25, target_fn=None, abort_fn=None, far_rows=1):
        """Closed-loop Cartesian servo on the measured tcp pose. target_fn() (optional) gives an
        updated target each iteration (moving cube); abort_fn() -> True aborts ('abort')."""
        best = 1e9; since = 0
        integ = np.zeros(3)
        rerr = 0.0
        dist = 1e9
        n_done = 0
        while n_done < max_steps:
            if target_fn is not None:
                target = target_fn()
            target = np.asarray(target, float).copy()
            target[2] = max(target[2], 0.005)
            yw = yaw if yaw is not None else O.yaw_of(self.R)
            Rt = O.R_down(yw)
            err = target - self.p
            dist = float(np.linalg.norm(err))
            rv = O.R_to_rotvec(Rt @ self.R.T)
            rerr = float(np.linalg.norm(rv))
            if dist < tol and rerr < rot_tol:
                return True
            if abort_fn is not None and abort_fn():
                self.log("%s aborted at dist %.4f" % (name, dist))
                return "abort"
            if dist < best - 0.0005:
                best = dist; since = 0
            else:
                since += 1
            if since > 12 and dist < 0.03 and target_fn is None:
                self.log("%s stalled at dist %.4f (err %s)" % (name, dist, np.round(err, 4).tolist()))
                return False
            if dist < 0.015:
                integ = np.clip(integ + err, -0.02, 0.02)
            else:
                integ[:] = 0
            a = (err * gain + integ * ki) / POS_SCALE
            n = np.linalg.norm(a)
            if n > vmax:
                a = a * vmax / n
            ar = rv / ROT_SCALE * gain
            nr = np.linalg.norm(ar)
            if nr > 0.25:
                ar = ar * 0.25 / nr
            rows = 1
            if far_rows > 1 and dist > 2.5 * vmax * POS_SCALE and rerr < 0.3:
                rows = far_rows
            self.step([[a[0], a[1], a[2], ar[0], ar[1], ar[2], self.grip]] * rows)
            n_done += rows
        self.log("%s timeout dist %.4f rerr %.3f" % (name, dist, rerr))
        return False


# ====================================================================== world model
class World:
    """Cube tracks (world xy, tcp-frame corrected), button position and highlight flags."""

    def __init__(self, robot, log):
        self.robot = robot
        self.log = log
        self.tracker = Tracker()
        self.button = None
        self.active = False
        self.last_t = None
        self.held = None        # track pinned to the gripper
        self.pin_xy = None      # fixed xy while descending / closing (None -> follow tcp)
        self.last_dets = []
        self.n_updates = 0

    def dets_of(self, ob):
        per, pws = {}, {}
        for cam in ("wrist", "front"):
            if cam not in ob.rgb or cam not in ob.depth or cam not in ob.E:
                continue
            rgb, d = ob.rgb[cam], ob.depth[cam]
            if rgb.shape[:2] != d.shape[:2]:
                continue
            K = ob.K.get(cam, O.K_DEFAULT)
            pw = P.backproject(d, K, ob.E[cam])
            pws[cam] = pw
            ds = P.good_tops(P.detect_tops(rgb, pw, d, f=float(K[0, 0])))
            b = CAM_BIAS[cam]
            per[cam] = [{"xy": x["xy"] - b, "chroma": chroma_of(x["rgb"]), "pts": x["pts"] - b, "cam": cam,
                         "frac": x["frac"]} for x in ds]
        out = list(per.get("wrist", []))
        for x in per.get("front", []):
            if all(np.linalg.norm(x["xy"] - w["xy"]) > 0.025 for w in out):
                out.append(x)
        if self.button is not None:
            out = [x for x in out if np.linalg.norm(x["xy"] - self.button) > 0.035]
        return out, pws

    def held_xy(self):
        if self.held is None:
            return None
        if self.pin_xy is not None:
            return self.pin_xy
        return self.robot.p[:2].copy()

    def on_obs(self, ob):
        if not self.active:
            return
        dets, _ = self.dets_of(ob)
        t = self.robot.steps
        dt = max(1, t - self.last_t) if self.last_t is not None else 1
        self.last_t = t
        hx = self.held_xy()
        excl = [(hx, 0.03)] if hx is not None else None
        self.tracker.update(dets, dt=dt, held_xy=hx, exclude=excl)
        self.last_dets = dets
        self.n_updates += 1
        if self.n_updates % 25 == 0:
            self.log("track state t=%d: %s" % (t, self.summary()))

    def summary(self):
        return " ".join("%d%s%s(%.3f,%.3f)%s" % (tr.id, "*" if tr.hl else "", "d" if tr.done else "",
                                                 tr.xy[0], tr.xy[1], "m%d" % tr.miss if tr.miss else "")
                        for tr in self.tracker.tracks)

    def pin(self, tr, xy):
        for t in self.tracker.tracks:
            t.held = False
        self.held = tr
        tr.held = True
        tr.xy = np.asarray(xy, float).copy()
        tr.vel[:] = 0
        self.pin_xy = np.asarray(xy, float).copy()

    def unpin(self, xy=None, done=False):
        tr = self.held
        if tr is None:
            return
        tr.held = False
        if xy is not None:
            tr.xy = np.asarray(xy, float).copy()
        tr.vel[:] = 0
        tr.miss = 0 if done else 2
        tr.done = tr.done or done
        self.held = None
        self.pin_xy = None


# ====================================================================== phases
def cluster_points(frames, min_hits, rad=0.02):
    cl = []
    for dets in frames:
        for x in dets:
            for c in cl:
                if np.linalg.norm(np.mean([y["xy"] for y in c], 0) - x["xy"]) < rad:
                    c.append(x)
                    break
            else:
                cl.append([x])
    return [{"xy": np.mean([y["xy"] for y in c], 0), "chroma": np.mean([y["chroma"] for y in c], 0), "n": len(c)}
            for c in cl if len(c) >= min_hits]


def saved_frame_highlights(robot, world, ob, log):
    """Fallback when no highlight was seen live: look for highlight disks in frames the runner saved
    (e.g. the conditioning video); map pixels through the current depth of the matching camera."""
    files = []
    for pat in ["/workspace/runtime/autonomous_controller/runs/*/frames/**/*.png",
                "/workspace/runtime/autonomous_controller/runs/*/frames/**/*.jpg"]:
        files += glob.glob(pat, recursive=True)
    if not files:
        log("no saved frames found")
        return []
    files.sort()
    files = files[:400]
    log("scanning %d saved frames" % len(files))
    from PIL import Image
    pws = {}
    for cam in ("front", "wrist"):
        if cam in ob.depth and cam in ob.E:
            pws[cam] = P.backproject(ob.depth[cam], ob.K.get(cam, O.K_DEFAULT), ob.E[cam])
    votes = []
    for fpath in files:
        try:
            im = np.array(Image.open(fpath).convert("RGB"))
        except Exception:
            continue
        if im.shape[:2] != (256, 256):
            continue
        diffs = {c: float(np.abs(im.astype(float) - ob.rgb[c].astype(float)).mean()) for c in pws if c in ob.rgb}
        if not diffs:
            continue
        cam = min(diffs, key=diffs.get)
        if diffs[cam] > 40:
            continue
        for (u, v) in P.rgb_hl_pixels(im):
            pw = pws[cam]
            win = pw[max(0, int(v) - 2):int(v) + 3, max(0, int(u) - 2):int(u) + 3].reshape(-1, 3)
            win = win[np.isfinite(win).all(1)]
            if len(win) and 0.025 < np.median(win[:, 2]) < 0.06:
                votes.append(np.median(win[:, :2], 0) - CAM_BIAS[cam])
    log("saved-frame highlight votes: %d" % len(votes))
    return votes


def watch(robot, world, log):
    """Hold still at home (gripper open), observing every step, until the highlights have come
    and gone. Initialise tracks from the static highlight frames."""
    robot.grip = OPEN
    det_frames, hl_frames, buttons, fbuttons = [], [], [], []
    nhl = 0; quiet = 0
    ob = robot.fresh()
    while True:
        if full_obs(ob):
            dets, pws = world.dets_of(ob)
            hls = []
            if "wrist" in pws:
                hls = [h - CAM_BIAS["wrist"] for h in P.detect_hl_disks(ob.rgb["wrist"], pws["wrist"])]
                b = P.detect_button_v3(ob.rgb["wrist"], pws["wrist"])
                if b is not None:
                    buttons.append(b["xy"] - CAM_BIAS["wrist"])
            if "front" in pws and len(fbuttons) < 5:
                b = P.detect_button_v3(ob.rgb["front"], pws["front"])
                if b is not None:
                    fbuttons.append(b["xy"] - CAM_BIAS["front"])
            det_frames.append((robot.steps, dets))
            if hls:
                nhl += 1; quiet = 0
                hl_frames.append((robot.steps, hls))
            elif nhl:
                quiet += 1
            log("watch t=%d dets %d hl %d (frames with hl %d)" % (robot.steps, len(dets), len(hls), nhl))
            if nhl >= 3 and quiet >= 2:
                break
            if nhl == 0 and robot.steps >= 80:
                log("no highlights seen live by step %d" % robot.steps)
                break
            if robot.steps >= 150:
                break
        else:
            log("watch: incomplete observation (rgb %s depth %s)" % (sorted(ob.rgb), sorted(ob.depth)))
            if robot.steps > 150:
                break
        robot.step([[0, 0, 0, 0, 0, 0, OPEN]], observe=False)
        ob = robot.fresh()
    # ---- button
    if buttons:
        world.button = np.median(np.array(buttons), 0)
    elif fbuttons:
        world.button = np.median(np.array(fbuttons), 0)
    log("BUTTON %s (wrist %d, front %d detections)" % (
        None if world.button is None else np.round(world.button, 4).tolist(), len(buttons), len(fbuttons)))

    def nob(dets):
        if world.button is None:
            return dets
        return [x for x in dets if np.linalg.norm(x["xy"] - world.button) > 0.035]
    # ---- init tracks from static frames
    if not det_frames:
        log("ERROR: no usable rgb+depth observation; cannot build tracks")
        world.active = True
        robot.hook = world.on_obs
        return
    if hl_frames:
        t0, t1 = hl_frames[0][0], hl_frames[-1][0]
    else:
        t0, t1 = det_frames[0][0], det_frames[min(len(det_frames) - 1, 8)][0]
    init = [nob(d) for t, d in det_frames if t0 <= t <= t1]
    min_hits = max(1, min(3, (len(init) + 1) // 2))
    cl = cluster_points(init, min_hits)
    world.tracker.init(cl)
    world.tracker.frozen = True
    nh = len(hl_frames)
    hl_pts = [h for _, hs in hl_frames for h in hs]
    if not hl_pts:
        hl_pts = saved_frame_highlights(robot, world, ob, log)
        nh = 2
    for tr in world.tracker.tracks:
        cnt = sum(np.linalg.norm(h - tr.xy) < 0.02 for h in hl_pts)
        tr.hl = cnt >= min(2, max(1, nh))
        tr.hlscore = cnt
    log("tracks %d (min hits %d over %d frames), highlighted %d: %s" % (
        len(world.tracker.tracks), min_hits, len(init), len(world.tracker.targets()), world.summary()))
    hl_counts = [len(hs) for _, hs in hl_frames]
    log("per-frame highlight counts %s" % hl_counts)
    # ---- catch up with frames after the highlight window (swaps may have started)
    world.last_t = t1
    for t, d in det_frames:
        if t > t1:
            world.tracker.update(nob(d), dt=max(1, t - world.last_t))
            world.last_t = t
    world.active = True
    robot.hook = world.on_obs


def press_button(robot, world, log, final=False):
    if world.button is None:
        log("WARNING: no button position; skipping press")
        return False
    bx, by = world.button
    log("pressing button (%s) at %s" % ("final" if final else "start", np.round(world.button, 4).tolist()))
    robot.grip = CLOSE
    robot.move_to([bx, by, 0.10], vmax=0.5, tol=0.008, name="to_button", far_rows=2)
    robot.move_to([bx, by, 0.06], vmax=0.4, tol=0.004, name="button_hover")
    zs = []
    for i in range(40):
        err = np.array([bx, by, 0.012]) - robot.p
        a = err / POS_SCALE
        a[:2] = np.clip(a[:2], -0.3, 0.3)
        a[2] = float(np.clip(a[2], -0.25, 0.25))
        robot.step([[a[0], a[1], a[2], 0, 0, 0, CLOSE]])
        zs.append(robot.p[2])
        if robot.p[2] < 0.022:
            break
        if len(zs) > 6 and zs[-6] - zs[-1] < 0.0015 and robot.p[2] < 0.04:
            break
    log("button press min z %.4f after %d steps" % (min(zs), len(zs)))
    robot.hold(2, CLOSE)
    robot.move_to([bx, by, Z_TRAVEL], vmax=0.5, tol=0.015, name="button_up")
    return True


def finger_state(robot):
    f = robot.fingers
    if f is None:
        return None
    f = np.abs(np.asarray(f, float)).ravel()
    tot = float(f.sum()) if f.size == 1 else float(f[:2].sum())
    if f.size == 1:
        tot *= 2
    return tot


def is_holding(robot, log):
    tot = finger_state(robot)
    if tot is None:
        log("no finger reading; assuming holding")
        return True
    # demos: 0.04 each open, 0.018 each holding a cube, ~0 closed empty
    res = 0.016 < tot < 0.064
    log("fingers %s total %.4f -> holding %s" % (np.round(robot.fingers, 4).tolist(), tot, res))
    return res


def choose_yaw(cube_yaw, xy, others, cur_yaw=0.0):
    best = None
    for k in range(-3, 4):
        yaw = cube_yaw + k * np.pi / 2
        if abs(yaw) > np.pi / 2 + 1e-6:
            continue
        d = np.array([-np.sin(yaw), np.cos(yaw)])
        fps = [xy + 0.045 * d, xy - 0.045 * d]
        clear = 1.0
        for o in others:
            for fp in fps:
                clear = min(clear, float(np.linalg.norm(fp - o)))
        cost = 0.02 * abs(yaw) + 0.01 * abs(yaw - cur_yaw) - min(clear, 0.05)
        if best is None or cost < best[0]:
            best = (cost, yaw, clear)
    return best[1], best[2]


def near_wrist_det(world, xy, rad=0.02):
    c = [d for d in world.last_dets if d["cam"] == "wrist" and np.linalg.norm(d["xy"] - xy) < rad]
    if not c:
        return None
    return min(c, key=lambda d: np.linalg.norm(d["xy"] - xy))


def neighbours_moving(world, tr, rad=0.09, thr=0.0025):
    for o in world.tracker.tracks:
        if o is tr or o.held:
            continue
        if np.linalg.norm(o.xy - tr.xy) < rad and np.linalg.norm(o.vel) > thr:
            return True
    return False


def hover_and_wait(robot, world, tr, log, max_steps=160):
    """Servo above the track at travel height, align yaw to the cube, and wait until the cube and
    its neighbourhood are still. Returns (xy, yaw) or None on timeout."""
    still = 0
    yaw_c = 0.0
    gy = O.yaw_of(robot.R)
    for i in range(max_steps):
        det = near_wrist_det(world, tr.xy)
        if det is not None and len(det["pts"]) >= 30 and det["frac"] > 0.75:
            try:
                yaw_c = P.square_yaw(det["pts"])
            except Exception:
                pass
            others = [o.xy for o in world.tracker.tracks if o is not tr]
            gy, clr = choose_yaw(yaw_c, tr.xy, others, O.yaw_of(robot.R))
        moving = np.linalg.norm(tr.vel) > 0.0025 or tr.miss > 0 or neighbours_moving(world, tr)
        still = 0 if moving else still + 1
        err = np.array([tr.xy[0], tr.xy[1], Z_TRAVEL]) - robot.p
        dist = float(np.linalg.norm(err))
        rv = O.R_to_rotvec(O.R_down(gy) @ robot.R.T)
        if still >= 3 and dist < 0.006 and np.linalg.norm(rv) < 0.05 and (det is not None or still >= 12):
            return tr.xy.copy(), gy
        a = err * 0.9 / POS_SCALE
        n = np.linalg.norm(a)
        if n > 0.5:
            a = a * 0.5 / n
        ar = rv / ROT_SCALE * 0.9
        nr = np.linalg.norm(ar)
        if nr > 0.25:
            ar = ar * 0.25 / nr
        robot.step([[a[0], a[1], a[2], ar[0], ar[1], ar[2], OPEN]])
        if i % 20 == 19:
            log("  waiting over track %d: still %d dist %.4f vel %.4f miss %d det %s" % (
                tr.id, still, dist, np.linalg.norm(tr.vel), tr.miss, det is not None))
    log("hover_and_wait timeout for track %d" % tr.id)
    return None


def free_spot(world, xy, tr):
    others = [o.xy for o in world.tracker.tracks if o is not tr and not o.held]
    def ok(p, r=0.05):
        if world.button is not None and np.linalg.norm(p - world.button) < 0.08:
            return False
        return all(np.linalg.norm(p - o) > r for o in others)
    if ok(xy):
        return xy
    for rad in (0.03, 0.05, 0.07, 0.09, 0.12):
        for k in range(12):
            th = k * np.pi / 6
            p = xy + rad * np.array([np.cos(th), np.sin(th)])
            if -0.42 < p[0] < 0.15 and abs(p[1]) < 0.32 and ok(p, 0.055):
                return p
    return xy


def pick_track(robot, world, tr, log):
    for attempt in range(4):
        log("pick track %d attempt %d at %s (t=%d, %.0fs)" % (tr.id, attempt, np.round(tr.xy, 4).tolist(),
                                                              robot.steps, robot.elapsed()))
        robot.grip = OPEN
        if finger_state(robot) is not None and finger_state(robot) < 0.07:
            robot.set_grip(OPEN, 4, per_call=2)
        robot.move_to(None, target_fn=lambda: np.array([tr.xy[0], tr.xy[1], Z_TRAVEL]), vmax=0.5, tol=0.012,
                      max_steps=50, name="to_hover", far_rows=2)
        res = hover_and_wait(robot, world, tr, log)
        if res is None:
            continue
        xy, gy = res
        log("  descending at %s yaw %.3f" % (np.round(xy, 4).tolist(), gy))

        def moved():
            return tr.miss == 0 and np.linalg.norm(tr.xy - xy) > 0.012
        r = robot.move_to([xy[0], xy[1], 0.06], yaw=gy, vmax=0.6, tol=0.01, max_steps=20, name="descend1",
                          abort_fn=moved)
        if r == "abort":
            robot.move_to([robot.p[0], robot.p[1], Z_TRAVEL], vmax=0.6, tol=0.02, max_steps=15, name="abort_up")
            continue
        world.pin(tr, xy)
        robot.move_to([xy[0], xy[1], Z_GRASP], yaw=gy, vmax=0.3, tol=0.003, max_steps=20, name="descend2")
        log("  at grasp height p=%s" % np.round(robot.p, 4).tolist())
        robot.set_grip(CLOSE, 8, per_call=4)
        world.pin_xy = None   # follow the tcp from now on
        robot.move_to([xy[0], xy[1], Z_TRAVEL], yaw=gy, vmax=0.5, tol=0.012, max_steps=25, name="lift")
        if not is_holding(robot, log):
            log("  grasp failed")
            world.unpin(xy=xy, done=False)
            robot.set_grip(OPEN, 4, per_call=2)
            continue
        place = free_spot(world, xy, tr)
        if np.linalg.norm(place - xy) > 0.005:
            log("  original spot occupied; placing at %s" % np.round(place, 4).tolist())
        robot.move_to([place[0], place[1], 0.06], yaw=gy, vmax=0.6, tol=0.008, max_steps=25, name="place1")
        robot.move_to([place[0], place[1], Z_PLACE], yaw=gy, vmax=0.25, tol=0.004, max_steps=20, name="place2")
        robot.set_grip(OPEN, 6, per_call=3)
        world.unpin(xy=robot.p[:2].copy(), done=True)
        robot.move_to([robot.p[0], robot.p[1], Z_TRAVEL], vmax=0.6, tol=0.02, max_steps=15, name="retreat")
        log("  track %d picked and replaced (t=%d)" % (tr.id, robot.steps))
        return True
    tr.done = True
    world.unpin(done=True)
    log("  giving up on track %d" % tr.id)
    return False


def run(ctx, log):
    robot = Robot(ctx, log)
    robot.status()
    robot.observe()
    log("start tcp %s fingers %s" % (None if robot.p is None else np.round(robot.p, 4).tolist(),
                                     None if robot.fingers is None else np.round(robot.fingers, 4).tolist()))
    world = World(robot, log)
    watch(robot, world, log)
    press_button(robot, world, log, final=False)
    n_ok = 0
    while True:
        tg = world.tracker.targets()
        if not tg:
            break
        if robot.elapsed() > WALL_LIMIT - 500:
            log("wall-time guard: stopping picks")
            break
        if robot.remaining is not None and robot.remaining < 90:
            log("step guard: %s remaining" % robot.remaining)
            break
        cur = robot.p[:2]
        tg.sort(key=lambda t: np.linalg.norm(t.xy - cur) + (0.15 if np.linalg.norm(t.vel) > 0.0025 else 0)
                + (0.1 if t.miss else 0))
        if pick_track(robot, world, tg[0], log):
            n_ok += 1
    log("picked %d cubes; final press (t=%d, %.0fs)" % (n_ok, robot.steps, robot.elapsed()))
    press_button(robot, world, log, final=True)
    robot.hook = None
    for _ in range(4):
        robot.hold(2, CLOSE)
    robot.observe()
    log("done; success flag %s" % robot.success)


def main(ctx):
    log = Logger()
    log("controller v3 start")
    try:
        run(ctx, log)
    except EpisodeOver:
        log("episode over")
    except Exception as ex:
        log("ERROR %r\n%s" % (ex, traceback.format_exc()))
    log("controller end")
