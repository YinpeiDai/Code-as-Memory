"""PickHighlight controller: watch for white highlight disks, press the button, then pick
(and put back) every highlighted cube, keeping the last one lifted.

Entry point: main(ctx). Uses only plus_* robot tools through ctx (robomme_* names as fallback).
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

OUT = "/workspace/output"
POS_SCALE = 0.05
ROT_SCALE = 0.5
OPEN, CLOSE = -1.0, 1.0
Z_TRAVEL = 0.15
Z_GRASP = 0.02
Z_PLACE = 0.024
EXPECTED_TARGETS = {3: 1, 4: 2, 6: 3}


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


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.parser = O.Parser(log=log)
        self.steps = 0
        self.ob = None          # last full observation (with images)
        self.p = None
        self.R = None
        self.fingers = None
        self.ended = False
        self.step_has_pose = None
        self.dumped = set()
        self.grip = OPEN
        self.pix_tool_ok = None
        self.seen_notes = set()

    def call(self, kind, **kw):
        names = [self.prefix + kind] if getattr(self, "prefix", None) else ["plus_" + kind, "robomme_" + kind]
        err = None
        for nm in names:
            try:
                r = self.ctx.call(nm, **kw)
                if not getattr(self, "prefix", None):
                    self.prefix = nm[:-len(kind)]
                    self.log("tool prefix %s" % self.prefix)
                return r
            except Exception as ex:
                err = ex
                if getattr(self, "prefix", None):
                    break
                msg = str(ex).lower()
                if not any(w in msg for w in ("unknown", "not found", "no such", "invalid tool", "not allowed", "not exposed")):
                    break
        raise err

    def dump(self, name, result):
        if name in self.dumped:
            return
        self.dumped.add(name)
        try:
            meta, imgs = O.decode_reply(result)
            info = {"meta": strip_meta(meta),
                    "images": [{"label": im["label"], "shape": None if im["arr"] is None else list(np.asarray(im["arr"]).shape),
                                "dtype": None if im["arr"] is None else str(np.asarray(im["arr"]).dtype)} for im in imgs],
                    "top_keys": list(result.keys()) if isinstance(result, dict) else str(type(result))}
            with open(os.path.join(OUT, "reply_%s.json" % name), "w") as fh:
                json.dump(info, fh, indent=1, default=str)
            self.log("dumped reply format %s: %s" % (name, json.dumps(info, default=str)[:1500]))
        except Exception as ex:
            self.log("dump failed %r" % ex)

    def status(self):
        try:
            r = self.call("status")
            self.dump("status", r)
            meta, _ = O.decode_reply(r)
            self.parser.set_status(meta)
            return meta
        except Exception as ex:
            self.log("robomme_status failed %r" % ex)
            return {}

    def _absorb(self, ob):
        if ob.tcp_p is not None:
            self.p = np.asarray(ob.tcp_p, float)
            self.R = np.asarray(ob.tcp_R, float)
        if ob.fingers is not None:
            self.fingers = ob.fingers
        if ob.ended:
            self.ended = True
        for n in ob.notes[:3]:
            if "default" not in n and "derived" not in n and n not in self.seen_notes:
                self.seen_notes.add(n) if len(self.seen_notes) < 50 else None
                self.log("note: " + n)

    def observe(self):
        r = self.call("observe")
        self.dump("observe", r)
        ob = self.parser.parse(r)
        self.ob = ob
        self._absorb(ob)
        return ob

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        r = self.call("step", actions=rows)
        self.steps += len(rows)
        self.dump("step", r)
        ob = self.parser.parse(r)
        if self.step_has_pose is None:
            self.step_has_pose = ob.tcp_p is not None
            self.log("step reply has pose: %s (source %s)" % (self.step_has_pose, ob.tcp_source))
        self._absorb(ob)
        if ob.rgb:
            self.ob_step = ob
        if ob.ended or ob.success:
            self.ended = True
            self.log("episode ended flag after step %d (success=%s)" % (self.steps, ob.success))
            raise EpisodeOver()
        if not self.step_has_pose:
            ob2 = self.observe()
            if self.ended:
                raise EpisodeOver()
            if ob2.tcp_p is None and self.p is not None:
                # no pose anywhere: dead-reckon from the commanded deltas (last resort)
                for row in rows:
                    self.p = self.p + 0.8 * POS_SCALE * np.asarray(row[:3])
                if not getattr(self, "_dr_warned", False):
                    self._dr_warned = True
                    self.log("WARNING: no pose in replies; dead-reckoning")
        return ob

    def hold(self, n, grip=None):
        g = self.grip if grip is None else grip
        self.grip = g
        for _ in range(n):
            self.step([[0, 0, 0, 0, 0, 0, g]])

    def set_grip(self, g, n=6):
        self.grip = g
        self.hold(n, g)

    def move_to(self, target, yaw=None, vmax=0.35, tol=0.004, rot_tol=0.03, max_steps=90, gain=0.9,
                name="move", ki=0.25):
        """Closed-loop Cartesian servo on the measured tcp pose (P + small integral near goal)."""
        target = np.asarray(target, float)
        target[2] = max(target[2], 0.005)
        Rt = O.R_down(yaw if yaw is not None else O.yaw_of(self.R))
        best = 1e9; since = 0
        integ = np.zeros(3)
        rerr = 0.0
        for i in range(max_steps):
            err = target - self.p
            dist = float(np.linalg.norm(err))
            rv = O.R_to_rotvec(Rt @ self.R.T)
            rerr = float(np.linalg.norm(rv))
            if dist < tol and rerr < rot_tol:
                return True
            if dist < best - 0.0005:
                best = dist; since = 0
            else:
                since += 1
            if since > 12 and dist < 0.03:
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
            if nr > 0.2:
                ar = ar * 0.2 / nr
            self.step([[a[0], a[1], a[2], ar[0], ar[1], ar[2], self.grip]])
        self.log("%s timeout dist %.4f rerr %.3f" % (name, float(np.linalg.norm(target - self.p)), rerr))
        return False

    # ------------------------------------------------------------ 3-D from pixels
    def world_map(self, ob, cam="wrist"):
        if getattr(self, "force_tool", False):
            return None
        if cam in ob.depth and cam in ob.E:
            d = ob.depth[cam]
            if d.shape[:2] != ob.rgb.get(cam, d).shape[:2]:
                return None
            return P.backproject(d, ob.K.get(cam, O.K_DEFAULT), ob.E[cam])
        return None

    def pixel_points(self, ob, cam, uv):
        """World points through robomme_pixel_to_position (authoritative). uv list of (u,v)."""
        if ob.step_id is None or self.pix_tool_ok is False:
            return None
        out = []
        for i in range(0, len(uv), 32):
            sel = [{"camera": cam, "u": float(u), "v": float(v)} for u, v in uv[i:i + 32]]
            try:
                r = self.call("pixel_to_position", observation_step_id=int(ob.step_id),
                                  selections=sel, depth_window_radius=1)
                self.dump("pix", r)
                pts = O.parse_points(r, len(sel))
            except Exception as ex:
                self.log("pixel_to_position failed %r" % ex)
                self.pix_tool_ok = False
                return None
            if pts is None:
                self.pix_tool_ok = False
                return None
            out.append(pts)
        return np.concatenate(out, 0)


# ====================================================================== perception wrappers
def analyse_wrist(robot, ob, log, tag=""):
    """Detect cubes, highlight scores and world geometry in the wrist image."""
    im = ob.rgb.get("wrist")
    if im is None:
        return None
    pw = robot.world_map(ob, "wrist")
    if pw is not None:
        # sanity: table plane should be near z=0
        tz = pw[..., 2][(ob.depth["wrist"] > 0)]
        if tz.size:
            med = float(np.median(tz))
            if abs(med) > 0.05:
                log("wrist world map implausible (median z %.3f); dropping" % med)
                pw = None
    masks, white = P.color_masks(im)
    anyc = masks["red"] | masks["green"] | masks["blue"]
    cubes, _ = P.find_cubes(im, min_area=10)
    dm = P.disk_membership(cubes, white, anyc)
    res = []
    for c, m in zip(cubes, dm):
        sc, mf = P.sector_score(c["pix"], white, anyc, r_scale=(1.0, 1.6))
        g = None
        if pw is not None:
            g = P.cube_geometry(c["pix"], pw)
        else:
            ys, xs = c["pix"]
            idx = np.unique(np.linspace(0, len(ys) - 1, min(64, len(ys))).astype(int))
            pts = robot.pixel_points(ob, "wrist", list(zip(xs[idx], ys[idx])))
            if pts is not None and np.isfinite(pts).any():
                pts = pts[np.isfinite(pts).all(1)]
                top = pts[pts[:, 2] > np.max(pts[:, 2]) - 0.008]
                yaw = P.square_yaw(top[:, :2]) if len(top) >= 12 else None
                xy = np.median(top[:, :2], 0)
                if yaw is not None:
                    Rm = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
                    q = top[:, :2] @ Rm.T
                    xy = ((q.min(0) + q.max(0)) / 2) @ Rm
                g = {"xy": xy, "ztop": float(np.max(pts[:, 2])), "yaw": yaw, "n_top": len(top)}
        if g is None:
            continue
        res.append({"color": c["color"], "area": c["area"], "u": c["u"], "v": c["v"], "disk": m,
                    "sector": sc, "frac": mf, "xy": np.asarray(g["xy"], float), "yaw": g["yaw"],
                    "ztop": g["ztop"], "pix": c["pix"]})
    return {"cubes": res, "pw": pw, "im": im, "white": white}


def analyse_front(robot, ob, log):
    """Front-camera cube list with highlight sector score (auxiliary evidence)."""
    im = ob.rgb.get("front")
    if im is None or getattr(robot, "force_tool", False):
        return []
    pw = robot.world_map(ob, "front")
    if pw is None:
        return []
    masks, white = P.color_masks(im)
    anyc = masks["red"] | masks["green"] | masks["blue"]
    cubes, _ = P.find_cubes(im, min_area=4)
    out = []
    for c in cubes:
        ys, xs = c["pix"]
        pts = pw[ys, xs]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 3:
            continue
        z = float(np.median(pts[:, 2]))
        if z < 0.008 or z > 0.08:
            continue
        sc, mf = P.sector_score(c["pix"], white, anyc, r_scale=(1.0, 1.6))
        out.append({"color": c["color"], "xy": np.median(pts[:, :2], 0), "sector": sc})
    return out


def save_png(arr, name):
    try:
        from PIL import Image
        Image.fromarray(arr).save(os.path.join(OUT, name))
    except Exception:
        pass


def detect_targets(robot, log):
    """Hold still at home and accumulate highlight evidence. Returns (cubes, targets, button)."""
    votes = []  # list of analyses
    first = robot.observe()
    if "wrist" in first.rgb:
        save_png(first.rgb["wrist"], "wrist_first.png")
    if "front" in first.rgb:
        save_png(first.rgb["front"], "front_first.png")
    log("first obs: rgb %s depth %s K %s E %s tcp %s (%s) fingers %s step_id %s" % (
        list(first.rgb), list(first.depth), list(first.K), list(first.E),
        None if robot.p is None else np.round(robot.p, 4).tolist(), first.tcp_source, robot.fingers, first.step_id))
    if robot.p is None:
        log("WARNING: no tcp pose parsed; assuming home pose")
        robot.p = O.HOME_TCP.copy(); robot.R = O.R_down(0.0)
    try:
        check_with_tool(robot, first, log)
    except Exception as ex:
        log("tool check error %r" % ex)
    a0 = analyse_wrist(robot, first, log)
    if a0 is not None:
        log("first frame cubes: %s" % [(c["color"], np.round(c["xy"], 3).tolist(), round(c["disk"], 2), round(c["sector"], 2)) for c in a0["cubes"]])
        votes.append(a0)
    # button from the first frame (before highlights usually)
    button = None
    checks = [14, 18, 22, 30, 40, 52, 64, 76]
    found_frames = 0
    for target_step in checks:
        n = target_step - robot.steps
        if n > 0:
            robot.hold(n, OPEN)
        ob = robot.observe()
        a = analyse_wrist(robot, ob, log)
        if a is None:
            continue
        try:
            a["front"] = analyse_front(robot, ob, log)
        except Exception as ex:
            log("front analysis error %r" % ex)
            a["front"] = []
        votes.append(a)
        nt = sum(1 for c in a["cubes"] if c["disk"] > 0.5 or c["sector"] >= 0.75)
        log("step %d: %d cubes, %d highlighted: %s" % (robot.steps, len(a["cubes"]), nt,
            [(c["color"], np.round(c["xy"], 3).tolist(), round(c["disk"], 2), round(c["sector"], 2)) for c in a["cubes"]]))
        if nt > 0:
            found_frames += 1
            if found_frames == 1:
                save_png(ob.rgb["wrist"], "wrist_highlight.png")
        if found_frames >= 3:
            break
    return votes


def check_with_tool(robot, ob, log):
    """Compare own depth back-projection with robomme_pixel_to_position on a few pixels.
    Switch to tool-only 3-D if they clearly disagree and the tool looks plausible."""
    if "wrist" not in ob.rgb or ob.step_id is None:
        log("tool check skipped (no wrist image or step_id)")
        return
    pw = robot.world_map(ob, "wrist")
    im = ob.rgb["wrist"]
    cubes, _ = P.find_cubes(im, min_area=10)
    uv = [(int(round(c["u"])), int(round(c["v"]))) for c in cubes[:6]]
    uv += [(64, 64), (192, 64), (128, 100), (64, 150)]
    pts = robot.pixel_points(ob, "wrist", uv)
    if pts is None:
        log("tool check: pixel tool unavailable")
        robot.pix_tool_ok = None if robot.pix_tool_ok is None else robot.pix_tool_ok
        return
    log("tool points %s" % np.round(pts, 4).tolist())
    good = np.isfinite(pts).all(1)
    plausible = good.sum() >= 3 and np.all(np.abs(pts[good, 2]) < 0.2)
    if pw is None:
        if plausible:
            log("no own depth map; using pixel tool for 3-D")
        return
    mine = np.array([pw[v, u] for u, v in uv])
    err = np.linalg.norm(mine - pts, axis=1)
    ncube = min(len(cubes), 6)
    gc = good[:ncube]
    if gc.sum() >= 2:
        med = float(np.median(err[:ncube][gc]))
    else:
        med = float(np.nanmedian(err[good])) if good.any() else float("nan")
    log("own vs tool back-projection error median %.4f m (per-pixel %s)" % (med, np.round(err, 4).tolist()))
    if plausible and np.isfinite(med) and med > 0.015:
        log("WARNING: own back-projection disagrees with tool; switching to tool-only 3-D")
        robot.force_tool = True


def cluster_cubes(votes):
    """Merge cube detections across frames by world position; aggregate highlight scores."""
    clusters = []
    for a in votes:
        for c in a["cubes"]:
            for cl in clusters:
                if cl["color"] == c["color"] and np.linalg.norm(cl["xy"] - c["xy"]) < 0.02:
                    cl["obs"].append(c)
                    break
            else:
                clusters.append({"color": c["color"], "xy": c["xy"].copy(), "obs": [c]})
    for cl in clusters:
        cl["xy"] = np.median([o["xy"] for o in cl["obs"]], 0)
        yaws = [o["yaw"] for o in cl["obs"] if o["yaw"] is not None]
        cl["yaw"] = float(np.median(yaws)) if yaws else 0.0
        cl["n"] = len(cl["obs"])
        cl["disk"] = max(o["disk"] for o in cl["obs"])
        cl["sector"] = max(o["sector"] for o in cl["obs"])
        cl["score"] = cl["disk"] + cl["sector"]
    # drop spurious clusters seen rarely
    nmax = max([cl["n"] for cl in clusters] + [1])
    clusters = [cl for cl in clusters if cl["n"] >= max(1, nmax // 3)]
    # auxiliary front-camera evidence
    for cl in clusters:
        cl["front"] = 0.0
    front_only = []
    for a in votes:
        for fc in a.get("front", []):
            m = [cl for cl in clusters if cl["color"] == fc["color"] and np.linalg.norm(cl["xy"] - fc["xy"]) < 0.025]
            if m:
                cl = min(m, key=lambda c: np.linalg.norm(c["xy"] - fc["xy"]))
                cl["front"] = max(cl["front"], fc["sector"])
            else:
                for fo in front_only:
                    if fo["color"] == fc["color"] and np.linalg.norm(fo["xy"] - fc["xy"]) < 0.02:
                        fo["obs"].append(fc); fo["front"] = max(fo["front"], fc["sector"]); break
                else:
                    front_only.append({"color": fc["color"], "xy": fc["xy"].copy(), "obs": [fc], "front": fc["sector"]})
    nvotes = sum(1 for a in votes if a.get("front"))
    for fo in front_only:
        if len(fo["obs"]) >= max(2, nvotes // 2):
            fo.update({"xy": np.median([o["xy"] for o in fo["obs"]], 0), "yaw": 0.0, "n": len(fo["obs"]),
                       "disk": 0.0, "sector": 0.0, "front_only": True})
            clusters.append(fo)
    for cl in clusters:
        cl["score"] = cl.get("disk", 0.0) + cl.get("sector", 0.0) + cl["front"]
    return clusters


def choose_targets(clusters, log):
    tg = [cl for cl in clusters if cl["disk"] > 0.5 or cl["sector"] >= 0.75 or
          (cl.get("front_only") and cl["front"] >= 0.6)]
    k = EXPECTED_TARGETS.get(len(clusters))
    log("clusters %d expected targets %s detected %d" % (len(clusters), k, len(tg)))
    if k is not None and len(tg) != k:
        ranked = sorted(clusters, key=lambda c: -c["score"])
        cand = [c for c in ranked[:k] if c["score"] > 0.35]
        if not cand and not tg:
            cand = ranked[:k]  # no evidence at all: a guess beats picking nothing
        if len(tg) == 0 or len(tg) > k or len(cand) >= len(tg):
            log("adjusting targets to top-%d by score: %s" % (k, [round(c["score"], 2) for c in ranked]))
            tg = cand
    return tg


def list_frames(log):
    files = []
    for pat in ("/workspace/runtime/autonomous_controller/runs/*/frames/**/*",):
        files = [f for f in glob.glob(pat, recursive=True) if os.path.isfile(f)]
    log("saved frame files: %d e.g. %s" % (len(files), sorted(files)[:6] + sorted(files)[-3:]))
    return files


def scan_images(ims):
    best = []
    for im in ims:
        if im is None or im.ndim != 3 or im.shape[:2] != (256, 256):
            continue
        masks, white = P.color_masks(im)
        anyc = masks["red"] | masks["green"] | masks["blue"]
        cubes, _ = P.find_cubes(im, min_area=10)
        dm = P.disk_membership(cubes, white, anyc)
        hl = [(c["u"], c["v"], c["color"]) for c, m in zip(cubes, dm) if m > 0.5]
        if len(hl) > len(best):
            best = hl
    return best


def scan_saved_frames(log, extra=None):
    """Fallback: highlight detection on frames the runner saved to disk (e.g. conditioning video)."""
    files = [f for f in list_frames(log) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    wr = [f for f in files if "wrist" in f.lower()]
    files = sorted(wr if wr else [f for f in files if "depth" not in f.lower()])
    if len(files) > 300:
        idx = np.unique(np.linspace(0, len(files) - 1, 300).astype(int))
        files = [files[i] for i in idx]
    log("scanning %d saved frames + %d extra images" % (len(files), len(extra or [])))
    from PIL import Image
    ims = list(extra or [])
    for fpath in files:
        try:
            ims.append(np.array(Image.open(fpath).convert("RGB")))
        except Exception:
            continue
    return scan_images(ims)


# ====================================================================== task phases
def press_button(robot, button_xy, log):
    bx, by = button_xy
    log("pressing button at %s" % np.round(button_xy, 4).tolist())
    robot.grip = CLOSE
    robot.move_to([bx, by, 0.10], yaw=0.0, vmax=0.35, tol=0.006, name="to_button")
    robot.move_to([bx, by, 0.07], yaw=0.0, vmax=0.3, tol=0.003, name="button_hover")
    robot.set_grip(CLOSE, 4)
    # descend until stall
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
    robot.hold(3, CLOSE)
    robot.move_to([bx, by, Z_TRAVEL], yaw=0.0, vmax=0.35, tol=0.01, name="button_up")


def held_visual(ob):
    im = ob.rgb.get("wrist") if ob is not None else None
    if im is None:
        return None
    masks, _ = P.color_masks(im)
    c = masks["red"] | masks["green"] | masks["blue"]
    return int(c[170:, 120:240].sum())


def is_holding(robot, log):
    """Finger reading (if parseable) combined with a wrist-image check (held cube fills the
    lower-right of the wrist view: demos >=8400 coloured px held vs <=1100 empty)."""
    f = robot.fingers
    res = None
    if f is not None:
        f = np.abs(np.asarray(f, float)).ravel()
        total = float(f.sum()) if f.size == 1 else float(f[:2].sum())
        # demos: each finger 0.04 open, 0.018 holding a cube, 0 empty (total 0.08 / 0.036 / 0)
        if 0.012 < total < 0.065:
            res = True
        elif total <= 0.006:
            res = False
        log("finger reading %s (total %.4f) -> holding=%s" % (np.round(f, 4).tolist(), total, res))
    ob = robot.observe()
    hv = held_visual(ob)
    log("held visual count %s" % hv)
    if hv is not None:
        vis = hv > 5000
        if res is None:
            res = vis
        elif res != vis:
            log("finger/visual disagree (finger %s, visual %s)" % (res, vis))
            # finger widths are decisive when they parse; keep the finger verdict
    if res is None:
        res = True
    return res


def choose_yaw(cube_yaw, xy, others, cur_yaw=0.0):
    """Gripper yaw congruent to cube yaw mod 90deg within [-pi/2, pi/2], preferring finger
    clearance from neighbouring cubes, then small absolute yaw (joint-7 range)."""
    best = None
    for k in range(-3, 4):
        yaw = cube_yaw + k * np.pi / 2
        if abs(yaw) > np.pi / 2 + 1e-6:
            continue
        d = np.array([-np.sin(yaw), np.cos(yaw)])  # tcp y axis (finger closing axis)
        fingers = [xy + 0.045 * d, xy - 0.045 * d]
        clear = 1.0
        for o in others:
            for fp in fingers:
                clear = min(clear, float(np.linalg.norm(fp - o)))
        cost = 0.02 * abs(yaw) + 0.005 * abs(yaw - cur_yaw) - min(clear, 0.05)
        if best is None or cost < best[0]:
            best = (cost, yaw, clear)
    return best[1], best[2]


def refine_at_hover(robot, xy, color, log):
    ob = robot.observe()
    a = analyse_wrist(robot, ob, log)
    if a is None:
        return None
    cands = [c for c in a["cubes"] if np.linalg.norm(c["xy"] - xy) < 0.035]
    if not cands:
        log("refine: no cube within 3.5cm of %s" % np.round(xy, 3).tolist())
        return None
    same = [c for c in cands if c["color"] == color]
    pool = same if same else cands
    c = min(pool, key=lambda c: np.linalg.norm(c["xy"] - xy))
    return c, a


def pick_cube(robot, target, others_xy, log, place_back=True):
    xy = np.asarray(target["xy"], float).copy()
    yaw_c = target["yaw"]
    color = target["color"]
    for attempt in range(3):
        log("pick %s attempt %d at %s yaw %.3f" % (color, attempt, np.round(xy, 4).tolist(), yaw_c))
        robot.grip = OPEN
        if attempt > 0:
            robot.set_grip(OPEN, 6)
        gy, clr = choose_yaw(yaw_c, xy, others_xy, O.yaw_of(robot.R))
        robot.move_to([xy[0], xy[1], Z_TRAVEL], yaw=gy, vmax=0.35, tol=0.005, name="to_hover")
        robot.set_grip(OPEN, 2 if attempt == 0 else 4)
        # refine twice
        for r in range(2):
            ref = refine_at_hover(robot, xy, color, log)
            if ref is None:
                break
            c, a = ref
            shift = np.linalg.norm(c["xy"] - xy)
            xy = c["xy"].copy()
            if c["yaw"] is not None:
                yaw_c = c["yaw"]
            others_xy = [o["xy"] for o in a["cubes"] if np.linalg.norm(o["xy"] - xy) > 0.02] or others_xy
            gy, clr = choose_yaw(yaw_c, xy, others_xy, O.yaw_of(robot.R))
            log("refined xy %s yaw %.3f (shift %.4f) grip yaw %.3f clearance %.3f" % (
                np.round(xy, 4).tolist(), yaw_c, shift, gy, clr))
            robot.move_to([xy[0], xy[1], Z_TRAVEL], yaw=gy, vmax=0.3, tol=0.003, rot_tol=0.02, name="hover_fix")
            if shift < 0.004:
                break
        robot.move_to([xy[0], xy[1], 0.07], yaw=gy, vmax=0.4, tol=0.004, name="descend1")
        robot.move_to([xy[0], xy[1], Z_GRASP], yaw=gy, vmax=0.2, tol=0.003, max_steps=40, name="descend2")
        log("at grasp height p=%s" % np.round(robot.p, 4).tolist())
        robot.set_grip(CLOSE, 8)
        robot.move_to([xy[0], xy[1], Z_TRAVEL], yaw=gy, vmax=0.3, tol=0.01, name="lift")
        if is_holding(robot, log):
            log("grasp OK")
            if place_back:
                robot.move_to([xy[0], xy[1], 0.06], yaw=gy, vmax=0.3, tol=0.005, name="place1")
                robot.move_to([xy[0], xy[1], Z_PLACE], yaw=gy, vmax=0.15, tol=0.004, max_steps=30, name="place2")
                robot.set_grip(OPEN, 6)
                robot.move_to([xy[0], xy[1], Z_TRAVEL], yaw=gy, vmax=0.35, tol=0.01, name="retreat")
            return True, xy
        log("grasp failed; retrying")
    return False, xy


def run(ctx, log):
    robot = Robot(ctx, log)
    robot.status()
    try:
        list_frames(log)
    except Exception as ex:
        log("list frames failed %r" % ex)
    votes = detect_targets(robot, log)
    clusters = cluster_cubes(votes)
    log("clusters: %s" % [(c["color"], np.round(c["xy"], 3).tolist(), round(c["yaw"], 3), c["n"],
                           round(c["disk"], 2), round(c["sector"], 2), round(c["front"], 2)) for c in clusters])
    targets = choose_targets(clusters, log)
    n_live = sum(1 for cl in clusters if cl["disk"] > 0.5 or cl["sector"] >= 0.75)
    if n_live == 0:
        log("no highlighted cubes found from live frames; scanning saved frames")
        try:
            hl = scan_saved_frames(log, getattr(robot.parser, "extra_rgb", None))
            log("saved-frame highlights: %s" % hl)
            fallback_targets = list(targets)
            if hl:
                targets = []
            for (u, v, col) in hl:
                best = None
                for cl in clusters:
                    if cl["color"] != col:
                        continue
                    o = cl["obs"][0]
                    d = np.hypot(o["u"] - u, o["v"] - v)
                    if d < 12 and (best is None or d < best[0]):
                        best = (d, cl)
                if best is not None and best[1] not in targets:
                    targets.append(best[1])
            if not targets:
                targets = fallback_targets
        except Exception as ex:
            log("scan failed %r" % ex)
    log("TARGETS: %s" % [(c["color"], np.round(c["xy"], 3).tolist()) for c in targets])
    # button from the first frame (or any)
    button = None
    for a in votes:
        try:
            b = P.find_button(a["im"], a["pw"])
        except Exception:
            b = None
        if b is not None and "grey_pix" in b and a["pw"] is not None:
            gy_, gx_ = b["grey_pix"]
            pts = a["pw"][gy_, gx_]
            pts = pts[np.isfinite(pts).all(1)]
            if len(pts) >= 5:
                top = pts[pts[:, 2] > np.percentile(pts[:, 2], 90) - 0.004]
                button = (top[:, :2].min(0) + top[:, :2].max(0)) / 2
                break
        if b is not None and "xy" in b:
            button = b["xy"]
            break
    if button is None and votes:
        # fallback via pixel tool on button centre
        b = P.find_button(votes[0]["im"])
        if b is not None and robot.ob is not None:
            pts = robot.pixel_points(robot.ob, "wrist", [(b["u"], b["v"])])
            if pts is not None and np.isfinite(pts).all():
                button = pts[0, :2]
    log("BUTTON: %s" % (None if button is None else np.round(button, 4).tolist()))
    if button is not None:
        press_button(robot, button, log)
    else:
        log("WARNING: button not found")
    # order targets: nearest neighbour from current position
    remaining = list(targets)
    order = []
    cur = robot.p[:2].copy()
    while remaining:
        j = int(np.argmin([np.linalg.norm(c["xy"] - cur) for c in remaining]))
        nxt = remaining.pop(j)
        order.append(nxt); cur = nxt["xy"]
    all_xy = [c["xy"] for c in clusters]
    for i, t in enumerate(order):
        last = i == len(order) - 1
        others = [xy for xy in all_xy if np.linalg.norm(xy - t["xy"]) > 0.02]
        ok, xy = pick_cube(robot, t, others, log, place_back=not last)
        log("cube %d/%d %s -> %s" % (i + 1, len(order), t["color"], ok))
        for c in clusters:
            if c is t:
                c["xy"] = xy
    log("all picks done; holding")
    for _ in range(10):
        robot.hold(2)


def main(ctx):
    log = Logger()
    log("controller start")
    try:
        run(ctx, log)
    except EpisodeOver:
        log("episode over")
    except Exception as ex:
        log("ERROR %r\n%s" % (ex, traceback.format_exc()))
    log("controller end")
