"""RouteStick controller (v2): reproduce the conditioning-video trajectory.

The reset sequence's manifest lists each demo frame's measured state (tcp xyz,
axis-angle, fingers).  We replay those tcp positions with a per-step closed
loop: each native step commands the delta from the measured pose to the demo
point `LEAD` steps ahead.
"""
import glob
import json
import os
import time

import numpy as np

OUT = "/workspace/output"
POS_SCALE = 0.05
LEAD = 3
GAIN = 1.0
GRIP = 1.0
WALL_LIMIT = 4500.0
ROT_SCALE = 0.5
DIP_MIN_DZ = 0.015
DIP_RATE = 0.004
DIP_EXTRA = 0.012
ROT_STEPS = 50
LOW_MIN_DZ = 0.015
Z_SAFE = 0.072
EMERGENCY_YAW = np.radians(140)
YAW_RATE = np.radians(8)
_LOG = None


def log(*a):
    global _LOG
    msg = " ".join(str(x) for x in a)
    print(msg)
    try:
        if _LOG is None:
            os.makedirs(OUT, exist_ok=True)
            _LOG = open(os.path.join(OUT, "routestick_log.txt"), "a")
        _LOG.write(f"{time.time():.2f} {msg}\n")
        _LOG.flush()
    except Exception:
        pass


def meta(reply):
    for b in reply.get("content", []):
        if b.get("type") == "text":
            try:
                return json.loads(b["text"])
            except Exception:
                continue
    return {}


def front_files(fr):
    rgb = dep = None
    for x in fr.get("files", []):
        if x.get("camera") == "front" and x.get("kind") == "rgb":
            rgb = x["path"]
        if x.get("camera") == "front" and x.get("kind") == "depth":
            dep = x["path"]
    fix = lambda q: None if q is None else (q if os.path.isabs(q) else os.path.join("/workspace", q))
    return fix(rgb), fix(dep)


def frame_discs(fr):
    import layout as L
    rgb, dep = front_files(fr)
    if not (rgb and dep and os.path.exists(rgb) and os.path.exists(dep)):
        log("frame files missing", rgb, dep)
        return None
    rwc, cam = L.RWC, L.CAM
    try:
        cp = fr["camera_poses"]["front"]
        rwc = L.quat_to_rwc(cp["quaternion_wxyz"])
        cam = np.array(cp["position_m"], float)
    except Exception:
        pass
    P, res = L.detect_discs(rgb, dep, rwc, cam)
    log("discs", fr.get("frame_index"), fr.get("phase"), None if P is None else np.round(P, 4).tolist(),
        [len(r) for r in res])
    return P


def layout_mapping(manifest_path):
    """Return a function mapping demo xy -> exec xy (identity on failure)."""
    import layout as L
    man = json.load(open(manifest_path))
    fr = man.get("frames", [])
    demo = [f for f in fr if f.get("phase") == "demo"]
    ex = [f for f in fr if f.get("phase") == "exec"]
    if not demo or not ex:
        log("no demo/exec frame for layout")
        return None, None
    Pd = None
    for f in demo[:3]:
        Pd = frame_discs(f)
        if Pd is not None:
            break
    Pe = frame_discs(ex[-1])
    if Pd is None or Pe is None:
        return None, None
    Qd, _, _ = L.order_line(Pd)
    Qe, _, _ = L.order_line(Pe)
    f, info = L.make_mapper(Qd, Qe)
    sp_d = np.linalg.norm(np.diff(Qd, axis=0), axis=1)
    sp_e = np.linalg.norm(np.diff(Qe, axis=0), axis=1)
    info = dict(info)
    info["Qd"] = Qd
    info["Qe"] = Qe
    info["e_exec"] = L.order_line(Pe)[2]
    log("layout map", {k: v for k, v in info.items() if k not in ("Qd", "Qe", "e_exec")}, "spacing demo", np.round(sp_d, 4).tolist(), "exec", np.round(sp_e, 4).tolist())
    if sp_d.min() < 0.07 or sp_e.min() < 0.07 or sp_d.max() > 0.3 or sp_e.max() > 0.3 \
            or abs(info["rot_deg"]) > 60 or not (0.6 < info["ratio"] < 1.6):
        log("layout map rejected (implausible)")
        return None, info
    return f, info


def wrist_offset(fr):
    import layout as L
    rgb = dep = None
    for x in fr.get("files", []):
        if x.get("camera") == "wrist" and x.get("kind") == "rgb":
            rgb = x["path"]
        if x.get("camera") == "wrist" and x.get("kind") == "depth":
            dep = x["path"]
    if not rgb or not dep:
        return None
    fix = lambda q: q if os.path.isabs(q) else os.path.join("/workspace", q)
    cp = fr["camera_poses"]["wrist"]
    off, n = L.stick_low_offset(fix(rgb), fix(dep), cp["position_m"], cp["quaternion_wxyz"], fr["state"][:3])
    log("stick offset", fr.get("frame_index"), fr.get("phase"), off, n)
    return off


def height_correction(manifest_path):
    """How much lower the tcp must go so the stick tip reaches the demo's height."""
    man = json.load(open(manifest_path))
    fr = man.get("frames", [])
    demo = [f for f in fr if f.get("phase") == "demo"]
    ex = [f for f in fr if f.get("phase") == "exec"]
    if not demo or not ex:
        return 0.0
    od = None
    for f in demo[:3]:
        od = wrist_offset(f)
        if od is not None:
            break
    oe = wrist_offset(ex[-1])
    if od is None or oe is None:
        log("height correction unavailable")
        return 0.0
    dz = oe - od
    if not (-0.04 < dz < 0.09):
        log("height correction implausible", dz)
        return float(np.clip(dz, -0.04, 0.09)) if -0.08 < dz < 0.15 else 0.0
    return float(dz)


def demo_states(manifest_path):
    man = json.load(open(manifest_path))
    fr = man.get("frames", [])
    demo = [f for f in fr if f.get("phase") == "demo" and isinstance(f.get("state"), list)
            and len(f["state"]) >= 3]
    demo.sort(key=lambda f: f.get("frame_index", 0))
    return np.array([f["state"][:3] for f in demo], float).reshape(-1, 3)


def find_demo(m):
    cands = []
    p = (m.get("frame_sequence") or {}).get("manifest_path")
    if p:
        cands.append(p if os.path.isabs(p) else os.path.join("/workspace", p))
        # the conditioning sequence is the first sequence of this run
        run_frames = os.path.dirname(os.path.dirname(cands[0]))
        cands += sorted(glob.glob(os.path.join(run_frames, "*", "manifest.json")))
    cands += sorted(glob.glob("/workspace/runtime/autonomous_controller/runs/*/frames/*/manifest.json"),
                    key=os.path.getmtime, reverse=True)
    best, bestS = None, None
    seen = set()
    for c in cands:
        if c in seen:
            continue
        seen.add(c)
        try:
            if not os.path.exists(c):
                continue
            S = demo_states(c)
        except Exception as e:
            log("manifest read failed", c, e)
            continue
        if len(S) > 10:
            if p and c == cands[0]:
                return c, S
            if bestS is None or len(S) > len(bestS):
                best, bestS = c, S
            if best is not None and len(seen) > 3:
                break
    return best, bestS


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.ended = False
        self.complete = False
        self.remaining = None
        self.state = None

    def observe(self):
        m = meta(self.ctx.call("plus_observe"))
        self._upd(m)
        return m

    def _upd(self, m):
        if m.get("state") is not None:
            self.state = np.array(m["state"], float)
        lim = m.get("episode_limits") or {}
        if lim.get("remaining_episode_steps") is not None:
            self.remaining = lim["remaining_episode_steps"]
        tr = m.get("transition") or {}
        if m.get("episode_ended") or tr.get("episode_ended"):
            self.ended = True
        if tr.get("task_complete") or m.get("task_complete"):
            self.complete = True

    def step(self, rows):
        if self.ended:
            return None
        try:
            m = meta(self.ctx.call("plus_step", actions=[[float(v) for v in r] for r in rows]))
        except RuntimeError as e:
            log("step error", str(e)[:300])
            if "ended" in str(e):
                self.ended = True
                return None
            try:
                self.observe()
            except Exception as e2:
                log("observe after error failed", e2)
            return None
        self._upd(m)
        return m


def move_row(cur, tgt, gain=GAIN):
    d = np.clip((tgt - cur) * gain / POS_SCALE, -1, 1)
    return [d[0], d[1], d[2], 0.0, 0.0, 0.0, GRIP]


def move_row_rot(cur, tgt, rv, R_t, gain=GAIN, lim=1.0, rlim=0.4):
    import rot as RT
    d = np.clip((tgt - cur) * gain / POS_SCALE, -lim, lim)
    e = np.clip(RT.rot_error(rv, R_t) / ROT_SCALE, -rlim, rlim)
    return [d[0], d[1], d[2], e[0], e[1], e[2], GRIP]


def find_visits(S, Q, r=0.02):
    """Demo indices where the tcp dwells on a disc at route height: (disc j, best index b)."""
    zmin = S[:, 2].min()
    d = np.linalg.norm(S[:, None, :2] - Q[None, :, :2], axis=2)
    j = np.argmin(d, 1)
    dm = d[np.arange(len(S)), j]
    low = (S[:, 2] < zmin + 0.004) & (dm < r)
    out = []
    i = 0
    while i < len(S):
        if low[i]:
            k = i
            while k + 1 < len(S) and low[k + 1] and j[k + 1] == j[i]:
                k += 1
            seg = np.arange(i, k + 1)
            b = int(seg[np.argmin(dm[seg])])
            out.append((int(j[i]), b))
            i = k + 1
        else:
            i += 1
    return out


def wrist_red(m, xy):
    """Red (touched) pixels near disc xy in the wrist image of step reply m."""
    import layout as L
    try:
        mp = (m.get("frame_sequence") or {}).get("manifest_path")
        mp = mp if os.path.isabs(mp) else os.path.join("/workspace", mp)
        f = json.load(open(mp))["frames"][-1]
        g = lambda k: [x["path"] for x in f["files"] if x["camera"] == "wrist" and x["kind"] == k][0]
        fix = lambda q: q if os.path.isabs(q) else os.path.join("/workspace", q)
        cp = f["camera_poses"]["wrist"]
        return L.red_near(fix(g("rgb")), fix(g("depth")), cp["position_m"], cp["quaternion_wxyz"], xy)
    except Exception as e:
        log("wrist_red failed", repr(e)[:200])
        return -1


def dip(rb, xy, z_route, z_floor, R_t, final=False):
    """Lower onto the disc at xy until it turns red, then rise back to route height."""
    st = {"touched": False, "stall": False}
    # 1. centre over the disc at route height
    for k in range(20):
        if rb.ended:
            return st
        tgt = np.array([xy[0], xy[1], z_route])
        if k > 2 and np.linalg.norm(rb.state[:2] - xy) < 0.004:
            break
        rb.step([move_row_rot(rb.state[:3], tgt, rb.state[3:6], R_t)])
    base = None
    m = rb.step([move_row_rot(rb.state[:3], np.array([xy[0], xy[1], z_route]), rb.state[3:6], R_t)])
    if m is not None:
        base = wrist_red(m, xy)
    if base is not None and base > 150:
        log("disc already red before dip", base)
    # 2. descend
    z_cmd = rb.state[2]
    for k in range(60):
        if rb.ended:
            return st
        z_cmd = max(z_cmd - DIP_RATE, z_floor)
        m = rb.step([move_row_rot(rb.state[:3], np.array([xy[0], xy[1], z_cmd]), rb.state[3:6], R_t)])
        if m is None:
            continue
        red = wrist_red(m, xy)
        lag = rb.state[2] - z_cmd
        import rot as RT
        rerr = float(np.linalg.norm(RT.rot_error(rb.state[3:6], R_t)))
        if k % 3 == 0 or red > 150:
            log(f"  dip z_cmd={z_cmd:.3f} z={rb.state[2]:.4f} xy_err={np.linalg.norm(rb.state[:2]-xy):.4f} red={red} rerr={rerr:.3f}")
        if red > 150 and (base is None or base < 150):
            st["touched"] = True
            break
        if lag > 0.015 or rerr > 0.25:
            st["stall"] = True
            log("  dip STALL lag", round(lag, 4), "rerr", round(rerr, 3))
            break
        if z_cmd <= z_floor and abs(lag) < 0.003:
            log("  dip reached floor without red")
            break
    st["z_touch"] = float(rb.state[2])
    # 3. hold (final: rest on the disc so the episode can end)
    nhold = 40 if final else 2
    for k in range(nhold):
        if rb.ended:
            return st
        rb.step([move_row_rot(rb.state[:3], np.array([xy[0], xy[1], st["z_touch"]]), rb.state[3:6], R_t)])
    if final:
        return st
    # 4. rise back to route height
    for k in range(25):
        if rb.ended:
            return st
        rb.step([move_row_rot(rb.state[:3], np.array([xy[0], xy[1], z_route + 0.003]), rb.state[3:6], R_t)])
        if rb.state[2] > z_route - 0.004:
            break
    return st


def wrap90(a):
    """Wrap an angle (rad) to [-pi/2, pi/2): the hand footprint is ~symmetric under 180 deg yaw."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def yaw_schedule(S, O):
    """Yaw that keeps the hand's long axis tangent around the nearest obstacle (mod 180)."""
    d = np.linalg.norm(S[:, None, :2] - O[None, :, :2], axis=2)
    k = np.argmin(d, 1)
    v = S[:, :2] - O[k, :2]
    return wrap90(np.arctan2(v[:, 1], v[:, 0])), d[np.arange(len(S)), k]


def nearest_rep(y, ref):
    return y + np.pi * np.round((ref - y) / np.pi)


def flip(rb, xy, z_low, R0, yaw_from, yaw_to):
    """Lift above the obstacles, turn the hand by ~180 deg, lower again."""
    import rot as RT
    log(f"  flip at {np.round(xy,3).tolist()} yaw {np.degrees(yaw_from):.0f} -> {np.degrees(yaw_to):.0f}")
    R_from = RT.rz(yaw_from) @ R0
    for k in range(25):
        if rb.ended:
            return
        rb.step([move_row_rot(rb.state[:3], np.array([xy[0], xy[1], Z_SAFE + 0.004]), rb.state[3:6], R_from)])
        if rb.state[2] > Z_SAFE:
            break
    n = 12
    for k in range(n + 14):
        if rb.ended:
            return
        a = min(1.0, (k + 1) / n)
        R_t = RT.rz(yaw_from + (yaw_to - yaw_from) * a) @ R0
        rb.step([move_row_rot(rb.state[:3], np.array([xy[0], xy[1], Z_SAFE + 0.004]), rb.state[3:6], R_t, rlim=0.6)])
        if a >= 1.0 and np.linalg.norm(RT.rot_error(rb.state[3:6], R_t)) < 0.06:
            break
    R_t = RT.rz(yaw_to) @ R0
    for k in range(25):
        if rb.ended:
            return
        rb.step([move_row_rot(rb.state[:3], np.array([xy[0], xy[1], z_low]), rb.state[3:6], R_t)])
        if rb.state[2] < z_low + 0.006:
            break


def plan_yaw(yraw, low, visits, first):
    """Continuous yaw per index plus the visit indices where the hand must flip by 180 deg.

    yraw is the tangent yaw mod 180.  It is unwrapped along the route, then each stretch
    between disc visits gets the multiple of 180 deg that keeps |yaw| smallest; offsets change
    (=> lift, turn, lower) only at disc visits, where both neighbouring obstacles are along the
    line and the turned hand is known to fit."""
    n = len(yraw)
    yu = np.array(yraw, float)
    for i in range(first + 1, n):
        yu[i] = nearest_rep(yraw[i], yu[i - 1])
    bounds = [first] + [b for _, b in visits if b > first] + [n]
    off = np.zeros(n)
    flips = []
    prev = None
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        if s1 <= s0:
            continue
        seg = yu[s0:s1]
        m0 = int(np.round(-np.mean(seg) / np.pi))
        best = min(range(m0 - 2, m0 + 3), key=lambda m: np.max(np.abs(seg + m * np.pi)))
        off[s0:s1] = best * np.pi
        if prev is not None and best != prev:
            flips.append(s0)
        prev = best
    yaw = yu + off
    yaw[:first] = yaw[first]
    return yaw, set(flips)


def run_low_route(rb, S, dz, info, t0, visits=None):
    """Short-stick mode: route with the tip on the table, yawing the hand around the obstacles."""
    import rot as RT
    Qe = np.asarray(info["Qe"], float)
    O = (Qe[1:] + Qe[:-1]) / 2
    S = S.copy()
    z_hi, z_lo = S[0, 2], S[:, 2].min()
    w = np.clip((z_hi - S[:, 2]) / max(z_hi - z_lo, 1e-3), 0, 1)
    S[:, 2] = S[:, 2] - dz * w
    low = w > 0.85
    yraw, dist = yaw_schedule(S, O)
    first = int(np.argmax(low))
    yaw_plan, flips = plan_yaw(yraw, low, visits or [], first)
    R0 = RT.rotvec_to_mat(rb.state[3:6])
    yaw_cmd = 0.0
    yaw_first = float(yaw_plan[first])
    log("low route: dz", round(dz, 4), "first low idx", first, "yaw_first", round(np.degrees(yaw_first), 1),
        "planned flips", sorted(flips), "max |yaw| plan", round(float(np.degrees(np.abs(yaw_plan).max())), 1),
        "min obstacle dist", round(float(dist[low].min()), 4))
    try:
        np.save(os.path.join(OUT, "target_low_xyz.npy"), S)
    except Exception:
        pass
    n = len(S)
    i = 0
    z_off = 0.0
    nflip = 0
    errs = []
    fails = 0
    done_flips = set()
    rot_stuck = 0
    while i < n - 1 and not rb.ended and fails < 20:
        if time.time() - t0 > WALL_LIMIT - 200:
            log("wall time guard hit at", i)
            break
        rem = rb.remaining if rb.remaining is not None else 10 ** 6
        stride = 2 if rem < 1.2 * (n - 1 - i) + 50 * (len(flips) - len(done_flips)) + 40 else 1
        # planned flip at a disc visit (index reached or skipped by the stride)
        due = [f for f in flips if f not in done_flips and f <= i]
        if due:
            fidx = min(due)
            done_flips.update(due)
            y2 = float(yaw_plan[fidx])
            # go onto the disc point first (low, current yaw), then lift-turn-lower there
            for k in range(15):
                if rb.ended or np.linalg.norm(rb.state[:2] - S[fidx, :2]) < 0.004:
                    break
                rb.step([move_row_rot(rb.state[:3], S[fidx], rb.state[3:6], RT.rz(yaw_cmd) @ R0)])
            flip(rb, S[fidx, :2].copy(), S[fidx, 2], R0, yaw_cmd, y2)
            nflip += 1
            yaw_cmd = y2
            i = max(i, fidx)
            continue
        j = min(i + LEAD * stride, n - 1)
        if not low[j]:
            # high part of the descent: turn smoothly to the first yaw
            a = min(1.0, i / max(first * 0.6, 1))
            yaw_cmd = yaw_first * a
        else:
            # follow the plan of the current stretch (do not look across a pending flip)
            nxt = [f for f in flips if f not in done_flips and f > i]
            jj = min(j, nxt[0] - 1) if nxt else j
            y = float(yaw_plan[max(jj, i)])
            if abs(y - yaw_cmd) > np.pi / 2:
                y = nearest_rep(y, yaw_cmd)
            if abs(y) > EMERGENCY_YAW or (rot_stuck >= 3 and abs(yaw_cmd) > np.radians(90)):
                y2 = y - np.sign(y) * np.pi
                log("  emergency flip", round(np.degrees(y), 1), "rot_stuck", rot_stuck)
                rot_stuck = 0
                flip(rb, rb.state[:2].copy(), S[j, 2], R0, yaw_cmd, y2)
                nflip += 1
                yaw_cmd = y2
                if rb.ended:
                    break
                continue
            yaw_cmd = yaw_cmd + float(np.clip(y - yaw_cmd, -YAW_RATE, YAW_RATE))
        R_t = RT.rz(yaw_cmd) @ R0
        tgt = S[j].copy()
        tgt[2] += z_off
        mm = rb.step([move_row_rot(rb.state[:3], tgt, rb.state[3:6], R_t)])
        if mm is None and not rb.ended:
            fails += 1
            continue
        lag = rb.state[2] - tgt[2]
        rerr = float(np.linalg.norm(RT.rot_error(rb.state[3:6], R_t)))
        rot_stuck = rot_stuck + 1 if (low[j] and rerr > 0.3) else 0
        if low[j] and (lag > 0.02 or rerr > 0.35):
            z_off = min(z_off + 0.01, dz)
            log(f"  blocked i={i} lag={lag:.3f} rerr={rerr:.2f} -> z_off {z_off:.3f}")
        else:
            z_off = max(0.0, z_off - 0.001)
        i += stride
        errs.append(float(np.linalg.norm(rb.state[:3] - S[min(i, n - 1)])))
        if i % 25 == 0:
            log(f"i={i} err={errs[-1]:.4f} z={rb.state[2]:.4f} yaw={np.degrees(RT.yaw_of(rb.state[3:6])):.0f} "
                f"cmd={np.degrees(yaw_cmd):.0f} rerr={rerr:.2f} rem={rb.remaining} t={time.time()-t0:.0f}")
    if errs:
        log("low route mean err", np.mean(errs), "max", np.max(errs), "after", i, "flips", nflip)
    R_t = RT.rz(yaw_cmd) @ R0
    k = 0
    while not rb.ended and k < 40 and (rb.remaining or 1) > 1:
        rb.step([move_row_rot(rb.state[:3], S[-1], rb.state[3:6], R_t)])
        k += 1


def main(ctx):
    t0 = time.time()
    rb = Robot(ctx)
    m = rb.observe()
    log("start state", None if rb.state is None else np.round(rb.state, 4).tolist(),
        "limits", m.get("episode_limits"))
    path, S = find_demo(m)
    log("demo manifest", path, "frames", None if S is None else len(S))
    if S is None or len(S) < 10:
        log("BLOCKER: no demo states found; holding")
        return
    try:
        np.save(os.path.join(OUT, "demo_xyz.npy"), S)
    except Exception:
        pass
    info = None
    try:
        fmap, info = layout_mapping(path)
    except Exception as e:
        log("layout mapping failed", repr(e))
        fmap = None
    S_demo = S
    if fmap is not None:
        import layout as L
        S0 = S
        S = L.map_path(S0, fmap)
        log("mapped path: max shift", float(np.max(np.linalg.norm(S - S0, axis=1))))
    else:
        log("using raw demo path (no mapping)")
    try:
        dz = height_correction(path)
    except Exception as e:
        log("height correction failed", repr(e))
        dz = 0.0
    log("height correction dz", dz)
    if dz > LOW_MIN_DZ and fmap is not None and info is not None and "Qe" in info:
        try:
            vis = find_visits(S_demo, np.asarray(info["Qd"], float)) if "Qd" in info else []
            log("visits", vis)
            run_low_route(rb, S, dz, info, t0, vis)
        except Exception as e:
            import traceback
            log("low route crashed", repr(e), traceback.format_exc()[-800:])
        log("final", np.round(rb.state[:3], 4).tolist(), "ended", rb.ended, "complete", rb.complete,
            "time", round(time.time() - t0, 1))
        return
    if dz < -0.01:
        # longer stick than in the video: raise the route (always collision-safe)
        z_hi, z_lo = S[0, 2], S[:, 2].min()
        w = np.clip((z_hi - S[:, 2]) / max(z_hi - z_lo, 1e-3), 0, 1)
        S = S.copy()
        S[:, 2] = S[:, 2] - dz * w
        log("raised route by", -dz)
    try:
        np.save(os.path.join(OUT, "target_xyz.npy"), S)
    except Exception:
        pass
    n = len(S)
    i = 0
    errs = []
    fails = 0
    while i < n - 1 and not rb.ended and fails < 20:
        if time.time() - t0 > WALL_LIMIT - 200:
            log("wall time guard hit at", i)
            break
        rem = rb.remaining if rb.remaining is not None else 10 ** 6
        stride = 1
        if rem < (n - 1 - i) + 20:
            stride = 2
        tgt = S[min(i + LEAD * stride, n - 1)]
        mm = rb.step([move_row(rb.state[:3], tgt)])
        if mm is None and not rb.ended:
            fails += 1
            continue
        i += stride
        errs.append(float(np.linalg.norm(rb.state[:3] - S[min(i, n - 1)])))
        if i % 50 == 0:
            log(f"i={i} err={errs[-1]:.4f} rem={rb.remaining} t={time.time()-t0:.0f}")
    if errs:
        log("tracking mean err", np.mean(errs), "max", np.max(errs), "after", i)
    k = 0
    while not rb.ended and k < 40 and (rb.remaining or 1) > 1:
        rb.step([move_row(rb.state[:3], S[-1])])
        k += 1
    log("final", np.round(rb.state[:3], 4).tolist(), "target", np.round(S[-1], 4).tolist(),
        "ended", rb.ended, "complete", rb.complete, "time", round(time.time() - t0, 1))
