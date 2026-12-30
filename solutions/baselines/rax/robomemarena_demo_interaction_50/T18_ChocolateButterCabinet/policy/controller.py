"""T18 ChocolateButterCabinet controller.

Pick the chocolate and then the butter from the top of cabinet1 and place both on the
top of cabinet2. Observation-driven: cabinets from the agentview point cloud, items
from the wrist point cloud at a hover pose above the source cabinet.
"""
import os
import sys
import time
import json
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from perception import detect_cabinets, detect_items, plateau_z  # noqa: E402
from motion import Robot  # noqa: E402

OUT = "/workspace/output"
T0 = time.time()
WALL_BUDGET = 4400.0  # s after main() start; harness kills at 4500 incl. setup, stopping early never helps

HOVER_Z = 0.95        # wrist-camera survey height (TCP)
TRAVEL_Z = 0.84       # carry height
PRE_Z = 0.78          # pre-grasp height above item
GRASP_DZ = 0.013      # TCP above cabinet top at grasp
PLACE_DZ = 0.026      # TCP above cabinet top at release
CAM_DX = 0.04         # TCP offset so the wrist camera centres on the cabinet
PLACE_DY = 0.045      # chocolate at +dy, butter at -dy from target centre (away from/near source)


class EpisodeOver(Exception):
    pass


_logf = None


def log(*a):
    global _logf
    msg = "[%7.1fs] " % (time.time() - T0) + " ".join(str(x) for x in a)
    print(msg, flush=True)
    try:
        if _logf is None:
            os.makedirs(OUT, exist_ok=True)
            _logf = open(os.path.join(OUT, "controller_log.txt"), "a")
        _logf.write(msg + "\n")
        _logf.flush()
    except Exception:
        pass


def save_img(obs, name):
    try:
        from PIL import Image
        for cam in ("agentview", "wrist"):
            im = obs.rgb(cam)
            if im is not None:
                Image.fromarray(im).save(os.path.join(OUT, "%s_%s.png" % (name, cam)))
    except Exception:
        pass


def check(r):
    if r.ended:
        raise EpisodeOver()
    if time.time() - T0 > WALL_BUDGET:
        log("wall budget exhausted")
        raise EpisodeOver()


def goto(r, xyz, tol=0.004, max_calls=5):
    check(r)
    xyz = np.asarray(xyz, dtype=float)
    for _ in range(max_calls):
        check(r)
        err = np.linalg.norm(xyz - r.pos)
        if err < tol:
            return True
        n = int(np.clip(err / 0.010 + 10, 12, 70))
        rows = r.plan_rows(xyz, n=n)
        rows += [[0, 0, 0, 0, 0, 0, r.grip]] * 2
        r.step(rows)
    ok = np.linalg.norm(xyz - r.pos) < 2 * tol
    if not ok:
        log("goto: residual", np.round(xyz - r.pos, 4))
    return ok


def grip(r, g, steps=12):
    check(r)
    r.grip = float(g)
    r.step([[0, 0, 0, 0, 0, 0, r.grip]] * steps)
    return r.finger


def find_cabinets(r):
    """Return (src, dst) cabinet dicts from agentview."""
    for attempt in range(3):
        check(r)
        obs = r.observe()
        P = obs.cloud("agentview")
        cabs = detect_cabinets(P)
        log("cabinets:", [(round(c['cx'], 3), round(c['cy'], 3), round(c['zt'], 3), c['n']) for c in cabs])
        if len(cabs) >= 2:
            # pick the two largest, then decide source by items on top
            cabs = sorted(sorted(cabs, key=lambda c: -c['n'])[:2], key=lambda c: c['cy'])
            scores = []
            for c in cabs:
                pts = P.reshape(-1, 3)
                m = np.isfinite(pts[:, 2]) & (pts[:, 0] > c['x0']) & (pts[:, 0] < c['x1']) & \
                    (pts[:, 1] > c['y0']) & (pts[:, 1] < c['y1']) & \
                    (pts[:, 2] > c['zt'] + 0.012) & (pts[:, 2] < c['zt'] + 0.12)
                scores.append(int(m.sum()))
            log("item points on cabinets:", scores)
            # default: cabinet1 is the left (smaller y) one; override only on clear evidence
            src, dst = cabs[0], cabs[1]
            if scores[1] > 3 * max(scores[0], 5) and scores[1] > 30:
                src, dst = cabs[1], cabs[0]
                log("source cabinet is the right one by item evidence")
            return src, dst
        # move arm out of the way and retry
        goto(r, [r.pos[0] - 0.1, r.pos[1], 1.0])
    raise RuntimeError("cabinets not found")


def survey(r, cab, what):
    """Hover above cabinet, return (choc, butter, zt) from wrist cloud."""
    best = (None, None, cab['zt'])
    offsets = [(0.0, 0.0), (0.03, 0.0), (-0.03, 0.03), (-0.03, -0.03)]
    for k, (ox, oy) in enumerate(offsets):
        check(r)
        goto(r, [cab['cx'] - CAM_DX + ox, cab['cy'] + oy, HOVER_Z], tol=0.008)
        obs = r.observe()
        save_img(obs, "survey_%s_%d" % (what, k))
        P = obs.cloud("wrist")
        reg = ((cab['x0'] - 0.02, cab['x1'] + 0.02), (cab['y0'] - 0.02, cab['y1'] + 0.02))
        # refine top height from the wrist cloud inside the footprint
        zz = P[..., 2]
        inreg = (P[..., 0] > reg[0][0]) & (P[..., 0] < reg[0][1]) & (P[..., 1] > reg[1][0]) & (P[..., 1] < reg[1][1])
        zt = plateau_z(zz[inreg & np.isfinite(zz)], cab['zt'] - 0.03, cab['zt'] + 0.03, 0.002) or cab['zt']
        choc, butter = detect_items(P, obs.rgb("wrist"), zt, reg)
        log("survey %s #%d zt=%.4f choc=%s butter=%s" % (
            what, k, zt,
            None if choc is None else (np.round(choc['center'], 3).tolist(), choc['n']),
            None if butter is None else (np.round(butter['center'], 3).tolist(), butter['n'])))
        best = (choc, butter, zt)
        item = choc if what == "choc" else butter
        if item is not None:
            return best
    return best


def pick(r, src, what, attempts=3):
    for a in range(attempts):
        check(r)
        choc, butter, zt = survey(r, src, what)
        item = choc if what == "choc" else butter
        if item is None:
            log("pick %s: item not found on source" % what)
            return False, zt
        x, y = float(item['center'][0]), float(item['center'][1])
        # keep fingers clear of other item: no special handling needed (top-down grasp)
        grip(r, -1, 4) if r.finger < 0.07 else None
        goto(r, [x, y, PRE_Z], tol=0.005)
        goto(r, [x, y, zt + GRASP_DZ], tol=0.003)
        f = grip(r, 1, 12)
        log("pick %s attempt %d at (%.3f, %.3f, %.3f) finger=%.4f" % (what, a, x, y, r.pos[2], f))
        goto(r, [r.pos[0], r.pos[1], TRAVEL_Z], tol=0.01)
        f = r.finger
        held = 0.012 < f < 0.072
        log("after lift finger=%.4f held=%s" % (f, held))
        save_img(r.obs, "lifted_%s_%d" % (what, a))
        if held:
            return True, zt
        grip(r, -1, 8)
    return False, None


def place(r, dst, what, slot=0):
    # first placed item goes to the far (+dy) half, second to the near half
    dy = PLACE_DY if slot == 0 else -PLACE_DY
    # keep the item inside the top: clamp against the measured extents
    y = float(np.clip(dst['cy'] + dy, dst['y0'] + 0.035, dst['y1'] - 0.035))
    x = float(np.clip(dst['cx'], dst['x0'] + 0.05, dst['x1'] - 0.05))
    log("place %s at (%.3f, %.3f)" % (what, x, y))
    goto(r, [x, y, TRAVEL_Z], tol=0.006)
    goto(r, [x, y, dst['zt'] + PLACE_DZ + 0.03], tol=0.004)
    goto(r, [x, y, dst['zt'] + PLACE_DZ], tol=0.004)
    f = grip(r, -1, 10)
    log("released %s finger=%.4f pos=%s" % (what, f, np.round(r.pos, 3).tolist()))
    goto(r, [x, y, TRAVEL_Z], tol=0.01)
    save_img(r.obs, "placed_%s" % what)


def holding(r):
    return r.grip > 0 and 0.012 < r.finger < 0.072


def run(r, state):
    """Re-entrant pipeline. state keeps cabinets and what has been placed."""
    if r.obs is None:
        r.observe()
    if state.get('src') is None:
        obs = r.obs
        log("instruction:", obs.meta.get("instruction"), "state:", np.round(obs.state, 3).tolist())
        save_img(obs, "start")
        src, dst = find_cabinets(r)
        state['src'], state['dst'] = src, dst
        log("src", {k: round(v, 3) for k, v in src.items()}, "dst", {k: round(v, 3) for k, v in dst.items()})
    src, dst = state['src'], state['dst']
    # lift straight up first (the gripper may be low, near cabinet height)
    if r.pos[2] < TRAVEL_Z - 0.02:
        goto(r, [r.pos[0], r.pos[1], TRAVEL_Z], tol=0.01)
    for rnd in range(6):
        check(r)
        if holding(r):
            what = state.get('held', 'butter')
            log("round %d: holding %s -> place" % (rnd, what))
            place(r, dst, what, slot=len(state.get('placed', [])) % 2)
            state.setdefault('placed', []).append(what)
            continue
        if r.grip > 0:
            grip(r, -1, 8)
        choc, butter, _ = survey(r, src, "choc" if 'choc' not in state.get('placed', []) else "butter")
        if choc is not None:
            what = "choc"
        elif butter is not None:
            what = "butter"
        else:
            log("round %d: source cabinet empty; placed=%s" % (rnd, state.get('placed')))
            return True
        ok, _ = pick(r, src, what)
        if ok:
            state['held'] = what
            place(r, dst, what, slot=len(state.get('placed', [])) % 2)
            state.setdefault('placed', []).append(what)
        else:
            log("round %d: pick %s failed" % (rnd, what))
    return False


def main(ctx):
    global T0
    T0 = time.time()
    r = Robot(ctx, log=log)
    state = {}
    for attempt in range(4):
        try:
            done = run(r, state)
            log("run returned", done, "steps", r.steps)
            break
        except EpisodeOver:
            log("episode over")
            break
        except Exception as e:
            msg = str(e)
            if "Episode has ended" in msg or "episode_ended" in msg or r.ended:
                log("episode ended (tool):", msg[:200])
                break
            log("ERROR attempt %d" % attempt, repr(e)[:500])
            log(traceback.format_exc())
            try:
                time.sleep(2)
                r.observe()
                if r.obs.ended:
                    break
            except Exception as e2:
                log("observe after error failed", repr(e2)[:300])
                if "ended" in str(e2):
                    break
    log("exit; wall %.1fs" % (time.time() - T0))
