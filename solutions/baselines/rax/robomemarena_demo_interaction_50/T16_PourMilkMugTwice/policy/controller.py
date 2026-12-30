"""T16_PourMilkMugTwice controller.

Pipeline (each step verified; failures escalate, never crash):
  PERCEIVE  agentview depth -> milk, mug, drainer blobs          fail -> move arm aside, retry (3x)
  REFINE    hover over milk, wrist depth -> carton centre/yaw/top  fail -> use agentview estimate
  GRASP     descend to top-GRASP_DEPTH, close, lift, check gap     fail -> reopen, re-perceive, retry (3x)
  POUR x2   over mug: tilt POUR_DEG about world +x, hold, upright  each pour checks the finger gap
  EXTRA     if no task_complete: more pours with bigger tilt / longer hold
  DRAINER   fallback: place carton in drainer and release
Returns only when task_complete, episode ended, or every rung is exhausted.
"""
import os, sys, time, json, traceback
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception import parse_obs, cloud
from scene import blobs
from robot import Robot

VERSION = "v5"
# Tunables (tested range / evidence)
HOVER_ABOVE_TOP = 0.15      # hover height above carton top for wrist look
GRASP_DEPTH = 0.04          # fingertips this far below carton top (ep1: palm touches top here)
CARRY_Z_ABOVE_TABLE = 0.30  # transit height of EE above table (ep1: 0.72 abs, table 0.43)
POUR_DEG = 110.0            # ep1: 100 and 110 both counted
POUR_Z_ABOVE_MUG = 0.13     # EE height above mug rim while tilted (ep1: 0.686-0.56 = 0.126)
POUR_OFFSET = 0.03          # grip point shifted back along approach so carton centre is over mug
POUR_HOLD = 40              # steps held at full tilt (completion needs ~32 tilted steps; tilt-in adds ~20)
DOWN = Rot.from_rotvec([np.pi, 0, 0])

LOGF = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        if LOGF:
            LOGF.write(s + "\n"); LOGF.flush()
    except Exception:
        pass


def down_yaw(psi):
    return Rot.from_rotvec([0, 0, psi]) * DOWN


# ---------------------------------------------------------------- perception
def detect_objects(obs):
    bs, tz, P = blobs(obs)
    cands = []
    for b in bs:
        ext = np.array([b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]])
        b["ext"] = ext
        if b["height"] > 0.22 or b["height"] < 0.04:
            continue
        cands.append(b)
    drainer = [b for b in cands if ext_max(b) > 0.15]
    small = [b for b in cands if ext_max(b) <= 0.15]
    milk = [b for b in small if ext_max(b) < 0.075 and 0.08 < b["height"] < 0.18]
    mug = [b for b in small if ext_max(b) >= 0.075 and 0.07 < b["height"] < 0.18]
    res = {"tz": tz}
    for b in cands:
        log("  blob n=%d h=%.3f ext=%s c=(%.3f,%.3f) rgb=%s" % (b["n"], b["height"], b["ext"].round(3),
            (b["xmin"] + b["xmax"]) / 2, (b["ymin"] + b["ymax"]) / 2, b["rgb"].round()))
    if milk:
        m = max(milk, key=lambda b: b["n"])
        res["milk"] = dict(xy=np.array([(m["xmin"] + m["xmax"]) / 2, (m["ymin"] + m["ymax"]) / 2]),
                           top=m["zmax"], n=m["n"])
    if mug:
        g = max(mug, key=lambda b: b["n"])
        pts = g["pts"]
        rim = pts[pts[:, 2] > g["zmax"] - 0.015]
        c = (rim[:, :2].min(0) + rim[:, :2].max(0)) / 2
        res["mug"] = dict(xy=c, top=g["zmax"], n=g["n"])
    if drainer:
        d = max(drainer, key=lambda b: b["n"])
        res["drainer"] = dict(xy=np.array([(d["xmin"] + d["xmax"]) / 2, (d["ymin"] + d["ymax"]) / 2]),
                              top=d["zmax"])
    return res


def ext_max(b):
    return float(max(b["ext"]))


def wrist_refine_milk(obs, est_xy, tz):
    """Carton centre, yaw and top from a top-down wrist view."""
    P = cloud(obs, "wrist")
    z = P[..., 2]
    d = np.linalg.norm(P[..., :2] - est_xy[None, None, :], axis=-1)
    m = (z > tz + 0.03) & (z < tz + 0.20) & (d < 0.08)
    pts = P[m]
    if len(pts) < 50:
        return None
    top = float(np.percentile(pts[:, 2], 98))
    upper = pts[pts[:, 2] > tz + 0.06]
    if len(upper) < 30:
        return None
    rect = cv2.minAreaRect(upper[:, :2].astype(np.float32))
    (cx, cy), (w, h), ang = rect
    psi = np.deg2rad(ang)
    psi = (psi + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return dict(xy=np.array([cx, cy]), top=top, yaw=float(psi), wh=(w, h), n=len(pts))


# ---------------------------------------------------------------- steps
def perceive(R):
    for attempt in range(3):
        o = R.observe()
        res = detect_objects(o)
        log("perceive attempt", attempt, {k: (v if k == "tz" else {kk: (np.round(vv, 3).tolist() if isinstance(vv, np.ndarray) else round(float(vv), 3)) for kk, vv in v.items()}) for k, v in res.items()})
        if "milk" in res and "mug" in res:
            return res
        # move arm aside (toward -x, high) to clear occlusion
        side = [-0.25, 0.25 * (1 if attempt % 2 == 0 else -1), 0.80]
        R.goto(side, rot=DOWN, grip=-1, max_steps=60)
    return res


def grasp_milk(R, scene):
    tz = scene["tz"]
    est = scene["milk"]["xy"].copy()
    top = scene["milk"]["top"]
    for attempt in range(4):
        R.goto([est[0], est[1], top + HOVER_ABOVE_TOP], rot=DOWN, grip=-1, max_steps=80)
        R.hold(3)
        o = R.observe()
        ref = wrist_refine_milk(o, est, tz)
        psi = 0.0
        if ref is not None:
            log("wrist refine", ref["xy"].round(3), "top %.3f yaw %.1fdeg wh %s n %d" % (ref["top"], np.degrees(ref["yaw"]), np.round(ref["wh"], 3), ref["n"]))
            if np.linalg.norm(ref["xy"] - est) < 0.06:
                est = ref["xy"]; top = ref["top"]; psi = ref["yaw"]
        else:
            log("wrist refine failed")
        rot = down_yaw(psi)
        R.goto([est[0], est[1], top + 0.06], rot=rot, grip=-1, max_steps=60)
        R.goto([est[0], est[1], top - GRASP_DEPTH], rot=rot, grip=-1, max_steps=40, gain=0.6)
        R.set_grip(1, 15)
        gap = R.finger
        log("closed, gap %.4f pos %s" % (gap, R.pos.round(3)))
        R.goto([R.pos[0], R.pos[1], tz + CARRY_Z_ABOVE_TABLE], rot=rot, max_steps=60)
        R.hold(5)
        gap = R.finger
        log("lifted, gap %.4f pos %s" % (gap, R.pos.round(3)))
        if 0.03 < gap < 0.075:
            return True, psi
        log("grasp failed (gap) attempt", attempt)
        R.set_grip(-1, 10)
        o = R.observe()
        sc = detect_objects(o)
        if "milk" in sc:
            est = sc["milk"]["xy"]; top = sc["milk"]["top"]
        if R.ended:
            break
    return False, 0.0


POUR_YAW = 0.0  # gripper world yaw while pouring. Carton grasped at its own yaw psi (|psi|<45deg) so
                # pouring at yaw 0 restores carton canonical yaw ~0. Pours with carton yaw 35deg did NOT count (eps 9,10).


def pour(R, scene, psi, deg, hold, idx, yaw=POUR_YAW, sign=1.0, axis=(1.0, 0.0, 0.0)):
    tz = scene["tz"]
    mxy = scene["mug"]["xy"]; mtop = scene["mug"]["top"]
    up = down_yaw(yaw)
    R.goto([mxy[0], mxy[1], max(mtop + 0.16, tz + CARRY_Z_ABOVE_TABLE)], rot=up, max_steps=100, rtol=0.04)
    tilt = Rot.from_rotvec(sign * np.deg2rad(deg) * np.asarray(axis, float)) * up
    appr = tilt.apply([0, 0, 1])
    g = np.array([mxy[0], mxy[1], mtop + POUR_Z_ABOVE_MUG]) - POUR_OFFSET * appr
    R.goto(g, rot=tilt, max_steps=100, max_w=0.6, rtol=0.04)
    log("pour %d at %s tilt-target %.0f yaw %.0f sign %+.0f axis %s gap %.4f step %d" % (idx, R.pos.round(3), deg, np.degrees(yaw), sign, axis, R.finger, R.n_steps))
    for _ in range(hold // 5):
        if R.ended:
            break
        R.hold(5)
    if R.complete or R.ended:
        return
    R.goto([mxy[0], mxy[1], max(mtop + 0.16, tz + CARRY_Z_ABOVE_TABLE)], rot=up, max_steps=100, max_w=0.6, rtol=0.03)
    if abs(yaw) > 0.1:
        R.goto([mxy[0], mxy[1], max(mtop + 0.16, tz + CARRY_Z_ABOVE_TABLE)], rot=down_yaw(0.0), max_steps=80,
               max_w=0.6, rtol=0.04)
    R.hold(5)
    log("pour %d done, upright, gap %.4f" % (idx, R.finger))


def place_in_drainer(R, scene, psi):
    if "drainer" not in scene:
        log("no drainer seen")
        return
    d = scene["drainer"]
    up = down_yaw(psi)
    R.goto([d["xy"][0], d["xy"][1], d["top"] + 0.20], rot=up, max_steps=120)
    R.goto([d["xy"][0], d["xy"][1], d["top"] + 0.10], rot=up, max_steps=60, gain=0.6)
    R.set_grip(-1, 15)
    R.goto([d["xy"][0], d["xy"][1], d["top"] + 0.25], rot=up, max_steps=60)


def holding(R):
    return R.grip > 0 and 0.03 < R.finger < 0.075


def run(R, st):
    if R.state is None:
        R.step([[0, 0, 0, 0, 0, 0, R.grip]])
    if st.get("scene") is None:
        scene = perceive(R)
        if "milk" not in scene or "mug" not in scene:
            log("perception failed; scene keys", list(scene))
            st["fatal"] = True
            return
        st["scene"] = scene
    scene = st["scene"]
    if not holding(R):
        if R.grip > 0:
            R.set_grip(-1, 10)
            R.goto([R.pos[0], R.pos[1], scene["tz"] + CARRY_Z_ABOVE_TABLE], rot=DOWN, max_steps=60)
            o = R.observe()
            sc = detect_objects(o)
            if "milk" in sc:
                scene["milk"] = sc["milk"]
        ok, psi = grasp_milk(R, scene)
        st["grasp_tries"] = st.get("grasp_tries", 0) + 1
        if not ok:
            log("grasp failed after retries")
            if st["grasp_tries"] >= 2:
                st["fatal"] = True
            return
        st["psi"] = psi
    psi = st.get("psi", 0.0)
    # (tilt deg, hold, tilt sign, gripper yaw). Tilt about world x.
    # Rule fitted on eps 1-16: complete when >=2 tilt events (>40deg, any orientation) happened AND the current
    # pour is 'valid' for ~30 steps: carton heading within ~+-30deg of its natural heading (intrinsic XYZ euler
    # ~[>40, 0, ~0]); tilt about world +x or -x. y-axis tilts and heading 35/90/180 never counted.
    # First two = canonical (all natural layouts have heading ~0; small yaw is undone by grasping at the
    # carton yaw and pouring at gripper yaw 0). Fallbacks for a carton at heading ~+-90: gripper yaw -+90.
    h = POUR_HOLD
    plan = [(POUR_DEG, h, 1.0, 0.0), (POUR_DEG, h, 1.0, 0.0),
            (POUR_DEG, h, 1.0, np.pi / 2), (POUR_DEG, h, 1.0, -np.pi / 2),
            (POUR_DEG, h, -1.0, 0.0)]
    while st.get("pours", 0) < len(plan):
        if R.complete or R.ended:
            return
        if not holding(R):
            log("carton lost before pour", st.get("pours", 0), "gap %.4f" % R.finger)
            return  # caller re-enters run(): regrasp
        if R.remaining is not None and R.remaining < 200:
            log("few steps left; stop pouring")
            break
        deg, hold, sign, yaw = plan[st.get("pours", 0)]
        pour(R, scene, psi, deg, hold, st.get("pours", 0), yaw=yaw, sign=sign)
        st["pours"] = st.get("pours", 0) + 1
    if R.complete or R.ended:
        return
    place_in_drainer(R, scene, psi)
    st["fatal"] = True


def main(ctx):
    global LOGF
    os.makedirs("/workspace/output", exist_ok=True)
    try:
        LOGF = open("/workspace/output/controller_log.txt", "a")
    except Exception:
        LOGF = None
    t0 = time.time()
    log("controller", VERSION, "start")
    R = Robot(ctx, log=log)
    st = {}
    for attempt in range(6):
        if R.complete or R.ended or st.get("fatal"):
            break
        try:
            run(R, st)
        except Exception:
            log("EXCEPTION", traceback.format_exc())
            if R.ended:
                break
            try:
                R.hold(5)
            except Exception:
                log("hold failed", traceback.format_exc())
    log("controller end complete=%s ended=%s steps=%d wall=%.1f" % (R.complete, R.ended, R.n_steps, time.time() - t0))
