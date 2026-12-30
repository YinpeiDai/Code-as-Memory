"""T01 cookies + tomato sauce -> same basket.

Pipeline (step -> exits):
  PERCEIVE   ok -> PICK(cookies) | missing -> move arm aside, re-perceive (3x) -> give up (best effort)
  PICK(obj)  ok(holding) -> PLACE | fail -> re-perceive & retry (<=4)
  PLACE      ok -> next object | dropped outside -> PERCEIVE & PICK again
  done when episode_ended / task_complete.
"""
import os, time, traceback
import numpy as np
import percept
from robot import Robot, move_to, gripper, wrap_yaw, cur_yaw, near_yaw, log

VERSION = "v6"
T0 = time.time()
# exploration-only fault injection; formal/rehearsal set no env var
FAULT = os.environ.get("BASKET_FAULT", "")
FAULT_USED = set()

COOKIE_GRASP_DZ = 0.004    # EE above table for flat box (ep1 ok 0.435 w/ table 0.431)
CAN_GRASP_DZ = 0.037       # EE above table for can (ep1 ok)
HOVER_DZ = 0.17            # wrist-inspection height above table
CARRY_Z_MIN = 0.65         # absolute carry height (basket rim ~0.567)
PLACE_COOKIE_DZ = 0.045    # EE above rim at release
PLACE_CAN_DZ = 0.065
HOLD_MIN = 0.012
CAN_CLEAR_M = 0.12          # can closer than this to a basket -> rotate hand (ep7 stall at 5cm)           # finger gap (sum) => holding
BASE_XY = np.array([-0.62, 0.0])
WALL_LIMIT_S = 3900  # episode_timeout_seconds 4500 incl. startup
HOME = [-0.06, 0.0, 0.67]   # start pose region; restores normal arm configuration (ep2)

def finger_gap(rb):
    s = rb.last["state"]
    return float(s[6] - s[7])

def go_home(rb, grip=-1):
    if rb.pos[2] < 0.62:
        move_to(rb, [rb.pos[0], rb.pos[1], 0.66], yaw=None, grip=grip, max_steps=60)
    r = move_to(rb, HOME, yaw=0.0, grip=grip, max_steps=200, chunk=6)
    log(f"go_home {r}")
    if not r["ok"] and r["err"] > 0.05 and not rb.ended:
        # fallback (ep11 stall from (0.19,0,0.72)): go low and halfway first
        mid = (rb.pos + np.array(HOME)) / 2
        r1 = move_to(rb, [mid[0], mid[1], 0.60], yaw=0.0, grip=grip, max_steps=120, chunk=6)
        r = move_to(rb, HOME, yaw=0.0, grip=grip, max_steps=200, chunk=6)
        log(f"go_home fallback mid={r1} final={r}")
    return r

def perceive(rb, cam="agentview"):
    tz, res = percept.scene(rb.last, cam)
    return tz, res

def full_scene(rb):
    """Perceive from agentview; if cookies/can/baskets missing, move arm aside and retry."""
    rb.observe()
    if np.linalg.norm(rb.pos - np.array(HOME)) > 0.06:
        go_home(rb)
    tz, res = perceive(rb)
    log(f"[{VERSION}] t={time.time()-T0:.0f}s step_rem={rb.remaining} table={tz:.3f}\n" + percept.describe(res))
    return tz, res

def wrist_refine(rb, kind, xy_guess, tz):
    """At hover pose, use wrist depth to refine target xy (and yaw for cookies)."""
    try:
        rb.observe()
        P = percept.points(rb.last, "wrist")
        cl = percept.clusters(P, tz, zmax=0.12, min_px=30)
        res = percept.classify(cl, tz)
        cands = res["cookies"] if kind == "cookies" else res["cans"]
        cands = [c for c in cands if np.linalg.norm(c["center"] - xy_guess) < 0.08]
        if not cands:
            log(f"wrist_refine {kind}: none near guess"); return None
        c = min(cands, key=lambda c: np.linalg.norm(c["center"] - xy_guess))
        log(f"wrist_refine {kind}: center={c['center'].round(3)} h={c['h']:.3f}" +
            (f" yaw={c['yaw']:.2f} long={c['long']:.3f} short={c['short']:.3f}" if 'yaw' in c else ""))
        return c
    except Exception:
        log("wrist_refine error", traceback.format_exc()); return None

def bbox_dist(xy, b):
    dx = max(b["xmin"] - xy[0], 0, xy[0] - b["xmax"])
    dy = max(b["ymin"] - xy[1], 0, xy[1] - b["ymax"])
    return float(np.hypot(dx, dy))

def neutral_yaw(xy):
    """Hand yaw of a radial reach from the base (yaw 0 at HOME)."""
    return float(np.arctan2(xy[1] - BASE_XY[1], xy[0] - BASE_XY[0]))

def equiv_yaw(target, xy, flip=False):
    """Gripper-equivalent (mod pi) yaw closest to the neutral yaw at xy; flip -> the other one."""
    ref = neutral_yaw(xy)
    a = ref + wrap_yaw(target - ref)
    if flip:
        a = a - np.pi if a > ref else a + np.pi
    return a

def can_yaw(xy, baskets, alt=False):
    """Hand is wide along its finger axis (EE y): point EE x at the nearest basket if close."""
    t = neutral_yaw(xy)
    if baskets:
        b = min(baskets, key=lambda b: bbox_dist(xy, b))
        if bbox_dist(xy, b) < CAN_CLEAR_M:
            d = b["center"] - xy
            t = float(np.arctan2(d[1], d[0]))
    if alt:
        t += np.pi / 2
    return equiv_yaw(t, xy)

def pick(rb, kind, target, tz, baskets=(), alt=False):
    xy = np.array(target["center"], float)
    yaw = equiv_yaw(target["yaw"], xy, flip=alt) if kind == "cookies" else can_yaw(xy, baskets, alt)
    hz = tz + HOVER_DZ
    # lift first if low
    if rb.pos[2] < tz + 0.12:
        move_to(rb, [rb.pos[0], rb.pos[1], tz + 0.2], yaw=None, grip=-1, max_steps=60)
    r = move_to(rb, [xy[0], xy[1], hz], yaw=yaw, grip=-1, max_steps=200, chunk=6)
    log(f"pick {kind}: hover {r}")
    c = wrist_refine(rb, kind, xy, tz)
    if c is not None:
        xy = c["center"]
        if kind == "cookies":
            yaw = equiv_yaw(c["yaw"], xy, flip=alt)
        else:
            yaw = can_yaw(xy, baskets, alt)
    r = move_to(rb, [xy[0], xy[1], hz], yaw=yaw, grip=-1, max_steps=100)
    log(f"pick {kind}: aligned yaw={yaw:.2f} {r}")
    if r.get("rerr", 1.0) > 0.06 or r["err"] > 0.015:
        return {"ok": False, "why": "could not align at hover", "blocked": True}
    gz = tz + (COOKIE_GRASP_DZ if kind == "cookies" else CAN_GRASP_DZ)
    if FAULT == f"miss_{kind}" and kind not in FAULT_USED:
        FAULT_USED.add(kind); gz += 0.03; log("FAULT: grasp too high")
    pre = tz + (0.04 if kind == "cookies" else 0.10)
    move_to(rb, [xy[0], xy[1], pre], yaw=yaw, grip=-1, max_steps=80)
    r = move_to(rb, [xy[0], xy[1], gz], yaw=yaw, grip=-1, max_steps=40, gain=8, tol=0.005)
    log(f"pick {kind}: descend {r} pos={rb.pos.round(3)}")
    if r["err"] > 0.015:
        move_to(rb, [xy[0], xy[1], hz], yaw=yaw, grip=-1, max_steps=60)
        return {"ok": False, "why": "descent blocked", "blocked": True}
    gripper(rb, 1.0, 20)
    g = finger_gap(rb)
    log(f"pick {kind}: closed gap={g:.4f}")
    if g < HOLD_MIN:
        gripper(rb, -1.0, 10)
        move_to(rb, [xy[0], xy[1], hz], yaw=yaw, grip=-1, max_steps=60)
        return {"ok": False, "why": f"empty gap {g:.4f}"}
    move_to(rb, [xy[0], xy[1], max(CARRY_Z_MIN, tz + 0.22)], yaw=yaw, grip=1, max_steps=80, chunk=6)
    g = finger_gap(rb)
    log(f"pick {kind}: lifted gap={g:.4f} pos={rb.pos.round(3)}")
    if g < HOLD_MIN:
        return {"ok": False, "why": f"lost after lift gap {g:.4f}"}
    return {"ok": True, "gap": g}

def place(rb, kind, basket, tz):
    bxy = basket["center"]; rim = basket["rim_z"]
    carry = max(CARRY_Z_MIN, rim + 0.10) if kind == "can" else max(CARRY_Z_MIN, rim + 0.08)
    move_to(rb, [rb.pos[0], rb.pos[1], carry], yaw=None, grip=1, max_steps=60)
    r = move_to(rb, [bxy[0], bxy[1], carry], yaw=0.0, grip=1, max_steps=250, chunk=6)
    log(f"place {kind}: over basket {r} gap={finger_gap(rb):.4f}")
    if not r["ok"] and not rb.ended and r["err"] > 0.02:
        go_home(rb, grip=1)
        r = move_to(rb, [bxy[0], bxy[1], carry], yaw=0.0, grip=1, max_steps=250, chunk=6)
        log(f"place {kind}: over basket retry {r}")
    if finger_gap(rb) < HOLD_MIN:
        return {"ok": False, "why": "lost object in transport"}
    if rb.ended:
        return {"ok": True}
    dz = PLACE_COOKIE_DZ if kind == "cookies" else PLACE_CAN_DZ
    move_to(rb, [bxy[0], bxy[1], rim + dz], yaw=None, grip=1, max_steps=60, gain=8)
    if rb.ended:
        return {"ok": True}
    gripper(rb, -1.0, 12)
    if rb.ended:
        return {"ok": True}
    move_to(rb, [bxy[0], bxy[1], carry + 0.03], yaw=None, grip=-1, max_steps=60)
    return {"ok": True}

def in_basket(c, basket, margin=0.0):
    b = basket
    return (b["xmin"] - margin < c["center"][0] < b["xmax"] + margin and
            b["ymin"] - margin < c["center"][1] < b["ymax"] + margin)

def main(ctx):
    global T0
    T0 = time.time()
    rb = Robot(ctx)
    log(f"[{VERSION}] start")
    basket = None
    done = {"cookies": False, "can": False}
    attempts = {"cookies": 0, "can": 0}
    misses = {}
    blocked = {}
    loops = 0
    while not rb.ended and loops < 30:
        loops += 1
        if time.time() - T0 > WALL_LIMIT_S:
            log('wall guard hit'); break
        try:
            tz, res = full_scene(rb)
            if rb.ended:
                break
            if not res["baskets"]:
                log("no basket seen")
                go_home(rb); time.sleep(0.5)
                continue
            if basket is None:
                basket = min(res["baskets"], key=lambda b: np.linalg.norm(b["center"] - BASE_XY))
                log(f"chosen basket center={basket['center'].round(3)} rim={basket['rim_z']:.3f}")
            else:
                # re-associate chosen basket in the new perception
                bb = min(res["baskets"], key=lambda b: np.linalg.norm(b["center"] - basket["center"]))
                if np.linalg.norm(bb["center"] - basket["center"]) < 0.08:
                    basket = bb
            kind = "cookies" if not done["cookies"] else "can"
            objs = [c for c in res["cookies" if kind == "cookies" else "cans"] if not in_basket(c, basket, 0.01)]
            # ignore anything inside any basket
            objs = [c for c in objs if not any(in_basket(c, b, 0.0) for b in res["baskets"])]
            if not objs:
                log(f"{kind} not found on table")
                if kind == "cookies" and attempts["cookies"] > 0:
                    # probably already in basket
                    done["cookies"] = True; continue
                misses[kind] = misses.get(kind, 0) + 1
                if kind == "cookies" and misses[kind] >= 2:
                    log("cookies never found -> proceed to can"); done["cookies"] = True
                go_home(rb)
                continue
            target = objs[0]
            attempts[kind] += 1
            r = pick(rb, kind, target, tz, res["baskets"], alt=blocked.get(kind, 0) % 2 == 1)
            if r.get("blocked"):
                blocked[kind] = blocked.get(kind, 0) + 1
            log(f"pick result {kind} #{attempts[kind]}: {r}")
            if rb.ended:
                break
            if not r["ok"]:
                continue
            r = place(rb, kind, basket, tz)
            log(f"place result {kind}: {r} ended={rb.ended}")
            if kind == "cookies":
                done["cookies"] = True  # verified next loop (cookies still on table -> retried)
            # after placing can, loop re-perceives; if episode not ended, can will be retried
            if kind == "cookies":
                # verify cookies left the table at next perception
                tz2, res2 = full_scene(rb)
                left = [c for c in res2["cookies"] if not any(in_basket(c, b, 0.0) for b in res2["baskets"])]
                if left:
                    log("cookies still on table after place -> retry")
                    done["cookies"] = False
        except Exception:
            log("main loop error:", traceback.format_exc())
            try:
                rb.observe()
            except Exception:
                time.sleep(1.0)
    log(f"[{VERSION}] end ended={rb.ended} complete={rb.complete} t={time.time()-T0:.0f}s remaining={rb.remaining}")
