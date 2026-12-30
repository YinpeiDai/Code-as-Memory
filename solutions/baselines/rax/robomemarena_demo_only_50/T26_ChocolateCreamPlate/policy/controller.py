"""T26 ChocolateCreamPlate controller: pick the chocolate box, then the cream box, from plate1
and place both on plate2.  Built offline from 50 expert demonstrations (no simulator access).
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import obsparse as op  # noqa: E402
import perception as pc  # noqa: E402
from motion import (ROT_GRASP, ROT_PLACE, EpisodeOver, Robot, hold, move_to)  # noqa: E402

Z_HIGH = 0.70
Z_GRASP = {"choc": 0.450, "cream": 0.437}
Z_PLACE = 0.510
HOME = np.array([-0.04, 0.0, Z_HIGH])
GAP_EMPTY = 0.012  # finger gap below this after closing = nothing grasped


class Logger:
    def __init__(self):
        self.lines = []
        self.path = None
        for d in ("/workspace/output", str(HERE / "_out")):
            try:
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, "controller_log.txt")
                open(p, "a").close()
                self.path = p
                break
            except Exception:
                continue
        self.t0 = time.time()

    def __call__(self, msg):
        line = "[%7.1fs] %s" % (time.time() - self.t0, msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.path:
            try:
                with open(self.path, "a") as f:
                    f.write(line + "\n")
            except Exception:
                pass


def save_json(name, obj):
    try:
        with open(os.path.join("/workspace/output", name), "w") as f:
            json.dump(obj, f, default=str)
    except Exception:
        pass


def perceive(robot, per, log, name, key, tries=2):
    for k in range(tries):
        res = robot.observe()
        t, info = per.locate(res, name, key)
        log("perceive %s (%s): %s -> %s" % (name, key, info, None if t is None else np.round(t, 4)))
        if t is not None:
            return t
    return None


def pick(robot, log, name, gxy):
    """Approach, descend, close, lift. Returns True if something is in the gripper."""
    gx, gy = float(gxy[0]), float(gxy[1])
    move_to(robot, np.array([gx, gy, Z_HIGH]), ROT_GRASP, -1, kp=0.35, kr=1.0, tol=0.004, rtol=0.035,
            max_steps=130, tag="approach-" + name)
    # final alignment above the object (tight)
    move_to(robot, np.array([gx, gy, Z_HIGH - 0.02]), ROT_GRASP, -1, kp=0.3, kr=1.0, tol=0.003, rtol=0.03,
            max_steps=30, tag="align-" + name)
    move_to(robot, np.array([gx, gy, Z_GRASP[name]]), ROT_GRASP, -1, kp=0.25, kr=1.0, tol=0.003, rtol=0.05,
            max_steps=120, stall_window=8, stall_eps=0.001, stall_after=0.03, tag="descend-" + name)
    g = hold(robot, 1, 40, trot=ROT_GRASP, until_fingers_settle=True, min_n=28)
    log("closed on %s gap=%s z=%.4f" % (name, g, robot.pos[2]))
    hold(robot, 1, 4, trot=ROT_GRASP)
    move_to(robot, np.array([robot.pos[0], robot.pos[1], Z_HIGH - 0.01]), ROT_GRASP, 1, kp=0.35, kr=1.0,
            tol=0.01, rtol=0.2, max_steps=90, tag="lift-" + name)
    g = robot.gap()
    log("after lift gap=%s" % g)
    return g is None or g > GAP_EMPTY


def place(robot, log, name, pxy):
    px, py = float(pxy[0]), float(pxy[1])
    move_to(robot, np.array([px, py, Z_HIGH]), ROT_PLACE, 1, kp=0.35, kr=1.0, tol=0.004, rtol=0.035,
            max_steps=150, tag="transport-" + name)
    g = robot.gap()
    if g is not None and g < GAP_EMPTY:
        log("object lost during transport (gap=%.4f)" % g)
        return False
    move_to(robot, np.array([px, py, Z_HIGH - 0.02]), ROT_PLACE, 1, kp=0.3, kr=1.0, tol=0.003, rtol=0.03,
            max_steps=30, tag="align-place-" + name)
    move_to(robot, np.array([px, py, Z_PLACE]), ROT_PLACE, 1, kp=0.25, kr=1.0, tol=0.003, rtol=0.05,
            max_steps=100, stall_window=8, stall_eps=0.001, stall_after=0.04, tag="lower-" + name)
    hold(robot, -1, 14, trot=ROT_PLACE)
    move_to(robot, np.array([robot.pos[0], robot.pos[1], Z_HIGH - 0.01]), ROT_PLACE, -1, kp=0.35, kr=1.0,
            tol=0.01, rtol=0.2, max_steps=80, tag="retreat-" + name)
    return True


def go_home(robot, log):
    hold(robot, -1, 8)
    move_to(robot, np.array([robot.pos[0], robot.pos[1], Z_HIGH]), ROT_PLACE, -1, kp=0.35, tol=0.01, rtol=0.2,
            max_steps=60, tag="up")
    move_to(robot, HOME, ROT_PLACE, -1, kp=0.35, tol=0.01, rtol=0.1, max_steps=120, tag="home")


def transfer(robot, per, log, name, first_xy, plate_xy, retries=2):
    """Pick `name` (first target first_xy) and place on plate. Returns True if placed."""
    gxy = first_xy
    for attempt in range(retries + 1):
        if gxy is None:
            go_home(robot, log)
            gxy = perceive(robot, per, log, name, "cream0" if name == "cream" else "choc")
            if gxy is None:
                gxy = np.array(pc.DEFAULT_XY[name])
                log("using default xy for %s" % name)
        log("=== %s attempt %d target %s" % (name, attempt, np.round(gxy, 4)))
        ok = pick(robot, log, name, gxy)
        if not ok:
            log("grasp of %s failed" % name)
            gxy = None
            continue
        if place(robot, log, name, plate_xy):
            return True
        gxy = None
    return False


def run(ctx, log):
    per = pc.Perceiver(ctx, log)
    robot = Robot(ctx, log, pc.CAL["tcp0"])
    try:
        st = ctx.call("arena_status")
        metas = op.text_json(st)
        log("arena_status: %s" % json.dumps(metas)[:1500])
        save_json("arena_status.json", metas)
    except Exception as ex:
        log("arena_status failed: %s" % ex)
    res = robot.observe()
    metas = op.text_json(res)
    save_json("first_obs_meta.json", metas)
    log("first obs meta: %s" % json.dumps(metas)[:2500])
    log("first obs images: %s" % [(i, None if a is None else (a.shape, str(a.dtype)), h[:80])
                                  for i, a, h in op.images(res)])
    if robot.ended:
        log("episode already ended at start")
        return
    choc = plate = cream = None
    for name in ("choc", "plate", "cream"):
        t, info = per.locate(res, name, "cream0" if name == "cream" else name)
        log("initial %s: %s -> %s" % (name, info, None if t is None else np.round(t, 4)))
        if name == "choc":
            choc = t
        elif name == "plate":
            plate = t
        else:
            cream = t
    if plate is None:
        plate = perceive(robot, per, log, "plate", "plate")
    if plate is None:
        plate = np.array(pc.DEFAULT_XY["plate"])
        log("using default plate xy")
    if choc is None:
        choc = np.array(pc.DEFAULT_XY["choc"])
        log("using default choc xy")

    transfer(robot, per, log, "choc", choc, plate)
    # re-perceive cream from the post-place pose (calibrated for this view)
    c1 = perceive(robot, per, log, "cream", "cream1", tries=1)
    if c1 is None:
        c1 = cream
    transfer(robot, per, log, "cream", c1, plate)
    # idle a little so the scorer can register the final state
    for _ in range(10):
        hold(robot, -1, 3, trot=ROT_PLACE)


def main(ctx):
    log = Logger()
    log("controller start")
    try:
        run(ctx, log)
    except EpisodeOver:
        log("episode ended")
    except Exception:
        log("ERROR: %s" % traceback.format_exc())
    log("controller end")
