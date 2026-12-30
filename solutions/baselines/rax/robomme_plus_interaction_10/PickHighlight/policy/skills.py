import numpy as np
import scene
from robot import obs_pw, R_down

HOVER = 0.15


def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def locate_near(ob, xy, radius=0.05, cam="wrist"):
    cubes, buttons, pw = scene.parse_scene(ob, cam)
    best = None
    for c in cubes:
        d = np.linalg.norm(c["xy"] - xy)
        if d < radius and (best is None or d < best[0]):
            best = (d, c)
    if best is None:
        return None
    c = best[1]
    t = scene.cube_top(pw, c["pix"])
    if t is None:
        return None
    t["area"] = c["area"]
    return t


def press(robot, bxy, log=print, z_stop=0.026):
    robot.grip = 1.0
    robot.move_to([bxy[0], bxy[1], 0.10], yaw=0.0)
    robot.move_to([bxy[0], bxy[1], 0.06], yaw=0.0, vmax=0.4)
    zmin = 1.0
    for i in range(30):
        ob = robot.step([[(bxy[0] - robot.ob.pos[0]) / 0.05, (bxy[1] - robot.ob.pos[1]) / 0.05, -0.3, 0, 0, 0, 1.0]])
        zmin = min(zmin, ob.pos[2])
        if ob.pos[2] < z_stop:
            break
    log("press: zmin %.4f at step %s" % (zmin, robot.ob.step_id))
    robot.move_to([bxy[0], bxy[1], 0.10], yaw=0.0)
    return zmin


def pick(robot, xy, log=print, yaw_hint=None):
    """Pick cube near xy. Returns (ok, final xy)"""
    robot.grip = -1.0
    robot.move_to([xy[0], xy[1], HOVER], yaw=robot.ob.yaw if yaw_hint is None else yaw_hint)
    t = None
    for k in range(3):
        t = locate_near(robot.ob, xy)
        if t is None:
            log("pick: cube not found near %s" % np.round(xy, 3))
            return False, xy
        xy = t["xy"]
        yaw = wrap90(t["yaw"]) if t["yaw"] is not None else 0.0
        # prefer yaw nearest current
        log("pick: refine %d xy %s yaw %.1f deg n %d" % (k, np.round(xy, 4), np.degrees(yaw), t["n"]))
        if np.linalg.norm(robot.ob.pos[:2] - xy) < 0.004:
            break
        robot.move_to([xy[0], xy[1], HOVER], yaw=yaw)
    robot.move_to([xy[0], xy[1], 0.07], yaw=yaw, vmax=0.5)
    robot.move_to([xy[0], xy[1], 0.02], yaw=yaw, vmax=0.25, max_steps=40)
    robot.set_grip(1.0, 8)
    robot.move_to([xy[0], xy[1], HOVER], yaw=yaw, vmax=0.5)
    f = robot.ob.fingers
    log("pick: fingers %s" % np.round(f, 4))
    return bool(0.012 < f.sum() < 0.07), xy, yaw


def place(robot, xy, yaw, log=print):
    robot.move_to([xy[0], xy[1], 0.08], yaw=yaw)
    robot.move_to([xy[0], xy[1], 0.025], yaw=yaw, vmax=0.25, max_steps=40)
    robot.set_grip(-1.0, 8)
    robot.move_to([xy[0], xy[1], HOVER], yaw=yaw, vmax=0.5)
