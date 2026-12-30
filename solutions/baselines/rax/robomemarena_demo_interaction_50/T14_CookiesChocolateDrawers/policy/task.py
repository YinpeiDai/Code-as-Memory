"""Task phases for T14 CookiesChocolateDrawers."""
import numpy as np
from motion import Robot, DOWN, SIDE, EpisodeEnded
from perception import world_cloud, locate_cabinet, handle_targets

COOKIE_NOMINAL = (0.22, -0.33)
CHOC_NOMINAL = (-0.228, -0.32)
TABLE_Z = 0.430
GRASP_Z = 0.433
TOP_PULL = 0.166      # drawer pull distance (m, along -y)
MID_PULL = 0.176


def locate_object(P, nominal, radius=0.08, zmin=TABLE_Z + 0.007):
    d = np.hypot(P[..., 0] - nominal[0], P[..., 1] - nominal[1])
    hi = (d < radius) & (P[..., 2] > zmin) & (P[..., 2] < TABLE_Z + 0.12)
    if hi.sum() < 15:
        return None
    zt = np.nanpercentile(P[hi][:, 2], 95)
    top = hi & (P[..., 2] > zt - 0.004)
    c = np.nanmean(P[top], axis=0)
    return dict(x=float(c[0]), y=float(c[1]), ztop=float(zt), n=int(top.sum()))


def perceive(robot, log=print):
    meta, imgs = robot.observe()
    P = world_cloud(meta, imgs, 'agentview')
    rgb = imgs[('agentview', 'rgb')]
    cab = locate_cabinet(rgb, P)
    cookie = locate_object(P, COOKIE_NOMINAL)
    choc = locate_object(P, CHOC_NOMINAL)
    log('perceive cab=%s cookie=%s choc=%s' % (cab, cookie, choc))
    return dict(cab=cab, cookie=cookie, choc=choc, P=P, rgb=rgb)


def grasp_handle_and_slide(robot, handle, dy, z_approach_from=None, log=print, label=''):
    """Approach handle from -y with SIDE orientation, grasp, slide by dy along y, release, back off."""
    h = np.asarray(handle, dtype=float)
    pre = h + np.array([0, -0.09, 0])
    robot.grip = -1.0
    robot.move_to(pre, SIDE, tol=0.006, rtol=0.05, label=label + ' pre')
    robot.move_to(h, SIDE, tol=0.003, rtol=0.03, vmax=0.5, label=label + ' grasp')
    robot.hold(+1, 12)
    end = h + np.array([0, dy, 0])
    ok_slide = robot.move_to(end, SIDE, tol=0.004, rtol=0.05, vmax=0.35, gain=1.2, max_steps=150, label=label + ' slide')
    slid = robot.pos[1] - h[1]
    robot.hold(-1, 8)
    back = robot.pos + np.array([0, -0.08, 0])
    robot.move_to(back, SIDE, tol=0.01, rtol=0.08, label=label + ' back')
    return slid


def pick(robot, obj_xy, z_grasp=GRASP_Z, log=print, label=''):
    x, y = obj_xy
    robot.grip = -1.0
    robot.move_to([x, y, 0.60], DOWN, tol=0.008, rtol=0.05, label=label + ' above')
    robot.move_to([x, y, z_grasp + 0.05], DOWN, tol=0.004, rtol=0.03, label=label + ' pre')
    robot.move_to([x, y, z_grasp], DOWN, tol=0.003, rtol=0.03, vmax=0.5, label=label + ' down')
    robot.hold(+1, 12)
    robot.move_to([x, y, z_grasp + 0.12], DOWN, tol=0.01, rtol=0.05, vmax=0.6, label=label + ' lift')
    log('%s finger after lift %.4f' % (label, robot.finger))
    return robot.finger > 0.008


def place(robot, xyz, via_z=0.85, log=print, label=''):
    x, y, z = xyz
    p = robot.pos
    robot.move_to([p[0], p[1], min(via_z, 0.75)], DOWN, tol=0.01, rtol=0.06, label=label + ' up')
    robot.move_to([x, y, via_z], DOWN, tol=0.008, rtol=0.05, label=label + ' over')
    robot.move_to([x, y, z], DOWN, tol=0.005, rtol=0.04, vmax=0.5, label=label + ' down')
    robot.hold(-1, 10)
    robot.move_to([x, y, via_z], DOWN, tol=0.01, rtol=0.06, label=label + ' retreat')
