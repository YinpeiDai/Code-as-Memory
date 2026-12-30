"""Reusable manipulation skills built on Robot + scene perception."""
import numpy as np
import robot as RB
import scene as S
import perception as P
import geometry as G

BASE_XY = np.array([-0.615, 0.0])
Z_TRAVEL = 0.22
Z_WORK = 0.024
REACH_MIN, REACH_MAX = 0.27, 0.78


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def ang(v):
    return float(np.arctan2(v[1], v[0]))


def reach_ok(xy, margin=0.0):
    d = np.linalg.norm(np.asarray(xy) - BASE_XY)
    return REACH_MIN + margin <= d <= REACH_MAX - margin


def reach_pen(xy, margin=0.0):
    d = np.linalg.norm(np.asarray(xy) - BASE_XY)
    return max(0.0, REACH_MIN + margin - d) + max(0.0, d - REACH_MAX + margin)


class Scene:
    """Snapshot of perceived objects from the current front frame."""

    def __init__(self, robot):
        robot.observe()
        self.robot = robot
        self.img, self.wrist = robot.images()
        if self.img is None:
            raise RuntimeError('no front image')
        self.ms = P.class_masks(self.img)
        self.cube, self.cube_px = S.cube_xy(self.img, self.ms)
        self.cube_yaw = S.cube_yaw(self.img, self.ms)
        self.target = S.target_xy(self.img, self.ms)


def look(robot):
    return Scene(robot)


class HeldTool:
    """Tool model in gripper frame: world_xy = tcp_xy + rot(yaw + alpha) @ pt."""

    def __init__(self, tool, grasp_yaw, tcp_xy):
        self.tool = tool
        self.alpha = RB.wrap(tool['heading'] - grasp_yaw)
        rel_head = tool['head_xy'] - tcp_xy
        R = rot2(-tool['heading'])
        self.head = R @ rel_head  # in tool axis frame
        self.a = tool['a'] - (R @ (tcp_xy - tool['handle']))[0]
        self.b = tool['b'] - (R @ (tcp_xy - tool['handle']))[1]
        self.type = tool['type']

    def heading(self, yaw):
        return yaw + self.alpha

    def to_world(self, pt, tcp_xy, yaw):
        return np.asarray(tcp_xy) + rot2(self.heading(yaw)) @ np.asarray(pt)

    def tcp_for(self, pt, world_xy, heading):
        return np.asarray(world_xy) - rot2(heading) @ np.asarray(pt)

    def yaw_for_heading(self, heading):
        return RB.wrap(heading - self.alpha)


def grasp_tool(robot, tool, log):
    """Grasp a handheld tool at its handle; returns (HeldTool, grasp_yaw)."""
    h = tool['heading']
    cur = RB.yaw_of(robot.R)
    # gripper yaw options: heading or heading+pi (symmetric gripper)
    opts = [RB.wrap(h), RB.wrap(h + np.pi)]
    gy = min(opts, key=lambda y: abs(RB.wrap(y - 0.0)))
    hx, hy = tool['handle']
    log(f'grasp tool {tool["type"]} handle=({hx:.3f},{hy:.3f}) heading={np.degrees(h):.1f} grasp_yaw={np.degrees(gy):.1f}')
    robot.gripper(False, 6)
    robot.move_path([hx, hy, Z_TRAVEL], RB.down_R(gy), speed=0.012, tol=0.01, rot_tol=0.06)
    robot.move_to([hx, hy, 0.08], RB.down_R(gy), speed=0.01, tol=0.005)
    robot.move_to([hx, hy, 0.016], RB.down_R(gy), speed=0.005, tol=0.003, max_iter=30)
    tcp = robot.pos.copy()
    robot.gripper(True, 10)
    log(f'closed at tcp={np.round(tcp,3)} fingers={np.round(robot.fingers,4)}')
    held = HeldTool(tool, gy, tcp[:2])
    held.grasp_z = tcp[2]
    held.grasp_xy = tcp[:2].copy()
    held.grasp_yaw = gy
    robot.held = held
    robot.move_to([tcp[0], tcp[1], 0.10], RB.down_R(gy), speed=0.006, tol=0.008)
    fing = robot.fingers
    held.ok = True
    if fing is not None and np.all(fing < 0.003):
        log('WARNING fingers fully closed -> tool probably missed')
        held.ok = False
    return held, gy


def rotate_in_place(robot, yaw_goal, z=None, step=0.6, log=None):
    """Rotate gripper yaw in increments (keeps axis-angle errors well below pi)."""
    cur = RB.yaw_of(robot.R)
    d = RB.wrap(yaw_goal - cur)
    n = max(1, int(np.ceil(abs(d) / step)))
    p = robot.pos.copy()
    if z is not None:
        p[2] = z
    for i in range(1, n + 1):
        y = cur + d * i / n
        robot.move_to(p, RB.down_R(y), speed=0.01, rot_speed=0.06, tol=0.01, rot_tol=0.04 if i == n else 0.1)


def rotate_toward(robot, yaw_goal, step=0.6):
    """Return list of intermediate yaws from current to goal (shortest way)."""
    cur = RB.yaw_of(robot.R)
    d = RB.wrap(yaw_goal - cur)
    n = max(1, int(np.ceil(abs(d) / step)))
    return [cur + d * i / n for i in range(1, n + 1)]


def travel(robot, xy, z, yaw, speed=0.012, log=None):
    """Lift to z, rotate on the way, move horizontally to xy."""
    p = robot.pos.copy()
    if p[2] < z - 0.01:
        robot.move_to([p[0], p[1], z], None, speed=0.008, tol=0.01)
    yaws = rotate_toward(robot, yaw)
    start = robot.pos.copy()
    goal = np.array([xy[0], xy[1], z])
    n = max(len(yaws), int(np.ceil(np.linalg.norm(goal - start) / 0.05)))
    for i in range(1, n + 1):
        y = yaws[min(len(yaws) - 1, int(np.ceil(i * len(yaws) / n)) - 1)]
        wp = start + (goal - start) * i / n
        last = i == n
        robot.move_to(wp, RB.down_R(y), speed=speed, rot_speed=0.07,
                      tol=0.005 if last else 0.015, rot_tol=0.03 if last else 0.12)


def measure_head_in_hand(robot, held, pt, z_offset=0.0, search_px=22, log=None):
    """Find the salmon head near its predicted position; returns corrected tool-frame point or None."""
    robot.observe()
    img, _ = robot.images()
    if img is None:
        return None
    yaw = RB.yaw_of(robot.R)
    pred = held.to_world(pt, robot.pos[:2], yaw)
    zh = robot.pos[2] + z_offset
    uv, _ = G.project(np.array([pred[0], pred[1], zh]))
    u0, v0 = uv[0]
    ms = P.class_masks(img)
    m = ms['salmon'].copy()
    H, W = m.shape
    yy, xx = np.mgrid[0:H, 0:W]
    m &= (np.hypot(xx - u0, yy - v0) < search_px)
    if m.sum() < 4:
        if log:
            log(f'head not visible near predicted px ({u0:.0f},{v0:.0f})')
        return None
    ys, xs = np.nonzero(m)
    Wp = G.pixels_to_plane(xs + 0.5, ys + 0.5, zh)
    meas = Wp[:, :2].mean(0)
    err = meas - pred
    if log:
        log(f'head in hand: pred={np.round(pred,3)} meas={np.round(meas,3)} err_mm={np.round(err*1000,1)} npx={m.sum()}')
    if np.linalg.norm(err) > 0.06:
        return None
    return meas, pred


def put_back(robot, log):
    """Return the held tool to where it was grasped and release it."""
    held = getattr(robot, 'held', None)
    if held is None:
        robot.gripper(False, 6)
        return
    log(f'put back {held.type} at {np.round(held.grasp_xy,3)}')
    travel(robot, held.grasp_xy, Z_TRAVEL, held.grasp_yaw, log=log)
    robot.move_to([held.grasp_xy[0], held.grasp_xy[1], 0.06], RB.down_R(held.grasp_yaw), speed=0.01, tol=0.006)
    robot.move_to([held.grasp_xy[0], held.grasp_xy[1], held.grasp_z + 0.008], RB.down_R(held.grasp_yaw), speed=0.005,
                  tol=0.005, max_iter=25)
    robot.gripper(False, 8)
    robot.held = None
    p = robot.pos.copy()
    robot.move_to([p[0], p[1], Z_TRAVEL], None, speed=0.01, tol=0.01)


def grasp_with_retry(robot, tool, log, tries=2):
    """Grasp the tool; on an empty grasp re-detect the same tool type nearby and retry. Returns HeldTool or None."""
    for k in range(tries):
        held, gy = grasp_tool(robot, tool, log)
        if held.ok:
            return held
        log(f'grasp attempt {k} missed; re-detecting')
        robot.gripper(False, 6)
        robot.held = None
        p = robot.pos.copy()
        robot.move_to([p[0], p[1], Z_TRAVEL], None, speed=0.01, tol=0.01)
        sc = look(robot)
        cands = [t for t in P.detect_tools(sc.img, sc.ms) if t['type'] == tool['type']]
        if not cands:
            log('tool no longer detected')
            return None
        tool = min(cands, key=lambda t: np.linalg.norm(t['handle'] - tool['handle']))
    return None
