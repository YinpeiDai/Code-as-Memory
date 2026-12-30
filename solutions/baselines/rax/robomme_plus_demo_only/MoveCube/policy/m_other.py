"""Fallback pushers and the cue method."""
import numpy as np
import robot as RB
import skills as K
import scene as S
import m_push


class GripperAsTool:
    """Closed gripper used directly as a pusher (tip at the TCP)."""

    def __init__(self):
        self.alpha = 0.0
        self.head = np.zeros(2)
        self.a = np.zeros(3)
        self.b = np.zeros(3)
        self.type = 'gripper'
        self.ok = True

    def heading(self, yaw):
        return yaw

    def to_world(self, pt, tcp_xy, yaw):
        return np.asarray(tcp_xy) + K.rot2(yaw) @ np.asarray(pt)

    def tcp_for(self, pt, world_xy, heading):
        return np.asarray(world_xy) - K.rot2(heading) @ np.asarray(pt)

    def yaw_for_heading(self, heading):
        return RB.wrap(heading)


def gripper_push(robot, scene, log, target=None, vis=None):
    held = GripperAsTool()
    p = robot.pos.copy()
    if p[2] < 0.15:
        robot.move_to([p[0], p[1], 0.18], None, speed=0.008, tol=0.01)
    robot.gripper(True, 6)
    target = scene.target if target is None else target
    vis = vis or S.Visibility(scene.cube, max(scene.cube_px, 20))
    return m_push.rounds(robot, log, lambda: m_push.push_loop(robot, held, np.zeros(2), 0.012, log, vis=vis,
                                                              target=target), target)


def ball_push(robot, scene, log, target=None, vis=None):
    """Pick up the ball and push the cube with it (ball held in the gripper)."""
    target = scene.target if target is None else target
    vis = vis or S.Visibility(scene.cube, max(scene.cube_px, 20))
    for k in range(2):
        sc = K.look(robot)
        c, r = S.ball_xy(sc.img, sc.ms)
        if c is None:
            log('ball: not detected')
            return False
        log(f'ball at {np.round(c,3)} r~{r:.3f} (try {k})')
        robot.gripper(False, 6)
        K.travel(robot, c, K.Z_TRAVEL, 0.0, log=log)
        robot.move_to([c[0], c[1], r + 0.07], RB.down_R(0.0), speed=0.01, tol=0.005)
        # re-measure at hover (ball less occluded by the arm when seen from the front camera)
        sc = K.look(robot)
        c2, r2 = S.ball_xy(sc.img, sc.ms)
        if c2 is not None and np.linalg.norm(c2 - c) < 0.03:
            c = 0.5 * (c + c2)
            robot.move_to([c[0], c[1], r + 0.07], RB.down_R(0.0), speed=0.006, tol=0.004)
        robot.move_to([c[0], c[1], max(r, 0.016)], RB.down_R(0.0), speed=0.005, tol=0.003, max_iter=30)
        robot.gripper(True, 12)
        fing = robot.fingers
        log(f'ball grasp fingers={np.round(fing,4)}')
        robot.move_to([c[0], c[1], 0.12], RB.down_R(0.0), speed=0.006, tol=0.01)
        if fing is not None and np.all(fing < 0.004):
            log('ball grasp missed')
            robot.gripper(False, 6)
            continue
        held = GripperAsTool()
        held.type = 'ball'
        held.grasp_xy = np.array(c, float)
        held.grasp_yaw = 0.0
        held.grasp_z = max(r, 0.016)
        robot.held = held  # so put_back() returns the ball to where it was
        zw = max(r, 0.02) + 0.003
        return m_push.rounds(robot, log, lambda: m_push.push_loop(robot, held, np.zeros(2), r, log, vis=vis,
                                                                  target=target, z_work=zw), target)
    return False
