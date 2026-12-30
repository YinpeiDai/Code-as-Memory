"""Rotation helpers and a closed-loop P-controller over arena_step."""
import time

import numpy as np

import obsparse as op


def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # axis from the diagonal
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.maximum(np.diag(A), 0))
        i = int(np.argmax(k))
        if k[i] > 0:
            k = A[:, i] / k[i]
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def rot_error(target_rotvec, cur_rotvec):
    """World-frame rotation vector taking current orientation to target."""
    Rt = rotvec_to_mat(target_rotvec)
    Rc = rotvec_to_mat(cur_rotvec)
    return mat_to_rotvec(Rt @ Rc.T)


# grasp orientation (yaw -45 deg w.r.t. the start pose) and transport/place orientation
ROT_GRASP = np.array([2.902, -1.203, 0.0]) / np.linalg.norm([2.902, -1.203, 0.0]) * np.pi
ROT_PLACE = np.array([np.pi, 0.0, 0.0])

# fitted dynamics (demos): dp = a1 dp1 + a2 dp2 + b0 u + b1 u1, u = action*0.05
A1, A2, B0, B1 = 1.0762, -0.3431, 0.1236, -0.0555


class EpisodeOver(Exception):
    pass


class Robot:
    """Holds the last parsed state; issues steps; detects episode end."""

    def __init__(self, ctx, log, tcp0):
        self.ctx = ctx
        self.log = log
        self.pos = np.array(tcp0[:3], float)
        self.rot = np.array(tcp0[3:6], float)
        self.fingers = None
        self.state_ok = None
        self.steps = 0
        self.ended = False
        self.complete = False
        self.last_result = None
        self.calls = 0
        self.t0 = time.time()
        # model-based state prediction (fallback if state cannot be parsed)
        self._dp1 = np.zeros(3)
        self._dp2 = np.zeros(3)
        self._u1 = np.zeros(3)
        self.step_limit = None
        self.tcp0 = np.array(tcp0, float)
        self.paths = {}
        self.paths_tried = False
        self.off = np.zeros(3)
        self.force_model = False
        self.live_checked = False
        self.pos_first = None
        self.act_hist = []

    def absorb(self, result, action=None):
        self.last_result = result
        metas = op.text_json(result)
        if op.task_complete(metas):
            self.complete = True
        if op.episode_over(metas):
            self.ended = True
        st = None
        if self.force_model:
            self._model_replay()
            return
        if self.paths:
            st = op.state_from_paths(metas, self.paths)
        if st is None and self.state_ok is None and not self.paths_tried:
            self.paths_tried = True
            rc = lambda v: np.linalg.norm(rot_error(self.tcp0[3:6], v)) < 0.08
            self.paths = op.learn_state_paths(metas, self.tcp0, rot_close=rc)
            self.log("learned state paths: %s" % self.paths)
            st = op.state_from_paths(metas, self.paths) if self.paths else None
        if st is None:
            st = op.parse_state(metas)
            if st is not None and self.state_ok is None:
                off = st["pos"] - self.tcp0[:3]
                rerr = np.linalg.norm(rot_error(self.tcp0[3:6], st["rotvec"]))
                self.log("regex state: offset to demo start %s rot err %.3f" % (np.round(off, 4), rerr))
                if 0.02 < np.linalg.norm(off) < 1.5 and rerr < 0.1:
                    self.off = off
                    self.log("applying frame offset %s" % np.round(off, 4))
        if st is not None:
            st = dict(st)
            st["pos"] = st["pos"] - self.off
            if self.state_ok is None:
                self.log("state parsed: pos=%s rot=%s fingers=%s" % (st["pos"], st["rotvec"], st["fingers"]))
            self.state_ok = True
            if self.pos_first is None:
                self.pos_first = st["pos"].copy()
            newpos = st["pos"]
            dp = newpos - self.pos
            self._dp2, self._dp1 = self._dp1, dp
            self.pos = newpos
            self.rot = st["rotvec"]
            self.fingers = st["fingers"]
        else:
            if self.state_ok is None:
                self.log("WARNING state not parsed; meta=%s" % str(metas)[:1500])
            self.state_ok = False
            if action is not None:
                u = np.array(action[:3]) * 0.05
                dp = A1 * self._dp1 + A2 * self._dp2 + B0 * u + B1 * self._u1
                self._u1 = u
                self._dp2, self._dp1 = self._dp1, dp
                self.pos = self.pos + dp
                # rotation: assume ~19% of commanded rotation per step
                w = np.array(action[3:6]) * 0.5 * 0.19
                self.rot = mat_to_rotvec(rotvec_to_mat(w) @ rotvec_to_mat(self.rot))
        if action is not None:
            self._u1 = np.array(action[:3]) * 0.05

    def _model_replay(self):
        pos = self.tcp0[:3].copy()
        R = rotvec_to_mat(self.tcp0[3:6])
        dp1 = np.zeros(3); dp2 = np.zeros(3); u1 = np.zeros(3)
        for r in self.act_hist:
            u = np.array(r[:3]) * 0.05
            dp = A1 * dp1 + A2 * dp2 + B0 * u + B1 * u1
            dp2, dp1, u1 = dp1, dp, u
            pos = pos + dp
            R = rotvec_to_mat(np.array(r[3:6]) * 0.5 * 0.19) @ R
        self.pos = pos
        self.rot = mat_to_rotvec(R)
        self.fingers = None

    def observe(self):
        res = self.ctx.call("arena_observe")
        self.calls += 1
        self.absorb(res)
        return res

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        res = self.ctx.call("arena_step", actions=rows)
        self.calls += 1
        self.steps += len(rows)
        self.act_hist.extend(rows)
        self.absorb(res, rows[-1])
        if (not self.live_checked and self.steps >= 20 and self.state_ok
                and sum(abs(r[0]) + abs(r[1]) + abs(r[2]) for r in self.act_hist[:20]) > 3.0):
            self.live_checked = True
            if np.linalg.norm(self.pos - self.pos_first) < 0.005:
                self.log("WARNING parsed state static after 20 steps; trying regex parse")
                st = op.parse_state(op.text_json(res))
                if st is not None and np.linalg.norm(st["pos"] - self.off - self.pos_first) > 0.005:
                    self.paths = {}
                    self.paths_tried = True
                    self.pos = st["pos"] - self.off
                    self.rot = st["rotvec"]
                else:
                    self.log("WARNING falling back to model-integrated state")
                    self.force_model = True
                    self._model_replay()
        if self.ended:
            raise EpisodeOver()
        return res

    def gap(self):
        if self.fingers is None:
            return None
        return float(abs(self.fingers[0]) + abs(self.fingers[1]))


def p_action(robot, tpos, trot, grip, kp, kr, vmax=1.0, rmax=0.5):
    e = np.asarray(tpos) - robot.pos
    a = np.clip(kp * e / 0.05, -vmax, vmax)
    w = rot_error(trot, robot.rot) if trot is not None else np.zeros(3)
    ra = np.clip(kr * w / 0.5, -rmax, rmax)
    return [a[0], a[1], a[2], ra[0], ra[1], ra[2], grip], e, w


def move_to(robot, tpos, trot, grip, kp=0.35, kr=1.0, tol=0.004, rtol=0.04, max_steps=150,
            stall_window=0, stall_eps=0.0004, stall_after=None, vmax=1.0, chunk=1, tag=""):
    """Closed-loop move. Stops when within tol/rtol, on stall, or max_steps.

    stall_window>0 enables stall detection (contact): if the tcp moved < stall_eps over the
    last stall_window steps (and, when stall_after is given, |z error| < stall_after).
    Returns a reason string.
    """
    hist = []
    n = 0
    reason = "max_steps"
    while n < max_steps:
        row, e, w = p_action(robot, tpos, trot, grip, kp, kr, vmax=vmax)
        if np.linalg.norm(e) < tol and np.linalg.norm(w) < rtol:
            reason = "reached"
            break
        rows = [row]
        if chunk > 1 and np.linalg.norm(e) > 0.05:
            rows = [row] * chunk  # coarse transit: same row a few steps (re-targeted every chunk)
        robot.step(rows)
        n += len(rows)
        hist.append(robot.pos.copy())
        if stall_window and len(hist) > stall_window:
            # contact stall: z has made no progress toward the target over the window
            zs = np.array([h[2] for h in hist[-1 - stall_window:]])
            sgn = np.sign(tpos[2] - zs[0]) or -1.0
            progress = sgn * (zs[1:] - zs[0])
            ez = tpos[2] - robot.pos[2]
            if progress.max() < stall_eps and (stall_after is None or abs(ez) < stall_after):
                reason = "stall"
                break
    robot.log("move %s -> %s reason=%s steps=%d pos=%s err=%.4f rerr=%.3f" % (
        tag, np.round(tpos, 4), reason, n, np.round(robot.pos, 4), float(np.linalg.norm(tpos - robot.pos)),
        float(np.linalg.norm(rot_error(trot, robot.rot))) if trot is not None else 0.0))
    return reason


def hold(robot, grip, n, trot=None, tpos=None, kp=0.3, kr=1.0, until_fingers_settle=False, min_n=0):
    """Hold position for n steps with the given gripper command."""
    tpos = robot.pos.copy() if tpos is None else np.asarray(tpos)
    prev = None
    still = 0
    for i in range(n):
        row, _, _ = p_action(robot, tpos, trot, grip, kp, kr)
        robot.step([row])
        g = robot.gap()
        if until_fingers_settle and g is not None and prev is not None:
            still = still + 1 if abs(g - prev) < 0.0003 else 0
            if i + 1 >= min_n and still >= 4:
                break
        prev = g
    return robot.gap()
