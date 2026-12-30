"""T07 PourSauceFrypanTwice controller (v1, built offline from 50 demonstrations).

Pipeline / transition table
  PERCEIVE   observe, find proprio state, locate bottle with wrist cam  -> SELECT (fallbacks:
             agentview, then prior mean)
  SELECT     nearest demo by estimated bottle xy, shift = est_live - est_demo
  TRACK      for t in demo: command = absolute demo target (tcp_d[t] + scaled a_d[t]) (+shift
             before transport) minus measured pose; gripper copies demo.
             After the close+settle window: grasp check (finger width). Miss -> REGRASP once.
  REGRASP    open, lift, re-perceive, servo above, descend, close, resume TRACK at grasp index.
  EXTRA      demo finished but episode not ended: hold, then repeat untilt/tilt segment.
  Every phase ends when the episode ends (episode_ended / task_complete) -> return.
"""
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import replyparse as rp  # noqa: E402
import perception  # noqa: E402
import rgbfallback  # noqa: E402
from perception import estimate_bottle  # noqa: E402

VERSION = "v1"
START_POSE = [-0.0585, 0.0, 0.6713, 3.1403, 0.0008, -0.0892, 0.0387, -0.0387]
POS_SCALE = 0.05
ROT_SCALE = 0.5
K_POS = 1.0            # feedback gain on demo target tracking (1 == reproduce demo commands)
K_ROT = 1.0
SHIFT_MAX = 0.05       # clamp on xy shift from nearest demo (demo spread is +-0.025)
EST_RANGE = 0.06       # accepted |x|,|y| of a bottle estimate
RGB_OVERRIDE = 0.004    # m; rgb vs depth disagreement above which rgb wins (both <1mm LOO)
GRASP_MIN_WIDTH = 0.035  # finger width (f0 - f1) after closing; demos ~0.062, empty ~0
WALL_LIMIT = 4500.0
WALL_MARGIN = 300.0
LOG_PATH = "/workspace/output/controller_log.txt"


class Ended(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.sf = rp.StateFinder(START_POSE, log=log)
        self.state = None
        self.steps = 0
        self.remaining = None
        self.ended = False
        self.complete = False
        self.t0 = time.time()
        self.step_time = []
        self.last_obs = None
        self.open_width = None

    def observe(self):
        r = self.ctx.call("arena_observe")
        self.last_obs = r
        self._update(r, ref=self.state if self.state is not None else START_POSE)
        return r

    def _update(self, r, ref):
        ended, complete = rp.episode_flags(r)
        rem = rp.remaining_steps(r)
        if rem is not None:
            self.remaining = rem
        st = self.sf.find(r, ref=ref, tol=0.15)
        if st is None:
            st = self.sf.find(r, ref=ref, tol=0.6)
        if st is not None:
            self.state = st
        if ended or complete:
            self.ended = True
            self.complete = complete
        return st

    def step(self, rows):
        if self.ended:
            raise Ended()
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        if self.remaining is not None:
            n = int(max(1, self.remaining))
            rows = rows[:n]
        t = time.time()
        r = self.ctx.call("arena_step", actions=rows)
        self.step_time.append((time.time() - t) / len(rows))
        self.steps += len(rows)
        if self.remaining is not None:
            self.remaining -= len(rows)
        st = self._update(r, ref=self.state if self.state is not None else START_POSE)
        if st is None and not self.ended:
            try:
                self.observe()
            except Exception as e:  # noqa: BLE001
                self.log(f"observe after step failed: {e}")
        if self.ended:
            self.log(f"episode ended at step {self.steps} complete={self.complete}")
            raise Ended()
        return r

    def wall_left(self):
        return WALL_LIMIT - WALL_MARGIN - (time.time() - self.t0)

    def avg_step_time(self):
        if not self.step_time:
            return 1.0
        return float(np.median(self.step_time[-30:]))


# ---------------------------------------------------------------- data
class Demos:
    def __init__(self):
        d = np.load(os.path.join(HERE, "demos.npz"))
        self.meta = d["meta"]
        self.est = d["est"]
        self.gt = d["gt"]
        self.tcp = [d[f"tcp_{i}"] for i in range(len(self.meta))]
        self.act = [d[f"act_{i}"] for i in range(len(self.meta))]
        self.fing = [d[f"fing_{i}"] for i in range(len(self.meta))]

    def nearest(self, xy):
        d = np.linalg.norm(self.est - np.asarray(xy)[None], axis=1)
        return int(np.argmin(d)), float(d.min())


# ---------------------------------------------------------------- perception
def make_lookup(robot, obs_reply, log):
    sid = rp.step_id(obs_reply)

    def lookup(sel):
        out = []
        for i in range(0, len(sel), 32):
            chunk = sel[i:i + 32]
            args = dict(selections=[{"camera": c, "u": int(u), "v": int(v)} for c, u, v in chunk],
                        depth_window_radius=0, observation_step_id=int(sid if sid is not None else 0))
            try:
                r = robot.ctx.call("arena_pixel_to_position", **args)
                out.extend(rp.parse_points(r, chunk))
            except Exception as e:  # noqa: BLE001
                log(f"pixel_to_position failed: {str(e)[:300]}")
                out.extend([None] * len(chunk))
        return out
    return lookup


def locate_bottle(robot, demos, log, allow_rgb=True):
    """Returns (xy, source). Wrist depth, then wrist RGB, then agentview depth, then prior."""
    obs = None
    try:
        obs = robot.observe()
        if rp.step_id(obs) is None:
            log("no step_id in observation")
    except Exception as e:  # noqa: BLE001
        log(f"observe failed: {e}")
    if obs is not None:
        lookup = make_lookup(robot, obs, log)
        try:
            res = estimate_bottle(lookup, camera="wrist", log=log)
            xy = res["xy"]
            log(f"bottle wrist-depth: {None if xy is None else np.round(xy, 4)} n={res['n']} top={res['top']}")
            if xy is not None and np.all(np.abs(xy) < EST_RANGE) and res["n"] >= 5:
                if allow_rgb:
                    try:
                        xr = rgbfallback.estimate_from_reply(obs, log=log)
                        if xr is not None:
                            diff = xr - xy
                            log(f"rgb cross-check diff {np.round(diff * 1000, 1)} mm")
                            if np.linalg.norm(diff) > RGB_OVERRIDE and np.all(np.abs(xr) < EST_RANGE):
                                log("depth and rgb disagree; using rgb (calibrated on demo pixels)")
                                return np.asarray(xr, float), "wrist-rgb-override"
                    except Exception as e:  # noqa: BLE001
                        log(f"rgb cross-check failed: {e}")
                return np.asarray(xy, float), "wrist-depth"
        except Exception as e:  # noqa: BLE001
            log(f"estimate wrist failed: {e}\n{traceback.format_exc()}")
        if allow_rgb:
            try:
                xr = rgbfallback.estimate_from_reply(obs, log=log)
                if xr is not None and np.all(np.abs(xr) < EST_RANGE):
                    return np.asarray(xr, float), "wrist-rgb"
            except Exception as e:  # noqa: BLE001
                log(f"rgb fallback failed: {e}")
        try:
            perception.COARSE_STRIDE = 6
            res = estimate_bottle(lookup, camera="agentview", log=log)
            perception.COARSE_STRIDE = 12
            xy = res["xy"]
            log(f"bottle agentview: {None if xy is None else np.round(xy, 4)} n={res['n']}")
            if xy is not None and np.all(np.abs(xy) < EST_RANGE) and res["n"] >= 5:
                # agentview sees the front face; offline bias: est_wrist - est_agent = (-2.7mm, 0)
                return np.asarray(xy, float) + np.array([-0.0027, 0.0]), "agentview-depth"
        except Exception as e:  # noqa: BLE001
            perception.COARSE_STRIDE = 12
            log(f"estimate agentview failed: {e}")
    return demos.est.mean(axis=0), "prior"


# ---------------------------------------------------------------- control law
def track_cmd(state, tgt_pos, tgt_R, grip):
    pos = state[:3]
    R = rp.rotvec_to_mat(state[3:6])
    dp = K_POS * (np.asarray(tgt_pos) - pos) / POS_SCALE
    dr = K_ROT * rp.mat_to_rotvec(tgt_R @ R.T) / ROT_SCALE
    return list(np.clip(dp, -1, 1)) + list(np.clip(dr, -1, 1)) + [float(grip)]


def demo_target(demos, k, t, shift):
    tcp = demos.tcp[k][t]
    a = demos.act[k][t]
    pos = tcp[:3] + POS_SCALE * a[:3] + np.array([shift[0], shift[1], 0.0])
    R = rp.rotvec_to_mat(ROT_SCALE * a[3:6]) @ rp.rotvec_to_mat(tcp[3:6])
    return pos, R, a[6]


def shift_weight(t, tr, ramp=12):
    if t < tr:
        return 1.0
    return max(0.0, 1.0 - (t - tr) / ramp)


def run_track(robot, demos, k, shift, t_start, t_end, log, grasp_check=True):
    """Track demo k from t_start to t_end. Returns 'done', 'miss'."""
    _, g, tr, s2, T = demos.meta[k]
    t = t_start
    while t < t_end:
        if robot.state is None:
            robot.observe()
        w = shift_weight(t, tr)
        pos, R, grip = demo_target(demos, k, t, shift * w)
        if robot.state is None:
            row = list(demos.act[k][t])
        else:
            row = track_cmd(robot.state, pos, R, grip)
        # Adaptive chunking if calls are slow (append open-loop demo rows).
        rows = [row]
        need = (t_end - t) * robot.avg_step_time()
        if need > robot.wall_left() and t + 1 < t_end:
            extra = min(9, t_end - t - 1)
            rows += [list(demos.act[k][t + j]) for j in range(1, extra + 1)]
        robot.step(rows)
        if t % 10 == 0 or len(rows) > 1:
            st = robot.state
            log(f"t={t} demo={demos.meta[k][0]} w={w:.2f} tgt={np.round(pos, 4)} "
                f"pos={None if st is None else np.round(st[:3], 4)} "
                f"fing={None if st is None else np.round(st[6:], 4)} act={np.round(row, 3).tolist()} "
                f"rem={robot.remaining} dt={robot.avg_step_time():.2f}")
        t += len(rows)
        if grasp_check and t_start <= g + 26 <= t and t - len(rows) < g + 26:
            st = robot.state
            width = None if st is None else float(abs(st[6]) + abs(st[7]))
            log(f"grasp check at t={t}: finger width {width} (open width at start {robot.open_width})")
            if (width is not None and robot.open_width is not None and robot.open_width > 0.06
                    and width < GRASP_MIN_WIDTH):
                return "miss", t
    return "done", t


def goto(robot, pos, R, grip, log, tol=0.004, max_steps=80, label=""):
    for i in range(max_steps):
        if robot.state is None:
            robot.observe()
        st = robot.state
        err = np.linalg.norm(np.asarray(pos) - st[:3])
        if err < tol and i > 3:
            break
        row = track_cmd(st, pos, R, grip)
        # limit speed to keep it gentle
        row[:3] = list(np.clip(row[:3], -0.6, 0.6))
        robot.step([row])
    log(f"goto {label} done err={np.linalg.norm(np.asarray(pos) - robot.state[:3]):.4f}")


def regrasp(robot, demos, k, log):
    """Open, lift, re-perceive and grasp again. Returns new shift or None."""
    _, g, tr, s2, T = demos.meta[k]
    st = robot.state
    R0 = rp.rotvec_to_mat(demos.tcp[k][g][3:6])
    up = np.array([st[0], st[1], 0.62])
    for _ in range(10):
        robot.step([[0, 0, 0, 0, 0, 0, -1]])
    goto(robot, up, R0, -1, log, label="lift-open")
    # back to start pose for a clean wrist view
    goto(robot, np.array(START_POSE[:3]), rp.rotvec_to_mat(START_POSE[3:6]), -1, log, label="start")
    for _ in range(5):
        robot.step([[0, 0, 0, 0, 0, 0, -1]])
    xy, src = locate_bottle(robot, demos, log, allow_rgb=False)
    log(f"regrasp estimate {np.round(xy, 4)} from {src}")
    if src == "prior":
        return None
    k2, dist = demos.nearest(xy)
    if k2 != k:
        log(f"regrasp: nearest demo now {demos.meta[k2][0]}; keeping demo {demos.meta[k][0]} timing")
    shift = np.clip(xy - demos.est[k], -SHIFT_MAX, SHIFT_MAX)
    grasp = demos.tcp[k][g][:3] + np.array([shift[0], shift[1], 0])
    above = grasp + np.array([0, 0, 0.12])
    goto(robot, above, R0, -1, log, label="above")
    goto(robot, grasp, R0, -1, log, tol=0.003, max_steps=100, label="grasp")
    return shift


def main(ctx):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logf = open(LOG_PATH, "a")

    def log(msg):
        line = f"[{VERSION} {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        try:
            logf.write(line + "\n")
            logf.flush()
        except Exception:
            pass

    robot = Robot(ctx, log)
    try:
        demos = Demos()
        robot.observe()
        log(f"start state {None if robot.state is None else np.round(robot.state, 4)} rem={robot.remaining}")
        if robot.state is not None:
            robot.open_width = float(abs(robot.state[6]) + abs(robot.state[7]))
        if robot.ended:
            return
        xy, src = locate_bottle(robot, demos, log)
        k, dist = demos.nearest(xy)
        shift = np.clip(xy - demos.est[k], -SHIFT_MAX, SHIFT_MAX)
        ep, g, tr, s2, T = demos.meta[k]
        log(f"bottle {np.round(xy, 4)} ({src}); demo {ep} dist {dist:.4f} shift {np.round(shift, 4)} g={g} tr={tr} T={T}")

        status, t = run_track(robot, demos, k, shift, 0, T, log)
        if status == "miss":
            log("grasp missed -> regrasp")
            new_shift = regrasp(robot, demos, k, log)
            if new_shift is not None:
                shift = new_shift
            status, t = run_track(robot, demos, k, shift, g, T, log, grasp_check=False)
        log(f"demo replay finished status={status} steps={robot.steps}; episode not ended yet")
        # EXTRA: hold, then repeat the untilt/tilt cycle while budget remains.
        def hold_row():
            if robot.state is None:
                return [0, 0, 0, 0, 0, 0, 1]
            return track_cmd(robot.state, demos.tcp[k][T - 1][:3], rp.rotvec_to_mat(demos.tcp[k][T - 1][3:6]), 1)

        for _ in range(20):
            robot.step([hold_row()])
        for cycle in range(3):
            log(f"extra pour cycle {cycle}")
            run_track(robot, demos, k, np.zeros(2), s2, T, log, grasp_check=False)
            for _ in range(20):
                robot.step([hold_row()])
        # Keep holding until the episode ends or the wall budget runs out.
        while robot.wall_left() > 0:
            robot.step([[0, 0, 0, 0, 0, 0, 1]] * 10)
    except Ended:
        pass
    except Exception as e:  # noqa: BLE001
        log(f"controller error: {e}\n{traceback.format_exc()}")
        # Never leave mid-air with an exception: hold the pose until the episode ends.
        try:
            while not robot.ended and robot.wall_left() > 0:
                robot.step([[0, 0, 0, 0, 0, 0, 1]] * 10)
        except Exception:
            pass
    finally:
        log(f"main exit steps={robot.steps} ended={robot.ended} complete={robot.complete} "
            f"wall={time.time() - robot.t0:.0f}s")
        try:
            logf.close()
        except Exception:
            pass
