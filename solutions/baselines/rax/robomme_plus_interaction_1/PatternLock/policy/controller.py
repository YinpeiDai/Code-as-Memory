"""PatternLock controller: re-trace the end-effector path shown in the conditioning video.

Steps / transitions:
  INIT     observe state (fail -> END)
  VIDEO    find demo frames on disk / in replies (none -> B or END)
  MODE A   demo frames carry EE states whose last frame matches the current state -> replay states
  MODE B   demo frames carry front depth -> track lowest moving point (tool tip) -> replay tip path + offset
  REPLAY   lift / traverse / descend to the demo start, then follow waypoints closed-loop
  END      hold briefly, report flags, return
Every step is wrapped: errors are logged and the controller returns instead of crashing.
"""
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import motion  # noqa: E402
import parse  # noqa: E402
import video  # noqa: E402

VERSION = "patternlock-v1"
WALL_BUDGET_S = 3900.0      # of the 4500 s episode limit (startup included)
LOG_PATH = "/workspace/output/patternlock_log.txt"


class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            self.f = open(LOG_PATH, "a")
        except Exception:
            self.f = None
        self.bytes = 0

    def __call__(self, msg):
        line = "[%s %7.1fs] %s" % (VERSION, time.time() - self.t0, msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.f is not None and self.bytes < 2_000_000:
            try:
                self.f.write(line + "\n")
                self.f.flush()
                self.bytes += len(line)
            except Exception:
                pass


def plan_from_states(seq, robot, log):
    frames = [f for f in seq["frames"] if f["state"] is not None]
    P = np.array([f["state"]["pos"] for f in frames])
    Rv = [f["state"]["rot"] for f in frames]
    G = [motion.grip_closed(f["state"]["grip"]) for f in frames]
    cur = robot.state
    cur_closed = motion.grip_closed(cur["grip"])
    # start index: from where the demo gripper state equals the current one for good
    s = 0
    if cur_closed is not None:
        for i, g in enumerate(G):
            if g is not None and g != cur_closed:
                s = i + 1
    if s >= len(P) - 1:
        log("A: gripper never matches current state over the demo; using whole demo")
        s = 0
    rot_ok = min(motion.rot_angle_between(r, cur["rot"]) for r in Rv) < 0.15
    rots = Rv[s:] if rot_ok else [cur["rot"].copy() for _ in range(len(P) - s)]
    log("A: %d state frames, start=%d, rot_from_demo=%s, grip demo=%s cur_closed=%s" % (
        len(P), s, rot_ok, [g for g in G[::max(1, len(G) // 10)]], cur_closed))
    log("A: demo first=%s last=%s cur=%s" % (np.round(P[s], 4), np.round(P[-1], 4), np.round(cur["pos"], 4)))
    return P[s:], rots


def run(ctx, log):
    deadline = time.time() + WALL_BUDGET_S
    robot = motion.Robot(ctx, log, deadline)

    def phase_log(name, detail=""):
        log("PHASE %s steps=%d calls=%d rem=%s t_left=%.0f %s" % (
            name, robot.steps, robot.calls, robot.remaining, robot.time_left(), detail))

    phase_log("init")
    jsons = []
    try:
        st_reply = ctx.call("plus_status")
        sj = parse.reply_json(st_reply)
        jsons.append(sj)
        log("plus_status: %s" % parse.summarize(sj, 3000))
        parse.set_layout_from_status(sj, log)
        robot._absorb(sj)
    except Exception as e:
        log("plus_status failed: %r" % e)
    reply, js = None, {}
    for attempt in range(3):
        try:
            reply, js = robot.observe()
            break
        except Exception as e:
            log("observe failed: %r" % e)
            time.sleep(1.0)
    jsons.append(js)
    log("observe: %s" % parse.summarize(js, 4000))
    log("observe image blocks: %d" % len(parse.image_blocks(reply)))
    if robot.state is None:
        log("no robot state parsed; cannot control")
        return
    log("state pos=%s rot=%s grip=%s rem=%s" % (np.round(robot.state["pos"], 4), np.round(robot.state["rot"], 4),
                                               np.round(robot.state["grip"], 4), robot.remaining))
    closed = motion.grip_closed(robot.state["grip"])
    robot.grip_cmd = -1.0 if closed is False else 1.0
    log("gripper closed=%s -> grip_cmd %+.0f" % (closed, robot.grip_cmd))
    if robot.ended or robot.complete:
        log("episode already over at start")
        return

    phase_log("video")
    seq = None
    try:
        seq = video.find_video(jsons, robot.state, log)
    except Exception as e:
        log("find_video error %r\n%s" % (e, traceback.format_exc()))
    P, rots = None, None
    if seq is not None:
        n_states = sum(f["state"] is not None for f in seq["frames"])
        log("chosen video %s frames=%d states=%d match=%s path=%s" % (
            seq["origin"], len(seq["frames"]), n_states, seq.get("last_match"), seq.get("path_len")))
        if n_states >= 5 and seq.get("last_match") is not None and (seq.get("path_len") or 0) > 0.03 \
                and (seq["last_match"] < 0.05 or seq.get("near_any", 9.0) < 0.25):
            try:
                P, rots = plan_from_states(seq, robot, log)
                phase_log("mode", "A (demo states)")
            except Exception as e:
                log("plan A error %r\n%s" % (e, traceback.format_exc()))
                P = None
        if P is None:
            try:
                import tipvision
                PB = tipvision.demo_ee_path(robot, seq, log)
                if PB is not None:
                    P = PB
                    rots = [robot.state["rot"].copy() for _ in range(len(P))]
                    phase_log("mode", "B (depth tip tracking)")
            except Exception as e:
                log("plan B error %r\n%s" % (e, traceback.format_exc()))
    if P is None or len(P) < 2:
        log("no usable demonstration found; holding still")
        try:
            robot.hold(2)
        except Exception as e:
            log("hold error %r" % e)
        return

    wps, zmin = motion.build_waypoints(P, rots, log)
    if robot.remaining is not None:
        max_n = int(max(10, (robot.remaining - 40) / 2.5))
        if len(wps) > max_n:
            log("decimating %d waypoints to %d for step budget %s" % (len(wps), max_n, robot.remaining))
            wps = motion.decimate(wps, max_n)
    motion.replay(robot, wps, zmin, log, phase_log)
    phase_log("settle")
    if not robot.complete:
        robot.goto(wps[-1]["pos"], wps[-1]["rot"], tol=0.003, max_steps=3)
    phase_log("end", "complete=%s ended=%s final=%s" % (robot.complete, robot.ended, np.round(robot.state["pos"], 4)))


def main(ctx):
    log = Logger()
    log("start %s" % VERSION)
    try:
        run(ctx, log)
    except motion.EpisodeOver as e:
        log("episode over: %s" % (e,))
    except Exception as e:
        log("FATAL %r\n%s" % (e, traceback.format_exc()))
    log("main returns")
