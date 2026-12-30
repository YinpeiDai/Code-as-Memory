"""T13: put cookies into the middle drawer, then butter into the same drawer.

Strategy (from 50 expert demos + manual success in exploration episode 1):
  1. Locate middle-drawer handle from frame-0 agentview RGB-D (cabinet pose varies).
  2. Grip handle with gripper horizontal (+y), pull 0.24 m along -y, release, back off.
  3. Pick cookies (fixed location), lift high, lower into drawer, release.
  4. Pick butter (fixed location), same drop into drawer. Episode ends on success.
"""
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from perception import (parse_reply, get_images, cam_extrinsic, backproject,  # noqa: E402
                        locate_handle, locate_object)
from motion import Robot, EpisodeEnded, R_DOWN, R_HANDLE  # noqa: E402
import task  # noqa: E402
from perception import OBJ_REF  # noqa: E402

OUT = "/workspace/output"
T_START = time.time()
WALL_LIMIT = 4100.0
H_DEFAULT = np.array([0.137, 0.452, 0.607])   # demo mean, used only if perception fails
H_LO = np.array([0.08, 0.39, 0.60])
H_HI = np.array([0.20, 0.52, 0.61])


class Log:
    def __init__(self):
        self.f = None
        try:
            os.makedirs(OUT, exist_ok=True)
            self.f = open(os.path.join(OUT, "controller_log.txt"), "a")
        except Exception:
            self.f = None

    rb = None

    def __call__(self, *a):
        st = self.rb.steps if self.rb is not None else 0
        s = "[%7.1fs s%4d] " % (time.time() - T_START, st) + " ".join(str(x) for x in a)
        print(s, flush=True)
        if self.f:
            try:
                self.f.write(s + "\n")
                self.f.flush()
            except Exception:
                pass


log = Log()


def observe_full(rb):
    r = rb.ctx.call("arena_observe")
    rb._ingest(r)
    meta, imgs = parse_reply(r)
    return meta, get_images(meta, imgs)


def perceive_scene(rb):
    """Handle grasp point and object grasp points from the current agentview RGB-D."""
    objs = {n: OBJ_REF[n][0].copy() for n in OBJ_REF}
    H = None
    for attempt in range(3):
        try:
            meta, I = observe_full(rb)
            K, R, p = cam_extrinsic(meta, "agentview")
            depth = I[("agentview", "depth")]
            H, info = locate_handle(I[("agentview", "rgb")][..., :3], depth, K, R, p)
            log("handle estimate", None if H is None else H.round(4), info)
            P, v = backproject(depth, K, R, p)
            for n in OBJ_REF:
                g, oinfo = locate_object(P, v, n)
                objs[n] = g
                log(f"{n} grasp {g.round(4)} {oinfo}")
            if H is not None and np.all(H >= H_LO) and np.all(H <= H_HI) and abs(info.get("dy_alt", 0)) < 0.02:
                return H, True, objs
        except Exception as e:  # keep going
            log("perceive_scene error", repr(e))
    return H_DEFAULT.copy(), False, objs


def perceive_handle(rb):
    H, ok, _ = perceive_scene(rb)
    return H, ok


def drawer_open_score(rb, H):
    """Dark depth points in the volume a pulled-out middle drawer occupies."""
    try:
        meta, I = observe_full(rb)
        K, R, p = cam_extrinsic(meta, "agentview")
        rgb = I[("agentview", "rgb")][..., :3]
        P, v = backproject(I[("agentview", "depth")], K, R, p)
        c = rgb.reshape(-1, 3).astype(int).sum(1)
        m = (v & (c < 200) & (P[:, 1] > H[1] - 0.27) & (P[:, 1] < H[1] - 0.03)
             & (P[:, 2] > 0.5) & (P[:, 2] < 0.68) & (P[:, 0] > H[0] - 0.25) & (P[:, 0] < H[0] + 0.08))
        return int(m.sum())
    except Exception as e:
        log("drawer_open_score error", repr(e))
        return -1


def clear_pose(rb):
    """Move the arm up and away so the agentview can see the cabinet front."""
    p = rb.pos
    rb.move_to([p[0], p[1], 0.75], rb.rot, task.OPEN, tol=0.02, rtol=0.1, max_steps=30, chunk=4)
    rb.move_to([0.0, 0.0, 0.80], R_DOWN, task.OPEN, tol=0.03, rtol=0.1, max_steps=60, chunk=4)


def do_drawer(rb, H):
    for attempt in range(2):
        task.open_drawer(rb, H, log=log)
        score = drawer_open_score(rb, H)
        log(f"drawer open score {score} (attempt {attempt})")
        if score >= 150 or score < 0:
            return True
        # possibly occluded by the arm: look again from a clear pose
        clear_pose(rb)
        score = drawer_open_score(rb, H)
        log(f"drawer open score from clear pose {score}")
        if score >= 150:
            return True
        H2, ok = perceive_handle(rb)
        if ok:
            H = H2
    return False


def do_object(rb, obj, drop, name, min_gap, max_tries=3):
    for attempt in range(max_tries):
        target = obj + np.array([0.0, 0.0, -0.003 * attempt])
        gap = task.pick(rb, target, log=log, name=name)
        log(f"[{name}] gap after lift {gap:.4f} (attempt {attempt})")
        if gap > min_gap:
            task.place(rb, drop, log=log, name=name)
            return True
        # missed: open and retry
        rb.hold(task.OPEN, 10)
    return False


def run(ctx):
    rb = Robot(ctx, log=log)
    rb.deadline = T_START + WALL_LIMIT
    log.rb = rb
    rb.observe()
    log("start state", rb.state.round(4), "remaining", rb.remaining)
    H, ok, objs = perceive_scene(rb)
    log("using handle", H.round(4), "perceived" if ok else "DEFAULT")

    do_drawer(rb, H)
    log("steps used", rb.steps, "calls", rb.n_calls, "t_calls", round(rb.t_calls, 1))
    do_object(rb, objs["cookies"], H + task.COOKIE_DROP, "cookies", 0.03)
    log("steps used", rb.steps)
    do_object(rb, objs["butter"], H + task.BUTTER_DROP, "butter", 0.02)
    log("steps used", rb.steps)
    # Success normally ends the episode at the release; give the sim a few steps.
    for _ in range(3):
        rb.hold(task.OPEN, 5)
    log("episode did not end after butter placement; remaining", rb.remaining)


def main(ctx):
    try:
        run(ctx)
    except EpisodeEnded:
        log("episode ended")
    except Exception:
        log("controller exception:\n" + traceback.format_exc())
    log("done; wall", round(time.time() - T_START, 1))
