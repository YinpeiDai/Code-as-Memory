"""MoveCube controller: read the conditioning video's manner (peg push / pick-place /
gripper push), localise cube, target and peg in the front camera, and execute the same
manner with closed-loop end-effector delta control."""
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import perception as P  # noqa: E402
from robot import Robot, Logger, EpisodeEnded, wrap, HOME  # noqa: E402
import video  # noqa: E402

DEFAULT_MANNER = "push"
OPEN, CLOSE = -1.0, 1.0


def R2(a):
    return np.array([math.cos(a), math.sin(a)])


class Mission:
    def __init__(self, ctx):
        self.log = Logger()
        self.rb = Robot(ctx, self.log)
        self.t0 = time.time()

    # ------------------------------------------------------------------
    def g(self, closed):
        return self.rb.grip_close if closed else -self.rb.grip_close

    def perceive(self, tag):
        try:
            self.rb.observe(tag)
        except EpisodeEnded:
            raise
        except Exception as e:
            self.log("observe_fail", tag=tag, err=repr(e)[:300])
        if self.rb.front is None:
            return None
        o = P.perceive_front(self.rb.front)
        self.log("perceive", tag=tag, cube=o["cube"], cube_yaw=o["cube_yaw"], target=o["target"],
                 peg=o["peg"], peg_angle=o["peg_angle"], n_cube=o["n_cube"], n_top=o["n_top"],
                 n_target=o["n_target"], n_peg=o["n_peg"])
        return o

    def save_img(self, name, img):
        try:
            from PIL import Image
            Image.fromarray(img).save(os.path.join("/workspace/output", name))
        except Exception:
            pass

    # ------------------------------------------------------------------
    def determine_manner(self, first_reply_images, t_start):
        votes_src = []
        manner = None
        try:
            imgs = first_reply_images
            if imgs and len(imgs) > 6:
                fr, wr = video.split_images(imgs)
                m, info = P.classify(wr, fr)
                self.log("classify_reply_images", manner=m, info=info, n_front=len(fr), n_wrist=len(wr))
                if m:
                    votes_src.append(("reply", m, info))
        except Exception as e:
            self.log("classify_reply_err", err=traceback.format_exc()[-800:])
        try:
            files = video.find_frame_files(t_before=t_start, log=self.log)
            if files:
                fr, wr, nst = video.split_video(files, log=self.log)
                m, info = P.classify(wr, fr, nst)
                self.log("classify_files", manner=m, info=info)
                if m:
                    votes_src.append(("files", m, info))
        except Exception:
            self.log("classify_files_err", err=traceback.format_exc()[-800:])
        if votes_src:
            # prefer the source with the most wrist evidence
            def strength(v):
                inf = v[2]
                return (("wrist" in inf) * 10 + ("front" in inf) * 3 + max(inf["votes"].values()))
            votes_src.sort(key=strength, reverse=True)
            manner = votes_src[0][1]
        if manner is None:
            manner = DEFAULT_MANNER
            self.log("manner_default", manner=manner)
        self.log("manner", manner=manner, sources=[(s, m) for s, m, _ in votes_src])
        return manner

    # ------------------------------------------------------------------
    def calibrate(self):
        """Check state parsing, TCP offset and gripper sign using a few steps at home."""
        rb = self.rb
        if rb.state is None:
            self.log("no_state")
            return False
        p = rb.state[:3]
        if np.linalg.norm(p - HOME) > 0.03:
            # Expected the demo TCP home. If only z differs strongly, treat it as a frame offset.
            off = p - HOME
            self.log("home_mismatch", pos=p, off=off)
            if abs(off[0]) < 0.03 and abs(off[1]) < 0.03 and 0.03 < abs(off[2]) < 0.25:
                rb.pos_offset = np.array([0.0, 0.0, off[2]])
        y0 = rb.yaw
        if abs(y0) > 0.05:
            rb.yaw_offset = y0  # demos start at yaw 0; measure yaw relative to home
            self.log("yaw_offset", yaw_offset=y0)
        self.log("state", state=rb.state, key=rb.state_key, yaw=rb.yaw, ori_mode=rb.ori_mode)
        return True

    def check_gripper_sign(self, closed_expected, f_before):
        """After commanding a close, fingers must have shrunk; otherwise flip the sign."""
        f = self.rb.fingers
        self.log("grip_check", before=f_before, after=f)
        if getattr(self, "gripped_sign_checked", False) or self.rb.virtual:
            return True
        if closed_expected and f_before > 0.75 * self.rb.f_open and f > f_before - 0.05 * self.rb.f_open:
            self.rb.grip_close *= -1
            self.log("grip_sign_flip", grip_close=self.rb.grip_close)
            return False
        return True

    def probe_gripper(self):
        """At home: command 'close' briefly and check the fingers move; fixes the sign."""
        rb = self.rb
        if rb.virtual:
            return
        f0 = rb.fingers
        rb.f_open = max(f0, 1e-3)
        rb.hold(self.g(True), 4)
        f1 = rb.fingers
        self.log("grip_probe", before=f0, after=f1)
        if f1 > f0 - 0.25 * rb.f_open:
            rb.hold(-self.g(True), 4)
            f2 = rb.fingers
            self.log("grip_probe2", after=f2)
            if f2 < f1 - 0.25 * rb.f_open:
                rb.grip_close *= -1
                self.log("grip_sign_flip", grip_close=rb.grip_close)
            else:
                self.log("grip_probe_inconclusive")
        self.gripped_sign_checked = True

    # ------------------------------------------------------------------
    def close_gripper(self):
        f0 = self.rb.fingers
        f = self.rb.gripper_wait(self.g(True), n_max=10, n_min=4)
        if not self.check_gripper_sign(True, f0):
            f = self.rb.gripper_wait(self.g(True), n_max=10, n_min=4)
        return f

    def open_gripper(self, n_max=10):
        return self.rb.gripper_wait(self.g(False), n_max=n_max, n_min=5)

    def ensure_open(self):
        if self.rb.fingers < 0.85 * self.rb.f_open:
            self.open_gripper()

    # ------------------------------------------------------------------
    def run_pick(self, o):
        rb = self.rb
        for attempt in range(3):
            c = o["cube"]; t = o["target"]
            yaw = o["cube_yaw"]
            self.log("pick_plan", attempt=attempt, cube=c, target=t, yaw=yaw)
            rb.move_to([c[0], c[1], 0.15], yaw, self.g(False), vmax=0.02, label="pick_above")
            self.ensure_open()
            rb.move_to([c[0], c[1], 0.06], yaw, self.g(False), vmax=0.012, label="pick_pre")
            rb.move_to([c[0], c[1], 0.02], yaw, self.g(False), vmax=0.006, tol=0.003, label="pick_down")
            f = self.close_gripper()
            self.log("pick_closed", fingers=f)
            held = f > 0.2 * rb.f_open
            rb.move_to([c[0], c[1], 0.15], None, self.g(True), vmax=0.012, label="pick_lift")
            f2 = rb.fingers
            self.log("pick_lifted", fingers=f2)
            if held and f2 > 0.2 * rb.f_open:
                break
            # missed: open, retreat and re-perceive
            self.open_gripper()
            rb.move_to([HOME[0], HOME[1], 0.45], None, self.g(False), vmax=0.025, label="pick_retreat")
            o2 = self.perceive("pick_retry")
            if o2 is not None and o2["cube"] is not None:
                o = dict(o, cube=o2["cube"], cube_yaw=o2["cube_yaw"])
        t = o["target"]
        rb.move_to([t[0], t[1], 0.15], None, self.g(True), vmax=0.015, label="place_above")
        rb.move_to([t[0], t[1], 0.06], None, self.g(True), vmax=0.01, label="place_pre")
        rb.move_to([t[0], t[1], 0.024], None, self.g(True), vmax=0.006, tol=0.003, label="place_down")
        self.open_gripper()
        rb.move_to([t[0], t[1], 0.15], None, self.g(False), vmax=0.012, label="place_lift")
        return True

    # ------------------------------------------------------------------
    def push_line(self, start, end, yaw, grip, z, label):
        """Descend at start, then push in small increments along the line to end."""
        rb = self.rb
        rb.move_to([start[0], start[1], 0.10], yaw, grip, vmax=0.02, label=label + "_above")
        rb.move_to([start[0], start[1], z + 0.03], yaw, grip, vmax=0.01, label=label + "_pre")
        rb.move_to([start[0], start[1], z], yaw, grip, vmax=0.006, tol=0.003, label=label + "_down")
        # push: waypoints every 2 cm so the path stays on the line
        L = float(np.linalg.norm(end - start))
        n = max(1, int(math.ceil(L / 0.02)))
        for i in range(1, n + 1):
            p = start + (end - start) * i / n
            rb.move_to([p[0], p[1], z], yaw, grip, vmax=0.008, tol=0.004, ytol=0.05, max_iter=20,
                       label=label + "_push%d" % i)
        rb.move_to([end[0], end[1], z], yaw, grip, vmax=0.005, tol=0.003, ytol=0.05, max_iter=15,
                   label=label + "_push_end")

    def run_push(self, o):
        rb = self.rb
        for attempt in range(3):
            if attempt > 0 and rb.remaining is not None and rb.remaining < 100:
                break
            c = np.asarray(o["cube"]); t = np.asarray(o["target"])
            dvec = t - c
            dist = float(np.linalg.norm(dvec))
            self.log("push_plan", attempt=attempt, cube=c, target=t, dist=dist)
            if dist < 0.015 and attempt > 0:
                break
            u = dvec / max(dist, 1e-6)
            yaw = wrap(math.atan2(u[1], u[0]), math.pi)
            start = c - 0.05 * u
            end = t - (0.020 if attempt == 0 else 0.025) * u
            # close gripper while travelling to above the start
            rb.move_to([start[0], start[1], 0.12], yaw, self.g(True), vmax=0.02, label="push_travel")
            if rb.fingers > 0.5 * rb.f_open:
                self.close_gripper()
            self.push_line(start, end, yaw, self.g(True), 0.02, "push")
            # retreat backwards and up, then check
            back = end - 0.03 * u
            rb.move_to([back[0], back[1], 0.02], yaw, self.g(True), vmax=0.008, max_iter=15, label="push_back")
            rb.move_to([back[0], back[1], 0.20], None, self.g(True), vmax=0.02, label="push_up")
            rb.move_to([HOME[0], HOME[1], 0.45], None, self.g(True), vmax=0.025, label="push_clear")
            o2 = self.perceive("push_check%d" % attempt)
            if o2 is None or o2["cube"] is None or o2["target"] is None:
                break
            err = float(np.linalg.norm(o2["cube"] - o2["target"]))
            self.log("push_result", attempt=attempt, err=err)
            if err < 0.02:
                break
            o = o2
        self.open_gripper()
        return True

    # ------------------------------------------------------------------
    def run_peg(self, o):
        rb = self.rb
        held = False
        for attempt in range(3):
            pc = np.asarray(o["peg"]); ang = wrap(o["peg_angle"], math.pi)
            yg = ang
            grasp = pc - 0.05 * R2(yg)
            self.log("peg_grasp_plan", attempt=attempt, peg=pc, ang=ang, grasp=grasp)
            rb.move_to([grasp[0], grasp[1], 0.20], yg, self.g(False), vmax=0.02, label="peg_above")
            self.ensure_open()
            rb.move_to([grasp[0], grasp[1], 0.05], yg, self.g(False), vmax=0.012, label="peg_pre")
            rb.move_to([grasp[0], grasp[1], 0.01], yg, self.g(False), vmax=0.006, tol=0.003, label="peg_down")
            f = self.close_gripper()
            self.log("peg_closed", fingers=f)
            rb.move_to([grasp[0], grasp[1], 0.20], None, self.g(True), vmax=0.01, label="peg_lift")
            f2 = rb.fingers
            self.log("peg_lifted", fingers=f2)
            if f > 0.1 * rb.f_open and f2 > 0.1 * rb.f_open:
                held = True
                break
            self.open_gripper()
            rb.move_to([HOME[0], HOME[1], 0.45], None, self.g(False), vmax=0.025, label="peg_retreat")
            o2 = self.perceive("peg_retry")
            if o2 is not None and o2["peg"] is not None:
                o = dict(o, peg=o2["peg"], peg_angle=o2["peg_angle"])
        if not held:
            self.log("peg_not_held")
        for attempt in range(2):
            c = np.asarray(o["cube"]); t = np.asarray(o["target"])
            dvec = t - c; dist = float(np.linalg.norm(dvec)); u = dvec / max(dist, 1e-6)
            au = math.atan2(u[1], u[0])
            cands = [wrap(au + s * math.pi / 2) for s in (1, -1)]
            yp = min(cands, key=abs)
            xg = R2(yp)
            start = c - 0.10 * xg - 0.10 * u
            end = t - 0.10 * xg - 0.030 * u
            self.log("peg_push_plan", attempt=attempt, cube=c, target=t, dist=dist, yaw=yp, start=start, end=end)
            # travel high while rotating slowly (holding an off-centre peg)
            rb.move_to([start[0], start[1], 0.20], yp, self.g(True), vmax=0.015, rmax=0.10, label="peg_travel")
            self.push_line(start, end, yp, self.g(True), 0.02, "peg")
            if attempt == 1 or (rb.remaining is not None and rb.remaining < 120):
                break
            # check the result with the peg still in hand
            back = end - 0.04 * u
            rb.move_to([back[0], back[1], 0.02], yp, self.g(True), vmax=0.008, max_iter=15, label="peg_back")
            rb.move_to([back[0], back[1], 0.20], None, self.g(True), vmax=0.015, label="peg_up")
            rb.move_to([HOME[0], HOME[1], 0.45], None, self.g(True), vmax=0.02, label="peg_clear")
            o2 = self.perceive("peg_check")
            if o2 is None or o2["cube"] is None or o2["target"] is None:
                break
            err = float(np.linalg.norm(o2["cube"] - o2["target"]))
            self.log("peg_result", err=err)
            if err < 0.02:
                break
            o = dict(o, cube=o2["cube"], target=o2["target"])
        self.open_gripper()
        return True

    # ------------------------------------------------------------------
    def run(self):
        rb = self.rb
        t_start = time.time()
        try:
            r, js, texts, info = rb.observe("initial")
            self.log("initial_reply", info=info, text=(texts[0][:3000] if texts else None))
        except Exception:
            self.log("initial_observe_error", err=traceback.format_exc()[-1500:])
            return
        reply_imgs = list(rb.extra_images)
        try:
            sj, stexts = rb.status()
            self.log("status_reply", text=(stexts[0][:3000] if stexts else None))
        except Exception:
            pass
        if rb.front is not None:
            self.save_img("initial_front.png", rb.front)
        if rb.wrist is not None:
            self.save_img("initial_wrist.png", rb.wrist)
        manner = self.determine_manner(reply_imgs, t_start)
        self.calibrate()
        o = P.perceive_front(rb.front) if rb.front is not None else None
        if o is not None:
            self.log("perceive", tag="initial", cube=o["cube"], cube_yaw=o["cube_yaw"], target=o["target"],
                     peg=o["peg"], peg_angle=o["peg_angle"], n_cube=o["n_cube"], n_top=o["n_top"],
                     n_target=o["n_target"], n_peg=o["n_peg"])
        if o is None or o["cube"] is None or o["target"] is None:
            self.log("perception_failed")
            return
        if manner == "peg" and o["peg"] is None:
            self.log("peg_not_found_fallback_push")
            manner = "push"
        if rb.state is None:
            self.log("no_state_virtual_mode")
            rb.enable_virtual()
        try:
            self.probe_gripper()
            if manner == "pick":
                self.run_pick(o)
            elif manner == "peg":
                self.run_peg(o)
            else:
                self.run_push(o)
            self.log("done", manner=manner, steps=rb.steps, calls=rb.ncalls, success=rb.success)
        except EpisodeEnded:
            self.log("episode_ended", steps=rb.steps, success=rb.success)


def main(ctx):
    m = None
    try:
        m = Mission(ctx)
        m.run()
    except Exception:
        try:
            if m is not None:
                m.log("fatal", err=traceback.format_exc()[-2000:])
            else:
                print("fatal", traceback.format_exc()[-2000:])
        except Exception:
            pass
    try:
        if m is not None:
            m.log("exit", elapsed=time.time() - m.t0, steps=m.rb.steps, calls=m.rb.ncalls)
    except Exception:
        pass
