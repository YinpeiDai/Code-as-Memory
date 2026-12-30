"""PickHighlight controller (plus_* tools).
Plan: detect highlighted cubes at home (steps ~10-25, wrist cam) -> track all cubes every step (front cam)
-> wait out the post-highlight shuffle -> press button -> wait shuffle -> for each target: wait still, pick, verify,
place back, wait shuffle -> press button (ends episode)."""
import os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import robot as rb
import scene
from tracker import Tracker

OUT = "/workspace/output"
HOVER = 0.15


class Logger:
    def __init__(self):
        self.t0 = time.time()
        try:
            os.makedirs(OUT, exist_ok=True)
            self.f = open(os.path.join(OUT, "controller_log.txt"), "a")
        except Exception:
            self.f = None

    def __call__(self, msg):
        line = "[%7.1f] %s" % (time.time() - self.t0, msg)
        print(line, flush=True)
        if self.f:
            try:
                self.f.write(line + "\n"); self.f.flush()
            except Exception:
                pass


def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


class Ctl:
    def __init__(self, ctx, log):
        self.log = log
        self.R = rb.Robot(ctx, log)
        self.T = None
        self.targets = []
        self.button = None
        self.button0 = None
        self.moved_since = 0  # steps
        self.max_motion = 0.0

    # ---------------- tracking -----------------
    def dets(self, ob):
        out = []
        try:
            cubes, buttons, pw = scene.parse_scene(ob, "front")
            out = [c["xy"] for c in cubes]
        except Exception as ex:
            self.log("front parse error %r" % ex)
        return out

    def hook(self, ob, n):
        if self.T is None:
            return
        d = self.dets(ob)
        low = ob.pos[2] < 0.12
        before = self.T.p.copy()
        self.T.update(d, dt=n, arm_xy=ob.pos[:2] if low else None, arm_r=0.07 if low else 0.0)
        mv = float(np.linalg.norm(self.T.p - before, axis=1).max()) if len(before) else 0.0
        self.last_motion = mv
        if mv > 0.002:
            self.motion_steps += 1
            self.still = 0
        else:
            self.still += n

    def wait_still(self, min_steps=0, n_still=8, max_steps=90, thr=0.002, need_motion=False):
        """Hold until tracks are still for n_still steps (after min_steps)."""
        self.still = 0
        m0 = self.motion_steps
        for i in range(max_steps):
            self.R.hold(1)
            if i + 1 >= min_steps and self.still >= n_still and (not need_motion or self.motion_steps > m0):
                self.log("wait_still: still after %d steps (motion steps %d) at step %s" %
                         (i + 1, self.motion_steps - m0, self.R.ob.step_id))
                return True
        self.log("wait_still: timeout %d steps (motion %d)" % (max_steps, self.motion_steps - m0))
        return False

    # ---------------- perception at home -----------------
    def detect(self):
        R = self.R
        ob = R.observe()
        self.log("start step %s pos %s" % (ob.step_id, np.round(ob.pos, 3)))
        R.grip = -1.0
        votes = []  # list of (xy, hl)
        btns = []
        while R.ob.step_id < 26:
            ob = R.hold(1)
            if ob.step_id < 12:
                continue
            cubes, buttons, pw = scene.parse_scene(ob, "wrist")
            votes.append([(c["xy"], c["hl"]) for c in cubes])
            for b in buttons:
                bxy, bz = scene.button_xy(b, pw)
                if 0.025 < bz < 0.045 and b["area"] > 30:
                    btns.append(bxy)
            if self.T is None and len(cubes) > 0:
                init = [c["xy"] for c in cubes]
                for fxy in self.dets(ob):
                    if min(np.linalg.norm(np.array(init) - fxy, axis=1)) > 0.03:
                        init.append(fxy)
                        self.log("added front-only cube %s" % np.round(fxy, 3))
                self.T = Tracker(init)
                self.motion_steps = 0; self.still = 0; self.last_motion = 0
                self.R.on_obs = self.hook
        # aggregate highlight score per track
        n = len(self.T.p)
        sc = [[] for _ in range(n)]
        for frame in votes:
            for xy, hl in frame:
                d = np.linalg.norm(self.T.p - xy, axis=1)
                k = int(np.argmin(d))
                if d[k] < 0.02 and hl is not None:
                    sc[k].append(hl)
        self.hl = [float(np.mean(s)) if s else 0.0 for s in sc]
        self.targets = [k for k in range(n) if self.hl[k] > 0.5]
        self.log("cubes %d: %s" % (n, " ".join("%d(%.3f,%.3f|%.2f)" % (k, p[0], p[1], self.hl[k])
                                                for k, p in enumerate(self.T.p))))
        self.log("targets %s" % self.targets)
        if btns:
            self.button = np.median(np.array(btns), 0)
        self.button0 = None if self.button is None else self.button.copy()
        self.log("button %s" % (None if self.button is None else np.round(self.button, 4)))

    def refresh_button(self):
        """Look for the button with the wrist camera at current pose (near previous estimate)."""
        try:
            cubes, buttons, pw = scene.parse_scene(self.R.ob, "wrist")
            best = None
            for b in buttons:
                bxy, bz = scene.button_xy(b, pw)
                if 0.025 < bz < 0.045 and b["area"] > 30:
                    d = np.linalg.norm(bxy - self.button) if self.button is not None else 0
                    if d < 0.05 and (best is None or d < best[0]):
                        best = (d, bxy)
            if best is not None:
                nb = 0.5 * (self.button + best[1]) if self.button0 is not None else best[1]
                if self.button0 is not None and np.linalg.norm(nb - self.button0) > 0.015:
                    nb = self.button0
                self.log("button refined %s -> %s (raw %s)" % (np.round(self.button, 4), np.round(nb, 4), np.round(best[1], 4)))
                self.button = nb
        except Exception as ex:
            self.log("refresh_button error %r" % ex)

    # ---------------- skills -----------------
    def press(self, z_stop=0.026):
        R = self.R
        b = self.button
        R.grip = 1.0
        R.move_to([b[0], b[1], HOVER], yaw=0.0, vmax=1.0, tol=0.006)
        self.refresh_button()
        b = self.button
        R.move_to([b[0], b[1], 0.07], yaw=0.0, vmax=0.6, tol=0.003)
        zmin = 1.0
        for i in range(30):
            ob = R.step([[(b[0] - R.ob.pos[0]) / 0.05, (b[1] - R.ob.pos[1]) / 0.05, -0.3, 0, 0, 0, 1.0]])
            zmin = min(zmin, ob.pos[2])
            if ob.pos[2] < z_stop:
                break
        self.log("press: zmin %.4f xy %s at step %s" % (zmin, np.round(R.ob.pos[:2], 4), R.ob.step_id))
        R.move_to([b[0], b[1], HOVER], yaw=0.0, vmax=0.8, tol=0.01)
        return zmin

    def locate(self, xy, radius=0.04):
        cubes, buttons, pw = scene.parse_scene(self.R.ob, "wrist")
        best = None
        for c in cubes:
            d = np.linalg.norm(c["xy"] - xy)
            if d < radius and (best is None or d < best[0]):
                best = (d, c)
        if best is None:
            return None
        t = scene.cube_top(pw, best[1]["pix"])
        return t

    def choose_yaw(self, yaw0, xy, k):
        others = [p for j, p in enumerate(self.T.p) if j != k]
        best = None
        for cand in (yaw0, yaw0 + np.pi / 2, yaw0 - np.pi / 2):
            if abs(cand) > np.pi / 2 + 1e-6:
                continue
            fd = np.array([-np.sin(cand), np.cos(cand)])
            clear = 1.0
            for o in others:
                for sgn in (1, -1):
                    clear = min(clear, np.linalg.norm(xy + sgn * 0.045 * fd - o))
            cost = -min(clear, 0.05) + 0.01 * abs(cand)
            if best is None or cost < best[0]:
                best = (cost, cand, clear)
        return best[1], best[2]

    def pick(self, k):
        R = self.R
        T = self.T
        T.frozen = {k}
        xy = T.p[k].copy()
        R.grip = -1.0
        R.move_to([xy[0], xy[1], HOVER], yaw=R.ob.yaw, vmax=1.0, tol=0.005)
        yaw = R.ob.yaw
        found = False
        for it in range(3):
            t = self.locate(xy)
            if t is None:
                self.log("pick %d: not found near %s (it %d)" % (k, np.round(xy, 3), it))
                R.hold(2)
                continue
            found = True
            xy = t["xy"]
            y0 = wrap90(t["yaw"]) if t["yaw"] is not None else 0.0
            yaw, clear = self.choose_yaw(y0, xy, k)
            self.log("pick %d: it %d xy %s yaw %.1f clear %.3f n %d" % (k, it, np.round(xy, 4), np.degrees(yaw), clear, t["n"]))
            if np.linalg.norm(R.ob.pos[:2] - xy) < 0.004 and abs(wrap90(R.ob.yaw - yaw)) < 0.05:
                break
            R.move_to([xy[0], xy[1], HOVER], yaw=yaw, vmax=0.6, tol=0.003)
        if not found:
            T.frozen = set()
            return False, None, None
        R.move_to([xy[0], xy[1], 0.07], yaw=yaw, vmax=0.6, tol=0.004)
        R.move_to([xy[0], xy[1], 0.02], yaw=yaw, vmax=0.25, tol=0.003, max_steps=40)
        R.set_grip(1.0, 8)
        R.move_to([xy[0], xy[1], 0.12], yaw=yaw, vmax=0.6, tol=0.01)
        f = R.ob.fingers
        ok = bool(f.min() > 0.008 and f.sum() < 0.07)
        self.log("pick %d: fingers %s ok %s step %s" % (k, np.round(f, 4), ok, R.ob.step_id))
        return ok, xy, yaw

    def place(self, k, xy, yaw):
        R = self.R
        R.move_to([xy[0], xy[1], 0.08], yaw=yaw, vmax=0.6, tol=0.004)
        R.move_to([xy[0], xy[1], 0.025], yaw=yaw, vmax=0.25, tol=0.003, max_steps=40)
        R.set_grip(-1.0, 8)
        self.T.p[k] = xy; self.T.v[k] = 0; self.T.miss[k] = 0
        self.T.frozen = set()
        R.move_to([xy[0], xy[1], HOVER], yaw=yaw, vmax=0.6, tol=0.01)

    def release_empty(self):
        R = self.R
        R.set_grip(-1.0, 8)
        R.move_to([R.ob.pos[0], R.ob.pos[1], HOVER], vmax=0.6, tol=0.01)

    # ---------------- main sequence -----------------
    def run(self):
        R = self.R
        self.motion_steps = 0; self.still = 0; self.last_motion = 0
        self.detect()
        if not self.targets:
            self.log("WARNING: no targets detected")
        # wait for the post-highlight shuffle to happen and finish
        self.still = 0
        m0 = self.motion_steps
        while R.ob.step_id < 200:
            R.hold(1)
            sid = R.ob.step_id
            moved = self.motion_steps > m0
            if moved and self.still >= 10:
                break
            if not moved and sid >= 140 and self.still >= 10:
                break
        self.log("shuffle1 done step %s motion steps %d; tracks %s" % (R.ob.step_id, self.motion_steps - m0,
                 " ".join("%d(%.3f,%.3f)" % (k, p[0], p[1]) for k, p in enumerate(self.T.p))))
        if self.button is None:
            self.log("ERROR no button")
            return
        self.press()
        self.wait_still(min_steps=15, n_still=8, max_steps=80)
        todo = list(self.targets)
        while todo:
            rem = R.ob.remaining if R.ob.remaining is not None else 9999
            if rem < 190:
                self.log("low steps (%s): stop picking, press" % rem)
                break
            pos = R.ob.pos[:2]
            todo.sort(key=lambda k: np.linalg.norm(self.T.p[k] - pos))
            k = todo[0]
            ok = False
            for attempt in range(3):
                okp, xy, yaw = self.pick(k)
                if okp:
                    self.place(k, xy, yaw)
                    ok = True
                    break
                self.log("pick %d attempt %d failed" % (k, attempt))
                self.release_empty()
                self.T.frozen = set()
                self.wait_still(min_steps=2, n_still=5, max_steps=30)
            todo.pop(0)
            self.log("target %d done ok=%s step %s rem %s" % (k, ok, R.ob.step_id, R.ob.remaining))
            self.wait_still(min_steps=14, n_still=8, max_steps=80)
        self.press()
        for i in range(20):
            R.hold(1)
        self.log("finished without episode end")


def main(ctx):
    log = Logger()
    c = Ctl(ctx, log)
    try:
        c.run()
    except rb.EpisodeOver:
        log("episode over at step %s" % (c.R.ob.step_id if c.R.ob is not None else None))
    except Exception as ex:
        log("EXCEPTION %r\n%s" % (ex, traceback.format_exc()))
