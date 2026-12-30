"""MoveCube controller v1 (written blind: only one simulator attempt exists).

Pipeline (each step logs; nothing may raise out of main):
  INIT      observe, parse state/images, plus_status, gripper open/close calibration,
            axis-sign check (small moves)                       -> PERCEIVE
  PERCEIVE  front (+wrist) analysis: table plane, cube, peg, goal -> METHOD (fail: retry once
            after raising the arm, else END)
  METHOD    instruction keywords > video classification > default "pick"
  EXECUTE   pick | push | peg, each with closed-loop re-perception and retries -> VERIFY
  VERIFY    cube-goal distance from fresh perception; retry EXECUTE (bounded) or END
  END       retreat upward, return.
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from util import Log, wrap, wrap_mod, find_key, reply_json  # noqa: E402
from robot import Robot, GRIP_OPEN, GRIP_CLOSE  # noqa: E402
import percep  # noqa: E402
import video  # noqa: E402

VERSION = "movecube-v1"
WALL_BUDGET_S = 3300.0      # stop well before the 4500 s episode limit (startup included)
DEFAULT_METHOD = "pick"
SAFE_DZ = 0.12              # transit height above table
GOAL_TOL = 0.012            # m, aim tolerance for cube centre vs goal centre
MAX_EXEC_ATTEMPTS = 4


class VirtualGoal:
    def __init__(self, xy):
        self.xy = np.asarray(xy, float)
        self.len = 0.05
        self.wid = 0.05
        self.n = 50
        self.kind = "video"

    def summary(self):
        return {"kind": "video_goal", "xy": np.round(self.xy, 4).tolist()}


class Ctrl:
    def __init__(self, ctx):
        self.log = Log()
        self.t0 = time.time()
        self.robot = Robot(ctx, self.log, self.t0 + WALL_BUDGET_S)
        self.ctx = ctx
        self.table_z = None
        self.zc = None          # EE z when fingertips touch the table
        self.frames = []
        self.video_info = {}
        self.side = 0.04
        self.g_open = None
        self.g_closed = None
        self.method = None
        self.scene = None
        self.phase_t = {}
        self.home = None

    # ------------------------------------------------------------------ helpers
    def phase(self, name):
        self.phase_t[name] = (round(time.time() - self.t0, 1), self.robot.nsteps)
        self.log("=== PHASE", name, "t=%.1f" % (time.time() - self.t0), "steps", self.robot.nsteps,
                 "remaining", self.robot.remaining)

    def done(self):
        return self.robot.complete or self.robot.ended or self.robot.time_left() < 30

    def held(self):
        if self.g_open is None or self.g_closed is None:
            return None
        g = self.robot.grip
        span = self.g_open - self.g_closed
        if abs(span) < 1e-6:
            return None
        frac = (g - self.g_closed) / span
        return frac > 0.12

    def perceive(self, cam="front", tag="", stride=8):
        r = self.robot
        try:
            o = r.observe()
            res = percep.analyze(r, o, cam, table_z=self.table_z, stride=stride, log=self.log,
                                 tag=tag)
            if res is not None:
                self.log.save_img(res["img"], "%s_%s" % (cam, tag))
            return res
        except Exception:
            self.log.exc("perceive " + cam)
            return None

    def find_cube(self, near=None, max_dist=0.08, cams=("front",)):
        for cam in cams:
            res = self.perceive(cam, "cube")
            if res is None:
                continue
            c = percep.pick_cube(res["objs"], near=near, max_dist=max_dist)
            if c is not None:
                return c, res
        return None, None

    def go_home(self, grip=None):
        r = self.robot
        if self.home is None:
            return
        self.raise_to(SAFE_DZ, grip)
        h = self.home.copy()
        h[2] = max(h[2], self.zc + SAFE_DZ)
        r.move_to(h, yaw=None, grip=grip, vmax=0.03, tol=0.01, max_iter=8, label="home")

    def locate_cube(self, expected=None, max_dist=0.12):
        """Escalation: front in place -> wrist in place -> home pose front -> anywhere."""
        c, res = self.find_cube(near=expected, max_dist=max_dist, cams=("front", "wrist"))
        if c is not None:
            return c, res
        self.log("locate_cube: not visible in place; going home")
        self.go_home()
        c, res = self.find_cube(near=expected, max_dist=max_dist * 2)
        if c is None:
            c, res = self.find_cube()
        return c, res

    def raise_to(self, dz=SAFE_DZ, grip=None, yaw=None):
        p = self.robot.pos
        base = self.zc if self.zc is not None else (self.table_z if self.table_z is not None
                                                    else p[2] - dz)
        p[2] = max(p[2], base + dz)
        return self.robot.move_to(p, yaw=yaw, grip=grip, vmax=0.025, label="raise")

    # ------------------------------------------------------------------ INIT
    def init(self):
        r = self.robot
        self.phase("init")
        o = r.observe()
        self.log("version", VERSION)
        self.log("obs keys", list(o.js.keys())[:40])
        self.log("instruction:", repr(o.instruction))
        self.log("step_id", o.step_id, "state", None if o.state is None else np.round(o.state, 4).tolist())
        self.log("images", o.n_images, o.image_modes[:12], "extra_rgb", len(o.extra_rgb))
        self.log.save_json(o.js, "obs0.json")
        self.log.save_img(o.front, "front0")
        self.log.save_img(o.wrist, "wrist0")
        self.obs0 = o
        try:
            st = self.ctx.call("plus_status")
            js = reply_json(st)
            self.log.save_json(js, "plus_status.json")
            self.log("plus_status:", str(js)[:1500])
            if r.remaining is None:
                lim = find_key(js, ["remaining_steps", "steps_remaining", "remaining"])
                if isinstance(lim, (int, float)):
                    r.remaining = int(lim)
            if not o.instruction:
                ins = find_key(js, ["instruction"], (str,))
                if ins:
                    o.instruction = ins
        except Exception:
            self.log.exc("plus_status")
        try:
            self.frames = list(o.extra_rgb)
            if len(self.frames) < 4:
                self.frames = video.load_frames(self.log, o.front, o.wrist)
        except Exception:
            self.log.exc("load frames")
            self.frames = []
        if r.state is None:
            self.log("FATAL: no state parsed")
            return False
        r.init_ref()
        try:
            words = [w.strip(".,;:!?'\"") for w in (o.instruction or "").lower().split()]
            for i, w in enumerate(words):
                if w in percep.COLOR_WORDS and i + 1 < len(words) and words[i + 1].startswith(("cube", "block")):
                    percep.PREFERRED_COLOR = percep.COLOR_WORDS[w]
                    self.log("preferred cube colour", w)
                    break
        except Exception:
            self.log.exc("colour words")
        # gripper calibration
        r.gripper(GRIP_OPEN, 8)
        self.g_open = r.grip
        r.gripper(GRIP_CLOSE, 10)
        self.g_closed = r.grip
        r.gripper(GRIP_OPEN, 10)
        self.g_open = max(self.g_open, r.grip) if self.g_open > self.g_closed else r.grip
        self.log("gripper open %.4f closed %.4f" % (self.g_open, self.g_closed))
        if r.remaining is None or r.remaining > 250:
            self.check_axes()
        else:
            self.log("skip axis check: remaining", r.remaining)
        self.home = r.pos.copy()
        return True

    def check_axes(self):
        """Move +z, +x, +y by 2 cm and back; detect flipped axes."""
        r = self.robot
        M = np.eye(3)
        try:
            for ax in (2, 0, 1):
                p0 = r.pos
                d = np.zeros(3)
                d[ax] = 0.02
                r.step(r.rows_for(d / 2, np.zeros(3), GRIP_OPEN, 2))
                r.hold(2, GRIP_OPEN)
                moved = r.pos - p0
                self.log("axis", ax, "cmd +0.02 measured", np.round(moved, 4).tolist())
                if abs(moved[ax]) < 0.004:
                    k = int(np.argmax(np.abs(moved)))
                    if abs(moved[k]) > 0.008:
                        M[:, ax] = 0
                        M[k, ax] = np.sign(moved[k])
                elif moved[ax] < 0:
                    M[ax, ax] = -1
                r.step(r.rows_for(-d / 2, np.zeros(3), GRIP_OPEN, 2))
                r.hold(1, GRIP_OPEN)
            if np.linalg.matrix_rank(M) == 3 and not np.allclose(M, np.eye(3)):
                self.log("AXIS MAP CHANGED", M.tolist())
                r.pos_map = M
            # yaw sign
            y0 = r.close_yaw()
            r.step([[0, 0, 0, 0, 0, 0.3, GRIP_OPEN]] * 2)
            r.hold(1, GRIP_OPEN)
            dy = wrap(r.close_yaw() - y0)
            self.log("yaw cmd +0.3 rad measured %.3f" % dy)
            if dy < -0.1:
                r.rot_sign = -1.0
                self.log("ROT SIGN FLIPPED")
            r.move_to(r.pos, yaw=y0, grip=GRIP_OPEN, label="yaw back")
        except Exception:
            self.log.exc("check_axes")

    # ------------------------------------------------------------------ PERCEIVE
    def perceive_scene(self):
        self.phase("perceive")
        r = self.robot
        res = self.perceive("front", "scene")
        if res is None:
            return False
        self.table_z = res["table_z"]
        if self.zc is None:
            self.zc = self.table_z
        cube = percep.pick_cube(res["objs"])
        if cube is None:
            self.log("no cube at stride 8; dense stride 4 pass")
            res4 = self.perceive("front", "scene_dense", stride=4)
            if res4 is not None:
                c4 = percep.pick_cube(res4["objs"])
                if c4 is not None:
                    res, cube = res4, c4
        peg = percep.pick_peg(res["objs"])
        goal = percep.pick_goal(res["flats"])
        # wrist view from the start pose as a second opinion
        try:
            resw = percep.analyze(r, r.obs, "wrist", table_z=self.table_z, log=self.log, tag="scene")
        except Exception:
            self.log.exc("wrist scene")
            resw = None
        if resw is not None:
            self.log.save_img(resw["img"], "wrist_scene")
            if cube is None:
                cube = percep.pick_cube(resw["objs"])
            gw = percep.pick_goal(resw["flats"])
            if goal is None:
                goal = gw
            elif gw is not None and gw is not goal and gw.n > goal.n \
                    and np.linalg.norm(gw.xy - goal.xy) < 0.06:
                self.log("goal: wrist view better supported (n %d vs %d)" % (gw.n, goal.n))
                goal = gw
            if peg is None:
                peg = percep.pick_peg(resw["objs"])
        if goal is None:
            others = [t for t in res["objs"] if t.label == "other" and t is not cube]
            if others:
                goal = max(others, key=lambda t: t.n)
                self.log("goal fallback: elevated 'other' object", goal.summary())
        # wrist-centre frame sanity check
        try:
            o = r.obs
            H, W = o.wrist.shape[:2]
            Pc = r.backproject(o.step_id, "wrist", [[W / 2, H / 2]])[0]
            self.log("wrist centre world", np.round(Pc, 4).tolist(), "tcp", np.round(r.pos, 4).tolist())
            if np.isfinite(Pc).all():
                dxy = Pc[:2] - r.pos[:2]
                if np.linalg.norm(dxy) > 0.3 and r.R[2, 2] < -0.9:
                    r.frame_offset[:2] += dxy
                    r.state[:2] += dxy
                    self.log("FRAME OFFSET applied", np.round(r.frame_offset, 4).tolist())
        except Exception:
            self.log.exc("frame check")
        self.scene = {"img": res["img"], "table_z": self.table_z, "cube": cube, "peg": peg,
                      "goal": goal, "res": res}
        self.log("SCENE cube", cube.summary() if cube else None)
        self.log("SCENE peg", peg.summary() if peg else None)
        self.log("SCENE goal", goal.summary() if goal else None)
        if cube is not None:
            self.side = float(np.clip(np.median([cube.hmax, cube.len, cube.wid]), 0.02, 0.07))
            self.log("cube side estimate %.4f" % self.side)
        return cube is not None

    def goal_from_video(self):
        info = self.video_info or {}
        E = info.get("E")
        if E is None or getattr(self, "proj", None) is None or not info.get("cube_moved"):
            return None
        M = self.proj
        z = self.table_z + 0.6 * self.side
        u, v = E
        A = np.array([[M[0, 0] - u * M[2, 0], M[0, 1] - u * M[2, 1]],
                      [M[1, 0] - v * M[2, 0], M[1, 1] - v * M[2, 1]]])
        b = -np.array([(M[0, 2] - u * M[2, 2]) * z + M[0, 3] - u * M[2, 3],
                       (M[1, 2] - v * M[2, 2]) * z + M[1, 3] - v * M[2, 3]])
        try:
            xy = np.linalg.solve(A, b)
        except Exception:
            return None
        return VirtualGoal(xy)

    def touch_down(self):
        """Lower closed fingers onto free table to measure the EE height at contact."""
        r = self.robot
        if r.remaining is not None and r.remaining < 250:
            self.log("skip touch-down: remaining", r.remaining)
            return
        self.phase("touch-down")
        tz = self.table_z
        things = [t for t in (self.scene.get("cube"), self.scene.get("peg"), self.scene.get("goal"))
                  if t is not None]
        res = self.scene["res"]
        P = res["grid_P"]
        okP = np.isfinite(P).all(1)
        table_pts = P[okP & (np.abs(P[:, 2] - tz) < 0.004)]
        home = r.pos[:2]
        cands = [home] + [home + rr * np.array([math.cos(a), math.sin(a)])
                          for rr in (0.06, 0.12, 0.18, 0.25)
                          for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        spot = None
        for c in cands:
            clear = all(np.linalg.norm(c - t.xy) > 0.05 + 0.5 * t.len for t in things)
            on_table = len(table_pts) and np.min(np.linalg.norm(table_pts[:, :2] - c, axis=1)) < 0.02
            if clear and on_table:
                spot = c
                break
        if spot is None:
            self.log("touch-down: no clear spot")
            return
        r.gripper(GRIP_CLOSE, 6)
        r.move_to([spot[0], spot[1], tz + 0.06], yaw=None, grip=GRIP_CLOSE, vmax=0.03, tol=0.006,
                  label="touch pre")
        slow = 0
        zc = None
        for _ in range(30):
            if not r.can_act():
                break
            z0 = r.pos[2]
            r.step(r.rows_for([0, 0, -0.005], np.zeros(3), GRIP_CLOSE, 2))
            dz = z0 - r.pos[2]
            if dz < 0.003:
                slow += 1
                if slow >= 2:
                    zc = r.pos[2]
                    break
            else:
                slow = 0
            if r.pos[2] < tz - 0.03:
                break
        r.move_to([r.pos[0], r.pos[1], tz + 0.10], yaw=None, grip=GRIP_CLOSE, vmax=0.03, tol=0.01,
                  label="touch up")
        r.gripper(GRIP_OPEN, 8)
        if zc is not None and -0.015 < zc - tz < 0.15:
            self.zc = zc + 0.002
            r.ee_off = max(0.0, zc - tz)
            self.log("touch-down contact EE z %.4f (table %.4f, offset %.4f)" % (zc, tz, zc - tz))
        else:
            self.log("touch-down inconclusive", zc)

    # ------------------------------------------------------------------ METHOD
    def choose_method(self):
        self.phase("method")
        ins = (self.obs0.instruction or "").lower()
        m = None
        if any(k in ins for k in ("peg", "stick", "tool", "rod")):
            m = "peg"
        elif any(k in ins for k in ("pick", "grasp", "lift", "place", "carry")):
            m = "pick"
        elif "push" in ins:
            m = "push"
        if m is not None and not any(k in ins for k in ("same", "video", "demonstrat", "shown",
                                                        "imitat", "way")):
            self.log("method from instruction:", m)
            return m
        self.log("instruction keyword guess:", m)
        try:
            frames = self.frames
            up = None
            self.proj = None
            try:
                res = self.scene["res"]
                M, rms = percep.fit_projection(res["grid_uv"], res["grid_P"])
                self.log("projection fit rms px", round(rms, 2))
                c = self.scene["cube"]
                if M is not None and rms < 3 and c is not None:
                    p0 = np.array([c.xy[0], c.xy[1], self.table_z + self.side / 2])
                    p1 = p0 + np.array([0, 0, 0.05])
                    uv = percep.project(M, np.stack([p0, p1]))
                    up = uv[1] - uv[0]
                    self.log("image up-vector for 5cm lift", np.round(up, 2).tolist())
            except Exception:
                self.log.exc("projection")
            if frames:
                self.log.save_img(frames[0], "video_first")
                self.log.save_img(frames[len(frames) // 2], "video_mid")
            self.proj = M if (M is not None and rms < 3) else None
            vm, info = video.classify(frames, self.scene, self.log, up_img=up)
            self.video_info = info
            self.log("video method", vm, info)
            if vm is not None:
                if vm == "peg" and self.scene.get("peg") is None:
                    self.log("video says peg but no peg found -> push")
                    vm = "push"
                return vm
        except Exception:
            self.log.exc("video classify")
        if m is not None:
            return m
        return DEFAULT_METHOD

    # ------------------------------------------------------------------ geometry
    def goal_xy(self):
        return self.scene["goal"].xy.copy()

    def cube_goal_dist(self, cube):
        return float(np.linalg.norm(cube.xy - self.goal_xy()))

    def cube_at_goal(self):
        try:
            c, _ = self.locate_cube(expected=self.goal_xy(), max_dist=0.25)
            if c is None:
                return False
            d = self.cube_goal_dist(c)
            self.log("cube_at_goal check dist %.4f" % d)
            return d < 0.02
        except Exception:
            self.log.exc("cube_at_goal")
            return False

    def refresh_goal(self, res):
        """Re-detect the goal near the previous estimate (cube may occlude part)."""
        try:
            g0 = self.scene["goal"]
            cand = [t for t in res["flats"] if np.linalg.norm(t.xy - g0.xy) < 0.05 and t.n >= 0.6 * g0.n]
            if cand:
                g = max(cand, key=lambda t: t.n)
                cube_far = all(np.linalg.norm(t.xy - g0.xy) > 0.5 * g0.len + self.side + 0.02
                               for t in res["objs"] if t.label == "cube")
                if g.n >= g0.n * 1.2 and cube_far:
                    self.log("goal refreshed", g.summary())
                    self.scene["goal"] = g
        except Exception:
            pass

    # ------------------------------------------------------------------ PICK
    def do_pick(self):
        r = self.robot
        tz = self.zc
        cube = self.scene["cube"]
        for attempt in range(MAX_EXEC_ATTEMPTS):
            if self.done():
                return
            self.phase("pick attempt %d" % attempt)
            if cube is None:
                cube, _ = self.find_cube()
                if cube is None:
                    self.log("pick: cube not found")
                    return
            side = self.side
            yaw = r.close_yaw() + wrap_mod(cube.angle + math.pi / 2 - r.close_yaw(), math.pi / 2)
            if attempt >= 2:
                yaw += math.pi / 4 * (1 if attempt == 2 else -1)
            r.gripper(GRIP_OPEN, 6)
            self.raise_to(SAFE_DZ, GRIP_OPEN)
            hover = np.array([cube.xy[0], cube.xy[1], tz + side + 0.10])
            r.move_to(hover, yaw=yaw, grip=GRIP_OPEN, vmax=0.025, label="hover cube")
            # wrist refine
            c2 = None
            for _ in range(2):
                resw = self.perceive("wrist", "pick_refine")
                if resw is None:
                    break
                c2 = percep.pick_cube(resw["objs"], near=cube.xy, max_dist=0.06)
                if c2 is None:
                    break
                self.log("wrist refine cube", c2.summary())
                yaw = r.close_yaw() + wrap_mod(c2.angle + math.pi / 2 - r.close_yaw(), math.pi / 2) \
                    if attempt < 2 else yaw
                hover = np.array([c2.xy[0], c2.xy[1], tz + side + 0.10])
                res_m = r.move_to(hover, yaw=yaw, grip=GRIP_OPEN, vmax=0.015, tol=0.003,
                                  label="hover refine")
                if np.linalg.norm(c2.xy - cube.xy) < 0.004:
                    cube = c2
                    break
                cube = c2
            gz = tz + float(np.clip(side * 0.5, 0.012, 0.03))
            r.move_to([cube.xy[0], cube.xy[1], tz + side + 0.03], yaw=yaw, grip=GRIP_OPEN,
                      vmax=0.02, label="pre-grasp")
            res_d = r.move_to([cube.xy[0], cube.xy[1], gz], yaw=yaw, grip=GRIP_OPEN, vmax=0.01,
                              tol=0.004, max_iter=10, label="descend")
            self.log("descend result", res_d, "pos", np.round(r.pos, 4).tolist())
            r.gripper(GRIP_CLOSE, 12)
            h1 = self.held()
            self.log("after close grip=%.4f held=%s" % (r.grip, h1))
            lift = np.array([r.pos[0], r.pos[1], tz + side + 0.10])
            r.move_to(lift, yaw=yaw, grip=GRIP_CLOSE, vmax=0.02, label="lift")
            r.hold(3, GRIP_CLOSE)
            h2 = self.held()
            self.log("after lift grip=%.4f held=%s" % (r.grip, h2))
            if h2 is False:
                self.log("pick: grasp failed; re-perceive")
                r.gripper(GRIP_OPEN, 8)
                cube, _ = self.locate_cube(expected=cube.xy, max_dist=0.15)
                continue
            # carry
            g = self.goal_xy()
            r.move_to([g[0], g[1], tz + side + 0.10], yaw=None, grip=GRIP_CLOSE, vmax=0.025,
                      label="carry")
            r.move_to([g[0], g[1], tz + side + 0.10], yaw=None, grip=GRIP_CLOSE, vmax=0.01,
                      tol=0.003, label="carry fine")
            place_z = tz + side * 0.5 + 0.012
            r.move_to([g[0], g[1], place_z], yaw=None, grip=GRIP_CLOSE, vmax=0.012, tol=0.004,
                      max_iter=10, label="lower")
            r.gripper(GRIP_OPEN, 10)
            r.move_to([g[0], g[1], tz + side + 0.12], yaw=None, grip=GRIP_OPEN, vmax=0.02,
                      label="retreat")
            if self.robot.complete:
                self.log("task_complete after place")
                return
            # verify
            cube, res = self.locate_cube(expected=g, max_dist=0.2)
            if cube is not None:
                if res is not None:
                    self.refresh_goal(res)
                d = self.cube_goal_dist(cube)
                self.log("verify pick: cube-goal dist %.4f" % d)
                if d < 0.02:
                    return
                if d < 0.06 and attempt >= 1:
                    # small residual: nudge by pushing would change the method; re-pick instead
                    pass
            else:
                cube, _ = self.find_cube()
                if cube is None:
                    self.log("verify: cube not found anywhere")
                    return

    # ------------------------------------------------------------------ PUSH (gripper or peg tip)
    def push_cycles(self, tool_len=0.0, z_push=None, max_cycles=8, grip=GRIP_CLOSE, yaw_fn=None):
        """Push cube to goal. tool_len: distance from TCP to tool tip along push dir."""
        r = self.robot
        tz = self.zc
        side = self.side
        cube = self.scene["cube"]
        finger = 0.012 if tool_len == 0 else 0.008
        if z_push is None:
            z_push = tz + float(np.clip(0.35 * side, 0.01, 0.02))
        lost = 0
        off_corr = 0.0
        for cyc in range(max_cycles):
            if self.done():
                return
            if cube is None:
                cube, _ = self.find_cube()
                if cube is None:
                    lost += 1
                    if lost > 1:
                        return
                    continue
            g = self.goal_xy()
            d = g - cube.xy
            D = float(np.linalg.norm(d))
            self.log("push cycle", cyc, "cube", np.round(cube.xy, 4).tolist(), "goal",
                     np.round(g, 4).tolist(), "dist %.4f" % D)
            if D < GOAL_TOL:
                return
            u = d / D
            ang = math.atan2(u[1], u[0])
            yaw = yaw_fn(ang) if yaw_fn else r.close_yaw() + wrap_mod(ang + math.pi / 2 - r.close_yaw(), math.pi)
            off = side / 2 + finger + tool_len + off_corr
            pre = cube.xy - u * (off + 0.035)
            self.raise_to(SAFE_DZ * 0.8, grip, yaw=yaw)
            r.move_to([pre[0], pre[1], tz + side + 0.06], yaw=yaw, grip=grip, vmax=0.025,
                      label="pre-push high")
            r.move_to([pre[0], pre[1], z_push], yaw=yaw, grip=grip, vmax=0.015, tol=0.004,
                      label="pre-push low")
            # push segment: at most 8 cm per cycle, stop slightly short of the goal
            tcp_end = g - u * (off - 0.002)
            cur = r.pos[:2]
            togo = float((tcp_end - cur) @ u)
            seg = min(togo, 0.11)
            if seg <= 0.003:
                self.log("push: nothing to go")
            else:
                tgt = cur + u * seg
                rem = r.move_line([tgt[0], tgt[1], z_push], yaw=yaw, grip=grip, step=0.008,
                                  label="push")
                self.log("push seg %.3f residual %.4f" % (seg, rem))
            if self.robot.complete:
                self.log("task_complete during push")
                return
            tcp_final = r.pos[:2].copy()
            # back off and look
            back = r.pos[:2] - u * 0.03
            r.move_to([back[0], back[1], z_push + 0.005], yaw=yaw, grip=grip, vmax=0.015,
                      label="back off")
            self.raise_to(side + 0.08, grip, yaw=yaw)
            exp = cube.xy + u * max(seg - 0.035 + 0.0, 0.0)
            cube2, res = self.locate_cube(expected=exp, max_dist=0.12)
            if cube2 is not None and np.linalg.norm(cube2.xy - cube.xy) > 0.006:
                pred = tcp_final + u * off
                e = float((cube2.xy - pred) @ u)
                if abs(e) < 0.06:
                    off_corr = float(np.clip(off_corr + 0.8 * e, -0.05, 0.05))
                self.log("push contact-offset error %.4f -> corr %.4f" % (e, off_corr))
            if res is not None:
                self.refresh_goal(res)
            cube = cube2

    def do_push(self):
        r = self.robot
        self.phase("push")
        r.gripper(GRIP_CLOSE, 10)
        self.push_cycles(tool_len=0.0, grip=GRIP_CLOSE)

    # ------------------------------------------------------------------ PEG
    def do_peg(self):
        r = self.robot
        tz = self.zc
        peg = self.scene["peg"]
        cube = self.scene["cube"]
        if peg is None:
            self.log("peg: none -> push")
            return self.do_push()
        for attempt in range(3):
            if self.done():
                return
            self.phase("peg grasp %d" % attempt)
            a = np.array([math.cos(peg.angle), math.sin(peg.angle)])
            L = float(np.clip(peg.len, 0.06, 0.4))
            hp = float(np.clip(peg.hmax, 0.01, 0.06))
            g = self.goal_xy()
            u = (g - cube.xy)
            u = u / (np.linalg.norm(u) + 1e-9)
            ang_u = math.atan2(u[1], u[0])
            grip_in = min(0.035, L * 0.25)
            # choose the end to hold so that the tip points nearest to u
            best = None
            for s in (1.0, -1.0):
                tip_dir = s * a
                th = wrap(ang_u - math.atan2(tip_dir[1], tip_dir[0]))
                gp = peg.xy - tip_dir * (L / 2 - grip_in)
                yaw_g = r.close_yaw() + wrap_mod(peg.angle + math.pi / 2 - r.close_yaw(), math.pi)
                cost = abs(th) + abs(wrap(yaw_g - r.close_yaw())) * 0.5
                # avoid grasp points close to the cube
                if np.linalg.norm(gp - cube.xy) < 0.05:
                    cost += 3
                if best is None or cost < best[0]:
                    best = (cost, s, th, gp, yaw_g)
            _, s, th, gp, yaw_g = best
            if attempt == 1:
                yaw_g += math.pi / 2  # closing-axis convention may be wrong
            tool_len = L - grip_in
            self.log("peg plan: L %.3f hp %.3f hold end %d grasp %s yaw_g %.2f rot %.2f tool %.3f" %
                     (L, hp, s, np.round(gp, 3).tolist(), yaw_g, th, tool_len))
            r.gripper(GRIP_OPEN, 6)
            self.raise_to(SAFE_DZ, GRIP_OPEN)
            r.move_to([gp[0], gp[1], tz + hp + 0.10], yaw=yaw_g, grip=GRIP_OPEN, vmax=0.025,
                      label="hover peg")
            resw = self.perceive("wrist", "peg_refine")
            if resw is not None:
                p2 = percep.pick_peg(resw["objs"], near=peg.xy, max_dist=0.08)
                if p2 is not None:
                    self.log("wrist refine peg", p2.summary())
                    # keep the chosen end: recompute grasp point along refined axis
                    a2 = np.array([math.cos(p2.angle), math.sin(p2.angle)])
                    if a2 @ a < 0:
                        a2 = -a2
                    L2 = float(np.clip(p2.len, 0.06, 0.4))
                    if abs(L2 - L) < 0.06:
                        L = 0.5 * (L + L2)
                    gp = p2.xy - s * a2 * (L / 2 - grip_in)
                    ang2 = math.atan2(a2[1], a2[0])
                    yaw_g = r.close_yaw() + wrap_mod(ang2 + math.pi / 2 - r.close_yaw(), math.pi)
                    if attempt == 1:
                        yaw_g += math.pi / 2
                    tool_len = L - grip_in
                    peg = p2
                    r.move_to([gp[0], gp[1], tz + hp + 0.10], yaw=yaw_g, grip=GRIP_OPEN,
                              vmax=0.015, tol=0.003, label="hover peg refine")
            gz = tz + float(np.clip(hp * 0.5, 0.01, 0.03))
            r.move_to([gp[0], gp[1], tz + hp + 0.03], yaw=yaw_g, grip=GRIP_OPEN, vmax=0.02,
                      label="pre-grasp peg")
            r.move_to([gp[0], gp[1], gz], yaw=yaw_g, grip=GRIP_OPEN, vmax=0.01, max_iter=10,
                      label="descend peg")
            r.gripper(GRIP_CLOSE, 12)
            r.move_to([r.pos[0], r.pos[1], tz + SAFE_DZ], yaw=yaw_g, grip=GRIP_CLOSE, vmax=0.02,
                      label="lift peg")
            r.hold(2, GRIP_CLOSE)
            hl = self.held()
            self.log("peg held:", hl, "grip %.4f" % r.grip)
            if hl is False:
                r.gripper(GRIP_OPEN, 8)
                res = self.perceive("front", "peg_lost")
                if res is not None:
                    p3 = percep.pick_peg(res["objs"])
                    if p3 is not None:
                        peg = p3
                    c3 = percep.pick_cube(res["objs"])
                    if c3 is not None:
                        cube = c3
                        self.scene["cube"] = c3
                continue
            # rotate so the tip points along u: tip dir = s*a rotated by (yaw - yaw_g)
            self.phase("peg push")
            tip_ang0 = math.atan2(s * a[1], s * a[0])
            yaw_off = yaw_g - tip_ang0   # closing yaw minus tip angle (constant while held)

            def yaw_fn(ang, yaw_off=yaw_off):
                return ang + yaw_off
            z_push = tz + hp * 0.5 + 0.007
            self.push_cycles(tool_len=tool_len, z_push=z_push, grip=GRIP_CLOSE, yaw_fn=yaw_fn,
                             max_cycles=7)
            self.release_tool(tz, hp)
            return

    def release_tool(self, tz, hp):
        """Set the held peg down away from the cube, gently, then open and retreat."""
        r = self.robot
        if not r.can_act() or self.held() is False:
            return
        try:
            self.phase("release tool")
            cube = self.scene.get("cube")
            cxy = cube.xy if cube is not None else self.goal_xy()
            p = np.array(r.pos[:2], float)
            d = p - cxy
            nd = np.linalg.norm(d)
            d = d / nd if nd > 1e-6 else np.array([1.0, 0.0])
            yaw = r.close_yaw()
            r.move_to([r.pos[0], r.pos[1], tz + SAFE_DZ], yaw=yaw, grip=GRIP_CLOSE, vmax=0.02,
                      label="tool up")
            tgt = p + d * 0.06
            r.move_to([tgt[0], tgt[1], tz + SAFE_DZ], yaw=yaw, grip=GRIP_CLOSE, vmax=0.02,
                      label="tool away")
            r.move_to([tgt[0], tgt[1], tz + hp + 0.015], yaw=yaw, grip=GRIP_CLOSE, vmax=0.01,
                      max_iter=12, label="tool down")
            r.gripper(GRIP_OPEN, 8)
            r.move_to([r.pos[0], r.pos[1], tz + SAFE_DZ], yaw=yaw, grip=GRIP_OPEN, vmax=0.02,
                      label="tool retreat")
            if self.done():
                return
            c2, _ = self.locate_cube()
            if c2 is not None:
                self.log("after tool release cube-goal %.4f" % self.cube_goal_dist(c2))
        except Exception:
            self.log.exc("release tool")

    # ------------------------------------------------------------------ RUN
    def run(self):
        if not self.init():
            return
        ok = self.perceive_scene()
        if not ok:
            self.log("scene incomplete; raising arm and retrying perception")
            try:
                self.raise_to(0.25, GRIP_OPEN)
                ok = self.perceive_scene()
            except Exception:
                self.log.exc("perceive retry")
        if not ok:
            self.log("FAILED to perceive cube and goal; ending")
            return
        self.method = self.choose_method()
        self.log("METHOD:", self.method)
        try:
            vg = self.goal_from_video()
            if vg is not None:
                g = self.scene.get("goal")
                self.log("video end goal", vg.summary(), "flat goal", g.summary() if g else None,
                         "dist", None if g is None else round(float(np.linalg.norm(g.xy - vg.xy)), 4))
                if g is None or getattr(g, "kind", "") != "flat":
                    self.scene["goal"] = vg
        except Exception:
            self.log.exc("video goal")
        if self.scene.get("goal") is None:
            self.log("FAILED: no goal found; ending")
            return
        try:
            self.touch_down()
        except Exception:
            self.log.exc("touch-down")
        try:
            if self.method == "pick":
                self.do_pick()
                if not self.done() and not self.cube_at_goal():
                    self.log("pick did not finish; fallback push")
                    self.scene["cube"], _ = self.locate_cube()
                    if self.scene["cube"] is not None:
                        self.do_push()
            elif self.method == "push":
                self.do_push()
            elif self.method == "peg":
                self.do_peg()
        except Exception:
            self.log.exc("execute " + str(self.method))
        self.phase("end")
        if not self.robot.ended:
            try:
                self.raise_to(0.10)
                self.robot.hold(3)
            except Exception:
                self.log.exc("final retreat")


def main(ctx):
    c = None
    try:
        c = Ctrl(ctx)
        c.run()
    except Exception:
        try:
            if c is not None:
                c.log.exc("main")
        except Exception:
            pass
    finally:
        try:
            if c is not None:
                c.log("DONE steps", c.robot.nsteps, "complete", c.robot.complete, "ended",
                      c.robot.ended, "phases", c.phase_t, "wall %.1f" % (time.time() - c.t0))
        except Exception:
            pass
