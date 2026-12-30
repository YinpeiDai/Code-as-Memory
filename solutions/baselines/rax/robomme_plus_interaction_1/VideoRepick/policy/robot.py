"""Robot wrapper around ctx: observe, step, pixel_to_position, motion primitives."""
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from util import (log, short, reply_json, get_state, get_step_id, episode_ended, task_complete,
                  parse_points, find_key, is_num, save_json)

POS_SCALE = 0.05   # m per unit action
ROT_SCALE = 0.5    # rad per unit action
GRIP_OPEN = -1.0
GRIP_CLOSE = 1.0


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.step_id = None
        self.ended = False
        self.complete = False
        self.steps_used = 0
        self.remaining = None
        self.last_json = {}
        self.last_result = None
        self.rot_ok = True          # rotation-convention trust flag
        self.p2p_time = []
        self.step_time = []
        self.n_step_calls = 0
        self.first_step_logged = False
        self.first_p2p_logged = False
        self.grip_cmd = GRIP_OPEN
        self.f_open = None
        self.f_hist = []
        self.rot_mode = "world"

    # ------------------------------------------------------------ basic calls
    def _absorb(self, j):
        st = get_state(j)
        if st is not None:
            self.state = st
            f = float(np.sum(st["fing"]))
            self.f_hist.append(f)
            if self.grip_cmd == GRIP_OPEN or self.f_open is None:
                self.f_open = f if self.f_open is None else max(self.f_open, f)
        sid = get_step_id(j)
        if sid is not None:
            self.step_id = sid
        if episode_ended(j):
            self.ended = True
        if task_complete(j):
            self.complete = True
        lim = find_key(j, ["episode_limits"])
        rem = None
        if isinstance(lim, dict):
            for k, v in lim.items():
                if "remain" in str(k).lower() and is_num(v):
                    rem = int(v)
        if rem is None:
            v = find_key(j, ["remaining_steps", "steps_remaining", "remaining"])
            if is_num(v):
                rem = int(v)
        if rem is not None:
            self.remaining = rem

    def observe(self):
        res = self.ctx.call("plus_observe")
        j = reply_json(res)
        self.last_json, self.last_result = j, res
        self._absorb(j)
        return res, j

    def status(self):
        try:
            res = self.ctx.call("plus_status")
            j = reply_json(res)
            self._absorb(j)
            return j
        except Exception as e:
            log("plus_status failed", e)
            return {}

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        t = time.time()
        res = self.ctx.call("plus_step", actions=rows)
        self.step_time.append(time.time() - t)
        self.n_step_calls += 1
        self.steps_used += len(rows)
        j = reply_json(res)
        self.last_json, self.last_result = j, res
        if not self.first_step_logged:
            self.first_step_logged = True
            log("FIRST STEP REPLY:", short(j, 3000))
            save_json("first_step_reply.json", j)
        had = get_state(j) is not None
        self._absorb(j)
        if not had and not self.ended and not self.complete:
            if not getattr(self, "_warned_nostate", False):
                self._warned_nostate = True
                log("step reply has no state; using plus_observe after steps")
            try:
                self.observe()
            except Exception as e:
                log("observe after step failed", e)
        if self.complete:
            log("TASK COMPLETE reported at steps_used", self.steps_used)
        if self.ended:
            log("EPISODE ENDED reported at steps_used", self.steps_used, "complete", self.complete)
            raise EpisodeOver()
        return j

    def p2p(self, camera, uvs, radius=0):
        """World points for pixel list [(u,v)]; returns list of np.array or None."""
        out = []
        if self.step_id is None:
            self.observe()
        for i in range(0, len(uvs), 32):
            out.extend(self._p2p_chunk(camera, uvs[i:i + 32], radius))
        return out

    def _p2p_chunk(self, camera, chunk, radius, depth=0):
        sel = [{"camera": camera, "u": float(u), "v": float(v)} for (u, v) in chunk]
        t = time.time()
        try:
            args = {"observation_step_id": int(self.step_id), "selections": sel}
            if radius:
                args["depth_window_radius"] = int(radius)
            res = self.ctx.call("plus_pixel_to_position", **args)
            j = reply_json(res)
            if not self.first_p2p_logged:
                self.first_p2p_logged = True
                log("FIRST P2P REPLY:", short(j, 2500))
                save_json("first_p2p_reply.json", j)
            pts, _ = parse_points(j, len(chunk))
            self.p2p_time.append(time.time() - t)
            return pts
        except Exception as e:
            self.p2p_time.append(time.time() - t)
            self.p2p_errors = getattr(self, "p2p_errors", 0) + 1
            if self.p2p_errors <= 5:
                log("p2p error (n=%d, depth=%d):" % (len(chunk), depth), str(e)[:400])
            if "step_id" in str(e).lower() or "stale" in str(e).lower() or "observation" in str(e).lower():
                # observation id problem: refresh once
                if depth == 0:
                    try:
                        self.observe()
                    except Exception:
                        pass
            if len(chunk) > 4 and self.p2p_errors < 200:
                h = len(chunk) // 2
                return (self._p2p_chunk(camera, chunk[:h], radius, depth + 1) +
                        self._p2p_chunk(camera, chunk[h:], radius, depth + 1))
            return [None] * len(chunk)

    # ------------------------------------------------------------ helpers
    def pos(self):
        return np.array(self.state["pos"], float)

    def rotm(self):
        return R.from_rotvec(np.array(self.state["rot"], float))

    def fingers(self):
        return float(np.sum(self.state["fing"]))

    def finger_frac(self):
        fo = self.f_open if self.f_open and self.f_open > 1e-6 else None
        if fo is None:
            return None
        return self.fingers() / fo

    def fingers_informative(self):
        h = self.f_hist
        return len(h) > 2 and (max(h) - min(h)) > 1e-4

    def hold(self, n, grip=None):
        g = self.grip_cmd if grip is None else grip
        self.grip_cmd = g
        return self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    def set_gripper(self, g, n=8):
        """Command gripper and wait n steps (in 2 chunks), return finger sum."""
        self.grip_cmd = g
        a = max(1, n // 2)
        self.step([[0, 0, 0, 0, 0, 0, g]] * a)
        f1 = self.fingers()
        self.step([[0, 0, 0, 0, 0, 0, g]] * (n - a if n - a > 0 else 1))
        f2 = self.fingers()
        # wait more while fingers still moving
        for _ in range(3):
            if abs(f2 - f1) < 0.03 * (self.f_open or 0.08):
                break
            f1 = f2
            self.step([[0, 0, 0, 0, 0, 0, g]] * 3)
            f2 = self.fingers()
        return f2

    def rot_row(self, goal_rot, n):
        """Rotation action (3) towards goal rotation (scipy Rotation), per step for n steps."""
        if goal_rot is None or not self.rot_ok:
            return np.zeros(3), 0.0
        cur = self.rotm()
        err = (goal_rot * cur.inv()).as_rotvec()
        ang = float(np.linalg.norm(err))
        if ang < math.radians(1.5):
            return np.zeros(3), ang
        per = err / n
        mx = 0.06  # rad per step max
        nrm = np.linalg.norm(per)
        if nrm > mx:
            per = per * (mx / nrm)
        self._last_rot_world = per * n
        if self.rot_mode == "body":
            per = cur.inv().apply(per)
        return per / ROT_SCALE, ang

    def move_to(self, goal, grip=None, goal_rot=None, tol=0.004, vmax=0.02, max_calls=40,
                stall_ok=False, label="", min_calls=0):
        """Closed-loop Cartesian move of the TCP. vmax: m per step. Returns dict."""
        g = self.grip_cmd if grip is None else grip
        self.grip_cmd = g
        goal = np.array(goal, float)
        stall = 0
        prev_ang = None
        ang_grow = 0
        last_d = None
        hist_d = []
        for it in range(max_calls):
            if self.complete:
                return {"ok": True, "dist": -1, "calls": it, "why": "task_complete"}
            p = self.pos()
            e = goal - p
            d = float(np.linalg.norm(e))
            rr, ang = self.rot_row(goal_rot, 1)
            rot_done = goal_rot is None or not self.rot_ok or ang < math.radians(2.5)
            if d < tol and rot_done and it >= min_calls:
                return {"ok": True, "dist": d, "calls": it, "why": "reached"}
            if d > 0.06:
                n = 4
            elif d > 0.02:
                n = 3
            else:
                n = 2
            per = e / n
            nrm = np.linalg.norm(per)
            if nrm > vmax:
                per = per * (vmax / nrm)
            rr, ang = self.rot_row(goal_rot, n)
            # rotation trust monitor
            if goal_rot is not None and self.rot_ok and prev_ang is not None:
                if ang > prev_ang + math.radians(3):
                    ang_grow += 1
                    if ang_grow >= 2:
                        log("rotation error grows (%.1f -> %.1f deg): disabling rotation control"
                            % (math.degrees(prev_ang), math.degrees(ang)))
                        self.rot_ok = False
                        rr = np.zeros(3)
                else:
                    ang_grow = 0
            prev_ang = ang
            row = list(per / POS_SCALE) + list(rr) + [g]
            R_before = self.rotm()
            self.step([row] * n)
            p2 = self.pos()
            if np.linalg.norm(rr) > 1e-9 and self.rot_ok:
                cmd = getattr(self, "_last_rot_world", np.zeros(3))
                act = (self.rotm() * R_before.inv()).as_rotvec()
                c2 = float(cmd @ cmd)
                if c2 > math.radians(1.5) ** 2:
                    ratio = float(act @ cmd) / c2
                    if ratio < -0.3:
                        if self.rot_mode == "world":
                            log("rotation went opposite (ratio %.2f): switching to body-frame rotation" % ratio)
                            self.rot_mode = "body"
                        else:
                            log("rotation opposite in body mode too: disabling rotation")
                            self.rot_ok = False
                    elif ratio < 0.1:
                        self._rot_weak = getattr(self, "_rot_weak", 0) + 1
                        if self._rot_weak >= 4:
                            log("rotation not responding (ratio %.2f): disabling rotation" % ratio)
                            self.rot_ok = False
                    else:
                        self._rot_weak = 0
            moved = float(np.linalg.norm(p2 - p))
            commanded = float(np.linalg.norm(per)) * n
            d2 = float(np.linalg.norm(goal - p2))
            if commanded > 0.004 and moved < 0.15 * commanded and d2 > tol:
                stall += 1
            else:
                stall = 0
            if stall >= 4 or (stall >= 2 and stall_ok):
                log("move_to %s stalled at %s dist %.4f" % (label, np.round(p2, 4), d2))
                return {"ok": stall_ok, "dist": d2, "calls": it, "why": "stalled"}
            hist_d.append(d2)
            if len(hist_d) >= 5 and hist_d[-5] - d2 < 0.0005 and (goal_rot is None or not self.rot_ok
                                                                 or ang < math.radians(4)):
                log("move_to %s plateau at dist %.4f" % (label, d2))
                return {"ok": d2 < 3 * tol or stall_ok, "dist": d2, "calls": it, "why": "plateau"}
            last_d = d2
        p = self.pos()
        d = float(np.linalg.norm(goal - p))
        return {"ok": d < 3 * tol, "dist": d, "calls": max_calls, "why": "max_calls"}
