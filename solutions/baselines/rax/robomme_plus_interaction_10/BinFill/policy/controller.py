"""BinFill controller: put the instructed cubes into the bin, then press the button.

Transition table
----------------
INIT        -> CALIBRATE (state reader found) | SCENE
CALIBRATE   -> SCENE          (axis / yaw / gripper-sign checks; failures fall back to defaults)
SCENE       -> PICK           (bin + button located from the front camera at the home view)
PICK        -> CARRY (holding) | PICK (miss; retry, max attempts) | WAIT (no target visible)
WAIT        -> PICK (target appeared) | BUTTON (wait budget exhausted)
CARRY       -> DROP (still holding over bin) | PICK (dropped en route)
DROP        -> PICK (more cubes needed) | BUTTON (all placed)
BUTTON      -> DONE (pressed; retry once if the stall height says the button was missed)
Any exception in a phase is logged; the main loop moves on to the next sensible phase.
"""
import math
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import mcp_io as io  # noqa: E402
import perception as P  # noqa: E402
from robot import Robot, EpisodeEnded, wrap, front_points  # noqa: E402
import conveyor as CV  # noqa: E402

VERSION = "binfill-v7"
HOME = np.array([-0.0605, 0.0, 0.52])
VIEW = np.array([-0.06, 0.0, 0.50])
HOVER_Z = 0.15
GRASP_Z = 0.018
DROP_Z = 0.13
WALL_BUDGET = 4200.0
BUTTON_RESERVE = 110
BELT_WAIT_UNTIL = 200
NEAR_BIN_OUT = 0.045   # a settled drop that bounces out lands against the wall

NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
       "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def parse_goal(text):
    goal = {}
    if not text:
        return goal
    t = text.lower()
    t = t.split("then")[0]
    for m in re.finditer(r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(red|green|blue|yellow)\s+cubes?", t):
        n = m.group(1)
        n = int(n) if n.isdigit() else NUM[n]
        goal[m.group(2)] = goal.get(m.group(2), 0) + n
    return goal


class Controller:
    def __init__(self, ctx):
        self.t0 = time.time()
        self.r = Robot(ctx, self.t0 + WALL_BUDGET)
        self.goal = {}
        self.placed = {}
        self.bin_xy = None
        self.button_xy = None
        self.attempts = 0
        self.fail_spots = []   # (xy, count) where grasps failed
        self.unverified = None  # (color, xy) of a pick counted without finger evidence
        self.tracker = CV.BeltTracker()
        self.r.frame_hook = self.tracker.update
        self.belt = None
        self.belt_idle = 0
        self.bin_rect = (0.0, 0.05)
        self.pending_drop = None

    # -------------------------------------------------------------- setup
    def init(self):
        r = self.r
        smeta = r.status()
        r.reader.set_layout(smeta)
        r.observe()
        io.log(VERSION, "instruction:", r.instruction, "step_id", r.step_id, "max_steps", r.max_steps,
               "remaining", r.remaining)
        self.goal = parse_goal(r.instruction)
        if not self.goal:
            ins = io.find_instruction(smeta)
            self.goal = parse_goal(ins)
        io.log("goal", self.goal)
        st = r.state()
        io.log("initial state", st.get("pos"), st.get("yaw"), st.get("finger"), "reader ok", r.reader.ok)

    def calibrate(self):
        r = self.r
        if not r.reader.ok:
            io.log("calibrate: no state reader; dead reckoning")
            return
        try:
            s0 = r.state(fresh=True)
            p0 = s0["pos"].copy()
            r.step([[0.3, 0, 0, 0, 0, 0, r.grip]] * 3)
            s1 = r.state(fresh=True)
            dx = s1["pos"] - p0
            r.step([[0, 0.3, 0, 0, 0, 0, r.grip]] * 3)
            s2 = r.state(fresh=True)
            dy = s2["pos"] - s1["pos"]
            io.log("calib move +x ->", np.round(dx, 4), " +y ->", np.round(dy, 4))
            cmd = 0.045
            ok_id = (dx[0] > 0.5 * cmd * 0.5 and abs(dx[1]) < 0.4 * abs(dx[0]) and
                     dy[1] > 0.5 * cmd * 0.5 and abs(dy[0]) < 0.4 * abs(dy[1]))
            if not ok_id:
                io.log("WARNING: position response not as commanded (gain/frame?)")
            elif np.linalg.norm(dx[:2]) < 0.005:
                io.log("calib: position did not respond; dead reckoning")
                r.reader.ok = False
            # yaw test
            s2 = r.state(fresh=True)
            raw0 = s2.get("rot_raw")
            r.step([[0, 0, 0, 0, 0, 0.4, r.grip]] * 3)
            s3 = r.state(fresh=True)
            raw1 = s3.get("rot_raw")
            if raw0 is not None and raw1 is not None and r.reader.rot_kind:
                best = None
                for kind in io.alt_kinds(r.reader.rot_kind):
                    try:
                        R0, R1 = io.R_from(raw0, kind), io.R_from(raw1, kind)
                        y0 = math.atan2(R0[1, 0], R0[0, 0]); y1 = math.atan2(R1[1, 0], R1[0, 0])
                        tilt = math.acos(max(-1, min(1, -R1[2, 2])))
                        e = min(abs(wrap(y1 - y0) - 0.6), abs(wrap(y1 - y0) + 0.6) + 0.05) + tilt
                        io.log("calib yaw kind", kind, "dyaw %.3f tilt %.3f" % (wrap(y1 - y0), tilt))
                        if best is None or e < best[0]:
                            best = (e, kind, wrap(y1 - y0))
                    except Exception:
                        pass
                if best and best[1] != r.reader.rot_kind:
                    io.log("calib: switching rotation kind", r.reader.rot_kind, "->", best[1])
                    r.reader.rot_kind = best[1]
                # the arm lags (about 40% of a 3-step command lands), so judge by sign, not size
                R1 = io.R_from(raw1, r.reader.rot_kind)
                tilt = math.acos(max(-1, min(1, -R1[2, 2])))
                dyaw = best[2] if best else 0.0
                if tilt < 0.2 and dyaw < -0.06:
                    io.log("calib: yaw responds with opposite sign; flipping rotation commands")
                    r.rot_sign = -1.0
                elif not (tilt < 0.2 and dyaw > 0.06):
                    io.log("calib: yaw reading inconsistent (dyaw %.3f tilt %.3f); orientation untrusted" % (dyaw, tilt))
                    r.rot_untrusted = True
            r.move_to(HOME, yaw=0.0, speed=0.03, max_calls=8)
        except EpisodeEnded:
            raise
        except Exception as exc:
            io.log("calibrate motion failed", exc, traceback.format_exc()[-500:])
        # gripper sign
        try:
            f0 = r.finger()
            if f0 is not None:
                r.set_grip(r.g_close, 10)
                f1 = r.finger()
                r.set_grip(r.g_open, 10)
                f2 = r.finger()
                io.log("calib gripper: start %.4f, after doc-close %s, after doc-open %s" % (f0, f1, f2))
                if f1 is not None and f2 is not None and f1 > f2 + 0.01:
                    r.g_open, r.g_close = -r.g_open, -r.g_close
                    io.log("calib: gripper sign flipped; open=%s close=%s" % (r.g_open, r.g_close))
                    r.set_grip(r.g_open, 10)
                io.log("calib gripper: opened finger", r.finger())
        except EpisodeEnded:
            raise
        except Exception as exc:
            io.log("gripper calibration failed", exc)
            r.grip = r.g_open

    def locate_scene(self, tries=4):
        r = self.r
        bins, buttons = [], []
        for k in range(tries):
            img = r.last_front if k == 0 and r.last_front is not None else r.observe()
            if img is None:
                r.hold(2)
                continue
            b = P.detect_bin(img)
            if b is not None:
                bins.append(b["xy"])
                if b.get("wh") is not None:
                    self.bin_rect = (float(b.get("yaw", 0.0)), float(max(b["wh"])) / 2.0)
            cands = P.detect_button(img)
            cands = [c for c in cands if 40 <= c["n"] <= 900 and c["v"] > 12]
            if cands:
                if self.bin_xy is not None or bins:
                    bx = np.median(bins, 0) if bins else self.bin_xy
                    cands = [c for c in cands if np.linalg.norm(c["xy"] - bx) > 0.05] or cands
                cands.sort(key=lambda c: -c["n"])
                buttons.append(cands[0]["xy"])
            if len(bins) >= 2 and len(buttons) >= 2:
                break
            r.hold(2)
        try:
            bw = P.detect_belt(P._WORLD["P"])
            if bw is not None and (self.belt is None or bw["n"] > self.belt["n"] * 0.8):
                self.belt = bw
        except Exception as exc:
            io.log("belt detect failed", exc)
        if bins:
            self.bin_xy = np.median(bins, 0)
        if buttons:
            self.button_xy = np.median(buttons, 0)
        io.log("scene: bin", self.bin_xy, "button", self.button_xy, "belt", self.belt and
               {k: round(v, 3) for k, v in self.belt.items()}, "belt v", self.tracker.v)

    # -------------------------------------------------------------- perception
    def remaining_goal(self):
        return {c: n - self.placed.get(c, 0) for c, n in self.goal.items() if n - self.placed.get(c, 0) > 0}

    def candidates(self, img, belt_mode=False):
        if img is None:
            return []
        cs = P.cube_candidates(img)
        keep = []
        for c in cs:
            if self.bin_xy is not None and self.bin_dist(c["xy"]) < self.bin_rect[1] + 0.015:
                continue
            if self.button_xy is not None and np.linalg.norm(c["xy"] - self.button_xy) < 0.025:
                continue
            if not (-0.45 < c["xy"][0] < 0.30 and -0.42 < c["xy"][1] < 0.42):
                continue
            keep.append(c)
        return keep

    def choose_target(self, cs_a, cs_b, need):
        """Pick a needed-colour cube stable across two frames; returns (cand, grip_yaw, score)."""
        stable = []
        for c in cs_b:
            if c["color"] not in need:
                continue
            m = [a for a in cs_a if a["color"] == c["color"] and np.linalg.norm(a["xy"] - c["xy"]) < 0.008]
            if m:
                stable.append(c)
        best = None
        others_all = [o["xy"] for o in cs_b]
        cur_yaw = self.r.state()["yaw"] or 0.0
        for c in stable:
            others = [o for o in others_all if np.linalg.norm(o - c["xy"]) > 1e-6]
            for k in range(4):
                gy = wrap(c["yaw"] + k * math.pi / 2)
                if abs(gy) > math.pi / 2 + 0.3:
                    continue
                clr = P.finger_clearance(c["xy"], gy, others)
                score = min(clr, 0.06)
                score += {"full": 0.0, "split": -0.012, "partial": -0.05, "big": -0.06}[c["quality"]]
                score -= 0.004 * abs(wrap(gy - cur_yaw))
                for fxy, cnt in self.fail_spots:
                    if np.linalg.norm(fxy - c["xy"]) < 0.02:
                        score -= 0.01 * cnt
                if best is None or score > best[2]:
                    best = (c, gy, score)
        return best

    def refine_depth(self, cand):
        """Check the top-face height with the depth tool; fix xy for raised (stacked) cubes."""
        cand["ztop"] = None
        try:
            pts = front_points(self.r, [(cand["u"], cand["v"])], radius=1)
        except EpisodeEnded:
            raise
        except Exception as exc:
            io.log("refine_depth error", exc)
            return True
        p = pts[0]
        if p is None:
            return True
        io.log("depth point for target", np.round(p, 4), "plane est", np.round(cand["xy"], 4))
        z = float(p[2])
        if abs(z - P.CUBE_TOP) < 0.015:
            if np.linalg.norm(p[:2] - cand["xy"]) > 0.03:
                io.log("depth xy disagrees; keeping plane estimate")
            return True
        if 0.065 < z < 0.105:
            # re-estimate xy on the raised plane
            xy = P.backproject_plane([cand["u"]], [cand["v"]], z)[0][:2]
            cand["xy"] = xy
            cand["ztop"] = z
            return True
        io.log("depth z %.3f not a cube top; ignoring depth" % z)
        return True

    # -------------------------------------------------------------- phases
    def go_view(self):
        r = self.r
        st = r.state()
        if st["pos"][2] < 0.12:
            r.move_to([st["pos"][0], st["pos"][1], 0.16], speed=0.03, tol=0.01, max_calls=6)
        r.move_to(VIEW, speed=0.035, tol=0.015, max_calls=10)

    def look(self):
        """Two observations a few steps apart -> (cands_a, cands_b)."""
        r = self.r
        img_a = r.observe()
        r.hold(3)
        img_b = r.observe()
        if img_a is None or img_b is None:
            return [], []
        return self.candidates(img_a), self.candidates(img_b)

    def pick(self, cand, gy):
        """Returns True when holding a cube at hover height."""
        r = self.r
        x, y = float(cand["xy"][0]), float(cand["xy"][1])
        gz = GRASP_Z
        ztop = cand.get("ztop")
        if ztop is not None and 0.03 < ztop < 0.125:
            gz = ztop - 0.022
            if ztop > 0.065:
                io.log("raised/stacked cube: top z %.3f -> grasp z %.3f" % (ztop, gz))
        io.log("pick %s at (%.3f, %.3f) yaw %.2f q=%s area=%.1f" % (cand["color"], x, y, gy, cand["quality"],
                                                                   cand["area"] * 1e4))
        r.grip = r.g_open
        st = r.state()
        if st["pos"][2] < 0.12:
            r.move_to([st["pos"][0], st["pos"][1], HOVER_Z], speed=0.03, tol=0.01, max_calls=6)
        r.move_to([x, y, HOVER_Z], yaw=gy, speed=0.035, tol=0.006, max_calls=14)
        r.move_to([x, y, 0.06], yaw=gy, speed=0.025, tol=0.005, max_calls=8)
        st = r.move_to([x, y, gz], yaw=gy, speed=0.012, tol=0.004, max_calls=10, stall_check=True)
        io.log("at grasp pose", np.round(st["pos"], 4), "yaw", st.get("yaw"))
        r.set_grip(r.g_close, 10)
        f_closed = r.finger()
        r.move_to([x, y, HOVER_Z], speed=0.025, tol=0.01, max_calls=8)
        f_lift = r.finger()
        io.log("finger after close %s after lift %s" % (f_closed, f_lift))
        if f_lift is None:
            return True  # cannot verify
        return f_lift > 0.006

    def carry_and_drop(self, color):
        r = self.r
        self.check_pending_drop(r.last_front)
        before = self.near_bin_outside(r.last_front, color)
        bx, by = float(self.bin_xy[0]), float(self.bin_xy[1])
        st = r.state()
        if st["pos"][2] < DROP_Z - 0.01:
            r.move_to([st["pos"][0], st["pos"][1], DROP_Z], speed=0.04, tol=0.015, max_calls=5)
        r.move_to([bx, by, DROP_Z], speed=0.04, tol=0.006, max_calls=16)
        # settle: a moving gripper throws the cube past the bin
        prev = r.state()["pos"].copy()
        for _ in range(8):
            r.hold(1)
            cur = r.state()["pos"].copy()
            if np.linalg.norm(cur - prev) < 0.0015 and np.linalg.norm(cur[:2] - [bx, by]) < 0.01:
                break
            if np.linalg.norm(cur[:2] - [bx, by]) >= 0.01:
                r.move_to([bx, by, DROP_Z], speed=0.01, tol=0.005, max_calls=3)
                cur = r.state()["pos"].copy()
            prev = cur
        f = r.finger()
        if f is not None and f < 0.006:
            io.log("cube lost during carry (finger %.4f)" % f)
            r.set_grip(r.g_open, 4)
            return False
        r.set_grip(r.g_open, 6)
        self.placed[color] = self.placed.get(color, 0) + 1
        self.pending_drop = (color, before)
        io.log("dropped", color, "placed", self.placed, "steps", r.steps)
        return True

    def check_unverified(self, cs):
        """If a pick was counted without finger evidence and the cube is still there, uncount it."""
        if self.unverified is None:
            return
        color, xy = self.unverified
        self.unverified = None
        for c in cs:
            if c["color"] == color and np.linalg.norm(c["xy"] - xy) < 0.015:
                if self.placed.get(color, 0) > 0:
                    self.placed[color] -= 1
                    io.log("visual check: %s cube still at (%.3f, %.3f); pick did not happen" % (color, xy[0], xy[1]))
                    self._note_fail(xy)
                return

    def press_button(self):
        r = self.r
        if self.button_xy is None:
            self.go_view()
            self.locate_scene(tries=3)
        if self.button_xy is None:
            io.log("no button found; cannot press")
            return False
        for attempt in range(3):
            bx, by = float(self.button_xy[0]), float(self.button_xy[1])
            st = r.state()
            if st["pos"][2] < 0.1:
                r.move_to([st["pos"][0], st["pos"][1], 0.15], speed=0.03, tol=0.01, max_calls=5)
            r.set_grip(r.g_close, 6)
            r.move_to([bx, by, 0.12], speed=0.035, tol=0.005, max_calls=14)
            r.move_to([bx, by, 0.06], speed=0.02, tol=0.005, max_calls=6)
            st = r.move_to([bx, by, 0.004], speed=0.008, tol=0.002, max_calls=14, stall_check=True)
            zc = float(st["pos"][2])
            io.log("button press stall z %.4f stalled=%s" % (zc, st.get("stalled")))
            r.step([[0, 0, -0.2, 0, 0, 0, r.grip]] * 3)
            st = r.state()
            io.log("after push z %.4f" % st["pos"][2])
            r.move_to([bx, by, 0.15], speed=0.03, tol=0.01, max_calls=6)
            if not r.reader.ok or zc > 0.016:
                return True
            # went (nearly) to the table: probably missed the button -> relocate
            io.log("button press reached table height; relocating button")
            self.go_view()
            old = self.button_xy
            self.locate_scene(tries=2)
            if self.button_xy is None:
                self.button_xy = old
        return True

    # -------------------------------------------------------------- main loop
    def run(self):
        r = self.r
        self.init()
        self.calibrate()
        self.locate_scene()
        if self.bin_xy is None:
            for _ in range(3):
                r.hold(5)
                self.locate_scene(tries=2)
                if self.bin_xy is not None:
                    break
        self.max_attempts = sum(self.goal.values()) + 12
        self.loops = 0
        for _round in range(3):
            self.place_loop()
            if self.unverified is None:
                break
            try:
                self.go_view()
                cs_a, cs_b = self.look()
                self.check_unverified(cs_b)
            except EpisodeEnded:
                raise
            except Exception as exc:
                io.log("final visual check failed", exc)
            if not self.remaining_goal():
                break
        if self.pending_drop is not None:
            try:
                self.go_view()
                r.hold(4)
                self.check_pending_drop(r.observe())
                if self.remaining_goal() and self.steps_left() > BUTTON_RESERVE + 150:
                    self.place_loop()
                    if self.pending_drop is not None:
                        self.go_view()
                        r.hold(4)
                        self.check_pending_drop(r.observe())
            except EpisodeEnded:
                raise
            except Exception as exc:
                io.log("final drop check failed", exc)
        io.log("placing done: placed", self.placed, "goal", self.goal, "steps", r.steps,
               "left", self.steps_left())
        if self.remaining_goal():
            io.log("WARNING: goal incomplete; pressing the button only as a last resort")
        self.press_button()
        # settle a little so the press registers
        try:
            r.hold(5)
        except EpisodeEnded:
            pass

    def steps_left(self):
        r = self.r
        if r.remaining is not None:
            return int(r.remaining)
        lim = r.max_steps or 1500
        return int(lim - r.steps)

    def place_loop(self):
        r = self.r
        while self.remaining_goal() and self.attempts < self.max_attempts:
            self.loops += 1
            if self.loops > 600:
                io.log("loop cap reached")
                break
            left = self.steps_left()
            if left < BUTTON_RESERVE + 40:
                io.log("step budget low (%d left); stop placing" % left)
                break
            if self.bin_xy is None:
                self.go_view()
                self.locate_scene(tries=2)
                if self.bin_xy is None:
                    r.hold(8)
                    continue
            if self.belt is not None and self.tracker.v is None:
                io.log("belt present; estimating belt velocity")
                r.hold(4)
                continue
            if self.belt is not None and not self.tracker.moving() and r.steps < BELT_WAIT_UNTIL:
                # conveyors observed to start ~80-105 steps into the episode: don't static-pick yet
                if self.loops % 10 == 1:
                    io.log("belt present but not moving yet; waiting (step %d)" % r.steps)
                r.hold(5)
                continue
            if self.belt is not None and self.tracker.moving():
                self.belt_step()
                continue
            self.go_view()
            cs_a, cs_b = self.look()
            self.check_pending_drop(r.last_front)   # soonest unoccluded view after a drop
            self.check_unverified(cs_b)
            need = self.remaining_goal()
            if not need:
                break
            pick = self.choose_target(cs_a, cs_b, need)
            io.log("need", need, "visible", {c: sum(1 for x in cs_b if x["color"] == c) for c in ("red", "green", "blue")},
                   "steps", r.steps, "left", left)
            if pick is None:
                # targets may still spawn: wait while the step budget allows
                r.hold(10)
                if self.loops % 6 == 0:
                    self.locate_scene(tries=1)
                continue
            if left < BUTTON_RESERVE + 120:
                io.log("not enough steps for another pick (%d left)" % left)
                break
            cand, gy, score = pick
            self.attempts += 1
            try:
                ok = self.pick(cand, gy)
            except EpisodeEnded:
                raise
            except Exception as exc:
                io.log("pick error", exc, traceback.format_exc()[-400:])
                ok = False
            if not ok:
                io.log("grasp failed")
                self._note_fail(cand["xy"])
                r.set_grip(r.g_open, 6)
                continue
            try:
                if self.carry_and_drop(cand["color"]) and r.finger() is None:
                    self.unverified = (cand["color"], np.array(cand["xy"]))
            except EpisodeEnded:
                raise
            except Exception as exc:
                io.log("carry error", exc, traceback.format_exc()[-400:])

    def belt_step(self):
        """One conveyor-mode iteration: choose a reachable needed cube and intercept it."""
        r = self.r
        st = r.state()
        if st["pos"][2] < 0.12:
            r.move_to([st["pos"][0], st["pos"][1], 0.16], speed=0.05, tol=0.015, max_calls=5)
        if self.belt_idle > 12:
            self.go_view()
            self.belt_idle = 0
        img = r.last_front
        now = r.step_id
        cs = self.candidates(img, belt_mode=True)
        need = self.remaining_goal()
        v = self.tracker.v
        others = [o[1] for o in (self.tracker.hist[-1][1] if self.tracker.hist else [])]
        best = None
        for c in cs:
            if c["color"] not in need:
                continue
            plan = CV.plan_intercept(c, now, v, now, st["pos"], self.belt, others)
            if plan is None:
                continue
            if best is None or plan["lead"] < best[1]["lead"]:
                best = (c, plan)
        io.log("belt need", need, "visible", {k: sum(1 for x in cs if x["color"] == k) for k in ("red", "green", "blue")},
               "feasible", best is not None, "step", now, "left", self.steps_left(), "v", np.round(v, 4))
        if best is None:
            self.belt_idle += 1
            r.hold(3)
            return
        self.belt_idle = 0
        cand = best[0]
        self.attempts += 1
        try:
            ok = CV.pick_moving(self, cand, now)
        except EpisodeEnded:
            raise
        except Exception as exc:
            io.log("belt pick error", exc, traceback.format_exc()[-600:])
            ok = False
        if ok is None:
            self.attempts -= 1
            r.hold(2)
            return
        if not ok:
            io.log("belt grasp failed")
            r.grip = r.g_open
            r.hold(4)
            return
        try:
            self.carry_and_drop(cand["color"])
        except EpisodeEnded:
            raise
        except Exception as exc:
            io.log("carry error", exc, traceback.format_exc()[-400:])

    def bin_dist(self, xy):
        """Chebyshev distance of xy from the bin centre in the bin's own frame."""
        yaw = self.bin_rect[0]
        d = np.asarray(xy, float) - self.bin_xy
        u = d[0] * math.cos(yaw) + d[1] * math.sin(yaw)
        w = -d[0] * math.sin(yaw) + d[1] * math.cos(yaw)
        return max(abs(u), abs(w))

    def near_bin_outside(self, img, color):
        out = []
        if img is None or self.bin_xy is None:
            return out
        try:
            for c in P.cube_candidates(img):
                if c["color"] != color:
                    continue
                bd = self.bin_dist(c["xy"])
                if self.bin_rect[1] - 0.012 < bd < self.bin_rect[1] + NEAR_BIN_OUT:
                    out.append(np.asarray(c["xy"], float))
        except Exception as exc:
            io.log("near_bin_outside failed", exc)
        return out

    def check_pending_drop(self, img):
        """A cube that bounced out of the bin shows up just outside it: uncount that drop."""
        if self.pending_drop is None or img is None:
            return
        color, before = self.pending_drop
        self.pending_drop = None
        now = self.near_bin_outside(img, color)
        new = [x for x in now if all(np.linalg.norm(x - b) > 0.015 for b in before)]
        if new and self.placed.get(color, 0) > 0:
            self.placed[color] -= 1
            io.log("drop check: %s cube landed outside the bin at %s; uncounted" % (color, np.round(new[0], 3)))
        else:
            io.log("drop check: %s ok" % color)

    def _note_fail(self, xy):
        for i, (fxy, cnt) in enumerate(self.fail_spots):
            if np.linalg.norm(fxy - xy) < 0.02:
                self.fail_spots[i] = (fxy, cnt + 1)
                return
        self.fail_spots.append((np.array(xy), 1))


def main(ctx):
    c = None
    try:
        c = Controller(ctx)
        c.run()
    except EpisodeEnded as exc:
        io.log("episode ended:", exc)
    except Exception as exc:
        io.log("FATAL", exc, traceback.format_exc())
        # last resort: if cubes are placed, still try the button
        try:
            if c is not None and not c.r.ended and c.placed:
                c.press_button()
        except Exception as exc2:
            io.log("fallback press failed", exc2)
    finally:
        try:
            io.log("final: placed", c.placed if c else None, "steps", c.r.steps if c else None,
                   "success flag", c.r.success if c else None)
        except Exception:
            pass
