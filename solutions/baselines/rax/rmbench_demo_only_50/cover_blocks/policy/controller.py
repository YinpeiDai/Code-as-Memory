"""cover_blocks controller.

Task (instruction): cover the red/green/blue blocks left-to-right with the three lids,
then uncover them in the order red, green, blue.

Layout knowledge from 50 expert demonstrations (fixed across all of them, +-1 mm):
lids at x in {-0.2, 0, 0.2}, y=-0.051; blocks at the same x, y=-0.180. Only the colour
permutation varies, so the colours are read from the head camera before covering.
"""
import math
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cb_geom as geom  # noqa: E402
import cb_mcpio as mcpio  # noqa: E402
import cb_perception as perception  # noqa: E402
from cb_robot import Robot, Log, ARMS, strip_images  # noqa: E402

SLOT_X = [-0.2, 0.0, 0.2]
LID_Y = -0.051
BLOCK_Y = -0.180
Z_GRASP_LID = 0.975      # EE z when closing on a lid handle resting on the table
Z_GRASP_COVER = 0.9745   # lid resting over a block (same in demos)
Z_PLACE = 0.982          # EE z when releasing a lid
Z_LIFT = 1.045           # carry / approach height (expert used ~1.03)
Z_PARK_LIFT = 1.075

R_DOWN = geom.rotvec_to_mat([-math.pi / 2, 0.0, 0.0])   # relative to home: tool points down
R_ID = geom.rotvec_to_mat([0.0, 0.0, 0.0])


class Task:
    def __init__(self, ctx):
        self.log = Log()
        self.robot = Robot(ctx, self.log)
        self.ctx = ctx
        self.parked = {a: True for a in ARMS}
        self.grip_check_enabled = True
        self.grip_fail_streak = 0
        self.empty_closed = {}
        self.open_val = {}
        self.fast = 1.0
        self.t_close = 16
        self.t_open = 8

    # ------------------------------------------------------------ helpers
    def tgt(self, arm, p, R_rel):
        return self.robot.to_meas(arm, p, R_rel)

    def park_target(self, arm):
        return (self.robot.home_pos[arm], self.robot.home_R[arm])

    def targets_for(self, arm, target):
        t = {a: None for a in ARMS}
        t[arm] = target
        for a in ARMS:
            if a != arm and self.parked[a]:
                t[a] = self.park_target(a)
        return t

    def move_arm(self, arm, p, R_rel=R_DOWN, lin=0.025, label="", tol=0.004, max_steps=90):
        target = self.tgt(arm, p, R_rel)
        self.parked[arm] = False
        return self.robot.move(self.targets_for(arm, target), max_lin=lin * self.fast,
                               max_ang=0.15 * min(self.fast, 1.5), tol_lin=tol, label=label,
                               max_steps=max_steps)

    def park(self, arm):
        if self.parked[arm]:
            return
        r = self.robot
        # lift straight up first (keep current orientation), then go home
        cur = r.pos[arm]
        zw = r.world_pos(arm)[2]
        if zw < Z_PARK_LIFT - 0.01:
            r.move(self.targets_for(arm, (geom.add(cur, [0, 0, Z_PARK_LIFT - zw]), r.R[arm])),
                   max_lin=0.03 * self.fast, tol_lin=0.01, tol_ang=0.1, label=f"{arm} park-lift", max_steps=30)
        r.move(self.targets_for(arm, self.park_target(arm)), max_lin=0.03 * self.fast,
               max_ang=0.2, tol_lin=0.01, tol_ang=0.08, label=f"{arm} park", max_steps=60)
        self.parked[arm] = True

    def hold_sure(self, n, targets=None):
        for _ in range(3):
            if self.robot.ended or self.robot.hold(n, targets):
                return
            self.log("hold failed; repeating")

    def set_grip(self, arm, closed):
        self.robot.grip_cmd[arm] = 1.0 if closed else -1.0

    # ------------------------------------------------------------ calibration
    def _wait_grip(self, closing, max_rows=26):
        """Hold while the grippers move; return (rows, first_reading, final_reading)."""
        r = self.robot
        rows, prev, first = 0, None, None
        start = dict(r.grip)
        while rows < max_rows and not r.ended:
            r.hold(2)
            rows += 2
            g = dict(r.grip)
            if first is None:
                first = g
            if prev is not None and rows >= 4:
                try:
                    stable = all(abs(float(g[a]) - float(prev[a])) < 0.003 for a in ARMS)
                    moved = all(abs(float(g[a]) - float(start[a])) > 0.02 for a in ARMS)
                    if stable and (moved or rows >= 10):
                        break
                except Exception:
                    break
            prev = g
        return rows, first, dict(r.grip)

    def calibrate_grippers(self):
        r = self.robot
        g0 = dict(r.grip)
        for a in ARMS:
            self.set_grip(a, True)
        t_close, first_c, closed = self._wait_grip(True)
        for a in ARMS:
            self.set_grip(a, False)
        t_open, first_o, opened = self._wait_grip(False)
        self.log("gripper calib: start", g0, "first", first_c, "closed", closed, "t_close", t_close,
                 "open", opened, "t_open", t_open)
        self.t_close = max(14, min(24, t_close + 4))
        self.t_open = max(7, min(16, t_open + 2))
        for a in ARMS:
            try:
                c, o = float(closed[a]), float(opened[a])
                f = float(first_c[a])
                rng = abs(o - c)
                if math.isnan(c) or math.isnan(o) or rng < 0.02:
                    self.grip_check_enabled = False
                elif abs(f - c) < 0.02 * rng:
                    # reading jumped to its final value at once: probably the command, not the jaw
                    self.log(f"{a}: gripper reading looks instantaneous; disabling grasp check")
                    self.grip_check_enabled = False
                self.empty_closed[a], self.open_val[a] = c, o
            except Exception:
                self.grip_check_enabled = False
        self.log("grip check enabled:", self.grip_check_enabled, "t_close", self.t_close, "t_open", self.t_open)

    def holding(self, arm):
        """True/False if the gripper state can tell, None otherwise."""
        if not self.grip_check_enabled:
            return None
        try:
            g = float(self.robot.grip[arm])
            c, o = self.empty_closed[arm], self.open_val[arm]
            frac = (g - c) / (o - c)
            self.log(f"{arm} grip={g:.4f} empty_closed={c:.4f} open={o:.4f} frac={frac:.3f}")
            return frac > 0.04
        except Exception:
            return None

    # ------------------------------------------------------------ perception
    def perceive_order(self):
        """Return colours left-to-right, e.g. ['blue','green','red'] (slot x ascending)."""
        for attempt in range(3):
            reply = self.robot.observe()
            if reply is None:
                continue
            if attempt == 0:
                self.log.dump("first_observe_reply.json", strip_images(reply))
            meta = mcpio.first_json(reply)
            blocks = mcpio.image_blocks(reply)
            names = mcpio.camera_names_for_images(meta, len(blocks))
            self.log("image blocks:", len(blocks), "names:", names)
            cands = []
            for i, b in enumerate(blocks):
                im = mcpio.decode_rgb(b)
                if im is None:
                    continue
                cents = perception.blob_centroids(im)
                score = perception.head_like_score(cents, im.w, im.h)
                nm = names[i] if names and i < len(names) else None
                bonus = 0.5 if nm == "head" else (0.2 if (nm is None and i == 0) else 0.0)
                self.log(f"img{i} name={nm} {im.w}x{im.h} cents={cents} score={score}")
                if score > 0:
                    cands.append((score + bonus, i, nm, cents, im))
                try:
                    if attempt == 0:
                        self._save_png(im, f"obs_img{i}.png")
                except Exception:
                    pass
            if not cands:
                time.sleep(0.3)
                continue
            cands.sort(key=lambda c: -c[0])
            _, idx, nm, cents, im = cands[0]
            order_u = perception.order_by_u(cents)
            self.log("order by image u:", order_u, "from img", idx)
            order_w = self.order_by_world(cents, nm or "head", meta)
            if order_w is not None:
                if order_w != order_u:
                    self.log("WARNING world-x order", order_w, "differs from u order", order_u, "; using world")
                return order_w
            return order_u
        return None

    def order_by_world(self, cents, cam, meta):
        step_id = mcpio.find_key(meta, ["step_id", "observation_step_id"])
        if step_id is None:
            step_id = mcpio.find_key(meta, ["step"])
        if not mcpio.is_num(step_id):
            self.log("no step_id for pixel_to_position")
            return None
        sels = [{"camera": cam, "u": float(cents[c][0]), "v": float(cents[c][1])} for c in perception.COLORS]
        try:
            rep = self.ctx.call("rmbench_pixel_to_position", observation_step_id=int(step_id),
                                selections=sels, depth_window_radius=2)
        except Exception as e:
            self.log("pixel_to_position failed:", e)
            return None
        js = mcpio.first_json(rep)
        self.log.dump("pixel_to_position_reply.json", js)
        pts = []
        for path, v in mcpio.walk(js):
            if isinstance(v, list) and len(v) == 3 and all(mcpio.is_num(x) for x in v):
                ps = "/".join(str(p) for p in path).lower()
                if "pixel" in ps or "uv" in ps or "spread" in ps:
                    continue
                pts.append([float(x) for x in v])
        if len(pts) != 3:
            # maybe x/y/z keyed dicts
            pts = []
            for path, v in mcpio.walk(js):
                if isinstance(v, dict) and all(k in v for k in ("x", "y", "z")):
                    try:
                        pts.append([float(v["x"]), float(v["y"]), float(v["z"])])
                    except Exception:
                        pass
        self.log("world points:", pts)
        if len(pts) != 3:
            return None
        wx = dict(zip(perception.COLORS, [p[0] for p in pts]))
        # sanity: near block row and slots
        for p in pts:
            if abs(p[1] - BLOCK_Y) > 0.07 or min(abs(p[0] - s) for s in SLOT_X) > 0.06:
                self.log("world points not near block slots; ignoring")
                return None
        order = sorted(perception.COLORS, key=lambda c: wx[c])
        slots = [min(range(3), key=lambda k: abs(wx[c] - SLOT_X[k])) for c in order]
        if slots != [0, 1, 2]:
            self.log("world slots ambiguous", slots)
            return None
        return order

    def _save_png(self, im, name):
        try:
            from PIL import Image
            Image.frombytes("RGB", (im.w, im.h), im.buf).save(os.path.join("/workspace/output", name))
        except Exception:
            pass

    # ------------------------------------------------------------ manipulation
    def transfer(self, arm, sx, sy, sz, dx, dy, label):
        r = self.robot
        other = "right" if arm == "left" else "left"
        if not self.parked[other]:
            self.park(other)
        self.log(f"== transfer {label}: {arm} ({sx:.3f},{sy:.3f}) -> ({dx:.3f},{dy:.3f})")
        self.set_grip(arm, False)
        # waypoint from home: rise while rotating down (avoids sweeping the tool low)
        if self.parked[arm] or r.world_pos(arm)[2] < Z_LIFT - 0.02:
            hp = r.world_pos(arm)
            wp = [hp[0] + 0.4 * (sx - hp[0]), hp[1] + 0.5 * (sy - hp[1]), Z_LIFT + 0.025]
            self.move_arm(arm, wp, lin=0.03, label=f"{label} rise", tol=0.015, max_steps=40)
        ok = False
        for attempt in range(2):
            if r.ended:
                return False
            zg = sz - 0.005 * attempt
            self.move_arm(arm, [sx, sy, Z_LIFT], lin=0.025, label=f"{label} pre", tol=0.006)
            self.move_arm(arm, [sx, sy, zg + 0.02], lin=0.02, label=f"{label} approach", tol=0.008)
            self.move_arm(arm, [sx, sy, zg], lin=0.008, label=f"{label} descend", tol=0.003)
            self.set_grip(arm, True)
            self.hold_sure(self.t_close, self.targets_for(arm, self.tgt(arm, [sx, sy, zg], R_DOWN)))
            h = self.holding(arm)
            if h is False:
                self.grip_fail_streak += 1
                self.log(f"{label}: grasp looks empty (attempt {attempt})")
                if self.grip_fail_streak >= 2:
                    self.log("grip check unreliable or grasp systematically off; disabling check")
                    self.grip_check_enabled = False
                    ok = True
                    break
                if attempt == 0:
                    self.set_grip(arm, False)
                    r.hold(self.t_open)
                continue
            self.grip_fail_streak = 0
            ok = True
            break
        if not ok:
            self.log(f"{label}: grasp uncertain after retry; continuing")
        # lift, carry, place
        self.move_arm(arm, [sx, sy, Z_LIFT], lin=0.015, label=f"{label} lift", tol=0.006)
        h = self.holding(arm)
        if h is False:
            self.log(f"{label}: lid apparently dropped during lift")
        self.move_arm(arm, [dx, dy, Z_LIFT], lin=0.02, label=f"{label} carry", tol=0.006)
        self.move_arm(arm, [dx, dy, Z_PLACE + 0.02], lin=0.015, label=f"{label} lower", tol=0.008)
        self.move_arm(arm, [dx, dy, Z_PLACE], lin=0.008, label=f"{label} settle", tol=0.004)
        self.set_grip(arm, False)
        self.hold_sure(self.t_open, self.targets_for(arm, self.tgt(arm, [dx, dy, Z_PLACE], R_DOWN)))
        self.move_arm(arm, [dx, dy, Z_LIFT], lin=0.02, label=f"{label} retreat", tol=0.012)
        self.log(f"== done {label}; steps used {r.steps}")
        return True

    # ------------------------------------------------------------ main flow
    def run(self):
        r = self.robot
        st = r.status()
        self.log.dump("rmbench_status.json", st)
        lim = None
        for k in ("remaining_steps", "steps_remaining", "remaining", "step_budget_remaining", "max_steps",
                  "step_limit"):
            v = mcpio.find_key(st, [k])
            if mcpio.is_num(v) and v >= 50:
                lim = int(v)
                self.log("step budget", k, "=", v)
                break
        r.step_limit = lim
        instr = mcpio.find_key(st, ["instruction"])
        self.log("instruction:", instr)

        order = self.perceive_order()
        if r.pos:
            self.log("state parsed:", {a: (['%.3f' % x for x in r.pos[a]], r.grip.get(a)) for a in ARMS})
        else:
            # try a no-op step to get a state
            r.send([[0.0] * 6 + [-1.0] + [0.0] * 6 + [-1.0]])
        if not r.pos:
            self.log("FATAL: cannot parse robot state; aborting")
            return
        r.init_frames()
        if lim is not None and lim < 380:
            self.fast = 1.6
            self.log("tight step budget; speeding up", self.fast)
        if order is None:
            order = ["blue", "green", "red"]
            self.log("WARNING: colour order unknown; guessing", order)
        self.log("colour order left->right:", order)
        slot_of = {c: i for i, c in enumerate(order)}

        if lim is None or lim >= 380:
            self.calibrate_grippers()
        else:
            self.grip_check_enabled = False

        # cover left to right
        self.transfer("left", SLOT_X[0], LID_Y, Z_GRASP_LID, SLOT_X[0], BLOCK_Y, f"cover0({order[0]})")
        self.transfer("left", SLOT_X[1], LID_Y, Z_GRASP_LID, SLOT_X[1], BLOCK_Y, f"cover1({order[1]})")
        self.transfer("right", SLOT_X[2], LID_Y, Z_GRASP_LID, SLOT_X[2], BLOCK_Y, f"cover2({order[2]})")
        last = "right"
        # uncover red, green, blue
        for c in ("red", "green", "blue"):
            if r.ended:
                break
            k = slot_of[c]
            arm = "left" if k == 0 else ("right" if k == 2 else last)
            self.transfer(arm, SLOT_X[k], BLOCK_Y, Z_GRASP_COVER, SLOT_X[k], LID_Y, f"uncover({c})")
            last = arm
        if not r.ended:
            for a in ARMS:
                self.park(a)
        self.log("finished; steps", r.steps, "calls", r.calls, "ended", r.ended, "task_complete", r.task_complete)
        try:
            self.log.dump("final_meta.json", r.last_meta)
        except Exception:
            pass


def main(ctx):
    t = Task(ctx)
    try:
        t.run()
    except Exception as e:
        import traceback
        t.log("EXCEPTION:", repr(e), traceback.format_exc())
        # best effort: finish remaining work is not possible safely; just return
