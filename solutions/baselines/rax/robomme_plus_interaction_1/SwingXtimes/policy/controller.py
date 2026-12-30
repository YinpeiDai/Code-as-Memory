"""SwingXtimes controller (blind-designed; see memory/PROGRESS.md).

Pipeline (each step re-perceives; failures fall through to the next safe step):
  INIT      observe, parse instruction (count N, cube colour, target order, button)
  FRAME     sanity-check EE state frame vs world (wrist centre back-projection)
  PERCEIVE  front camera: table plane, flat targets, cube         (retry x3)
  GRASP     open, pre-grasp hover, descend (stall stop), close, lift, verify (retry x3)
  SWING     visit targets alternately 2N times: hover -> touch -> hover
            (drop detected -> re-grasp and continue)
  PLACE     put the cube back at its start, release, retreat
  BUTTON    only if the instruction mentions a button: press it
  HOLD      zero actions until task_complete / episode end / small budget
main() never raises; it returns when done or when the episode/wall budget ends.
"""
import json
import math
import os
import re
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import mcpio  # noqa: E402
import perception as per  # noqa: E402
from motion import gripper, move_to, yaw_rot  # noqa: E402
from robot import EpisodeOver, Robot  # noqa: E402

VERSION = "swing-v1"
HOVER = 0.10          # cube bottom above table while swinging between targets (m)
PREGRASP = 0.10       # TCP above cube top before descending (m)
TOUCH_EXTRA = -0.004  # command slightly below touching (stall detection stops it)
DEFAULT_N = 2


def wrap90(a):
    """Wrap angle to [-pi/4, pi/4)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


class Plan:
    pass


def parse_plan(text):
    pl = Plan()
    t = text.lower()
    n, how = mcpio.parse_count(t)
    pl.n = n if n else DEFAULT_N
    if n and re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(more|additional|further)\s+times", t):
        pl.n = n + 1
        how += "+more"
    pl.n_how = how
    cols = mcpio.parse_colors(t)
    pl.cube_color = None
    pl.target_colors = []
    for pos, c in cols:
        after = t[pos: pos + 30]
        if re.match(r"\w+\s+(cube|block|box)", after):
            pl.cube_color = pl.cube_color or c
        elif re.match(r"\w+\s+(target|disc|disk|circle|marker|zone|area|plate|goal)", after):
            pl.target_colors.append(c)
    if pl.cube_color is None and cols:
        others = [c for _, c in cols if c not in pl.target_colors]
        pl.cube_color = others[0] if others else None
    il, ir = t.find("left"), t.find("right")
    pl.first = None
    if il >= 0 and (ir < 0 or il < ir):
        pl.first = "left"
    elif ir >= 0:
        pl.first = "right"
    pl.button = "button" in t
    return pl


class Ctl:
    def __init__(self, rb):
        self.rb = rb
        self.offset = np.zeros(3)     # world = state + offset
        self.R0 = None
        self.p0 = None
        self.Rg = None
        self.table_z = None
        self.cube = None              # dict: center (world), size, yaw
        self.cube_start = None
        self.cube_pix = None
        self.grasp_dz = 0.0           # cube centre z - TCP z while held
        self.grasp_dxy = np.zeros(2)
        self.open_sum = None
        self.held = False

    # world <-> state frame
    def w2s(self, p):
        return np.asarray(p, dtype=float) - self.offset

    def s2w(self, p):
        return np.asarray(p, dtype=float) + self.offset

    # ------------------------------------------------------------- frame check
    def frame_check(self):
        rb = self.rb
        try:
            rb.observe()
            im = rb.images.get("wrist")
            if im is None:
                return
            H, W = im.shape[:2]
            uv = [(W // 2 + du, H // 2 + dv) for du in (-8, 0, 8) for dv in (-8, 0, 8)]
            P = rb.p2p("wrist", uv, radius=1)
            ok = np.isfinite(P).all(axis=1)
            if ok.sum() < 3:
                rb.log("frame_check: no wrist depth")
                return
            c = np.median(P[ok], axis=0)
            d = c[:2] - rb.pos[:2]
            rb.log("frame_check: wrist centre world=%s ee=%s dxy=%s" % (np.round(c, 3).tolist(),
                                                                    np.round(rb.pos, 3).tolist(), np.round(d, 3).tolist()))
            if np.linalg.norm(d) > 0.3:
                # state is not in world frame; snap to a robot-base offset (wrist camera sits a few cm off the TCP)
                off = np.zeros(3)
                for i in range(2):
                    if abs(d[i]) < 0.12:
                        off[i] = 0.0
                    elif abs(abs(d[i]) - 0.615) < 0.12:
                        off[i] = math.copysign(0.615, d[i])
                    else:
                        off[i] = d[i]
                self.offset = off
                rb.log("frame_check: applying state->world offset", np.round(self.offset, 3).tolist())
        except EpisodeOver:
            raise
        except Exception as e:
            rb.log("frame_check error", e)

    # ------------------------------------------------------------- perception
    def perceive(self, plan, tag, exclude_xy=None):
        rb = self.rb
        sc = per.perceive(rb, plan.cube_color, tag=tag)
        if sc is None:
            return None, None, None
        self.table_z = sc.table_z
        cube = per.pick_cube(sc, plan.cube_color, exclude_xy=exclude_xy)
        info = None
        if cube is not None:
            info = per.refine_cube(rb, sc, cube)
            if info is None:
                info = (np.array([cube["xy"][0], cube["xy"][1], sc.table_z + 0.02]), 0.04, None, cube["pix"])
        tg, allt = per.pick_targets(sc, cube_xy=(info[0][:2] if info else None))
        return sc, info, tg

    # ------------------------------------------------------------- grasp
    def grasp(self, info):
        rb = self.rb
        center, size, yaw, pix = info
        ztab = self.table_z
        psi0 = math.atan2(self.R0[1, 0], self.R0[0, 0])
        dpsi = wrap90(yaw - psi0) if yaw is not None else 0.0
        Rg = yaw_rot(dpsi) @ self.R0
        self.Rg = Rg
        rb.log("grasp: cube centre=%s size=%.3f yaw=%s dpsi=%.1fdeg" % (
            np.round(center, 4).tolist(), size, None if yaw is None else round(math.degrees(yaw), 1), math.degrees(dpsi)))
        # open while moving up/over
        top = ztab + size
        pre = np.array([center[0], center[1], top + PREGRASP])
        gripper(rb, close=False, n_min=4, n_max=10)
        if self.open_sum is None:
            self.open_sum = float(np.nansum(rb.fingers))
        move_to(rb, self.w2s(pre), Rg, -1.0, tol=0.004, rtol=0.03, max_iter=40, label="pregrasp")
        zg = ztab + max(size / 2.0, 0.012)
        res = move_to(rb, self.w2s([center[0], center[1], zg]), Rg, -1.0, tol=0.003, max_iter=30,
                      vmax=0.02, stall_stop=True, label="descend")
        rb.log("grasp: descend %s ee=%s" % (res, np.round(rb.pos, 4).tolist()))
        fs = gripper(rb, close=True, n_min=8, n_max=24)
        ee_w = self.s2w(rb.pos)
        self.grasp_dz = float(center[2] - ee_w[2])
        dxy = center[:2] - ee_w[:2]
        n = np.linalg.norm(dxy)
        self.grasp_dxy = dxy if n < 0.02 else dxy * (0.02 / n)
        ratio = fs / self.open_sum if self.open_sum and self.open_sum > 1e-6 else float("nan")
        rb.log("grasp: closed fingers sum=%.4f open=%.4f ratio=%.3f dz=%.4f dxy=%s" % (
            fs, self.open_sum or float("nan"), ratio, self.grasp_dz, np.round(self.grasp_dxy, 4).tolist()))
        # lift
        lift = np.array([ee_w[0], ee_w[1], ztab + size / 2 - self.grasp_dz + HOVER])
        move_to(rb, self.w2s(lift), Rg, 1.0, tol=0.006, max_iter=25, label="lift")
        # verify
        finger_empty = math.isfinite(ratio) and ratio < 0.12
        still_there = self.cube_left_on_table(pix, size)
        rb.log("grasp verify: finger_empty=%s still_on_table=%s" % (finger_empty, still_there))
        ok = (not finger_empty) and (still_there is not True)
        self.held = ok
        self.closed_ratio = ratio
        return ok

    def cube_left_on_table(self, pix, size):
        rb = self.rb
        try:
            rb.observe()
            rng = np.random.RandomState(2)
            m = min(len(pix), 32)
            sel = pix[rng.choice(len(pix), m, replace=False)]
            Q = rb.p2p("front", [(int(a), int(b)) for a, b in sel])
            ok = np.isfinite(Q).all(axis=1)
            if ok.sum() < 5:
                return None
            h = Q[ok, 2] - self.table_z
            frac = float(np.mean((h > 0.008) & (h < size + 0.012)))
            rb.log("verify: frac of old cube pixels still at cube height = %.2f" % frac)
            return frac > 0.5
        except EpisodeOver:
            raise
        except Exception as e:
            rb.log("verify error", e)
            return None

    def still_holding(self):
        f = self.rb.fingers
        if not np.all(np.isfinite(f)) or not self.open_sum:
            return True
        r = float(np.sum(f)) / self.open_sum
        return r > 0.12

    # ------------------------------------------------------------- swing visit
    def cube_z_to_tcp(self, cube_center_z):
        return cube_center_z - self.grasp_dz

    def visit(self, txy, size):
        rb = self.rb
        ztab = self.table_z
        tcp_xy = np.asarray(txy) - self.grasp_dxy
        z_hover = self.cube_z_to_tcp(ztab + size / 2 + HOVER)
        z_touch = self.cube_z_to_tcp(ztab + size / 2 + TOUCH_EXTRA)
        r1 = move_to(rb, self.w2s([tcp_xy[0], tcp_xy[1], z_hover]), self.Rg, 1.0, tol=0.006, max_iter=40,
                     label="to-target")
        r2 = move_to(rb, self.w2s([tcp_xy[0], tcp_xy[1], z_touch]), self.Rg, 1.0, tol=0.003, max_iter=25,
                     vmax=0.02, stall_stop=True, label="touch")
        rb.hold(3, 1.0)
        zt = self.s2w(rb.pos)[2]
        r3 = move_to(rb, self.w2s([tcp_xy[0], tcp_xy[1], z_hover]), self.Rg, 1.0, tol=0.008, max_iter=25,
                     label="rise")
        rb.log("visit target %s: %s/%s/%s touch_z=%.4f (cube bottom ~%.4f above table)" % (
            np.round(txy, 3).tolist(), r1, r2, r3, zt, zt + self.grasp_dz - size / 2 - ztab))

    def place(self, xy, size, release=True):
        rb = self.rb
        ztab = self.table_z
        tcp_xy = np.asarray(xy) - self.grasp_dxy
        z_hover = self.cube_z_to_tcp(ztab + size / 2 + HOVER)
        z_place = self.cube_z_to_tcp(ztab + size / 2 + 0.004)
        move_to(rb, self.w2s([tcp_xy[0], tcp_xy[1], z_hover]), self.Rg, 1.0, tol=0.006, max_iter=40, label="to-place")
        move_to(rb, self.w2s([tcp_xy[0], tcp_xy[1], z_place]), self.Rg, 1.0, tol=0.003, max_iter=25, vmax=0.02,
                stall_stop=True, label="lower")
        if release:
            gripper(rb, close=False, n_min=6, n_max=16)
            self.held = False
            up = self.s2w(rb.pos) + np.array([0, 0, 0.10])
            move_to(rb, self.w2s(up), self.Rg, -1.0, tol=0.01, max_iter=15, label="retreat")


def run(rb):
    t_start = time.time()
    rb.log("controller", VERSION, "start")
    meta = rb.observe()
    try:
        slim = {k: v for k, v in meta.items()} if isinstance(meta, dict) else meta
        rb.save_json("first_observe_meta.json", slim)
        rb.save_json("status.json", rb.status())
        blocks = [{k: (v if k != "data" else "<%d bytes>" % len(v)) for k, v in b.items()}
                  for b in rb.last_reply.get("content", [])]
        rb.save_json("first_observe_blocks.json", blocks)
    except Exception as e:
        rb.log("save meta failed", e)
    if rb.state is None:
        rb.log("FATAL: no state parsed; meta keys:", list(meta.keys()) if isinstance(meta, dict) else type(meta))
        st = rb.status()
        rb.log("status:", json.dumps(st)[:1500])
        mcp_state = mcpio.get_state(st)
        if mcp_state is None:
            return
        rb.state = mcp_state
    text = rb.instruction or mcpio.get_instruction(rb.status())
    rb.log("instruction:", repr(text))
    plan = parse_plan(text)
    rb.log("plan: N=%d (%s) cube_color=%s target_colors=%s first=%s button=%s" % (
        plan.n, plan.n_how, plan.cube_color, plan.target_colors, plan.first, plan.button))
    rb.log("state: pos=%s rotvec=%s fingers=%s" % (np.round(rb.pos, 4).tolist(), np.round(rb.state[1], 4).tolist(),
                                                   np.round(rb.fingers, 4).tolist()))
    c = Ctl(rb)
    c.R0 = rb.rotm.copy()
    c.p0 = rb.pos.copy()
    rb.log("R0 approach axis (z col) =", np.round(c.R0[:, 2], 3).tolist())
    c.frame_check()

    # ---------------- PERCEIVE
    sc = info = tg = None
    for attempt in range(3):
        sc, info, tg = c.perceive(plan, "scene%d" % attempt)
        if info is not None and tg is not None and len(tg) >= 2:
            break
        rb.log("perceive attempt %d incomplete: cube=%s targets=%s" % (attempt, info is not None,
                                                                         0 if tg is None else len(tg)))
        # move the arm up and back a little to clear any occlusion
        try:
            p = rb.pos + np.array([-0.05, 0.0, 0.05])
            move_to(rb, p, c.R0, -1.0, tol=0.01, max_iter=8, label="clear-view")
        except EpisodeOver:
            raise
        except Exception as e:
            rb.log("clear-view error", e)
    if info is None:
        rb.log("FATAL: cube not found")
        return
    size = info[1]
    c.cube_start = info[0].copy()
    if tg is None or len(tg) == 0:
        rb.log("FATAL: no targets found")
        return
    if len(tg) == 1:
        rb.log("WARNING: only one target found; will swing between it and the cube start")
        tg = [tg[0], dict(xy=c.cube_start[:2].copy(), n=0, u=0, color="?", radius=0.0)]
    # order
    ta, tb = tg[0], tg[1]
    left, right = (ta, tb) if ta["xy"][1] > tb["xy"][1] else (tb, ta)   # world +y = robot's left
    rb.log("targets: left(+y)=%s right=%s; image u left=%.0f right=%.0f" % (
        np.round(left["xy"], 3).tolist(), np.round(right["xy"], 3).tolist(), left["u"], right["u"]))
    on_target = None
    for name, t in (("left", left), ("right", right)):
        if np.linalg.norm(t["xy"] - c.cube_start[:2]) < max(0.03, t.get("radius", 0.0)):
            on_target = name
    first = plan.first
    if plan.target_colors:
        tc = plan.target_colors[0]
        for name, t in (("left", left), ("right", right)):
            if per.color_match(t.get("color"), tc) and not per.color_match(
                    (right if name == "left" else left).get("color"), tc):
                first = name
    if on_target is not None:
        first = "right" if on_target == "left" else "left"
    if first is None:
        dl = np.linalg.norm(left["xy"] - c.cube_start[:2])
        dr = np.linalg.norm(right["xy"] - c.cube_start[:2])
        first = "left" if dl <= dr else "right"
    order = [left, right] if first == "left" else [right, left]
    n_visits = 2 * plan.n
    seq = [order[i % 2] for i in range(n_visits)]
    rb.log("sequence: first=%s on_target=%s visits=%d" % (first, on_target, n_visits))
    rb.log("phase PERCEIVE done %.1fs" % (time.time() - t_start))

    # ---------------- GRASP
    def do_grasp(tag, exclude=None):
        nonlocal info, size
        for k in range(3):
            if k > 0 or info is None:
                # re-perceive the cube from a raised pose
                _, inf2, _ = c.perceive(plan, "%s_re%d" % (tag, k), exclude_xy=exclude)
                if inf2 is None:
                    rb.log("re-perceive: cube not found")
                    continue
                info = inf2
                size = info[1]
            if c.grasp(info):
                return True
            rb.log("grasp attempt %d failed" % k)
            gripper(rb, close=False, n_min=4, n_max=10)
            up = c.s2w(rb.pos) + np.array([0, 0, 0.08])
            move_to(rb, c.w2s(up), c.Rg, -1.0, tol=0.01, max_iter=10, label="regrasp-up")
            info = None
        return False

    if not do_grasp("grasp"):
        rb.log("FATAL: grasp failed 3 times")
        return
    rb.log("phase GRASP done %.1fs" % (time.time() - t_start))

    # ---------------- SWING
    i = 0
    drops = 0
    while i < n_visits:
        last = (i == n_visits - 1)
        t = seq[i]
        if last and on_target is not None and t is (left if on_target == "left" else right):
            # final visit coincides with the start location: it is done by PLACE below
            rb.log("final visit coincides with start target; placing there")
            break
        rb.log("visit %d/%d -> %s" % (i + 1, n_visits, "left" if t is left else "right"))
        c.visit(t["xy"], size)
        if not c.still_holding():
            drops += 1
            rb.log("DROP detected after visit %d" % (i + 1))
            if drops > 2 or not do_grasp("drop%d" % drops):
                rb.log("cannot recover the cube")
                break
            # the visit may not have counted; redo it
            continue
        i += 1
    rb.log("phase SWING done %.1fs visits=%d" % (time.time() - t_start, i))

    # ---------------- PLACE
    if c.held:
        c.place(c.cube_start[:2], size, release=True)
    rb.log("phase PLACE done %.1fs" % (time.time() - t_start))

    # ---------------- BUTTON
    if plan.button and not rb.complete:
        try:
            press_button(c, plan)
        except EpisodeOver:
            raise
        except Exception as e:
            rb.log("button error", e, traceback.format_exc()[-600:])

    # ---------------- HOLD
    try:
        move_to(rb, c.w2s(np.array([c.s2w(rb.pos)[0], c.s2w(rb.pos)[1], max(c.s2w(rb.pos)[2], c.table_z + 0.18)])),
                c.R0, -1.0, tol=0.01, max_iter=10, label="final-up")
    except EpisodeOver:
        raise
    except Exception as e:
        rb.log("final-up error", e)
    for _ in range(6):
        if rb.complete or rb.ended:
            break
        rb.hold(5, -1.0)
    rb.log("DONE complete=%s ended=%s steps=%d wall=%.1fs" % (rb.complete, rb.ended, rb.step_count,
                                                               time.time() - t_start))


def press_button(c, plan):
    rb = c.rb
    sc = per.perceive(rb, None, tag="button")
    if sc is None:
        return
    cands = []
    for o in sc.objects:
        if max(o["ext"]) > 0.15 or o["hmax"] > 0.12:
            continue
        if np.linalg.norm(o["xy"] - c.cube_start[:2]) < 0.05:
            continue
        if np.linalg.norm(o["xy"] - c.cube_start[:2]) > 0.40:
            continue  # out of the workspace (e.g. robot base)
        cands.append(o)
    if not cands:
        rb.log("button: no candidate")
        return
    b = max(cands, key=lambda o: o["n"])
    top = sc.table_z + b["hmax"]
    rb.log("button at %s top=%.3f" % (np.round(b["xy"], 3).tolist(), top))
    gripper(rb, close=True, n_min=6, n_max=12)
    move_to(rb, c.w2s([b["xy"][0], b["xy"][1], top + 0.08]), c.R0, 1.0, tol=0.005, max_iter=40, label="button-above")
    move_to(rb, c.w2s([b["xy"][0], b["xy"][1], top - 0.02]), c.R0, 1.0, tol=0.003, max_iter=20, vmax=0.015,
            stall_stop=True, label="button-press")
    rb.hold(3, 1.0)
    move_to(rb, c.w2s([b["xy"][0], b["xy"][1], top + 0.10]), c.R0, 1.0, tol=0.01, max_iter=15, label="button-up")


def main(ctx):
    rb = None
    try:
        rb = Robot(ctx)
        run(rb)
    except EpisodeOver as e:
        try:
            rb.log("episode over:", e)
        except Exception:
            pass
    except Exception:
        try:
            rb.log("UNCAUGHT", traceback.format_exc())
        except Exception:
            pass
    finally:
        try:
            if rb is not None and rb.logf:
                rb.logf.close()
        except Exception:
            pass
