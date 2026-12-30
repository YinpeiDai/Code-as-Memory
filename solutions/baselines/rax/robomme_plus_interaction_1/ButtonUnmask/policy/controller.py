"""ButtonUnmask controller (blind-written: no manual exploration was possible).

Pipeline (each step logs; any exception is caught and the pipeline continues):
  INIT      observe, parse instruction (target cube colours, button colour)
  PERCEIVE0 front RGB-D -> top-down components; remember target cube xy, find button
  PROBE     small moves to verify action frame (cmd_map) and grasp-finger values
  CALIB     touch the table with closed gripper at a free spot -> tip offset (pos z - tip z)
  PRESS     press the button (descend to contact, push, rise); verify scene change
  LOCATE    re-perceive; container = object at remembered target xy
  GRASP     align yaw to container's narrow axis, wrist-refine, descend, close, check fingers
  LIFT      lift; verify; hold until episode end
Transitions: PRESS no-change -> wait -> re-press deeper (max 3) -> LOCATE anyway.
GRASP miss -> rise, re-perceive, retry with lower grasp / re-centred (max 4) -> HOLD.
"""
import math
import os
import re
import time
import traceback

import numpy as np

import mcpio
import perception as pc
from mcpio import log
from robot import Robot, EpisodeOver, rotz, wrap

VERSION = "v1-blind"
OUT = "/workspace/output"

SAFE_CLEAR = 0.16        # tip clearance above table for travel (m)
APPROACH_ABOVE = 0.07    # tip above object top before final descent
GRASP_BELOW_TOP = 0.028  # tip below container top when closing
PRESS_PUSH = 0.015       # push below contact when pressing
MAX_OPEN_W = 0.078       # gripper max graspable width
DEFAULT_TIP_OFF = 0.0    # if calibration fails


def save_img(name, arr, budget=[0]):
    try:
        if budget[0] > 14:
            return
        from PIL import Image
        os.makedirs(OUT, exist_ok=True)
        Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(os.path.join(OUT, name + ".jpg"), quality=85)
        budget[0] += 1
    except Exception as e:
        log("save_img failed", repr(e)[:200])


CONTAINER_NOUNS = r"(container|bin|cup|bowl|box|mug|lid|cover|bucket)"


def parse_container_colors(text):
    t = (text or "").lower()
    cw = "|".join(pc.COLOR_WORDS)
    return [pc.norm_color(m.group(1)) for m in re.finditer(r"\b(%s)\s+%s" % (cw, CONTAINER_NOUNS), t)]


def parse_instruction(text):
    t = (text or "").lower()
    words = pc.COLOR_WORDS
    cw = "|".join(words)
    button_color = None
    m = re.search(r"\b(%s)\s+button" % cw, t)
    if m:
        button_color = pc.norm_color(m.group(1))
    targets = []
    for m in re.finditer(r"\b(%s)\b(\s+(cube|block|box|object|one|item))?" % cw, t):
        c = pc.norm_color(m.group(1))
        after = t[m.end():m.end() + 10]
        if re.match(r"\s*button", after):
            continue
        if re.match(r"\s*" + CONTAINER_NOUNS, after):
            continue
        targets.append(c)
    # de-duplicate keeping order
    seen, out = set(), []
    for c in targets:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out, button_color


class Controller:
    def __init__(self, ctx):
        self.r = Robot(ctx)
        self.cs = pc.CloudSource(self.r)
        self.instruction = ""
        self.targets = []
        self.button_color = None
        self.z_table = None
        self.tip_off = None
        self.home = None
        self.R0 = None
        self.cube_xy = {}
        self.button = None
        self.comps0 = []
        self.grid0 = None
        self.fing_open = None
        self.fing_closed = None
        self.phase_t = {}

    # ------------------------------------------------------------------ helpers
    def phase(self, name):
        self.phase_t[name] = (time.time(), self.r.steps_sent)
        log("=== PHASE %s steps=%d remaining=%s t=%.0fs" % (name, self.r.steps_sent, self.r.remaining,
                                                           time.time() - self.r.t0))

    def tip_z_to_pos(self, tip_z):
        off = self.tip_off if self.tip_off is not None else DEFAULT_TIP_OFF
        return tip_z + off

    def goto_tip(self, xy, tip_z, **kw):
        zt = self.z_table if self.z_table is not None else 0.0
        tip_z = max(tip_z, zt + 0.004)
        tgt = np.array([xy[0], xy[1], self.tip_z_to_pos(tip_z)])
        return self.r.move_to(tgt, **kw)

    def travel(self, xy, tip_z_final=None, grip=None):
        """Rise to safe height, move over xy, (optionally) descend to tip_z_final."""
        zt = self.z_table or 0.0
        safe = zt + SAFE_CLEAR
        cur_tip = self.r.pos[2] - (self.tip_off or DEFAULT_TIP_OFF)
        if cur_tip < safe - 0.01:
            self.goto_tip(self.r.pos[:2], safe, grip=grip, log_name="rise")
        self.goto_tip(xy, safe, grip=grip, max_step=0.035, log_name="over")
        if tip_z_final is not None:
            self.goto_tip(xy, tip_z_final, grip=grip, max_step=0.02, log_name="down")

    def perceive(self, tag, save=True, cam="front"):
        """Observe and analyse. Returns (comps, grid, images)."""
        res, meta = self.r.observe()
        imgs = mcpio.parse_images(res, meta)
        if tag == "init":
            log("images:", imgs["desc"], "depth candidates:", [(c, a.shape) for c, a in imgs["all_depth"]])
        XYZ, rgb = self.cs.cloud(cam, imgs)
        self.last_cloud = (cam, XYZ, rgb)
        if XYZ is None:
            log("perceive %s: no cloud" % tag)
            return [], None, imgs
        if save and rgb is not None:
            save_img("%s_%s" % (tag, cam), rgb)
        excl = []
        if self.r.pos is not None:
            p = self.r.pos
            if self.tip_off is not None:
                excl.append((np.array([p[0], p[1], p[2] - self.tip_off]), 0.09, 0.02))
            else:
                # before calibration the fingertips may be up to ~0.1 m below the reported pose
                excl.append((np.array([p[0], p[1], p[2]]), 0.09, 0.115))
        tcp_z = self.home[2] if self.home is not None else None
        zt, comps, grid = pc.analyze(XYZ, rgb, exclude=excl, z_table=self.z_table if cam == "wrist" else None,
                                     tcp_z=tcp_z)
        if cam == "front":
            if self.z_table is None or abs(zt - self.z_table) < 0.03:
                self.z_table = zt if self.z_table is None else 0.5 * (self.z_table + zt)
        log("perceive %s cam=%s z_table=%.4f ncomps=%d" % (tag, cam, zt, len(comps)))
        for c in comps[:25]:
            log("   ", c.brief())
        return comps, grid, imgs

    # ------------------------------------------------------------------ phases
    def init(self):
        self.phase("INIT")
        self.r.status()
        res, meta = self.r.observe()
        self.instruction = mcpio.get_instruction(meta) or mcpio.get_instruction(self.r.meta)
        if not self.instruction:
            st = self.r.status()
            self.instruction = mcpio.get_instruction(st)
        self.targets, self.button_color = parse_instruction(self.instruction)
        log("VERSION", VERSION)
        log("instruction: %r targets=%s button_color=%s" % (self.instruction, self.targets, self.button_color))
        log("state0", None if self.r.state is None else np.round(self.r.state, 4).tolist(),
            "step_id", self.r.step_id, "remaining", self.r.remaining)
        self.home = self.r.pos.copy()
        self.R0 = self.r.R.copy()
        self.r.R_target = self.R0.copy()

    def find_target_cubes(self, comps):
        found = {}
        for col in self.targets:
            best, bs = None, 0.0
            for c in comps:
                if c.all_l > 0.16 or c.h > 0.15:
                    continue
                f = pc.color_fraction(c, col)
                s = f * (0.5 + 0.5 * c.cube_score) * min(1.0, c.ncells / 20.0)
                if s > bs:
                    best, bs = c, s
            if best is not None and bs > 0.12:
                found[col] = best
                log("target %s -> %s score=%.2f" % (col, best.brief(), bs))
            else:
                log("target %s not found (best score %.2f)" % (col, bs))
        return found

    def find_button(self, comps, exclude_ids, exclude_xy=()):
        cands = []
        for c in comps:
            if c.idx in exclude_ids:
                continue
            if any(math.hypot(c.cx - p[0], c.cy - p[1]) < 0.035 for p in exclude_xy):
                continue
            if c.all_l > 0.16 or c.h > 0.12 or c.ncells < 8:
                continue
            s = (1.0 - 0.8 * c.cube_score) * min(1.0, c.ncells / 40.0) * (1.0 if c.h > 0.012 else 0.6)
            if self.button_color:
                s *= 0.3 + pc.color_fraction(c, self.button_color)
            # a coloured cube of a target colour is not a button
            for col in self.targets:
                if pc.color_fraction(c, col) > 0.5 and c.cube_score > 0.3:
                    s *= 0.2
            # any saturated cube-like object is probably one of the (non-target) cubes
            if c.cube_score > 0.5 and c.color not in ("gray", "white", "black", "brown"):
                s *= 0.5
            # top smaller than base (cap on base) is button-like
            if max(c.top_w, c.top_l) < 0.75 * max(c.all_w, c.all_l):
                s *= 1.3
            cands.append((s, c))
        # flat coloured patches on the table (a flat button would not be a raised object)
        try:
            cam, XYZ, rgb = self.last_cloud
            if XYZ is not None and cam == "front":
                for d in pc.flat_patches(XYZ, rgb, self.z_table or 0.0)[:4]:
                    if any(math.hypot(d["cx"] - p[0], d["cy"] - p[1]) < 0.05 for p in exclude_xy):
                        continue
                    if any(math.hypot(d["cx"] - c.cx, d["cy"] - c.cy) < 0.04 for c in comps):
                        continue   # skirt/shadow of a raised object
                    if d["n"] < 12:
                        continue
                    fs = 0.45 * min(1.0, d["n"] / 30.0)
                    if self.button_color:
                        fs *= 0.3 + pc.color_match(d["color"], self.button_color)
                    fc = pc.Comp(idx=1000 + len(cands), label=-1, cx=d["cx"], cy=d["cy"], tcx=d["cx"], tcy=d["cy"],
                                 h=0.0, all_w=d["ext"], all_l=d["ext"], top_w=d["ext"], top_l=d["ext"], top_ang=0.0,
                                 top_dir_w=np.array([1.0, 0.0]), color=d["color"], color_frac=1.0,
                                 color_hist={d["color"]: d["n"]}, median_rgb=[0, 0, 0], ncells=d["n"],
                                 cube_score=0.0, cells_xy=np.array([[d["cx"], d["cy"]]]), cells_h=np.array([0.0]))
                    cands.append((fs, fc))
        except Exception:
            log("flat patch candidates error", traceback.format_exc()[-400:])
        cands.sort(key=lambda t: -t[0])
        for s, c in cands[:5]:
            log("button cand %.2f %s" % (s, c.brief()))
        self.button_cands = [c for _s, c in cands]
        return cands[0][1] if cands else None

    def target_from_clusters(self, col):
        """Target cube xy from 3D clusters of coloured points (works under occlusion)."""
        try:
            cam, XYZ, rgb = self.last_cloud
            if XYZ is None:
                return None
            excl = []
            if self.r.pos is not None:
                p = self.r.pos
                excl.append((np.array([p[0], p[1], p[2] - (self.tip_off or 0.0)]), 0.09, 0.02))
            cl = pc.color_clusters(XYZ, rgb, self.z_table or 0.0, col, exclude=excl)
            for d in cl[:4]:
                log("  %s cluster c=(%.3f,%.3f) top=%.3f n=%d ext=%.3f score=%.1f" % (
                    col, d["cx"], d["cy"], d["top"], d["n"], d["ext"], d["score"]))
            if cl and cl[0]["n"] >= 8:
                return cl[0]
        except Exception:
            log("target_from_clusters error", traceback.format_exc()[-500:])
        return None

    def target_from_images(self, col, images):
        """Look for the target colour in other images (video frames): front-sized RGB arrays.
        Map the pixel centroid to world xy via the current front cloud."""
        try:
            cam, XYZ, rgb = self.last_cloud
            if XYZ is None:
                return None
            zt = self.z_table or 0.0
            for k, im in enumerate(images):
                if im is None or im.shape[:2] != XYZ.shape[:2]:
                    continue
                for area, (u, v) in pc.pixel_clusters(im, col)[:3]:
                    ui, vi = int(round(u)), int(round(v))
                    win = XYZ[max(0, vi - 2):vi + 3, max(0, ui - 2):ui + 3].reshape(-1, 3)
                    win = win[np.isfinite(win).all(axis=1)]
                    if win.shape[0] == 0:
                        continue
                    p = np.median(win, axis=0)
                    if not (-0.01 < p[2] - zt < 0.15):
                        continue
                    if self.button is not None and math.hypot(p[0] - self.button.cx, p[1] - self.button.cy) < 0.04:
                        continue
                    log("target %s found in extra image %d at px (%.0f,%.0f) area=%d -> xy=(%.3f,%.3f)" % (
                        col, k, u, v, area, p[0], p[1]))
                    return np.array([p[0], p[1]])
        except Exception:
            log("target_from_images error", traceback.format_exc()[-500:])
        return None

    def disk_frames(self, limit=60):
        """Earliest saved frames of this run (conditioning video), front camera preferred."""
        import glob
        out = []
        try:
            roots = sorted(glob.glob("/workspace/runtime/autonomous_controller/runs/*/frames"),
                           key=lambda p: os.path.getmtime(p), reverse=True)[:1]
            for root in roots:
                files = [f for f in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                         if f.lower().endswith((".png", ".jpg", ".jpeg"))]
                files.sort(key=lambda f: (os.path.getmtime(f), f))
                fr = [f for f in files if "front" in f.lower()] or files
                log("disk frames under %s: %d files (%d front)" % (root, len(files), len(fr)))
                from PIL import Image
                for f in fr[:limit]:
                    try:
                        out.append(np.asarray(Image.open(f).convert("RGB")))
                    except Exception:
                        pass
        except Exception:
            log("disk_frames error", traceback.format_exc()[-400:])
        return out

    def perceive_initial(self):
        self.phase("PERCEIVE0")
        comps, grid, imgs = self.perceive("init")
        self.comps0, self.grid0 = comps, grid
        self.container_colors = parse_container_colors(self.instruction)
        found = self.find_target_cubes(comps)
        for col, c in found.items():
            self.cube_xy[col] = np.array([c.tcx, c.tcy])
            self.cube_h = c.h
        for col in self.targets:
            if col in self.cube_xy:
                continue
            d = self.target_from_clusters(col)
            if d is not None:
                self.cube_xy[col] = np.array([d["cx"], d["cy"]])
                self.cube_h = d["top"]
                log("target %s from colour cluster at (%.3f,%.3f)" % (col, d["cx"], d["cy"]))
        if not self.targets and not self.container_colors:
            # unknown target: choose most cube-like saturated comp
            cs = sorted([c for c in comps if c.color not in ("gray", "white", "black", "brown")],
                        key=lambda c: -c.cube_score)
            if cs:
                self.targets = [cs[0].color]
                self.cube_xy[cs[0].color] = np.array([cs[0].tcx, cs[0].tcy])
                found[cs[0].color] = cs[0]
                log("no target colour in instruction; guessing", cs[0].brief())
        excl_xy = list(self.cube_xy.values())
        self.button = self.find_button(comps, {c.idx for c in found.values()}, excl_xy)
        if self.button is not None:
            log("BUTTON", self.button.brief())
        missing = [c for c in self.targets if c not in self.cube_xy]
        if missing:
            log("targets not visible at step 0:", missing, "; scanning %d reply images" % len(imgs["all_rgb"]))
            extra = list(imgs["all_rgb"])
            for col in missing:
                xy = self.target_from_images(col, extra)
                if xy is None:
                    xy = self.target_from_images(col, self.disk_frames())
                if xy is not None:
                    self.cube_xy[col] = xy
        return comps

    def probe(self):
        """Verify the action frame with small moves at the start pose."""
        self.phase("PROBE")
        r = self.r
        A = np.zeros((3, 3))
        for d in [np.array([0, 0, 0.03]), np.array([0.03, 0, 0]), np.array([0, 0.03, 0])]:
            k = int(np.argmax(np.abs(d)))
            p0 = r.pos.copy()
            a = d / 0.05
            r.step([list(a / 3) + r.rot_cmd(3) + [r.grip] for _ in range(3)])
            r.hold(2)
            m = r.pos - p0
            A[:, k] = m / 0.03
            log("probe axis %d cmd=%s measured=%s" % (k, d.tolist(), np.round(m, 4).tolist()))
        good = True
        try:
            # yaw offset of the action frame from the measured x/y responses
            th_x = math.atan2(A[1, 0], A[0, 0])
            th_y = math.atan2(-A[0, 1], A[1, 1])
            gx, gy, gz = np.linalg.norm(A[:2, 0]), np.linalg.norm(A[:2, 1]), A[2, 2]
            log("probe gains x=%.2f y=%.2f z=%.2f yaw_x=%.2f yaw_y=%.2f" % (gx, gy, gz, th_x, th_y))
            M = np.eye(3)
            if gx > 0.3 and gy > 0.3 and abs(wrap(th_x - th_y)) < 0.4:
                th = math.atan2(math.sin(th_x) + math.sin(th_y), math.cos(th_x) + math.cos(th_y))
                if abs(th) > 0.25:
                    M = rotz(-th)
                    log("probe: action frame yawed by %.2f rad; correcting" % th)
            elif gx > 0.3 and gy > 0.3:
                # mirrored y?
                th_ym = math.atan2(A[0, 1], -A[1, 1])
                if abs(wrap(th_x - th_ym)) < 0.4 and abs(th_x) < 0.4:
                    M = np.diag([1.0, -1.0, 1.0])
                    log("probe: y axis mirrored; correcting")
                else:
                    good = False
            else:
                good = False
            if gz < -0.3:
                M = M @ np.diag([1.0, 1.0, -1.0])
                log("probe: z axis inverted; correcting")
            r.cmd_map = M
        except Exception:
            good = False
            log("probe analysis error", traceback.format_exc()[-400:])
        log("probe good=%s cmd_map=%s" % (good, np.round(r.cmd_map, 3).tolist()))
        # return to home
        r.move_to(self.home, log_name="home")
        # finger values open
        r.set_grip(-1, 6)
        self.fing_open = r.fingers.copy()
        log("fingers open", np.round(self.fing_open, 4).tolist())
        return good

    def free_spot(self, near):
        """A table xy near `near` with no object within 7 cm, using the initial grid."""
        comps = self.comps0
        best = None
        for rad in (0.0, 0.06, 0.1, 0.14, 0.18):
            for ang in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                p = np.array(near[:2]) + rad * np.array([math.cos(ang), math.sin(ang)])
                dmin = 1.0
                for c in comps:
                    d = np.min(np.hypot(c.cells_xy[:, 0] - p[0], c.cells_xy[:, 1] - p[1]))
                    dmin = min(dmin, d)
                if dmin > 0.07:
                    return p
                if best is None or dmin > best[0]:
                    best = (dmin, p)
            if rad == 0.0:
                continue
        return best[1] if best else np.array(near[:2])

    def calibrate(self):
        """Touch table with closed gripper to measure pos-z minus tip-z."""
        self.phase("CALIB")
        r = self.r
        zt = self.z_table or 0.0
        ref = self.button if self.button is not None else None
        near = np.array([ref.cx, ref.cy]) if ref is not None else self.home[:2]
        # prefer spot between home and button
        near = 0.5 * (near + self.home[:2])
        spot = self.free_spot(near)
        log("calib spot", np.round(spot, 3).tolist())
        r.grip = 1.0
        # start well above: pos z = table + 0.14 (tip unknown in [0, 0.12] below pos)
        start_z = max(zt + 0.14, min(r.pos[2], zt + 0.25))
        r.move_to(np.array([spot[0], spot[1], start_z]), grip=1.0, log_name="calib-above")
        r.set_grip(1.0, 6)
        # fast descent until pos z = table + 0.115, checking stalls
        contact, z = r.descend_until_contact(zt - 0.02, speed=0.012, grip=1.0, max_steps=30)
        if contact:
            self.tip_off = z - zt
            self.fing_closed = r.fingers.copy()
            log("CALIB contact at pos z=%.4f -> tip_off=%.4f fingers_closed=%s" % (
                z, self.tip_off, np.round(self.fing_closed, 4).tolist()))
        else:
            log("CALIB no contact (z=%.4f); assuming tip_off=%.3f" % (z, DEFAULT_TIP_OFF))
            self.tip_off = DEFAULT_TIP_OFF
            self.fing_closed = r.fingers.copy()
        if self.tip_off < -0.02 or self.tip_off > 0.13:
            log("tip_off out of range; using default")
            self.tip_off = DEFAULT_TIP_OFF
        # rise
        r.move_to(np.array([spot[0], spot[1], self.tip_z_to_pos(zt + SAFE_CLEAR)]), log_name="calib-up")

    def press_button(self, attempt):
        self.phase("PRESS%d" % attempt)
        r = self.r
        b = self.button
        zt = self.z_table or 0.0
        if b is None:
            log("no button known; skipping press")
            return False
        xy = np.array([b.tcx, b.tcy])
        top = zt + b.h
        r.grip = 1.0
        self.travel(xy, tip_z_final=top + 0.04, grip=1.0)
        r.set_grip(1.0, 4)
        contact, z = r.descend_until_contact(self.tip_z_to_pos(top - 0.03 - 0.01 * attempt), speed=0.006,
                                             grip=1.0, max_steps=25)
        tip = z - self.tip_off
        log("press contact=%s tip=%.4f (button top est %.4f)" % (contact, tip, top))
        # push a bit further and hold
        push = PRESS_PUSH + 0.008 * attempt
        tgt = np.array([xy[0], xy[1], z - push])
        rows = []
        for _ in range(6):
            d = (tgt - r.pos) if not rows else np.array([0, 0, -push / 6])
            rows.append(list(np.clip(r.cmd_map @ np.array([0, 0, -push / 4]) / 0.05, -1, 1)) + [0, 0, 0, 1.0])
        r.step(rows)
        r.hold(4, grip=1.0)
        log("press bottom pos=%s" % np.round(r.pos, 4).tolist())
        self.goto_tip(r.pos[:2], zt + SAFE_CLEAR, grip=1.0, log_name="press-up")
        return True

    def scene_changed(self, comps):
        """Compare with initial comps: did objects appear / grow near cubes?"""
        if self.grid0 is None:
            return True, "no baseline"
        score = 0.0
        notes = []
        for col, xy in self.cube_xy.items():
            loc = self.local_at(comps, xy)
            if loc is None:
                notes.append("%s: nothing at cube xy" % col)
                continue
            notes.append("%s: h=%.3f (cube %.3f) col=%s" % (col, loc["h"], getattr(self, "cube_h", 0.04),
                                                           loc.get("color")))
            if loc["h"] > getattr(self, "cube_h", 0.04) + 0.008:
                score += 1
            if loc.get("color") and pc.color_match(loc["color"], col) < 0.5:
                score += 1
        # new comps count / area
        a0 = sum(c.ncells for c in self.comps0)
        a1 = sum(c.ncells for c in comps)
        notes.append("area %d -> %d" % (a0, a1))
        if a1 > 1.3 * a0 + 30:
            score += 1
        return score >= 1, "; ".join(notes)

    def local_at(self, comps, xy, radius=0.05):
        best, bd = None, 1e9
        for c in comps:
            d = np.min(np.hypot(c.cells_xy[:, 0] - xy[0], c.cells_xy[:, 1] - xy[1]))
            if d < bd:
                best, bd = c, d
        if best is None or bd > 0.03:
            return None
        loc = pc.local_top({"xy": best.cells_xy, "h": best.cells_h}, xy, radius)
        if loc is not None:
            loc["color"] = best.color
            loc["comp"] = best
        return loc

    def park(self):
        zt = self.z_table or 0.0
        self.travel(self.home[:2], grip=self.r.grip)
        self.r.move_to(self.home, log_name="park")

    def locate_container(self, col, comps):
        xy = self.cube_xy.get(col)
        if xy is None:
            return None
        loc = self.local_at(comps, xy, radius=0.05)
        if loc is None:
            log("no object at target xy", np.round(xy, 3).tolist())
            return None
        log("container for %s: c=(%.3f,%.3f) h=%.3f w=%.3f l=%.3f dir_w=%s n=%d" % (
            col, loc["cx"], loc["cy"], loc["h"], loc["w"], loc["l"], np.round(loc["dir_w"], 2).tolist(), loc["n"]))
        return loc

    def wrist_refine(self, loc):
        """Look down with the wrist camera from above the container; refine centre/orientation."""
        try:
            comps, grid, imgs = self.perceive("wrist", cam="wrist")
            if not comps:
                return loc
            best, bd = None, 1e9
            for c in comps:
                d = math.hypot(c.tcx - loc["cx"], c.tcy - loc["cy"])
                if d < bd:
                    best, bd = c, d
            if best is None or bd > 0.04:
                log("wrist refine: no comp near (%.3f)" % bd)
                return loc
            l2 = pc.local_top({"xy": best.cells_xy, "h": best.cells_h}, (loc["cx"], loc["cy"]), 0.055)
            if l2 is None:
                return loc
            dc = math.hypot(l2["cx"] - loc["cx"], l2["cy"] - loc["cy"])
            dims_ok = abs(l2["w"] - loc["w"]) < 0.006 and abs(l2["l"] - loc["l"]) < 0.006
            if abs(l2["h"] - loc["h"]) > 0.02 or dc > 0.02 or not dims_ok:
                log("wrist refine inconsistent (dc=%.3f w=%.3f l=%.3f h=%.3f); keep front estimate" % (
                    dc, l2["w"], l2["l"], l2["h"]))
                return loc
            log("wrist refine: c=(%.3f,%.3f) h=%.3f w=%.3f l=%.3f" % (l2["cx"], l2["cy"], l2["h"], l2["w"], l2["l"]))
            new = dict(loc)
            new["cx"] = 0.5 * (loc["cx"] + l2["cx"])
            new["cy"] = 0.5 * (loc["cy"] + l2["cy"])
            new["h"] = 0.5 * (loc["h"] + l2["h"])
            return new
        except EpisodeOver:
            raise
        except Exception:
            log("wrist refine error", traceback.format_exc()[-800:])
            return loc

    def grasped(self):
        f = self.r.fingers
        if f is None or self.fing_open is None:
            return None
        s = float(np.sum(f))
        so = float(np.sum(self.fing_open))
        sc = float(np.sum(self.fing_closed)) if self.fing_closed is not None else 0.0
        thr = sc + 0.12 * (so - sc)
        log("fingers %s sum=%.4f open=%.4f closed=%.4f thr=%.4f" % (np.round(f, 4).tolist(), s, so, sc, thr))
        return s > thr

    def grasp_lift(self, col, loc, attempt):
        self.phase("GRASP_%s_%d" % (col, attempt))
        r = self.r
        zt = self.z_table or 0.0
        # yaw: fingers close along container's narrow axis (dir_w)
        dw = np.array(loc["dir_w"], dtype=float)
        yaw_off = [0.0, 0.0, 0.26, -0.26, 0.52][min(attempt, 4)]
        if attempt >= 4 and loc["l"] - loc["w"] > 0.01:
            yaw_off = math.pi / 2   # finger axis may be the other hand axis
        want = math.atan2(dw[1], dw[0]) + yaw_off
        cur = r.yaw()
        dy = wrap(want - cur)
        if dy > math.pi / 2:
            dy -= math.pi
        if dy < -math.pi / 2:
            dy += math.pi
        width = loc["w"]
        if width > MAX_OPEN_W and loc["l"] <= MAX_OPEN_W + 0.01:
            pass
        log("grasp yaw cur=%.2f want=%.2f (off %.2f) delta=%.2f width=%.3f len=%.3f" % (
            cur, want, yaw_off, dy, width, loc["l"]))
        r.R_target = rotz(dy) @ r.R
        xy = np.array([loc["cx"], loc["cy"]])
        top = zt + loc["h"]
        r.grip = -1.0
        self.travel(xy, grip=-1.0)
        r.rotate_to()
        # wrist refine from above (first attempt only, or after a miss)
        loc2 = self.wrist_refine(loc)
        if loc2 is not loc:
            xy = np.array([loc2["cx"], loc2["cy"]])
            top = zt + loc2["h"]
            dw = np.array(loc2["dir_w"], dtype=float)
            want = math.atan2(dw[1], dw[0]) + yaw_off
            dy = wrap(want - r.yaw())
            if dy > math.pi / 2:
                dy -= math.pi
            if dy < -math.pi / 2:
                dy += math.pi
            if abs(dy) > 0.05:
                r.R_target = rotz(dy) @ r.R
                r.rotate_to()
        r.set_grip(-1.0, 8)
        log("yaw after align=%.2f (target dir %.2f)" % (r.yaw(), math.atan2(dw[1], dw[0])))
        below = GRASP_BELOW_TOP + 0.008 * (attempt - 1)
        h_obj = top - zt
        tip_grasp = max(zt + 0.006, top - min(below, max(0.6 * h_obj, 0.01)))
        self.goto_tip(xy, top + APPROACH_ABOVE, grip=-1.0, max_step=0.025, log_name="pre-grasp")
        self.goto_tip(xy, top + 0.015, grip=-1.0, max_step=0.012, log_name="approach")
        fdir = r.finger_dir()[:2]
        offsets = [0.0, 0.006, -0.006, 0.011, -0.011]
        tip_now = None
        for k, off in enumerate(offsets):
            p = xy + fdir * off
            if k > 0:
                self.goto_tip(p, top + 0.012, grip=-1.0, max_step=0.01, tol=0.003, max_iter=6)
            self.goto_tip(p, tip_grasp, grip=-1.0, max_step=0.008, tol=0.003, max_iter=10)
            tip_now = r.pos[2] - self.tip_off
            log("grasp descent try %d off=%.3f tip=%.4f wanted=%.4f (top %.4f)" % (k, off, tip_now, tip_grasp, top))
            if tip_now < tip_grasp + 0.01:
                xy = p
                break
            log("blocked above grasp depth (finger on container top?)")
        if tip_now is not None and tip_now > tip_grasp + 0.01:
            # could not straddle: try anyway from the original centre
            self.goto_tip(xy, tip_grasp, grip=-1.0, max_step=0.008, tol=0.003, max_iter=6)
        r.set_grip(1.0, 12)
        g = self.grasped()
        log("grasp check:", g)
        if g is False:
            r.set_grip(-1.0, 6)
            self.goto_tip(r.pos[:2], top + APPROACH_ABOVE, grip=-1.0, log_name="retreat")
            return False
        # lift
        self.goto_tip(xy, top + 0.10, grip=1.0, max_step=0.015, log_name="lift")
        self.goto_tip(xy, max(top + 0.14, zt + 0.2), grip=1.0, max_step=0.02, log_name="lift2")
        g2 = self.grasped()
        log("after lift grasp:", g2)
        if g2 is False:
            return False
        return True

    def verify_lift(self, col):
        try:
            comps, grid, imgs = self.perceive("lifted")
            xy = self.cube_xy.get(col)
            loc = self.local_at(comps, xy, 0.04) if xy is not None else None
            if loc is not None:
                log("after lift at target xy: h=%.3f color=%s" % (loc["h"], loc.get("color")))
        except EpisodeOver:
            raise
        except Exception:
            log("verify_lift error", traceback.format_exc()[-500:])

    def put_back(self, xy, top):
        r = self.r
        zt = self.z_table or 0.0
        self.goto_tip(xy, top + 0.01 - GRASP_BELOW_TOP + 0.01, grip=1.0, max_step=0.015, log_name="putback")
        r.set_grip(-1.0, 8)
        self.goto_tip(r.pos[:2], zt + SAFE_CLEAR, grip=-1.0, log_name="putback-up")

    def hold_forever(self):
        self.phase("HOLD")
        n = 0
        while not self.r.ended and n < 400:
            n += 1
            self.r.hold(50)
            if self.r.complete:
                if n == 1 or n % 20 == 0:
                    log("task_complete reported; holding")

    # ------------------------------------------------------------------ main
    def assign_missing_targets(self, comps):
        """Container-colour instructions and hidden targets: choose container xy from current scene."""
        try:
            if not self.targets and getattr(self, "container_colors", None):
                for col in self.container_colors:
                    best, bs = None, 0.0
                    for c in comps:
                        f = pc.color_fraction(c, col)
                        if f > bs:
                            best, bs = c, f
                    if best is not None and bs > 0.3:
                        self.targets.append(col)
                        self.cube_xy[col] = np.array([best.tcx, best.tcy])
                        log("container-colour target %s -> %s" % (col, best.brief()))
            missing = [c for c in self.targets if c not in self.cube_xy]
            if not missing:
                return
            bxy = (self.button.cx, self.button.cy) if self.button is not None else (99, 99)
            cont = [c for c in comps if math.hypot(c.cx - bxy[0], c.cy - bxy[1]) > 0.04
                    and 0.02 < c.h < 0.15 and 0.025 < c.all_l < 0.14]
            taken = list(self.cube_xy.values())
            cont = [c for c in cont if all(math.hypot(c.cx - p[0], c.cy - p[1]) > 0.04 for p in taken)]
            for col in missing:
                if not cont:
                    log("no container candidates for hidden target", col)
                    break
                # with no memory of the cube, any container is a guess: take the most container-like
                cont.sort(key=lambda c: -(c.ncells * (0.5 + c.cube_score)))
                c = cont.pop(0)
                self.cube_xy[col] = np.array([c.tcx, c.tcy])
                log("GUESS for hidden target %s -> %s" % (col, c.brief()))
        except Exception:
            log("assign_missing_targets error", traceback.format_exc()[-500:])

    def run(self):
        r = self.r
        self.init()
        self.perceive_initial()
        try:
            if r.remaining is not None and r.remaining < 350:
                log("small step budget (%d): skipping probe" % r.remaining)
                r.set_grip(-1, 4)
                self.fing_open = r.fingers.copy()
            else:
                self.probe()
        except EpisodeOver:
            raise
        except Exception:
            log("probe error", traceback.format_exc()[-800:])
        try:
            self.calibrate()
        except EpisodeOver:
            raise
        except Exception:
            log("calib error", traceback.format_exc()[-800:])
            if self.tip_off is None:
                self.tip_off = DEFAULT_TIP_OFF
        # press button, verify change
        changed = False
        comps = self.comps0
        for attempt in range(3):
            try:
                pressed = self.press_button(attempt)
            except EpisodeOver:
                raise
            except Exception:
                log("press error", traceback.format_exc()[-800:])
                pressed = False
            try:
                self.park()
                for w in range(3):
                    r.hold(10 if w == 0 else 20)
                    comps, grid, _ = self.perceive("post_press%d_%d" % (attempt, w), save=(w == 0))
                    changed, why = self.scene_changed(comps)
                    log("scene changed=%s: %s" % (changed, why))
                    if changed:
                        break
            except EpisodeOver:
                raise
            except Exception:
                log("post-press perceive error", traceback.format_exc()[-800:])
            if changed or not pressed:
                break
            if attempt == 1 and len(getattr(self, "button_cands", [])) > 1:
                # pressing the best candidate twice changed nothing: try the next candidate
                self.button = self.button_cands[1]
                log("switching to next button candidate", self.button.brief())
        self.assign_missing_targets(comps)
        # pick containers in order
        for ti, col in enumerate(self.targets):
            ok = False
            for attempt in range(1, 5):
                try:
                    if attempt > 1 or ti > 0:
                        self.park()
                        comps, grid, _ = self.perceive("relocate_%s_%d" % (col, attempt), save=False)
                    loc = self.locate_container(col, comps)
                    if loc is None:
                        xy = self.cube_xy.get(col)
                        if xy is None:
                            log("no location for target", col)
                            break
                        loc = {"cx": xy[0], "cy": xy[1], "h": getattr(self, "cube_h", 0.04) + 0.02,
                               "w": 0.05, "l": 0.05, "dir_w": np.array([1.0, 0.0]), "ang": 0.0, "n": 0}
                    ok = self.grasp_lift(col, loc, attempt)
                    if ok:
                        self.verify_lift(col)
                        break
                except EpisodeOver:
                    raise
                except Exception:
                    log("grasp error", traceback.format_exc()[-1000:])
            log("target %s lifted=%s" % (col, ok))
            if ok and ti < len(self.targets) - 1:
                r.hold(20)
                try:
                    self.put_back(np.array([loc["cx"], loc["cy"]]), (self.z_table or 0) + loc["h"])
                except EpisodeOver:
                    raise
                except Exception:
                    log("put_back error", traceback.format_exc()[-500:])
        self.hold_forever()


def main(ctx):
    c = None
    try:
        c = Controller(ctx)
        c.run()
    except EpisodeOver:
        log("episode ended")
    except Exception:
        log("FATAL", traceback.format_exc()[-3000:])
        # never return mid-episode without trying to hold
        try:
            if c is not None and not c.r.ended:
                c.hold_forever()
        except Exception:
            log("hold after fatal failed", traceback.format_exc()[-500:])
    finally:
        try:
            if c is not None:
                log("done steps=%d ended=%s complete=%s t=%.0fs" % (c.r.steps_sent, c.r.ended, c.r.complete,
                                                                  time.time() - c.r.t0))
        except Exception:
            pass
