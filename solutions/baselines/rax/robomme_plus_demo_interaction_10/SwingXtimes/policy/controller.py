"""SwingXtimes v2 controller (RoboMME-Plus, plus_* tools, rgbd profile).

Plan: parse instruction -> grasp named cube (front depth estimate, wrist yaw/xy refine) ->
for each leg chase the destination target (targets may jump away) until it turns red ->
put the cube back on its pick spot -> press the button (episode ends on press).
"""
import base64
import io
import json
import math
import os
import re
import time
import traceback

import numpy as np

from perception import (COLORS, color_mask, white_mask, label, square_angle, sample_pixels,
                        cloud_from_depth, find_button, find_targets, find_cubes)

POS_SCALE = 0.05
ROT_SCALE = 0.5
HOVER_Z = 0.15
SWING_Z = 0.075
GRASP_Z = 0.019
PLACE_Z = 0.05
OUT_DIR = "/workspace/output"
T0 = time.time()
WALL_LIMIT = 4200.0


class EpisodeEnded(Exception):
    pass


# ------------------------------------------------------------------ utils
class Logger:
    def __init__(self):
        self.dir = OUT_DIR
        try:
            os.makedirs(self.dir, exist_ok=True)
        except Exception:
            pass
        self.f = None
        try:
            self.f = open(os.path.join(self.dir, "controller_log.txt"), "a")
        except Exception:
            self.f = None

    def __call__(self, msg):
        line = "[%7.1fs] %s" % (time.time() - T0, msg)
        print(line, flush=True)
        if self.f:
            try:
                self.f.write(line + "\n"); self.f.flush()
            except Exception:
                pass

    def image(self, name, arr):
        if arr is None:
            return
        try:
            from PIL import Image
            Image.fromarray(np.asarray(arr, np.uint8)).save(os.path.join(self.dir, name))
        except Exception:
            pass


def decode_png(b64):
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(b64)))
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        return np.array(im)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return np.array(im)


def quat_wxyz_to_R(q):
    w, x, y, z = [float(a) for a in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def aa_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def R_to_aa(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > math.pi - 1e-3:
        # near pi: axis from diagonal
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.maximum(np.diag(A), 0))
        i = int(np.argmax(k))
        if k[i] > 1e-6:
            k = A[:, i] / k[i]
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


R_HOME = aa_to_R([-math.pi, 0, 0])


# ------------------------------------------------------------------ observation
class Obs:
    def __init__(self, meta, images):
        self.meta = meta
        st = meta.get("state") or []
        self.pos = np.array(st[0:3], float) if len(st) >= 3 else None
        self.aa = np.array(st[3:6], float) if len(st) >= 6 else None
        self.R = aa_to_R(self.aa) if self.aa is not None else None
        self.fingers = float(np.mean(st[6:8])) if len(st) >= 8 else None
        self.step_id = meta.get("step_id")
        self.ended = bool(meta.get("episode_ended"))
        lim = meta.get("episode_limits") or {}
        self.remaining = lim.get("remaining_episode_steps")
        self.instruction = meta.get("instruction")
        self.imgs = {}
        for att in meta.get("attachments") or []:
            idx = att.get("content_index")
            if idx is None or idx >= len(images) or images[idx] is None:
                continue
            self.imgs[(att.get("camera"), att.get("kind"))] = images[idx]
        self.cams = {}
        for cam, p in (meta.get("camera_poses") or {}).items():
            try:
                self.cams[cam] = (np.array(p["position_m"], float), quat_wxyz_to_R(p["quaternion_wxyz"]),
                                  p.get("convention", "OpenGL"))
            except Exception:
                pass
        self.K = {}
        for cam, k in (meta.get("camera_intrinsics") or {}).items():
            try:
                self.K[cam] = np.array(k["matrix"], float)
            except Exception:
                pass
        self.dscale = {}
        for cam, d in (meta.get("depth") or {}).items():
            self.dscale[cam] = float(d.get("meters_per_unit", 0.001))
        self._cloud = {}

    def rgb(self, cam):
        a = self.imgs.get((cam, "rgb"))
        if a is None:
            return None
        if not isinstance(a, np.ndarray):
            a = decode_png(a)
            self.imgs[(cam, "rgb")] = a
        return a

    def depth(self, cam):
        a = self.imgs.get((cam, "depth"))
        if a is None:
            return None
        if not isinstance(a, np.ndarray) or a.dtype != np.float64:
            if not isinstance(a, np.ndarray):
                a = decode_png(a)
            if a.ndim == 3:
                a = a[..., 0]
            a = a.astype(np.float64) * self.dscale.get(cam, 0.001)
            self.imgs[(cam, "depth")] = a
        return a

    def cloud(self, cam):
        if cam in self._cloud:
            return self._cloud[cam]
        d = self.depth(cam)
        if d is None or cam not in self.cams:
            return None
        pos, R, conv = self.cams[cam]
        K = self.K.get(cam, np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1]]))
        P = cloud_from_depth(d, K, pos, R, opengl=(str(conv).lower() == "opengl"))
        self._cloud[cam] = P
        return P


def split_reply(raw):
    blocks = raw.get("content", raw) if isinstance(raw, dict) else raw
    meta, images = None, []
    for b in blocks or []:
        if isinstance(b, dict) and b.get("type") == "text" and meta is None:
            try:
                meta = json.loads(b.get("text", ""))
            except Exception:
                meta = {"_text": b.get("text", "")}
            images.append(None)
        elif isinstance(b, dict) and b.get("type") == "image":
            images.append(b.get("data"))
        else:
            images.append(None)
    return meta or {}, images


# ------------------------------------------------------------------ robot
class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.last = None
        self.steps = 0
        self.calls = 0
        self.R_des = R_HOME.copy()
        self.grip_sign = 1.0
        self.step_errors = 0
        self.rot_ok = True

    def call(self, tool, **kw):
        if time.time() - T0 > WALL_LIMIT:
            raise EpisodeEnded("wall limit guard")
        self.calls += 1
        tries = 1 if tool == "plus_step" else 3
        for k in range(tries):
            try:
                return self.ctx.call(tool, **kw)
            except Exception as ex:
                msg = str(ex).lower()
                if "ended" in msg or "no interactive episode" in msg or k == tries - 1:
                    raise
                time.sleep(0.5)

    def _obs_from(self, raw):
        meta, images = split_reply(raw)
        o = Obs(meta, images)
        if o.ended:
            self.last = o if o.pos is not None else self.last
            raise EpisodeEnded("episode ended (step %s)" % o.step_id)
        return o

    def observe(self):
        o = self._obs_from(self.call("plus_observe"))
        if o.pos is None:
            raise RuntimeError("observation without state: %s" % str(o.meta)[:300])
        self.last = o
        return o

    def g(self, grip):
        return float(np.clip(grip * self.grip_sign, -1, 1))

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        for i in range(0, len(rows), 100):
            chunk = rows[i:i + 100]
            try:
                raw = self.call("plus_step", actions=chunk)
            except EpisodeEnded:
                raise
            except Exception as ex:
                self.step_errors += 1
                self.log("plus_step error #%d: %r" % (self.step_errors, ex))
                try:
                    st = json.loads(self.ctx.call("plus_status")["content"][0]["text"])
                    if st.get("finished") or not st.get("active", True):
                        raise EpisodeEnded("status says finished")
                except EpisodeEnded:
                    raise
                except Exception:
                    pass
                if self.step_errors > 8:
                    raise
                return self.observe()
            self.steps += len(chunk)
            o = self._obs_from(raw)
            if o.pos is None:
                o = self.observe()
            self.last = o
            try:
                for s in (o.meta.get("transition") or {}).get("steps", []):
                    if s.get("motion_error"):
                        self.log("motion_error at step %s: %s" % (s.get("step_id"), s.get("motion_error")))
                        break
            except Exception:
                pass
        return self.last

    def rot_cmd(self, o, n, max_per=0.15):
        """Per-row rotation command driving orientation to R_des (world axis-angle)."""
        if o.R is None or not self.rot_ok:
            return [0.0, 0.0, 0.0]
        e = R_to_aa(self.R_des @ o.R.T)
        ang = np.linalg.norm(e)
        if ang < math.radians(0.8):
            return [0.0, 0.0, 0.0]
        per = e / max(n, 1)
        if np.linalg.norm(per) > max_per:
            per = per / np.linalg.norm(per) * max_per
        return list(per / ROT_SCALE)

    def yaw_err(self, o):
        if o.R is None:
            return 0.0
        e = R_to_aa(self.R_des @ o.R.T)
        return float(np.linalg.norm(e))

    def move_to(self, target, grip, vmax=0.02, tol=0.004, rounds=12, max_chunk=8, label_=""):
        target = np.asarray(target, float).copy()
        target[2] = max(target[2], 0.0)
        o = self.last if self.last is not None else self.observe()
        dist = None
        for r in range(rounds):
            d = target - o.pos
            dist = float(np.linalg.norm(d))
            if dist < tol and self.yaw_err(o) < math.radians(2.5):
                return True
            n = int(np.clip(math.ceil(dist / vmax), 1, max_chunk))
            per = d / n
            if np.linalg.norm(per) > vmax:
                per = per / np.linalg.norm(per) * vmax
            rot = self.rot_cmd(o, n)
            row = list(per / POS_SCALE) + rot + [self.g(grip)]
            o = self.step([row] * n)
        self.log("move_to %s: residual %.4f (target %s pos %s)" % (label_, dist, np.round(target, 3), np.round(o.pos, 3)))
        return dist is not None and dist < 3 * tol

    def hold(self, grip, n):
        o = self.last
        rot = self.rot_cmd(o, 1) if o is not None else [0, 0, 0]
        rows = [[0, 0, 0] + rot + [self.g(grip)]] + [[0, 0, 0, 0, 0, 0, self.g(grip)]] * (n - 1)
        return self.step(rows)

    def set_yaw_delta(self, dyaw):
        self.R_des = Rz(dyaw) @ self.R_des


# ------------------------------------------------------------------ instruction
WORDNUM = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def parse_instruction(s):
    s0 = (s or "").lower()
    color = None
    m = re.search(r"pick up the (\w+) cube", s0)
    if m and m.group(1) in COLORS:
        color = m.group(1)
    else:
        found = [(s0.find(c), c) for c in COLORS if c in s0]
        if found:
            color = sorted(found)[0][1]
    count = None
    m = re.search(r"(\w+)\s+times", s0)
    if m:
        w = m.group(1)
        if w.isdigit():
            count = int(w)
        elif w in WORDNUM:
            count = WORDNUM[w]
    if count is None:
        for w in ("once", "twice", "thrice"):
            if re.search(r"\b%s\b" % w, s0):
                count = WORDNUM[w]
    first = "right"
    m = re.search(r"(right|left)-to-(right|left)", s0)
    if m:
        first = m.group(1)
    else:
        ir, il = s0.find("right"), s0.find("left")
        if ir >= 0 and il >= 0 and il < ir:
            first = "left"
    return color, count, first


# ------------------------------------------------------------------ task
class Task:
    def __init__(self, ctx):
        self.log = Logger()
        self.R = Robot(ctx, self.log)
        self.color, self.count, self.first = None, None, "right"
        self.cube_xy = None
        self.pick_xy = None
        self.targets = {}
        self.button = None
        self.y_mid = 0.0
        self.yaw_sign = 1.0
        self.grasp_attempts = 0
        self.visits = 0
        self.nref = {}

    # ---------------- perception
    def scan(self, o, need_cube=True):
        f = o.rgb("front")
        P = o.cloud("front")
        if f is None or P is None:
            return None
        b = find_button(f, P)
        tg = find_targets(f, P, None if b is None else b["xy"])
        cubes = find_cubes(f, P, self.color) if need_cube else []
        return {"button": b, "targets": tg, "cubes": cubes}

    def table_cubes(self, sc):
        if not sc:
            return []
        good = [c for c in sc["cubes"] if 0.025 < c["ztop"] < 0.07]
        if good:
            return good
        return [c for c in sc["cubes"] if c["ztop"] < 0.07]

    def side_of(self, xy):
        return "right" if xy[1] < self.y_mid else "left"

    def init_scene(self, o):
        sc = self.scan(o)
        tg = sorted(sc["targets"], key=lambda t: -t["n"])[:2]
        self.log("scene: button=%s targets=%s cubes=%s" % (
            None if sc["button"] is None else np.round(sc["button"]["xy"], 3),
            [(np.round(t["xy"], 3).tolist(), t["n"]) for t in sc["targets"]],
            [(np.round(c["xy"], 3).tolist(), round(c["ztop"], 3), c["n"]) for c in sc["cubes"]]))
        if len(tg) == 2:
            tg.sort(key=lambda t: t["xy"][1])
            self.targets = {"right": tg[0]["xy"].copy(), "left": tg[1]["xy"].copy()}
            self.nref = {"right": tg[0]["n"], "left": tg[1]["n"]}
            self.y_mid = float((tg[0]["xy"][1] + tg[1]["xy"][1]) / 2)
        elif len(tg) == 1:
            t = tg[0]["xy"]
            self.targets = {("right" if t[1] < 0 else "left"): t.copy()}
            self.y_mid = 0.0
        self.button = None if sc["button"] is None else sc["button"]["xy"].copy()
        cubes = self.table_cubes(sc)
        if cubes:
            self.cube_xy = cubes[0]["xy"].copy()
        self.log("targets %s y_mid %.3f cube %s" % ({k: np.round(v, 3).tolist() for k, v in self.targets.items()},
                                                    self.y_mid, None if self.cube_xy is None else np.round(self.cube_xy, 3)))

    # ---------------- run
    def run(self):
        log, R = self.log, self.R
        o = R.observe()
        self.color, self.count, self.first = parse_instruction(o.instruction)
        log("instruction: %r -> color=%s count=%s first=%s" % (o.instruction, self.color, self.count, self.first))
        if self.color is None:
            self.color = "red"
        if self.count is None:
            self.count = 3
        log.image("front_start.png", o.rgb("front"))
        log.image("wrist_start.png", o.rgb("wrist"))
        self.init_scene(o)
        if self.cube_xy is None:
            log("cube not found at start")
        ok = self.grasp_with_retries()
        log("grasp ok=%s steps=%d" % (ok, R.steps))
        self.swing()
        self.put_down()
        self.press_button()
        log("done; steps=%d calls=%d" % (R.steps, R.calls))

    # ---------------- grasp
    def grasp_with_retries(self):
        while self.grasp_attempts < 5:
            self.grasp_attempts += 1
            try:
                if self.grasp(self.grasp_attempts):
                    return True
            except EpisodeEnded:
                raise
            except Exception as ex:
                self.log("grasp exception %r\n%s" % (ex, traceback.format_exc()))
            R = self.R
            R.hold(-1, 6)
            R.move_to(list(R.last.pos[:2]) + [0.25], -1, vmax=0.03, tol=0.01, label_="retreat")
            R.R_des = R_HOME.copy()
            R.move_to([-0.06, 0.0, 0.40], -1, vmax=0.04, tol=0.02, label_="retreat-home")
            sc = self.scan(R.last)
            cubes = self.table_cubes(sc)
            if cubes:
                self.cube_xy = cubes[0]["xy"].copy()
                self.log("re-perceived cube at %s" % np.round(self.cube_xy, 3))
        return False

    def wrist_cube(self, o):
        w = o.rgb("wrist")
        P = o.cloud("wrist")
        if w is None:
            return None
        m = color_mask(w, self.color)
        best = None
        for ys, xs in label(m):
            if len(ys) < 30:
                continue
            if P is not None:
                pts = P[ys, xs]
                pts = pts[np.isfinite(pts).all(1)]
                if len(pts) < 10:
                    continue
                zmax = np.percentile(pts[:, 2], 95)
                top = pts[pts[:, 2] > zmax - 0.008]
                xy = top[:, :2].mean(0)
            else:
                continue
            d = np.linalg.norm(xy - self.cube_xy) if self.cube_xy is not None else 0.0
            if d > 0.06 or zmax > 0.07:
                continue
            if best is None or d < best[0]:
                best = (d, ys, xs, xy, zmax)
        return best

    def grasp(self, attempt):
        R, log = self.R, self.log
        if self.cube_xy is None:
            log("no cube estimate")
            return False
        cx, cy = map(float, self.cube_xy)
        log("grasp attempt %d: cube at %.3f %.3f" % (attempt, cx, cy))
        R.move_to([cx, cy, HOVER_Z], -1, vmax=0.035, tol=0.006, label_="approach")
        prev_ang = None
        for it in range(6):
            o = R.last
            wc = self.wrist_cube(o)
            if wc is None:
                log("wrist: cube not found (it %d)" % it)
                break
            _, ys, xs, xy, zmax = wc
            ang = square_angle(xs, ys)
            log("wrist it %d: px(%.0f,%.0f) n=%d ang=%.1f xy=%s ztop=%.3f pos=%s" % (
                it, xs.mean(), ys.mean(), len(ys), ang, np.round(xy, 4), zmax, np.round(o.pos, 4)))
            if it == 0:
                log.image("wrist_hover_%d.png" % attempt, o.rgb("wrist"))
            if prev_ang is not None and 5 < abs(prev_ang) < 40:
                wrong = (2 * prev_ang + 45.0) % 90.0 - 45.0
                if abs(ang - wrong) + 2 < abs(ang):
                    self.yaw_sign *= -1
                    log("yaw sign flipped -> %s" % self.yaw_sign)
            moved = False
            if np.linalg.norm(xy - np.array([cx, cy])) < 0.05:
                cx, cy = float(xy[0]), float(xy[1])
            if abs(ang) > 2.0:
                R.set_yaw_delta(-self.yaw_sign * math.radians(ang))
                prev_ang = ang
                moved = True
            else:
                prev_ang = None
            if np.linalg.norm(o.pos[:2] - np.array([cx, cy])) > 0.003:
                moved = True
            if not moved:
                break
            R.move_to([cx, cy, HOVER_Z], -1, vmax=0.02, tol=0.003, rounds=6, label_="hover-refine")
        self.cube_xy = np.array([cx, cy])
        self.pick_xy = np.array([cx, cy])
        R.move_to([cx, cy, 0.06], -1, vmax=0.025, tol=0.005, label_="descend1")
        R.move_to([cx, cy, GRASP_Z], -1, vmax=0.01, tol=0.004, rounds=8, label_="descend2")
        o = R.hold(+1, 10)
        log("closed: fingers=%.4f pos=%s" % (o.fingers, np.round(o.pos, 4)))
        R.move_to([cx, cy, HOVER_Z - 0.03], +1, vmax=0.02, tol=0.01, label_="lift")
        o = R.last
        held = self.is_held(o)
        log("lifted: fingers=%.4f held=%s" % (o.fingers, held))
        log.image("wrist_lift_%d.png" % attempt, o.rgb("wrist"))
        return held

    def is_held(self, o):
        return o.fingers is not None and 0.005 < o.fingers < 0.037

    # ---------------- swing
    def wrist_targets(self, o):
        w = o.rgb("wrist")
        P = o.cloud("wrist")
        if w is None or P is None:
            return []
        tg = find_targets(w, P, self.button)
        return [t for t in tg if t["n"] >= 60]

    def dest_target(self, o, side, last_xy):
        """Returns (xy, red, source) for the destination target on `side`, or (last_xy, False, None)."""
        sc = self.scan(o, need_cube=False)
        fc = [t for t in (sc["targets"] if sc else []) if self.side_of(t["xy"]) == side]
        wc = [t for t in self.wrist_targets(o) if self.side_of(t["xy"]) == side]
        def pick(c):
            if last_xy is not None:
                c.sort(key=lambda t: np.linalg.norm(t["xy"] - last_xy))
            else:
                c.sort(key=lambda t: -t["n"])
            return c[0]
        nref = self.nref.get(side, 60)
        if fc:
            t = pick(list(fc))
            if t["n"] >= 0.6 * nref or not wc:
                return t["xy"].copy(), bool(t["red"]), "front"
        if wc:
            t = pick(list(wc))
            return t["xy"].copy(), bool(t["red"]), "wrist"
        return last_xy, False, None

    def avoid_waypoint(self, pos_xy, dest_xy, side):
        """If the straight path passes near the other target, return a detour waypoint."""
        other = self.targets.get("left" if side == "right" else "right")
        if other is None:
            return None
        if np.linalg.norm(pos_xy - other) < 0.07:
            return None  # leaving it
        seg = dest_xy - pos_xy
        L = np.linalg.norm(seg)
        if L < 1e-6:
            return None
        t = float(np.clip(np.dot(other - pos_xy, seg) / L ** 2, 0, 1))
        closest = pos_xy + t * seg
        if np.linalg.norm(closest - other) > 0.07 or t in (0.0, 1.0):
            return None
        nrm = np.array([-seg[1], seg[0]]) / L
        sgn = 1.0 if np.dot(closest - other, nrm) >= 0 else -1.0
        return other + sgn * nrm * 0.10

    def leg(self, side, name):
        R, log = self.R, self.log
        last_xy = self.targets.get(side)
        n_close = 0
        n_lost = 0
        jumps = 0
        src_count = {}
        for it in range(160):
            o = R.last
            if o.remaining is not None and o.remaining < 40:
                log("leg %s: step budget nearly exhausted" % name)
                return False
            xy, red, src = self.dest_target(o, side, last_xy)
            src_count[src] = src_count.get(src, 0) + 1
            if src is None:
                n_lost += 1
            else:
                n_lost = 0
            if xy is None:
                xy = np.array([-0.12, -0.2 if side == "right" else 0.2])
            if last_xy is not None and src is not None and np.linalg.norm(xy - last_xy) > 0.02:
                jumps += 1
                n_close = 0
            last_xy = xy
            d = xy - o.pos[:2]
            dist = float(np.linalg.norm(d))
            dz = SWING_Z - o.pos[2]
            if red and dist < 0.035:
                self.targets[side] = xy
                log("leg %s: REACHED target %s (red, %s) dist=%.3f it=%d jumps=%d steps=%d src=%s" % (
                    name, np.round(xy, 3), src, dist, it, jumps, R.steps, src_count))
                return True
            if n_lost >= 3 and float(np.linalg.norm(xy - o.pos[:2])) < 0.04:
                # destination hidden (likely behind the arm): back off toward the camera and up to reveal it
                log("leg %s: destination not visible (n_lost=%d) -> reveal move" % (name, n_lost))
                R.move_to([o.pos[0] + 0.06, o.pos[1], 0.13], +1, vmax=0.02, tol=0.01, rounds=3, label_="reveal")
                n_lost = 0
                continue
            if dist < 0.008 and abs(dz) < 0.01:
                n_close += 1
                R.hold(+1, 2)
                if n_close in (8, 16):
                    log("leg %s: at target %s but not red (n_close=%d src=%s)" % (name, np.round(xy, 3), n_close, src))
                if n_close >= 10 and n_close % 10 == 0:
                    # wiggle: small circle around the estimate, slightly lower
                    for ang in (0, 90, 180, 270):
                        a = math.radians(ang)
                        R.move_to([xy[0] + 0.012 * math.cos(a), xy[1] + 0.012 * math.sin(a), SWING_Z - 0.01], +1,
                                  vmax=0.01, tol=0.004, rounds=2, label_="wiggle")
                continue
            goal = xy
            wp = self.avoid_waypoint(o.pos[:2], xy, side) if dist > 0.12 else None
            if wp is not None:
                goal = wp
                d = goal - o.pos[:2]
                dist = float(np.linalg.norm(d))
            vmax = 0.02 if dist > 0.08 else 0.012
            n = int(np.clip(math.ceil(max(dist, abs(dz)) / vmax), 1, 4 if dist > 0.08 else 2))
            delta = np.array([d[0], d[1], dz])
            per = delta / n
            if np.linalg.norm(per) > vmax:
                per = per / np.linalg.norm(per) * vmax
            rot = R.rot_cmd(o, n)
            R.step([list(per / POS_SCALE) + rot + [R.g(+1)]] * n)
        log("leg %s: gave up after many iterations" % name)
        return False

    def swing(self):
        R, log = self.R, self.log
        a, b = ("right", "left") if self.first == "right" else ("left", "right")
        o = R.last
        R.move_to(list(o.pos[:2]) + [max(SWING_Z + 0.03, o.pos[2])], +1, vmax=0.02, tol=0.01, rounds=3, label_="pre-swing")
        for i in range(self.count):
            for side in (a, b):
                o = R.last
                if not self.is_held(o) and self.grasp_attempts < 5:
                    log("cube lost before leg %s%d (fingers %.4f) -> regrasp" % (side, i, o.fingers))
                    self.regrasp()
                ok = self.leg(side, "%s%d" % (side, i))
                if ok:
                    self.visits += 1
                log.image("front_leg_%s%d.png" % (side, i), R.last.rgb("front"))
        log("swing done: visits=%d steps=%d" % (self.visits, R.steps))

    def regrasp(self):
        R = self.R
        R.hold(-1, 6)
        R.move_to(list(R.last.pos[:2]) + [0.25], -1, vmax=0.03, tol=0.01, label_="regrasp-up")
        R.R_des = R_HOME.copy()
        R.move_to([-0.06, 0.0, 0.40], -1, vmax=0.04, tol=0.02, label_="regrasp-home")
        sc = self.scan(R.last)
        cubes = self.table_cubes(sc)
        if cubes:
            self.cube_xy = cubes[0]["xy"].copy()
            self.log("regrasp: cube at %s" % np.round(self.cube_xy, 3))
        self.grasp_with_retries()
        o = R.last
        R.move_to(list(o.pos[:2]) + [SWING_Z + 0.03], +1, vmax=0.02, tol=0.01, rounds=3, label_="post-regrasp")

    # ---------------- put down
    def put_down(self):
        """Release the cube where it is (over the last-reached target), like the easy-demo expert:
        no transit over the other target while holding the cube."""
        R, log = self.R, self.log
        o = R.last
        xy = o.pos[:2].copy()
        R.move_to([xy[0], xy[1], PLACE_Z], +1, vmax=0.01, tol=0.004, rounds=6, label_="put-lower")
        R.hold(-1, 8)
        o = R.last
        R.move_to([o.pos[0], o.pos[1], HOVER_Z], -1, vmax=0.02, tol=0.01, label_="put-up")
        log("put down at %s fingers=%.4f steps=%d" % (np.round(xy, 3), R.last.fingers, R.steps))
        log.image("front_put.png", R.last.rgb("front"))

    # ---------------- button
    def press_button(self):
        R, log = self.R, self.log
        sc = self.scan(R.last, need_cube=False)
        b = sc["button"]["xy"] if sc and sc["button"] is not None else self.button
        if b is None:
            log("no button found")
            return
        bx, by = map(float, b)
        R.R_des = R_HOME.copy()
        R.move_to([bx, by, HOVER_Z], -1, vmax=0.03, tol=0.005, label_="button-hover")
        R.hold(+1, 8)
        R.move_to([bx, by, 0.07], +1, vmax=0.02, tol=0.005, label_="button-pre")
        zs = []
        o = R.last
        for k in range(10):
            dz = 0.0 - o.pos[2]
            dxy = np.array([bx, by]) - o.pos[:2]
            row = [dxy[0] / 3 / POS_SCALE, dxy[1] / 3 / POS_SCALE, float(np.clip(dz / 3 / POS_SCALE, -0.2, 0.0)),
                   0, 0, 0, R.g(+1)]
            o = R.step([row] * 3)
            zs.append(round(float(o.pos[2]), 4))
            if len(zs) >= 3 and abs(zs[-1] - zs[-3]) < 0.0015:
                break
        log("press z trace %s" % zs)
        R.hold(+1, 3)
        R.move_to([bx, by, HOVER_Z], +1, vmax=0.02, tol=0.01, label_="button-up")
        log.image("front_final.png", R.last.rgb("front"))


def main(ctx):
    task = None
    try:
        task = Task(ctx)
        task.run()
    except EpisodeEnded as ex:
        if task:
            task.log("episode ended: %s; steps=%d" % (ex, task.R.steps))
    except Exception as ex:
        msg = "FATAL %r\n%s" % (ex, traceback.format_exc())
        if task:
            task.log(msg)
        else:
            print(msg)
    finally:
        try:
            if task:
                task.log("exit: steps=%d visits=%d" % (task.R.steps, task.visits))
        except Exception:
            pass
