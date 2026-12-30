"""BinFill controller v1 (written blind: the only episode is the rehearsal).

Pipeline / transition table
  INIT      observe, parse instruction -> SCAN            (fail: default spec)
  SCAN      front point map -> table, cubes, bin, button   (no bin: photo pose, wrist scans)
  PROBE     descend closed gripper onto free table -> fingertip offset (fail: offset 0)
  LOOP until every (colour, count) placed or attempts exhausted:
     SELECT  nearest needed cube outside bin, not blacklisted   (none: rescan photo pose / wrist survey)
     PICK    safe height -> hover -> wrist refine -> descend -> close -> lift   (fail: blacklist++, rescan)
     PLACE   carry over bin -> descend -> release -> rise        (dropped: rescan, maybe count if over bin)
     RESCAN  front
  PRESS     button candidates in order, closed gripper press, check task_complete / episode_ended
  END       return (episode ended or nothing left)
"""
import json
import math
import os
import re
import time
import traceback

import numpy as np

from mcpio import Reply, truncate
from robot import Robot, EpisodeOver, rotz, mat_to_rotvec
from camera import PointSource
import percept

VERSION = "binfill-v1"
OUT = "/workspace/output"
WALL_BUDGET_S = 3600      # episode wall limit is 4500 s incl. startup; leave room for the button press

NUMWORDS = {"a": 1, "an": 1, "one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10}
CUBE_WORDS = {"cube", "cubes", "block", "blocks"}
CHAIN_OK = {"and", "or", ",", "more", "small", "little", "big", "colored", "coloured"}

_logf = None
T0 = time.time()


def log(msg):
    global _logf
    line = f"[{time.time() - T0:7.1f}s] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _logf is None:
            os.makedirs(OUT, exist_ok=True)
            _logf = open(os.path.join(OUT, "controller_log.txt"), "a")
        _logf.write(line + "\n")
        _logf.flush()
    except Exception:
        pass


def save_json(name, obj):
    try:
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(obj, f, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o), indent=1)
    except Exception as e:
        log(f"save_json {name} failed {e}")


def save_img(name, arr):
    try:
        from PIL import Image
        Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(os.path.join(OUT, name))
    except Exception:
        pass


# ---------------------------------------------------------------- instruction
def norm_color(w):
    w = percept.COLOR_ALIASES.get(w, w)
    if w == "grey":
        w = "gray"
    return w if w in percept.COLOR_HUES else None


def parse_instruction(text):
    """-> (list of [colour or None, count or None], press_button)"""
    if not text:
        return [[None, 1]], True
    t = text.lower()
    toks = re.findall(r"[a-z]+|\d+|,", t)
    pairs = []
    pending = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        num = NUMWORDS.get(tok) if not tok.isdigit() else int(tok)
        if num is not None:
            col = None
            j = i + 1
            while j < len(toks) and j <= i + 3:
                c = norm_color(toks[j])
                if c is not None:
                    col = c
                    j += 1
                    continue
                if toks[j] in CUBE_WORDS or toks[j] in CHAIN_OK:
                    break
                if toks[j] in ("more", "small"):
                    j += 1
                    continue
                break
            if j < len(toks) and (toks[j] in CUBE_WORDS or toks[j] in CHAIN_OK or col is not None):
                if not (tok in ("a", "an") and col is None and (j >= len(toks) or toks[j] not in CUBE_WORDS)):
                    pending.append([col, num])
            i = j if j > i else i + 1
            if i < len(toks) and toks[i] in CUBE_WORDS:
                pairs.extend(pending)
                pending = []
                i += 1
            continue
        if tok in CUBE_WORDS:
            if pending:
                pairs.extend(pending)
                pending = []
            elif i > 0 and norm_color(toks[i - 1]) and not any(p[0] == norm_color(toks[i - 1]) for p in pairs):
                # "the red cubes" without a number
                pairs.append([norm_color(toks[i - 1]), None])
        elif tok not in CHAIN_OK and norm_color(tok) is None:
            pending = []
        i += 1
    # merge duplicates
    spec = {}
    for c, n in pairs:
        if c in spec and spec[c] is not None and n is not None:
            spec[c] = max(spec[c], n)
        else:
            spec[c] = n
    out = [[c, n] for c, n in spec.items()]
    if not out:
        nums = [NUMWORDS.get(x) if not x.isdigit() else int(x) for x in toks]
        nums = [n for n, x in zip(nums, toks) if n is not None and x not in ("a", "an")]
        cols = [norm_color(x) for x in toks if norm_color(x)]
        out = [[cols[0] if cols else None, nums[0] if nums else 1]]
    press = ("button" in t) or ("press" in t) or ("push" in t)
    return out, press


# ---------------------------------------------------------------- controller
class Controller:
    def __init__(self, ctx):
        self.ctx = ctx
        self.rb = Robot(ctx, log)
        self.ps = PointSource(ctx, log)
        self.table_z = None
        self.bin = None
        self.buttons = []
        self.cubes = []
        self.tip_off = 0.0
        self.R0 = None
        self.spec = [[None, 1]]
        self.press = True
        self.placed = {}
        self.blacklist = []   # list of [xy, fails]
        self.scan_id = 0
        self.cube_h = 0.04
        self.phase_t = {}
        self.probed = False
        self.btn_votes = []

    # ------------------------------------------------ perception
    def scan(self, cam="front", tag=""):
        rep = self.rb.observe()
        rgbs = rep.rgb_images()
        if cam not in rgbs:
            log(f"scan {cam}: no rgb (have {list(rgbs)})")
            return None
        rgb = rgbs[cam]
        sid = self.rb.step_id
        if sid is None:
            try:
                st = Reply(self.ctx.call("plus_status"))
                sid = st.step_id()
                if sid is None:
                    for k in ("step", "steps", "step_count", "elapsed_steps"):
                        v = st.find_key([k])
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            sid = int(v)
                            break
            except Exception as e:
                log(f"plus_status for step id failed {e}")
            if sid is None:
                sid = self.rb.steps
            log(f"step_id missing in observation; using {sid}")
        qt = self.ps.query_time or 0.3
        stride = 4 if qt < 0.6 else 8
        P, rgb_a, s, method = self.ps.pointmap(rep, cam, rgb, sid, stride_fallback=stride)
        ee = self.rb.pos if self.rb.state is not None else None
        ee_down = 0.12 if not self.probed else max(0.02, self.tip_off + 0.02)
        res = percept.analyze(P, rgb_a, ee_pos=ee, table_z=self.table_z, stride=s, ee_down=ee_down)
        self.scan_id += 1
        summ = percept.summarize(res)
        summ.update({"cam": cam, "method": method, "ee": None if ee is None else ee.tolist(), "tag": tag,
                     "step": self.rb.steps})
        save_json(f"scan_{self.scan_id:02d}_{cam}_{tag}.json", summ)
        if self.scan_id <= 24:
            save_img(f"scan_{self.scan_id:02d}_{cam}_{tag}.png", rgb)
        log(f"scan#{self.scan_id} {cam} {tag} method={method} table={summ.get('table_z')} "
            f"cubes={[(c['color'], c['xy'], c['h'], c['in_bin'], c['odd']) for c in summ['cubes']]} "
            f"bin={summ.get('bin')} buttons={summ['buttons'][:3]}")
        return res

    def absorb_scan(self, res, cam="front"):
        if res is None:
            return
        if res.get("table_z") is not None and self.table_z is None and cam == "front":
            self.table_z = res["table_z"]
        b = res.get("bin")
        if b is not None:
            if self.bin is None:
                self.bin = b
            else:
                d = float(np.linalg.norm(b["center"] - self.bin["center"]))
                big = np.prod(b["hi"] - b["lo"]) >= 0.6 * np.prod(self.bin["hi"] - self.bin["lo"])
                if d < 0.06 and big:
                    self.bin = b
        cubes = res.get("cubes", [])
        for q in cubes:
            q["in_bin"] = self.cube_in_bin(q)
        self.cubes = cubes
        if cubes:
            hs = [q["h"] for q in cubes if not q.get("odd")]
            if hs:
                self.cube_h = float(np.clip(np.median(hs), 0.015, 0.08))
        bts = [t for t in res.get("buttons", []) if not self.in_bin(t["xy"], margin=-0.01)]
        self.vote_buttons(bts)

    def vote_buttons(self, bts):
        """Accumulate button candidates over scans; order by votes (caps preferred)."""
        seen = set()
        for t in bts:
            m = None
            for i, v in enumerate(self.btn_votes):
                if np.linalg.norm(np.asarray(v["xy"]) - np.asarray(t["xy"])) < 0.03:
                    m = i
                    break
            if m is None:
                v = dict(t)
                v["votes"] = 0.0
                v["caps"] = 0
                self.btn_votes.append(v)
                m = len(self.btn_votes) - 1
            v = self.btn_votes[m]
            if m in seen:
                if t["kind"] == "cap" and v["kind"] != "cap":
                    v.update({k: t[k] for k in ("xy", "top", "kind", "dom", "n")})
                continue
            seen.add(m)
            v["votes"] += 1.0
            if t["kind"] == "cap":
                v["caps"] += 1
                v.update({k: t[k] for k in ("xy", "top", "kind", "dom", "n")})
            elif v["kind"] != "cap":
                v.update({k: t[k] for k in ("xy", "top", "kind", "dom", "n")})
        self.btn_votes = [v for v in self.btn_votes if not self.in_bin(v["xy"], margin=-0.01)]
        self.buttons = sorted(self.btn_votes, key=lambda v: -(v["votes"] + 1.5 * min(1, v["caps"]) + 1e-4 * v["n"]))

    def cube_in_bin(self, q):
        """Conservative: a cube inside the bin footprint grown by 1.5 cm, or elevated (resting on the
        bin floor / hidden behind its wall) within 4 cm of it, is treated as already in the bin."""
        if self.bin is None:
            return False
        if self.in_bin(q["xy"], margin=-0.015):
            return True
        if q.get("zlo", 0.0) > 0.008 and self.in_bin(q["xy"], margin=-0.04):
            return True
        return False

    def in_bin(self, xy, margin=0.003):
        if self.bin is None:
            return False
        return bool(np.all(np.asarray(xy) > self.bin["lo"] + margin) and np.all(np.asarray(xy) < self.bin["hi"] - margin))

    # ------------------------------------------------ geometry helpers
    def z_tip(self, h_tip):
        """EE z placing fingertips at table + h_tip."""
        return self.table_z + self.tip_off + h_tip

    def z_safe(self):
        bh = self.bin["h"] if self.bin is not None else 0.06
        return self.z_tip(max(0.15, bh + 0.10 + self.cube_h))

    def go_safe(self):
        zs = self.z_safe()
        p = self.rb.pos
        if p[2] < zs - 0.015:
            self.rb.move_to([p[0], p[1], zs], speed=0.5, label="up")

    def travel(self, xy, speed=0.6):
        self.go_safe()
        zs = max(self.z_safe(), self.rb.pos[2] - 0.01)
        return self.rb.move_to([xy[0], xy[1], zs], speed=speed, tol=0.01, label="travel")

    # ------------------------------------------------ phases
    def init(self):
        try:
            st = self.ctx.call("plus_status")
            txt = next((b.get("text", "") for b in st.get("content", []) if b.get("type") == "text"), "")
            log("plus_status: " + txt[:3000])
        except Exception as e:
            log(f"plus_status failed {e}")
        rep = self.rb.observe()
        save_json("first_observe_meta.json", truncate(rep.meta, 400, 40))
        log("observe meta: " + json.dumps(truncate(rep.meta, 200, 12), default=str)[:3000])
        log(f"images: {[(None if im['arr'] is None else (im['arr'].shape, str(im['arr'].dtype)), im['mime'], im['extra']) for im in rep.images]}")
        log(f"labels: {rep.camera_names_hint()}  texts: {[t[:200] for t in rep.texts]}")
        for cam, a in rep.rgb_images().items():
            save_img(f"init_{cam}.png", a)
        instr = rep.instruction()
        log(f"instruction: {instr!r}")
        self.spec, self.press = parse_instruction(instr)
        log(f"spec={self.spec} press={self.press}")
        if self.rb.state is None:
            raise RuntimeError("no robot state in observation")
        log(f"state0={np.round(self.rb.state, 4).tolist()} remaining={self.rb.remaining} step_id={self.rb.step_id}")
        self.R0 = self.rb.R
        self.rb.R_hold = self.R0.copy()
        log(f"tool axes: x={np.round(self.R0[:, 0], 3).tolist()} y={np.round(self.R0[:, 1], 3).tolist()} z={np.round(self.R0[:, 2], 3).tolist()}")
        try:
            frames = "/workspace/runtime/autonomous_controller/runs"
            if os.path.isdir(frames):
                log(f"runs dir: {os.listdir(frames)[:5]}")
        except Exception:
            pass

    def first_scan(self):
        res = self.scan("front", "init")
        self.absorb_scan(res)
        if self.table_z is None or self.bin is None or not self.cubes:
            # move arm up/back and rescan
            self.photo_pose()
            res = self.scan("front", "photo")
            self.absorb_scan(res)
        if self.table_z is None:
            # use wrist looking down
            res = self.scan("wrist", "init")
            if res and res.get("table_z") is not None:
                self.table_z = res["table_z"]
                self.absorb_scan(res, cam="wrist")
        if self.table_z is None:
            self.table_z = 0.0
            log("table_z unknown, assume 0")

    def calib_frame(self):
        """If the wrist camera centre is far from the reported EE position, the state is not in the
        world frame: find the EE xy in world as the centre of the circle the camera traces when the
        hand yaws about the EE."""
        res = self.scan("wrist", "calib")
        c0 = self.ps.centers.get("wrist")
        if c0 is None:
            log("calib: no wrist camera centre (no depth fit); assume state frame == world")
            return
        ee = self.rb.state[0:3]
        d = float(np.linalg.norm(c0 - ee))
        log(f"calib: wrist cam centre {np.round(c0, 3).tolist()} ee(state) {np.round(ee, 3).tolist()} dist={d:.3f}")
        if d < 0.25:
            return
        pts = [c0[:2]]
        for th in (0.5, -0.5):
            self.rb.R_hold = self.R0.copy()
            self.rb.move_to(self.rb.pos, speed=0.3, tol=0.01, max_iter=8, rot_tol=0.04)
            self.rb.R_hold = rotz(th) @ self.R0
            self.rb.move_to(self.rb.pos, speed=0.3, tol=0.01, max_iter=8, rot_tol=0.04)
            self.ps.centers.pop("wrist", None)
            self.scan("wrist", f"calib{th:+.1f}")
            c = self.ps.centers.get("wrist")
            if c is None:
                break
            pts.append(c[:2])
        self.rb.R_hold = self.R0.copy()
        self.rb.move_to(self.rb.pos, speed=0.3, tol=0.01, max_iter=8)
        if len(pts) < 3:
            log("calib: failed to get 3 centres")
            return
        (ax, ay), (bx, by), (cx, cy) = pts
        dd = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(dd) < 1e-9:
            log("calib: degenerate")
            return
        ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / dd
        uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / dd
        rad = float(np.hypot(ax - ux, ay - uy))
        st = self.rb.state[0:2]
        off = np.array([ux - st[0], uy - st[1], 0.0])
        log(f"calib: circle centre ({ux:.3f},{uy:.3f}) radius {rad:.3f} -> state->world offset {np.round(off, 3).tolist()}")
        if rad < 0.2 and np.linalg.norm(off) < 1.5:
            self.rb.offset = off

    def photo_pose(self):
        p = self.rb.pos
        tz = self.table_z if self.table_z is not None else 0.0
        target = np.array([p[0] - 0.10, p[1], tz + 0.42])
        target[0] = max(target[0], -0.40)
        self.rb.grip_cmd = -1.0
        r = self.rb.move_to(target, speed=0.6, tol=0.015, max_iter=15, label="photo")
        log(f"photo pose {np.round(target, 3).tolist()} -> {r} pos={np.round(self.rb.pos, 3).tolist()}")

    def probe_table(self):
        """Measure fingertip offset by touching free table with closed gripper."""
        p = self.rb.pos
        objs = [q["xy"] for q in self.cubes] + [t["xy"] for t in self.buttons]
        cands = [p[:2]]
        for dx, dy in ((0.0, 0.12), (0.0, -0.12), (-0.08, 0.0), (0.08, 0.0), (0.0, 0.2), (0.0, -0.2)):
            cands.append(p[:2] + np.array([dx, dy]))
        spot = None
        for c in cands:
            ok = all(np.linalg.norm(np.asarray(o) - c) > 0.09 for o in objs)
            if self.bin is not None:
                lo, hi = self.bin["lo"] - 0.06, self.bin["hi"] + 0.06
                if np.all(c > lo) and np.all(c < hi):
                    ok = False
            if ok:
                spot = c
                break
        if spot is None:
            log("probe: no free spot, tip_off=0")
            return
        self.rb.gripper(True, n=6)
        tz = self.table_z
        self.rb.move_to([spot[0], spot[1], tz + 0.14], speed=0.5, tol=0.01, max_iter=20)
        self.rb.move_to([spot[0], spot[1], tz + 0.05], speed=0.4, tol=0.01, max_iter=20)
        r = self.rb.move_to([spot[0], spot[1], tz - 0.04], speed=0.15, tol=0.004, max_iter=30, chunk=2)
        zc = float(self.rb.pos[2])
        log(f"probe at {np.round(spot, 3).tolist()}: {r} contact z={zc:.4f} table={tz:.4f}")
        if r["stalled"] and -0.02 < zc - tz < 0.14:
            self.tip_off = float(zc - tz)
        else:
            self.tip_off = 0.0
            log("probe: no stall within range; tip_off=0")
        log(f"tip_off={self.tip_off:.4f}")
        self.probed = True
        self.rb.move_to([spot[0], spot[1], self.z_tip(0.12)], speed=0.5, tol=0.01, max_iter=20)
        self.rb.gripper(False, n=6)
        self.grip_open = self.rb.grip_sum
        log(f"grip open sum={self.grip_open:.4f}")

    def needed(self):
        out = []
        for c, n in self.spec:
            k = self.placed.get(c, 0)
            if n is None:
                avail = [q for q in self.cubes if (c is None or q["color"] == c) and not q["in_bin"]]
                if avail:
                    out.append(c)
            elif k < n:
                out.append(c)
        return out

    def blacklisted(self, xy):
        for b in self.blacklist:
            if np.linalg.norm(np.asarray(b[0]) - xy) < 0.03 and b[1] >= 3:
                return True
        return False

    def fails_at(self, xy):
        for b in self.blacklist:
            if np.linalg.norm(np.asarray(b[0]) - xy) < 0.03:
                return b[1]
        return 0

    def add_fail(self, xy):
        for b in self.blacklist:
            if np.linalg.norm(np.asarray(b[0]) - xy) < 0.03:
                b[1] += 1
                b[0] = list(xy)
                return
        self.blacklist.append([list(xy), 1])

    def select(self, colors):
        p = self.rb.pos[:2]
        cands = []
        for q in self.cubes:
            if q["in_bin"] or self.blacklisted(q["xy"]):
                continue
            if None in colors or q["color"] in colors:
                pen = 0.3 if q.get("odd") else 0.0
                pen += 0.1 * self.fails_at(q["xy"])
                cands.append((float(np.linalg.norm(q["xy"] - p)) + pen, q))
        if not cands:
            return None
        if None in colors and len(colors) == 1:
            # generic "cubes": prefer the most common colour
            pass
        cands.sort(key=lambda t: t[0])
        return cands[0][1]

    def yaw_target(self, cube_yaw):
        """Rotation hold for grasping a cube with yaw cube_yaw (mod 90deg), nearest the initial yaw."""
        if cube_yaw is None:
            return self.R0.copy()
        gx = self.R0[:, 0]
        gyaw = math.atan2(gx[1], gx[0])
        d = (cube_yaw - gyaw) % (math.pi / 2)
        if d > math.pi / 4:
            d -= math.pi / 2
        if getattr(self, "alt", False):
            d = d - math.pi / 2 if d >= 0 else d + math.pi / 2
        if abs(d) < math.radians(6):
            return self.R0.copy()
        return rotz(d) @ self.R0

    def refine_wrist(self, q):
        if time.time() - T0 > 0.6 * WALL_BUDGET_S:
            return None
        try:
            res = self.scan("wrist", "refine")
            if res is None:
                return None
            best = None
            for c in res.get("cubes", []):
                if c["color"] != q["color"]:
                    continue
                d = float(np.linalg.norm(c["xy"] - q["xy"]))
                if d < 0.035 and (best is None or d < best[0]):
                    best = (d, c)
            if best is None:
                log("refine: no match")
                return None
            c = best[1]
            dims = c.get("dims")
            hs = self.cube_h
            if dims is None or min(dims) < 0.6 * hs or max(dims) > 1.6 * hs or abs(c["h"] - q["h"]) > 0.012:
                log(f"refine: rejected (dims={None if dims is None else np.round(dims, 3).tolist()} h={c['h']:.3f} vs {q['h']:.3f})")
                return None
            log(f"refine: shift {np.round(c['xy'] - q['xy'], 4).tolist()} yaw={None if c['yaw'] is None else round(math.degrees(c['yaw']), 1)} h={c['h']:.3f}")
            return c
        except EpisodeOver:
            raise
        except Exception as e:
            log(f"refine error {e}")
            return None

    def pick(self, q):
        xy = np.asarray(q["xy"], dtype=np.float64)
        h = q["h"] if not q.get("odd") else self.cube_h
        h = float(np.clip(h, 0.015, 0.08))
        self.alt = self.fails_at(xy) % 2 == 1   # retry: grasp the other pair of faces
        self.rb.R_hold = self.yaw_target(q.get("yaw"))
        self.rb.grip_cmd = -1.0
        self.travel(xy)
        hover_z = self.z_tip(h + 0.09)
        self.rb.move_to([xy[0], xy[1], hover_z], speed=0.5, tol=0.008)
        if self.rb.grip_sum < 0.8 * self.grip_open:
            self.rb.gripper(False, n=5)
        c = self.refine_wrist(q)
        if c is not None:
            xy = np.asarray(c["xy"], dtype=np.float64)
            if c.get("yaw") is not None:
                self.rb.R_hold = self.yaw_target(c["yaw"])
            self.rb.move_to([xy[0], xy[1], hover_z], speed=0.3, tol=0.005)
        zg = self.z_tip(max(0.008, 0.5 * h - 0.012))
        self.rb.move_to([xy[0], xy[1], self.z_tip(h + 0.02)], speed=0.4, tol=0.006)
        r = self.rb.move_to([xy[0], xy[1], zg], speed=0.2, tol=0.005, max_iter=25, chunk=3)
        zr = float(self.rb.pos[2])
        log(f"descend -> {r} z={zr:.4f} target={zg:.4f}")
        if zr > zg + 0.6 * h + 0.005:
            log("descend blocked (landed on something)")
            self.rb.move_to([xy[0], xy[1], hover_z], speed=0.4, tol=0.01)
            return {"ok": False, "why": "blocked", "xy": xy}
        g = self.rb.gripper(True, n=8)
        log(f"closed: grip_sum={g:.4f} open={self.grip_open:.4f}")
        if g < 0.12 * self.grip_open:
            self.rb.gripper(False, n=6)
            self.rb.move_to([xy[0], xy[1], hover_z], speed=0.4, tol=0.01)
            return {"ok": False, "why": "miss", "xy": xy}
        self.rb.move_to([xy[0], xy[1], self.z_safe()], speed=0.35, tol=0.01)
        g2 = self.rb.grip_sum
        if g2 < 0.12 * self.grip_open:
            log(f"lost after lift grip={g2:.4f}")
            self.rb.gripper(False, n=5)
            return {"ok": False, "why": "slip", "xy": xy}
        return {"ok": True, "xy": xy, "h": h}

    def place(self, h):
        b = self.bin
        ctr = np.asarray(b["center"], dtype=np.float64)
        p = self.rb.pos
        # carry in two legs checking the grasp
        mid = 0.5 * (p[:2] + ctr)
        zs = max(self.z_safe(), p[2] - 0.01)
        self.rb.move_to([mid[0], mid[1], zs], speed=0.5, tol=0.015, max_iter=15)
        if self.rb.grip_sum < 0.12 * self.grip_open:
            return {"ok": False, "why": "drop_carry", "over_bin": self.in_bin(self.rb.pos[:2], margin=0.0)}
        self.rb.move_to([ctr[0], ctr[1], zs], speed=0.5, tol=0.01)
        if self.rb.grip_sum < 0.12 * self.grip_open:
            return {"ok": False, "why": "drop_carry2", "over_bin": True}
        zrel = max(b["top"] + 0.035 + self.tip_off, self.z_tip(h + 0.02))
        zrel = min(zrel, zs)
        self.rb.move_to([ctr[0], ctr[1], zrel], speed=0.35, tol=0.01, max_iter=20)
        held = self.rb.grip_sum >= 0.12 * self.grip_open
        self.released = held   # from here on an error still means the cube went into the bin
        self.rb.gripper(False, n=8)
        self.rb.hold(4)
        self.rb.move_to([ctr[0], ctr[1], zs], speed=0.5, tol=0.015, max_iter=15)
        return {"ok": held, "why": "" if held else "drop_before_release", "over_bin": True}

    def survey(self, for_button=False):
        """Search with photo pose and wrist views when front scan lacks targets."""
        self.go_safe()
        self.photo_pose()
        res = self.scan("front", "survey")
        self.absorb_scan(res)
        if for_button:
            if self.buttons:
                return True
        elif self.needed() and self.select(self.needed()) is not None and self.bin is not None:
            return True
        tz = self.table_z
        base = self.rb.pos
        spots = [(0.0, 0.0), (0.12, 0.15), (0.12, -0.15), (-0.05, 0.25), (-0.05, -0.25)]
        ref = np.array([0.0, 0.0]) if self.bin is None else np.asarray(self.bin["center"])
        for dx, dy in spots:
            xy = np.array([base[0] + 0.15 + dx, dy])
            self.rb.move_to([xy[0], xy[1], tz + 0.45], speed=0.6, tol=0.02, max_iter=15)
            res = self.scan("wrist", "survey")
            if res is None:
                continue
            b = res.get("bin")
            if self.bin is None and b is not None:
                self.bin = b
            if res.get("cubes") and not for_button:
                for q in res["cubes"]:
                    q["in_bin"] = self.cube_in_bin(q)
                if any((not q["in_bin"]) and (None in self.needed() or q["color"] in self.needed()) for q in res["cubes"]):
                    self.cubes = res["cubes"]
                    if res.get("buttons") and not self.buttons:
                        self.vote_buttons([t for t in res["buttons"] if not self.in_bin(t["xy"], margin=-0.01)])
                    return True
            if res.get("buttons") and not self.buttons:
                self.vote_buttons([t for t in res["buttons"] if not self.in_bin(t["xy"], margin=-0.01)])
                if for_button and self.buttons:
                    return True
        return False

    def press_button(self):
        if not self.buttons:
            log("no button known; surveying")
            try:
                self.survey(for_button=True)
            except EpisodeOver:
                raise
            except Exception as e:
                log(f"survey error {e}")
        cands = list(self.buttons)[:3]
        log(f"button candidates: {[(np.round(t['xy'], 3).tolist(), round(t['top'], 3), t['kind'], t['dom'], t['n'], t.get('votes')) for t in cands]}")
        self.rb.R_hold = self.R0.copy()
        for t in cands:
            xy = np.asarray(t["xy"], dtype=np.float64)
            self.rb.grip_cmd = 1.0
            self.travel(xy)
            self.rb.gripper(True, n=5)
            above = t["top"] + self.tip_off + 0.06
            self.rb.move_to([xy[0], xy[1], above], speed=0.4, tol=0.008)
            low = t["top"] + self.tip_off - 0.025
            r = self.rb.move_to([xy[0], xy[1], low], speed=0.15, tol=0.004, max_iter=25, chunk=2)
            zmin = float(self.rb.pos[2])
            self.rb.hold(4)
            log(f"press -> {r} zmin={zmin:.4f} top={t['top']:.4f} complete={self.rb.complete} ended={self.rb.ended}")
            self.rb.move_to([xy[0], xy[1], above], speed=0.4, tol=0.01, max_iter=12)
            self.rb.hold(3)
            if self.rb.complete or self.rb.ended:
                return True
        return False

    def safe(self, fn, *a):
        try:
            return fn(*a)
        except EpisodeOver:
            raise
        except Exception as e:
            log(f"{getattr(fn, '__name__', fn)} error {e}\n{traceback.format_exc()}")
            try:
                self.rb.observe()
            except EpisodeOver:
                raise
            except Exception:
                pass
            return None

    # ------------------------------------------------ main pipeline
    def run(self):
        for k in range(3):
            try:
                self.init()
                break
            except EpisodeOver:
                raise
            except Exception as e:
                log(f"init error {e}\n{traceback.format_exc()}")
                if k == 2:
                    raise
                time.sleep(1.0)
        for k in range(3):
            try:
                self.first_scan()
                break
            except EpisodeOver:
                raise
            except Exception as e:
                log(f"first_scan error {e}\n{traceback.format_exc()}")
        if self.table_z is None:
            self.table_z = 0.0
        self.safe(self.rb.calib_rotation)
        self.safe(self.calib_frame)
        self.rb.R_hold = self.R0.copy()
        self.grip_open = max(self.rb.grip_sum, 1e-3)
        for ptry in range(2):
            try:
                self.probe_table()
                break
            except EpisodeOver:
                raise
            except Exception as e:
                log(f"probe error {e}\n{traceback.format_exc()}")
                self.tip_off = 0.0
                try:
                    self.rb.observe()
                    self.rb.grip_cmd = -1.0
                    p = self.rb.pos
                    self.rb.move_to([p[0], p[1], self.z_tip(0.15)], speed=0.5, tol=0.015, max_iter=10)
                except EpisodeOver:
                    raise
                except Exception:
                    pass
        if self.grip_open < 1e-3:
            self.grip_open = 0.08
        # resolve "all of colour" specs
        attempts = 0
        survey_done = 0
        while attempts < 14:
            need = self.needed()
            log(f"placed={self.placed} need={need} remaining_steps={self.rb.remaining}")
            if not need:
                break
            if time.time() - T0 > WALL_BUDGET_S:
                log("wall budget used -> button")
                break
            if self.rb.remaining is not None and self.rb.remaining < 70:
                log("low on steps -> button")
                break
            if self.bin is None:
                if survey_done >= 2:
                    log("no bin found")
                    break
                survey_done += 1
                self.safe(self.survey)
                continue
            q = self.select(need)
            if q is None:
                if survey_done >= 2:
                    log("no candidate cubes left")
                    break
                survey_done += 1
                self.safe(self.survey)
                continue
            attempts += 1
            log(f"attempt {attempts}: cube {q['color']} at {np.round(q['xy'], 3).tolist()} h={q['h']:.3f} yaw={q.get('yaw')}")
            try:
                r = self.pick(q)
            except EpisodeOver:
                raise
            except Exception as e:
                log(f"pick error {e}\n{traceback.format_exc()}")
                r = {"ok": False, "why": "error", "xy": q["xy"]}
            log(f"pick -> {r.get('ok')} {r.get('why', '')}")
            if r["ok"]:
                self.released = False
                for ptry in range(3):
                    try:
                        pr = self.place(r["h"])
                    except EpisodeOver:
                        raise
                    except Exception as e:
                        log(f"place error {e}\n{traceback.format_exc()}")
                        pr = {"ok": False, "why": "error", "over_bin": False}
                    log(f"place -> {pr}")
                    if pr.get("why") != "error":
                        break
                    if self.released:
                        pr = {"ok": True, "why": "error_after_release", "over_bin": True}
                        log("error after release: counting as placed")
                        try:
                            self.rb.observe()
                            self.rb.grip_cmd = -1.0
                        except EpisodeOver:
                            raise
                        except Exception:
                            pass
                        break
                    try:
                        self.rb.observe()
                        holding = self.rb.grip_sum >= 0.12 * self.grip_open and self.rb.grip_cmd > 0
                    except EpisodeOver:
                        raise
                    except Exception:
                        holding = False
                    if not holding:
                        break
                    log("still holding after place error; retrying place")
                if pr["ok"] or (pr.get("why") in ("drop_carry2", "drop_before_release")) or pr.get("over_bin"):
                    key = q["color"] if any(c == q["color"] for c, _ in self.spec) else None
                    if key is None and not any(c is None for c, _ in self.spec):
                        key = q["color"]
                    self.placed[key] = self.placed.get(key, 0) + 1
                else:
                    self.add_fail(q["xy"])
            elif r.get("why") != "error":
                self.add_fail(q["xy"])
            self.rb.R_hold = self.R0.copy()
            try:
                self.go_safe()
                res = self.scan("front", f"after{attempts}")
                self.absorb_scan(res)
            except EpisodeOver:
                raise
            except Exception as e:
                log(f"rescan error {e}")
        log(f"placement done placed={self.placed}")
        if self.press:
            for k in range(3):
                try:
                    if self.press_button():
                        break
                    if k >= 1:
                        break
                except EpisodeOver:
                    raise
                except Exception as e:
                    log(f"press error {e}\n{traceback.format_exc()}")
                    try:
                        self.rb.observe()
                    except EpisodeOver:
                        raise
                    except Exception:
                        pass
        log(f"END complete={self.rb.complete} ended={self.rb.ended} steps={self.rb.steps} remaining={self.rb.remaining}")


def main(ctx):
    log(f"{VERSION} start")
    c = Controller(ctx)
    try:
        c.run()
    except EpisodeOver:
        log(f"episode ended; complete={c.rb.complete}")
    except Exception as e:
        log(f"FATAL {e}\n{traceback.format_exc()}")
        # last resort: try to press the button if we placed everything
        try:
            if c.press and not c.needed() and c.table_z is not None:
                c.press_button()
        except Exception as e2:
            log(f"fallback press failed {e2}")
    log(f"{VERSION} done; steps={c.rb.steps} wall={time.time() - T0:.1f}s")
