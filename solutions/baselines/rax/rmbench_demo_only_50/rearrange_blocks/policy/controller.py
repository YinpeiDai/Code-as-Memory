"""rearrange_blocks controller.

Plan (from 50 expert demos): right arm moves the block between the mats onto the
empty mat, returns home; left arm presses the button with a closed gripper and
returns home; right arm moves the block that started on a mat to the original
position of the between-mats block. Every target is re-measured from the head
camera (colour blobs + depth back-projection via rmbench_pixel_to_position).
"""
import json
import math
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import perception as P  # noqa: E402
from robot import Robot, log, red_blue_score, walk, _num_list, _is_num  # noqa: E402

Q_GRASP = (0.5013, -0.4979, 0.5006, 0.5002)     # right-arm top-down grasp (demo)
Q_PRESS = (0.7066, -0.0012, 0.7076, -0.0016)    # left-arm top-down press (demo)
Q_HOME = {"left": (0.700, 0.0, 0.0, 0.714), "right": (0.704, 0.0, 0.0, 0.711)}

# demo-calibrated offsets between perceived object xy and the expert's EE xy
BIAS_BLOCK = np.array([0.005, 0.0017])
BIAS_MAT = np.array([0.0044, 0.0007])
BIAS_BUTTON = np.array([0.0011, 0.0018])

GRASP_ABOVE_TOP = 0.1205     # EE z - block top z at grasp
Z_GRASP_NOM = 0.902
Z_PREGRASP = 0.985
Z_LIFT = 1.005
Z_TRANSIT = 1.02
Z_RELEASE = 0.933
Z_PREPRESS = 0.963
Z_PRESS = 0.920

SLOT_PRIOR_X = (0.02, 0.14, 0.26)


class Vision:
    def __init__(self, robot):
        self.r = robot
        self.head_idx = None
        self.button_xy = None

    def head_image(self, obs):
        ims = obs.images
        for i, im in enumerate(ims):
            lab = (im["label"] or "")
            if lab.startswith("head") and "depth" not in lab and im["rgb"] is not None:
                self.head_idx = i
                return im["rgb"]
        if self.head_idx is None:
            scores = [red_blue_score(im["rgb"]) if (im["rgb"] is not None and im["rgb"].ndim == 3) else -1 for im in ims]
            log("image red/blue scores:", scores)
            if scores and max(scores) > 50:
                self.head_idx = int(np.argmax(scores))
            else:
                # maybe images are saved files referenced in the metadata
                return self._head_from_files(obs)
        if self.head_idx is not None and self.head_idx < len(ims):
            return ims[self.head_idx]["rgb"]
        return self._head_from_files(obs)

    def _head_from_files(self, obs):
        # base64 image strings embedded in the JSON metadata
        try:
            from robot import decode_image
            best = None
            for path, v in walk(obs.meta):
                if isinstance(v, str) and len(v) > 2000:
                    p = "/".join(path).lower()
                    if "depth" in p:
                        continue
                    try:
                        rgb, mode = decode_image(v.split(",")[-1])
                    except Exception:
                        continue
                    if rgb is None:
                        continue
                    sc = red_blue_score(rgb) + (100000 if "head" in p else 0)
                    if best is None or sc > best[0]:
                        best = (sc, rgb, p)
            if best is not None:
                log("head image from embedded base64 at", best[2])
                return best[1]
        except Exception as e:
            log("embedded image search failed", repr(e))
        try:
            from PIL import Image
            for path, v in walk(obs.meta):
                if isinstance(v, str) and v.lower().endswith((".png", ".jpg")) and "head" in v.lower() and "depth" not in v.lower():
                    for base in ("", "/workspace/"):
                        fp = base + v
                        if os.path.exists(fp):
                            log("head image from file", fp)
                            return np.asarray(Image.open(fp).convert("RGB"))
        except Exception as e:
            log("head-from-file failed", repr(e))
        return None

    def backproject(self, step_id, pixels, camera="head"):
        out = []
        for i in range(0, len(pixels), 32):
            chunk = pixels[i:i + 32]
            sel = [{"camera": camera, "u": float(u), "v": float(v)} for (u, v) in chunk]
            kw = dict(selections=sel, depth_window_radius=1)
            if step_id is not None:
                kw["observation_step_id"] = int(step_id)
            try:
                res = self.r.call("rmbench_pixel_to_position", **kw)
            except Exception as e:
                msg = str(e)
                log("pixel_to_position error:", msg[:500])
                # try to recover a step id from the error text
                sid = None
                import re
                m = re.search(r"step[_ ]?id[^0-9]*(\d+)", msg)
                if m:
                    sid = int(m.group(1))
                if sid is not None and sid != step_id:
                    kw["observation_step_id"] = sid
                    step_id = sid
                    res = self.r.call("rmbench_pixel_to_position", **kw)
                else:
                    raise
            pts = parse_points(res, len(chunk))
            out.extend(pts)
        return out

    def scan(self, obs=None):
        obs = obs or self.r.observe()
        rgb = self.head_image(obs)
        sid = self.r.step_id(obs)
        if rgb is None:
            log("no head rgb; depth-only scan")
            return self.depth_scan(sid)
        objs = P.detect(rgb, lambda px: self.backproject(sid, px), log=log)
        return objs

    def depth_scan(self, sid):
        px = [(u, v) for v in range(118, 200, 3) for u in range(30, 312, 4)]
        pts = self.backproject(sid, px)
        P3 = np.array([p for p in pts if p is not None])
        if len(P3) == 0:
            return []
        hi = P3[(P3[:, 2] > P.TABLE_Z + 0.015) & (P3[:, 2] < P.TABLE_Z + 0.09) & (P3[:, 1] > -0.3) & (P3[:, 1] < 0.05)]
        clusters = []
        for p in hi:
            for c in clusters:
                if np.linalg.norm(c["pts"][0][:2] - p[:2]) < 0.035:
                    c["pts"].append(p)
                    break
            else:
                clusters.append({"pts": [p]})
        objs = []
        for c in clusters:
            A = np.array(c["pts"])
            if len(A) < 3:
                continue
            zmax = np.percentile(A[:, 2], 90)
            top = A[A[:, 2] > zmax - 0.008]
            xy = top[:, :2].mean(0)
            objs.append(dict(kind="red", npx=len(A), uv=(0, 0), zmax=float(zmax), top_xy=xy, bbox_xy=xy, mean_xy=xy))
        log("depth-only objects:", [(o["top_xy"].round(3).tolist(), round(o["zmax"], 3)) for o in objs])
        return objs

    def red_objects(self, objs):
        """Block candidates (exclude the button)."""
        out = []
        for o in objs:
            if o["kind"] != "red" or o["zmax"] < P.TABLE_Z + 0.015:
                continue
            if self.button_xy is not None and np.linalg.norm(o["top_xy"] - self.button_xy) < 0.045:
                continue
            out.append(o)
        return out


def parse_points(res, n):
    content = res.get("content", []) if isinstance(res, dict) else []
    meta = None
    for blk in content:
        if blk.get("type") == "text":
            try:
                meta = json.loads(blk["text"])
                break
            except Exception:
                pass
    if meta is None:
        meta = res.get("structuredContent") if isinstance(res, dict) else None
    if not hasattr(parse_points, "logged"):
        parse_points.logged = True
        log("pixel_to_position reply:", json.dumps(meta)[:1500])

    def to_pt(e):
        if e is None:
            return None
        if _num_list(e, 3):
            return np.array(e, float)
        if isinstance(e, dict):
            if e.get("valid") is False:
                return None
            for k in ("position", "world", "point", "xyz", "world_position", "position_m", "world_point", "p"):
                if _num_list(e.get(k), 3):
                    return np.array(e[k], float)
            if all(_is_num(e.get(k)) for k in ("x", "y", "z")):
                return np.array([e["x"], e["y"], e["z"]], float)
            for kk, vv in e.items():
                if _num_list(vv, 3) and "pix" not in kk.lower() and "uv" not in kk.lower() and "cam" not in kk.lower():
                    return np.array(vv, float)
                if isinstance(vv, dict):
                    p = to_pt(vv)
                    if p is not None:
                        return p
        return None

    best = None
    for path, v in walk(meta):
        if isinstance(v, list) and len(v) == n and n > 0:
            pts = [to_pt(e) for e in v]
            good = sum(p is not None for p in pts)
            if good > 0 and (best is None or good > best[0]):
                best = (good, pts)
    if best is None and n == 1:
        for path, v in walk(meta):
            if isinstance(v, dict):
                p = to_pt(v)
                if p is not None:
                    return [p]
    if best is None:
        log("could not parse points:", json.dumps(meta)[:800])
        return [None] * n
    pts = best[1]
    # sanity: drop absurd points
    return [p if (p is not None and np.all(np.isfinite(p)) and np.abs(p).max() < 5) else None for p in pts]


# --------------------------------------------------------------------- task
class Task:
    def __init__(self, ctx):
        self.r = Robot(ctx)
        self.v = Vision(self.r)
        self.scene = None

    def T(self, arm, xyz, q):
        return self.r.demo_to_live(arm, np.asarray(xyz, float), q)

    def go(self, arm, xyz, q, **kw):
        return self.r.move({arm: self.T(arm, xyz, q)}, **kw)

    def perceive_initial(self):
        objs = self.v.scan()
        res = P.interpret(objs, log=log)
        sc = {}
        btn = res.get("button")
        if btn is not None:
            self.v.button_xy = np.asarray(btn)
        sc["button"] = None if btn is None else np.asarray(btn) + BIAS_BUTTON
        if "center_block" not in res:
            raise RuntimeError("blocks not found")
        sc["center"] = np.asarray(res["center_block"]) + BIAS_BLOCK
        sc["center_top"] = res.get("center_z", 0.781)
        sc["matblock"] = np.asarray(res["mat_block"]) + BIAS_BLOCK
        sc["matblock_top"] = res.get("mat_block_z", 0.783)
        sc["empty"] = np.asarray(res["empty_mat"]) + (BIAS_MAT if not res.get("empty_mat_from_mirror") else BIAS_BLOCK)
        # sanity checks against the demo layout prior
        if abs(sc["center"][1] - sc["matblock"][1]) > 0.04:
            log("WARNING: blocks not in a row", sc)
        if abs(sc["empty"][1] - sc["center"][1]) > 0.04 or abs(abs(sc["empty"][0] - sc["center"][0]) - 0.12) > 0.04:
            mirror = 2 * sc["center"] - sc["matblock"]
            log("WARNING: empty mat estimate inconsistent", sc["empty"], "-> mirror", mirror)
            sc["empty"] = mirror
        self.scene = sc
        log("scene:", {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in sc.items()})
        return sc

    def find_blocks(self):
        objs = self.v.scan()
        blocks = self.v.red_objects(objs)
        log("blocks now:", [(b["top_xy"].round(3).tolist(), round(b["zmax"], 3)) for b in blocks])
        return blocks

    def block_near(self, blocks, xy, rad=0.03):
        best = None
        for b in blocks:
            d = np.linalg.norm(b["top_xy"] + BIAS_BLOCK - xy)
            if d < rad and (best is None or d < best[0]):
                best = (d, b)
        return None if best is None else best[1]

    def park_right(self, **kw):
        p, _ = self.r.home["right"]
        st = self.r.fresh_state()
        cur = st["right"][0]
        if cur[2] < Z_LIFT - 0.01:
            self.r.move({"right": (np.array([cur[0], cur[1], Z_LIFT]), st["right"][1])}, vmax=0.4, tol=0.01, rtol=0.2, label="R up")
        self.r.move({"right": self.r.home["right"]}, vmax=0.6, wmax=0.5, tol=0.01, rtol=0.06, label="R home")

    def park_left(self):
        st = self.r.fresh_state()
        cur = st["left"][0]
        if cur[2] < Z_PREPRESS - 0.01:
            self.r.move({"left": (np.array([cur[0], cur[1], Z_PREPRESS + 0.02]), st["left"][1])}, vmax=0.4, tol=0.01, rtol=0.2, label="L up")
        self.r.move({"left": self.r.home["left"]}, vmax=0.6, wmax=0.5, tol=0.01, rtol=0.06, label="L home")

    def pick_place(self, src_xy, src_top, dst_xy, name):
        """Right arm: pick block at src, place at dst. Returns True if verified at dst."""
        r = self.r
        for attempt in range(3):
            if r.ended:
                return False
            zg = src_top + GRASP_ABOVE_TOP if src_top is not None else Z_GRASP_NOM
            zg = float(min(max(zg, Z_GRASP_NOM - 0.012), Z_GRASP_NOM + 0.012))
            log(f"[{name}] attempt {attempt}: src {np.round(src_xy, 4)} top {src_top} zg {zg:.4f} -> dst {np.round(dst_xy, 4)}")
            r.grip_cmd["right"] = -1.0
            self.go("right", [src_xy[0], src_xy[1], Z_PREGRASP], Q_GRASP, vmax=0.6, wmax=0.45, tol=0.006, rtol=0.04, max_iter=30, label="pregrasp")
            self.go("right", [src_xy[0], src_xy[1], Z_PREGRASP], Q_GRASP, vmax=0.2, tol=0.003, rtol=0.03, max_iter=6, label="pregrasp fine")
            self.go("right", [src_xy[0], src_xy[1], zg], Q_GRASP, vmax=0.3, tol=0.003, rtol=0.03, max_iter=20, label="descend")
            g_open = r.fresh_state()["right"][2]
            g = r.gripper("right", True, n=12)
            r.send([r._row({})] * 3)
            self.go("right", [src_xy[0], src_xy[1], Z_LIFT], Q_GRASP, vmax=0.25, tol=0.006, rtol=0.05, max_iter=12, label="lift")
            self.go("right", [dst_xy[0], dst_xy[1], Z_TRANSIT], Q_GRASP, vmax=0.3, tol=0.006, rtol=0.04, max_iter=25, label="transit")
            # check that the source is now empty (gripper no longer above it)
            blocks = self.find_blocks()
            still = self.block_near(blocks, src_xy, 0.025)
            if still is not None and still["zmax"] < 0.80:
                log(f"[{name}] grasp failed: block still at source (gripper opening {g:.3f}, open {g_open:.3f})")
                r.gripper("right", False, n=8)
                src_xy = still["top_xy"] + BIAS_BLOCK
                src_top = still["zmax"]
                continue
            self.go("right", [dst_xy[0], dst_xy[1], Z_TRANSIT], Q_GRASP, vmax=0.15, tol=0.003, rtol=0.03, max_iter=6, label="above dst fine")
            self.go("right", [dst_xy[0], dst_xy[1], Z_RELEASE], Q_GRASP, vmax=0.2, tol=0.003, rtol=0.03, max_iter=20, label="lower")
            r.gripper("right", False, n=10)
            self.go("right", [dst_xy[0], dst_xy[1], Z_PREGRASP + 0.01], Q_GRASP, vmax=0.3, tol=0.008, rtol=0.06, max_iter=10, label="retreat")
            self.park_right()
            blocks = self.find_blocks()
            at = self.block_near(blocks, dst_xy, 0.03)
            if at is not None:
                err = np.linalg.norm(at["top_xy"] + BIAS_BLOCK - dst_xy)
                log(f"[{name}] verified at dst, err {err:.4f} top z {at['zmax']:.3f}")
                return True
            # find where the block went: closest block not at the other (static) location
            log(f"[{name}] block not found at dst")
            others = [b for b in blocks if self.block_near([b], self.static_xy, 0.03) is None]
            if not others:
                log(f"[{name}] cannot locate moved block; giving up retries")
                return False
            b = min(others, key=lambda b: np.linalg.norm(b["top_xy"] - dst_xy))
            src_xy = b["top_xy"] + BIAS_BLOCK
            src_top = b["zmax"]
        return False

    def press_button(self):
        r = self.r
        bxy = self.scene["button"]
        if bxy is None:
            log("no button seen; skip press")
            return
        r.grip_cmd["left"] = 1.0
        self.go("left", [bxy[0], bxy[1], Z_PREPRESS + 0.02], Q_PRESS, vmax=0.6, wmax=0.45, tol=0.006, rtol=0.05, max_iter=30, label="L prepress")
        self.go("left", [bxy[0], bxy[1], Z_PREPRESS], Q_PRESS, vmax=0.2, tol=0.003, rtol=0.03, max_iter=8, label="L prepress fine")
        r.send([r._row({})] * 4)  # let the gripper finish closing
        self.go("left", [bxy[0], bxy[1], Z_PRESS], Q_PRESS, vmax=0.25, tol=0.003, rtol=0.04, max_iter=12, label="L press")
        r.send([r._row({})] * 4)
        st = r.fresh_state()
        log("press bottom state z", st["left"][0].round(4))
        self.go("left", [bxy[0], bxy[1], Z_PREPRESS + 0.02], Q_PRESS, vmax=0.3, tol=0.008, rtol=0.06, max_iter=8, label="L release")
        self.park_left()

    def run(self):
        r = self.r
        r.status()
        r.init_home()
        sc = self.perceive_initial()
        center0 = sc["center"].copy()
        # 1. block between mats -> empty mat
        self.static_xy = sc["matblock"]
        ok1 = self.pick_place(sc["center"], sc["center_top"], sc["empty"], "move1")
        log("move1 ok:", ok1, "steps", r.steps_used)
        # 2. press button
        self.press_button()
        log("press done steps", r.steps_used)
        # 3. the block that started on a mat -> space between the mats
        blocks = self.find_blocks()
        mb = self.block_near(blocks, sc["matblock"], 0.04)
        src, top = (sc["matblock"], sc["matblock_top"]) if mb is None else (mb["top_xy"] + BIAS_BLOCK, mb["zmax"])
        self.static_xy = sc["empty"]
        ok2 = self.pick_place(src, top, center0, "move2")
        log("move2 ok:", ok2, "steps", r.steps_used, "task_complete", r.task_complete, "ended", r.ended)
        return ok1 and ok2


def main(ctx):
    try:
        os.makedirs("/workspace/output", exist_ok=True)
    except Exception:
        pass
    t = Task(ctx)
    try:
        ok = t.run()
        log("RUN FINISHED ok=", ok)
    except Exception:
        log("CONTROLLER EXCEPTION:\n" + traceback.format_exc())
        try:
            t.r.status()
        except Exception:
            pass
