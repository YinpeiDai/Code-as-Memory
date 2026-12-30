"""place_block_mat controller.

Strategy (from the 50 expert demonstrations, runtime/experts/task.h5):
  six blue mats at x in MAT_X, y=-0.1; three red blocks on three of them; green mat at (0,-0.25).
  For each block, left to right (left arm for x<0, right arm for x>0):
     pick from its mat -> place on the green mat -> arm home -> pick from green -> place back
     on the original mat -> arm home.
  Occupancy is read from the head camera at the start; each placement is verified from the head
  camera with the arm at home, with a vision-guided re-grasp when it failed.
"""
import json
import math
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rot  # noqa: E402
import vision  # noqa: E402

# ---------------------------------------------------------------- task geometry (demo world frame)
MAT_X = [-0.30, -0.18, -0.06, 0.06, 0.18, 0.30]
MAT_Y = -0.10
MAT_U = [60, 104, 149, 195, 240, 285]      # head-camera pixel columns of the six mats
MAT_V = (128, 168)                           # head-camera rows of blocks on mats
GREEN_XY = (0.001, -0.249)
GREEN_ROI = (152, 198, 180, 228)             # u0,u1,v0,v1 of a block on the green mat
Z_GRASP = 0.902
Z_RELEASE = 0.9125
Z_PRE = 0.985
Z_APPROACH = 0.94                            # fast down to here, slow below
Z_HI = 1.0
DEMO_HOME = {"left": [-0.2979, -0.3138, 0.9420], "right": [0.3064, -0.3128, 0.9410]}
DEMO_HOME_Q = {"left": [0.7000, 0.0, 0.0, 0.7141], "right": [0.7036, 0.0, 0.0, 0.7106]}
DOWN_Q = [0.5, -0.5, 0.5, 0.5]
HEAD_CAM_X = -0.032                          # for the side-face bias of back-projected blobs

POS_SCALE, ROT_SCALE = 0.05, 0.5
V_FAST, V_MID, V_SLOW = 0.02, 0.012, 0.007   # metres per control step
W_MAX = 0.12                                 # rad per control step
RED_MIN = 120                                # red pixels that mean "a block is here"

OUT_DIR = "/workspace/output"
ARMS = ("left", "right")


# ---------------------------------------------------------------- logging
class Log:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, "controller_log.jsonl"), "a")
        except Exception:
            self.f = None

    def __call__(self, event, **kw):
        rec = {"t": round(time.time() - self.t0, 2), "event": event}
        rec.update(kw)
        line = json.dumps(rec, default=str)
        print(line[:2000], flush=True)
        if self.f:
            try:
                self.f.write(line + "\n")
                self.f.flush()
            except Exception:
                pass


# ---------------------------------------------------------------- reply parsing
def reply_json(result):
    out = {}
    if isinstance(result, dict):
        sc = result.get("structuredContent")
        if isinstance(sc, dict):
            out.update(sc)
        for b in result.get("content", []) or []:
            if isinstance(b, dict) and b.get("type") == "text":
                try:
                    js = json.loads(b.get("text", ""))
                except Exception:
                    continue
                if isinstance(js, dict):
                    for k, v in js.items():
                        out.setdefault(k, v)
                    break
    return out


def reply_images(result):
    ims = []
    if isinstance(result, dict):
        for b in result.get("content", []) or []:
            if isinstance(b, dict) and b.get("type") == "image" and b.get("data"):
                ims.append(b)
    return ims


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _walk(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + "/" + str(k))
    elif isinstance(obj, list):
        if obj and all(_is_num(x) for x in obj):
            yield path, obj
        elif len(obj) < 64:
            for i, v in enumerate(obj):
                yield from _walk(v, path + "/" + str(i))


def _arm_from_vec(v, layout):
    if layout == "p_r_g":        # [Lp3 Lr3 Lg Rp3 Rr3 Rg]
        return ({"pos": v[0:3], "rv": v[3:6], "grip": v[6]}, {"pos": v[7:10], "rv": v[10:13], "grip": v[13]})
    if layout == "pr_pr_gg":     # [Lp3 Lr3 Rp3 Rr3 Lg Rg]
        return ({"pos": v[0:3], "rv": v[3:6], "grip": v[12]}, {"pos": v[6:9], "rv": v[9:12], "grip": v[13]})
    if layout == "pp_rr_gg":     # [Lp3 Rp3 Lr3 Rr3 Lg Rg]
        return ({"pos": v[0:3], "rv": v[6:9], "grip": v[12]}, {"pos": v[3:6], "rv": v[9:12], "grip": v[13]})
    if layout == "p_q_g":        # [Lp3 Lq4 Lg Rp3 Rq4 Rg] quaternion wxyz
        return ({"pos": v[0:3], "q": v[3:7], "grip": v[7]}, {"pos": v[8:11], "q": v[11:15], "grip": v[15]})
    raise ValueError(layout)


def _plaus(arm, side):
    p = arm["pos"]
    s = 0.0
    if not (0.5 < p[2] < 1.6):
        s -= 5
    if side == "left" and p[0] < 0.05:
        s += 1
    if side == "right" and p[0] > -0.05:
        s += 1
    if "rv" in arm and rot.norm(arm["rv"]) > math.pi + 0.2:
        s -= 5
    if "q" in arm and abs(rot.norm(arm["q"]) - 1) > 0.05:
        s -= 5
    if not (-0.2 < arm["grip"] < 1.5):
        s -= 1
    # closeness to the demo home pose is a strong cue at the start
    s -= 3 * rot.norm([a - b for a, b in zip(p, DEMO_HOME[side])])
    return s


def find_state(js, layout_hint=None):
    """Return ({'left': arm, 'right': arm}, layout_id) or (None, None)."""
    cands = []
    for path, vec in _walk(js):
        low = path.lower()
        if len(vec) in (14, 16):
            bonus = 0
            if "state" in low or "proprio" in low or "qpos" in low or "robot" in low:
                bonus += 3
            if "action" in low or "delta" in low or "limit" in low or "layout" in low:
                bonus -= 6
            layouts = ["p_r_g", "pr_pr_gg", "pp_rr_gg"] if len(vec) == 14 else ["p_q_g"]
            for lay in layouts:
                try:
                    la, ra = _arm_from_vec([float(x) for x in vec], lay)
                except Exception:
                    continue
                sc = bonus + _plaus(la, "left") + _plaus(ra, "right")
                if layout_hint == (path, lay):
                    sc += 4
                cands.append((sc, (path, lay), {"left": la, "right": ra}))
    # named-field structure
    named = _named_state(js)
    if named:
        cands.append((2 + _plaus(named["left"], "left") + _plaus(named["right"], "right"), ("named", "named"), named))
    if not cands:
        return None, None
    cands.sort(key=lambda c: -c[0])
    return cands[0][2], cands[0][1]


def _named_state(js):
    flat = {}
    for path, vec in _walk(js):
        flat[path.lower()] = vec
    nums = {}

    def scan(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if _is_num(v):
                    nums[(path + "/" + str(k)).lower()] = float(v)
                else:
                    scan(v, path + "/" + str(k))
    scan(js)
    res = {}
    for side in ARMS:
        arm = {}
        for p, v in flat.items():
            if side not in p or "action" in p:
                continue
            if len(v) == 3 and ("pos" in p or "xyz" in p or "trans" in p) and "pos" not in arm:
                arm["pos"] = [float(x) for x in v]
            elif len(v) == 3 and ("axis" in p or "rot" in p or "ori" in p) and "rv" not in arm:
                arm["rv"] = [float(x) for x in v]
            elif len(v) == 4 and ("quat" in p or "ori" in p) and "q" not in arm:
                arm["q"] = [float(x) for x in v]
            elif len(v) == 1 and "grip" in p:
                arm["grip"] = float(v[0])
        for p, v in nums.items():
            if side in p and "grip" in p and "grip" not in arm:
                arm["grip"] = v
        if "pos" in arm and ("rv" in arm or "q" in arm):
            arm.setdefault("grip", 0.5)
            res[side] = arm
    return res if len(res) == 2 else None


def arm_R(arm):
    if "rv" in arm:
        return rot.rotvec_to_mat(arm["rv"])
    return rot.quat_to_mat(arm["q"])


def _find_key(obj, names):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in names:
                return v
        for v in obj.values():
            r = _find_key(v, names)
            if r is not None:
                return r
    return None


# ---------------------------------------------------------------- robot wrapper
class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.layout = None
        self.state = None
        self.images = []
        self.step_id = None
        self.js = {}
        self.grip_cmd = {"left": -1.0, "right": -1.0}
        self.hold = {}
        self.steps = 0
        self.calls = 0
        self.ended = False
        self.complete = False
        self.tool_off = {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]}  # tool-frame offset

    # -- bookkeeping
    def _absorb(self, result, from_step):
        js = reply_json(result)
        self.js = js
        st, lay = find_state(js, self.layout)
        if st is not None:
            if self.layout is None:
                self.layout = lay
                self.log("state_layout", layout=lay)
            self.state = st
        ims = reply_images(result)
        if ims:
            self.images = ims
        sid = _find_key(js, {"step_id", "observation_step_id"})
        if sid is not None:
            self.step_id = sid
        ended = _find_key(js, {"episode_ended", "done", "terminated"})
        tc = _find_key(js, {"task_complete", "success"})
        if tc is True:
            self.complete = True
        if ended is True or tc is True:
            self.ended = True
        return st is not None

    def observe(self):
        res = self.ctx.call("rmbench_observe")
        self.calls += 1
        ok = self._absorb(res, False)
        if not ok:
            self.log("observe_no_state", keys=list(self.js.keys())[:40], sample=json.dumps(self.js, default=str)[:1500])
            raise RuntimeError("cannot parse state from observation")
        return res

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[max(-1.0, min(1.0, float(x))) for x in r] for r in rows]
        try:
            res = self.ctx.call("rmbench_step", actions=rows)
            self.errors = 0
        except RuntimeError as e:
            self.errors = getattr(self, "errors", 0) + 1
            self.log("step_error", err=str(e)[:500], n=self.errors)
            low = str(e).lower()
            if self.errors >= 3 or "ended" in low or "no interactive episode" in low:
                self.ended = True
                raise EpisodeEnded()
            self.observe()   # re-plan from the measured state; do not resend
            if self.ended:
                raise EpisodeEnded()
            return
        self.calls += 1
        self.steps += len(rows)
        ok = self._absorb(res, True)
        if not ok:
            self.observe()
        if self.ended:
            self.log("episode_ended", steps=self.steps, complete=self.complete)
            raise EpisodeEnded()

    # -- geometry
    def pos(self, arm):
        return list(self.state[arm]["pos"])

    def R(self, arm):
        return arm_R(self.state[arm])

    def grip(self, arm):
        return self.state[arm].get("grip")

    def _hold_part(self, arm):
        """Small correction toward the arm's hold pose (idle arm), as action units."""
        if arm not in self.hold:
            return [0.0] * 6
        p_t, R_t = self.hold[arm]
        ep = [a - b for a, b in zip(p_t, self.pos(arm))]
        er = rot.rot_err(R_t, self.R(arm))
        if rot.norm(ep) < 0.003 and rot.norm(er) < 0.02:
            return [0.0] * 6
        ep = [max(-0.01, min(0.01, e)) / POS_SCALE for e in ep]
        er = [max(-0.05, min(0.05, e)) / ROT_SCALE for e in er]
        return ep + er

    def row(self, parts):
        r = []
        for arm in ARMS:
            r += list(parts.get(arm, [0.0] * 6)) + [self.grip_cmd[arm]]
        return r

    def move(self, arm, p_t, R_t, vmax=V_FAST, wmax=W_MAX, tol_p=0.004, tol_r=0.03, max_calls=10, tag=""):
        other = "right" if arm == "left" else "left"
        stall = 0
        for _ in range(max_calls):
            p, R = self.pos(arm), self.R(arm)
            ep = [a - b for a, b in zip(p_t, p)]
            er = rot.rot_err(R_t, R)
            dp, dr = rot.norm(ep), rot.norm(er)
            if dp < tol_p and dr < tol_r:
                self.hold[arm] = (list(p_t), R_t)
                return True
            n = max(1, int(math.ceil(dp / vmax)), int(math.ceil(dr / wmax)))
            if dp < 0.02 and dr < 0.1:
                n = max(n, 2)
            k = min(n, 20)
            a_p = [e / n / POS_SCALE for e in ep]
            a_r = [e / n / ROT_SCALE for e in er]
            rows = []
            for j in range(k):
                parts = {arm: a_p + a_r}
                parts[other] = self._hold_part(other) if j == 0 else [0.0] * 6
                rows.append(self.row(parts))
            self.step(rows)
            p2 = self.pos(arm)
            moved = rot.norm([a - b for a, b in zip(p2, p)])
            expected = dp * k / n
            if expected > 0.01 and moved < 0.2 * expected and rot.norm(rot.rot_err(R_t, self.R(arm))) > 0.8 * dr:
                stall += 1
                if stall >= 3:
                    break
            else:
                stall = 0
        p, R = self.pos(arm), self.R(arm)
        ep = rot.norm([a - b for a, b in zip(p_t, p)])
        er = rot.norm(rot.rot_err(R_t, R))
        self.hold[arm] = (list(p_t), R_t)
        self.log("move_incomplete", arm=arm, tag=tag, err_p=round(ep, 4), err_r=round(er, 3), target=[round(x, 4) for x in p_t])
        return ep < 0.015 and er < 0.15

    def set_gripper(self, arm, close, n=10):
        self.grip_cmd[arm] = 1.0 if close else -1.0
        other = "right" if arm == "left" else "left"
        prev = self.grip(arm)
        for i in range(4):
            rows = []
            for j in range(n if i == 0 else 4):
                parts = {arm: self._hold_part(arm) if j == 0 else [0.0] * 6,
                         other: self._hold_part(other) if j == 0 else [0.0] * 6}
                rows.append(self.row(parts))
            self.step(rows)
            g = self.grip(arm)
            if prev is not None and g is not None and abs(g - prev) < 0.003:
                break
            prev = g
        self.log("gripper", arm=arm, close=close, value=self.grip(arm))

    # -- vision
    def head_image(self):
        best, best_s = None, -1
        for b in self.images:
            try:
                im = vision.decode(b["data"])
            except Exception:
                continue
            if im.w < 100:
                continue
            s = vision.head_score(im)
            if s > best_s:
                best, best_s = im, s
        if best is None or best_s < 300:
            return None
        return best

    def pixel_to_world(self, u, v):
        if self.step_id is None:
            return None
        try:
            res = self.ctx.call("rmbench_pixel_to_position", observation_step_id=self.step_id,
                                depth_window_radius=2, selections=[{"camera": "head", "u": float(u), "v": float(v)}])
        except Exception as e:
            self.log("pixel_to_position_error", err=str(e)[:300])
            return None
        js = reply_json(res)
        cands = []
        for path, vec in _walk(js):
            if len(vec) == 3 and all(abs(x) < 3 for x in vec):
                low = path.lower()
                sc = 0
                if any(k in low for k in ("world", "position", "point", "xyz")):
                    sc += 2
                if any(k in low for k in ("camera", "cam_", "origin", "pixel", "normal")):
                    sc -= 3
                cands.append((sc, [float(x) for x in vec]))
        if cands:
            cands.sort(key=lambda c: -c[0])
            if len(cands) > 1:
                self.log("pixel_to_position_cands", n=len(cands), best=cands[0])
            return cands[0][1]
        self.log("pixel_to_position_unparsed", sample=json.dumps(js, default=str)[:600])
        return None


# ---------------------------------------------------------------- perception
def block_world_from_pixel(robot, u, v):
    w = robot.pixel_to_world(u, v)
    if w is None:
        return None
    # side-face bias of the blob centroid (calibrated on demo depth): x scaled away from the camera,
    # y shifted forward by ~1.1 cm.
    x = HEAD_CAM_X + (w[0] - HEAD_CAM_X) * 1.04
    y = w[1] + 0.011
    return [x, y, w[2]]


def detect_mats(img):
    counts = [vision.count(img, u - 14, u + 14, MAT_V[0], MAT_V[1], vision.is_red) for u in MAT_U]
    return counts


def green_count(img):
    u0, u1, v0, v1 = GREEN_ROI
    return vision.count(img, u0, u1, v0, v1, vision.is_red)


def mat_count(img, i):
    u = MAT_U[i]
    return vision.count(img, u - 14, u + 14, MAT_V[0], MAT_V[1], vision.is_red)


def parse_budget(js):
    """Remaining native steps from an rmbench_status reply, or None."""
    best = None

    def scan(obj, path=""):
        nonlocal best
        if isinstance(obj, dict):
            for k, v in obj.items():
                scan(v, path + "/" + str(k).lower())
        elif _is_num(obj) and float(obj).is_integer() and 0 < obj < 100000:
            p = path
            score = None
            if "remaining" in p and "step" in p:
                score = 3
            elif "steps_left" in p or "remaining_steps" in p:
                score = 3
            elif ("step_limit" in p or "max_steps" in p or "step_budget" in p) and "used" not in p:
                score = 1
            if score is not None and (best is None or score > best[0]):
                best = (score, int(obj))
    scan(js)
    return best[1] if best else None


# ---------------------------------------------------------------- controller
class Task:
    def __init__(self, ctx):
        self.log = Log()
        self.r = Robot(ctx, self.log)
        self.ctx = ctx
        self.vision_ok = True
        self.R_down = {}
        self.R_home = {}
        self.home = {}
        self.budget = None        # native step budget remaining at start (None if unknown)
        self.est_block = 300.0    # steps per block in full mode (updated online)
        self.economy = False
        self.status_js = None

    def tgt(self, arm, xyz, R=None):
        """Demo-frame EE target -> live target, assuming a constant tool-frame offset of the
        reported EE point (zero when the live home matches the demo home)."""
        c = self.r.tool_off[arm]
        if R is None:
            R = self.R_down[arm]
        o = [sum(R[i][k] * c[k] for k in range(3)) for i in range(3)]
        return [xyz[0] + o[0], xyz[1] + o[1], xyz[2] + o[2]]

    def init(self):
        try:
            st = self.ctx.call("rmbench_status")
            sj = reply_json(st)
            self.status_js = sj
            self.log("rmbench_status", status=json.dumps(sj, default=str)[:3000])
            self.budget = parse_budget(sj)
            self.log("budget", remaining_steps=self.budget)
        except Exception as e:
            self.log("rmbench_status_error", err=str(e)[:300])
        try:
            self.r.observe()
        except RuntimeError:
            # last resort: a state vector inside the status reply
            st, lay = find_state(self.status_js or {})
            if st is None:
                raise
            self.r.state, self.r.layout = st, lay
            self.log("state_from_status", layout=lay)
        self.log("instruction", instruction=_find_key(self.r.js, {"instruction", "task_instruction", "language"}))
        self.log("obs_keys", keys=list(self.r.js.keys())[:50], n_images=len(self.r.images),
                 image_meta=[{k: v for k, v in b.items() if k != "data"} for b in self.r.images][:8])
        for arm in ARMS:
            p = self.r.pos(arm)
            self.home[arm] = p
            self.R_home[arm] = self.r.R(arm)
            off = [a - b for a, b in zip(p, DEMO_HOME[arm])]
            if 0.01 < rot.norm(off) < 0.3:
                Rh = self.R_home[arm]
                self.r.tool_off[arm] = [sum(Rh[k][i] * off[k] for k in range(3)) for i in range(3)]
            # world-frame delta from demo home orientation to demo grasp orientation,
            # applied to the live home orientation (robust to a constant tool-frame offset).
            Rh_demo = rot.quat_to_mat(DEMO_HOME_Q[arm])
            delta = rot.matmul(rot.quat_to_mat(DOWN_Q), rot.transpose(Rh_demo))
            self.R_down[arm] = rot.matmul(delta, self.R_home[arm])
            self.r.hold[arm] = (p, self.R_home[arm])
            self.log("home", arm=arm, pos=[round(x, 4) for x in p], rv=self.r.state[arm].get("rv"),
                     grip=self.r.grip(arm), offset=[round(x, 4) for x in off], tool_off=self.r.tool_off[arm],
                     home_rot_err_vs_demo=round(rot.norm(rot.rot_err(Rh_demo, self.R_home[arm])), 3))

    # -------- perception at home
    def look(self):
        self.r.observe()
        img = self.r.head_image()
        if img is None:
            self.vision_ok = False
            self.log("no_head_image", n_images=len(self.r.images))
        return img

    def find_blocks(self):
        img = self.look()
        if img is None:
            return None
        counts = detect_mats(img)
        blobs = vision.red_blobs(img)
        occ = [i for i, c in enumerate(counts) if c > RED_MIN]
        self.log("detect", counts=[int(c) for c in counts], occupied=occ,
                 blobs=[(int(n), round(u, 1), round(v, 1)) for n, u, v in blobs[:8]])
        blocks = []
        for i in occ:
            blocks.append({"mat": i, "xy": [MAT_X[i], MAT_Y]})
        # blobs that are not on any mat ROI (layout surprise): use vision positions
        for n, u, v in blobs:
            if n < RED_MIN:
                continue
            on_mat = any(abs(u - MAT_U[i]) < 16 and MAT_V[0] - 4 <= v <= MAT_V[1] + 4 for i in occ)
            if on_mat:
                continue
            w = block_world_from_pixel(self.r, u, v)
            self.log("extra_blob", n=int(n), u=round(u, 1), v=round(v, 1), world=w)
            if w is not None and -0.45 < w[0] < 0.45 and -0.2 < w[1] < 0.05 and len(blocks) < 3:
                blocks.append({"mat": None, "xy": [w[0], w[1]]})
        # diagnostics: vision position of each detected mat block
        for b in blocks[:3]:
            if b["mat"] is not None:
                for n, u, v in blobs:
                    if abs(u - MAT_U[b["mat"]]) < 16:
                        w = block_world_from_pixel(self.r, u, v)
                        b["vision_xy"] = w[:2] if w else None
                        if w and math.hypot(w[0] - b["xy"][0], w[1] - b["xy"][1]) > 0.03:
                            # demos place blocks exactly on mat centres; keep the mat centre
                            self.log("mat_vision_mismatch", mat=b["mat"], vision=w, using="mat_centre")
                        break
        blocks.sort(key=lambda b: b["xy"][0])
        self.log("blocks", blocks=blocks)
        return blocks

    def locate_stray(self, exclude_mats):
        """Find a red block that is not on one of the exclude mats; return world xy."""
        img = self.look()
        if img is None:
            return None
        for n, u, v in vision.red_blobs(img):
            if n < 60:
                continue
            if any(abs(u - MAT_U[i]) < 16 and MAT_V[0] - 4 <= v <= MAT_V[1] + 4 for i in exclude_mats):
                continue
            w = block_world_from_pixel(self.r, u, v)
            self.log("stray_blob", n=int(n), u=round(u, 1), v=round(v, 1), world=w)
            if w is not None and -0.5 < w[0] < 0.5 and -0.45 < w[1] < 0.15 and 0.70 < w[2] < 0.86:
                return [w[0], w[1]]
        return None

    # -------- motion primitives
    def go_home(self, arm):
        p = self.r.pos(arm)
        h = self.home[arm]
        mid = [(p[0] + h[0]) / 2, (p[1] + h[1]) / 2, max(p[2], h[2] + 0.05)]
        self.r.move(arm, mid, self.R_home[arm], vmax=V_FAST, tag="home_mid", tol_p=0.012, tol_r=0.08)
        self.r.move(arm, h, self.R_home[arm], vmax=V_FAST, tag="home", tol_p=0.008, tol_r=0.05)

    def pick(self, arm, xy, from_home=True):
        Rd = self.R_down[arm]
        p = self.r.pos(arm)
        if from_home:
            above = self.tgt(arm, [xy[0], xy[1], Z_HI + 0.02])
            mid = [(p[0] + above[0]) / 2, (p[1] + above[1]) / 2, max(above[2], p[2] + 0.04)]
            self.r.move(arm, mid, Rd, vmax=V_FAST, tag="pick_mid", tol_p=0.012, tol_r=0.06)
        self.r.move(arm, self.tgt(arm, [xy[0], xy[1], Z_PRE]), Rd, vmax=V_FAST, tag="pre_grasp", tol_p=0.005)
        self.r.move(arm, self.tgt(arm, [xy[0], xy[1], Z_APPROACH]), Rd, vmax=V_MID, tag="approach", tol_p=0.004)
        self.r.move(arm, self.tgt(arm, [xy[0], xy[1], Z_GRASP]), Rd, vmax=V_SLOW, tag="grasp", tol_p=0.003)
        self.r.set_gripper(arm, True)
        self.r.move(arm, self.tgt(arm, [xy[0], xy[1], Z_HI]), Rd, vmax=V_MID, tag="lift", tol_p=0.006)

    def place(self, arm, xy):
        Rd = self.R_down[arm]
        self.r.move(arm, self.tgt(arm, [xy[0], xy[1], Z_HI]), Rd, vmax=V_FAST, tag="transit", tol_p=0.005)
        self.r.move(arm, self.tgt(arm, [xy[0], xy[1], Z_APPROACH + 0.01]), Rd, vmax=V_MID, tag="lower_fast", tol_p=0.004)
        self.r.move(arm, self.tgt(arm, [xy[0], xy[1], Z_RELEASE]), Rd, vmax=V_SLOW, tag="lower", tol_p=0.003)
        self.r.set_gripper(arm, False, n=8)
        self.r.move(arm, self.tgt(arm, [xy[0], xy[1], Z_PRE]), Rd, vmax=V_MID, tag="retreat", tol_p=0.008)

    def transfer(self, arm, src, dst):
        self.pick(arm, src)
        self.place(arm, dst)
        self.go_home(arm)

    # -------- per block
    def cycle(self, blk, others):
        arm = "left" if blk["xy"][0] < 0 else "right"
        src = blk["xy"]
        other_mats = [b["mat"] for b in others if b["mat"] is not None]
        self.log("cycle_start", arm=arm, block=blk, steps=self.r.steps, economy=self.economy)
        # phase 1: mat -> green
        self.pick(arm, src)
        self.place(arm, GREEN_XY)
        if self.economy:
            on_green = None
        else:
            self.go_home(arm)
            on_green = self.verify_green()
        tries = 0
        while on_green is False and tries < 2:
            tries += 1
            xy = self.locate_stray(other_mats)
            self.log("recover_to_green", attempt=tries, stray=xy)
            if xy is None:
                break
            a = "left" if xy[0] < 0 else "right"
            self.transfer(a, xy, GREEN_XY)
            on_green = self.verify_green()
        # phase 2: green -> original mat
        pick_xy = GREEN_XY
        if on_green is False:
            xy = self.locate_stray(other_mats)
            if xy is None:
                self.log("block_lost", block=blk)
                return False
            pick_xy = xy
        self.pick(arm, pick_xy, from_home=not (self.economy and on_green is None))
        self.place(arm, src)
        self.go_home(arm)
        back = self.verify_mat(blk)
        tries = 0
        while back is False and tries < 2:
            tries += 1
            xy = self.locate_stray(other_mats + ([] if blk["mat"] is None else []))
            self.log("recover_to_mat", attempt=tries, stray=xy)
            if xy is None:
                break
            a = "left" if src[0] < 0 else "right"
            self.transfer(a, xy, src)
            back = self.verify_mat(blk)
        self.log("cycle_done", block=blk, back=back, steps=self.r.steps)
        return back is not False

    def verify_green(self):
        img = self.look()
        if img is None:
            return None
        c = green_count(img)
        self.log("verify_green", red=int(c))
        return c > RED_MIN

    def verify_mat(self, blk):
        img = self.look()
        if img is None:
            return None
        if blk["mat"] is not None:
            c = mat_count(img, blk["mat"])
            self.log("verify_mat", mat=blk["mat"], red=int(c), green_red=int(green_count(img)))
            return c > RED_MIN
        return green_count(img) < RED_MIN

    # -------- fallback without vision: probe each mat with a grasp
    def probe_blocks(self):
        self.log("probe_mode")
        # calibrate the gripper reading closed on nothing
        arm_vals = {}
        for arm in ARMS:
            o = self.r.grip(arm)
            self.r.set_gripper(arm, True)
            c = self.r.grip(arm)
            self.r.set_gripper(arm, False)
            arm_vals[arm] = (o, c)
        self.log("gripper_calib", vals=arm_vals)
        return arm_vals

    def run_blind(self):
        vals = self.probe_blocks()
        done = 0
        for i, x in enumerate(MAT_X):
            arm = "left" if x < 0 else "right"
            o, c = vals[arm]
            informative = o is not None and c is not None and abs(o - c) > 0.05
            self.pick(arm, [x, MAT_Y])
            g = self.r.grip(arm)
            holding = True
            if informative:
                holding = abs(g - c) > 0.15 * abs(o - c)
            self.log("probe", mat=i, grip=g, holding=holding)
            if not holding:
                self.r.set_gripper(arm, False)
                self.go_home(arm)
                continue
            self.place(arm, GREEN_XY)
            self.go_home(arm)
            self.transfer(arm, GREEN_XY, [x, MAT_Y])
            done += 1
            if informative and done >= 3:
                break

    def run(self):
        self.init()
        blocks = self.find_blocks()
        if not blocks:
            self.log("no_blocks_detected_fallback", vision_ok=self.vision_ok)
            self.run_blind()
            return
        done_full = []
        for k, blk in enumerate(blocks):
            others = [b for j, b in enumerate(blocks) if j != k]
            if self.budget is not None:
                left = self.budget - self.r.steps
                self.economy = left < 1.1 * self.est_block * (len(blocks) - k)
            s0 = self.r.steps
            self.cycle(blk, others)
            if not self.economy:
                done_full.append(self.r.steps - s0)
                self.est_block = max(200.0, sum(done_full) / len(done_full))
        self.log("all_done", steps=self.r.steps, calls=self.r.calls)


def main(ctx):
    t = Task(ctx)
    try:
        t.run()
    except EpisodeEnded:
        t.log("stopped_episode_ended", steps=t.r.steps, complete=t.r.complete)
    except Exception as e:
        t.log("controller_error", err=repr(e), tb=traceback.format_exc()[-3000:])
        # try to keep going in a degraded way is risky; just finish cleanly
    t.log("exit", steps=t.r.steps, calls=t.r.calls, complete=t.r.complete)
