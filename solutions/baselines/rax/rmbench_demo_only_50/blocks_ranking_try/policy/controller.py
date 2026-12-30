"""blocks_ranking_try controller (v1, built offline from 49 expert demos; never run live).

Task: a button (left) and three cubes in a row (slots x=0.04/0.16/0.28, y=-0.10).
The hidden target order is found by trying arrangements: press the button, and if the
episode does not end in success, swap two slots and press again.  The swap sequence
(2,3),(1,3),(1,2),(2,3),(1,3) visits all 6 orderings (same as the expert).

Steps / transitions:
  INIT        read state, infer layout & frame offsets          -> LEFT_TO_BUTTON
  LEFT_TO_BUTTON  left arm (gripper closed) above button        -> PRESS
  PRESS       left dips, rises; check episode end               -> done | SWAP k
  SWAP k      right arm: i->buffer, j->i, buffer->j              -> PRESS
  after the last swap+press, or when the episode ends / budget runs out -> return
Every robot call is wrapped; an episode-end signal stops all motion.
"""
import json
import math
import time
import traceback

import numpy as np

VERSION = "blocks-v1"

# ---- tunables (from demos, see memory/PROGRESS.md) ----
SLOT_X = [0.04, 0.16, 0.28]
SLOT_Y = -0.10
BUFFER_Y = -0.20
BUTTON_XY = (-0.20, -0.10)
BTN_HOVER_Z = 0.964
BTN_PRESS_Z = 0.924          # demo bottomed at 0.926
GRASP_Z = 0.896
RELEASE_Z = 0.918
HOVER_Z = 0.990
PRE_GRASP_Z = 0.935
SWAPS = [(1, 2), (0, 2), (0, 1), (1, 2), (0, 2)]   # 0-based slot indices

# demo poses (world xyz, quaternion wxyz)
DEMO_LEFT_INIT = (np.array([-0.298, -0.314, 0.942]), np.array([0.700, 0.0, 0.0, 0.714]))
DEMO_RIGHT_INIT = (np.array([0.306, -0.313, 0.941]), np.array([0.704, 0.0, 0.0, 0.711]))
Q_LEFT_BTN = np.array([0.7071, 0.0, 0.7071, 0.0])
Q_RIGHT_WORK = np.array([0.5, -0.5, 0.5, 0.5])

POS_SCALE = 0.05   # m per unit action
ROT_SCALE = 0.5    # rad per unit action
MAX_ROWS = 20
LOG_PATH = "/workspace/output/controller_log.txt"


# ---------------- math ----------------
def quat_to_mat(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec_to_mat(r):
    r = np.asarray(r, dtype=float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from the symmetric part
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return k * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / (2 * math.sin(th)) * th


# ---------------- logging ----------------
_log_file = None


def log(*a):
    global _log_file
    msg = " ".join(str(x) for x in a)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if _log_file is None:
            import os
            os.makedirs("/workspace/output", exist_ok=True)
            _log_file = open(LOG_PATH, "a")
        _log_file.write(f"{time.time():.2f} {msg}\n")
        _log_file.flush()
    except Exception:
        pass


# ---------------- reply parsing ----------------
def reply_json(reply):
    try:
        for b in reply.get("content", []):
            if b.get("type") == "text":
                try:
                    return json.loads(b.get("text", ""))
                except Exception:
                    continue
    except Exception:
        pass
    sc = reply.get("structuredContent") if isinstance(reply, dict) else None
    return sc if isinstance(sc, dict) else {}


SUCCESS_KEYS = {"task_complete", "success", "task_success", "is_success", "episode_success", "task_completed"}
ENDED_KEYS = {"episode_ended", "terminated", "done", "truncated", "episode_done", "ended"}


def find_flags(obj, depth=0, out=None):
    """Collect boolean flags (exact key names) that indicate episode end / success."""
    if out is None:
        out = {}
    if depth > 6:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if isinstance(v, bool) and (kl in SUCCESS_KEYS or kl in ENDED_KEYS):
                out[kl] = out.get(kl, False) or v
            elif isinstance(v, (dict, list)):
                find_flags(v, depth + 1, out)
    elif isinstance(obj, list):
        for v in obj[:50]:
            if isinstance(v, (dict, list)):
                find_flags(v, depth + 1, out)
    return out


def is_num_list(v, n=None):
    return (isinstance(v, (list, tuple)) and len(v) > 0 and (n is None or len(v) == n)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))


def find_state_candidates(obj, path="", depth=0, out=None):
    if out is None:
        out = []
    if depth > 6:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if is_num_list(v, 14):
                out.append((p, [float(x) for x in v]))
            elif isinstance(v, (dict, list)) and not (isinstance(v, list) and len(v) > 64):
                find_state_candidates(v, p, depth + 1, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:64]):
            if isinstance(v, (dict, list)):
                find_state_candidates(v, f"{path}[{i}]", depth + 1, out)
    return out


def find_named_arm_state(obj, depth=0):
    """Fallback: dicts like {'left': {'position': [..], 'axis_angle': [..], 'gripper': x}}."""
    res = {}
    if depth > 6 or not isinstance(obj, dict):
        return res
    for k, v in obj.items():
        kl = str(k).lower()
        for arm in ("left", "right"):
            if arm in kl and isinstance(v, dict):
                pos = rot = grip = None
                for k2, v2 in v.items():
                    k2l = str(k2).lower()
                    if is_num_list(v2, 3) and ("pos" in k2l or k2l in ("xyz", "p")):
                        pos = v2
                    elif is_num_list(v2, 3) and ("rot" in k2l or "axis" in k2l or "ori" in k2l):
                        rot = v2
                    elif isinstance(v2, (int, float)) and "grip" in k2l:
                        grip = float(v2)
                    elif is_num_list(v2, 1) and "grip" in k2l:
                        grip = float(v2[0])
                if pos is not None and rot is not None:
                    res[arm] = (np.array(pos, float), np.array(rot, float), grip if grip is not None else 0.0)
            elif arm in kl and is_num_list(v, 7) and arm not in res:
                res[arm] = (np.array(v[:3], float), np.array(v[3:6], float), float(v[6]))
    if len(res) == 2:
        return res
    # flat keys, e.g. left_position / left_axis_angle / left_gripper
    flat = {}
    for arm in ("left", "right"):
        pos = rot = grip = None
        for k, v in obj.items():
            kl = str(k).lower()
            if arm not in kl:
                continue
            if is_num_list(v, 3) and ("pos" in kl or "xyz" in kl):
                pos = v
            elif is_num_list(v, 3) and ("rot" in kl or "axis" in kl or "ori" in kl):
                rot = v
            elif "grip" in kl and isinstance(v, (int, float)) and not isinstance(v, bool):
                grip = float(v)
            elif "grip" in kl and is_num_list(v, 1):
                grip = float(v[0])
        if pos is not None and rot is not None:
            flat[arm] = (np.array(pos, float), np.array(rot, float), grip if grip is not None else 0.0)
    if len(flat) == 2:
        return flat
    for v in obj.values():
        if isinstance(v, dict):
            r = find_named_arm_state(v, depth + 1)
            if len(r) == 2:
                return r
    return {}


LAYOUTS = {
    # name: (lpos, lrot, lgrip, rpos, rrot, rgrip) index specs
    "A": ((0, 3), (3, 6), 6, (7, 10), (10, 13), 13),
    "B": ((0, 3), (3, 6), 12, (6, 9), (9, 12), 13),
}


def split_state(v, layout):
    lp, lr, lg, rp, rr, rg = LAYOUTS[layout]
    v = np.asarray(v, float)
    return {"left": (v[lp[0]:lp[1]], v[lr[0]:lr[1]], float(v[lg])),
            "right": (v[rp[0]:rp[1]], v[rr[0]:rr[1]], float(v[rg]))}


def plausible(st):
    lp, rp = st["left"][0], st["right"][0]
    score = 0.0
    score += np.linalg.norm(lp - DEMO_LEFT_INIT[0]) + np.linalg.norm(rp - DEMO_RIGHT_INIT[0])
    if not (-0.05 <= st["left"][2] <= 1.5 and -0.05 <= st["right"][2] <= 1.5):
        score += 10.0
    if np.linalg.norm(st["left"][1]) > 3.3 or np.linalg.norm(st["right"][1]) > 3.3:
        score += 10.0
    return score


def layout_from_names(names):
    """names: list of 14 strings. Returns index spec or None."""
    try:
        names = [str(n).lower() for n in names]
        if len(names) != 14:
            return None

        def idx(arm, keys):
            out = []
            for i, n in enumerate(names):
                if arm in n and any(k in n for k in keys):
                    out.append(i)
            return out
        spec = {}
        for arm in ("left", "right"):
            g = idx(arm, ("grip",))
            nong = [i for i, n in enumerate(names) if arm in n and "grip" not in n]
            if len(g) != 1 or len(nong) != 6:
                return None
            spec[arm] = (nong[:3], nong[3:6], g[0])
        return spec
    except Exception:
        return None


# ---------------- robot wrapper ----------------
class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.layout = None          # "A"/"B" or dict spec from names
        self.state_path = None
        self.state = None           # {'left': (pos, rotvec, grip), 'right': ...}
        self.steps = 0
        self.ended = False
        self.success = False
        self.remaining = None
        self.grip_cmd = {"left": -1.0, "right": -1.0}
        self.last_flags = {}
        self.open_loop = False
        self.calls = 0
        self.fresh = False
        self.warned_obs = False
        self.warned_flag = False
        self.errors = 0

    # -- parsing --
    def _parse_state(self, js):
        cands = find_state_candidates(js)
        if self.layout is None:
            # try names from status layouts already handled in detect(); else plausibility
            best = None
            for path, v in cands:
                for lay in LAYOUTS:
                    try:
                        st = split_state(v, lay)
                    except Exception:
                        continue
                    s = plausible(st)
                    if "state" in path.lower() or "proprio" in path.lower():
                        s -= 0.05
                    if best is None or s < best[0]:
                        best = (s, path, lay, st)
            if best is not None and best[0] < 5.0:
                _, self.state_path, self.layout, st = best
                log("state layout", self.layout, "path", self.state_path, "score", round(best[0], 3))
                return st
            named = find_named_arm_state(js)
            if named:
                self.layout = "named"
                log("state layout named dict")
                return named
            return None
        if self.layout == "named":
            named = find_named_arm_state(js)
            return named or None
        for path, v in cands:
            if path == self.state_path:
                return self._split(v)
        for path, v in cands:
            if "state" in path.lower():
                return self._split(v)
        if cands:
            return self._split(cands[0][1])
        named = find_named_arm_state(js)
        return named or None

    def _split(self, v):
        if isinstance(self.layout, dict):
            v = np.asarray(v, float)
            out = {}
            for arm, (p, r, g) in self.layout.items():
                out[arm] = (v[p], v[r], float(v[g]))
            return out
        return split_state(v, self.layout)

    def _ingest(self, reply, where):
        js = reply_json(reply)
        flags = find_flags(js)
        self.last_flags = flags
        for k in ("remaining_steps", "steps_remaining", "remaining"):
            v = _find_num(js, k)
            if v is not None:
                self.remaining = v
                break
        if any(v for k, v in flags.items() if k in SUCCESS_KEYS):
            if self.steps > 0:
                self.success = True
                self.ended = True
                log("SUCCESS flag at", where, flags)
            elif not self.warned_flag:
                self.warned_flag = True
                log("success-like flag true before any step (ignored)", where, flags)
        if any(v for k, v in flags.items() if k in ENDED_KEYS):
            self.ended = True
            log("episode ended flag at", where, flags)
        try:
            st = self._parse_state(js)
        except Exception as e:
            st = None
            log("state parse error", repr(e))
        if st is not None:
            self.state = st
            self.fresh = True
        return js

    def detect_layout(self):
        try:
            r = self.ctx.call("rmbench_status")
            js = reply_json(r)
            log("status:", json.dumps(js)[:3000])
            self._ingest(r, "status")
            names = _find_name_list(js)
            if names is not None:
                spec = layout_from_names(names)
                if spec is not None:
                    self.layout = spec
                    log("layout from names", names)
        except Exception as e:
            log("rmbench_status failed", repr(e))

    def observe(self):
        r = self.ctx.call("rmbench_observe")
        js = self._ingest(r, "observe")
        if self.calls == 0:
            try:
                log("observe json:", json.dumps(_strip(js))[:4000])
            except Exception:
                pass
        self.calls += 1
        if self.ended:
            raise EpisodeOver()
        return self.state

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(max(-1.0, min(1.0, x))) for x in row] for row in rows]
        for i in range(0, len(rows), MAX_ROWS):
            chunk = rows[i:i + MAX_ROWS]
            if self.remaining is not None and self.remaining <= 0:
                self.ended = True
                raise EpisodeOver()
            if self.remaining is not None and len(chunk) > self.remaining:
                chunk = chunk[:int(self.remaining)]
            try:
                r = self.ctx.call("rmbench_step", actions=chunk)
            except RuntimeError as e:
                msg = str(e).lower()
                log("step error", str(e)[:500])
                if "ended" in msg or "no interactive" in msg or "finished" in msg or "limit" in msg:
                    self.ended = True
                    raise EpisodeOver()
                raise
            self.steps += len(chunk)
            if self.calls == 0 or self.steps < 25:
                try:
                    log("step json:", json.dumps(_strip(reply_json(r)))[:3000])
                except Exception:
                    pass
            self.calls += 1
            self.fresh = False
            self._ingest(r, f"step{self.steps}")
            if self.ended:
                raise EpisodeOver()
            if not self.fresh and not self.open_loop:
                if not self.warned_obs:
                    log("step reply had no state; using rmbench_observe after steps")
                    self.warned_obs = True
                self.observe()

    def row(self, deltas):
        """deltas: {'left': (dpos3, drot3) or None, 'right': ...} in metres / radians."""
        out = []
        for arm in ("left", "right"):
            d = deltas.get(arm)
            if d is None:
                a = [0.0] * 6
            else:
                dp, dr = d
                a = list(np.asarray(dp) / POS_SCALE) + list(np.asarray(dr) / ROT_SCALE)
            out += a + [self.grip_cmd[arm]]
        return out


def _find_num(obj, key, depth=0):
    if depth > 5:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() == key and isinstance(v, (int, float)) and not isinstance(v, bool):
                return v
        for v in obj.values():
            if isinstance(v, (dict, list)):
                r = _find_num(v, key, depth + 1)
                if r is not None:
                    return r
    elif isinstance(obj, list):
        for v in obj[:20]:
            r = _find_num(v, key, depth + 1)
            if r is not None:
                return r
    return None


def _find_name_list(obj, depth=0):
    if depth > 5:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "state" in str(k).lower() and isinstance(v, list) and len(v) == 14 and all(isinstance(x, str) for x in v):
                return v
            if "state" in str(k).lower() and isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, list) and len(v2) == 14 and all(isinstance(x, str) for x in v2):
                        return v2
        for v in obj.values():
            r = _find_name_list(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj[:20]:
            r = _find_name_list(v, depth + 1)
            if r is not None:
                return r
    return None


def _strip(obj, depth=0):
    """Shorten big arrays for logging."""
    if depth > 6:
        return "..."
    if isinstance(obj, dict):
        return {k: _strip(v, depth + 1) for k, v in list(obj.items())[:40]}
    if isinstance(obj, list):
        if len(obj) > 20:
            return [_strip(v, depth + 1) for v in obj[:5]] + [f"...len={len(obj)}"]
        return [_strip(v, depth + 1) for v in obj]
    if isinstance(obj, str) and len(obj) > 300:
        return obj[:100] + f"...len={len(obj)}"
    return obj


# ---------------- motion ----------------
class Planner:
    def __init__(self, robot):
        self.r = robot
        st = robot.state
        # frame offsets: rotation relative to demo initial poses (robust to tool-frame offsets)
        self.target_R = {}
        self.pos_off = {}
        for arm, (dpos, dq), qt in (("left", DEMO_LEFT_INIT, Q_LEFT_BTN), ("right", DEMO_RIGHT_INIT, Q_RIGHT_WORK)):
            if st is not None:
                p0, r0, _ = st[arm]
                R0 = rotvec_to_mat(r0)
                Rd0 = quat_to_mat(dq)
                Rrel = quat_to_mat(qt) @ Rd0.T
                self.target_R[arm] = Rrel @ R0
                ang = np.linalg.norm(mat_to_rotvec(R0 @ Rd0.T))
                off = np.asarray(p0) - dpos
                self.pos_off[arm] = off if np.linalg.norm(off) > 0.02 else np.zeros(3)
                log(f"{arm} init pos {np.round(p0, 4)} rotvec {np.round(r0, 4)} grip {st[arm][2]:.3f}; "
                    f"rot diff vs demo {ang:.3f} rad; pos offset {np.round(off, 4)} used {np.round(self.pos_off[arm], 4)}")
            else:
                self.target_R[arm] = quat_to_mat(qt)
                self.pos_off[arm] = np.zeros(3)
        # open-loop estimate if state unavailable
        self.est = {}
        for arm, (dpos, dq) in (("left", DEMO_LEFT_INIT), ("right", DEMO_RIGHT_INIT)):
            if st is not None:
                self.est[arm] = (np.asarray(st[arm][0], float), rotvec_to_mat(st[arm][1]))
            else:
                self.est[arm] = (dpos.copy(), quat_to_mat(dq))

    def cur(self, arm):
        st = self.r.state
        if st is not None and not self.r.open_loop:
            return np.asarray(st[arm][0], float), rotvec_to_mat(st[arm][1])
        return self.est[arm]

    def world(self, arm, p):
        return np.asarray(p, float) + self.pos_off[arm]

    def move(self, goals, vmax=0.03, wmax=0.2, tol=0.004, rtol=0.03, max_iter=12, label=""):
        """goals: {arm: (pos_world_nominal, R_target)}; closed loop on measured pose."""
        for it in range(max_iter):
            plan = {}
            nmax = 1
            done = True
            for arm, (p, R) in goals.items():
                pt = self.world(arm, p)
                pc, Rc = self.cur(arm)
                dp = pt - pc
                dr = mat_to_rotvec(R @ Rc.T) if R is not None else np.zeros(3)
                dist, ang = np.linalg.norm(dp), np.linalg.norm(dr)
                if dist > tol or ang > rtol:
                    done = False
                n = max(1, int(math.ceil(max(dist / vmax, ang / wmax))))
                plan[arm] = (dp, dr, n, dist, ang)
                nmax = max(nmax, n)
            if done:
                return True
            nrows = min(nmax, MAX_ROWS)
            rows = []
            for k in range(nrows):
                d = {}
                for arm, (dp, dr, n, dist, ang) in plan.items():
                    if k < n:
                        d[arm] = (dp / n, dr / n)
                    else:
                        d[arm] = None
                rows.append(self.r.row(d))
            if it == 0 or it >= max_iter - 2:
                log(f"move {label} it{it} " + " ".join(
                    f"{a}:d={v[3]:.3f},a={v[4]:.3f}" for a, v in plan.items()) + f" rows={nrows} steps={self.r.steps}")
            if not self.safe_step(rows):
                continue
            if self.r.state is None or self.r.open_loop:
                # dead reckoning
                for arm, (dp, dr, n, dist, ang) in plan.items():
                    m = min(n, nrows)
                    pc, Rc = self.est[arm]
                    self.est[arm] = (pc + dp * m / n, rotvec_to_mat(dr * m / n) @ Rc)
                if nrows >= nmax:
                    return True
        log(f"move {label} not converged after {max_iter} iterations")
        return False

    def safe_step(self, rows):
        """Send rows; on a tool error, re-observe and report False so the caller re-plans."""
        try:
            self.r.step(rows)
            return True
        except EpisodeOver:
            raise
        except Exception as e:
            self.r.errors += 1
            log(f"step failed (#{self.r.errors}): {str(e)[:300]}")
            if self.r.errors > 60:
                raise
            time.sleep(0.5)
            try:
                self.r.observe()
            except EpisodeOver:
                raise
            except Exception as e2:
                log("observe after failure failed", str(e2)[:200])
            return False

    def hold(self, n, label=""):
        rows = [self.r.row({}) for _ in range(n)]
        for _ in range(3):
            if self.safe_step(rows):
                return


def run(ctx):
    r = Robot(ctx)
    r.detect_layout()
    try:
        r.observe()
    except EpisodeOver:
        log("episode already over at start")
        return
    if r.state is None:
        log("WARNING: could not parse state; open-loop mode")
        r.open_loop = True
    P = Planner(r)
    RL, RR = P.target_R["left"], P.target_R["right"]
    bx, by = BUTTON_XY

    # gripper commands: left closed (pressing with fingertips), right open
    r.grip_cmd["left"] = 1.0
    r.grip_cmd["right"] = -1.0

    # 1) both arms up + reorient, then left over button, right above slot row
    pl, _ = P.cur("left")
    pr, _ = P.cur("right")
    pl_n = pl - P.pos_off["left"]
    pr_n = pr - P.pos_off["right"]
    P.move({"left": ((pl_n[0], pl_n[1], 1.0), RL), "right": ((pr_n[0], pr_n[1], 1.0), RR)},
           vmax=0.025, wmax=0.15, tol=0.01, rtol=0.05, max_iter=6, label="lift+rotate")
    P.move({"left": ((bx, by, 1.0), RL), "right": ((SLOT_X[1], -0.15, HOVER_Z), RR)},
           vmax=0.03, wmax=0.15, tol=0.006, rtol=0.04, max_iter=8, label="to-button")
    P.move({"left": ((bx, by, BTN_HOVER_Z), RL)}, vmax=0.02, tol=0.003, rtol=0.03, max_iter=8,
           label="button-hover")
    P.hold(4)

    def press(tag):
        P.move({"left": ((bx, by, BTN_HOVER_Z), RL)}, vmax=0.02, tol=0.004, max_iter=4, label=f"prepress{tag}")
        P.move({"left": ((bx, by, BTN_PRESS_Z), RL)}, vmax=0.015, tol=0.003, max_iter=6, label=f"press{tag}")
        P.hold(3)
        P.move({"left": ((bx, by, BTN_HOVER_Z), RL)}, vmax=0.015, tol=0.004, max_iter=5, label=f"release{tag}")
        P.hold(6)
        pl, _ = P.cur("left")
        log(f"pressed {tag}: left z now {pl[2]:.4f} steps={r.steps} flags={r.last_flags}")

    def pick_place(src, dst, tag):
        sx, sy = src
        dx, dy = dst
        r.grip_cmd["right"] = -1.0
        P.move({"right": ((sx, sy, HOVER_Z), RR)}, vmax=0.035, tol=0.006, max_iter=8, label=f"{tag}-above-src")
        P.move({"right": ((sx, sy, PRE_GRASP_Z), RR)}, vmax=0.03, tol=0.006, max_iter=6, label=f"{tag}-pregrasp")
        P.move({"right": ((sx, sy, GRASP_Z), RR)}, vmax=0.012, tol=0.003, max_iter=8, label=f"{tag}-grasp")
        r.grip_cmd["right"] = 1.0
        P.hold(10)
        g = r.state["right"][2] if r.state is not None else None
        P.move({"right": ((sx, sy, HOVER_Z), RR)}, vmax=0.025, tol=0.015, max_iter=8, label=f"{tag}-lift")
        P.move({"right": ((dx, dy, HOVER_Z), RR)}, vmax=0.03, tol=0.006, max_iter=8, label=f"{tag}-transport")
        P.move({"right": ((dx, dy, RELEASE_Z), RR)}, vmax=0.015, tol=0.003, max_iter=8, label=f"{tag}-lower")
        r.grip_cmd["right"] = -1.0
        P.hold(8)
        P.move({"right": ((dx, dy, HOVER_Z), RR)}, vmax=0.03, tol=0.015, max_iter=6, label=f"{tag}-retreat")
        log(f"{tag} done src={src} dst={dst} grip_after_close={g} steps={r.steps}")

    seq = [("press", "initial")]
    for k, (i, j) in enumerate(SWAPS):
        si, sj = (SLOT_X[i], SLOT_Y), (SLOT_X[j], SLOT_Y)
        buf = (SLOT_X[i], BUFFER_Y)
        seq += [("pp", (si, buf, f"try{k + 1}a")), ("pp", (sj, si, f"try{k + 1}b")),
                ("pp", (buf, sj, f"try{k + 1}c")), ("clear", SLOT_X[j]), ("press", f"try{k + 1}")]
    idx = 0
    errors = 0
    while idx < len(seq) and not r.ended:
        kind, arg = seq[idx]
        try:
            if kind == "press":
                press(arg)
            elif kind == "pp":
                pick_place(*arg)
            elif kind == "clear":
                P.move({"right": ((arg, -0.15, HOVER_Z), RR)}, vmax=0.03, tol=0.01, max_iter=3, label="clear")
            idx += 1
        except EpisodeOver:
            raise
        except Exception:
            errors += 1
            log(f"error in step {idx} {kind} {arg} (#{errors})", traceback.format_exc())
            if errors > 8:
                log("too many errors, stopping")
                return
            time.sleep(1.0)
            try:
                r.observe()
            except EpisodeOver:
                raise
            except Exception:
                log("observe after error failed", traceback.format_exc())
            # a pick-place that failed mid-way is retried from its start (gripper re-opens above src)
    log("sequence finished; steps", r.steps, "ended", r.ended, "success", r.success)
    for _ in range(3):
        if r.ended:
            break
        P.hold(10)


def main(ctx):
    log(VERSION, "start")
    t0 = time.time()
    try:
        run(ctx)
    except EpisodeOver:
        log("episode over")
    except Exception:
        log("FATAL", traceback.format_exc())
    log(VERSION, "end", f"{time.time() - t0:.1f}s")
