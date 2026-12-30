"""Robot wrapper: state parsing, chunked closed-loop pose control, logging."""
import json
import math
import os
import time

import cb_geom as geom
import cb_mcpio as mcpio

ARMS = ("left", "right")
POS_SCALE = 0.05   # m per unit action
ROT_SCALE = 0.5    # rad per unit action
DEMO_HOME = {"left": [-0.2979, -0.3138, 0.9420], "right": [0.3064, -0.3128, 0.9410]}
DEMO_HOME_Q = {"left": (0.7000, 0.0, 0.0, 0.7141), "right": (0.7036, 0.0, 0.0, 0.7106)}

OUT_DIR = "/workspace/output"


class Log:
    def __init__(self, name="controller_log.txt"):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, name), "a")
        except Exception:
            self.f = None

    def __call__(self, *args):
        msg = "[%7.1fs] " % (time.time() - self.t0) + " ".join(str(a) for a in args)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(msg + "\n")
                self.f.flush()
            except Exception:
                pass

    def dump(self, name, obj):
        try:
            with open(os.path.join(OUT_DIR, name), "w") as fh:
                json.dump(obj, fh, indent=1, default=str)
        except Exception as e:
            self(f"dump {name} failed: {e}")


def strip_images(reply):
    try:
        out = dict(reply)
        out["content"] = [
            (dict(b, data="<%d b64 chars>" % len(b.get("data", ""))) if isinstance(b, dict) and b.get("data") else b)
            for b in reply.get("content", [])]
        return out
    except Exception:
        return str(reply)[:2000]


# ------------------------------------------------------------------ state parsing
def _numlists(meta):
    out = []
    for path, v in mcpio.walk(meta):
        if isinstance(v, list) and v and all(mcpio.is_num(x) for x in v):
            out.append((path, [float(x) for x in v]))
    return out


def _path_str(path):
    return "/".join(str(p) for p in path).lower()


def _orient_to_mat(o):
    if len(o) == 3:
        return geom.rotvec_to_mat(o)
    if len(o) == 4:
        # decide wxyz vs xyzw: home orientation is ~(0.7,0,0,0.71) wxyz
        if abs(o[0]) > 0.3 or abs(o[3]) < 0.3:
            return geom.quat_wxyz_to_mat(o)
        return geom.quat_wxyz_to_mat((o[3], o[0], o[1], o[2]))
    raise ValueError("orientation length")


FLAT_LAYOUTS = {
    # name: (Lpos, Lrot, Lgrip, Rpos, Rrot, Rgrip) start indices
    "A_per_arm": (0, 3, 6, 7, 10, 13),
    "B_pos_rot_then_grips": (0, 3, 12, 6, 9, 13),
    "C_pos_pos_rot_rot": (0, 6, 12, 3, 9, 13),
}


def parse_flat14(v, layout):
    lp, lr, lg, rp, rr, rg = FLAT_LAYOUTS[layout]
    return {"left": (v[lp:lp + 3], v[lr:lr + 3], v[lg]), "right": (v[rp:rp + 3], v[rr:rr + 3], v[rg])}


def parse_state(meta, layout_hint=None):
    """Return ({arm: (pos3, orient, grip)}, layout_name) or (None, None)."""
    nls = _numlists(meta)
    # 1) flat 14-vector, preferring 'state' paths
    cands = [(p, v) for p, v in nls if len(v) == 14]

    def _prio(pv):
        ps = _path_str(pv[0])
        bad = any(k in ps for k in ("action", "target", "command", "cmd", "delta", "layout", "limit"))
        good = any(k in ps for k in ("state", "proprio", "qpos", "obs"))
        return (2 if bad else 0) + (0 if good else 1)
    def _plausible(v, layout):
        st = parse_flat14(v, layout)
        lp, rp = st["left"][0], st["right"][0]
        if any(abs(x) > 3.0 for x in v):
            return False
        if len(set(round(abs(x), 4) for x in v)) <= 3:      # e.g. bounds lists of +-1
            return False
        if geom.norm(geom.sub(lp, rp)) < 0.05:
            return False
        for a in ARMS:
            g = st[a][2]
            if not (-0.2 <= g <= 1.5):
                return False
        return True

    flat_choice = None
    if cands:
        cands_sorted = sorted(enumerate(cands), key=lambda iv: (_prio(iv[1]), -iv[0]))
        for _, (p, v) in cands_sorted:
            if layout_hint in FLAT_LAYOUTS:
                if _plausible(v, layout_hint):
                    return parse_flat14(v, layout_hint), layout_hint
                continue
            best, bs = None, 1e9
            for name in FLAT_LAYOUTS:
                if not _plausible(v, name):
                    continue
                st = parse_flat14(v, name)
                sc = sum(geom.norm(geom.sub(st[a][0], DEMO_HOME[a])) for a in ARMS)
                if sc < bs:
                    best, bs = name, sc
            if best is not None:
                flat_choice = (parse_flat14(v, best), best)
                break
    if flat_choice is not None:
        return flat_choice
    # 2) per-arm structures
    res = {}
    for arm in ARMS:
        armlists = [(p, v) for p, v in nls if arm in _path_str(p) and "action" not in _path_str(p)]
        seven = [(p, v) for p, v in armlists if len(v) == 7]
        if seven:
            v = seven[0][1]
            res[arm] = (v[0:3], v[3:6], v[6])
            continue
        eight = [(p, v) for p, v in armlists if len(v) == 8]
        if eight:
            v = eight[0][1]
            res[arm] = (v[0:3], v[3:7], v[7])
            continue
        pos = rot = grip = None
        for p, v in armlists:
            ps = _path_str(p)
            if len(v) == 3 and pos is None and ("pos" in ps or "xyz" in ps or "trans" in ps):
                pos = v
            elif len(v) in (3, 4) and rot is None and any(k in ps for k in ("rot", "axis", "orient", "quat", "aa")):
                rot = v
            elif len(v) == 6 and pos is None and rot is None and "joint" not in ps:
                pos, rot = v[:3], v[3:]
            elif len(v) == 1 and grip is None and "grip" in ps:
                grip = v[0]
        if grip is None:
            for path, val in mcpio.walk(meta):
                ps = _path_str(path)
                if arm in ps and "grip" in ps and mcpio.is_num(val):
                    grip = float(val)
                    break
        if pos is not None and rot is not None:
            res[arm] = (pos, rot, grip if grip is not None else float("nan"))
    if len(res) == 2:
        return res, "per_arm"
    return None, None


# ------------------------------------------------------------------ robot
class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.layout = None
        self.pos = {}
        self.R = {}
        self.grip = {}
        self.home_pos = {}
        self.home_R = {}
        self.offset_mode = {a: "none" for a in ARMS}
        self.offset = {a: [0.0, 0.0, 0.0] for a in ARMS}
        self.rot_mode = "world"
        self.rot_mode_checked = False
        self.ended = False
        self.task_complete = False
        self.steps = 0
        self.step_limit = None
        self.last_meta = {}
        self.last_reply = None
        self.grip_cmd = {a: -1.0 for a in ARMS}
        self.calls = 0
        self.dumped_step = False
        self.lin_gain = {a: 1.0 for a in ARMS}
        self.rot_gain = {a: 1.0 for a in ARMS}

    # -------------------------------------------------- io
    def _update(self, reply, source):
        self.last_reply = reply
        meta = mcpio.first_json(reply)
        self.last_meta = meta
        for k in ("episode_ended", "ended", "done", "terminated", "truncated"):
            b = mcpio.find_bool(meta, [k])
            if b:
                self.ended = True
        tc = mcpio.find_bool(meta, ["task_complete", "success", "task_success"])
        if tc:
            self.task_complete = True
        st, lay = parse_state(meta, self.layout)
        if st is None:
            return False
        if self.layout is None:
            self.layout = lay
            self.log("state layout:", lay)
        for a in ARMS:
            p, o, g = st[a]
            self.pos[a] = list(p)
            try:
                self.R[a] = _orient_to_mat(list(o))
            except Exception:
                pass
            self.grip[a] = g
        return True

    def observe(self):
        for attempt in range(3):
            try:
                reply = self.ctx.call("rmbench_observe")
                self.calls += 1
                self._update(reply, "observe")
                return reply
            except Exception as e:
                self.log("observe failed:", e)
                time.sleep(0.5)
        return None

    def status(self):
        try:
            reply = self.ctx.call("rmbench_status")
            return mcpio.first_json(reply)
        except Exception as e:
            self.log("rmbench_status failed:", e)
            return {}

    def send(self, rows):
        if self.ended or not rows:
            return False
        clean = []
        for r in rows:
            r = [max(-1.0, min(1.0, float(x))) for x in r]
            if any(math.isnan(x) for x in r):
                r = [0.0 if math.isnan(x) else x for x in r]
            clean.append([round(x, 5) for x in r])
        for attempt in range(3):
            try:
                reply = self.ctx.call("rmbench_step", actions=clean)
                self.calls += 1
                self.steps += len(clean)
                if not self.dumped_step:
                    self.log.dump("first_step_reply.json", strip_images(reply))
                    self.dumped_step = True
                ok = self._update(reply, "step")
                if not ok:
                    self.observe()
                return True
            except Exception as e:
                self.log("step failed:", e)
                if "ended" in str(e).lower() or "no interactive" in str(e).lower():
                    self.ended = True
                    return False
                time.sleep(0.5)
                self.observe()
        return False

    # -------------------------------------------------- frames
    def init_frames(self):
        """Record home poses and decide the position-offset model per arm."""
        for a in ARMS:
            self.home_pos[a] = list(self.pos[a])
            self.home_R[a] = self.R[a]
            off = geom.sub(self.pos[a], DEMO_HOME[a])
            d = geom.norm(off)
            if d < 0.015:
                self.offset_mode[a] = "none"
            elif d < 0.08:
                self.offset_mode[a] = "body"
                self.offset[a] = geom.matvec(geom.transpose(self.R[a]), off)
            else:
                self.offset_mode[a] = "world"
                self.offset[a] = off
            demo_R = geom.quat_wxyz_to_mat(DEMO_HOME_Q[a])
            self.log(f"{a}: home={['%.4f' % x for x in self.pos[a]]} off={d:.4f} mode={self.offset_mode[a]} "
                     f"rot_vs_demo={geom.rot_angle(self.R[a], demo_R):.3f}rad grip={self.grip.get(a)}")

    def to_meas(self, arm, p_world, R_rel):
        """World-frame target (demo frame) + rotation relative to home -> measured-frame target."""
        R_t = geom.matmul(R_rel, self.home_R[arm])
        if self.offset_mode[arm] == "none":
            p = list(p_world)
        elif self.offset_mode[arm] == "body":
            p = geom.add(p_world, geom.matvec(R_t, self.offset[arm]))
        else:
            p = geom.add(p_world, self.offset[arm])
        return p, R_t

    def world_pos(self, arm):
        """Current EE position expressed in the demo/world frame (inverse of to_meas)."""
        p = self.pos[arm]
        if self.offset_mode[arm] == "body":
            return geom.sub(p, geom.matvec(self.R[arm], self.offset[arm]))
        if self.offset_mode[arm] == "world":
            return geom.sub(p, self.offset[arm])
        return list(p)

    def rot_err(self, R_t, R_c):
        if self.rot_mode == "world":
            return geom.rot_err_world(R_t, R_c)
        return geom.rot_err_body(R_t, R_c)

    # -------------------------------------------------- motion
    def move(self, targets, max_lin=0.025, max_ang=0.15, tol_lin=0.004, tol_ang=0.035,
             max_steps=90, chunk=8, label=""):
        """targets: {arm: (pos_meas, R_meas) or None (hold)}. Gripper from self.grip_cmd.

        Chunked closed loop: each chunk spreads the remaining error over equal rows
        (host targets measured pose + delta each step), then re-measures. A per-arm
        tracking gain, estimated online, compensates an arm that covers only part of
        each commanded delta per step."""
        used = 0
        integ = {a: [0.0, 0.0, 0.0] for a in ARMS}
        best = None
        stall = 0
        lin = ang = -1.0
        while used < max_steps and not self.ended:
            errs = {}
            for a in ARMS:
                if targets.get(a) is None:
                    errs[a] = ([0.0] * 3, [0.0] * 3)
                    continue
                p_t, R_t = targets[a]
                errs[a] = (geom.sub(p_t, self.pos[a]), self.rot_err(R_t, self.R[a]))
            lin = max(geom.norm(errs[a][0]) for a in ARMS)
            ang = max(geom.norm(errs[a][1]) for a in ARMS)
            if lin <= tol_lin and ang <= tol_ang:
                self.log(f"move[{label}] ok in {used} steps lin={lin:.4f} ang={ang:.3f}")
                return True
            metric = lin + 0.1 * ang
            if best is None or metric < best - max(0.0008, 0.1 * best):
                best, stall = metric, 0
            else:
                stall += 1
                if stall >= 4:
                    self.log(f"move[{label}] stalled after {used} steps lin={lin:.4f} ang={ang:.3f}")
                    return False
            fine = lin < 0.015 and ang < 0.1
            rows_needed = {}
            for a in ARMS:
                e, w = errs[a]
                if fine and geom.norm(e) > tol_lin:
                    integ[a] = geom.add(integ[a], geom.scale(e, 0.5))
                    n_i = geom.norm(integ[a])
                    if n_i > 0.012:
                        integ[a] = geom.scale(integ[a], 0.012 / n_i)
                rows_needed[a] = max(1, int(math.ceil(max(geom.norm(e) / max_lin, geom.norm(w) / max_ang) - 1e-9)))
            n = min(max(rows_needed.values()), chunk if not fine else 2, max_steps - used)
            n = max(n, 1)
            check_rot = (not self.rot_mode_checked) and ang > 0.3
            ang_before = {a: geom.norm(errs[a][1]) for a in ARMS}
            pos_before = {a: list(self.pos[a]) for a in ARMS}
            cmd_p = {a: [0.0, 0.0, 0.0] for a in ARMS}
            cmd_w = {a: 0.0 for a in ARMS}
            rows = []
            for i in range(n):
                row = []
                for a in ARMS:
                    e, w = errs[a]
                    na = rows_needed[a]
                    if i < na:
                        gl = 1.0 if fine else self.lin_gain[a]
                        gr = 1.0 if (fine or not self.rot_mode_checked) else self.rot_gain[a]
                        dp = geom.scale(e, gl / na)
                        dw = geom.scale(w, gr / na)
                        if i == 0 and fine:
                            dp = geom.add(dp, integ[a])
                    else:
                        dp, dw = [0.0] * 3, [0.0] * 3
                    up = [max(-1.0, min(1.0, x / POS_SCALE)) for x in dp]
                    uw = [max(-1.0, min(1.0, x / ROT_SCALE)) for x in dw]
                    cmd_p[a] = geom.add(cmd_p[a], [x * POS_SCALE for x in up])
                    cmd_w[a] += geom.norm([x * ROT_SCALE for x in uw])
                    row += up + uw + [self.grip_cmd[a]]
                rows.append(row)
            commanded_ang = max(geom.norm(errs[a][1]) * min(n, rows_needed[a]) / rows_needed[a] for a in ARMS)
            if not self.send(rows):
                if self.ended:
                    return False
                stall += 1
                continue
            used += n
            # online tracking-gain estimate (coarse phase only)
            if not fine:
                for a in ARMS:
                    C = cmd_p[a]
                    if geom.norm(C) > 0.015:
                        A = geom.sub(self.pos[a], pos_before[a])
                        alpha = sum(x * y for x, y in zip(A, C)) / (geom.norm(C) ** 2)
                        if alpha > 0.05:
                            g = max(1.0, min(2.0, 1.0 / alpha))
                            self.lin_gain[a] = 0.5 * self.lin_gain[a] + 0.5 * g
                    if self.rot_mode_checked and cmd_w[a] > 0.2 and targets.get(a) is not None:
                        aft = geom.norm(self.rot_err(targets[a][1], self.R[a]))
                        alpha = (ang_before[a] - aft) / cmd_w[a]
                        if alpha > 0.05:
                            g = max(1.0, min(2.0, 1.0 / alpha))
                            self.rot_gain[a] = 0.5 * self.rot_gain[a] + 0.5 * g
            if check_rot and commanded_ang > 0.25:
                ang_after = 0.0
                for a in ARMS:
                    if targets.get(a) is not None:
                        ang_after = max(ang_after, geom.norm(self.rot_err(targets[a][1], self.R[a])))
                progress = max(ang_before.values()) - ang_after
                self.log(f"rot-mode check ({self.rot_mode}): before={max(ang_before.values()):.3f} "
                         f"after={ang_after:.3f} commanded={commanded_ang:.3f}")
                if progress < 0.3 * commanded_ang:
                    self.rot_mode = "body" if self.rot_mode == "world" else "world"
                    self.log("switching rotation mode to", self.rot_mode)
                    best, stall = None, 0
                else:
                    self.rot_mode_checked = True
        self.log(f"move[{label}] budget used ({used} steps) lin={lin:.4f} ang={ang:.3f}")
        return False

    def hold(self, n, targets=None):
        """Send n rows that keep the pose (small corrections toward targets if given)."""
        rows = []
        for i in range(n):
            row = []
            for a in ARMS:
                dp, dw = [0.0] * 3, [0.0] * 3
                if i == 0 and targets and targets.get(a) is not None and a in self.pos:
                    p_t, R_t = targets[a]
                    e = geom.sub(p_t, self.pos[a])
                    if geom.norm(e) < 0.02:
                        dp = e
                row += [x / POS_SCALE for x in dp] + [x / ROT_SCALE for x in dw] + [self.grip_cmd[a]]
            rows.append(row)
        return self.send(rows)
