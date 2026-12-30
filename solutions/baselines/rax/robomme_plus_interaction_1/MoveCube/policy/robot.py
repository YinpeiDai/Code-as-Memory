"""Robot I/O: observation parsing, stepping, back-projection, motion primitives."""
import math
import time

import numpy as np

from util import (reply_json, reply_images, find_key, num_list, flat_nums, is_num, iter_items,
                  aa_to_mat, mat_to_aa, rotz, wrap)

POS_SCALE = 0.05   # m per unit action
ROT_SCALE = 0.5    # rad per unit action
GRIP_OPEN = -1.0
GRIP_CLOSE = 1.0


class Obs:
    def __init__(self):
        self.js = {}
        self.step_id = None
        self.front = None
        self.wrist = None
        self.extra_rgb = []
        self.state = None
        self.instruction = ""
        self.ended = False
        self.complete = False
        self.remaining = None


def parse_state(js, layout=None):
    """Return np.array(8) [x y z ax ay az g1 g2] or None."""
    cand_keys = ["state", "proprio", "proprioception", "proprioceptive_state", "robot_state",
                 "agent_state", "observation_state", "qpos_state"]
    for k, v, _ in iter_items(js):
        if not (isinstance(k, str) and k.lower() in cand_keys):
            continue
        fl = flat_nums(v)
        if fl is not None and len(fl) >= 8:
            return np.array(fl[:8], float)
        if isinstance(v, dict):
            s = parse_state_dict(v)
            if s is not None:
                return s
    s = parse_state_dict(js)
    if s is not None:
        return s
    # any list of exactly 8 numbers
    for k, v, _ in iter_items(js):
        fl = num_list(v, 8)
        if fl is not None:
            return np.array(fl, float)
    return None


def parse_state_dict(d):
    pos = aa = grip = None
    for k, v, _ in iter_items(d, max_depth=3):
        if not isinstance(k, str):
            continue
        kl = k.lower()
        fl = flat_nums(v)
        if fl is None:
            continue
        if pos is None and len(fl) == 3 and any(s in kl for s in ("pos", "xyz", "translation")) \
                and "grip" not in kl and "finger" not in kl:
            pos = fl
        elif aa is None and len(fl) == 3 and any(s in kl for s in ("axis", "aa", "rot", "orient")):
            aa = fl
        elif grip is None and len(fl) in (1, 2) and any(s in kl for s in ("grip", "finger")):
            grip = fl if len(fl) == 2 else [fl[0] / 2, fl[0] / 2]
    if pos is not None and aa is not None:
        if grip is None:
            grip = [0.0, 0.0]
        return np.array(pos + aa + grip, float)
    return None


def parse_obs(reply, layout=None):
    o = Obs()
    js = reply_json(reply)
    o.js = js
    sid = find_key(js, ["step_id", "observation_step_id", "obs_step_id"])
    if is_num(sid):
        o.step_id = int(sid)
    o.state = parse_state(js, layout)
    ins = find_key(js, ["instruction", "task_instruction", "language_instruction"], (str,))
    o.instruction = ins or ""
    e = find_key(js, ["episode_ended"])
    o.ended = bool(e) if isinstance(e, bool) else False
    c = find_key(js, ["task_complete"])
    o.complete = (c is True)
    lim = find_key(js, ["episode_limits"])
    if isinstance(lim, dict):
        for kk in ("remaining_steps", "steps_remaining", "remaining", "remaining_native_steps"):
            if is_num(lim.get(kk)):
                o.remaining = int(lim[kk])
                break
    if o.remaining is None:
        r = find_key(js, ["remaining_steps", "steps_remaining"])
        if is_num(r):
            o.remaining = int(r)
    imgs = reply_images(reply)
    rgb = [im for im in imgs if im["arr"].ndim == 3 and im["arr"].shape[2] == 3]
    front = [im for im in rgb if "front" in im["label"]]
    wrist = [im for im in rgb if "wrist" in im["label"] or "hand" in im["label"]]
    if front:
        o.front = front[-1]["arr"]
    if wrist:
        o.wrist = wrist[-1]["arr"]
    rest = [im for im in rgb if not ("front" in im["label"] or "wrist" in im["label"]
                                     or "hand" in im["label"])]
    if o.front is None or o.wrist is None:
        # order: front, wrist (conditioning frames, if any, come first)
        if o.front is None and o.wrist is None and len(rest) >= 2:
            o.front, o.wrist = rest[-2]["arr"], rest[-1]["arr"]
            o.extra_rgb = [im["arr"] for im in rest[:-2]]
        elif o.front is None and rest:
            o.front = rest[0]["arr"]
            o.extra_rgb = [im["arr"] for im in rest[1:]]
        elif o.wrist is None and rest:
            o.wrist = rest[-1]["arr"]
    o.n_images = len(imgs)
    o.image_modes = [(im["mode"], tuple(im["arr"].shape)) for im in imgs]
    return o


def parse_points(reply, n):
    """Parse plus_pixel_to_position reply into (n,3) array (nan for invalid) and spreads."""
    js = reply_json(reply)
    items = None
    for k in ("points", "results", "positions", "selections", "world_points", "pixels", "_list"):
        v = find_key(js, [k], (list,))
        if isinstance(v, list) and len(v) == n:
            items = v
            break
    if items is None:
        for k, v, _ in iter_items(js):
            if isinstance(v, list) and len(v) == n and v and isinstance(v[0], (dict, list)):
                items = v
                break
    P = np.full((n, 3), np.nan)
    S = np.full(n, np.nan)
    if items is None:
        return P, S
    for i, it in enumerate(items):
        vec = None
        if isinstance(it, list):
            vec = num_list(it, 3)
        elif isinstance(it, dict):
            if it.get("valid") is False or it.get("ok") is False:
                continue
            for kk in ("position", "world", "world_position", "point", "xyz", "position_m",
                       "world_m", "world_xyz", "point_world", "position_world"):
                if kk in it:
                    vec = num_list(flat_nums(it[kk]) or [], 3)
                    if vec is None and isinstance(it[kk], dict):
                        d = it[kk]
                        if all(is_num(d.get(a)) for a in "xyz"):
                            vec = [d["x"], d["y"], d["z"]]
                    if vec is not None:
                        break
            if vec is None and all(is_num(it.get(a)) for a in "xyz"):
                vec = [it["x"], it["y"], it["z"]]
            if vec is None:
                for kk, vv in it.items():
                    if kk in ("u", "v", "pixel", "uv"):
                        continue
                    vec = num_list(vv, 3)
                    if vec is not None:
                        break
            for kk in ("depth_spread_m", "spread", "depth_spread"):
                if is_num(it.get(kk)):
                    S[i] = float(it[kk])
        if vec is not None:
            P[i] = vec
    P[~np.isfinite(P).all(1)] = np.nan
    big = np.nanmax(np.abs(P), axis=1) > 20 if np.isfinite(P).any() else np.zeros(n, bool)
    P[big] = np.nan
    return P, S


class Robot:
    def __init__(self, ctx, log, deadline):
        self.ctx = ctx
        self.log = log
        self.deadline = deadline
        self.obs = None
        self.state = None
        self.ended = False
        self.complete = False
        self.nsteps = 0
        self.remaining = None
        self.ncalls_bp = 0
        self.bp_time = 0.0
        self.ee_off = 0.0
        self.R_ref = None
        self.rot_sign = 1.0
        self.pos_map = np.eye(3)  # commanded -> measured mapping correction (inverse applied)
        self.frame_offset = np.zeros(3)  # ee_state + offset = world (camera) frame
        self.grip_open_val = None
        self.last_grip = GRIP_OPEN

    # ------------------------------------------------------------------ basic I/O
    def time_left(self):
        return self.deadline - time.time()

    def observe(self):
        r = self.ctx.call("plus_observe")
        o = parse_obs(r)
        self._absorb(o)
        self.obs = o
        return o

    def _absorb(self, o):
        if o.state is not None:
            self.state = o.state.copy()
            self.state[:3] = self.state[:3] + self.frame_offset
        if o.ended:
            self.ended = True
        if o.complete:
            self.complete = True
        if o.remaining is not None:
            self.remaining = o.remaining

    def can_act(self):
        return (not self.ended) and self.time_left() > 20 and \
            (self.remaining is None or self.remaining > 0)

    def step(self, rows):
        if not rows or not self.can_act():
            return None
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None:
            rows = rows[:max(1, self.remaining)]
        out = None
        for i in range(0, len(rows), 50):
            chunk = rows[i:i + 50]
            r = self.ctx.call("plus_step", actions=chunk)
            o = parse_obs(r)
            self.nsteps += len(chunk)
            if o.remaining is None and self.remaining is not None:
                self.remaining -= len(chunk)
            self._absorb(o)
            if o.front is not None:
                self.obs_step = o
            out = o
            if self.ended:
                self.log("episode ended after", self.nsteps, "steps; complete=", self.complete)
                break
        if self.state is None or out is None or out.state is None:
            try:
                self.observe()
            except Exception:
                self.log.exc("observe after step")
        return out

    def backproject(self, step_id, cam, uv, radius=0):
        """uv: (N,2) pixel (u=col, v=row). Returns (N,3) world points (nan invalid)."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        P = np.full((len(uv), 3), np.nan)
        for i in range(0, len(uv), 32):
            if self.time_left() < 60:
                self.log("backproject skipped: wall deadline near")
                break
            t0 = time.time()
            ch = uv[i:i + 32]
            sel = [{"camera": cam, "u": float(a), "v": float(b)} for a, b in ch]
            try:
                r = self.ctx.call("plus_pixel_to_position", observation_step_id=int(step_id),
                                  selections=sel, depth_window_radius=int(radius))
                self.ncalls_bp += 1
                self.bp_time = 0.9 * self.bp_time + 0.1 * (time.time() - t0) if self.ncalls_bp > 1 \
                    else time.time() - t0
                p, _ = parse_points(r, len(ch))
                P[i:i + len(ch)] = p
            except Exception as e:
                self.log("backproject error", str(e)[:300])
                if "step" in str(e).lower() and "id" in str(e).lower():
                    raise
        return P

    # ------------------------------------------------------------------ geometry helpers
    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def R(self):
        return aa_to_mat(self.state[3:6])

    @property
    def grip(self):
        return float(np.sum(np.abs(self.state[6:8])))

    def close_yaw(self):
        R = self.R
        return math.atan2(R[1, 1], R[0, 1])

    def init_ref(self):
        R = self.R
        z = R[:, 2]
        if z[2] < -0.9:
            self.R_ref = R.copy()
        else:
            # build a down-pointing frame keeping the closing axis' horizontal direction
            y = R[:, 1].copy()
            y[2] = 0
            if np.linalg.norm(y) < 1e-3:
                y = np.array([0, 1.0, 0])
            y /= np.linalg.norm(y)
            zz = np.array([0, 0, -1.0])
            x = np.cross(y, zz)
            self.R_ref = np.stack([x, y, zz], 1)
        self.yaw_ref = math.atan2(self.R_ref[1, 1], self.R_ref[0, 1])
        self.log("R_ref approach axis", np.round(self.R_ref[:, 2], 3).tolist(),
                 "closing yaw", round(self.yaw_ref, 3))

    def R_des(self, yaw):
        """Down-pointing orientation whose closing axis has world yaw `yaw`."""
        return rotz(yaw - self.yaw_ref) @ self.R_ref

    def rot_delta(self, yaw):
        if yaw is None:
            yaw = self.close_yaw()
        Rd = self.R_des(yaw)
        return mat_to_aa(Rd @ self.R.T)

    # ------------------------------------------------------------------ motion
    def rows_for(self, dpos, drot, grip, n):
        rows = []
        a = np.linalg.solve(self.pos_map, np.asarray(dpos, float)) / POS_SCALE
        r = np.asarray(drot, float) * self.rot_sign / ROT_SCALE
        for _ in range(n):
            rows.append([a[0], a[1], a[2], r[0], r[1], r[2], grip])
        return rows

    def hold(self, n, grip=None):
        g = self.last_grip if grip is None else grip
        self.last_grip = g
        return self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    def gripper(self, g, n=12):
        self.last_grip = g
        # keep orientation corrections small during gripper motion
        self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    def move_to(self, target, yaw=None, grip=None, vmax=0.02, tol=0.004, yaw_tol=0.04,
                max_iter=14, label=""):
        """Closed-loop Cartesian move. Returns dict(ok, err, stalled)."""
        g = self.last_grip if grip is None else grip
        self.last_grip = g
        target = np.asarray(target, float)
        prev_err = None
        prev_rerr = 0.0
        stall = 0
        err = np.inf
        for it in range(max_iter):
            if not self.can_act():
                break
            d = target - self.pos
            err = float(np.linalg.norm(d))
            rv = self.rot_delta(yaw)
            rerr = float(np.linalg.norm(rv))
            if err < tol and rerr < yaw_tol:
                return {"ok": True, "err": err, "rerr": rerr, "stalled": False}
            progress = (prev_err is not None and (prev_err - err > 0.002 or
                                                  (err < tol and prev_rerr - rerr > 0.02)))
            if prev_err is not None and not progress:
                stall += 1
                if stall >= 3:
                    self.log("move_to stall", label, "err", round(err, 4), "rerr", round(rerr, 3))
                    return {"ok": False, "err": err, "rerr": rerr, "stalled": True}
            else:
                stall = 0
            prev_err = err
            prev_rerr = rerr
            n_pos = int(math.ceil(err / vmax)) if err > tol else 0
            n_rot = int(math.ceil(rerr / 0.25)) if rerr > yaw_tol else 0
            n = max(1, min(10, max(n_pos, n_rot)))
            dstep = d / n if err > tol * 0.5 else np.zeros(3)
            if np.linalg.norm(dstep) > vmax:
                dstep = dstep / np.linalg.norm(dstep) * vmax
            rstep = rv / n
            if np.linalg.norm(rstep) > 0.25:
                rstep = rstep / np.linalg.norm(rstep) * 0.25
            self.step(self.rows_for(dstep, rstep, g, n))
        d = target - self.pos if self.state is not None else np.zeros(3)
        err = float(np.linalg.norm(d))
        return {"ok": err < tol * 2, "err": err, "rerr": None, "stalled": False}

    def move_line(self, target, yaw=None, grip=None, step=0.01, label=""):
        """Straight-line motion in small increments (for pushing). Returns progress info."""
        g = self.last_grip if grip is None else grip
        self.last_grip = g
        start = self.pos
        target = np.asarray(target, float)
        total = np.linalg.norm(target - start)
        n_iter = int(math.ceil(total / (step * 4))) + 6
        for _ in range(n_iter):
            if not self.can_act():
                break
            d = target - self.pos
            e = np.linalg.norm(d)
            if e < 0.004:
                break
            n = max(1, min(4, int(math.ceil(e / step))))
            ds = d / max(n, e / step)
            rv = self.rot_delta(yaw) / n
            self.step(self.rows_for(ds, rv, g, n))
        return float(np.linalg.norm(target - self.pos))
