"""Robot wrapper: observe, step, pixel->position, closed-loop moves."""
import math
import time
import traceback

import numpy as np

from geom import rotvec_to_mat, mat_to_rotvec, unit
from ipio import Reply, log, save_raw, extract_state, extract_flags, find_key, walk, numlist, decode_image, is_num

POS_SCALE = 0.05
ROT_SCALE = 0.5


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, deadline):
        self.ctx = ctx
        self.deadline = deadline
        self.state = None
        self.ended = False
        self.complete = False
        self.remaining = None
        self.steps = 0
        self.grip_cmd = -1.0
        self.rot_mode = "world"
        self.tsign = np.ones(3)
        self.tcp_d = 0.0  # reported point = tcp - d * approach  (tcp = rep + d*z)
        self.last_obs = None
        self.instruction = None
        self.n_calls = 0
        self.Rcorr = np.eye(3)
        self.pos_off = np.zeros(3)
        self.pix_times = []
        self.sid_mode = None
        self.max_steps_seen = None

    # ------------------------------------------------------------ raw calls
    def call(self, tool, **args):
        self.n_calls += 1
        res = self.ctx.call(tool, **args)
        rep = Reply(res)
        save_raw(tool, rep.all_text)
        return rep

    def _update(self, rep):
        st = extract_state(rep.meta)
        if st is not None:
            self.state = st
        e, c, r = extract_flags(rep.meta)
        self.ended = self.ended or e
        self.complete = self.complete or c
        if r is not None:
            self.remaining = r
        if self.instruction is None:
            ins = find_key(rep.meta, ["instruction", "task_instruction", "language_instruction", "prompt"], (str,))
            if ins:
                self.instruction = ins
        return st

    def time_left(self):
        return self.deadline - time.time()

    def check_alive(self):
        if self.ended or self.complete:
            raise EpisodeOver("ended=%s complete=%s" % (self.ended, self.complete))
        if self.time_left() < 0:
            raise EpisodeOver("deadline")
        if self.remaining is not None and self.remaining <= 0:
            raise EpisodeOver("no steps left")

    def observe(self):
        rep = self.call("plus_observe")
        self._update(rep)
        obs = {"meta": rep.meta, "images": rep.images, "step_id": None, "rgb": {}}
        sid = find_key(rep.meta, ["step_id", "observation_step_id", "obs_step_id", "step"], (int,))
        obs["step_id"] = sid
        # decode images and assign cameras
        decoded = []
        for b64, mime in rep.images:
            try:
                decoded.append(decode_image(b64))
            except Exception as ex:
                decoded.append(None)
        rgbs = [a for a in decoded if a is not None and a.ndim == 3 and a.shape[2] >= 3 and a.dtype == np.uint8]
        names = self._camera_order(rep.meta)
        if len(rgbs) >= 2:
            if names and len(names) >= 2:
                for nm, a in zip(names, rgbs):
                    obs["rgb"][nm] = a[:, :, :3]
            if "front" not in obs["rgb"]:
                obs["rgb"]["front"] = rgbs[0][:, :, :3]
            if "wrist" not in obs["rgb"]:
                obs["rgb"]["wrist"] = rgbs[1][:, :, :3]
        elif len(rgbs) == 1:
            obs["rgb"]["front"] = rgbs[0][:, :, :3]
        self.last_obs = obs
        return obs

    def _camera_order(self, meta):
        try:
            for path, v in walk(meta):
                if isinstance(v, list) and len(v) >= 2:
                    if all(isinstance(x, str) for x in v):
                        low = [x.lower() for x in v]
                        if any("front" in x for x in low) and any("wrist" in x for x in low):
                            return ["front" if "front" in x else ("wrist" if "wrist" in x else x) for x in low]
                    if all(isinstance(x, dict) for x in v):
                        nm = []
                        for x in v:
                            c = x.get("camera") or x.get("name") or x.get("label")
                            nm.append(str(c).lower() if c else "")
                        if any("front" in x for x in nm) and any("wrist" in x for x in nm):
                            kinds = [str(x.get("kind", x.get("type", ""))).lower() for x in v]
                            res = []
                            for n_, k_ in zip(nm, kinds):
                                if "depth" in k_ or "depth" in n_:
                                    continue
                                res.append("front" if "front" in n_ else ("wrist" if "wrist" in n_ else n_))
                            return res
        except Exception:
            pass
        return None

    def get_state(self):
        if self.state is None:
            self.observe()
        return self.state

    def pose(self):
        st = self.get_state()
        R = rotvec_to_mat(st["aa"]) @ self.Rcorr
        p = st["pos"] + self.pos_off + self.tcp_d * R[:, 2]
        return p, R

    # ------------------------------------------------------------ stepping
    def step(self, rows):
        self.check_alive()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None:
            rows = rows[:max(1, self.remaining)]
        rows = rows[:100]
        rep = self.call("plus_step", actions=rows)
        self.steps += len(rows)
        st = self._update(rep)
        if st is None:
            self.observe()
        return rep

    def hold(self, n=1, grip=None):
        if grip is not None:
            self.grip_cmd = grip
        self.step([[0, 0, 0, 0, 0, 0, self.grip_cmd]] * n)

    def gripper(self, g, n=12):
        self.grip_cmd = g
        self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    def make_row(self, dp_world, dr_world, grip=None):
        """dp in metres, dr rotvec in rad (world frame)."""
        g = self.grip_cmd if grip is None else grip
        a = np.asarray(dp_world, float) / POS_SCALE * self.tsign
        r = np.asarray(dr_world, float)
        if self.rot_mode == "body":
            _, R = self.pose()
            r = R.T @ r
        r = r / ROT_SCALE
        return [a[0], a[1], a[2], r[0], r[1], r[2], g]

    def move_to(self, target_p, target_R=None, max_steps=150, tol_p=0.003, tol_r=0.02,
                vmax=0.03, wmax=0.25, chunk=5, label="", stall_check=False):
        """Closed-loop move of the TCP. Returns dict(ok, err_p, err_r, steps, stalled)."""
        target_p = np.asarray(target_p, float)
        used = 0
        hist = []
        stalled = False
        while used < max_steps:
            self.check_alive()
            p, R = self.pose()
            ep = target_p - p
            er = mat_to_rotvec(target_R @ R.T) if target_R is not None else np.zeros(3)
            dp_n, dr_n = np.linalg.norm(ep), np.linalg.norm(er)
            if dp_n < tol_p and dr_n < tol_r:
                return {"ok": True, "err_p": dp_n, "err_r": dr_n, "steps": used, "stalled": False}
            hist.append(p.copy())
            if stall_check and len(hist) >= 4:
                moved = np.linalg.norm(hist[-1] - hist[-4])
                if moved < 0.002 and dp_n > 0.006:
                    stalled = True
                    break
            # number of rows for this chunk
            need = max(dp_n / vmax, dr_n / wmax, 1.0)
            n = int(min(chunk, max(1, math.floor(need))))
            if dp_n < 0.02 and dr_n < 0.1:
                n = 1
            k = max(need, 1.0)
            row = self.make_row(ep / k, er / k)
            self.step([row] * n)
            used += n
        p, R = self.pose()
        ep = np.linalg.norm(target_p - p)
        er = np.linalg.norm(mat_to_rotvec(target_R @ R.T)) if target_R is not None else 0.0
        ok = ep < max(tol_p * 3, 0.01) and er < max(tol_r * 3, 0.06)
        log("move_to %s incomplete: err_p=%.4f err_r=%.3f stalled=%s" % (label, ep, er, stalled))
        return {"ok": ok, "err_p": ep, "err_r": er, "steps": used, "stalled": stalled}

    # ------------------------------------------------------------ perception
    def pix2pos(self, camera, uvs, step_id=None, radius=0):
        """uvs: list of (u,v). Returns list of np.array(3) or None."""
        out = []
        if step_id is None and self.last_obs is not None:
            step_id = self.last_obs.get("step_id")
        fails = 0
        for i in range(0, len(uvs), 32):
            batch = uvs[i:i + 32]
            sel = [{"camera": camera, "u": float(u), "v": float(v)} for (u, v) in batch]
            pts = None
            for sid in self._sid_candidates(step_id):
                args = {"selections": sel, "depth_window_radius": int(radius), "observation_step_id": int(sid)}
                try:
                    t0 = time.time()
                    rep = self.call("plus_pixel_to_position", **args)
                    self.pix_times.append(time.time() - t0)
                    pts = parse_points(rep.meta, len(batch))
                    self.sid_good = sid
                    break
                except Exception as ex:
                    log("pix2pos error sid=%s: %s" % (sid, repr(ex)[:300]))
                    fails += 1
                    if fails > 6:
                        break
            if pts is None:
                pts = [None] * len(batch)
                if fails > 6:
                    out.extend(pts)
                    out.extend([None] * (len(uvs) - len(out)))
                    return out
            out.extend(pts)
        return out

    def _sid_candidates(self, step_id):
        c = []
        if step_id is not None:
            c.append(step_id)
        if self.last_obs is not None:
            for path, v in walk(self.last_obs.get("meta", {})):
                if path and isinstance(path[-1], str) and "step" in path[-1] and is_num(v) and int(v) == v:
                    if int(v) not in c:
                        c.append(int(v))
        for x in (self.steps, 0):
            if x not in c:
                c.append(x)
        return c[:4]


_POS_KEYS = ["world_position", "position_world", "world", "position", "world_m", "position_m", "xyz", "point",
             "world_point", "p", "point_world", "world_xyz"]


def _point_from(el):
    if el is None:
        return None
    nl = numlist(el, 3)
    if nl is not None:
        return np.array(nl)
    if isinstance(el, dict):
        for k in ("valid", "ok", "has_depth"):
            if k in el and el[k] is False:
                return None
        low = {str(k).lower(): v for k, v in el.items()}
        for k in _POS_KEYS:
            if k in low:
                v = low[k]
                nl = numlist(v, 3)
                if nl is not None:
                    return np.array(nl)
                if isinstance(v, dict) and all(c in v for c in ("x", "y", "z")):
                    return np.array([float(v["x"]), float(v["y"]), float(v["z"])])
        for path, v in walk(el):
            ps = "/".join(str(p) for p in path)
            if "camera" in ps or "origin" in ps or "ray" in ps or "pixel" in ps or "uv" in ps:
                continue
            nl = numlist(v, 3)
            if nl is not None:
                return np.array(nl)
        if all(c in low for c in ("x", "y", "z")) and all(is_num(low[c]) for c in ("x", "y", "z")):
            return np.array([float(low["x"]), float(low["y"]), float(low["z"])])
    return None


def parse_points(meta, n):
    cands = []
    for path, v in walk(meta):
        if isinstance(v, list) and len(v) == n and all((x is None or isinstance(x, (dict, list))) for x in v):
            cands.append((path, v))
    for path, v in cands:
        pts = [_point_from(x) for x in v]
        if any(p is not None for p in pts):
            out = []
            for p in pts:
                if p is not None and (not np.all(np.isfinite(p)) or np.linalg.norm(p) > 20):
                    p = None
                out.append(p)
            return out
    if n == 1:
        p = _point_from(meta)
        return [p]
    return [None] * n
