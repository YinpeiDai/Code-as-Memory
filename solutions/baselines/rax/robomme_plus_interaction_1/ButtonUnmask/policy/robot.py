"""Robot wrapper: observe, step, pixel->world queries, motion primitives."""
import json
import math
import time

import numpy as np

import mcpio
from mcpio import log

POS_SCALE = 0.05   # m per unit action
ROT_SCALE = 0.5    # rad per unit action


class EpisodeOver(Exception):
    pass


# ----------------------------------------------------------------------------- rotations
def rotvec_to_mat(v):
    v = np.asarray(v, dtype=float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def mat_to_rotvec(R):
    R = np.asarray(R, dtype=float)
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from diagonal
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ----------------------------------------------------------------------------- robot
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.meta = {}
        self.obs_meta = {}
        self.obs_result = None
        self.step_id = None
        self.steps_sent = 0
        self.ended = False
        self.complete = False
        self.remaining = None
        self.grip = -1.0
        self.R_target = None
        self.cmd_map = np.eye(3)   # maps desired world displacement -> action direction
        self.logged_struct = set()
        self.p2p_ok = None
        self.uv_swap = False
        self.rot_sign = 1.0
        self.t0 = time.time()

    # -- raw calls
    def _note(self, name, meta):
        if name not in self.logged_struct:
            self.logged_struct.add(name)
            try:
                log("STRUCT", name, json.dumps(mcpio.structure(meta), default=str)[:3000])
            except Exception:
                pass

    def _absorb(self, meta):
        st = mcpio.get_state(meta)
        if st is not None:
            self.state = st
        if mcpio.episode_ended(meta):
            self.ended = True
        if mcpio.task_complete(meta):
            self.complete = True
        r = mcpio.remaining_steps(meta)
        if r is not None:
            self.remaining = r
        sid = mcpio.get_step_id(meta)
        if sid is not None:
            self.step_id = sid

    def _check_alive(self, err):
        """After a tool error: refresh episode state; raise EpisodeOver if it ended."""
        log("tool error:", repr(err)[:300])
        txt = repr(err).lower()
        if "ended" in txt or "no interactive episode" in txt or "closed" in txt:
            try:
                st = self.ctx.call("plus_status")
                self._absorb(mcpio.reply_meta(st))
            except Exception:
                pass
            if self.ended or "no interactive episode" in txt:
                self.ended = True
                raise EpisodeOver()

    def observe(self, tries=4):
        last = None
        for k in range(tries):
            try:
                return self._observe()
            except EpisodeOver:
                raise
            except Exception as e:
                last = e
                self._check_alive(e)
                time.sleep(0.3 * (k + 1))
        raise last

    def _observe(self):
        res = self.ctx.call("plus_observe")
        meta = mcpio.reply_meta(res)
        self._note("observe", meta)
        self.obs_meta = meta
        self.obs_result = res
        self._absorb(meta)
        return res, meta

    def status(self):
        try:
            res = self.ctx.call("plus_status")
            meta = mcpio.reply_meta(res)
            self._note("plus_status", meta)
            self._absorb(meta)
            return meta
        except Exception as e:
            log("plus_status failed", repr(e)[:300])
            return {}

    WALL_LIMIT_S = 3900.0   # stop acting well before the 4500 s episode wall limit

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        if time.time() - self.t0 > self.WALL_LIMIT_S:
            log("wall-time guard reached; stopping")
            self.ended = True
            raise EpisodeOver()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        out = None
        for i in range(0, len(rows), 100):
            chunk = rows[i:i + 100]
            res = None
            for k in range(3):
                sid0 = self.step_id
                try:
                    res = self.ctx.call("plus_step", actions=chunk)
                    break
                except Exception as e:
                    self._check_alive(e)
                    time.sleep(0.3 * (k + 1))
                    # did it execute? compare step id from a fresh observation
                    try:
                        self.observe()
                    except EpisodeOver:
                        raise
                    except Exception:
                        pass
                    if self.ended:
                        raise EpisodeOver()
                    if sid0 is not None and self.step_id is not None and self.step_id != sid0:
                        log("step reply lost but executed (step_id %s -> %s)" % (sid0, self.step_id))
                        res = {"content": []}
                        break
            if res is None:
                raise RuntimeError("plus_step failed repeatedly")
            meta = mcpio.reply_meta(res)
            self._note("step", meta)
            self.meta = meta
            self.steps_sent += len(chunk)
            self._absorb(meta)
            out = meta
            if self.ended:
                raise EpisodeOver()
        if mcpio.get_state(out or {}) is None:
            self.observe()
        return out

    # -- pixel to world
    def pixels_to_world(self, cam, uvs, radius=0, step_id=None):
        """uvs: list of (u, v). Returns array (N,3) with NaN for failures."""
        sid = self.step_id if step_id is None else step_id
        out = np.full((len(uvs), 3), np.nan)
        if sid is None:
            return out
        idx = list(range(len(uvs)))

        def run(ids):
            if self.uv_swap:
                sel = [{"camera": cam, "u": float(uvs[j][1]), "v": float(uvs[j][0])} for j in ids]
            else:
                sel = [{"camera": cam, "u": float(uvs[j][0]), "v": float(uvs[j][1])} for j in ids]
            try:
                res = self.ctx.call("plus_pixel_to_position", observation_step_id=int(sid),
                                    selections=sel, depth_window_radius=int(radius))
            except Exception as e:
                if len(ids) > 4:
                    h = len(ids) // 2
                    run(ids[:h])
                    run(ids[h:])
                else:
                    if len(ids) == 1:
                        log("p2p fail", cam, uvs[ids[0]], repr(e)[:200])
                return
            meta = mcpio.reply_meta(res)
            self._note("p2p", meta)
            pts = mcpio.parse_points(meta, len(ids))
            if pts is None:
                if self.p2p_ok is None:
                    log("p2p parse failed", json.dumps(mcpio.structure(meta), default=str)[:1500])
                self.p2p_ok = False
                return
            self.p2p_ok = True
            for j, (xyz, _s) in zip(ids, pts):
                if xyz is not None:
                    out[j] = xyz

        for i in range(0, len(idx), 32):
            run(idx[i:i + 32])
        return out

    # -- state helpers
    @property
    def pos(self):
        return None if self.state is None else self.state[:3].copy()

    @property
    def R(self):
        return None if self.state is None else rotvec_to_mat(self.state[3:6])

    @property
    def fingers(self):
        return None if self.state is None else self.state[6:8].copy()

    def finger_dir(self):
        """World xy direction of finger closing (hand y axis)."""
        R = self.R
        d = R[:, 1].copy()
        d[2] = 0
        n = np.linalg.norm(d)
        return d / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])

    def yaw(self):
        d = self.finger_dir()
        return math.atan2(d[1], d[0])

    def rot_cmd(self, n):
        """Per-row rotation action to reach R_target over n rows."""
        if getattr(self, "rot_disabled", False):
            return [0.0, 0.0, 0.0]
        if self.R_target is None or self.state is None:
            return [0.0, 0.0, 0.0]
        e = mat_to_rotvec(self.R_target @ self.R.T)
        if np.linalg.norm(e) < 0.01:
            return [0.0, 0.0, 0.0]
        r = self.rot_sign * e / max(1, n) / ROT_SCALE
        m = np.max(np.abs(r))
        if m > 0.6:
            r = r * 0.6 / m
        return list(r)

    def hold(self, n, grip=None):
        g = self.grip if grip is None else grip
        self.grip = g
        rows = []
        rc = self.rot_cmd(1)
        for i in range(n):
            rows.append([0, 0, 0] + (rc if i == 0 else [0, 0, 0]) + [g])
        return self.step(rows)

    def set_grip(self, g, n=8):
        return self.hold(n, grip=g)

    def move_to(self, target, max_step=0.03, tol=0.004, max_iter=14, grip=None, log_name=""):
        """Closed-loop move of ee position to target (world). Returns final error (m)."""
        if grip is not None:
            self.grip = grip
        target = np.asarray(target, dtype=float)
        err = None
        for it in range(max_iter):
            if self.state is None:
                self.observe()
            d = target - self.pos
            err = float(np.linalg.norm(d))
            if err < tol:
                break
            n = int(min(12, max(1, math.ceil(err / max_step))))
            per = d / n
            a = self.cmd_map @ per / POS_SCALE
            m = np.max(np.abs(a))
            if m > 1.0:
                a = a / m
            rc = self.rot_cmd(n)
            rows = [list(a) + rc + [self.grip] for _ in range(n)]
            self.step(rows)
        if self.state is not None:
            err = float(np.linalg.norm(target - self.pos))
        if log_name:
            log("move_to %s target=%s pos=%s err=%.4f steps=%d" % (
                log_name, np.round(target, 3), np.round(self.pos, 3), err, self.steps_sent))
        return err

    def rot_err(self):
        if self.R_target is None or self.state is None:
            return 0.0
        return float(np.linalg.norm(mat_to_rotvec(self.R_target @ self.R.T)))

    def rotate_to(self, max_iter=8, tol=0.03):
        best = self.rot_err()
        worse = 0
        for _ in range(max_iter):
            e = mat_to_rotvec(self.R_target @ self.R.T)
            en = float(np.linalg.norm(e))
            if en < tol:
                break
            n = int(min(10, max(1, math.ceil(en / 0.25))))
            rc = self.rot_cmd(n)
            self.step([[0, 0, 0] + rc + [self.grip] for _ in range(n)])
            now = self.rot_err()
            if now > best + 0.05:
                worse += 1
                if worse >= 2:
                    if not getattr(self, "rot_flipped", False):
                        self.rot_flipped = True
                        self.rot_sign = -self.rot_sign
                        log("rotation diverging (err %.2f > best %.2f); flipping rotation sign" % (now, best))
                        worse = 0
                        best = now
                        continue
                    log("rotation diverging again (err %.2f); accepting current orientation" % now)
                    self.R_target = self.R.copy()
                    self.rot_disabled = True
                    break
            else:
                worse = 0
            best = min(best, now)
        return self.rot_err()

    def descend_until_contact(self, z_min, speed=0.008, grip=None, max_steps=40):
        """Lower straight down 1 row per call until measured z stalls or z_min reached.
        Returns (contact_bool, z_at_stop)."""
        if grip is not None:
            self.grip = grip
        stall = 0
        last = self.pos[2]
        xy = self.pos[:2].copy()
        for i in range(max_steps):
            d = np.zeros(3)
            d[2] = -speed
            d[:2] = (xy - self.pos[:2]) * 0.5
            a = self.cmd_map @ d / POS_SCALE
            self.step([list(a) + self.rot_cmd(1) + [self.grip]])
            z = self.pos[2]
            moved = last - z
            last = z
            if i >= 2 and moved < 0.25 * speed:
                stall += 1
                if stall >= 2:
                    return True, z
            else:
                stall = 0
            if z <= z_min:
                return False, z
        return False, self.pos[2]
