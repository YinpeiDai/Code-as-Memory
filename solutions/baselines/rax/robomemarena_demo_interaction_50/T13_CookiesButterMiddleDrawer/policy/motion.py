"""Closed-loop pose servo on top of arena_step."""
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from perception import parse_reply

POS_SCALE = 0.05
ROT_SCALE = 0.5
K_TRACK = 0.25   # fraction of the commanded position delta realised per step (measured ~0.2-0.36)
K_ROT = 0.20     # rotation: steady 0.049 rad/step at a=0.5 (calib ep6)
GAIN = 0.6       # fraction of remaining error to cover per call
KI = 0.7         # integral gain (m of extra target offset per m of error per call)

R_DOWN = Rot.from_rotvec([np.pi, 0.0, 0.0])
R_HANDLE = Rot.from_rotvec([1.5 * np.pi, 0.0, 0.0])  # gripper pointing +y (demo tcp rx=4.712)


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.state = None
        self.meta = None
        self.last_reply = None
        self.steps = 0
        self.ended = False
        self.remaining = None
        self.t_calls = 0.0
        self.n_calls = 0
        self.deadline = None

    def _ingest(self, reply):
        meta, _ = parse_reply(reply)
        self.last_reply = reply
        self.meta = meta
        if "state" in meta:
            self.state = np.array(meta["state"], dtype=float)
        lim = meta.get("episode_limits") or {}
        if "remaining_episode_steps" in lim:
            self.remaining = lim["remaining_episode_steps"]
        if meta.get("episode_ended"):
            self.ended = True
        return meta

    def observe(self):
        r = self.ctx.call("arena_observe")
        return self._ingest(r)

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        if self.deadline is not None and time.time() > self.deadline:
            self.log("wall deadline reached; stopping")
            self.ended = True
            raise EpisodeEnded()
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        if self.remaining is not None:
            rows = rows[: max(0, self.remaining)]
            if not rows:
                self.ended = True
                raise EpisodeEnded()
        t0 = time.time()
        r = self.ctx.call("arena_step", actions=rows)
        self.t_calls += time.time() - t0
        self.n_calls += 1
        self.steps += len(rows)
        meta = self._ingest(r)
        if self.ended:
            raise EpisodeEnded()
        return meta

    # --- state helpers
    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def rot(self):
        return Rot.from_rotvec(self.state[3:6])

    @property
    def gap(self):
        return float(self.state[6] - self.state[7])

    def rot_err(self, R_t):
        return (R_t * self.rot.inv()).as_rotvec()

    def move_to(self, target, R_t, grip, tol=0.004, rtol=0.03, max_steps=200,
                vmax=1.0, chunk=8, final_chunk=3, gain=None, **_):
        """Servo to target pose holding gripper command grip (-1/1).
        Velocity model: per step the arm moves about K_TRACK * a * scale. Each call sends
        identical rows that should cover GAIN of the remaining error."""
        target = np.asarray(target, dtype=float)
        g = GAIN if gain is None else gain
        used = 0
        prev = None
        stall = 0
        integ = np.zeros(3)
        while used < max_steps:
            e = target - self.pos
            er = self.rot_err(R_t)
            en, ern = np.linalg.norm(e), np.linalg.norm(er)
            if en < tol and ern < rtol:
                return en
            if prev is not None:
                if (prev[0] - en) < 0.0015 and (prev[1] - ern) < 0.01:
                    stall += 1
                    if stall >= 4:
                        self.log(f"move_to stalled at {self.pos.round(3)} err {en:.4f} rerr {ern:.3f} target {target.round(3)}")
                        return en
                else:
                    stall = 0
            prev = (en, ern)
            if en > 0.06 or ern > 0.3:
                n = chunk
            elif en > 0.015 or ern > 0.08:
                n = max(final_chunk, chunk // 2)
            else:
                n = final_chunk
            n = int(min(n, max_steps - used))
            if en < 0.02:
                # integral action: overcome static friction when close to target
                integ = np.clip(integ + KI * e, -0.02, 0.02)
            dp = g * e / (POS_SCALE * K_TRACK * n) + integ / POS_SCALE
            sp = np.max(np.abs(dp))
            if sp > vmax:
                dp = dp * vmax / sp
            dr = g * er / (ROT_SCALE * K_ROT * n)
            sr = np.max(np.abs(dr))
            if sr > 1.0:
                dr = dr / sr
            row = list(dp) + list(dr) + [grip]
            self.step([row] * n)
            used += n
        return float(np.linalg.norm(target - self.pos))

    def hold(self, grip, n, R_t=None):
        """Keep pose (zero deltas) for n steps with gripper command grip."""
        row = [0.0] * 6 + [grip]
        self.step([row] * n)

    def linear(self, target, R_t, grip, speed=0.01, tol=0.004, max_steps=300, chunk=6, settle=True):
        """Move along the straight line to target at about `speed` m/step (velocity command
        along the line plus correction toward it), then settle with move_to."""
        target = np.asarray(target, dtype=float)
        start = self.pos
        L = target - start
        dist = np.linalg.norm(L)
        used = 0
        if dist > 1e-6:
            u = L / dist
            while used < max_steps:
                p = self.pos
                s_along = np.dot(p - start, u)
                remaining = dist - s_along
                if remaining < max(0.012, 2.5 * speed):
                    break
                n = int(min(chunk, max_steps - used, max(1, remaining / speed)))
                v = u * speed
                perp = (start + u * s_along) - p
                dp = v / (POS_SCALE * K_TRACK) + 0.5 * perp / (POS_SCALE * K_TRACK * n)
                dp = np.clip(dp, -1, 1)
                er = self.rot_err(R_t)
                dr = 0.7 * er / (ROT_SCALE * K_ROT * n)
                sr = np.max(np.abs(dr))
                if sr > 1.0:
                    dr = dr / sr
                self.step([list(dp) + list(dr) + [grip]] * n)
                used += n
        if not settle:
            return float(np.linalg.norm(target - self.pos))
        return self.move_to(target, R_t, grip, tol=tol, max_steps=max(20, max_steps - used),
                            chunk=4, final_chunk=2)
