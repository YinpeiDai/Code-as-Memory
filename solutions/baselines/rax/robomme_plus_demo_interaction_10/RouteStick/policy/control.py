import json, time
import numpy as np
from perception import decode_obs

def rotvec_to_R(rv):
    rv = np.asarray(rv, float); th = np.linalg.norm(rv)
    if th < 1e-9:
        return np.eye(3)
    k = rv / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx

def R_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: use eigenvector
        w, V = np.linalg.eigh((R + R.T) / 2)
        ax = V[:, np.argmax(w)]
        return ax * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return v * th

def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

RX_PI = np.diag([1.0, -1.0, -1.0])

def R_des(yaw):
    return Rz(yaw) @ RX_PI

def yaw_of(state):
    R = rotvec_to_R(state[3:6])
    return float(np.arctan2(R[1, 0], R[0, 0]))

def tilt_of(state):
    R = rotvec_to_R(state[3:6])
    return float(np.arccos(np.clip(-R[2, 2], -1, 1)))

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx; self.log = log
        self.state = None; self.meta = {}; self.ended = False; self.remaining = None; self.complete = None
        self.G = 0.4; self.Gr = 0.4
        self.nsteps = 0; self.trace = []; self.last_reply = None

    def _upd(self, m):
        if m.get('state') is not None:
            self.state = np.array(m['state'], float)
        self.meta = m
        lim = m.get('episode_limits') or {}
        if lim.get('remaining_episode_steps') is not None:
            self.remaining = int(lim['remaining_episode_steps'])
        tr = m.get('transition') or {}
        if tr.get('steps_remaining') is not None:
            self.remaining = int(tr['steps_remaining'])
        if tr.get('task_complete') is not None:
            self.complete = tr.get('task_complete')
        if m.get('episode_ended') or tr.get('episode_ended'):
            self.ended = True

    def observe(self):
        r = self.ctx.call('plus_observe'); self.last_reply = r
        o = decode_obs(r); self._upd(o['meta'])
        return o

    def pos(self):
        return self.state[:3].copy()

    def yaw(self):
        return yaw_of(self.state)

    def R(self):
        return rotvec_to_R(self.state[3:6])

    def step(self, rows):
        if self.ended:
            return None
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        if self.remaining is not None:
            rows = rows[:max(0, self.remaining)]
        if not rows:
            self.ended = True
            return None
        r = self.ctx.call('plus_step', actions=rows); self.last_reply = r
        m = None
        for b in r.get('content', []):
            if b.get('type') == 'text':
                m = json.loads(b['text']); break
        self._upd(m or {})
        self.nsteps += len(rows)
        self.trace.append([self.nsteps] + self.state[:6].tolist())
        for s in (m or {}).get('transition', {}).get('steps', []) or []:
            if s.get('motion_error'):
                self.log('motion_error at step %s: %s' % (s.get('step_id'), s.get('motion_error')))
        return m

    def hold(self, n):
        while n > 0 and not self.ended:
            k = min(n, 50)
            self.step([[0, 0, 0, 0, 0, 0, -1]] * k); n -= k

    def track(self, W, chunk=4, max_extra=60, tol=0.006, ytol=0.08, lag_pos=0.02, lag_yaw=0.25, max_stall=40):
        """Follow waypoints W (N,4: x,y,z,yaw) one per step; full orientation control to vertical tool
        with the waypoint yaw. Progress pauses while the robot lags."""
        W = np.asarray(W, float)
        i = 0; N = len(W); extra = 0; stall = 0
        while not self.ended:
            p0 = self.pos(); R0 = self.R(); y0 = self.yaw()
            ep = np.linalg.norm(W[i, :3] - p0); ey = abs(wrap(W[i, 3] - y0))
            if i >= N - 1:
                if (ep < tol and ey < ytol) or extra >= max_extra:
                    return ep
            rows = []; pp = p0.copy(); Rp = R0.copy(); cmd_sum = np.zeros(3); rcmd = np.zeros(3)
            for k in range(chunk):
                j = min(i + k + 1, N - 1)
                d = np.clip((W[j, :3] - pp) / (0.05 * self.G), -1, 1)
                e = R_to_rotvec(R_des(W[j, 3]) @ Rp.T)
                r = np.clip(e / (0.5 * self.Gr), -0.6, 0.6)
                rows.append([d[0], d[1], d[2], r[0], r[1], r[2], -1.0])
                pp = pp + d * 0.05 * self.G
                Rp = rotvec_to_R(r * 0.5 * self.Gr) @ Rp
                cmd_sum += d * 0.05; rcmd += r * 0.5
            self.step(rows)
            p1 = self.pos(); y1 = self.yaw()
            # advance only if not lagging
            jn = min(i + chunk, N - 1)
            lagp = np.linalg.norm(W[jn, :3] - p1); lagy = abs(wrap(W[jn, 3] - y1))
            if i >= N - 1:
                extra += chunk
            if lagp > lag_pos or lagy > lag_yaw:
                stall += chunk
                if stall > max_stall:
                    i = jn; stall = 0
                else:
                    i = min(i + 1, N - 1)
            else:
                i = jn; stall = 0
            mv = p1 - p0
            c2 = float(cmd_sum @ cmd_sum)
            if c2 > (0.01) ** 2:
                g = float(mv @ cmd_sum) / c2
                if 0.15 < g < 1.2:
                    self.G = float(np.clip(0.8 * self.G + 0.2 * g, 0.25, 0.8))
            if abs(rcmd[2]) > 0.08:
                gr = wrap(y1 - y0) / rcmd[2]
                if 0.15 < gr < 1.2:
                    self.Gr = float(np.clip(0.8 * self.Gr + 0.2 * gr, 0.25, 0.8))
        return None

    def goto(self, target, yaw=None, vmax=0.012, ymax=0.06, tol=0.005, chunk=5, max_steps=400):
        """Straight-line move of tcp to target (x,y,z); yaw interpolated (unwrapped) to `yaw`."""
        target = np.asarray(target, float)
        p = self.pos(); y0 = self.yaw()
        yt = y0 if yaw is None else yaw
        dyaw = yt - y0
        L = np.linalg.norm(target - p)
        n = int(max(np.ceil(L / vmax), np.ceil(abs(dyaw) / ymax), 1))
        W = np.array([np.concatenate([p + (target - p) * (k / n), [y0 + dyaw * k / n]]) for k in range(1, n + 1)])
        return self.track(W, chunk=chunk, tol=tol, max_extra=min(max_steps, 80))
