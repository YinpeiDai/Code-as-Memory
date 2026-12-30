"""Robot interface: observation, stepping, pose control (EE delta actions)."""
import time
import numpy as np
import obs as O

POS_SCALE = 0.05
ROT_SCALE = 0.5


def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-7:
        return np.zeros(3)
    if np.pi - th < 1e-4:
        # near pi: axis from diagonal
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        ax = M[:, i] / np.sqrt(max(M[i, i], 1e-12))
        return ax * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def down_R(yaw, tilt=0.0):
    """Gripper pointing down with heading yaw; tilt = rotation about the gripper's own y axis
    (rpy pitch as in the demos: R = Rz(yaw) Ry(pitch) Rx(pi))."""
    return Rz(yaw) @ Ry(tilt) @ Rx(np.pi)


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, logger=None, t0=None, wall_limit=4300.0):
        self.ctx = ctx
        self.log = logger or (lambda m: None)
        self.pos = None
        self.R = np.eye(3)
        self.fingers = np.array([0.04, 0.04])
        self.step_id = None
        self.last = None
        self.ended = False
        self.steps_used = 0
        self.step_limit = None
        self.grip_cmd = -1.0
        self.t0 = t0 or time.time()
        self.wall_limit = wall_limit
        self.n_obs = 0
        self.held = None

    # ---------------- observation -----------------
    def _ingest(self, reply, what):
        p = O.parse_reply(reply)
        meta = p['meta']
        st = O.extract_state(meta)
        if st is not None:
            self.pos, rv, self.fingers = st
            self.R = rotvec_to_mat(rv)
        sid = O.extract_step_id(meta)
        if sid is not None:
            self.step_id = sid
        ended = O.extract_bool(meta, ['episode_ended', 'ended', 'done', 'terminated', 'truncated'])
        if ended:
            self.ended = True
        tc = O.extract_bool(meta, ['task_complete', 'success', 'is_success'])
        if tc:
            self.log(f'{what}: task_complete/success flag true')
            self.success_flag = True
        lim = O.find_key(meta, ['episode_limits'], lambda v: isinstance(v, dict))
        if isinstance(lim, dict):
            for k, v in lim.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                kl = k.lower()
                if 'step' in kl and ('remain' in kl or 'left' in kl):
                    self.remaining = v
                elif 'step' in kl and ('max' in kl or 'limit' in kl or 'budget' in kl):
                    self.step_limit = v
        self.last = p
        return p

    def observe(self):
        r = self.ctx.call('plus_observe')
        self.n_obs += 1
        return self._ingest(r, 'observe')

    def images(self, p=None):
        """Return (front_rgb, wrist_rgb) arrays from parsed reply."""
        p = p or self.last
        return pick_cameras(p)

    # ---------------- stepping -----------------
    def steps_left(self):
        r = getattr(self, 'remaining', None)
        if r is not None:
            return r
        if self.step_limit is not None:
            return self.step_limit - self.steps_used
        return None

    def time_left(self):
        return self.wall_limit - (time.time() - self.t0)

    def step(self, rows):
        if self.ended:
            raise EpisodeOver('ended')
        if self.time_left() < 60:
            raise EpisodeOver('wall time')
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        for i in range(0, len(rows), 100):
            chunk = rows[i:i + 100]
            r = self.ctx.call('plus_step', actions=chunk)
            self.steps_used += len(chunk)
            self._ingest(r, 'step')
            if self.ended:
                raise EpisodeOver('ended')
        return self.last

    def hold(self, n, grip=None):
        g = self.grip_cmd if grip is None else grip
        self.grip_cmd = g
        self.step([[0, 0, 0, 0, 0, 0, g]] * n)
        self.observe()

    def gripper(self, close, n=12):
        self.hold(n, 1.0 if close else -1.0)

    def rot_err(self, R_goal):
        return mat_to_rotvec(R_goal @ self.R.T)

    def move_to(self, goal, R_goal=None, speed=0.01, rot_speed=0.08, tol=0.004, rot_tol=0.03,
                max_iter=40, chunk=8, grip=None, gain=1.0):
        """Closed-loop move of TCP to goal position (world) and orientation."""
        goal = np.asarray(goal, float)
        g = self.grip_cmd if grip is None else grip
        self.grip_cmd = g
        if self.pos is None:
            self.observe()
        if R_goal is None:
            R_goal = self.R.copy()
        best, noprog = 1e9, 0
        for it in range(max_iter):
            err = goal - self.pos
            rerr = self.rot_err(R_goal) if R_goal is not None else np.zeros(3)
            dist = np.linalg.norm(err)
            rdist = np.linalg.norm(rerr)
            if dist < tol and rdist < rot_tol:
                return True
            metric = dist + 0.05 * rdist
            if metric < best - 0.0005:
                best, noprog = metric, 0
            else:
                noprog += 1
                if noprog >= 5:
                    self.log(f'move_to: no progress, abort: goal={np.round(goal,3)} pos={np.round(self.pos,3)} dist={dist:.4f} rerr={rdist:.3f}')
                    return False
            nsteps = int(np.ceil(max(dist / speed, rdist / rot_speed, 1)))
            n = min(chunk, nsteps)
            rows = []
            # plan n steps that cover min(1, n/nsteps) of the remaining error
            frac = n / nsteps
            dp = err * frac / n * gain
            dr = rerr * frac / n * gain
            for k in range(n):
                rows.append([dp[0] / POS_SCALE, dp[1] / POS_SCALE, dp[2] / POS_SCALE,
                             dr[0] / ROT_SCALE, dr[1] / ROT_SCALE, dr[2] / ROT_SCALE, g])
            self.step(rows)
            self.observe()
        self.log(f'move_to not converged: goal={np.round(goal,3)} pos={np.round(self.pos,3)} rerr={np.round(self.rot_err(R_goal) if R_goal is not None else 0,3)}')
        return False

    def move_path(self, goal, R_goal=None, speed=0.01, **kw):
        """Straight-line move by intermediate waypoints spaced ~5cm (keeps path straight)."""
        start = self.pos.copy()
        goal = np.asarray(goal, float)
        d = np.linalg.norm(goal - start)
        n = max(1, int(np.ceil(d / 0.05)))
        ok = True
        for i in range(1, n + 1):
            wp = start + (goal - start) * i / n
            last = i == n
            ok = self.move_to(wp, R_goal, speed=speed, tol=kw.get('tol', 0.004) if last else 0.012,
                              rot_tol=kw.get('rot_tol', 0.03) if last else 0.1,
                              **{k: v for k, v in kw.items() if k not in ('tol', 'rot_tol')})
        return ok


def pick_cameras(p):
    """Choose front and wrist RGB images from a parsed reply (uses labels, falls back to bg match)."""
    import perception as P
    rgbs = [im for im in p['images'] if im['arr'].ndim == 3 and im['arr'].shape[2] >= 3 and im['arr'].dtype == np.uint8]
    front = wrist = None
    for im in rgbs:
        lab = (str(im.get('label') or '') + str(im.get('name') or '') + str(im.get('ann') or '')).lower()
    # label-based: the label text preceding image
    labelled = []
    for im in rgbs:
        lab = (str(im.get('name') or '') + ' ' + str(im.get('ann') or '') + ' ' + str(im.get('label') or '')[-80:]).lower()
        labelled.append(lab)
    scores = []
    for im in rgbs:
        a = im['arr'][..., :3]
        if a.shape[:2] != (256, 256):
            scores.append(-1)
            continue
        scores.append(P.bg_match(a))
    if rgbs:
        # front = highest background match among the LAST few images (current frame comes last)
        best = None
        for i in range(len(rgbs) - 1, -1, -1):
            if scores[i] > 0.25:
                best = i
                break
        if best is None:
            best = int(np.argmax(scores))
        front = rgbs[best]['arr'][..., :3]
        others = [rgbs[i]['arr'][..., :3] for i in range(len(rgbs)) if i != best and scores[i] < 0.25]
        wrist = others[-1] if others else None
    return front, wrist
