"""Robot I/O helpers: observation parsing, pose control, logging."""
import base64, io, json, time
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot

LOG = []

def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


def _decode_png(b64):
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))))


class Obs:
    def __init__(self, reply):
        content = reply['content']
        self.meta = json.loads(content[0]['text'])
        m = self.meta
        self.state = np.array(m['state'], float) if m.get('state') is not None else None
        self.ended = bool(m.get('episode_ended'))
        self.images = {}
        self.depth = {}
        for att in m.get('attachments', []) or []:
            idx = att['content_index']
            if idx >= len(content) or content[idx].get('type') != 'image':
                continue
            arr = _decode_png(content[idx]['data'])
            if att['kind'] == 'rgb':
                self.images[att['camera']] = arr
            elif att['kind'] == 'depth':
                self.depth[att['camera']] = arr
        self.K = {c: np.array(v['matrix'], float) for c, v in (m.get('camera_intrinsics') or {}).items()}
        self.poses = m.get('camera_poses') or {}
        lim = m.get('episode_limits') or {}
        self.remaining = lim.get('remaining_episode_steps')

    def world_points(self, cam):
        """(H,W,3) world points from depth of camera `cam` (NaN where invalid)."""
        d = self.depth[cam].astype(float) / 1000.0
        K = self.K[cam]
        H, W = d.shape
        v, u = np.mgrid[0:H, 0:W]
        x = (u - K[0, 2]) / K[0, 0] * d
        y = (v - K[1, 2]) / K[1, 1] * d
        pc = np.stack([x, y, d], -1)
        p = self.poses[cam]
        w, qx, qy, qz = p['quaternion_wxyz']
        Rgl = Rot.from_quat([qx, qy, qz, w]).as_matrix()
        Rcv = Rgl @ np.diag([1.0, -1.0, -1.0])
        P = pc @ Rcv.T + np.array(p['position_m'])
        P[d <= 0] = np.nan
        return P


def rot_err(target_rotvec, cur_rotvec):
    Rt = Rot.from_rotvec(target_rotvec)
    Rc = Rot.from_rotvec(cur_rotvec)
    return (Rt * Rc.inv()).as_rotvec()


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.ended = False
        self.task_complete = False
        self.steps = 0
        self.remaining = None
        self.last_meta = None
        self.grip = -1.0

    def observe(self):
        o = Obs(self.ctx.call('arena_observe'))
        self._absorb(o)
        return o

    def _absorb(self, o):
        self.last_meta = o.meta
        if o.state is not None:
            self.state = o.state
        self.ended = self.ended or o.ended
        tr = o.meta.get('transition') or {}
        if o.meta.get('task_complete') or tr.get('task_complete'):
            self.task_complete = True
            self.ended = True
        if o.remaining is not None:
            self.remaining = o.remaining

    def step(self, rows):
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        o = Obs(self.ctx.call('arena_step', actions=rows))
        self.steps += len(rows)
        self._absorb(o)
        return o

    @property
    def pos(self):
        return self.state[:3]

    @property
    def rv(self):
        return self.state[3:6]

    @property
    def fingers(self):
        return self.state[6] - self.state[7]

    # second-order response model fitted on demos: d[t] = c0 a[t] + c1 a[t-1] + c2 a[t-2] + c3 d[t-1] + c4 d[t-2]
    PM = (0.1033, -0.0364, -0.0629, 1.2974, -0.3137)   # position, a in metres (0.05*action)
    RM = (0.1024, -0.0685, -0.0261, 1.3851, -0.4238)   # rotation, a in rad (0.5*action)

    def _hist_init(self):
        if not hasattr(self, '_ha'):
            self._ha = [np.zeros(6), np.zeros(6)]   # last two applied scaled actions
            self._hd = [np.zeros(6), np.zeros(6)]   # last two predicted deltas

    def _predict(self, a6):
        """a6 scaled action (m, rad). returns predicted delta (6)."""
        pm, rm = self.PM, self.RM
        d = np.zeros(6)
        for sl, c in ((slice(0, 3), pm), (slice(3, 6), rm)):
            d[sl] = c[0]*a6[sl] + c[1]*self._ha[0][sl] + c[2]*self._ha[1][sl] + c[3]*self._hd[0][sl] + c[4]*self._hd[1][sl]
        self._ha = [a6, self._ha[0]]
        self._hd = [d, self._hd[0]]
        return d

    def move_to(self, target, rotvec, grip=None, tol=0.004, rtol=0.03, kp=1.0, kr=1.0,
                vmax=1.0, rmax=0.6, max_steps=200, chunk=6, tag=''):
        """Chunked closed-loop move to a world position + rotvec using a predicted-response model.
        Returns True if converged (measured)."""
        self._hist_init()
        if grip is not None:
            self.grip = grip
        target = np.asarray(target, float)
        Rt = Rot.from_rotvec(rotvec)
        n = 0
        while n < max_steps and not self.ended:
            e = target - self.pos
            er = (Rt * Rot.from_rotvec(self.rv).inv()).as_rotvec()
            vel = np.linalg.norm(self._hd[0][:3])
            if np.linalg.norm(e) < tol and np.linalg.norm(er) < rtol and vel < 0.002:
                return True
            # plan a chunk on predicted state
            p = self.pos.copy(); R = Rot.from_rotvec(self.rv)
            rows = []
            k = min(chunk, max_steps - n)
            dist = np.linalg.norm(e)
            if dist < 0.02 and np.linalg.norm(er) < 0.1:
                k = min(k, 3)
            for _ in range(k):
                e = target - p
                er = (Rt * R.inv()).as_rotvec()
                a = kp * e / 0.05
                m = np.max(np.abs(a))
                if m > vmax:
                    a = a * vmax / m
                r = kr * er / 0.5
                mr = np.max(np.abs(r))
                if mr > rmax:
                    r = r * rmax / mr
                d = self._predict(np.r_[a * 0.05, r * 0.5])
                p = p + d[:3]
                R = Rot.from_rotvec(d[3:]) * R
                rows.append([*a, *r, self.grip])
            self.step(rows)
            n += len(rows)
        log(f'move_to {tag} not converged: err={np.round(target-self.pos,4)} rerr={np.round(np.linalg.norm(rot_err(rotvec,self.rv)),3)} steps={n}')
        return False

    def hold(self, n, grip):
        """Keep pose (zero deltas) for n steps with given gripper command."""
        self._hist_init()
        self.grip = grip
        while n > 0 and not self.ended:
            k = min(n, 10)
            rows = []
            for _ in range(k):
                self._predict(np.zeros(6))
                rows.append([0, 0, 0, 0, 0, 0, grip])
            self.step(rows)
            n -= k
