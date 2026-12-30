"""Motion helpers: pose control through plus_step. numpy only."""
import json, base64, io, time
import numpy as np

def rotvec2mat(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-12: return np.eye(3)
    k = r / th; K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3) + np.sin(th)*K + (1-np.cos(th))*K@K

def mat2rotvec(R):
    c = (np.trace(R)-1)/2; c = min(1,max(-1,c)); th = np.arccos(c)
    if th < 1e-9: return np.zeros(3)
    if th > np.pi-1e-4:
        # axis from symmetric part
        A = (R+np.eye(3))/2; i = np.argmax(np.diag(A)); k = A[:,i]/np.sqrt(max(A[i,i],1e-12))
        return k*th
    k = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(2*np.sin(th))
    return k*th

def rotz(a):
    c,s = np.cos(a), np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])

DOWN = rotvec2mat([np.pi,0,0])  # initial gripper-down orientation, fingers close along world y

def down_yaw(yaw):
    """Gripper pointing down, rotated by yaw about world z relative to initial."""
    return rotz(yaw) @ DOWN

BASE_XY = np.array([-0.615, 0.0])

class Unreachable(Exception):
    pass

class EpisodeEnded(Exception):
    pass

class SceneReset(Exception):
    pass

class ArmSnap(Unreachable):
    """Large non-home TCP jump (arm/IK snap, e.g. folded near the base at low z)."""
    pass

HOME = np.array([-0.0605, 0.0, 0.5211])

class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx; self.log = log
        self.state = None; self.meta = None; self.ended = False; self.remaining = None
        self.steps = 0

    def _parse(self, res):
        blocks = res['content']; meta = json.loads(blocks[0]['text'])
        imgs = [b for b in blocks if b.get('type') == 'image']
        return meta, imgs

    def observe(self):
        res = self.ctx.call('plus_observe'); meta, imgs = self._parse(res)
        self.meta = meta; self.imgs = imgs; self._upd(meta); return meta, imgs

    def _upd(self, meta):
        if 'state' in meta and meta['state'] is not None: self.state = np.array(meta['state'], float)
        self.ended = bool(meta.get('episode_ended', False)) or self.ended
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim: self.remaining = lim['remaining_episode_steps']

    def step(self, rows):
        rows = [[float(np.clip(x,-1,1)) for x in r] for r in rows]
        prev = None if self.state is None else self.state[:3].copy()
        res = self.ctx.call('plus_step', actions=rows); meta, imgs = self._parse(res)
        self.last_step_meta = meta; self.imgs = imgs
        self._upd(meta); self.steps += len(rows)
        errs = [st.get('motion_error') for st in ((meta.get('transition') or {}).get('steps') or []) if st.get('motion_error')]
        if errs:
            self.n_motion_err = getattr(self, 'n_motion_err', 0) + len(errs)
            self.log('MOTION ERROR x%d: %s state %s remaining %s' % (len(errs), errs[0], np.round(self.state[:3], 3), self.remaining))
            raise Unreachable(errs[0])
        if self.ended: raise EpisodeEnded('episode ended')
        if prev is not None:
            jump = float(np.linalg.norm(self.state[:3] - prev))
            near_home = np.linalg.norm(self.state[:3] - HOME) < 0.02
            if jump > 0.05 and near_home:
                self.n_resets = getattr(self, 'n_resets', 0) + 1
                self.log('SCENE RESET detected: jump %.3f to %s' % (jump, np.round(self.state[:3], 3)))
                raise SceneReset('jump %.3f' % jump)
            if jump > 0.03 * len(rows) + 0.03:
                self.n_snaps = getattr(self, 'n_snaps', 0) + 1
                self.log('ARM SNAP detected: jump %.3f over %d rows to %s' % (jump, len(rows), np.round(self.state[:3], 3)))
                raise ArmSnap('snap %.3f' % jump)
        return meta

    @property
    def pos(self): return self.state[:3]
    @property
    def R(self): return rotvec2mat(self.state[3:6])
    @property
    def grip_width(self): return self.state[6]+self.state[7]

    def move(self, pos, R=None, grip=-1.0, tol=0.004, rtol=0.03, max_steps=120, vmax=1.0, chunk=4, settle=True):
        """Closed-loop move to pose. vmax scales max per-step delta (1.0 = 5cm/step)."""
        if R is None: R = self.R
        pos = np.asarray(pos, float); used = 0
        bd = float(np.linalg.norm(pos[:2] - BASE_XY))
        if bd > 0.775 or bd < 0.22 or pos[2] < 0.003 or pos[2] > 0.6:
            self.log('move target rejected (base dist %.3f z %.3f)' % (bd, pos[2])); raise Unreachable('target out of workspace')
        if bd > 0.70: chunk = 1
        while used < max_steps and not self.ended:
            dp = pos - self.pos
            dR = mat2rotvec(R @ self.R.T)
            if np.linalg.norm(dp) < tol and np.linalg.norm(dR) < rtol: return True
            # number of rows for this chunk: plan so that each row is at most vmax
            a = dp/0.05; b = dR/0.5
            n_need = max(np.max(np.abs(a))/vmax, np.max(np.abs(b))/vmax, 1.0)
            n = int(min(chunk, max(1, np.floor(n_need))))
            frac = 1.0/max(n_need,1.0)
            row = list(a*frac) + list(b*frac) + [grip]
            self.step([row]*n); used += n
        return False

    def hold(self, n, grip):
        rows = [[0,0,0,0,0,0,grip]]*n
        return self.step(rows)
