import json, os, time, numpy as np
from rot import aa2R, R2aa, rot_err, yaw_of
POS_S, ROT_S = 0.05, 0.5
def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    if os.environ.get('PEGTRACK_DEV') != '1': return
    try:
        os.makedirs('/workspace/output', exist_ok=True)
        with open('/workspace/output/controller_log.txt', 'a') as f: f.write(s + '\n')
    except Exception: pass

def meta(r):
    if isinstance(r, dict) and 'state' in r: return r
    blocks = r.get('content', []) if isinstance(r, dict) else (r or [])
    for b in blocks:
        if isinstance(b, dict) and b.get('type') == 'text':
            try:
                m = json.loads(b['text'])
                if isinstance(m, dict): return m
            except Exception: pass
    if isinstance(r, dict) and isinstance(r.get('structuredContent'), dict): return r['structuredContent']
    return {}

class Robot:
    def __init__(self, ctx, step_cap=760):
        self.ctx = ctx; self.m = {}; self.ended = False; self.errors = 0
        self.success = False; self.motion_errors = 0; self.last_motion_error = None; self.step_cap = step_cap
        self.raw = None
    @property
    def step_id(self): return int(self.m.get('step_id') or 0)
    def observe(self):
        self.raw = self.ctx.call('plus_observe'); self.m = meta(self.raw); self._chk(self.m); return self.m
    def _chk(self, m):
        if m.get('episode_ended'): self.ended = True
        tr = m.get('transition') or {}
        if tr.get('task_complete') is True or m.get('task_complete') is True: self.success = True
        if tr.get('episode_ended'): self.ended = True
        self.last_motion_error = None
        for s in tr.get('steps') or []:
            if s.get('motion_error'):
                self.last_motion_error = s['motion_error']; self.motion_errors += 1
        lim = m.get('episode_limits') or {}
        if lim.get('remaining_episode_steps') is not None and lim['remaining_episode_steps'] <= 0: self.ended = True
    @property
    def state(self): return np.array(self.m['state'], float)
    def step(self, rows):
        """returns False if the step could not be executed or produced a motion error"""
        if self.ended: return False
        if self.step_id >= self.step_cap:
            log('step cap reached', self.step_id); self.ended = True; return False
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            self.raw = self.ctx.call('plus_step', actions=rows); m = meta(self.raw)
            if 'state' in m: self.m = m
            self._chk(m)
        except Exception as e:
            self.errors += 1; log('step error', repr(e)[:300])
            if 'ended' in repr(e): self.ended = True
            if self.errors >= 4: self.ended = True
            try: self.observe()
            except Exception: pass
            return False
        if self.last_motion_error:
            log('MOTION ERROR', self.last_motion_error, 'step', self.step_id); return False
        return True
    def row_to(self, p, aa, g, kp=2.0, kr=2.0, vmax=1.0, rmax=1.0):
        s = self.state
        dp = (np.asarray(p) - s[:3]) * kp / POS_S
        n = np.abs(dp).max()
        if n > vmax: dp *= vmax / n
        dr = rot_err(s[3:6], aa) * kr / ROT_S
        n = np.abs(dr).max()
        if n > rmax: dr *= rmax / n
        return list(dp) + list(dr) + [g]
    def goto(self, p, aa, g, tol=0.002, rtol=0.02, maxn=60, **kw):
        for i in range(maxn):
            s = self.state
            e = np.linalg.norm(np.asarray(p) - s[:3]); er = np.linalg.norm(rot_err(s[3:6], aa))
            if e < tol and er < rtol: return True
            if not self.step([self.row_to(p, aa, g, **kw)]): return False
        return False
    def hold(self, g, n):
        s = self.state
        for i in range(n):
            if not self.step([self.row_to(s[:3], s[3:6], g)]): return False
        return True
