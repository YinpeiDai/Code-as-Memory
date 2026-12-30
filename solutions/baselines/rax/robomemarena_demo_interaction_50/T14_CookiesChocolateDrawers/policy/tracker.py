"""Demo-trajectory tracking with perception-based offsets."""
import os
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT_W = np.array([1.0, 1.0, 0.3, 0.3, 0.3, 0.3])  # cabinet dominates demo choice


class DemoLib:
    def __init__(self, path=os.path.join(HERE, 'demos.npz')):
        d = np.load(path)
        self.feats = d['feats'].astype(float)
        self.names = list(d['names'])
        self.d = d

    def nearest(self, feat, exclude=(), skip=0):
        diff = (self.feats - np.asarray(feat)[None]) * FEAT_W
        dist = np.linalg.norm(diff, axis=1)
        order = [k for k in np.argsort(dist) if self.names[k] not in exclude][skip:]
        for k in order:
            if self.names[k] not in exclude:
                return self.names[k], self.feats[k], float(dist[k])

    def get(self, name):
        return (self.d['tcp_%d' % name].astype(float), self.d['act_%d' % name].astype(float),
                self.d['ev_%d' % name].astype(int))


def offset_schedule(n, ev, off_cab, off_cookie, off_choc):
    """Per-step xy offset (n,3) blending zero/cabinet/cookie/chocolate offsets."""
    z = np.zeros(3)
    cab = np.array([off_cab[0], off_cab[1], 0.0])
    ck = np.array([off_cookie[0], off_cookie[1], 0.0])
    ch = np.array([off_choc[0], off_choc[1], 0.0])
    keys = [(0, z), (40, cab), (ev[1] + 45, cab), (ev[2] - 50, ck), (ev[2] + 30, ck), (ev[3] - 60, cab),
            (ev[7] + 45, cab), (ev[8] - 40, ch), (ev[8] + 30, ch), (min(n - 1, ev[8] + 130), cab), (n - 1, cab)]
    ts = np.array([k[0] for k in keys], float)
    vs = np.array([k[1] for k in keys])
    t = np.arange(n)
    out = np.stack([np.interp(t, ts, vs[:, i]) for i in range(3)], 1)
    return out


class Reference:
    def __init__(self, tcp, act, ev, offsets):
        self.pos = tcp[:, :3] + offsets
        self.rot = Rot.from_rotvec(tcp[:, 3:6])
        self.act = act
        self.ev = ev
        self.n = len(tcp)

    def command(self, t, x, rot, kp=1.0, kr=1.0):
        t = min(t, self.n - 1)
        a = self.act[t].copy()
        e = self.pos[t] - x
        a[:3] += kp * e / 0.05
        re = (self.rot[t] * rot.inv()).as_rotvec()
        a[3:6] += kr * re / 0.5
        a[:6] = np.clip(a[:6], -1, 1)
        return a, float(np.linalg.norm(e)), float(np.linalg.norm(re))
