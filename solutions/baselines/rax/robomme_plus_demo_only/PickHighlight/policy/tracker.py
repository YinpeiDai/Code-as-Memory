"""Multi-cube tracker in world xy (cubes are shuffled in pairs during the episode).
Detections: dicts with 'xy' (2,) and optional 'chroma' (3,) = rgb/sum."""
import numpy as np
try:
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # pragma: no cover
    _lsa = None


def _assign(C, gate):
    """Gated assignment: list of (i, j) minimizing cost, each pair with C[i,j] <= gate;
    leaving a row/column unassigned costs `gate`."""
    if C.size == 0:
        return []
    n, m = C.shape
    if _lsa is not None:
        BIG = 1e6
        M = np.full((n + m, m + n), BIG)
        M[:n, :m] = np.where(C <= gate, C, BIG)
        M[:n, m:] = np.where(np.eye(n) > 0, gate, BIG)
        M[n:, :m] = np.where(np.eye(m) > 0, gate, BIG)
        M[n:, m:] = 0.0
        r, c = _lsa(M)
        return [(i, j) for i, j in zip(r, c) if i < n and j < m and C[i, j] <= gate]
    pairs = []
    used_i, used_j = set(), set()
    for idx in np.argsort(C, axis=None):
        i, j = np.unravel_index(idx, C.shape)
        if C[i, j] > gate:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j); pairs.append((i, j))
    return pairs


def chroma_of(rgb):
    rgb = np.asarray(rgb, float)
    return rgb / max(float(rgb.sum()), 1e-6)


class Track:
    def __init__(self, tid, xy, chroma=None):
        self.id = tid
        self.xy = np.asarray(xy, float).copy()
        self.vel = np.zeros(2)
        self.chroma = None if chroma is None else np.asarray(chroma, float).copy()
        self.hl = False
        self.hlscore = 0.0
        self.done = False
        self.seen = 1
        self.miss = 0
        self.held = False

    def cdist(self, ch):
        if self.chroma is None or ch is None:
            return 0.0
        return float(np.abs(self.chroma - ch).sum())


class Tracker:
    def __init__(self, gate=0.045, wc=0.25, wc_re=1.5):
        self.tracks = []
        self.gate = gate
        self.wc = wc
        self.wc_re = wc_re
        self.nid = 0
        self.t = 0
        self.frozen = False
        self.events = []
        self.pending = []  # unmatched detections from the previous frame

    def init(self, dets):
        self.tracks = []
        for d in dets:
            self.tracks.append(Track(self.nid, d["xy"], d.get("chroma"))); self.nid += 1

    def update(self, dets, dt=1, held_xy=None, exclude=None):
        self.t += dt
        if exclude:
            dets = [d for d in dets if all(np.linalg.norm(d["xy"] - c) > r for c, r in exclude)]
        for tr in self.tracks:
            if tr.held and held_xy is not None:
                tr.xy = np.asarray(held_xy, float)[:2].copy(); tr.vel[:] = 0
        free = [tr for tr in self.tracks if not tr.held]
        if not dets:
            for tr in free:
                tr.xy = tr.xy + tr.vel * dt * 0.7; tr.vel *= 0.6; tr.miss += 1
            self.pending = []
            return
        D = np.array([d["xy"] for d in dets])
        chs = [d.get("chroma") for d in dets]
        pred = np.array([tr.xy + tr.vel * dt for tr in free]) if free else np.zeros((0, 2))
        if len(free):
            C = np.linalg.norm(pred[:, None, :] - D[None, :, :], axis=2)
            Cc = np.array([[tr.cdist(ch) for ch in chs] for tr in free])
            C = C + self.wc * Cc
        else:
            C = np.zeros((0, len(D)))
        pairs = _assign(C, self.gate * max(1, dt) ** 0.5)
        mi = {i for i, _ in pairs}; mj = {j for _, j in pairs}
        # re-acquire lost tracks with leftover detections (fixed cube count)
        li = [i for i in range(len(free)) if i not in mi and free[i].miss >= 2]
        lj = [j for j in range(len(D)) if j not in mj]
        if li and lj:
            dist = np.linalg.norm(pred[li][:, None, :] - D[lj][None, :, :], axis=2)
            Cc = np.array([[free[i].cdist(chs[j]) for j in lj] for i in li])
            C2 = dist + self.wc_re * Cc
            # only detections that persisted (also unmatched in the previous frame) or are close
            for a, b in _assign(C2, 0.6):
                j = lj[b]
                persisted = any(np.linalg.norm(D[j] - p) < 0.03 for p in self.pending)
                if dist[a, b] < 0.08 or persisted:
                    pairs.append((li[a], j)); mi.add(li[a]); mj.add(j)
                    self.events.append((self.t, "reacq", free[li[a]].id, float(dist[a, b])))
        for i, j in pairs:
            tr = free[i]
            new = D[j]
            v = (new - tr.xy) / dt
            if tr.miss > 0:
                tr.vel = np.zeros(2) if np.linalg.norm(new - tr.xy) > 0.05 else 0.5 * v
            else:
                tr.vel = 0.5 * tr.vel + 0.5 * v
            sp = np.linalg.norm(tr.vel)
            if sp > 0.03:
                tr.vel *= 0.03 / sp
            tr.xy = new.copy(); tr.miss = 0; tr.seen += 1
            if chs[j] is not None:
                tr.chroma = chs[j].copy() if tr.chroma is None else 0.9 * tr.chroma + 0.1 * chs[j]
        for i, tr in enumerate(free):
            if i not in mi:
                tr.xy = tr.xy + tr.vel * dt * 0.7
                tr.vel *= 0.6
                tr.miss += 1
        self.pending = [D[j] for j in range(len(D)) if j not in mj]
        if not self.frozen:
            for j in range(len(D)):
                if j not in mj:
                    self.tracks.append(Track(self.nid, D[j], chs[j])); self.nid += 1

    def targets(self):
        return [tr for tr in self.tracks if tr.hl and not tr.done]

    def moving(self, thr=0.002):
        return [tr for tr in self.tracks if not tr.held and np.linalg.norm(tr.vel) > thr]
