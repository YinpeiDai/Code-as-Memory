import numpy as np
from scipy.optimize import linear_sum_assignment


class Tracker:
    """Nearest-neighbour multi-target tracker on table xy with arm-zone masking."""

    def __init__(self, xys, gate=0.03):
        self.p = np.array(xys, float).reshape(-1, 2)
        self.v = np.zeros_like(self.p)
        self.gate = gate
        self.miss = np.zeros(len(self.p), int)
        self.frozen = set()  # e.g. held cube

    def update(self, dets, dt=1, arm_xy=None, arm_r=0.0):
        dets = np.array(dets, float).reshape(-1, 2)
        n = len(self.p)
        active = np.ones(n, bool)
        for i in self.frozen:
            if 0 <= i < n:
                active[i] = False
        if arm_xy is not None and arm_r > 0:
            if len(dets):
                dets = dets[np.linalg.norm(dets - arm_xy, axis=1) > arm_r]
            active &= np.linalg.norm(self.p - arm_xy, axis=1) > arm_r * 0.8
        idx = np.nonzero(active)[0]
        pred = self.p + self.v * dt
        if len(dets) == 0 or len(idx) == 0:
            self.miss[idx] += 1
            return
        C = np.linalg.norm(pred[idx][:, None] - dets[None], axis=-1)
        r, c = linear_sum_assignment(C)
        matched = set()
        for a, j in zip(r, c):
            i = idx[a]
            g = min(0.12, self.gate * max(1.0, dt ** 0.7) * (1.0 + 0.5 * self.miss[i]))
            if C[a, j] < g:
                nv = (dets[j] - self.p[i]) / dt
                self.v[i] = 0.5 * self.v[i] + 0.5 * nv
                self.p[i] = dets[j]
                self.miss[i] = 0
                matched.add(i)
        for i in idx:
            if i not in matched:
                self.v[i] *= 0.3
                self.miss[i] += 1
