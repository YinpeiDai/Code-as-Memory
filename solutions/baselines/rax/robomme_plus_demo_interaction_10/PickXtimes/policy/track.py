"""Moving-target tracker: harmonic (ellipse) model with local-polynomial fallback."""
import numpy as np


def harmonic_fit(t, xy, omega):
    A = np.stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)], 1)
    cx, _, _, _ = np.linalg.lstsq(A, xy[:, 0], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, xy[:, 1], rcond=None)
    res = np.concatenate([A @ cx - xy[:, 0], A @ cy - xy[:, 1]])
    return cx, cy, float(np.sqrt(np.mean(res ** 2)))


class Tracker:
    def __init__(self, log=print):
        self.log = log
        self.seg = []          # (t, x, y) samples of the current motion segment
        self.model = None      # dict(c, U, omega) ellipse model p = c + U [cos(wt+phi), sin(wt+phi)]
        self.phi = None        # phase of current segment (when model known)
        self.static = False
        self.nfull = 0

    def reset_segment(self):
        self.seg = []
        self.phi = None

    def add(self, t, xy, n, spread=0.0):
        if xy is None or t is None:
            return
        if spread > 0.0045 or n < 20:
            return  # occluded: feasible-centre region too wide
        if self.seg and self.seg[-1][0] == t:
            return
        self.seg.append((float(t), float(xy[0]), float(xy[1])))
        if len(self.seg) > 400:
            self.seg = self.seg[-400:]

    def _arr(self, last=None):
        a = np.array(self.seg if last is None else self.seg[-last:], float)
        return a[:, 0], a[:, 1:3]

    def moving(self):
        if len(self.seg) < 4:
            return None
        t, xy = self._arr(12)
        if t[-1] - t[0] < 4:
            return None
        h = len(t) // 2
        dt = t[h:].mean() - t[:h].mean()
        sp = np.linalg.norm(xy[h:].mean(0) - xy[:h].mean(0)) / max(dt, 1e-6)
        return bool(sp > 0.0012)  # m/step

    def try_fit_model(self):
        """Fit the ellipse model on the current segment if it spans enough of the loop."""
        if len(self.seg) < 25:
            return
        t, xy = self._arr(300)
        span = t[-1] - t[0]
        if span < 30 or np.linalg.norm(np.ptp(xy, 0)) < 0.03:
            return
        best = None
        for T in np.concatenate([np.arange(40, 120, 2.0), np.arange(120, 600, 5.0)]):
            w = 2 * np.pi / T
            cx, cy, rms = harmonic_fit(t - t[0], xy, w)
            if best is None or rms < best[0]:
                best = (rms, w)
        rms, w0 = best
        for w in np.linspace(w0 * 0.95, w0 * 1.05, 41):
            cx, cy, r = harmonic_fit(t - t[0], xy, w)
            if r <= rms:
                rms, w0 = r, w
        cx, cy, rms = harmonic_fit(t - t[0], xy, w0)
        T = 2 * np.pi / w0
        if rms < 0.002 and span > 0.22 * T:
            # p = c + U [cos(w (t - t0)), sin(w (t - t0))]  -> phase phi = -w t0
            c = np.array([cx[0], cy[0]])
            U = np.array([[cx[1], cx[2]], [cy[1], cy[2]]])
            self.model = dict(c=c, U=U, omega=w0, rms=rms)
            self.phi = -w0 * t[0]
            self.log('track: model T=%.1f rms=%.4f c=%s axes=%s' % (T, rms, np.round(c, 3),
                                                                       np.round(np.linalg.svd(U)[1], 3)))

    def _fit_phase(self):
        m = self.model
        t, xy = self._arr(30)
        best = None
        for phi in np.linspace(-np.pi, np.pi, 361):
            ang = m['omega'] * t + phi
            P = m['c'] + np.stack([np.cos(ang), np.sin(ang)], 1) @ m['U'].T
            e = np.mean(np.sum((P - xy) ** 2, 1))
            if best is None or e < best[0]:
                best = (e, phi)
        e, phi = best
        for ph in np.linspace(phi - 0.02, phi + 0.02, 41):
            ang = m['omega'] * t + ph
            P = m['c'] + np.stack([np.cos(ang), np.sin(ang)], 1) @ m['U'].T
            ee = np.mean(np.sum((P - xy) ** 2, 1))
            if ee < e:
                e, phi = ee, ph
        return phi, np.sqrt(e)

    def predict(self, t):
        """Predicted target xy at step t (or None)."""
        if not self.seg:
            return None
        ts, xy = self._arr()
        mov = self.moving()
        if mov is False or (mov is None and len(self.seg) < 4):
            return xy[-min(len(xy), 8):].mean(0)
        if self.model is not None and len(self.seg) >= 3:
            phi, err = self._fit_phase()
            if err < 0.006:
                m = self.model
                ang = m['omega'] * t + phi
                return m['c'] + m['U'] @ np.array([np.cos(ang), np.sin(ang)])
        # local polynomial extrapolation
        tl, xl = self._arr(14)
        h = min(t - tl[-1], 20)
        deg = 2 if (len(tl) >= 8 and tl[-1] - tl[0] >= 8) else 1
        out = []
        for k in range(2):
            p = np.polyfit(tl - tl[-1], xl[:, k], deg)
            out.append(np.polyval(p, h))
        return np.array(out)
