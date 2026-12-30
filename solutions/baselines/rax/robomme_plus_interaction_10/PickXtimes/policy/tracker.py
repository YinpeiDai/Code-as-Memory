"""Moving-target tracker.

Front-camera ring detections (full ring only) -> path model x(t)=c+a cos(wt)+b sin(wt) (shared w),
fitted on moving segments; the target pauses while the cube rests on it, so each moving segment gets
its own phase shift. Fallbacks: static (median), local linear extrapolation.
"""
import numpy as np
import perception as P
from lib import backproject

WS = np.linspace(0.003, 0.2, 1971)
STILL_V = 0.0006   # m/step


def detect_ring(meta, imgs, dmin=0.07, dmax=0.10):
    rgb = imgs.get('front_rgb'); dep = imgs.get('front_depth')
    if rgb is None or dep is None:
        return None
    M = P.masks(rgb)
    comps = P.components(P.dilate(M['purple'], 1), 4)
    for c in comps[:2]:
        if len(c) < 40:
            continue
        p = backproject(meta, 'front', c[:, ::-1], dep)
        p = p[np.isfinite(p).all(1)]
        if len(p) < 40:
            continue
        if np.median(p[:, 2]) > 0.03:
            continue
        lo, hi = np.percentile(p[:, :2], 1, 0), np.percentile(p[:, :2], 99, 0)
        ext = hi - lo
        if dmin < ext[0] < dmax and dmin < ext[1] < dmax and abs(ext[0] - ext[1]) < 0.015:
            return (lo + hi) / 2, ext
    return None


def sin_fit(t, x, y):
    """Best shared-w sinusoid fit. Returns (mse, w, cx, cy)."""
    n = len(t)
    C = np.cos(np.outer(WS, t)); S = np.sin(np.outer(WS, t))
    A = np.zeros((len(WS), 3, 3))
    A[:, 0, 0] = n; A[:, 0, 1] = A[:, 1, 0] = C.sum(1); A[:, 0, 2] = A[:, 2, 0] = S.sum(1)
    A[:, 1, 1] = (C * C).sum(1); A[:, 1, 2] = A[:, 2, 1] = (C * S).sum(1); A[:, 2, 2] = (S * S).sum(1)
    A += np.eye(3)[None] * 1e-9
    bx = np.stack([np.full(len(WS), x.sum()), C @ x, S @ x], 1)
    by = np.stack([np.full(len(WS), y.sum()), C @ y, S @ y], 1)
    cx = np.linalg.solve(A, bx[..., None])[..., 0]
    cy = np.linalg.solve(A, by[..., None])[..., 0]
    px = cx[:, :1] + cx[:, 1:2] * C + cx[:, 2:3] * S
    py = cy[:, :1] + cy[:, 1:2] * C + cy[:, 2:3] * S
    res = np.mean((px - x) ** 2 + (py - y) ** 2, 1)
    amp = np.hypot(cx[:, 1], cx[:, 2]) + np.hypot(cy[:, 1], cy[:, 2])
    res = res + (amp > 0.4) * 1.0
    i = int(np.argmin(res))
    return float(res[i]), float(WS[i]), cx[i], cy[i]


def sin_eval(m, t):
    _, w, cx, cy = m
    t = np.asarray(t, float)
    c, s = np.cos(w * t), np.sin(w * t)
    return np.stack([cx[0] + cx[1] * c + cx[2] * s, cy[0] + cy[1] * c + cy[2] * s], -1)


class Tracker:
    def __init__(self, log=print):
        self.obs = []  # (t, x, y)
        self.log = log
        self._cache_n = -1
        self._st = None

    def add(self, t, xy):
        if t is None:
            return
        if self.obs and self.obs[-1][0] >= t:
            return
        self.obs.append((float(t), float(xy[0]), float(xy[1])))

    def update(self, meta, imgs):
        r = detect_ring(meta, imgs)
        if r is not None:
            self.add(meta.get('step_id'), r[0])
            return r[0]
        return None

    # ---------------------------------------------------------------- analysis
    def _still_flags(self, O):
        t, P_ = O[:, 0], O[:, 1:]
        n = len(t)
        vs = [[] for _ in range(n)]
        V = np.full((n, 16), np.nan)
        col = 0
        for k in range(1, 9):
            if k >= n:
                break
            dt = t[k:] - t[:-k]
            v = np.linalg.norm(P_[k:] - P_[:-k], axis=1) / np.maximum(dt, 1e-6)
            ok = (dt >= 2) & (dt <= 8)
            vv = np.where(ok, v, np.nan)
            V[k:, col] = vv; V[:-k, col + 1] = vv
            col += 2
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            med = np.nanmedian(V, 1)
        return np.where(np.isnan(med), False, med < STILL_V)

    def analyse(self):
        if self._cache_n == len(self.obs):
            return self._st
        O = np.array(self.obs) if self.obs else np.zeros((0, 3))
        st = dict(n=len(O), base=None, segs=[], still=None, last=None)
        self._cache_n = len(self.obs)
        self._st = st
        if len(O) == 0:
            return st
        st['last'] = O[-1]
        still = self._still_flags(O)
        st['still'] = still
        # moving segments: runs of non-still obs
        segs = []
        cur = []
        for i in range(len(O)):
            if still[i]:
                if cur:
                    segs.append(np.array(cur)); cur = []
            else:
                cur.append(i)
        if cur:
            segs.append(np.array(cur))
        st['segs'] = segs
        st['last_still'] = bool(still[-1])
        # base fit on longest-span segment
        good = [s for s in segs if len(s) >= 8]
        prev = getattr(self, '_base_cache', None)
        if prev is not None and len(O) - prev[0] < 25:
            st['base'] = prev[1]
            good = []
        if good:
            sb = max(good, key=lambda s: O[s[-1], 0] - O[s[0], 0])
            span = O[sb[-1], 0] - O[sb[0], 0]
            if span >= 25:
                m = sin_fit(O[sb, 0], O[sb, 1], O[sb, 2])
                # refine using all segments phase-aligned
                for it in range(2):
                    T, X, Y = [], [], []
                    for s in good[-8:]:
                        s = s[-60:]
                        d = self._phase(m, O[s])
                        T.append(O[s, 0] - d); X.append(O[s, 1]); Y.append(O[s, 2])
                    T = np.concatenate(T); X = np.concatenate(X); Y = np.concatenate(Y)
                    m2 = sin_fit(T, X, Y)
                    if m2[0] <= m[0] * 1.5 + 1e-6:
                        m = m2
                period = 2 * np.pi / m[1]
                st['base'] = dict(m=m, rms=np.sqrt(m[0]), span=float(span), period=period)
                self._base_cache = (len(O), st['base'])
        return st

    @staticmethod
    def _phase(m, Os, ngrid=None):
        """Time shift d such that base(t-d) matches the observations Os (k,3)."""
        period = 2 * np.pi / m[1]
        ds = np.arange(0, period, 0.5)
        tt = Os[:, 0][None, :] - ds[:, None]
        pr = sin_eval(m, tt)  # (D,k,2)
        e = np.sum((pr - Os[None, :, 1:]) ** 2, axis=(1, 2))
        d0 = ds[int(np.argmin(e))]
        fine = d0 + np.linspace(-0.5, 0.5, 21)
        tt = Os[:, 0][None, :] - fine[:, None]
        pr = sin_eval(m, tt)
        e = np.sum((pr - Os[None, :, 1:]) ** 2, axis=(1, 2))
        return float(fine[int(np.argmin(e))])

    def current(self):
        """Return (mode, info) for prediction."""
        st = self.analyse()
        if st['n'] == 0:
            return 'none', None
        O = np.array(self.obs)
        ever_moved = any(len(sg) >= 5 and np.ptp(O[sg, 1]) + np.ptp(O[sg, 2]) > 0.02 for sg in st['segs'])
        if not ever_moved:
            if st['n'] >= 3 and O[-1, 0] - O[0, 0] >= 30:
                return 'static', np.median(O[-300:, 1:], 0)
            return 'early', O[-1, 1:]
        if st['last_still']:
            # pause duration: back from the end while still
            still = st['still']
            i = len(still) - 1
            while i > 0 and still[i - 1]:
                i -= 1
            return 'paused', (np.median(O[i:, 1:][-10:], 0), O[-1, 0] - O[i, 0])
        seg = O[st['segs'][-1]] if st['segs'] else O[-1:]
        base = st['base']
        if base is not None and base['rms'] < 0.005:
            tl = seg[-1, 0]
            for win in (30, 12):
                rec = seg[seg[:, 0] >= tl - win]
                if len(rec) < 1:
                    continue
                d = self._phase(base['m'], rec)
                pr = sin_eval(base['m'], rec[:, 0] - d)
                res = float(np.sqrt(np.mean(np.sum((pr - rec[:, 1:]) ** 2, 1))))
                if res < 0.008:
                    return 'phase', (d, res, tl)
        # local linear fallback
        rec = seg[-6:]
        if len(rec) >= 2:
            A = np.stack([np.ones(len(rec)), rec[:, 0]], 1)
            cx = np.linalg.lstsq(A, rec[:, 1], rcond=None)[0]
            cy = np.linalg.lstsq(A, rec[:, 2], rcond=None)[0]
            return 'linear', (cx, cy, rec[-1, 0])
        return 'last', O[-1, 1:]

    def predict(self, t):
        mode, info = self.current()
        if mode == 'none':
            return None
        if mode == 'paused':
            return np.array(info[0])
        if mode in ('static', 'last', 'early'):
            return np.array(info)
        if mode == 'phase':
            d = info[0]
            return sin_eval(self.analyse()['base']['m'], np.array([t - d]))[0]
        cx, cy, tl = info
        tt = min(t, tl + 15)
        return np.array([cx[0] + cx[1] * tt, cy[0] + cy[1] * tt])

    def valid(self, now=None):
        mode, info = self.current()
        if mode == 'static':
            return True
        if mode == 'phase':
            return now is None or now - info[2] < 120
        if mode == 'paused':
            return info[1] >= 30
        return False

    def moving(self):
        mode, _ = self.current()
        return mode not in ('static', 'none')

    def is_still_since(self, t0, min_obs=3):
        """True if all obs after t0 lie within 3 mm (target paused), None if too few."""
        O = np.array([o for o in self.obs if o[0] > t0])
        if len(O) < min_obs:
            return None
        return bool(np.ptp(O[:, 1]) < 0.003 and np.ptp(O[:, 2]) < 0.003 and (O[-1, 0] - O[0, 0]) >= 3)

    def fit(self):
        st = self.analyse()
        b = st['base']
        mode, _ = self.current()
        return None if b is None else dict(m=b['m'], rms=b['rms'], span=b['span'], mode=mode)
