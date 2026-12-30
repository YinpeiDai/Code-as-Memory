"""Sinusoid fit of the cube's along-axis position and prediction of target arrivals."""
import numpy as np

AMP = 0.298


def fit(ts, ss, L0=None, H_range=(36.0, 260.0)):
    """Fit s(t) = m - a*cos(pi*(t-t0)/H). Returns dict(H,t0,m,a,rms) or None."""
    ts = np.asarray(ts, float); ss = np.asarray(ss, float)
    ok = np.isfinite(ss)
    ts, ss = ts[ok], ss[ok]
    if len(ts) < 6:
        return None
    best = None
    Hs = np.arange(H_range[0], H_range[1], 0.5)
    t0s = np.arange(-12.0, 12.01, 0.5)
    for refine in range(3):
        for H in Hs:
            for t0 in t0s:
                c = -np.cos(np.pi * (ts - t0) / H)
                A = np.c_[np.ones_like(c), c]
                coef, *_ = np.linalg.lstsq(A, ss, rcond=None)
                m, a = coef
                r = ss - A @ coef
                sse = float(r @ r) / len(ts)
                # priors: amplitude ~0.298, centre ~L0, t0 ~ 0 (weak)
                pen = ((a - AMP) / 0.01) ** 2 * 1e-5
                if L0 is not None:
                    pen += ((m - L0) / 0.01) ** 2 * 1e-5
                pen += (t0 / 6.0) ** 2 * 1e-6
                tot = sse + pen
                if best is None or tot < best[0]:
                    best = (tot, H, t0, m, a, np.sqrt(sse))
        _, H0, T0, *_ = best
        step = 0.5 / (4 ** (refine + 1))
        Hs = np.arange(H0 - 4 * step * 4, H0 + 4 * step * 4 + 1e-9, step)
        t0s = np.arange(T0 - 4 * step * 4, T0 + 4 * step * 4 + 1e-9, step)
    _, H, t0, m, a, rms = best
    return dict(H=float(H), t0=float(t0), m=float(m), a=float(a), rms=float(rms))


def arrival(fitres, n):
    return fitres['t0'] + fitres['H'] / 2.0 + (n - 1) * fitres['H']
