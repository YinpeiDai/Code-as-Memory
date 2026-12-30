"""Crossing-time prediction for StopCube (piecewise-constant-rate periodic path model).

Model (from the demos of this environment): the cube follows a fixed closed path (circle,
ellipse, figure-8, ...) that passes through the target. Its path phase advances at a constant
rate within a *segment*; each segment runs from a boundary point B through the target to the
next boundary point, the target crossing c_k is the exact midpoint (in time) of segment k,
and each segment gets a new rate. Frame 0 is the first boundary (B_0 = 0). Hence
    B_k = 2 c_k - B_{k-1}
and the path/speed profile is mirror-symmetric around every boundary and every crossing.

Prediction of c_{m+1} once the cube has passed B_m: arc travelled since B_m at time tau maps
by symmetry to the arc before B_m at time B_m - delta(tau); delta = r (tau - B_m) with
r = w_{m+1}/w_m, and c_{m+1} = B_m + (B_m - c_m) / r.
Before B_m the best guess is r = 1 (c_{m+1} = 2 B_m - c_m ... i.e. same rate).
A second, history-based estimator (time-warp against the previous pass through the same
positions in the same direction) is used as a cross-check.
"""
import numpy as np

R_CROSS = 0.035     # a pass with min distance below this counts as a crossing
R_IN = 0.06         # entry/exit radius for the symmetric-midpoint crossing estimate
MAX_GAP = 5         # frames; longer gaps are not interpolated


def fill_track(ts, xys):
    """Return (t_grid, P) with P[i] the position at frame t_grid[i]; gaps <= MAX_GAP are
    linearly interpolated, longer gaps are NaN."""
    ts = np.asarray(ts, float)
    xys = np.asarray(xys, float)
    if len(ts) == 0:
        return np.zeros(0), np.zeros((0, 2))
    t0, t1 = int(ts[0]), int(ts[-1])
    grid = np.arange(t0, t1 + 1)
    P = np.full((len(grid), 2), np.nan)
    idx = (ts - t0).astype(int)
    P[idx] = xys
    known = ~np.isnan(P[:, 0])
    kt = grid[known]
    for i in range(len(grid)):
        if known[i]:
            continue
        j = np.searchsorted(kt, grid[i])
        if 0 < j < len(kt) and kt[j] - kt[j - 1] <= MAX_GAP + 1:
            a, b = kt[j - 1], kt[j]
            f = (grid[i] - a) / (b - a)
            P[i] = (1 - f) * P[a - t0] + f * P[b - t0]
    return grid, P


def detect_crossings(grid, rel):
    """Sub-frame times at which the cube passes through the target (rel = pos - target)."""
    d = np.hypot(rel[:, 0], rel[:, 1])
    n = len(d)
    out = []
    i = 0
    while i < n:
        if not np.isnan(d[i]) and d[i] < R_IN:
            j = i
            while j + 1 < n and (np.isnan(d[j + 1]) or d[j + 1] < R_IN):
                j += 1
            if j + 1 >= n:
                break  # pass still in progress
            seg = d[i:j + 1]
            if np.all(np.isnan(seg)) or np.nanmin(seg) > R_CROSS:
                i = j + 1
                continue
            # (1) projection of positions around the minimum onto the motion direction
            k = i + int(np.nanargmin(seg))
            tc = None
            lo, hi = max(0, k - 2), min(n, k + 3)
            pts = rel[lo:hi]
            ok = ~np.isnan(pts[:, 0])
            if ok.sum() >= 3:
                tt = grid[lo:hi][ok].astype(float)
                pp = pts[ok]
                v = np.polyfit(tt, pp, 1)[0]
                if np.linalg.norm(v) > 1e-4:
                    u = v / np.linalg.norm(v)
                    s = pp @ u
                    p = np.polyfit(tt, s, 1)
                    if abs(p[0]) > 1e-5:
                        tc = -p[1] / p[0]
            # (2) symmetric midpoint between the R_IN entry and exit (sub-frame)
            tm = None
            if i > 0 and not np.isnan(d[i - 1]) and not np.isnan(d[i]) and not np.isnan(d[j]) \
                    and not np.isnan(d[j + 1]):
                te = grid[i - 1] + (d[i - 1] - R_IN) / (d[i - 1] - d[i] + 1e-12)
                tx = grid[j] + (R_IN - d[j]) / (d[j + 1] - d[j] + 1e-12)
                tm = 0.5 * (te + tx)
            if tc is None or not (grid[i] - 1 <= tc <= grid[j] + 1):
                tc = tm
            elif tm is not None and abs(tc - tm) > 1.5:
                tc = tm
            if tc is not None:
                if out and tc - out[-1] < 4:
                    pass
                else:
                    out.append(float(tc))
            i = j + 1
        else:
            i += 1
    return out


def boundaries(cross, b0=0.0):
    B = [b0]
    for c in cross:
        B.append(2 * c - B[-1])
    return B


def cum_arc(P):
    """Cumulative arc length along the gap-filled track (NaN steps count 0)."""
    st = np.hypot(*np.diff(P, axis=0).T)
    st = np.nan_to_num(st, nan=0.0)
    return np.concatenate([[0.0], np.cumsum(st)])


def interp_at(grid, S, t):
    return float(np.interp(t, grid, S))


def inv_interp(grid, S, s):
    """Time at which the (monotone) cumulative arc S reaches s."""
    return float(np.interp(s, S, grid))


def predict_next(ts, xys, target_xy, t_now, b0=-1.0, min_after=2):
    """Predict the next crossing c_{m+1}.

    Returns dict(m, cross, B, c_next, method, r, n_used, c_hist)."""
    grid, P = fill_track(ts, xys)
    out = dict(m=0, cross=[], B=[b0], c_next=None, method='none', r=None, n_used=0, c_hist=None)
    if len(grid) < 4:
        return out
    rel = P - np.asarray(target_xy, float)
    cross = detect_crossings(grid, rel)
    B = boundaries(cross, b0)
    m = len(cross)
    out.update(m=m, cross=cross, B=B)
    S = cum_arc(P)
    Bm = B[-1]
    if m == 0:
        # first crossing: no rate reference; straight-line arrival estimate when close
        d = np.hypot(*rel[-1])
        k = min(4, len(grid) - 1)
        v = (S[-1] - S[-1 - k]) / k if k > 0 else 0
        if v > 1e-4 and not np.isnan(d):
            out.update(c_next=float(grid[-1] + d / v), method='straight')
        return out
    cm = cross[-1]
    half = Bm - cm          # duration of the departure half (c_m -> B_m) at rate w_m
    if half <= 1:
        return out
    if t_now < Bm + min_after:
        out.update(c_next=float(Bm + half), method='same-rate')
    else:
        # arc symmetry around B_m
        SB = interp_at(grid, S, Bm)
        taus, dels = [], []
        for tau in range(int(np.floor(Bm)) + 1, int(grid[-1]) + 1):
            if tau - Bm < 0.5:
                continue
            i = tau - int(grid[0])
            if i < 0 or i >= len(grid) or np.isnan(P[i, 0]):
                continue
            a = S[i] - SB
            if a <= 0:
                continue
            s_before = SB - a
            if s_before < interp_at(grid, S, cm):
                continue
            delta = Bm - inv_interp(grid, S, s_before)
            taus.append(tau - Bm)
            dels.append(delta)
        if len(taus) >= 1:
            x = np.array(taus)
            y = np.array(dels)
            # use the most recent points (rate constant after B_m), weight by lever arm
            r = float((x @ y) / (x @ x))
            if r > 0.1:
                out.update(c_next=float(Bm + half / r), method='arc-mirror', r=r, n_used=len(x))
        if out['c_next'] is None:
            out.update(c_next=float(Bm + half), method='same-rate')
    # history time-warp cross-check (same positions & direction in an earlier approach)
    try:
        ch = history_warp(grid, P, cross, B, t_now)
        out['c_hist'] = ch
    except Exception:
        pass
    return out


def history_warp(grid, P, cross, B, t_now, k_max=6):
    m = len(cross)
    if m < 1:
        return None
    Bm = B[-1]
    g0 = int(grid[0])
    hist_end = cross[-1] - 3
    hi = [i for i in range(len(grid)) if grid[i] < hist_end and not np.isnan(P[i, 0])]
    if len(hi) < 6:
        return None
    H = P[hi]
    Ht = grid[hi].astype(float)
    V = np.gradient(H, axis=0)
    pairs = []
    for tau in range(int(np.floor(Bm)) + 1, int(t_now) + 1):
        i = tau - g0
        if i <= 0 or i >= len(grid) or np.isnan(P[i, 0]) or np.isnan(P[i - 1, 0]):
            continue
        p = P[i]
        v = P[i] - P[i - 1]
        dd = np.hypot(*(H - p).T)
        cosv = (V @ v) / (np.linalg.norm(V, axis=1) * np.linalg.norm(v) + 1e-9)
        dd[cosv < 0.7] = np.inf
        j = int(np.argmin(dd))
        if not np.isfinite(dd[j]) or dd[j] > 0.02:
            continue
        # sub-frame refinement along the local velocity
        vj = V[j]
        sp = np.linalg.norm(vj)
        if sp < 1e-4:
            continue
        h = Ht[j] + float((p - H[j]) @ vj) / sp ** 2
        nxt = [c for c in cross if c > h]
        if not nxt:
            continue
        cj = nxt[0]
        k = cross.index(cj)
        Bj = B[k]  # boundary before crossing cj
        if h < Bj + 0.5:
            continue  # matched point lies in a departure half
        pairs.append((tau, cj - h))
    pairs = pairs[-k_max:]
    if len(pairs) < 2:
        return None
    x = np.array([p[0] for p in pairs], float)
    y = np.array([p[1] for p in pairs], float)
    # y = r (c - x)
    A = np.stack([np.ones_like(x), -x], 1)
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    rc, r = sol
    if r <= 0.1:
        return None
    return float(rc / r)


def a_half_estimate(grid, S, P, cross, b0=-1.0):
    """Arc length of a half segment (boundary -> crossing). Completed excursions give
    arc(c_k -> c_{k+1}) / 2; the first approach gives arc(B_0 -> c_1)."""
    ests = []
    for k in range(len(cross) - 1):
        ests.append(0.5 * (interp_at(grid, S, cross[k + 1]) - interp_at(grid, S, cross[k])))
    if ests:
        return float(np.median(ests)), 'excursions'
    if cross:
        a = interp_at(grid, S, cross[0]) - interp_at(grid, S, grid[0])
        # extend back from the first observation to B_0 at the initial speed
        if len(grid) > 2:
            v0 = S[2] - S[1] if not np.isnan(P[1, 0]) else 0.0
            a += max(0.0, grid[0] - b0) * v0
        return float(a), 'first'
    return None, 'none'


def predict_mirror_c(ts, xys, target_xy, t_now, b0=-1.0, k_max=8):
    """Mirror around the last crossing c_m: on the approach to c_{m+1}, the remaining arc
    s_rem = 2 A_half - a(tau) was covered at time T_dep(s_rem) after c_m on departure (rate
    w_m), so T_dep(s_rem(tau)) = r (c_{m+1} - tau)."""
    grid, P = fill_track(ts, xys)
    out = dict(m=0, cross=[], c_next=None, method='none', r=None, n_used=0, a_half=None)
    if len(grid) < 4:
        return out
    rel = P - np.asarray(target_xy, float)
    cross = detect_crossings(grid, rel)
    out.update(m=len(cross), cross=cross)
    if not cross:
        return out
    S = cum_arc(P)
    A, how = a_half_estimate(grid, S, P, cross, b0)
    out['a_half'] = A
    if A is None or A <= 0.01:
        return out
    cm = cross[-1]
    Sc = interp_at(grid, S, cm)
    # departure: time after c_m to reach arc s (only up to A_half, rate w_m)
    taus, ys = [], []
    for tau in range(int(np.ceil(cm)), int(grid[-1]) + 1):
        i = tau - int(grid[0])
        if i < 0 or i >= len(grid) or np.isnan(P[i, 0]):
            continue
        a = S[i] - Sc
        s_rem = 2 * A - a
        if s_rem >= A * 0.98 or s_rem <= 0:
            continue  # still on the departure half (or past the target)
        T = inv_interp(grid, S, Sc + s_rem) - cm
        taus.append(float(tau))
        ys.append(T)
    taus, ys = taus[-k_max:], ys[-k_max:]
    if len(taus) >= 2:
        x = np.array(taus)
        y = np.array(ys)
        A_ = np.stack([np.ones_like(x), -x], 1)
        rc, r = np.linalg.lstsq(A_, y, rcond=None)[0]
        if r > 0.1:
            out.update(c_next=float(rc / r), method='mirror-c', r=float(r), n_used=len(x))
            return out
    if len(taus) == 1:
        # single point: assume the line through it with r estimated from y/(c - tau) unknown;
        # fall back to the same-rate guess
        pass
    # before the boundary (or too few points): same-rate guess c_{m+1} = c_m + 2 (B_m - c_m)
    vdep = None
    i_now = int(grid[-1]) - int(grid[0])
    a_now = S[i_now] - Sc
    if a_now > 0:
        # same rate: time to cover 2A from c_m equals 2 * time to cover A on departure
        if a_now >= A:
            tA = inv_interp(grid, S, Sc + A) - cm
            out.update(c_next=float(cm + 2 * tA), method='same-rate')
    return out
