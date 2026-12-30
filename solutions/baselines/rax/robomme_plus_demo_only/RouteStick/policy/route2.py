"""Route inference for RouteStick v2 (targets known from the first video frame).

Model (fit on 3 demos, all moves): five targets on a line; the stick descends from the start
pose to target k0 (arrival at step D), then performs M moves to adjacent targets. Each move
takes T steps: a dwell of T-43 steps at the target and a 43-step arc following TEMPLATE
(normalized by the target spacing, perpendicular side s=+-1 relative to the travel direction).
A red marker shows the most recently visited target (absent for a few steps after arrival).

Observations per frame: step time, marker target index (or None), CNN tcp xy estimate (or None).
Exhaustive search over (D, T) with a DP over (move, current target) for each M.
"""
import numpy as np, os
_HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = np.load(os.path.join(_HERE, 'template2.npy'))  # (44,2) along, perp (units of spacing)
ARC = TEMPLATE.shape[0] - 1  # 43 steps

SIG_ROUTE = 0.03
SIG_DESC = 0.08
CAP = 9.0
MARK_WRONG = 25.0
MARK_MISSING = 2.0
MARK_GRACE = 10


def perp(u):
    return np.array([-u[1], u[0]])


def arc_point(A, B, s, ph):
    """ph in [0,1] along the arc from A to B on side s."""
    L = np.linalg.norm(B - A); u = (B - A) / max(L, 1e-9); n = perp(u)
    x = ph * ARC; i = int(np.clip(np.floor(x), 0, ARC - 1)); f = x - i
    tp = TEMPLATE[i] * (1 - f) + TEMPLATE[i + 1] * f
    return A + L * (tp[0] * u + tp[1] * s * n)


def pos_cost(p, q, sig):
    if p is None:
        return 0.0
    r2 = float(np.sum((np.asarray(p) - q) ** 2)) / sig ** 2
    return min(r2, CAP)


def marker_cost(obs, pred, near_transition, prev=None):
    """obs: observed marker index or None; pred: predicted last-visited index or None.
    Within the grace window after an arrival, None and the previous target are also allowed."""
    if near_transition and (obs is None or obs == prev or obs == pred):
        return 0.0
    if obs is None:
        return MARK_MISSING if pred is not None else 0.0
    if pred is None:
        return MARK_WRONG
    return 0.0 if obs == pred else MARK_WRONG


def infer(tg, S0, frames, L=None, L_range=None, D_grid=None, T_grid=None, M_max=12):
    """tg: (K,2) ordered targets; S0: start xy (or None); frames: list of dict(t, mk, xy).
    L: exact video length (step of the execution-start frame) if known.
    L_range: (lo, hi) bounds for L when not known exactly.
    Returns list of candidate dicts sorted by cost."""
    tg = np.asarray(tg, float); K = len(tg)
    if D_grid is None:
        D_grid = np.arange(60, 151, 2)
    if T_grid is None:
        T_grid = np.arange(46, 66, 1)
    ts = np.array([f['t'] for f in frames], float)
    t_last = ts.max() if len(ts) else 0.0
    results = []
    for D in D_grid:
        for T in T_grid:
            if L is not None:
                Ms = [m for m in range(1, M_max + 1) if L - 18 <= D + m * T <= L - 2]
            else:
                lo, hi = L_range if L_range is not None else (t_last + 1, t_last + 60)
                Ms = [m for m in range(1, M_max + 1) if lo - 18 <= D + m * T <= hi - 2]
            if not Ms:
                continue
            Mmax = max(Ms)
            # assign each frame to a phase: descent (t<D), move j (D+jT <= t < D+(j+1)T)
            jidx = np.floor((ts - D) / T).astype(int)
            # DP: cost[k] after deciding moves 0..j-1, current target k
            INF = 1e18
            # descent + start target choice
            cost = np.full(K, INF); back = []
            for k0 in range(K):
                c = 0.0
                for f, t, j in zip(frames, ts, jidx):
                    if t < D:
                        if S0 is not None:
                            q = np.asarray(S0) + (tg[k0] - np.asarray(S0)) * np.clip(t / D, 0, 1)
                            c += pos_cost(f['xy'], q, SIG_DESC)
                        c += marker_cost(f['mk'], None, False)
                cost[k0] = c
            prevk = [None] * K
            # helper: cost of frames in window of move j given (k_from, k_to, side), or dwell at k_from
            def window_cost(j, ka, kb, s, prev_of_ka):
                c = 0.0
                arr_j = D + j * T
                for f, t, jj in zip(frames, ts, jidx):
                    if jj != j:
                        continue
                    ph_t = t - arr_j  # steps since arrival at ka
                    depart = T - ARC
                    if kb is None or ph_t < depart:
                        q = tg[ka]
                    else:
                        q = arc_point(tg[ka], tg[kb], s, (ph_t - depart) / ARC)
                    c += pos_cost(f['xy'], q, SIG_ROUTE)
                    c += marker_cost(f['mk'], ka, ph_t < MARK_GRACE, prev_of_ka)
                return c
            finals = {}
            for j in range(Mmax + 1):
                # frames in window j with the robot ending (M == j): dwell at current target forever
                if j in Ms:
                    for k in range(K):
                        if cost[k] >= INF:
                            continue
                        c_end = cost[k]
                        for f, t, jj in zip(frames, ts, jidx):
                            if jj >= j:
                                ph_t = t - (D + j * T)
                                c_end += pos_cost(f['xy'], tg[k], SIG_ROUTE)
                                c_end += marker_cost(f['mk'], k, ph_t < MARK_GRACE and jj == j, prevk[k])
                        finals[(j, k)] = c_end
                if j == Mmax:
                    break
                new = np.full(K, INF); bk = [None] * K
                for k in range(K):
                    if cost[k] >= INF:
                        continue
                    for d in (1, -1):
                        k2 = k + d
                        if k2 < 0 or k2 >= K:
                            continue
                        for s in (1, -1):
                            c = cost[k] + window_cost(j, k, k2, s, prevk[k])
                            if c < new[k2]:
                                new[k2] = c; bk[k2] = (k, d, s)
                back.append(bk); cost = new
                prevk = [bk[k][0] if bk[k] is not None else None for k in range(K)]
            for (M, k), c in finals.items():
                # backtrack
                route = []; kk = k; ok = True
                for j in range(M - 1, -1, -1):
                    b = back[j][kk]
                    if b is None:
                        ok = False; break
                    pk, d, s = b; route.append((d, s)); kk = pk
                if not ok:
                    continue
                route = route[::-1]
                results.append(dict(cost=c, D=int(D), T=int(T), M=M, k0=kk, route=route))
    results.sort(key=lambda r: r['cost'])
    return results


def route_targets(k0, route):
    ks = [k0]
    for d, _ in route:
        ks.append(ks[-1] + d)
    return ks


def summarize(results, n=5):
    out = []
    seen = set()
    for r in results:
        key = (r['k0'], tuple(r['route']))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= n:
            break
    return out
