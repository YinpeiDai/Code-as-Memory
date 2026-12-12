"""Ring detection and multi-target tracking through the instruction video (no imports).

RoboMME-Plus targets (identical bullseyes) are permuted repeatedly during the video: two or more
targets travel along curved paths and exchange their resting sites, sometimes behind the arm.
Rings are detected per frame with a matched disk filter on a world-XY grid; tracks follow them
with a constant-turn motion model; resting rings stay at the fixed sites."""

PK_G = 0.005
PK_X0, PK_X1, PK_Y0, PK_Y1 = -0.5, 0.3, -0.45, 0.45


def _pk_kernel_fft(nx, ny):
    r = np.arange(-14, 15) * PK_G
    gx, gy = np.meshgrid(r, r, indexing='ij')
    d = np.hypot(gx, gy)
    pos = (d < 0.045).astype(float)
    neg = ((d > 0.05) & (d < 0.068)).astype(float)
    k = pos - neg * (pos.sum() / neg.sum())
    K = np.zeros((nx, ny))
    K[:29, :29] = k
    K = np.roll(np.roll(K, -14, 0), -14, 1)
    return np.fft.rfft2(K), float(pos.sum())


def _ring_peaks(frame, calib, kf, ks, nx, ny, thr=0.15, max_n=10):
    """Ring centres [(x, y, score)] in one frame; score = disk-filter response / disk area."""
    pts = _target_points(frame, 1, calib)
    H = np.zeros((nx, ny))
    if len(pts):
        ix = ((pts[:, 0] - PK_X0) / PK_G).astype(int)
        iy = ((pts[:, 1] - PK_Y0) / PK_G).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        H[ix[ok], iy[ok]] = 1.0
    R = np.fft.irfft2(np.fft.rfft2(H) * kf, s=(nx, ny))
    out = []
    for _ in range(max_n):
        i = np.unravel_index(int(np.argmax(R)), R.shape)
        v = float(R[i]) / ks
        if v < thr:
            break
        out.append((PK_X0 + (i[0] + 0.5) * PK_G, PK_Y0 + (i[1] + 0.5) * PK_G, v))
        R[max(0, i[0] - 10):i[0] + 11, max(0, i[1] - 10):i[1] + 11] = -1e9
    return out


def _video_peaks(frames, calib):
    nx = int(round((PK_X1 - PK_X0) / PK_G))
    ny = int(round((PK_Y1 - PK_Y0) / PK_G))
    kf, ks = _pk_kernel_fft(nx, ny)
    return [_ring_peaks(f, calib, kf, ks, nx, ny) for f in frames]


def _perms(m, k):
    if k == 0:
        return [[]]
    out = []
    for p in _perms(m, k - 1):
        for i in range(m):
            if i not in p:
                out.append(p + [i])
    return out


def _assign(A, B):
    """Rows of A to distinct rows of B (len(A) <= len(B)) with minimum total distance."""
    if len(A) == 0:
        return []
    best, bc = None, 1e9
    for p in _perms(len(B), len(A)):
        c = sum(float(np.hypot(*(A[i] - B[p[i]]))) for i in range(len(A)))
        if c < bc:
            bc, best = c, p
    return best


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _resolve(lim, open_s, last, sites, dep):
    """Pair unresolved tracks with open sites: min total (distance from last-seen position) with a
    0.3 m penalty for returning to the site the track departed from (a moved ring changes site)."""
    def cost(k, s_):
        return float(np.hypot(*(last[k] - sites[s_]))) + (0.3 if s_ == dep[k] else 0.0)
    best, bc = [], 1e9
    if len(lim) <= len(open_s):
        for p in _perms(len(open_s), len(lim)):
            c = sum(cost(lim[i], open_s[p[i]]) for i in range(len(lim)))
            if c < bc:
                bc, best = c, [(lim[i], open_s[p[i]]) for i in range(len(lim))]
    else:
        for p in _perms(len(lim), len(open_s)):
            c = sum(cost(lim[p[i]], open_s[i]) for i in range(len(open_s)))
            if c < bc:
                bc, best = c, [(lim[p[i]], open_s[i]) for i in range(len(open_s))]
    return best


MISS_COST = 0.045


def _best_joint(cands):
    """Jointly assign travelling tracks to distinct peaks: cands = [(track, [(cost, peak), ...])].

    Minimises total cost with MISS_COST for a track left unmatched (branch and bound).
    Returns [(track, peak)]."""
    order = sorted(cands, key=lambda c: len(c[1]))
    best = [1e9, []]
    lo = [0.0] * (len(order) + 1)
    for i in range(len(order) - 1, -1, -1):
        m = min([c for c, _ in order[i][1]] + [MISS_COST])
        lo[i] = lo[i + 1] + m
    stack = [(0, 0.0, [], frozenset())]
    while stack:
        i, cost, chosen, usedp = stack.pop()
        if cost + lo[i] >= best[0]:
            continue
        if i == len(order):
            best[0] = cost
            best[1] = chosen
            continue
        k, opts = order[i]
        stack.append((i + 1, cost + MISS_COST, chosen, usedp))
        for c, j in reversed(opts):
            if j not in usedp:
                stack.append((i + 1, cost + c, chosen + [(k, j)], usedp | {j}))
    return best[1]


def _track_targets(P, sites, thr=0.15, dbg=None):
    """Follow every target through the per-frame peaks P from the resting sites of frame 0.

    Returns (out, log): out[t][k] = site index of track k at frame t (-1 while travelling or
    unresolved). Track k starts at site k. Resting rings keep their site while another ring passes;
    lost travelling tracks become 'limbo' and are resolved onto occupied unclaimed sites when the
    scene is quiet (no off-site rings), else at the end by minimum-distance assignment."""
    sites = np.asarray(sites, float)
    n = len(sites)
    T = sites.copy()
    V = np.zeros((n, 2))
    W = np.zeros(n)
    lost = np.zeros(n)
    state = ['rest'] * n
    site_of = list(range(n))
    dep = list(range(n))
    far = [False] * n
    rmiss = [0] * n
    last = T.copy()
    quiet = 0
    out = [list(site_of)]
    log = []
    for t in range(1, len(P)):
        pk = np.array([p[:2] for p in P[t] if p[2] >= thr], float).reshape(-1, 2)
        strong = np.array([p[2] >= 0.2 for p in P[t] if p[2] >= thr], bool)
        if len(pk):
            dmat = np.sqrt(((pk[:, None, :] - sites[None, :, :]) ** 2).sum(2))
            dsite = dmat.min(1)
            nsite = dmat.argmin(1)
        else:
            dsite = np.zeros(0)
            nsite = np.zeros(0, int)
        Vr = np.array([_rot(V[k], W[k]) for k in range(n)])
        pred = T + Vr
        used = set()
        done = set()
        restpos = [T[m] for m in range(n) if state[m] == 'rest']
        onrest = [any(float(np.hypot(*(pk[j] - q))) < 0.03 for q in restpos) for j in range(len(pk))]
        cands = []
        for k in range(n):
            if state[k] != 'move':
                continue
            gate = 0.06 + 0.012 * min(lost[k], 8)
            opts = []
            for j in range(len(pk)):
                dd = float(np.hypot(*(pred[k] - pk[j])))
                if dd < gate:
                    opts.append((dd + (0.05 if onrest[j] else 0.0), j))
            opts.sort()
            cands.append((k, opts[:4]))
        for k, j in _best_joint(cands):
            done.add(k)
            used.add(j)
            if onrest[j]:
                T[k] = pred[k]
                V[k] = Vr[k]
                lost[k] += 1
                continue
            nv = pk[j] - T[k]
            if lost[k] == 0 and np.hypot(*nv) > 0.006 and np.hypot(*V[k]) > 0.006:
                da = math.atan2(V[k][0] * nv[1] - V[k][1] * nv[0], V[k][0] * nv[0] + V[k][1] * nv[1])
                W[k] = 0.6 * W[k] + 0.4 * float(np.clip(da, -0.2, 0.2))
            V[k] = 0.5 * Vr[k] + 0.5 * nv if lost[k] == 0 else Vr[k]
            T[k] = pk[j]
            last[k] = pk[j]
            lost[k] = 0
            if dep[k] >= 0 and float(np.hypot(*(pk[j] - sites[dep[k]]))) > 0.05:
                far[k] = True
        for k in range(n):
            if state[k] == 'move' and k not in done:
                lost[k] += 1
                V[k] = Vr[k] * 0.9
                W[k] *= 0.8
                T[k] = T[k] + V[k]
        pairs = []
        for k in range(n):
            if state[k] != 'rest':
                continue
            for j in range(len(pk)):
                if j in used:
                    continue
                dd = float(np.hypot(*(T[k] - pk[j])))
                if dd < 0.03:
                    pairs.append((dd, k, j))
        pairs.sort()
        for _, k, j in pairs:
            if k in done or j in used:
                continue
            done.add(k)
            used.add(j)
            busy = any(state[m] == 'move' and float(np.hypot(*(T[m] - T[k]))) < 0.08 for m in range(n))
            if busy:
                continue
            V[k] = pk[j] - T[k]
            T[k] = pk[j]
            last[k] = pk[j]
            if dsite[j] > 0.012 or int(nsite[j]) != site_of[k]:
                dep[k] = site_of[k]
                far[k] = False
                state[k] = 'move'
                W[k] = 0.0
                lost[k] = 0
        # a resting ring whose own peak is missing may have left quickly: take a nearby free peak
        for k in range(n):
            if state[k] == 'rest' and k not in done:
                rmiss[k] += 1
            elif state[k] == 'rest':
                rmiss[k] = 0
        for k in range(n):
            if state[k] != 'rest' or k in done or rmiss[k] < 2:
                continue
            best_j, bd = None, 0.07
            for j in range(len(pk)):
                if j in used or dsite[j] <= 0.03:
                    continue
                dd = float(np.hypot(*(T[k] - pk[j])))
                if dd < bd and not any(state[m] == 'move' and float(np.hypot(*(T[m] - pk[j]))) < 0.09
                                       for m in range(n)):
                    best_j, bd = j, dd
            if best_j is not None:
                j = best_j
                done.add(k)
                used.add(j)
                dep[k] = site_of[k]
                far[k] = False
                V[k] = pk[j] - T[k]
                T[k] = pk[j]
                last[k] = pk[j]
                state[k] = 'move'
                W[k] = 0.0
                lost[k] = 0
        free = [j for j in range(len(pk)) if j not in used and dsite[j] > 0.03]
        lim = [k for k in range(n) if state[k] == 'limbo']
        for j in free:
            if not lim:
                break
            k = min(lim, key=lambda m: float(np.hypot(*(last[m] - pk[j]))))
            if float(np.hypot(*(last[k] - pk[j]))) < 0.25:
                state[k] = 'move'
                T[k] = pk[j]
                last[k] = pk[j]
                V[k] = 0.0
                W[k] = 0.0
                lost[k] = 0
                lim.remove(k)
                used.add(j)
        for k in range(n):
            if state[k] == 'move' and lost[k] > 12:
                state[k] = 'limbo'
        offsite = bool(np.any((dsite > 0.015) & strong)) if len(pk) else False
        quiet = 0 if offsite else quiet + 1
        if quiet >= 3:
            claimed = {}
            for k in range(n):
                if state[k] == 'rest':
                    claimed[site_of[k]] = k
            occupied = set(int(nsite[j]) for j in range(len(pk)) if dsite[j] < 0.015 and strong[j])
            for k in range(n):
                if state[k] == 'move' and lost[k] == 0:
                    dd = np.hypot(*(sites - T[k]).T)
                    if dd.min() < 0.03:
                        s = int(np.argmin(dd))
                        if s in claimed:
                            o = claimed[s]
                            state[o] = 'limbo'
                            site_of[o] = -1
                        state[k] = 'rest'
                        site_of[k] = s
                        claimed[s] = k
                        T[k] = sites[s]
                        V[k] = 0.0
                        W[k] = 0.0
            for k in range(n):
                if state[k] == 'move':
                    state[k] = 'limbo'
                    site_of[k] = -1
            lim = [k for k in range(n) if state[k] == 'limbo']
            open_s = [s for s in range(n) if s not in claimed and s in occupied]
            if lim and open_s:
                prs = _resolve(lim, open_s, last, sites, [dep[k] if far[k] else -1 for k in range(n)])
                for k, s in prs:
                    state[k] = 'rest'
                    site_of[k] = s
                    T[k] = sites[s]
                    last[k] = sites[s]
                    V[k] = 0.0
                    W[k] = 0.0
                    lost[k] = 0
                    log.append([t, int(k), int(s)])
        out.append([site_of[k] if state[k] == 'rest' else -1 for k in range(n)])
        if dbg is not None:
            dbg.append((T.copy(), list(state), lost.copy()))
    claimed = set(site_of[k] for k in range(n) if state[k] == 'rest')
    lim = [k for k in range(n) if state[k] != 'rest']
    open_s = [s for s in range(n) if s not in claimed]
    if lim and len(lim) <= len(open_s):
        for k, s_ in _resolve(lim, open_s, last, sites, [dep[k] if far[k] else -1 for k in range(n)]):
            site_of[k] = s_
            state[k] = 'rest'
        log.append([len(P), 'final', [int(k) for k in lim]])
        out[-1] = list(site_of)
    return out, log


def _track_at_site(out, idx, site):
    """Track resting at `site` at frame idx (searching nearest frames if it is unresolved there)."""
    for dt in range(0, len(out)):
        for t in (idx - dt, idx + dt):
            if 0 <= t < len(out) and site in out[t]:
                return out[t].index(site)
    return None
