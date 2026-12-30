"""Target-swap tracking. During a swap of slots a,b each target moves on an ellipse centred on the
midpoint: semi-axis r=|ab|/2 along ab, semi-axis H~0.16 m perpendicular (measured in demos),
lasting ~27 steps. Off-slot purple blobs (front camera, table plane) are matched to pair ellipses."""
import numpy as np
from perception import color_masks, blobs, pixel_to_plane

H_PERP = 0.16
WIN = 34


def frame_blobs(img, min_area=20, m=None):
    if m is None:
        m = color_masks(img)['purple']
    out = []
    for b in blobs(m, min_area, dilate=2):
        w = pixel_to_plane(b['u'], b['v'], 0.006)
        out.append((float(w[0]), float(w[1]), b['area']))
    return out


def _offslot(blist, SW, slot_r=0.022):
    lo = SW.min(0) - 0.25
    hi = SW.max(0) + 0.25
    offs = []
    for x, y, a in blist:
        p = np.array([x, y])
        if np.any(p < lo) or np.any(p > hi):
            continue
        if np.hypot(*(SW - p).T).min() < slot_r:
            continue
        offs.append(p)
    return offs


def detect_swaps(frames, slots, t0=0, t1=None, log=None, tol=0.012, static_n=25, min_score=20, vac=0.35):
    SW = np.array([s['world'] for s in slots])
    n = len(SW)
    t1 = len(frames) if t1 is None else t1
    offs_t = []
    HH, WW = 256, 256
    vv, uu = np.mgrid[0:HH, 0:WW]
    disks = [((uu - s['u']) ** 2 + (vv - s['v']) ** 2) <= s['r'] ** 2 for s in slots]
    base = None
    pres = np.ones((t1 - t0, n))
    for t in range(t0, t1):
        if frames[t] is None:
            offs_t.append([])
            continue
        pm = color_masks(frames[t])['purple']
        if base is None:
            base = [max(1, int((pm & d).sum())) for d in disks]
        pres[t - t0] = [(pm & d).sum() / b for d, b in zip(disks, base)]
        offs_t.append(_offslot(frame_blobs(frames[t], m=pm), SW))
    # static artefacts
    pts = [p for offs in offs_t for p in offs]
    if pts:
        P = np.array(pts)
        stat = []
        for k in range(len(P)):
            stat.append((np.hypot(*(P - P[k]).T) < 0.008).sum() > static_n)
        k = 0
        new = []
        for offs in offs_t:
            keep = []
            for p in offs:
                if not stat[k]:
                    keep.append(p)
                k += 1
            new.append(keep)
        offs_t = new
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    geo = {}
    for i, j in pairs:
        mid = (SW[i] + SW[j]) / 2
        r = np.hypot(*(SW[j] - SW[i])) / 2
        u = (SW[j] - SW[i]) / (2 * r)
        geo[(i, j)] = (mid, r, u, np.array([-u[1], u[0]]))
    T = len(offs_t)
    # matches[pair] = list of (t, alpha)
    matches = {pr: [] for pr in pairs}
    for ti, offs in enumerate(offs_t):
        for p in offs:
            for pr in pairs:
                mid, r, u, nn = geo[pr]
                q = p - mid
                al = q @ u / r
                if abs(al) > 1.0:
                    continue
                be = abs(q @ nn)
                if abs(be - H_PERP * np.sqrt(max(0.0, 1 - al * al))) < tol:
                    matches[pr].append((ti, al))
    # candidate windows per pair
    cands = []
    for pr, ms in matches.items():
        if not ms:
            continue
        ts = np.array([m[0] for m in ms])
        als = np.array([m[1] for m in ms])
        for s in sorted(set(ts.tolist())):
            sel = (ts >= s) & (ts < s + WIN)
            k = int(sel.sum())
            if k < 5:
                continue
            bins = set(np.clip(((als[sel] + 1) / 2 * 5).astype(int), 0, 4).tolist())
            if len(bins) < 3:
                continue
            nfr = len(set(ts[sel].tolist()))
            seg = pres[s + 8:min(T, s + 21)]
            if len(seg) and (seg[:, pr[0]].min() > vac or seg[:, pr[1]].min() > vac):
                continue
            cands.append(dict(pair=pr, start=s, score=k, nfr=nfr, bins=len(bins)))
    cands.sort(key=lambda c: (-c['score'], c['start']))
    chosen = []
    for c in cands:
        ok = True
        for d in chosen:
            overlap = abs(c['start'] - d['start']) < WIN - 4
            if overlap and (set(c['pair']) & set(d['pair'])):
                ok = False
                break
        if ok and c['score'] >= min_score and c['nfr'] >= 12:
            chosen.append(c)
    chosen.sort(key=lambda c: c['start'])
    out = [dict(start=t0 + c['start'], pair=list(c['pair']), score=c['score'], nfr=c['nfr'], bins=c['bins'])
           for c in chosen]
    return out


D_SWAP = 32


def detect_swaps_v2(frames, slots, log=None, tol=0.015, static_n=25, min_frac=0.45, vac=0.35, D=(26, 29, 32, 35)):
    """Timed model: swap (a,b) starting at s: both targets rotate 180deg about the midpoint,
    position(t) = mid +- (r cos(pi tau) u + H sin(pi tau) n), tau=(t-s)/D."""
    SW = np.array([s['world'] for s in slots])
    n = len(SW)
    T = len(frames)
    vv, uu = np.mgrid[0:256, 0:256]
    disks = [((uu - s['u']) ** 2 + (vv - s['v']) ** 2) <= s['r'] ** 2 for s in slots]
    base = None
    pres = np.ones((T, n))
    offs_t = []
    for t in range(T):
        if frames[t] is None:
            offs_t.append([])
            continue
        pm = color_masks(frames[t])['purple']
        if base is None:
            base = [max(1, int((pm & d).sum())) for d in disks]
        pres[t] = [(pm & d).sum() / b for d, b in zip(disks, base)]
        offs_t.append(_offslot(frame_blobs(frames[t], m=pm), SW, slot_r=0.018))
    pts = [p for offs in offs_t for p in offs]
    if pts:
        Pa = np.array(pts)
        stat = [(np.hypot(*(Pa - Pa[k]).T) < 0.008).sum() > static_n for k in range(len(Pa))]
        k = 0
        new = []
        for offs in offs_t:
            keep = []
            for p in offs:
                if not stat[k]:
                    keep.append(p)
                k += 1
            new.append(keep)
        offs_t = new
    K = max(1, max(len(o) for o in offs_t))
    Dmax = max(D) if isinstance(D, (list, tuple)) else D
    B = np.full((T + Dmax, K, 2), 1e3)
    for t, offs in enumerate(offs_t):
        for k, p in enumerate(offs):
            B[t, k] = p
    cands = []
    Ds = D if isinstance(D, (list, tuple)) else [D]
    for Dv in Ds:
        js = np.arange(3, Dv - 2)          # interior samples (targets off-slot)
        tau = js / float(Dv)
        for i in range(n):
            for j in range(i + 1, n):
                mid = (SW[i] + SW[j]) / 2
                r = np.hypot(*(SW[j] - SW[i])) / 2
                u = (SW[j] - SW[i]) / (2 * r)
                nn = np.array([-u[1], u[0]])
                for sgn in (1, -1):
                    off = np.outer(r * np.cos(np.pi * tau), u) + sgn * np.outer(H_PERP * np.sin(np.pi * tau), nn)
                    P1 = mid + off
                    P2 = mid - off
                    hit = np.zeros(T)
                    for jj, jv in enumerate(js):
                        Bj = B[jv:jv + T]
                        d1 = np.sqrt(((Bj - P1[jj]) ** 2).sum(-1)).min(-1)
                        d2 = np.sqrt(((Bj - P2[jj]) ** 2).sum(-1)).min(-1)
                        hit += (d1 < tol).astype(float) + (d2 < tol).astype(float)
                    frac = hit / (2.0 * len(js))
                    for s0 in np.nonzero(frac >= min_frac)[0]:
                        cands.append(dict(pair=(i, j), start=int(s0), frac=float(frac[s0]), sgn=sgn, D=Dv))
    # local maxima per pair over time
    cands.sort(key=lambda c: -c['frac'])
    chosen = []
    for c in cands:
        ok = True
        for d in chosen:
            if abs(c['start'] - d['start']) < min(c['D'], d['D']) - 4 and (set(c['pair']) & set(d['pair'])):
                ok = False
                break
        if not ok:
            continue
        a, b = c['pair']
        seg = pres[c['start'] + 10:min(T, c['start'] + c['D'] - 9)]
        if len(seg) and (seg[:, a].min() > vac or seg[:, b].min() > vac):
            continue
        chosen.append(c)
    chosen.sort(key=lambda c: c['start'])
    return [dict(start=c['start'], pair=list(c['pair']), frac=round(c['frac'], 2), D=c['D']) for c in chosen]


# ---------------------------------------------------------------- v3: vacancy-based
def slot_states(frames, depths, slots, step_occ=0.012):
    """Per frame/slot: purple presence fraction and depth-occlusion fraction."""
    T = len(frames)
    n = len(slots)
    vv, uu = np.mgrid[0:256, 0:256]
    disks = [((uu - s['u']) ** 2 + (vv - s['v']) ** 2) <= s['r'] ** 2 for s in slots]
    cnt = np.zeros((T, n))
    for t in range(T):
        if frames[t] is None:
            cnt[t] = np.nan
            continue
        pm = color_masks(frames[t])['purple']
        cnt[t] = [(pm & d).sum() for d in disks]
    base = np.maximum(1.0, np.nanpercentile(cnt, 80, axis=0))
    pres = cnt / base
    pres[np.isnan(pres)] = 1.0
    occ = np.zeros((T, n))
    if depths is not None and len(depths) == T and all(d is not None for d in depths[::max(1, T // 50)]):
        idx = [t for t in range(0, T, 3) if depths[t] is not None]
        table = np.percentile(np.array([depths[t] for t in idx]), 90, axis=0)
        for t in range(T):
            if depths[t] is None:
                continue
            for i, d in enumerate(disks):
                occ[t, i] = (depths[t][d] < table[d] - step_occ).mean()
    return pres, occ


def vacancy_runs(pres, occ, min_vac=10, bridge=8, pthr=0.3, othr=0.3):
    T, n = pres.shape
    vac = (pres < pthr) & (occ < othr)
    unk = occ >= othr
    runs = []
    for i in range(n):
        t = 0
        while t < T:
            if not vac[t, i]:
                t += 1
                continue
            s = t
            e = t
            nv = 0
            gap = 0
            while t < T:
                if vac[t, i]:
                    nv += 1
                    e = t + 1
                    gap = 0
                elif unk[t, i] and gap < bridge:
                    gap += 1
                else:
                    break
                t += 1
            if nv >= min_vac:
                runs.append(dict(slot=i, s=s, e=e, nv=nv))
    runs.sort(key=lambda r: r['s'])
    return runs


def _offslot_series(frames, slots, static_n=25):
    SW = np.array([s['world'] for s in slots])
    offs_t = []
    for t in range(len(frames)):
        if frames[t] is None:
            offs_t.append([])
            continue
        pm = color_masks(frames[t])['purple']
        offs_t.append(_offslot(frame_blobs(frames[t], m=pm), SW, slot_r=0.018))
    pts = [p for offs in offs_t for p in offs]
    if pts:
        Pa = np.array(pts)
        stat = [(np.hypot(*(Pa - Pa[k]).T) < 0.008).sum() > static_n for k in range(len(Pa))]
        k = 0
        new = []
        for offs in offs_t:
            keep = []
            for p in offs:
                if not stat[k]:
                    keep.append(p)
                k += 1
            new.append(keep)
        offs_t = new
    return offs_t


def pair_path_score(offs_t, SW, i, j, s_range, Ds=(26, 29, 32, 35), tol=0.02):
    """Best fraction of predicted ellipse positions (both targets) matched by off-slot blobs."""
    T = len(offs_t)
    mid = (SW[i] + SW[j]) / 2
    r = np.hypot(*(SW[j] - SW[i])) / 2
    u = (SW[j] - SW[i]) / (2 * r)
    nn = np.array([-u[1], u[0]])
    best = 0.0
    for D in Ds:
        js = np.arange(3, D - 2)
        tau = js / float(D)
        for sgn in (1, -1):
            off = np.outer(r * np.cos(np.pi * tau), u) + sgn * np.outer(H_PERP * np.sin(np.pi * tau), nn)
            for s0 in s_range:
                hit = 0
                for jj, jv in enumerate(js):
                    t = s0 + jv
                    if t < 0 or t >= T or not offs_t[t]:
                        continue
                    O = np.array(offs_t[t])
                    hit += (np.hypot(*(O - (mid + off[jj])).T).min() < tol)
                    hit += (np.hypot(*(O - (mid - off[jj])).T).min() < tol)
                best = max(best, hit / (2.0 * len(js)))
    return best


def detect_swaps_v3(frames, depths, slots, log=None):
    """Swaps from simultaneous vacancy of slots (target gone, slot not occluded by arm/cube)."""
    SW = np.array([s['world'] for s in slots])
    pres, occ = slot_states(frames, depths, slots)
    runs = vacancy_runs(pres, occ)
    # group overlapping runs
    groups = []
    for r in runs:
        placed = False
        for g in groups:
            for q in g:
                ov = min(r['e'], q['e']) - max(r['s'], q['s'])
                if ov >= 0.5 * min(r['e'] - r['s'], q['e'] - q['s']):
                    g.append(r)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            groups.append([r])
    offs_t = None
    out = []
    for g in groups:
        # one run per slot (keep longest)
        bys = {}
        for r in g:
            if r['slot'] not in bys or r['nv'] > bys[r['slot']]['nv']:
                bys[r['slot']] = r
        S = sorted(bys)
        s0 = min(bys[k]['s'] for k in S)
        e0 = max(bys[k]['e'] for k in S)
        if len(S) == 2:
            out.append(dict(start=s0 - 9, end=e0 + 9, pair=S, src='vac2'))
            continue
        if offs_t is None:
            offs_t = _offslot_series(frames, slots)
        sr = range(s0 - 16, s0 - 1, 2)
        sc = {}
        if len(S) < 2 and log:
            log(f'  vac single slot {S} {s0}-{e0}')
        for a in range(len(S)):
            for b in range(a + 1, len(S)):
                sc[(S[a], S[b])] = pair_path_score(offs_t, SW, S[a], S[b], sr)

        def best_matching(rem):
            if len(rem) < 2:
                return 0.0, []
            a = rem[0]
            bestv, bestm = -1, []
            for b in rem[1:]:
                rest = [x for x in rem if x not in (a, b)]
                v, m = best_matching(rest)
                v += sc[(a, b)]
                if v > bestv:
                    bestv, bestm = v, [(a, b)] + m
            if len(rem) % 2 == 1:   # allow leaving a out
                v, m = best_matching(rem[1:])
                if v > bestv:
                    bestv, bestm = v, m
            return bestv, bestm
        v, m = best_matching(S) if len(S) >= 2 else (0.0, [])
        if log:
            log(f'  vac group {S} {s0}-{e0} scores {[(k, round(x, 2)) for k, x in sc.items()]} -> {m}')
        for a, b in m:
            out.append(dict(start=s0 - 9, end=e0 + 9, pair=[a, b], src='vac%d' % len(S), score=round(sc[(a, b)], 2)))
        # leftover slot (partner's vacancy missed, e.g. occluded): find partner by path + weak vacancy
        used = {x for ab in m for x in ab}
        for a in S:
            if a in used:
                continue
            w0, w1 = max(0, s0 - 4), min(len(pres), e0 + 4)
            bestb, bestv = None, 0.0
            for b in range(len(slots)):
                if b == a or b in used:
                    continue
                weak = ((pres[w0:w1, b] < 0.45) | (occ[w0:w1, b] >= 0.3)).sum()
                if weak < 4:
                    continue
                v = pair_path_score(offs_t, SW, min(a, b), max(a, b), sr)
                if v > bestv:
                    bestb, bestv = b, v
            if log:
                log(f'  vac leftover {a} {s0}-{e0}: best partner {bestb} score {bestv:.2f}')
            if bestb is not None and bestv >= 0.35:
                used |= {a, bestb}
                out.append(dict(start=s0 - 9, end=e0 + 9, pair=sorted([a, bestb]), src='vacL', score=round(bestv, 2)))
    out.sort(key=lambda s: s['start'])
    return out
