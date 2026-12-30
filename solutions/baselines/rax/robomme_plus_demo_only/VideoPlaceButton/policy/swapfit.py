"""Model-based detection of target swaps in the conditioning video.

Measured on the demos: a swap exchanges two resting targets i, j by moving both half-way round an
ellipse about their midpoint (semi-axis r = half their distance along the pair, 0.162 m across)
over D ~ 38 control steps with a cosine ease (angle pi (1 - cos(pi x)) / 2).
Each hypothesis (pair, start step t0, direction) predicts both target positions in every frame of its
window; it is scored against all detections at once: +1 per predicted point matched by a
detection, -1 when the table is clearly visible where a target should be, -1 when a target rests
on a home that should be empty. Hypotheses are accepted greedily (non-conflicting, best first).
"""
import numpy as np
import cv2
import perception as P

D_SWAP = 38.0
MATCH = 0.015
NEAR_HOME = 0.022
AT_HOME = 0.012


def _wood_frac_map(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    wood = ((hsv[..., 0] >= 3) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= 110) &
            (hsv[..., 1] <= 215)).astype(np.float32)
    return (cv2.blur(wood, (7, 7)) * 255).astype(np.uint8)


def _proj(pts):
    """world xy (N,2) at z=0 -> pixel (N,2)"""
    X = np.c_[pts, np.zeros(len(pts))]
    cam = (P.R @ X.T).T + P.T
    uv = (P.K @ cam.T).T
    return uv[:, :2] / uv[:, 2:3]


class Frames:
    def __init__(self, frames, steps, H):
        self.steps = np.asarray(steps, float)
        self.H = H
        self.dets = []
        self.home_occ = []
        self.det_home = []
        self.wood = []
        for im in frames:
            T = P.detect_targets(im)
            W = np.array([t['world'] for t in T]) if T else np.zeros((0, 2))
            self.dets.append(W)
            if len(W) and len(H):
                dh = np.linalg.norm(W[:, None] - H[None], axis=2)
                self.det_home.append(dh.min(1))
                self.home_occ.append(dh.min(0) < 0.012)
            else:
                self.home_occ.append(np.zeros(len(H), bool))
                self.det_home.append(np.full(len(W), 9.0))
            self.wood.append(_wood_frac_map(im) > int(0.85 * 255))
        K = len(frames)
        M = max([len(W) for W in self.dets] + [1])
        self.Dp = np.full((K, M, 2), 99.0)
        for k, W in enumerate(self.dets):
            if len(W):
                ok = self.det_home[k] >= AT_HOME
                self.Dp[k, :len(W)][ok] = W[ok]
        self.woodarr = np.stack(self.wood) if K else np.zeros((0, 256, 256), bool)
        self.home_occ_arr = np.array(self.home_occ) if K else np.zeros((0, len(H)), bool)

    def wood_visible(self, k, pts):
        uv = _proj(pts)
        out = np.zeros(len(pts), bool)
        for q, (u, v) in enumerate(uv):
            ui, vi = int(round(u)), int(round(v))
            if 4 <= ui < 252 and 24 <= vi < 252:
                out[q] = self.wood[k][vi, ui]
        return out


B_PERP = 0.162   # perpendicular semi-axis of the swap ellipse (constant across all demo swaps)


def predicted(H, i, j, s, x):
    """positions of the targets starting at h_i and h_j at progress x in [0,1].
    Path: ellipse about the pair midpoint, semi-axis r along the pair, B_PERP across it."""
    m = 0.5 * (H[i] + H[j])
    r = 0.5 * np.linalg.norm(H[i] - H[j])
    ex = (H[i] - m) / max(r, 1e-9)
    ey = np.array([-ex[1], ex[0]])
    th = np.pi * 0.5 * (1 - np.cos(np.pi * np.clip(x, 0, 1)))
    pi = m + r * np.cos(th) * ex + s * B_PERP * np.sin(th) * ey
    pj = 2 * m - pi
    return pi, pj


def score_hyp(F, i, j, s, t0, used=None, detail=False):
    H = F.H
    ks = np.nonzero((F.steps > t0 + 1) & (F.steps < t0 + D_SWAP - 1))[0]
    pos = neg = 0.0
    matched = []
    for k in ks:
        x = (F.steps[k] - t0) / D_SWAP
        pi, pj = predicted(H, i, j, s, np.array(x))
        pts = np.array([pi, pj])
        far = np.linalg.norm(pts[:, None] - H[None], axis=2).min(1) > NEAR_HOME
        if not far.any():
            continue
        W = F.dets[k]
        wv = None
        for q in range(2):
            if not far[q]:
                continue
            ok = False
            if len(W):
                d = np.linalg.norm(W - pts[q], axis=1)
                d = np.where(F.det_home[k] < AT_HOME, 9, d)   # resting targets cannot be moving ones
                if used is not None:
                    d = np.where([(k, int(z)) in used for z in range(len(W))], 9, d)
                z = int(np.argmin(d))
                if d[z] < MATCH:
                    ok = True
                    matched.append((k, z))
            if ok:
                pos += 1
            else:
                if wv is None:
                    wv = F.wood_visible(k, pts)
                if wv[q]:
                    neg += 1
        # homes i, j must be empty while both targets are away
        if far.all():
            neg += float(F.home_occ[k][i]) + float(F.home_occ[k][j])
    if detail:
        return pos, neg, matched
    return pos - neg, pos, neg, matched


def fast_scores(F, i, j, s, grid):
    """Vectorised score_hyp (without the 'used' bookkeeping) for many start times."""
    st = F.steps
    lo = np.searchsorted(st, grid + 1, side='right')
    hi = np.searchsorted(st, grid + D_SWAP - 1, side='left')
    cnt = np.maximum(hi - lo, 0)
    if cnt.sum() == 0:
        return np.zeros(len(grid)), np.zeros(len(grid))
    g_idx = np.repeat(np.arange(len(grid)), cnt)
    k_idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
    x = (st[k_idx] - grid[g_idx]) / D_SWAP
    H = F.H
    m = 0.5 * (H[i] + H[j])
    r = 0.5 * np.linalg.norm(H[i] - H[j])
    ex = (H[i] - m) / max(r, 1e-9)
    ey = np.array([-ex[1], ex[0]])
    th = np.pi * 0.5 * (1 - np.cos(np.pi * np.clip(x, 0, 1)))
    pi = m + (r * np.cos(th))[:, None] * ex + (s * B_PERP * np.sin(th))[:, None] * ey
    pj = 2 * m - pi
    pts = np.stack([pi, pj], 1)                                   # N,2,2
    far = np.linalg.norm(pts[:, :, None] - H[None, None], axis=3).min(2) > NEAR_HOME   # N,2
    d = np.linalg.norm(pts[:, :, None, :] - F.Dp[k_idx][:, None], axis=3).min(2)      # N,2
    match = (d < MATCH) & far
    uv = _proj(pts.reshape(-1, 2)).reshape(-1, 2, 2)
    ui = np.round(uv[..., 0]).astype(int)
    vi = np.round(uv[..., 1]).astype(int)
    inside = (ui >= 4) & (ui < 252) & (vi >= 24) & (vi < 252)
    kk = np.repeat(k_idx[:, None], 2, 1)
    wv = np.zeros_like(inside)
    wv[inside] = F.woodarr[kk[inside], vi[inside], ui[inside]]
    neg = (far & ~match & wv).sum(1).astype(float)
    both = far.all(1)
    neg += both * (F.home_occ_arr[k_idx, i].astype(float) + F.home_occ_arr[k_idx, j].astype(float))
    pos = match.sum(1).astype(float)
    P_ = np.bincount(g_idx, pos, len(grid))
    N_ = np.bincount(g_idx, neg, len(grid))
    return P_ - N_, P_


def fit_swaps(frames, steps, H, log=print, min_pos=None):
    F = Frames(frames, steps, H)
    nh = len(H)
    g = float(np.median(np.diff(steps))) if len(steps) > 1 else 1.0
    # candidate start times: where off-home detections exist
    active = []
    for k, W in enumerate(F.dets):
        if len(W) and len(H):
            dh = np.linalg.norm(W[:, None] - H[None], axis=2).min(1)
            if (dh > NEAR_HOME).any():
                active.append(F.steps[k])
    active = np.array(active)
    if len(active) == 0:
        log('swapfit: no moving targets seen')
        return []
    t_lo, t_hi = F.steps[0] - D_SWAP, F.steps[-1]
    grid = np.arange(np.floor(t_lo), np.ceil(t_hi) + 1, 1.0)
    grid = grid[[np.any(np.abs(active - (t + D_SWAP / 2)) < D_SWAP / 2) for t in grid]]
    hyps = []
    for i in range(nh):
        for j in range(i + 1, nh):
            for s in (1.0, -1.0):
                scs, poss = fast_scores(F, i, j, s, grid)
                # local maxima in t0 only (non-max suppression along time)
                for q in np.nonzero((poss >= 2) & (scs > 0))[0]:
                    a, b = max(0, q - 3), min(len(grid), q + 4)
                    if scs[q] < scs[a:b].max():
                        continue
                    hyps.append((float(scs[q]), float(poss[q]), float(poss[q] - scs[q]), i, j, s,
                                 float(grid[q]), None))
    hyps.sort(key=lambda h: -h[0])
    # expected matches for a fully visible swap at this frame spacing (~2 points per frame in ~80% of window)
    if min_pos is None:
        min_pos = max(2.0, min(8.0, 0.25 * 2 * 0.75 * D_SWAP / g))
    accepted = []
    used = set()
    for h in hyps:
        sc, pos, neg, i, j, s, t0, matched = h
        if sc < min_pos:
            break
        clash = False
        for a in accepted:
            if (i in (a['pair']) or j in (a['pair'])) and abs(a['t0'] - t0) < D_SWAP - 4:
                clash = True
                break
        if clash:
            continue
        sc2, pos2, neg2, matched2 = score_hyp(F, i, j, s, t0, used=used)
        if pos2 < 0.6 * pos:
            continue
        if sc2 < min_pos or pos2 < 0.6 * pos:
            continue
        accepted.append({'pair': (i, j), 't0': t0, 'dir': s, 'score': sc2, 'pos': pos2, 'neg': neg2,
                         'start': t0, 'last': t0 + D_SWAP})
        used.update(matched2)
    accepted.sort(key=lambda a: a['t0'])
    log(f'swapfit (min_pos {min_pos:.1f}, {len(hyps)} hyps): '
        f'{[(a["pair"], int(a["t0"]), int(a["dir"]), round(a["score"], 1)) for a in accepted]}')
    return accepted
