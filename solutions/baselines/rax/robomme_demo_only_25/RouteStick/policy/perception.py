"""Front-camera perception for RouteStick: gripper k-NN localisation, red-marker discs, path decoding."""
import numpy as np

K = np.array([[128., 0, 128], [0, 128., 128], [0, 0, 1]])
E = np.array([[0, 1, 0, 0], [0.894427, 0, -0.447214, -0.0894427], [-0.447214, 0, -0.894427, 0.491935]])
R = E[:, :3]; T = E[:, 3]; C = -R.T @ T
RED_H = 0.0075
SPACING = 0.14
SIDE_OFF = 0.099
ALONG_OFF = 0.006


def set_calib(Kc=None, Ec=None):
    global K, E, R, T, C
    if Kc is not None:
        K = np.asarray(Kc, float).reshape(3, 3)
    if Ec is not None:
        Ec = np.asarray(Ec, float)
        if Ec.shape == (4, 4):
            Ec = Ec[:3]
        E = Ec.reshape(3, 4); R = E[:, :3]; T = E[:, 3]; C = -R.T @ T


def proj(p):
    c = R @ np.asarray(p, float) + T
    u = K @ c
    return u[:2] / u[2]


def backproj(u, v, h):
    d = R.T @ np.linalg.solve(K, [u, v, 1.0])
    s = (h - C[2]) / d[2]
    return (C + s * d)[:2]


def robot_feat(img):
    im = np.asarray(img)[..., :3].astype(np.int16)
    if im.shape[:2] != (256, 256):
        from PIL import Image
        im = np.asarray(Image.fromarray(im.astype(np.uint8)).resize((256, 256), Image.BILINEAR)).astype(np.int16)
    mx = im.max(-1); mn = im.min(-1)
    m = ((mx - mn) < 28) & (mx > 95)
    m = m[:192].reshape(48, 4, 64, 4).mean((1, 3))
    return m.astype(np.float32).ravel()


class KNN:
    def __init__(self, X, Y, k=5):
        self.X = np.asarray(X, np.float32); self.Y = np.asarray(Y, np.float64); self.k = k
        self.n2 = (self.X ** 2).sum(1)

    def query(self, feats):
        feats = np.atleast_2d(np.asarray(feats, np.float32))
        out = []; dists = []
        for i in range(0, len(feats), 256):
            xs = feats[i:i + 256]
            d2 = (xs ** 2).sum(1)[:, None] + self.n2[None] - 2 * xs @ self.X.T
            nn = np.argsort(d2, 1)[:, :self.k]
            out.append(self.Y[nn].mean(1)); dists.append(np.take_along_axis(d2, nn[:, :1], 1)[:, 0])
        return np.concatenate(out), np.concatenate(dists)


def red_centroid(img):
    im = np.asarray(img)[..., :3].astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    m = (r > 120) & (g < 45) & (b < 45) & (r > 3 * g + 40) & (r > 3 * b + 40)
    if m.sum() < 6:
        return None
    vs, us = np.nonzero(m)
    return us.mean() + 0.5, vs.mean() + 0.5, int(m.sum())


def red_world(img):
    rc = red_centroid(img)
    if rc is None:
        return None
    return backproj(rc[0], rc[1], RED_H)


def fit_line(S, pts):
    """Fit disc lattice D_k = S + k*v from start S (world) and observed disc points (robust)."""
    S = np.asarray(S, float)
    pts = [np.asarray(p, float) for p in pts if p is not None and np.linalg.norm(np.asarray(p) - S) > 0.07]
    if not pts:
        return None
    far = max(pts, key=lambda p: np.linalg.norm(p - S))
    # initial direction: robust -- use the most populated cluster direction
    cands = []
    for p in pts:
        d = p - S; kf = max(1, round(np.linalg.norm(d) / SPACING)); cands.append(d / kf)
    cands = np.array(cands)
    # pick candidate with most support (others within 0.02 after sign alignment)
    best = None; bs = -1
    for c in cands:
        sup = sum(1 for o in cands if min(np.linalg.norm(o - c), np.linalg.norm(o + c)) < 0.02)
        if sup > bs:
            bs = sup; best = c
    v = best
    for it in range(4):
        groups = {}
        for p in pts:
            k = round(float((p - S) @ v / (v @ v)))
            if k == 0:
                continue
            if np.linalg.norm(S + k * v - p) > (0.05 if it < 2 else 0.025):
                continue
            groups.setdefault(k, []).append(p)
        if not groups:
            break
        A = []; B = []; Wt = []
        for k, ps in groups.items():
            med = np.median(np.array(ps), axis=0)
            A.append(k); B.append(med - S); Wt.append(min(len(ps), 6))
        A = np.array(A, float); B = np.array(B); Wt = np.array(Wt, float)
        v = (Wt[:, None] * A[:, None] * B).sum(0) / (Wt * A ** 2).sum()
    L = np.linalg.norm(v)
    if 0.125 < L < 0.155 or not (0.10 < L < 0.20):
        v = v / L * SPACING  # disc spacing is a generator constant (0.139-0.141 in all demos)
    return v


def lattice_index(S, v, p):
    return (np.asarray(p) - S) @ v / (v @ v)


def decode(S, tcp_est, reds, v=None, log=None):
    """S: start tcp xy (world). tcp_est: (N,2) estimates per video frame (or None rows).
    reds: list per frame of red-marker world xy or None.
    Returns list of waypoints (world xy) starting after S, and moves [(k_from,k_to,side)]."""
    S = np.asarray(S, float)
    N = len(tcp_est)
    if v is None:
        v = fit_line(S, list(reds) + [None])
    if v is None:
        # fallback: fit from trajectory points far from S, then refine on near-disc frames
        pts = [np.asarray(p, float) for p in tcp_est if p is not None]
        v = fit_line(S, pts)
        if v is not None:
            for thr in (0.04, 0.03, 0.02, 0.015):
                A = []; B = []
                for p in pts:
                    k = round(float((p - S) @ v / (v @ v)))
                    if k != 0 and np.linalg.norm(S + k * v - p) < thr:
                        A.append(k); B.append(p - S)
                if len(A) >= 2:
                    A = np.array(A, float); B = np.array(B)
                    v = (A[:, None] * B).sum(0) / (A ** 2).sum()
    if v is None:
        return None
    t = v / np.linalg.norm(v); n = np.array([-t[1], t[0]])
    # per-frame red index
    ridx = []
    for r in reds:
        if r is None:
            ridx.append(None); continue
        kf = lattice_index(S, v, r)
        k = int(round(kf))
        perp = abs((r - S - k * v) @ n)
        ridx.append(k if (abs(kf - k) < 0.3 and perp < 0.035) else None)
    # tcp-based index when tcp is close to a disc
    tidx = []
    for p in tcp_est:
        if p is None:
            tidx.append(None); continue
        kf = lattice_index(S, v, p); k = int(round(kf))
        d = np.linalg.norm(p - (S + k * v))
        tidx.append(k if d < 0.03 else None)
    # visit sequence from red markers (robust: require 2 consecutive agreeing frames, or 1 if confirmed by tcp)
    seq = [(0, 0)]  # (disc index, frame where arrival detected)
    cur = 0
    i = 0
    while i < N:
        k = ridx[i]
        if k is not None and k != cur:
            nxt = ridx[i + 1] if i + 1 < N else None
            ok = (nxt == k) or (tidx[i] == k) or (i + 1 < N and tidx[i + 1] == k) or (i == N - 1)
            if ok:
                seq.append((k, i)); cur = k
        i += 1
    # if red gave nothing useful, use tcp-based visits
    if len(seq) < 2:
        seq = [(0, 0)]; cur = 0
        for i, k in enumerate(tidx):
            if k is not None and k != cur:
                seq.append((k, i)); cur = k
    # expand jumps >1 into unit steps
    moves = []
    prev_k, prev_i = seq[0]
    for k, fi in seq[1:]:
        step = 1 if k > prev_k else -1
        ks = list(range(prev_k, k, step))
        n_sub = len(ks)
        for j, ka in enumerate(ks):
            a_i = prev_i + (fi - prev_i) * j / n_sub
            b_i = prev_i + (fi - prev_i) * (j + 1) / n_sub
            moves.append([ka, ka + step, int(a_i), int(b_i)])
        prev_k, prev_i = k, fi
    out = []
    wps = []
    for ka, kb, a_i, b_i in moves:
        A = S + ka * v; B = S + kb * v; M = (A + B) / 2
        offs = []
        for j in range(max(0, a_i), min(N, b_i + 1)):
            p = tcp_est[j]
            if p is None:
                continue
            along = (p - M) @ t
            if abs(along) < 0.055:
                offs.append((p - M) @ n)
        if offs:
            o = float(np.median(offs))
            side = 1 if o > 0 else -1
            conf = abs(o)
        else:
            side = 1; conf = 0.0
        dirv = (B - A) / np.linalg.norm(B - A)
        P = M + side * SIDE_OFF * n + ALONG_OFF * dirv
        wps.append(P); wps.append(B)
        out.append(dict(a=ka, b=kb, side=side, conf=conf, nfr=len(offs)))
    if log is not None:
        log['v'] = v.tolist(); log['seq'] = [(int(a), int(b)) for a, b in seq]; log['moves'] = out
    return np.array(wps), out, v


def fit_line_grid(S, pts):
    """Fallback lattice fit from the tool trajectory only: grid search over the line angle."""
    S = np.asarray(S, float)
    P_ = np.array([p for p in pts if p is not None], float)
    if len(P_) < 4:
        return None
    best = None; bs = -1
    for L in (0.135, 0.14, 0.145):
        for th in np.radians(np.arange(0, 180, 0.5)):
            v = L * np.array([np.cos(th), np.sin(th)])
            t = v / L; n = np.array([-t[1], t[0]])
            rel = P_ - S
            a = rel @ t / L; o = rel @ n
            k = np.round(a); dD = np.hypot((a - k) * L, o)
            g = np.floor(a); al = (a - g - 0.5) * L
            dP = np.hypot(al, np.abs(o) - SIDE_OFF)
            d = np.minimum(dD, dP)
            sc = np.sum(np.exp(-(d / 0.012) ** 2))
            if sc > bs:
                bs = sc; best = v
    return best


def truncate_reset(S, est):
    """Drop trailing frames after a teleport back to S (first execution observation)."""
    S = np.asarray(S, float)
    n = len(est)
    cut = n
    for i in range(n - 1, 0, -1):
        a, b = est[i - 1], est[i]
        if a is None or b is None:
            continue
        if np.linalg.norm(b - S) < 0.03 and np.linalg.norm(b - a) > 0.11:
            cut = i
            break
        if np.linalg.norm(b - S) > 0.03:
            break
    return cut


def red_visits(S, v, reds, tidx=None):
    t = v / np.linalg.norm(v); n = np.array([-t[1], t[0]])
    ridx = []
    for r in reds:
        if r is None:
            ridx.append(None); continue
        kf = lattice_index(S, v, r); k = int(round(kf))
        perp = abs((r - S - k * v) @ n)
        ridx.append(k if (abs(kf - k) < 0.3 and perp < 0.035) else None)
    seq = [(0, 0)]; cur = 0; N = len(ridx)
    for i in range(N):
        k = ridx[i]
        if k is not None and k != cur:
            nxt = ridx[i + 1] if i + 1 < N else None
            ok = (nxt == k) or (i == N - 1) or (tidx is not None and tidx[i] == k)
            if ok:
                seq.append((k, i)); cur = k
    return seq


def decode2(S, tcp_est, reds, log=None):
    S = np.asarray(S, float)
    est = [None if p is None else np.asarray(p, float) for p in tcp_est]
    cut = truncate_reset(S, est)
    reds = list(reds)
    v0 = fit_line(S, reds[:cut])
    if v0 is not None:
        # a red marker jump of >=2 discs, or a jump back onto S with the robot teleporting, is the reset
        prev = 0
        for i in range(min(cut, len(reds))):
            r = reds[i]
            if r is None:
                continue
            kf = lattice_index(S, v0, r); k = int(round(kf))
            if abs(kf - k) > 0.3:
                continue
            if abs(k - prev) >= 2 and k == 0:
                cut = i
                break
            prev = k
    est = est[:cut]; reds = reds[:cut]
    N = len(est)
    v = fit_line(S, list(reds))
    vsrc = 'red'
    if v is None:
        vsrc = 'tcp'
        pts = [p for p in est if p is not None]
        v = fit_line_grid(S, pts)
        if v is not None:
            for thr in (0.04, 0.03, 0.02, 0.015):
                A = []; B = []
                for p in pts:
                    k = round(float((p - S) @ v / (v @ v)))
                    if k != 0 and np.linalg.norm(S + k * v - p) < thr:
                        A.append(k); B.append(p - S)
                if len(A) >= 2:
                    A = np.array(A, float); B = np.array(B)
                    v = (A[:, None] * B).sum(0) / (A ** 2).sum()
    if v is None:
        return None
    t = v / np.linalg.norm(v); nrm = np.array([-t[1], t[0]])
    # frame labels
    labels = []
    for p in est:
        if p is None:
            labels.append(None); continue
        kf = lattice_index(S, v, p)
        k = int(round(kf)); dd = np.linalg.norm(p - (S + k * v))
        if dd < 0.03:
            labels.append(('D', k)); continue
        g = int(np.floor(kf)); M = S + (g + 0.5) * v
        o = (p - M) @ nrm; al = (p - M) @ t
        if abs(al) < 0.04 and abs(abs(o) - SIDE_OFF) < 0.04:
            labels.append(('P', g, 1 if o > 0 else -1)); continue
        labels.append(None)
    tidx = [l[1] if (l is not None and l[0] == 'D') else None for l in labels]
    rseq = red_visits(S, v, reds, tidx)
    red_change = set(i for _, i in rseq[1:])
    # side passes
    passes = []; separated = True; last_node = None
    for i, l in enumerate(labels):
        if i in red_change:
            separated = True
        if l is None:
            if last_node is not None and est[i] is not None:
                g, s = last_node
                Pp = S + (g + 0.5) * v + s * SIDE_OFF * nrm
                if np.linalg.norm(est[i] - Pp) > 0.09:
                    separated = True
            continue
        if l[0] == 'D':
            separated = True
            continue
        node = (l[1], l[2])
        if passes and passes[-1][0] == node and not separated:
            continue
        passes.append((node, i)); last_node = node; separated = False
    # passes -> moves
    moves = []; cur = 0; consistent = True
    for (g, s), i in passes:
        if g == cur:
            moves.append((cur, cur + 1, s, i)); cur += 1
        elif g == cur - 1:
            moves.append((cur, cur - 1, s, i)); cur -= 1
        else:
            consistent = False
            step = 1 if g > cur else -1
            while cur != g and cur != g + 1:
                moves.append((cur, cur + step, s, i)); cur += step
            if g == cur:
                moves.append((cur, cur + 1, s, i)); cur += 1
            else:
                moves.append((cur, cur - 1, s, i)); cur -= 1
    pass_visits = [0] + [b for _, b, _, _ in moves]
    red_seq = [k for k, _ in rseq]
    agree = pass_visits[:len(red_seq)] == red_seq
    method = 'passes'
    if not agree or not consistent:
        # fall back to red-marker visit order with sides from median offsets, plus trailing passes
        res = decode(S, est, reds, v=v)
        if res is not None:
            _, rmoves, _ = res
            mv = [(m['a'], m['b'], m['side'], -1) for m in rmoves]
            last_i = rseq[-1][1] if len(rseq) > 1 else 0
            cur2 = mv[-1][1] if mv else 0
            for (g, s), i in passes:
                if i > last_i + 1:
                    if g == cur2:
                        mv.append((cur2, cur2 + 1, s, i)); cur2 += 1
                    elif g == cur2 - 1:
                        mv.append((cur2, cur2 - 1, s, i)); cur2 -= 1
            if len(red_seq) >= 2 or not moves:
                moves = mv; method = 'red'
    wps = []; out = []
    for a, b, s, i in moves:
        A = S + a * v; B = S + b * v; M = (A + B) / 2
        dirv = (B - A) / np.linalg.norm(B - A)
        wps.append(M + s * SIDE_OFF * nrm + ALONG_OFF * dirv); wps.append(B)
        out.append(dict(a=int(a), b=int(b), side=int(s), frame=int(i)))
    if log is not None:
        log.update(dict(v=v.tolist(), vsrc=vsrc, cut=cut, n=len(tcp_est), red_seq=red_seq, pass_visits=pass_visits,
                        agree=agree, consistent=consistent, method=method, moves=out))
    if not wps:
        return None
    return np.array(wps), out, v
