"""Scene perception for InsertPeg from the front RGB-D camera, plus conditioning-video analysis."""
import numpy as np
import cv2

# Front camera calibration (constant across all 25 demonstrations); fallback only.
FRONT_K = np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]])
FRONT_EXT = np.array([[0., 1., 0., 0.],
                      [0.89442719, 0., -0.44721360, -0.08944272],
                      [-0.44721360, 0., -0.89442719, 0.49193496]])
# Empirical offset between depth-derived positions and TCP coordinates (fit on 25 demos).
XY_BIAS = np.array([-0.0078, 0.0])
PEG_HALF = 0.05          # peg half length (m)
GRASP_OFF = 0.025        # expert grasps 0.025 m from the peg centre, toward the grasped end


def backproject(depth_m, K, ext):
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    d = depth_m.astype(np.float64)
    x = (u + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d], -1)
    R = ext[:, :3].astype(np.float64); t = ext[:, 3].astype(np.float64)
    pw = (pc - t) @ R
    pw[~(d > 0)] = np.nan
    return pw


def project(pw, K, ext):
    pw = np.asarray(pw, dtype=np.float64)
    R = ext[:, :3]; t = ext[:, 3]
    pc = pw @ R.T + t
    return np.stack([K[0, 0] * pc[..., 0] / pc[..., 2] + K[0, 2] - 0.5,
                     K[1, 1] * pc[..., 1] / pc[..., 2] + K[1, 2] - 0.5], -1)


def _rect(xy):
    r = cv2.minAreaRect((xy * 10000).astype(np.float32))
    (cx, cy), (w, h), ang = r
    return np.array([cx, cy]) / 10000, np.array([w, h]) / 10000, np.deg2rad(ang)


def _fit_peg(P):
    Pt = P[P[:, 2] > 0.013]
    if len(Pt) < 8:
        Pt = P
    xy = Pt[:, :2]
    c = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - c).T))
    ax = V[:, 1]
    if ax[0] < 0 or (abs(ax[0]) < 1e-9 and ax[1] < 0):
        ax = -ax
    pr = (xy - c) @ ax
    lo, hi = np.percentile(pr, 1), np.percentile(pr, 99)
    c = c + ax * (lo + hi) / 2
    return c, ax, (hi - lo) / 2, np.sqrt(max(w[0], 0))


def parse_scene(pw, rgb=None):
    """Return (box, pegs). Positions are in the depth/world frame (no TCP bias applied)."""
    z = pw[..., 2]; x = pw[..., 0]; y = pw[..., 1]
    fin = np.isfinite(z) & (x > -0.45) & (x < 0.36) & (np.abs(y) < 0.48)
    zz = np.where(fin, z, -1)
    top = fin & (zz > 0.06) & (zz < 0.11)
    box = None
    n, lab, st, _ = cv2.connectedComponentsWithStats(top.astype(np.uint8), connectivity=8)
    if n > 1:
        i = 1 + int(np.argmax(st[1:, 4]))
        bm = lab == i
        P = pw[bm]
        P = P[np.abs(P[:, 2] - np.median(P[:, 2])) < 0.01]
        c, wh, ang = _rect(P[:, :2])
        if wh[0] >= wh[1]:
            la = ang
        else:
            la = ang + np.pi / 2
        la = (la + np.pi / 2) % np.pi - np.pi / 2 + (0 if False else 0)
        L = np.array([np.cos(la), np.sin(la)])
        if L[1] < 0:
            L = -L
        box = dict(c=c, wh=np.array([max(wh), min(wh)]), L=L, ztop=float(np.median(P[:, 2])),
                   n=int(bm.sum()), pix=np.argwhere(bm).mean(0)[::-1])
    low = fin & (zz > 0.004) & (zz < 0.032)
    if box is not None:
        Pp = np.array([-box['L'][1], box['L'][0]])
        d = pw[..., :2] - box['c']
        a1 = np.abs(d @ box['L']); a2 = np.abs(d @ Pp)
        near = (a1 < box['wh'][0] / 2 + 0.005) & (a2 < box['wh'][1] / 2 + 0.005)
        low &= ~near
    pegs = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if st[i, 4] < 12:
            continue
        pm = lab == i
        P = pw[pm]
        c, ax, half, wid = _fit_peg(P)
        parts = [(pm, P, c, ax, half)]
        if half > 0.065:   # merged pegs: split with k-means on xy
            Z = P[:, :2].astype(np.float32)
            for kk in (2, 3):
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-5)
                _, lbl, _ = cv2.kmeans(Z, kk, None, crit, 5, cv2.KMEANS_PP_CENTERS)
                lbl = lbl.ravel()
                sub = []
                ok = True
                idx = np.argwhere(pm)
                for j in range(kk):
                    Pj = P[lbl == j]
                    if len(Pj) < 12:
                        ok = False; break
                    cj, axj, hj, wj = _fit_peg(Pj)
                    mj = np.zeros_like(pm); ij = idx[lbl == j]; mj[ij[:, 0], ij[:, 1]] = True
                    sub.append((mj, Pj, cj, axj, hj))
                    if hj > 0.065:
                        ok = False
                if ok:
                    parts = sub
                    break
        for (m, P, c, ax, half) in parts:
            if half < 0.012:
                continue
            peg = dict(c=c, ax=ax, half=half, mask=m, n=int(m.sum()))
            if rgb is not None:
                peg['colors'] = half_colors(rgb, pw, m, c, ax)
            peg['pix'] = np.argwhere(m).mean(0)[::-1]
            pegs.append(peg)
    return box, pegs


def half_colors(rgb, pw, mask, c, ax):
    """Median RGB of each half: index 0 = -ax end, 1 = +ax end."""
    P = pw[mask]; C = rgb[mask].astype(np.float64)
    topf = P[:, 2] > 0.014
    if topf.sum() >= 6:
        P = P[topf]; C = C[topf]
    pr = (P[:, :2] - c) @ ax
    out = []
    for sgn in (-1, 1):
        sel = (pr * sgn > 0.008)
        if sel.sum() < 3:
            sel = pr * sgn > 0
        out.append(np.median(C[sel], 0) if sel.sum() else np.array([np.nan] * 3))
    return out


# ---------------- video analysis -----------------

def _lab(c):
    c = np.clip(np.asarray(c, dtype=np.float64).reshape(1, 1, 3), 0, 255).astype(np.uint8)
    return cv2.cvtColor(c, cv2.COLOR_RGB2LAB).reshape(3).astype(np.float64)


def chroma_dist(a, b):
    """Distance emphasising chromaticity (lighting differs between cameras)."""
    la, lb = _lab(a), _lab(b)
    return np.sqrt(0.25 * (la[0] - lb[0]) ** 2 + (la[1] - lb[1]) ** 2 + (la[2] - lb[2]) ** 2)


def frame_diff(a, b):
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(-1)


def is_tablelike(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(int)
    return (hsv[..., 0] <= 22) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 60)


def choose_peg(front_frames, ref, pegs):
    """Grasped peg: its current-obs pixels are peg-coloured early in the video and become
    table-coloured late in the video (peg carried away)."""
    n = len(front_frames)
    early = front_frames[1:max(2, min(3, n // 6 + 1))] or front_frames[:1]
    late = front_frames[int(n * 0.6):] or front_frames[-1:]

    def tab_frac(fr, m):
        ch = (frame_diff(fr, ref) > 60)
        tab = is_tablelike(fr)
        return float((ch & tab & m).sum()) / max(1, m.sum())
    scores = []
    for p in pegs:
        m = p['mask']
        s_late = float(np.median([tab_frac(fr, m) for fr in late]))
        s_early = float(np.max([tab_frac(fr, m) for fr in early]))
        scores.append(s_late - s_early)
    return scores


def grasp_colour_from_wrist(wrist_frames):
    """Median colour of the object held between the fingers (bottom centre of wrist image)."""
    n = len(wrist_frames)
    cols = []
    for fr in wrist_frames[int(n * 0.5):int(n * 0.95) + 1]:
        patch = fr[222:250, 152:180].reshape(-1, 3)
        hsv = cv2.cvtColor(patch.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
        # skip frames where the patch is table (nothing held) or gripper grey/black
        tab = (hsv[:, 0] <= 22) & (hsv[:, 1] >= 90)
        texture = float(cv2.cvtColor(patch.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY).std())
        if tab.mean() > 0.5 and texture > 3.0:
            continue
        cols.append(np.median(patch, 0))
    if not cols:
        return None, 0
    return np.median(np.array(cols), 0), len(cols)


def choose_side(front_frames, ref, box, K, ext):
    """Which side of the box (+L or -L) the gripper ends on in the video."""
    n = len(front_frames)
    late = front_frames[max(0, n - 3):]
    res = []
    for s in (+1, -1):
        sc = []
        for fr in late:
            ch = (frame_diff(fr, ref) > 60) & ~is_tablelike(fr)
            tot = 0
            for dist in (0.065, 0.08, 0.10):
                for zh in (0.03, 0.05, 0.08, 0.11):
                    pt = np.array([*(box['c'] + s * dist * box['L']), zh])
                    u, v = project(pt, K, ext)
                    ui, vi = int(round(u)), int(round(v))
                    if 2 <= ui < 254 and 2 <= vi < 254:
                        tot += ch[vi - 2:vi + 3, ui - 2:ui + 3].mean()
            sc.append(tot)
        res.append(float(np.mean(sc)))
    return res  # [score(+L), score(-L)]
