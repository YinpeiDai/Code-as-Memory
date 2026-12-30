"""RGB-only perception for StopCube using a fixed front camera and a static table background."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_D = np.load(os.path.join(HERE, 'scene_data.npz'))
BG = _D['bg_front'].astype(np.int16)          # 256x256x3 background (table + robot at rest)
K = _D['K'].astype(np.float64)
E = _D['E'].astype(np.float64)                 # world->camera 3x4
R, Tt = E[:, :3], E[:, 3]
CAM_C = -R.T @ Tt                              # camera centre in world
H_IMG, W_IMG = BG.shape[:2]
_u, _v = np.meshgrid(np.arange(W_IMG, dtype=np.float64), np.arange(H_IMG, dtype=np.float64))
_dc = np.stack([(_u - K[0, 2]) / K[0, 0], (_v - K[1, 2]) / K[1, 1], np.ones_like(_u)], -1)
RAYS = _dc @ R                                 # world-frame ray directions per pixel (R^T d)


def plane_xy(u, v, h):
    """World xy where the ray through pixel (u,v) meets the plane z=h."""
    d = _dc_at(u, v) @ R
    s = (h - CAM_C[2]) / d[2]
    p = CAM_C + s * d
    return p[:2]


def _dc_at(u, v):
    return np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])


def plane_map(h):
    s = (h - CAM_C[2]) / RAYS[..., 2]
    return CAM_C[None, None, :2] + s[..., None] * RAYS[..., :2]


PLANE20 = plane_map(0.02)   # xy of every pixel on z=0.02


def project(p):
    pc = R @ np.asarray(p, float) + Tt
    return K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]


def fg_mask(img, thr=45, ref=None):
    ref = BG if ref is None else ref
    return np.abs(img.astype(np.int16) - ref).sum(-1) > thr


def label(mask, min_size=1):
    """4-connected components; returns list of (ys, xs) arrays."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        out = []
        if n == 0:
            return out
        idx = ndimage.find_objects(lab)
        for j, sl in enumerate(idx, 1):
            sub = lab[sl] == j
            ys, xs = np.nonzero(sub)
            if len(ys) >= min_size:
                out.append((ys + sl[0].start, xs + sl[1].start))
        return out
    except Exception:
        pass
    H, W = mask.shape
    seen = np.zeros_like(mask, bool)
    out = []
    pts = np.argwhere(mask)
    for y0, x0 in pts:
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]; seen[y0, x0] = True; ys = []; xs = []
        while stack:
            y, x = stack.pop(); ys.append(y); xs.append(x)
            for yy, xx in ((y+1, x), (y-1, x), (y, x+1), (y, x-1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True; stack.append((yy, xx))
        if len(ys) >= min_size:
            out.append((np.array(ys), np.array(xs)))
    return out


def blob_features(img, ys, xs):
    c = img[ys, xs].astype(int)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx, mn = c.max(1), c.min(1)
    purple = ((b > g + 40) & (r > g + 30)).mean()
    white = ((mn > 185) & (mx - mn < 35)).mean()
    gray = ((mx - mn < 30)).mean()
    return dict(n=len(ys), u=float(xs.mean()), v=float(ys.mean()), purple=float(purple),
                white=float(white), gray=float(gray), rgb=np.median(c, 0))


AMP = 0.298


def classify_frame0(img):
    """Detect button, target and cube in the first front image. Returns dict or raises."""
    m = fg_mask(img)
    m[:18] = False
    comps = label(m, 15)
    target, button, cubes = [], [], []
    rgb = img.astype(int)
    for ys, xs in comps:
        f = blob_features(img, ys, xs)
        c = rgb[ys, xs]; mx, mn = c.max(1), c.min(1)
        purple = (c[:, 2] > c[:, 1] + 40) & (c[:, 0] > c[:, 1] + 30)
        white = (mn > 185) & (mx - mn < 35)
        grayn = (mx - mn < 30) & ~white
        if f['purple'] > 0.15 and grayn.mean() > 0.15 and f['white'] > 0.1:
            # merged target+button: split by seeds
            pc = np.array([xs[purple].mean(), ys[purple].mean()])
            gc = np.array([xs[grayn].mean(), ys[grayn].mean()])
            dp = np.hypot(xs - pc[0], ys - pc[1]); dg = np.hypot(xs - gc[0], ys - gc[1])
            tsel = (purple | (white & (dp < dg))) & ~grayn
            bsel = ~tsel
            target.append(blob_features(img, ys[tsel], xs[tsel]))
            button.append(blob_features(img, ys[bsel], xs[bsel]))
            continue
        if f['purple'] > 0.3 and f['white'] > 0.12:
            target.append(f)
        elif f['gray'] > 0.8 and f['white'] > 0.2 and f['purple'] < 0.05:
            button.append(f)
        else:
            cubes.append(f)
    if not target:
        raise RuntimeError('target not found')
    target.sort(key=lambda f: -f['n'])
    T = target[0]
    Txy = plane_xy(T['u'], T['v'], 0.005)
    # extra candidates: other targets/buttons could be mislabeled cubes
    cand = cubes + target[1:] + (button[1:] if len(button) > 1 else [])
    if not cand:
        raise RuntimeError('cube not found')
    def cd(f):
        return abs(np.hypot(*(plane_xy(f['u'], f['v'], 0.02) - Txy)) - AMP)
    cand.sort(key=cd)
    C = cand[0]
    if not button:
        raise RuntimeError('button not found')
    button.sort(key=lambda f: -f['n'])
    B = button[0]
    return dict(target=T, cube=C, button=B, Txy=Txy, Cxy=plane_xy(C['u'], C['v'], 0.02),
                Bxy=plane_xy(B['u'], B['v'], 0.02), cube_err=cd(C))


class CubeTracker:
    def __init__(self, img0, det):
        self.det = det
        c0 = det['Cxy']; T = det['Txy']
        u = T - c0
        self.L0 = float(np.hypot(*u))
        self.u = u / self.L0
        self.n = np.array([-self.u[1], self.u[0]])
        self.c0 = c0
        self.T = T
        rel = PLANE20 - c0[None, None, :]
        self.along = rel @ self.u
        self.perp = rel @ self.n
        self.band = (np.abs(self.perp) < 0.04) & (self.along > -0.06) & (self.along < 2 * AMP + 0.06)
        self.band[:18] = False
        # reference image: frame 0 with the cube blob replaced by background
        ref = img0.astype(np.int16).copy()
        cm = fg_mask(img0) & (np.hypot(PLANE20[..., 0] - c0[0], PLANE20[..., 1] - c0[1]) < 0.05)
        # dilate
        cm2 = cm.copy()
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                cm2 |= np.roll(np.roll(cm, dy, 0), dx, 1)
        ref[cm2] = BG[cm2]
        self.ref = ref
        self.cube_n = det['cube']['n']

    def measure(self, img, s_pred=None):
        """Return along-axis position s (0 at start, ~AMP at target) or None."""
        m = fg_mask(img, 45, self.ref) & self.band
        comps = label(m, 12)
        if not comps:
            return None
        best, bscore = None, None
        for ys, xs in comps:
            n = len(ys)
            s = float(self.along[ys, xs].mean())
            score = abs(np.log(max(n, 1) / max(self.cube_n, 1)))
            if s_pred is not None:
                score += abs(s - s_pred) / 0.03
            if bscore is None or score < bscore:
                best, bscore = (s, n, float(self.perp[ys, xs].mean())), score
        return best
