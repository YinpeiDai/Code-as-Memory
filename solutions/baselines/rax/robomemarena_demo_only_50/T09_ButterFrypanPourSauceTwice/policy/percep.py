"""Bottle localization in the first agentview frame (256x256 RGB)."""
import numpy as np

BOTTLE_WIN = (84, 122, 113, 140)   # u0,u1,v0,v1 (pixels)


def _largest_cc(m):
    """Largest 4-connected component of a boolean mask (pure numpy/python)."""
    H, W = m.shape
    lab = np.zeros((H, W), int)
    best, bestn, cur = None, 0, 0
    for y in range(H):
        for x in range(W):
            if m[y, x] and lab[y, x] == 0:
                cur += 1
                stack = [(y, x)]; lab[y, x] = cur; pts = []
                while stack:
                    a, b = stack.pop(); pts.append((a, b))
                    for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= c < H and 0 <= d < W and m[c, d] and lab[c, d] == 0:
                            lab[c, d] = cur; stack.append((c, d))
                if len(pts) > bestn:
                    bestn, best = len(pts), pts
    return best


def bottle_px(img, thr=50.0):
    u0, u1, v0, v1 = BOTTLE_WIN
    win = img[v0:v1, u0:u1, :3].astype(float)
    bg = np.median(win.reshape(-1, 3), axis=0)
    m = np.linalg.norm(win - bg, axis=2) > thr
    pts = _largest_cc(m)
    if not pts or len(pts) < 20:
        return None
    p = np.array(pts, float)
    return dict(u=p[:, 1].mean() + u0, v=p[:, 0].mean() + v0, n=len(pts),
                umin=p[:, 1].min() + u0, umax=p[:, 1].max() + u0,
                vmin=p[:, 0].min() + v0, vmax=p[:, 0].max() + v0, bg=bg.tolist())

PAN_WIN = (135, 200, 125, 170)


def pan_px(img, thr=75.0):
    u0, u1, v0, v1 = PAN_WIN
    w = img[v0:v1, u0:u1, :3].astype(float).mean(axis=2)
    m = w < thr
    if m.sum() < 150:
        return None
    vv, uu = np.nonzero(m)
    return dict(u=uu.mean() + u0, v=vv.mean() + v0, n=int(m.sum()))
