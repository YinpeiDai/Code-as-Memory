import numpy as np

def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def backproject(u, v, d, K, pose):
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    pc = np.array([(u-cx)/fx*d, -(v-cy)/fy*d, -d])
    R = quat_to_R(pose["quaternion_wxyz"])
    return R @ pc + np.array(pose["position_m"])

def components(mask):
    """simple 4-connected labelling; returns list of (ys, xs)."""
    H, W = mask.shape
    seen = np.zeros_like(mask, bool)
    out = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]; seen[y0, x0] = True; py = []; px = []
        while stack:
            y, x = stack.pop(); py.append(y); px.append(x)
            for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                yy, xx = y+dy, x+dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True; stack.append((yy, xx))
        out.append((np.array(py), np.array(px)))
    return out

def red_mask(rgb):
    r, g, b = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
    return (r > 90) & (g < 0.35*r) & (b < 0.35*r)

def white_mask(rgb):
    return (rgb[..., 0] > 200) & (rgb[..., 1] > 200) & (rgb[..., 2] > 200)

def ray_plane(u, v, K, pose, z0):
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    dc = np.array([(u-cx)/fx, -(v-cy)/fy, -1.0])
    R = quat_to_R(pose["quaternion_wxyz"])
    dw = R @ dc; o = np.array(pose["position_m"])
    t = (z0 - o[2]) / dw[2]
    return o + t*dw

BALL_Z = 0.02

def ball_mask(rgb):
    r, g, b = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
    return (r > 90) & (g < 0.25*r) & (b < 0.25*r)

def target_mask(rgb):
    r, g, b = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
    return (r > 150) & (g > 0.2*r) & (g < 0.5*r) & (b > 0.2*r) & (b < 0.55*r)

def detect_ball(rgb, K, pose, min_px=4):
    cs = [c for c in components(ball_mask(rgb)) if len(c[0]) >= min_px]
    if not cs:
        return None
    ys, xs = max(cs, key=lambda c: len(c[0]))
    p = ray_plane(xs.mean(), ys.mean(), K, pose, BALL_Z)
    return {"pos": p[:2], "px": len(xs), "uv": (float(xs.mean()), float(ys.mean())),
            "edge": bool(xs.min() <= 0 or xs.max() >= rgb.shape[1]-1)}

def detect_target(rgb, K, pose):
    m = target_mask(rgb)
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return None
    # largest component cluster (rings are separate components; use median robust centre)
    u, v = np.median(xs), np.median(ys)
    p = ray_plane(u, v, K, pose, 0.0)
    return {"pos": p[:2], "px": len(xs), "uv": (float(u), float(v))}
