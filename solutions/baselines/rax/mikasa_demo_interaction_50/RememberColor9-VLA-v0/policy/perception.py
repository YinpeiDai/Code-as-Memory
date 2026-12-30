"""Cube perception from RGB-D: segmentation by height above table, colour descriptors."""
import numpy as np

def backproject(depth_m, K, cam2world):
    """depth_m: HxW optical-axis metres. cam2world: 4x4 OpenCV camera->world. returns HxWx3 world pts."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth_m
    y = (v - K[1, 2]) / K[1, 1] * depth_m
    pc = np.stack([x, y, depth_m], -1)
    return pc @ cam2world[:3, :3].T + cam2world[:3, 3]

def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def opengl_pose_to_cv(pos, quat):
    R = quat_to_R(quat) @ np.diag([1, -1, -1])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = pos
    return T

def extrinsic_w2c_to_c2w(E):
    T = np.eye(4); R = E[:, :3]; t = E[:, 3]
    T[:3, :3] = R.T; T[:3, 3] = -R.T @ t
    return T

def label(mask):
    """4-connected components, returns list of index arrays (pure numpy/python BFS)."""
    H, W = mask.shape
    lab = -np.ones((H, W), int)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0] >= 0:
            continue
        idx = len(comps); stack = [(y0, x0)]; lab[y0, x0] = idx; pix = []
        while stack:
            y, x = stack.pop(); pix.append((y, x))
            for yy, xx in ((y+1, x), (y-1, x), (y, x+1), (y, x-1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and lab[yy, xx] < 0:
                    lab[yy, xx] = idx; stack.append((yy, xx))
        comps.append(np.array(pix))
    return comps

def rgb_to_hsv(rgb):
    rgb = rgb.astype(float) / 255.0
    mx = rgb.max(-1); mn = rgb.min(-1); d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h = np.zeros_like(mx)
    dd = np.maximum(d, 1e-9)
    h = np.where(mx == r, ((g - b) / dd) % 6, h)
    h = np.where(mx == g, (b - r) / dd + 2, h)
    h = np.where(mx == b, (r - g) / dd + 4, h)
    h = np.where(d < 1e-9, 0, h) * 60.0
    return h, s, mx

def find_cubes(rgb, depth_m, K, cam2world, zmin=0.012, zmax=0.07, min_pix=6,
               xy_box=(-0.45, 0.35, -0.45, 0.45)):
    """Return list of dicts: centroid world xyz (top-surface pts), pixel centroid, colour stats."""
    P = backproject(depth_m, K, cam2world)
    z = P[..., 2]
    valid = (depth_m > 0) & (z > zmin) & (z < zmax)
    valid &= (P[..., 0] > xy_box[0]) & (P[..., 0] < xy_box[1]) & (P[..., 1] > xy_box[2]) & (P[..., 1] < xy_box[3])
    h, s, v = rgb_to_hsv(rgb)
    valid &= s > 0.5   # cubes are pure colours; robot is grey
    out = []
    for pix in label(valid):
        if len(pix) < min_pix:
            continue
        yy, xx = pix[:, 0], pix[:, 1]
        pts = P[yy, xx]
        cols = rgb[yy, xx].astype(float)
        bright = cols.max(1)
        top = cols[bright >= np.percentile(bright, 60)]
        ztop = np.percentile(pts[:, 2], 90)
        topm = pts[:, 2] > ztop - 0.006
        ctr = pts[topm].mean(0) if topm.sum() >= 3 else np.median(pts, 0)
        out.append(dict(n=len(pix), ntop=int(topm.sum()), uv=(xx.mean(), yy.mean()), xyz=ctr,
                        zmax=float(np.percentile(pts[:, 2], 90)),
                        rgb=np.median(cols, 0), rgb_top=np.median(top, 0)))
    return out
