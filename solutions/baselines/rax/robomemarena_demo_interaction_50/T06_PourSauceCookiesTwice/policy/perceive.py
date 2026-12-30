"""Scene perception from agentview depth point cloud."""
import numpy as np

TABLE_Z_DEFAULT = 0.43


def table_height(pw):
    z = pw[..., 2]
    m = (pw[..., 0] > -0.3) & (pw[..., 0] < 0.45) & (np.abs(pw[..., 1]) < 0.5) & np.isfinite(z)
    zz = z[m]
    zz = zz[(zz > 0.3) & (zz < 0.6)]
    if zz.size < 100:
        return TABLE_Z_DEFAULT
    return float(np.median(zz))


def find_bottle(pw, table_z, region=None, exclude_xy=None):
    """Find the tallest compact object on the table (excluding drainer region y>0.3).
    Returns dict(xy, top_z, n) or None."""
    x, y, z = pw[..., 0], pw[..., 1], pw[..., 2]
    ok = np.isfinite(z)
    m = ok & (x > -0.35) & (x < 0.45) & (y > -0.55) & (y < 0.30) & (z > table_z + 0.025) & (z < table_z + 0.15)
    if exclude_xy is not None:
        for (ex, ey, r) in exclude_xy:
            m &= (x - ex) ** 2 + (y - ey) ** 2 > r * r
    pts = pw[m]
    if len(pts) < 5:
        return None
    # cluster around highest-density point: take histogram in xy 2cm bins
    H, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=[np.arange(-0.35, 0.46, 0.02), np.arange(-0.55, 0.31, 0.02)])
    i, j = np.unravel_index(np.argmax(H), H.shape)
    cx, cy = (xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2
    near = pts[(pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2 < 0.05 ** 2]
    top = np.percentile(near[:, 2], 95)
    cap = near[near[:, 2] > top - 0.012]
    return {'xy': cap[:, :2].mean(0).tolist(), 'top_z': float(top), 'n': int(len(near)), 'ncap': int(len(cap))}


def find_cookie(rgb, pw, table_z):
    """Cookies: small dark-brown flat object on the table, low height."""
    x, y, z = pw[..., 0], pw[..., 1], pw[..., 2]
    r, g, b = [rgb[..., i].astype(int) for i in range(3)]
    brown = (r > 60) & (r < 160) & (g < r - 20) & (b < g + 5) & (r - b > 35)
    m = brown & np.isfinite(z) & (x > -0.3) & (x < 0.45) & (y > -0.55) & (y < 0.3) & (z > table_z + 0.002) & (z < table_z + 0.05)
    pts = pw[m]
    if len(pts) < 5:
        return None
    med = np.median(pts[:, :2], 0)
    near = pts[np.linalg.norm(pts[:, :2] - med, axis=1) < 0.06]
    return {'xy': near[:, :2].mean(0).tolist(), 'n': int(len(near))}


def find_cap_wrist(pw, table_z, near_xy=None, radius=0.08):
    """Bottle cap centre from wrist-camera point cloud (world frame)."""
    x, y, z = pw[..., 0], pw[..., 1], pw[..., 2]
    m = np.isfinite(z) & (z > table_z + 0.03) & (z < table_z + 0.12)
    if near_xy is not None:
        m &= (x - near_xy[0]) ** 2 + (y - near_xy[1]) ** 2 < radius ** 2
    pts = pw[m]
    if len(pts) < 20:
        return None
    top = np.percentile(pts[:, 2], 97)
    cap = pts[pts[:, 2] > top - 0.010]
    # robust centre: median then mean within 4cm
    c = np.median(cap[:, :2], 0)
    cap = cap[np.linalg.norm(cap[:, :2] - c, axis=1) < 0.04]
    if len(cap) < 10:
        return None
    return {'xy': cap[:, :2].mean(0).tolist(), 'top_z': float(top), 'n': int(len(cap))}
