"""Perception helpers: back-project agentview depth to world points, find microwave and boxes."""
import numpy as np

def backproject(depth_m, K, extr_w2c):
    """depth_m HxW metres (optical axis), K 3x3, extr 3x4 world->cam (OpenCV). Returns HxWx3 world pts."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - K[0, 2]) / K[0, 0] * depth_m
    y = (v - K[1, 2]) / K[1, 1] * depth_m
    pc = np.stack([x, y, depth_m], -1)
    R = extr_w2c[:, :3]; t = extr_w2c[:, 3]
    pw = (pc - t) @ R  # R^T (p - t)
    return pw

def extr_from_pose(position, quat_wxyz):
    """OpenGL camera pose (cam->world) to OpenCV world->cam 3x4."""
    w, x, y, z = quat_wxyz
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    Rcv = R @ np.diag([1, -1, -1])  # cam(cv)->world
    Rw2c = Rcv.T
    t = -Rw2c @ np.asarray(position)
    return np.concatenate([Rw2c, t[:, None]], 1)


# Offsets fitted on 50 expert demos (frame 0): expert grasp point minus perceived feature.
HANDLE_DX = -0.1240   # grasp_x = microwave dark-pixel x 98th percentile + DX
HANDLE_DY = -0.0231   # grasp_y = microwave dark-pixel y 2nd percentile + DY
HANDLE_Z = 0.582
COOK_OFF = (-0.0084, 0.0011)
CHOC_OFF = (-0.0093, 0.0023)
TABLE_Z = 0.43


def perceive(depth_m, rgb, K, extr):
    """Return dict with handle grasp point, cookie grasp xy, chocolate grasp xy and diagnostics."""
    P = backproject(depth_m, K, extr)
    rgbf = rgb.astype(float)
    br = rgbf.mean(-1)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    res = {'ok': True, 'notes': []}
    mw = (z > 0.46) & (z < 0.8) & (y > 0.15) & (y < 0.75) & (x > -0.35) & (x < 0.5) & (br < 60)
    if mw.sum() < 200:
        res['ok'] = False; res['notes'].append(f'microwave pixels {int(mw.sum())}')
    if mw.sum() > 20:
        res['mw_maxx'] = float(np.percentile(x[mw], 98)); res['mw_miny'] = float(np.percentile(y[mw], 2))
        res['mw_n'] = int(mw.sum())
        res['handle'] = np.array([res['mw_maxx'] + HANDLE_DX, res['mw_miny'] + HANDLE_DY, HANDLE_Z])
    ob = (z > TABLE_Z + 0.007) & (z < 0.6) & (x > -0.05) & (x < 0.4) & (y > -0.45) & (y < 0.2)
    pts = P[ob]; col = br[ob]
    if len(pts) < 40:
        res['ok'] = False; res['notes'].append(f'box pixels {len(pts)}')
        return res
    c1, c2 = pts[:, 1].min(), pts[:, 1].max()
    lab = None
    for _ in range(15):
        lab = np.abs(pts[:, 1] - c1) > np.abs(pts[:, 1] - c2)
        if lab.all() or (~lab).all():
            break
        c1, c2 = pts[~lab, 1].mean(), pts[lab, 1].mean()
    if lab.all() or (~lab).all():
        res['ok'] = False; res['notes'].append('one box cluster'); return res
    A, B = pts[~lab], pts[lab]
    ba, bb = col[~lab].mean(), col[lab].mean()
    # cookies box is the brighter one (~75 vs ~50 mean grey)
    if bb >= ba:
        cook, choc, bc, bs = B, A, bb, ba
    else:
        cook, choc, bc, bs = A, B, ba, bb
    res['cook'] = np.array([cook[:, 0].mean() + COOK_OFF[0], cook[:, 1].mean() + COOK_OFF[1]])
    res['choc'] = np.array([choc[:, 0].mean() + CHOC_OFF[0], choc[:, 1].mean() + CHOC_OFF[1]])
    res['cook_n'], res['choc_n'] = len(cook), len(choc)
    res['bright'] = (float(bc), float(bs))
    for nm, c in (('cook', cook), ('choc', choc)):
        spread = np.ptp(c[:, :2], axis=0)
        if spread.max() > 0.12:
            res['notes'].append(f'{nm} spread {spread}')
    return res


def perceive_meta(meta, im):
    cam = 'agentview'
    K = np.array(meta['camera_intrinsics'][cam]['matrix'])
    cp = meta['camera_poses'][cam]
    E = extr_from_pose(cp['position_m'], cp['quaternion_wxyz'])
    return perceive(im[(cam, 'depth')], im[(cam, 'rgb')][..., :3], K, E)


def box_near(meta, im, xy_prev, off, radius=0.045):
    """Re-locate a single box near a previous estimate (for re-grasp). Returns grasp xy or None."""
    cam = 'agentview'
    K = np.array(meta['camera_intrinsics'][cam]['matrix'])
    cp = meta['camera_poses'][cam]
    E = extr_from_pose(cp['position_m'], cp['quaternion_wxyz'])
    P = backproject(im[(cam, 'depth')], K, E)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    prev = np.asarray(xy_prev) - np.asarray(off)
    sel = (z > TABLE_Z + 0.007) & (z < 0.6) & (np.hypot(x - prev[0], y - prev[1]) < radius)
    if sel.sum() < 25:
        return None
    return np.array([x[sel].mean() + off[0], y[sel].mean() + off[1]])
