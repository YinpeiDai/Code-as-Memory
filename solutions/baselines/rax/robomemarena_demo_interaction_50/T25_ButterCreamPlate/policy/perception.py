"""Depth + colour perception for butter / cream / plate2 from the agentview camera."""
import base64, io, json
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation as R

TABLE_Z = 0.431


def parse_obs(reply):
    """Return meta dict and decoded images {('agentview','rgb'):arr,...}."""
    c = reply['content']
    meta = json.loads(c[0]['text'])
    imgs = {}
    for att in meta.get('attachments', []):
        b = c[att['content_index']]
        arr = np.array(Image.open(io.BytesIO(base64.b64decode(b['data']))))
        imgs[(att['camera'], att['kind'])] = arr
    return meta, imgs


def extrinsic_from_pose(pose):
    p = np.array(pose['position_m'], float)
    w, x, y, z = pose['quaternion_wxyz']
    Rgl = R.from_quat([x, y, z, w]).as_matrix()
    Rcv = Rgl @ np.diag([1, -1, -1])
    return np.c_[Rcv.T, -Rcv.T @ p]


def deproj(depth_mm, K, E):
    v, u = np.mgrid[0:depth_mm.shape[0], 0:depth_mm.shape[1]]
    z = depth_mm.astype(float) / 1000.0
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    Pc = np.stack([x, y, z], -1)
    Rm = E[:, :3]; t = E[:, 3]
    P = (Pc - t) @ Rm
    P[depth_mm == 0] = np.nan
    return P


def cloud(meta, imgs, cam='agentview'):
    K = np.array(meta['camera_intrinsics'][cam]['matrix'])
    E = extrinsic_from_pose(meta['camera_poses'][cam])
    return deproj(imgs[(cam, 'depth')], K, E)


def _biggest(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (np.argmax(sizes) + 1)


def detect(rgb, P, table_z=TABLE_Z, region_y=(-0.45, 0.40)):
    """Detect butter (orange), cream (blue) and plate2 (white, y>-0.05).

    Returns dict name -> dict(xyz, n, ztop, ext) or None.
    """
    rgbf = rgb.astype(float)
    r, g, b = rgbf[..., 0], rgbf[..., 1], rgbf[..., 2]
    mx = rgbf.max(-1); mn = rgbf.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    with np.errstate(invalid='ignore'):
        region = (X > -0.05) & (X < 0.45) & (Y > region_y[0]) & (Y < region_y[1]) & (Z < 0.56)
        obj = region & (Z > table_z + 0.006)
        blue = obj & (b > r + 10)
        red = obj & (sat > 0.45) & (r >= mx) & (r > 60)
        white = region & (r > 185) & (g > 185) & (b > 185) & (np.abs(Z - table_z) < 0.015)
    out = {}
    for name, m in (('butter', red), ('cream', blue)):
        mm = _biggest(m)
        if mm is None or mm.sum() < 8:
            out[name] = None
            continue
        pts = P[mm]
        zt = np.percentile(pts[:, 2], 90)
        top = pts[pts[:, 2] > zt - 0.006]
        out[name] = dict(xyz=np.median(top, 0), n=int(mm.sum()), ztop=float(zt),
                         xmed_all=float(np.median(pts[:, 0])),
                         ext=(pts.min(0), pts.max(0)))
    # plates: white blobs
    lab, n = ndimage.label(white)
    plates = []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < 20:
            continue
        plates.append(dict(xyz=np.median(P[mm], 0), n=int(mm.sum())))
    out['plates'] = plates
    return out


# Grasp offsets calibrated against the 50 expert demonstrations (expert grasp - feature):
#   butter: x = median(all pixels x) - 0.017 (std 3 mm), z = ztop - 0.0165
#   cream:  x = median(all pixels x) - 0.001,            z = ztop - 0.0215
GRASP_CAL = {'butter': (-0.017, -0.0165), 'cream': (-0.001, -0.0215)}


def grasp_point(name, det, table_z=TABLE_Z):
    dx, dz = GRASP_CAL[name]
    x = det['xmed_all'] + dx
    y = float(det['xyz'][1])
    z = float(np.clip(det['ztop'] + dz, table_z + 0.003, 0.455))
    return np.array([x, y, z])


# ---------------------------------------------------------------------------
# Fused multi-view footprint estimation (v3)

def colour_masks(rgb):
    rgbf = rgb.astype(float)
    r, g, b = rgbf[..., 0], rgbf[..., 1], rgbf[..., 2]
    mx = rgbf.max(-1); mn = rgbf.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    return {'butter': (sat > 0.45) & (r >= mx) & (r > 60), 'cream': (b > r + 10)}


def object_points(views, name, table_z=TABLE_Z, center=None, radius=0.09, min_h=0.008):
    """Collect world points of object `name` from a list of (rgb, P) views.

    Colour seeds are found per view (largest connected component above the table); then
    all above-table points within 6 mm (xy) of the seed footprint in that view are added,
    so white/dark faces of the same box are included.
    """
    pts_all = []
    for rgb, P in views:
        m = colour_masks(rgb)[name]
        with np.errstate(invalid='ignore'):
            above = (P[..., 2] > table_z + min_h) & (P[..., 2] < 0.56)
            if center is not None:
                above &= np.hypot(P[..., 0] - center[0], P[..., 1] - center[1]) < radius
        seed = _biggest(m & above)
        if seed is None or seed.sum() < 8:
            continue
        sp = P[seed]
        # grow: connected above-table region containing the seed, limited to near seed
        lab, n = ndimage.label(above)
        ids = np.unique(lab[seed]); ids = ids[ids > 0]
        region = np.isin(lab, ids)
        rp = P[region]
        c = np.median(sp[:, :2], 0)
        keep = np.hypot(rp[:, 0] - c[0], rp[:, 1] - c[1]) < 0.06
        pts_all.append(rp[keep])
    if not pts_all:
        return None
    return np.concatenate(pts_all, 0)


def footprint(pts, table_z=TABLE_Z):
    """Oriented footprint of a box from its above-table points.

    Returns dict(center xy, yaw of long axis (rad, in (-pi/2, pi/2]), length, width, ztop, n).
    """
    xy = pts[:, :2]
    zt = float(np.percentile(pts[:, 2], 95))
    # orientation from the upper part of the box (less contaminated by neighbours)
    upper = xy[pts[:, 2] > table_z + 0.6 * (zt - table_z)]
    if len(upper) < 10:
        upper = xy
    c0 = upper.mean(0)
    cov = np.cov((upper - c0).T)
    w, v = np.linalg.eigh(cov)
    ax = v[:, 1]
    yaw = float(np.arctan2(ax[1], ax[0]))
    if yaw > np.pi / 2: yaw -= np.pi
    if yaw <= -np.pi / 2: yaw += np.pi
    Rm = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    q = (xy - c0) @ Rm.T
    lo = np.percentile(q, 2, axis=0); hi = np.percentile(q, 98, axis=0)
    mid = (lo + hi) / 2
    center = c0 + mid @ Rm
    return dict(center=center, yaw=yaw, length=float(hi[0] - lo[0]), width=float(hi[1] - lo[1]),
                ztop=zt, n=int(len(pts)))


def detect_any(rgb, P, exclude=(), table_z=TABLE_Z, min_h=0.018, min_n=8):
    """Fallback: largest non-blue, non-white blob clearly above the plate rims.

    Used when an item's colour mask fails (e.g. the butter turned to show a narrow,
    differently coloured face).  `exclude` is a list of (x, y, r) discs to ignore.
    """
    rgbf = rgb.astype(float)
    r, g, b = rgbf[..., 0], rgbf[..., 1], rgbf[..., 2]
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    with np.errstate(invalid='ignore'):
        m = (X > -0.05) & (X < 0.45) & (Y > -0.45) & (Y < 0.40) & (Z < 0.56) & (Z > table_z + min_h)
        m &= ~(b > r + 10)
        m &= ~((r > 185) & (g > 185) & (b > 185))
        for (ex, ey, er) in exclude:
            m &= ~(np.hypot(X - ex, Y - ey) < er)
    mm = _biggest(m)
    if mm is None or mm.sum() < min_n:
        return None
    pts = P[mm]
    zt = np.percentile(pts[:, 2], 90)
    top = pts[pts[:, 2] > zt - 0.006]
    return dict(xyz=np.median(top, 0), n=int(mm.sum()), ztop=float(zt),
                xmed_all=float(np.median(pts[:, 0])), ext=(pts.min(0), pts.max(0)))
