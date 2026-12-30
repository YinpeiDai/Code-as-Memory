"""Perception: decode observations, back-project depth, detect butter/popcorn/baskets."""
import base64, io, json
import numpy as np
from PIL import Image

def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def gl_pose_to_extrinsic(pos, quat):
    """OpenGL camera-to-world pose -> OpenCV world-to-camera 3x4."""
    Rc2w = quat_wxyz_to_R(quat) @ np.diag([1., -1., -1.])
    R = Rc2w.T
    t = -R @ np.asarray(pos, float)
    return np.hstack([R, t[:, None]])

def backproject(depth_mm, K, E):
    H, W = depth_mm.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_mm.astype(float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    P = np.stack([x, y, z], -1)
    R = E[:, :3]; t = E[:, 3]
    W_ = (P - t) @ R
    W_[z <= 0] = np.nan
    return W_

def decode_obs(reply):
    """MCP reply -> dict(meta, rgb{cam}, depth{cam}, K{cam}, E{cam})."""
    blocks = reply['content']
    meta = json.loads(blocks[0]['text'])
    out = {'meta': meta, 'rgb': {}, 'depth': {}, 'K': {}, 'E': {}}
    for att in meta.get('attachments', []):
        b = blocks[att['content_index']]
        im = Image.open(io.BytesIO(base64.b64decode(b['data'])))
        arr = np.array(im)
        if att['kind'] == 'rgb':
            out['rgb'][att['camera']] = arr[..., :3].astype(np.uint8)
        elif att['kind'] == 'depth':
            out['depth'][att['camera']] = arr.astype(np.int32)
    for cam, ci in meta.get('camera_intrinsics', {}).items():
        out['K'][cam] = np.array(ci['matrix'], float)
    for cam, cp in meta.get('camera_poses', {}).items():
        out['E'][cam] = gl_pose_to_extrinsic(cp['position_m'], cp['quaternion_wxyz'])
    return out

def _label(mask):
    try:
        from scipy import ndimage
        return ndimage.label(mask)
    except Exception:
        return _label_np(mask)

def _label_np(mask):
    """4-connected labelling without scipy (fallback)."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    n = 0
    for i0 in range(H):
        for j0 in range(W):
            if mask[i0, j0] and lab[i0, j0] == 0:
                n += 1
                stack = [(i0, j0)]
                lab[i0, j0] = n
                while stack:
                    i, j = stack.pop()
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        a, b = i + di, j + dj
                        if 0 <= a < H and 0 <= b < W and mask[a, b] and lab[a, b] == 0:
                            lab[a, b] = n
                            stack.append((a, b))
    return lab, n

def detect_table_objects(rgb, P, zmin_above=0.004, zmax_above=0.05, min_px=40):
    """Low flat objects on the table. Returns list of blobs with world centroid, color."""
    Z = P[..., 2]
    valid = np.isfinite(Z)
    table_cand = Z[valid & (Z > 0.3) & (Z < 0.6)]
    if table_cand.size == 0:
        return None, []
    zt = float(np.median(table_cand))
    m = valid & (Z > zt + zmin_above) & (Z < zt + zmax_above)
    lab, n = _label(m)
    blobs = []
    for i in range(1, n + 1):
        mm = lab == i
        cnt = int(mm.sum())
        if cnt < min_px:
            continue
        p = P[mm]; c = rgb[mm].astype(float)
        ext = p.max(0) - p.min(0)
        blobs.append(dict(n=cnt, xyz=np.median(p, 0), lo=p.min(0), hi=p.max(0), ext=ext,
                          rgb=c.mean(0), redness=float((c[:, 0] - c[:, 2]).mean()),
                          zmax=float(p[:, 2].max())))
    return zt, blobs

def detect_tall(P, zt, above=0.06, min_px=200):
    """Tall structures (baskets) rising above table."""
    Z = P[..., 2]
    m = np.isfinite(Z) & (Z > zt + above) & (Z < zt + 0.2)
    lab, n = _label(m)
    out = []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < min_px:
            continue
        p = P[mm]
        out.append(dict(n=int(mm.sum()), xyz=np.median(p, 0), lo=p.min(0), hi=p.max(0)))
    return out
