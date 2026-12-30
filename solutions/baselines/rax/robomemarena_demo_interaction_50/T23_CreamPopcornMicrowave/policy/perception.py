"""Perception from one observation: microwave box centre (agentview depth) and
cream / popcorn centroids (wrist depth + colour)."""
import base64, io, json
import numpy as np

TABLE_Z_OBJ = 0.436   # points above this (and below 0.47) count as flat objects on the table


def quat_wxyz_to_R(q):
    w, x, y, z = q
    n = (w*w + x*x + y*y + z*z) ** 0.5
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def extrinsic_from_pose(pose):
    """OpenGL camera pose (camera-to-world) -> OpenCV world-to-camera 3x4."""
    Rgl = quat_wxyz_to_R(pose['quaternion_wxyz'])
    Rcv = Rgl @ np.diag([1.0, -1.0, -1.0])
    p = np.array(pose['position_m'], float)
    Rt = Rcv.T
    return np.concatenate([Rt, (-Rt @ p)[:, None]], 1)


def backproject(depth_mm, K, E):
    z = depth_mm.astype(float) / 1000.0
    v, u = np.mgrid[0:depth_mm.shape[0], 0:depth_mm.shape[1]]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    P = np.stack([x, y, z], -1).reshape(-1, 3)
    W = (P - E[:, 3]) @ E[:, :3]
    W = W.reshape(depth_mm.shape[0], depth_mm.shape[1], 3)
    W[z <= 0] = np.nan
    return W


def microwave_features(W):
    """W: agentview world points HxWx3. Returns dict with box centre (x, y) or None."""
    P = W.reshape(-1, 3)
    ok = np.isfinite(P).all(1)
    P = P[ok]
    m = (P[:, 2] > 0.45) & (P[:, 1] > 0.15) & (P[:, 0] > -0.4) & (P[:, 0] < 0.6) & (P[:, 1] < 0.9)
    Q = P[m]
    if len(Q) < 300:
        return None
    return {'cx': float((Q[:, 0].min() + Q[:, 0].max()) / 2),
            'cy': float((Q[:, 1].min() + Q[:, 1].max()) / 2),
            'xmin': float(Q[:, 0].min()), 'xmax': float(Q[:, 0].max()),
            'ymin': float(Q[:, 1].min()), 'ymax': float(Q[:, 1].max()),
            'zmax': float(Q[:, 2].max()), 'n': int(len(Q))}


def object_features(W, rgb, region=(0.0, 0.42, -0.45, 0.15)):
    """W: wrist (or other) world points, rgb HxWx3. Finds flat objects on table.
    Returns dict cream/popcorn -> (x, y, n, blueness) or None entries."""
    P = W.reshape(-1, 3)
    C = rgb.reshape(-1, 3).astype(float)
    ok = np.isfinite(P).all(1)
    x0, x1, y0, y1 = region
    m = ok & (P[:, 2] > TABLE_Z_OBJ) & (P[:, 2] < 0.47) & (P[:, 0] > x0) & (P[:, 0] < x1) & \
        (P[:, 1] > y0) & (P[:, 1] < y1)
    Q = P[m]; CC = C[m]
    out = {'clusters': []}
    if len(Q) < 50:
        return out
    # cluster on a 2D grid with connected components (5 mm cells)
    cell = 0.005
    ij = np.floor(Q[:, :2] / cell).astype(int)
    keys = {}
    for idx, k in enumerate(map(tuple, ij)):
        keys.setdefault(k, []).append(idx)
    seen = set(); clusters = []
    for k in keys:
        if k in seen:
            continue
        stack = [k]; seen.add(k); members = []
        while stack:
            c = stack.pop(); members.extend(keys[c])
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    nb = (c[0]+di, c[1]+dj)
                    if nb in keys and nb not in seen:
                        seen.add(nb); stack.append(nb)
        if len(members) >= 40:
            mem = np.array(members)
            col = CC[mem].mean(0)
            clusters.append({'x': float(Q[mem, 0].mean()), 'y': float(Q[mem, 1].mean()),
                             'n': int(len(mem)), 'blue': float(col[2] - col[0]),
                             'xs': float(Q[mem, 0].ptp()), 'ys': float(Q[mem, 1].ptp())})
    clusters.sort(key=lambda c: -c['n'])
    out['clusters'] = clusters
    top = clusters[:2]
    if len(top) == 2:
        a, b = top
        # cream is the bluer one; fall back on y order (cream at higher y) if ambiguous
        if abs(a['blue'] - b['blue']) > 8:
            cr, pp = (a, b) if a['blue'] > b['blue'] else (b, a)
            out['label_by'] = 'colour'
        else:
            cr, pp = (a, b) if a['y'] > b['y'] else (b, a)
            out['label_by'] = 'y-order'
        out['cream'] = cr; out['popcorn'] = pp
    return out


def decode_obs(reply):
    """MCP reply -> (meta, images dict {camera_kind: array})."""
    blocks = reply['content']
    meta = json.loads(blocks[0]['text'])
    from PIL import Image
    imgs = {}
    for att in meta.get('attachments', []):
        b = blocks[att['content_index']]
        im = Image.open(io.BytesIO(base64.b64decode(b['data'])))
        arr = np.array(im)
        if att['kind'] == 'rgb' and arr.ndim == 3:
            arr = arr[..., :3]
        imgs[att['camera'] + '_' + att['kind']] = arr
    return meta, imgs


def perceive(meta, imgs):
    K = {c: np.array(meta['camera_intrinsics'][c]['matrix'], float) for c in ('agentview', 'wrist')}
    E = {c: extrinsic_from_pose(meta['camera_poses'][c]) for c in ('agentview', 'wrist')}
    Wa = backproject(imgs['agentview_depth'], K['agentview'], E['agentview'])
    Ww = backproject(imgs['wrist_depth'], K['wrist'], E['wrist'])
    mw = microwave_features(Wa)
    ob = object_features(Ww, imgs['wrist_rgb'])
    return {'mw': mw, 'obj': ob}
