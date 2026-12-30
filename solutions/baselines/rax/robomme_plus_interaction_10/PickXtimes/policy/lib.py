"""Reply parsing and geometry for the plus_* MCP tools."""
import base64, io, json
import numpy as np
from PIL import Image


def parse(reply):
    content = reply.get('content', []) if isinstance(reply, dict) else reply
    meta = {}
    for b in content:
        if b.get('type') == 'text':
            try:
                meta = json.loads(b['text'])
                break
            except Exception:
                continue
    imgs = {}
    for a in meta.get('attachments', []) or []:
        try:
            b = content[a['content_index']]
            raw = base64.b64decode(b['data'])
            im = Image.open(io.BytesIO(raw))
            arr = np.array(im)
            if a['kind'] == 'rgb':
                arr = arr[..., :3].astype(np.uint8)
            else:
                arr = arr.astype(np.float32) * float(meta.get('depth', {}).get(a['camera'], {}).get('meters_per_unit', 0.001))
            imgs[a['camera'] + '_' + a['kind']] = arr
        except Exception:
            pass
    return meta, imgs


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def cam_model(meta, cam):
    K = np.array(meta['camera_intrinsics'][cam]['matrix'], float)
    p = meta['camera_poses'][cam]
    R = quat_to_R(p['quaternion_wxyz'])
    t = np.array(p['position_m'], float)
    return K, R, t


def backproject(meta, cam, uv, depth):
    """uv: (N,2) pixel coords (u=col, v=row); depth image in metres. OpenGL camera."""
    K, R, t = cam_model(meta, cam)
    uv = np.asarray(uv, float).reshape(-1, 2)
    u, v = uv[:, 0], uv[:, 1]
    d = depth[np.clip(v.astype(int), 0, depth.shape[0] - 1), np.clip(u.astype(int), 0, depth.shape[1] - 1)]
    xc = (u - K[0, 2]) / K[0, 0] * d
    yc = -(v - K[1, 2]) / K[1, 1] * d
    zc = -d
    P = np.stack([xc, yc, zc], 1) @ R.T + t
    P[d <= 0] = np.nan
    return P


def project(meta, cam, P):
    K, R, t = cam_model(meta, cam)
    Pc = (np.asarray(P, float).reshape(-1, 3) - t) @ R
    u = K[0, 2] + K[0, 0] * Pc[:, 0] / (-Pc[:, 2])
    v = K[1, 2] - K[1, 1] * Pc[:, 1] / (-Pc[:, 2])
    return np.stack([u, v], 1)


def rotvec_to_R(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = np.clip(c, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        if k[i] > 1e-6:
            k = A[:, i] / k[i]
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th
