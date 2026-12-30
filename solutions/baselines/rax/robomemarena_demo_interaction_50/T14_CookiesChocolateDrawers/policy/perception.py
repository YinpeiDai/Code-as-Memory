"""Observation parsing and geometric perception (no learned models)."""
import base64, io, json
import numpy as np
from PIL import Image


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def parse_reply(reply):
    """Return (meta dict, images dict) from an MCP reply with image blocks."""
    content = reply['content']
    meta = json.loads(next(b['text'] for b in content if b.get('type') == 'text'))
    imgs = {}
    for att in meta.get('attachments', []):
        idx = att['content_index']
        if idx >= len(content) or content[idx].get('type') != 'image':
            continue
        im = Image.open(io.BytesIO(base64.b64decode(content[idx]['data'])))
        arr = np.array(im)
        imgs[(att['camera'], att['kind'])] = arr
    return meta, imgs


def backproject(depth_raw, K, pose, meters_per_unit=0.001):
    """depth_raw HxW (z-depth). pose: dict position_m, quaternion_wxyz (OpenGL). Returns HxWx3 world pts."""
    H, W = depth_raw.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_raw.astype(np.float64) * meters_per_unit
    K = np.asarray(K)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc_gl = np.stack([x, -y, -z], -1)
    R = quat_to_R(pose['quaternion_wxyz'])
    t = np.asarray(pose['position_m'])
    pw = pc_gl.reshape(-1, 3) @ R.T + t
    out = pw.reshape(H, W, 3)
    out[z <= 0] = np.nan
    return out


def world_cloud(meta, imgs, cam='agentview'):
    d = imgs[(cam, 'depth')]
    K = meta['camera_intrinsics'][cam]['matrix']
    pose = meta['camera_poses'][cam]
    mpu = meta['depth'][cam].get('meters_per_unit', 0.001)
    return backproject(d, K, pose, mpu)


CAB_TOP_Z = 0.714


def locate_cabinet(rgb, P):
    """Cabinet top surface from agentview. Returns dict with cx, cy, ymin, n, yaw_deg, top_z."""
    valid = np.isfinite(P[..., 2])
    # find top surface height adaptively: dark points in cabinet region, high z
    region = valid & (P[..., 1] > 0.25) & (P[..., 1] < 0.9) & (P[..., 0] > -0.15) & (P[..., 0] < 0.5) & (rgb[..., :3].max(-1) < 90)
    if region.sum() < 100:
        return None
    zs = P[region][:, 2]
    zs = zs[(zs > 0.55) & (zs < 0.9)]
    if len(zs) < 50:
        return None
    hist, edges = np.histogram(zs, bins=np.arange(0.55, 0.9, 0.005))
    # topmost bin with substantial count
    good = np.where(hist > 40)[0]
    top_z = 0.5 * (edges[good[-1]] + edges[good[-1] + 1]) if len(good) else CAB_TOP_Z
    m = region & (np.abs(P[..., 2] - top_z) < 0.012)
    pts = P[m][:, :2]
    if len(pts) < 100:
        return None
    c = pts.mean(0)
    w, V = np.linalg.eigh(np.cov((pts - c).T))
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ymin = np.percentile(pts[:, 1], 1)
    x0, x1 = np.percentile(pts[:, 0], [1, 99])
    return dict(cx=float(c[0]), cy=float(c[1]), ymin=float(ymin), x0=float(x0), x1=float(x1),
                n=int(len(pts)), yaw_deg=float(ang), top_z=float(top_z))


def handle_targets(cab):
    """Grasp TCP positions for top and middle drawer handles (from demo regression)."""
    hx = cab['cx'] - 0.0135
    hy = cab['ymin'] - 0.009
    dz = cab['top_z'] - CAB_TOP_Z
    return dict(top=np.array([hx, hy, 0.673 + dz]), mid=np.array([hx, hy - 0.006, 0.607 + dz]))
