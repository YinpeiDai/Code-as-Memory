import base64, io, json
import numpy as np

def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def parse_obs(result):
    """Parse an MCP observe/step result into dict with meta, rgb, depth arrays."""
    from PIL import Image
    blocks = result['content']
    meta = json.loads(blocks[0]['text'])
    out = {'meta': meta, 'state': np.array(meta['state'], float)}
    for att in meta.get('attachments', []):
        b = blocks[att['content_index']]
        img = Image.open(io.BytesIO(base64.b64decode(b['data'])))
        arr = np.array(img)
        if att['kind'] == 'depth':
            arr = arr.astype(np.float64) * 0.001
        out[(att['camera'], att['kind'])] = arr
    cams = {}
    for cam, K in meta.get('camera_intrinsics', {}).items():
        p = meta['camera_poses'][cam]
        cams[cam] = {'K': np.array(K['matrix'], float),
                     'R': quat_wxyz_to_R(p['quaternion_wxyz']),
                     't': np.array(p['position_m'], float)}
    out['cams'] = cams
    return out

def backproject(depth, cam, mask=None):
    """Return world points (H,W,3) for an OpenGL-pose camera, depth = optical-axis metres."""
    K, R, t = cam['K'], cam['R'], cam['t']
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    pc = np.stack([x, -y, -depth], -1)   # OpenCV -> OpenGL camera axes
    return pc @ R.T + t

def cam_from_extrinsic(K, ext):
    """From h5 world->camera OpenCV [R|t] make an OpenGL-pose cam dict."""
    Rcw, tcw = ext[:, :3], ext[:, 3]
    Rwc = Rcw.T
    pos = -Rwc @ tcw
    Rgl = Rwc @ np.diag([1, -1, -1])
    return {'K': K, 'R': Rgl, 't': pos}


def agent_points(obs):
    P = backproject(obs[('agentview', 'depth')], obs['cams']['agentview'])
    return P.reshape(-1, 3)


def detect_handle(P, zband=(0.585, 0.625)):
    """Middle-drawer handle grasp point from agentview world points.
    Calibrated on 50 expert demos (std ~1mm)."""
    m = (P[:, 2] > 0.44) & (P[:, 2] < 0.70) & (P[:, 1] > 0.3) & (P[:, 1] < 0.65) & (P[:, 0] > -0.15) & (P[:, 0] < 0.5)
    Q = P[m]
    if len(Q) < 200: return None, {'reason': 'few cabinet points', 'n': int(len(Q))}
    hist, edges = np.histogram(Q[:, 1], bins=np.arange(0.3, 0.65, 0.004))
    fy = edges[np.argmax(hist)] + 0.002
    face = Q[np.abs(Q[:, 1] - fy) < 0.006]
    xr = (np.percentile(face[:, 0], 2), np.percentile(face[:, 0], 98))
    H = Q[(Q[:, 1] < fy - 0.01) & (Q[:, 1] > fy - 0.06) & (Q[:, 0] > xr[0] + 0.06) & (Q[:, 0] < xr[1] + 0.02)]
    s = H[(H[:, 2] > zband[0]) & (H[:, 2] < zband[1])]
    info = {'face_y': float(fy), 'face_x': [float(xr[0]), float(xr[1])], 'n_handle': int(len(s))}
    if len(s) < 10: return None, dict(info, reason='few handle points')
    xs = np.sort(s[:, 0])
    est = np.array([(xs[1] + xs[-2]) / 2 + 0.004, fy - 0.02 + 0.001, s[:, 2].mean()])
    info['handle_x_range'] = [float(xs[0]), float(xs[-1])]
    return est, info


def detect_box(P, prior, r=0.07, zmin=0.437):
    """Centroid of points above the table near a prior xy."""
    m = (np.hypot(P[:, 0] - prior[0], P[:, 1] - prior[1]) < r) & (P[:, 2] > zmin) & (P[:, 2] < 0.55)
    Q = P[m]
    if len(Q) < 15: return None, {'n': int(len(Q))}
    c = np.array([(Q[:, 0].min() + Q[:, 0].max()) / 2, (Q[:, 1].min() + Q[:, 1].max()) / 2, Q[:, 2].max()])
    return c, {'n': int(len(Q)), 'x': [float(Q[:, 0].min()), float(Q[:, 0].max())],
               'y': [float(Q[:, 1].min()), float(Q[:, 1].max())], 'zmax': float(Q[:, 2].max())}


def detect_open_handle(P, hx, hy, zband=(0.585, 0.625)):
    """After pulling: find the middle-drawer handle displaced toward -y.
    Returns (handle_y_now or None, info). hy = closed grasp y."""
    m = (np.abs(P[:, 0] - hx) < 0.05) & (P[:, 2] > zband[0]) & (P[:, 2] < zband[1]) & \
        (P[:, 1] > hy - 0.34) & (P[:, 1] < hy - 0.03)
    Q = P[m]
    if len(Q) < 8: return None, {'n': int(len(Q))}
    # handle bar is the most -y structure in that band
    y = np.percentile(Q[:, 1], 5)
    return float(y) + 0.001, {'n': int(len(Q)), 'y5': float(y), 'ymed': float(np.median(Q[:, 1]))}
