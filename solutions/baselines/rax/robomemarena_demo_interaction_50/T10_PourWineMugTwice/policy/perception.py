"""Scene perception from agentview RGB-D: bottle and mug positions (world xy medians)."""
import base64, io, json
import numpy as np
from PIL import Image

def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def parse_obs(reply):
    """Return meta dict, and dict camera->(rgb uint8 HxWx3, depth_m HxW) from an MCP reply."""
    blocks = reply['content']
    meta = json.loads(blocks[0]['text'])
    imgs = {}
    for att in meta.get('attachments', []):
        b = blocks[att['content_index']]
        im = Image.open(io.BytesIO(base64.b64decode(b['data'])))
        imgs[(att['camera'], att['kind'])] = np.array(im)
    return meta, imgs

def backproject(depth_m, K, pos, quat_wxyz):
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_m
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    pc = np.stack([x, y, z], -1).reshape(-1, 3)
    R_gl = quat_wxyz_to_R(quat_wxyz)
    R_cv = R_gl @ np.diag([1.0, -1.0, -1.0])
    pw = pc @ R_cv.T + np.asarray(pos)
    return pw.reshape(H, W, 3)

def segment(P, rgb):
    """Bottle (dark) and mug (non-dark) points above the table in the work region."""
    rgb = rgb[..., :3].astype(int)
    m = (P[..., 2] > 0.44) & (P[..., 2] < 0.75) & (P[..., 0] > -0.35) & (P[..., 0] < 0.25) \
        & (P[..., 1] > 0.10) & (P[..., 1] < 0.45)
    dark = rgb.sum(-1) < 120
    return m & dark, m & ~dark

def locate(reply):
    """Return dict with bottle/mug xy medians and pixel counts, or raise ValueError."""
    meta, imgs = parse_obs(reply)
    rgb = imgs[('agentview', 'rgb')]
    d = imgs[('agentview', 'depth')].astype(float) * meta['depth']['agentview'].get('meters_per_unit', 0.001)
    K = meta['camera_intrinsics']['agentview']['matrix']
    cp = meta['camera_poses']['agentview']
    P = backproject(d, K, cp['position_m'], cp['quaternion_wxyz'])
    valid = d > 0
    b, g = segment(P, rgb)
    b &= valid; g &= valid
    out = {'n_bottle': int(b.sum()), 'n_mug': int(g.sum())}
    if b.sum() < 20 or g.sum() < 80:
        raise ValueError('segmentation too small: %s' % out)
    out['bottle'] = np.median(P[b][:, :2], 0).tolist()
    out['mug'] = np.median(P[g][:, :2], 0).tolist()
    out['bottle_ztop'] = float(np.percentile(P[b][:, 2], 98))
    out['mug_ztop'] = float(np.percentile(P[g][:, 2], 98))
    return out
