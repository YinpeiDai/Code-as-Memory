"""Reply parsing + depth geometry for cam_robomme_plus (plus_* tools)."""
import base64, io, json
import numpy as np

def reply_json(res):
    if not isinstance(res, dict):
        return {}
    for b in res.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'text':
            try:
                j = json.loads(b.get('text', ''))
                if isinstance(j, dict):
                    return j
            except Exception:
                continue
    sc = res.get('structuredContent')
    return sc if isinstance(sc, dict) else {}

def decode_png(b64):
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(b64)))
    if im.mode in ('I;16', 'I;16B', 'I', 'F'):
        return np.array(im)
    if im.mode not in ('RGB', 'L'):
        im = im.convert('RGB')
    return np.array(im)

def reply_images(res, j):
    """dict (camera, kind) -> array, using the attachments table."""
    blocks = res.get('content', []) or []
    out = {}
    for a in j.get('attachments', []) or []:
        try:
            b = blocks[a['content_index']]
            if b.get('type') == 'image' and b.get('data'):
                out[(a['camera'], a['kind'])] = decode_png(b['data'])
        except Exception:
            pass
    return out

def quat_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

class Cam:
    def __init__(self, K, pos, quat):
        self.K = np.array(K, float); self.pos = np.array(pos, float); self.R = quat_R(quat)
    def backproject(self, depth_m):
        h, w = depth_m.shape
        u, v = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
        xc = (u - self.K[0, 2]) / self.K[0, 0] * depth_m
        yc = -(v - self.K[1, 2]) / self.K[1, 1] * depth_m
        P = np.stack([xc, yc, -depth_m], -1)
        return P @ self.R.T + self.pos
    def project(self, pw):
        pc = (np.asarray(pw, float) - self.pos) @ self.R
        d = -pc[..., 2]
        u = self.K[0, 0] * pc[..., 0] / d + self.K[0, 2]
        v = -self.K[1, 1] * pc[..., 1] / d + self.K[1, 2]
        return u, v

def cam_from(j, name):
    try:
        K = j['camera_intrinsics'][name]['matrix']
        p = j['camera_poses'][name]
        return Cam(K, p['position_m'], p['quaternion_wxyz'])
    except Exception:
        return None

def depth_m(img, j, name):
    mpu = 0.001
    try:
        mpu = float(j['depth'][name].get('meters_per_unit', 0.001))
    except Exception:
        pass
    d = img.astype(float) * mpu
    d[img == 0] = np.nan
    return d
