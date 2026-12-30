"""Geometry helpers: depth back-projection, rotations."""
import base64, io, json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R


def parse_reply(reply):
    """Return (meta dict, list of image blocks)."""
    meta, imgs = None, []
    for b in reply.get('content', []):
        if b.get('type') == 'text' and meta is None:
            try:
                meta = json.loads(b['text'])
            except Exception:
                meta = {'raw': b['text']}
        elif b.get('type') == 'image':
            imgs.append(b)
    return meta or {}, imgs


def decode_images(meta, imgs):
    """Map (camera, kind) -> numpy array."""
    out = {}
    for att in meta.get('attachments', []):
        idx = att['content_index'] - 1
        if idx < 0 or idx >= len(imgs):
            continue
        arr = np.array(Image.open(io.BytesIO(base64.b64decode(imgs[idx]['data']))))
        out[(att['camera'], att['kind'])] = arr
    return out


def backproject(meta, depth_png, camera):
    """depth_png uint16 mm -> HxWx3 world points (nan where invalid)."""
    K = np.array(meta['camera_intrinsics'][camera]['matrix'])
    pose = meta['camera_poses'][camera]
    pos = np.array(pose['position_m'])
    w, x, y, z = pose['quaternion_wxyz']
    Rwc = R.from_quat([x, y, z, w]).as_matrix()  # OpenGL camera -> world
    d = depth_png.astype(np.float64) * meta['depth'][camera].get('meters_per_unit', 0.001)
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    xc = (u - K[0, 2]) / K[0, 0] * d
    yc = (v - K[1, 2]) / K[1, 1] * d
    # OpenCV (x right, y down, z fwd) -> OpenGL (x right, y up, z back)
    pc = np.stack([xc, -yc, -d], -1)
    pw = pc @ Rwc.T + pos
    pw[d <= 0] = np.nan
    return pw


def rotvec_to_R(rv):
    return R.from_rotvec(rv).as_matrix()


def rot_error(cur_rv, tgt_rv):
    """World-frame rotation vector taking current orientation to target."""
    Rc = R.from_rotvec(cur_rv)
    Rt = R.from_rotvec(tgt_rv)
    return (Rt * Rc.inv()).as_rotvec()
