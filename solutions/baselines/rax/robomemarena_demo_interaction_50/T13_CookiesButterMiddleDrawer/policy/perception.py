"""Observation parsing and geometry for the T13 drawer task."""
import base64
import io
import json

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot


def parse_reply(reply):
    """Return (meta dict, list of image arrays in content order after the text block)."""
    content = reply.get("content", [])
    meta = {}
    imgs = []
    for b in content:
        if b.get("type") == "text" and not meta:
            try:
                meta = json.loads(b["text"])
            except Exception:
                meta = {"raw_text": b.get("text", "")}
        elif b.get("type") == "image":
            imgs.append(b["data"])
    return meta, imgs


def decode_png(data_b64):
    im = Image.open(io.BytesIO(base64.b64decode(data_b64)))
    return np.array(im)


def get_images(meta, imgs):
    """Map attachments to arrays: {('agentview','rgb'): arr, ...}."""
    out = {}
    atts = meta.get("attachments") or []
    for a in atts:
        idx = a.get("content_index")
        if idx is None:
            continue
        j = idx - 1  # content_index counts the text block at 0
        if 0 <= j < len(imgs):
            try:
                out[(a["camera"], a["kind"])] = decode_png(imgs[j])
            except Exception:
                pass
    return out


def cam_extrinsic(meta, cam="agentview"):
    """Return (K, R_wc, p) with world = R_wc @ x_cv + p (OpenCV camera coords)."""
    K = np.array(meta["camera_intrinsics"][cam]["matrix"], dtype=float)
    pose = meta["camera_poses"][cam]
    w, x, y, z = pose["quaternion_wxyz"]
    R_gl = Rot.from_quat([x, y, z, w]).as_matrix()
    R_wc = R_gl @ np.diag([1.0, -1.0, -1.0])
    return K, R_wc, np.array(pose["position_m"], dtype=float)


def backproject(depth_mm, K, R_wc, p):
    H, W = depth_mm.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_mm.astype(float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], -1).reshape(-1, 3)
    valid = (depth_mm.reshape(-1) > 0)
    return pc @ R_wc.T + p, valid


# Calibrated offsets from 50 expert demos (experiments/cab_feat2.py)
HANDLE_DX = -0.1272   # handle x = pct98(cabinet x) + HANDLE_DX
HANDLE_DY = -0.0183   # handle y = pct1(cabinet top y) + HANDLE_DY
HANDLE_Z = 0.607


def locate_handle(rgb, depth_mm, K, R_wc, p):
    """Middle-drawer handle grasp point from agentview RGB-D. Returns (xyz, info)."""
    P, valid = backproject(depth_mm, K, R_wc, p)
    c = rgb.reshape(-1, 3).astype(int).sum(1)
    m = (valid & (P[:, 1] > 0.25) & (P[:, 2] > 0.45) & (P[:, 2] < 0.75)
         & (P[:, 0] > -0.2) & (P[:, 0] < 0.5) & (c < 200))
    Q = P[m]
    info = {"n_cab": int(m.sum())}
    if len(Q) < 500:
        return None, info
    zmax = np.percentile(Q[:, 2], 99.5)
    top = Q[Q[:, 2] > zmax - 0.01]
    info.update(n_top=int(len(top)), zmax=float(zmax))
    if len(top) < 50:
        return None, info
    hx = np.percentile(Q[:, 0], 98) + HANDLE_DX
    hy = np.percentile(top[:, 1], 1) + HANDLE_DY
    # secondary estimate of y (median of cabinet points), for consistency check
    hy2 = np.median(Q[:, 1]) - 0.0853
    info.update(hy_alt=float(hy2), dy_alt=float(hy - hy2))
    return np.array([hx, hy, HANDLE_Z]), info


TABLE_Z = 0.430
# reference object features (median xy of points >6 mm above table within 4 cm of nominal),
# identical across all 50 demos; see experiments/obj_feat3.py
OBJ_REF = {  # name: (nominal grasp xyz from demos, reference depth feature xy)
    "cookies": (np.array([0.216, -0.328, 0.433]), np.array([0.2212, -0.3278])),
    "butter": (np.array([0.110, -0.203, 0.434]), np.array([0.1146, -0.2041])),
}


def locate_object(P, valid, name, min_shift=0.0, max_shift=0.06):
    """Grasp point for a named object: nominal shifted by the measured feature displacement."""
    nominal, ref = OBJ_REF[name]
    c = ref.copy()
    feat = None
    n = 0
    for _ in range(3):
        feat, n = object_feature(P, valid, c)
        if feat is None:
            break
        if np.linalg.norm(feat[:2] - c) < 0.002:
            break
        c = feat[:2]
    info = {"n": n, "feat": None if feat is None else feat.round(4).tolist()}
    if feat is None:
        return nominal.copy(), info
    shift = feat[:2] - ref
    info["shift"] = shift.round(4).tolist()
    if np.linalg.norm(shift) < min_shift or np.linalg.norm(shift) > max_shift:
        return nominal.copy(), info
    g = nominal.copy()
    g[:2] += shift
    return g, info


def object_feature(P, valid, nominal_xy, radius=0.04):
    d = np.hypot(P[:, 0] - nominal_xy[0], P[:, 1] - nominal_xy[1])
    m = valid & (d < radius) & (P[:, 2] > TABLE_Z + 0.006) & (P[:, 2] < TABLE_Z + 0.08)
    q = P[m]
    if len(q) < 30:
        return None, int(len(q))
    return np.array([np.median(q[:, 0]), np.median(q[:, 1]), np.percentile(q[:, 2], 95)]), int(len(q))
