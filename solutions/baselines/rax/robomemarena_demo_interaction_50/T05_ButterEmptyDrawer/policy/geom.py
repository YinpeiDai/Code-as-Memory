"""Observation parsing, camera geometry and cabinet/butter perception."""
import base64, io, json
import numpy as np
from PIL import Image


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def parse(reply):
    """Return (meta dict, {camera: rgb}, {camera: depth_m})."""
    content = reply["content"]
    meta = json.loads(content[0]["text"])
    rgb, depth = {}, {}
    for att in meta.get("attachments", []):
        b = content[att["content_index"]]
        img = Image.open(io.BytesIO(base64.b64decode(b["data"])))
        arr = np.array(img)
        if att["kind"] == "rgb":
            rgb[att["camera"]] = arr[..., :3]
        elif att["kind"] == "depth":
            depth[att["camera"]] = arr.astype(np.float64) * meta["depth"][att["camera"]].get("meters_per_unit", 0.001)
    return meta, rgb, depth


def cam_params(meta, cam):
    K = np.array(meta["camera_intrinsics"][cam]["matrix"], dtype=float)
    pose = meta["camera_poses"][cam]
    Rgl = quat_to_mat(pose["quaternion_wxyz"])
    Rcv = Rgl @ np.diag([1.0, -1.0, -1.0])  # camera->world, OpenCV axes
    p = np.array(pose["position_m"], dtype=float)
    return K, Rcv, p


def backproject(depth, K, Rcv, p):
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    z = depth
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    c = np.stack([x, y, z], -1)
    return c @ Rcv.T + p


def project(P, K, Rcv, p):
    c = (np.asarray(P, float) - p) @ Rcv
    uv = c[..., :2] / c[..., 2:3] * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]
    return uv


def locate_cabinet(meta, rgb, depth):
    """Top-handle grasp point from agentview (calibrated on 50 demos, ~1 mm)."""
    K, R, p = cam_params(meta, "agentview")
    W = backproject(depth["agentview"], K, R, p)
    im = rgb["agentview"].astype(int)
    m = (im.max(-1) < 70) & (depth["agentview"] > 0)
    m &= (W[..., 2] > 0.45) & (W[..., 2] < 0.75) & (W[..., 1] > 0.2) & (W[..., 0] > -0.1) & (W[..., 0] < 0.4)
    P = W[m]
    if len(P) < 200:
        return None
    xmax = np.percentile(P[:, 0], 99.9)
    ymax = np.percentile(P[:, 1], 99.9)
    return {"x": float(xmax - 0.1325), "y": float(ymax - 0.197), "n": int(len(P)),
            "xmax": float(xmax), "ymax": float(ymax)}


def drawer_contents(meta, rgb, depth, hx, hy, y_open, z_handle):
    """Inspect an open drawer in agentview: returns dict with occupancy evidence."""
    K, R, p = cam_params(meta, "agentview")
    W = backproject(depth["agentview"], K, R, p)
    floor_guess = z_handle - 0.02
    m = (np.abs(W[..., 0] - hx) < 0.055) & (W[..., 1] > y_open + 0.03) & (W[..., 1] < hy - 0.02)
    m &= (W[..., 2] > floor_guess - 0.03) & (W[..., 2] < floor_guess + 0.07)
    P = W[m]
    col = rgb["agentview"][m].astype(int)
    if len(P) < 10:
        return {"n": int(len(P)), "occupied": None}
    zs = P[:, 2]
    floor = float(np.percentile(zs, 20))
    raised = int(((zs > floor + 0.008) & (zs < floor + 0.06)).sum())
    sat = col.max(-1) - col.min(-1)
    bright = col.max(-1)
    colored = int(((sat > 35) | (bright > 110)).sum())
    frac_r = raised / len(P)
    frac_c = colored / len(P)
    return {"n": int(len(P)), "floor": floor, "raised": raised, "colored": colored,
            "frac_raised": frac_r, "frac_colored": frac_c,
            "occupied": bool(frac_c > 0.05 or frac_r > 0.32)}


BUTTER_DEFAULT = (0.110, -0.202)


def locate_butter(meta, rgb, depth, prior=BUTTER_DEFAULT, radius=0.08):
    """Butter centre (x, y, top z) from agentview: colored raised blob near prior."""
    K, R, p = cam_params(meta, "agentview")
    W = backproject(depth["agentview"], K, R, p)
    im = rgb["agentview"].astype(int)
    sat = im.max(-1) - im.min(-1)
    near = (np.hypot(W[..., 0] - prior[0], W[..., 1] - prior[1]) < radius)
    m = near & (W[..., 2] > 0.437) & (W[..., 2] < 0.56) & (depth["agentview"] > 0)
    if m.sum() < 5:
        return None
    P = W[m]
    # keep the largest cluster around its median
    c = np.median(P[:, :2], 0)
    for _ in range(3):
        d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        Q = P[d < 0.04]
        if len(Q) < 3:
            break
        c = np.median(Q[:, :2], 0)
    return {"x": float(c[0]), "y": float(c[1]), "ztop": float(np.percentile(Q[:, 2], 90)), "n": int(len(Q)),
            "sat": float(np.mean(sat[m]))}
