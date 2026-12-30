"""Depth/colour perception helpers for RememberColor (no Gemini)."""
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
    """MCP reply -> (meta dict, {(camera, kind): ndarray})."""
    content = reply["content"]
    meta = json.loads(content[0]["text"])
    imgs = {}
    for att in meta.get("attachments", []):
        blk = content[att["content_index"]]
        if blk.get("type") != "image":
            continue
        arr = np.array(Image.open(io.BytesIO(base64.b64decode(blk["data"]))))
        imgs[(att["camera"], att["kind"])] = arr
    return meta, imgs


def backproject(depth_u16, intr, pose):
    """Depth (mm, uint16) -> world points HxWx3 (nan where invalid). OpenGL camera."""
    K = np.array(intr["matrix"], dtype=float)
    d = depth_u16.astype(float) * 0.001
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xc = (u - K[0, 2]) / K[0, 0] * d
    yc = -(v - K[1, 2]) / K[1, 1] * d
    zc = -d
    pc = np.stack([xc, yc, zc], -1)
    R = quat_to_R(pose["quaternion_wxyz"])
    t = np.array(pose["position_m"])
    pw = pc @ R.T + t
    pw[d <= 0] = np.nan
    return pw


def find_cubes(meta, imgs, camera="front", zmin=0.012, zmax=0.08, min_px=6):
    """Segment raised objects on the table (cubes) by height. Returns list of dicts."""
    depth = imgs[(camera, "depth")]
    rgb = imgs[(camera, "rgb")][..., :3].astype(float)
    pw = backproject(depth, meta["camera_intrinsics"][camera], meta["camera_poses"][camera])
    z = pw[..., 2]
    x = pw[..., 0]
    y = pw[..., 1]
    mask = (z > zmin) & (z < zmax) & (np.abs(y) < 0.5) & (x > -0.4) & (x < 0.5)
    # exclude the gripper: anything near the TCP
    tcp = np.array(meta["state"][:3])
    near_tcp = np.linalg.norm(pw - tcp, axis=-1) < 0.07
    mask &= ~near_tcp
    labels = _label(mask)
    cubes = []
    for lab in range(1, labels.max() + 1):
        m = labels == lab
        n = int(m.sum())
        if n < min_px:
            continue
        pts = pw[m]
        col = np.median(rgb[m], axis=0)
        # top face: highest points
        top = pts[pts[:, 2] >= np.percentile(pts[:, 2], 60)]
        vs, us = np.nonzero(m)
        cubes.append({"n": n, "xyz": np.median(pts, axis=0).tolist(),
                      "top": np.median(top, axis=0).tolist(),
                      "zmax": float(np.nanmax(pts[:, 2])),
                      "rgb": col.tolist(), "uv": [float(us.mean()), float(vs.mean())]})
    return cubes


def _label(mask):
    """4-connected component labelling (pure numpy/python BFS)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=int)
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if labels[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        labels[y0, x0] = cur
        while stack:
            y, x = stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not labels[yy, xx]:
                    labels[yy, xx] = cur
                    stack.append((yy, xx))
    return labels


def color_dist(a, b):
    """Distance between two RGB colours, chromaticity-weighted and brightness-tolerant."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    na = a / (np.linalg.norm(a) + 1e-6); nb = b / (np.linalg.norm(b) + 1e-6)
    return float(np.linalg.norm(na - nb) * 255 + 0.3 * abs(np.linalg.norm(a) - np.linalg.norm(b)))
