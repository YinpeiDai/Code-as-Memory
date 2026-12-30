"""Colour segmentation of chocolate box, cream box and plates in the agentview image,
3-D localisation via arena_pixel_to_position (preferred) or ray/plane intersection with the
fixed agentview calibration (fallback). Offsets calibrated on 50 demos (experiments/calib2.py).
"""
import json
import os
import re
from pathlib import Path

import numpy as np

import obsparse as op

HERE = Path(__file__).resolve().parent
CAL = json.load(open(HERE / "calib.json"))
K = np.array(CAL["agent_K"])
E = np.array(CAL["agent_E"])
_refs = np.load(HERE / "refs.npz")
REF_AGENT = _refs["agent"]
REF_WRIST = _refs["wrist"]

# grasp/place target = perceived point + offset (xy).  'A' = depth median, 'B' = ray-plane.
OFFS = {
    "choc": {"A": (-0.0152, -0.0046), "B": (-0.0154, -0.0056)},
    "plate": {"A": (-0.0009, -0.0036), "B": (-0.0007, -0.0036)},
    "cream0": {"A": (0.0005, -0.0023), "B": (-0.0087, -0.0032)},
    "cream1": {"A": (-0.0006, -0.0033), "B": (-0.0100, -0.0044)},
}
PLANE_Z = {"choc": 0.468, "cream": 0.468, "plate": 0.432}
# demo means of the grasp/place tcp xy, used only if perception fails completely
DEFAULT_XY = {"choc": (0.203, -0.232), "cream": (0.208, -0.152), "plate": (0.178, 0.124)}
# plausible world-xy ranges (generous) for sanity checks
XY_BOUNDS = {"choc": ((0.08, 0.34), (-0.36, -0.10)), "cream": ((0.08, 0.34), (-0.32, -0.04)),
             "plate": ((0.06, 0.32), (0.0, 0.26))}


def small(img):
    g = img.astype(np.float32).mean(-1) if img.ndim == 3 else img.astype(np.float32)
    h, w = g.shape
    if (h, w) != (256, 256):
        ys = (np.arange(256) * h // 256)
        xs = (np.arange(256) * w // 256)
        g = g[ys][:, xs]
    return g.reshape(64, 4, 64, 4).mean((1, 3))


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


TRANSFORMS = {
    "id": lambda x: x,
    "flipud": lambda x: x[::-1],
    "fliplr": lambda x: x[:, ::-1],
    "rot180": lambda x: x[::-1, ::-1],
}


def identify(img_list):
    """Pick the agentview RGB image and the transform that maps it to demo (h5) orientation.

    Returns (rgb_in_demo_orientation, transform_name, score, index) or (None, ...).
    """
    best = (None, None, -2.0, None)
    for idx, arr, hint in img_list:
        if arr is None or arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            continue
        if arr.shape[0] != 256 or arr.shape[1] != 256:
            continue
        s = small(arr)
        for name, tf in TRANSFORMS.items():
            ca = _corr(tf(s), REF_AGENT)
            cw = _corr(tf(s), REF_WRIST)
            bonus = 0.05 if "agent" in hint.lower() else (-0.05 if "wrist" in hint.lower() else 0.0)
            score = ca - max(0.0, cw - ca) * 0.5 + bonus
            if score > best[2]:
                best = (tf(arr), name, score, idx)
    return best


def to_live_uv(u, v, tf):
    """Map demo-orientation pixel (u=col, v=row) to the live image's pixel coordinates."""
    if tf == "flipud":
        return u, 255 - v
    if tf == "fliplr":
        return 255 - u, v
    if tf == "rot180":
        return 255 - u, 255 - v
    return u, v


def masks(rgb):
    r, g, b = [rgb[..., i].astype(int) for i in range(3)]
    br = (r + g + b) / 3.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    return {
        "choc": (br < 70) & (r >= b),
        "cream": (b > r + 25) & (b > g + 5),
        "plate": (br > 180) & (mx - mn < 14),
    }


def ray_plane(u, v, z0):
    R = E[:, :3]
    t = E[:, 3]
    c = -R.T @ t
    d = R.T @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    s = (z0 - c[2]) / d[2]
    return c + s * d


def ray_plane_many(uu, vv, z0):
    R = E[:, :3]
    t = E[:, 3]
    c = -R.T @ t
    dc = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, dtype=float)], -1)
    d = dc @ R  # == (R.T @ dc.T).T
    s = (z0 - c[2]) / d[..., 2]
    return c + s[..., None] * d


def components(mask):
    """4-connected components -> list of (size, ys, xs), largest first."""
    lab = np.zeros(mask.shape, np.int32)
    comps = []
    H, W = mask.shape
    ys0, xs0 = np.nonzero(mask)
    n = 0
    for y0, x0 in zip(ys0, xs0):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
        pts = np.array(pts)
        comps.append((len(pts), pts[:, 0], pts[:, 1]))
    comps.sort(key=lambda c: -c[0])
    return comps


def object_pixels(rgb, name):
    """Pixels (vs, us) in demo orientation for object 'choc' | 'cream' | 'plate'."""
    m = masks(rgb)[name]
    vv, uu = np.mgrid[0:256, 0:256]
    reg = (vv > 118) & (vv < 215) & (uu > 30) & (uu < 226)
    m = m & reg
    # restrict by approximate world position (ray/plane) to the expected side of the table
    P = ray_plane_many(uu.astype(float), vv.astype(float), PLANE_Z[name])
    (x0, x1), (y0, y1) = XY_BOUNDS[name]
    m = m & (P[..., 0] > x0 - 0.04) & (P[..., 0] < x1 + 0.04) & (P[..., 1] > y0 - 0.04) & (P[..., 1] < y1 + 0.04)
    if not m.any():
        return None
    comps = components(m)
    # keep the largest component plus any component close to it (box faces can split)
    big = comps[0]
    cy, cx = np.median(big[1]), np.median(big[2])
    ys = [big[1]]
    xs = [big[2]]
    for c in comps[1:]:
        if c[0] >= 3 and abs(np.median(c[1]) - cy) < 12 and abs(np.median(c[2]) - cx) < 12:
            ys.append(c[1])
            xs.append(c[2])
    ys = np.concatenate(ys)
    xs = np.concatenate(xs)
    return ys, xs


def parse_points(result, n):
    """Extract world points from an arena_pixel_to_position reply (any list of point records)."""
    metas = op.text_json(result)
    exact = r"^(world|world_position|world_point|world_xyz|world_m|position|position_m|point|xyz|point_world)$"
    best = []
    for m in metas:
        for path, v in op.walk(m):
            if not (isinstance(v, list) and v):
                continue
            if all(isinstance(x, dict) for x in v):
                cand = []
                for d in v:
                    bad = any(k in d and d[k] is False for k in ("valid", "ok"))
                    p = op.find_key([d], exact, lambda x: op.is_num_list(x, 3))
                    if p is None:
                        p = op.find_key([d], r"world", lambda x: op.is_num_list(x, 3))
                    if p is not None and not bad:
                        cand.append(np.array(p, float))
                if len(cand) > len(best):
                    best = cand
            elif all(op.is_num_list(x, 3) for x in v) and len(v) > len(best) and len(v) <= n:
                best = [np.array(x, float) for x in v]
    return best


class Perceiver:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.tool_ok = None  # unknown yet

    def locate(self, obs_result, name, key):
        """Return (target_xy, info) for name in {'choc','cream','plate'}; key selects offsets."""
        info = {"name": name}
        imgs = op.images(obs_result)
        rgb, tf, score, idx = identify(imgs)
        info.update(tf=tf, score=round(score, 3) if score is not None else None, nimg=len(imgs))
        if rgb is None:
            info["fail"] = "no agentview"
            return None, info
        px = object_pixels(rgb, name)
        if px is None:
            info["fail"] = "no pixels"
            return None, info
        ys, xs = px
        info["npix"] = int(len(ys))
        # B: ray-plane from median pixel
        B = ray_plane(float(np.median(xs)), float(np.median(ys)), PLANE_Z[name])
        tB = np.array(B[:2]) + np.array(OFFS[key]["B"])
        info["B"] = [round(float(x), 4) for x in B]
        # A: depth via tool
        tA = None
        if self.tool_ok is not False:
            try:
                metas = op.text_json(obs_result)
                sid = op.parse_step_id(metas)
                sel_idx = np.linspace(0, len(ys) - 1, min(32, len(ys))).astype(int)
                sels = []
                for i in sel_idx:
                    u, v = to_live_uv(int(xs[i]), int(ys[i]), tf)
                    sels.append({"camera": "agentview", "u": float(u), "v": float(v)})
                args = {"selections": sels, "depth_window_radius": 0}
                if sid is not None:
                    args["observation_step_id"] = sid
                res = self.ctx.call("arena_pixel_to_position", **args)
                pts = [p for p in parse_points(res, len(sels)) if np.all(np.isfinite(p))]
                if name != "plate":
                    pts = [p for p in pts if p[2] > 0.44]
                if len(pts) >= max(3, len(sels) // 4):
                    A = np.median(np.array(pts), 0)
                    info["A"] = [round(float(x), 4) for x in A]
                    zok = (0.40 < A[2] < 0.47) if name == "plate" else (0.44 < A[2] < 0.53)
                    if zok and np.linalg.norm(A[:2] - B[:2]) < 0.035:
                        tA = np.array(A[:2]) + np.array(OFFS[key]["A"])
                        self.tool_ok = True
                    else:
                        info["A_rejected"] = True
                else:
                    info["A_fail"] = "few points %d" % len(pts)
                    if self.tool_ok is None and len(pts) == 0:
                        info["raw"] = json.dumps(op.text_json(res))[:600]
            except Exception as ex:  # noqa
                info["A_err"] = str(ex)[:300]
        t = tA if tA is not None else tB
        (x0, x1), (y0, y1) = XY_BOUNDS[name]
        if not (x0 < t[0] < x1 and y0 < t[1] < y1):
            info["fail"] = "out of bounds %s" % t
            return None, info
        info["used"] = "A" if tA is not None else "B"
        return t, info
