"""RGB-only bottle localisation fallback for the start-pose wrist image.

The wrist camera at the fixed start pose sees the same table view in every episode; the
bottle cap is a dark blob. Its centroid maps linearly to the demo grasp/estimate frame.
"""
import base64
import io
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = (60, 200, 75, 210)  # v0, v1, u0, u1 search window in 256x256 wrist image
DARK = 300               # r+g+b below this counts as cap


def cap_centroid(rgb):
    rgb = np.asarray(rgb).astype(int)
    v0, v1, u0, u1 = WIN
    sub = rgb[v0:v1, u0:u1, :3]
    m = sub.sum(2) < DARK
    if m.sum() < 30:
        return None, int(m.sum())
    vs, us = np.nonzero(m)
    # keep the largest compact cluster: points within 25 px of the median
    uc, vc = np.median(us), np.median(vs)
    k = (np.abs(us - uc) < 25) & (np.abs(vs - vc) < 25)
    if k.sum() < 30:
        return None, int(k.sum())
    return np.array([us[k].mean() + u0, vs[k].mean() + v0]), int(k.sum())


def small_gray(rgb):
    a = np.asarray(rgb).astype(float)[..., :3].mean(-1)
    h, w = a.shape
    return a[: h - h % 4, : w - w % 4].reshape(h // 4, 4, w // 4, 4).mean((1, 3))


def decode_images(reply):
    """List of HxWx3 uint8 arrays from image content blocks (PNG/JPEG via PIL)."""
    out = []
    try:
        from PIL import Image
    except Exception:
        return out
    for b in reply.get("content", []) or []:
        if isinstance(b, dict) and b.get("type") == "image" and b.get("data"):
            try:
                im = Image.open(io.BytesIO(base64.b64decode(b["data"])))
                if im.mode not in ("RGB", "RGBA"):
                    continue
                arr = np.asarray(im.convert("RGB"))
                if arr.shape[0] == 256 and arr.shape[1] == 256:
                    out.append(arr)
            except Exception:
                pass
    return out


ORIENT = {
    "id": lambda a: a,
    "flipud": lambda a: a[::-1],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
}


def estimate_from_reply(reply, log=print):
    """Returns xy in the wrist-estimate frame or None."""
    d = np.load(os.path.join(HERE, "rgbref.npz"))
    ref = d["ref"]
    A = d["A"]  # (3,2): [u, v, 1] @ A -> est xy
    best = None
    for i, im in enumerate(decode_images(reply)):
        for name, fn in ORIENT.items():
            a = np.ascontiguousarray(fn(im))
            mad = float(np.abs(small_gray(a) - ref).mean())
            if best is None or mad < best[0]:
                best = (mad, i, name, a)
    if best is None:
        log("rgb fallback: no decodable 256x256 images")
        return None
    mad, i, name, a = best
    log(f"rgb fallback: image {i} orientation {name} mad {mad:.1f}")
    if mad > 10:
        return None
    c, n = cap_centroid(a)
    if c is None:
        log(f"rgb fallback: no cap blob ({n} px)")
        return None
    xy = np.array([c[0], c[1], 1.0]) @ A
    log(f"rgb fallback: cap centroid {np.round(c, 1)} ({n} px) -> {np.round(xy, 4)}")
    return xy
