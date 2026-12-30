"""Front-camera tracking of the two (possibly moving) flat target disks.

Targets are flat white ring disks (z ~ 0.009); the most recently visited one shows red rings.
Medium/hard layouts move a target (hops of several cm) while the cube approaches, so the
controller re-detects them every few steps.  Pure numpy; the 3-D back-projection function is
injected (MCP pixel_to_position, local depth, or None for the plane-only fallback).
"""
import math

import numpy as np

from perception import white_mask, color_mask, label
from mcpio import front_ray_plane, project_front

TABLE_X = (-0.45, 0.30)
TABLE_Y = 0.42
DISK_Z = 0.008


def _sel_pixels(ys, xs, k):
    """k representative pixels of a component: nearest to centroid first, then spread."""
    cx, cy = xs.mean(), ys.mean()
    order = np.argsort((xs - cx) ** 2 + (ys - cy) ** 2)
    qs = [0.0] + list(np.linspace(0.4, 0.95, max(k - 1, 0)))
    idx = [order[int(q * (len(order) - 1))] for q in qs[:k]]
    return [(float(xs[i]), float(ys[i])) for i in idx]


def track_mask(rgb):
    """White/grey disk pixels, tolerant to coloured light: bright in all channels."""
    a = rgb.astype(np.int32)
    mx, mn = a.max(-1), a.min(-1)
    return white_mask(rgb) | ((mn > 100) & (mx - mn < 0.5 * mx))


def flat_white_candidates(front, bp=None, tcp=None, max_comps=10, per=3):
    """Return list of dicts {xy, n, bbox, px} of flat white blobs on the table."""
    wm = track_mask(front)
    comps = [c for c in label(wm) if 6 <= len(c[0]) <= 1500]
    info = []
    for ys, xs in comps:
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        if (x1 - x0) > 60 or (y1 - y0) > 45:
            continue
        step = max(1, len(ys) // 60)
        P = front_ray_plane(list(zip(xs[::step].astype(float), ys[::step].astype(float))), DISK_Z)
        xy = np.nanmean(P[:, :2], 0)
        if not np.all(np.isfinite(xy)):
            continue
        if not (TABLE_X[0] < xy[0] < TABLE_X[1]) or abs(xy[1]) > TABLE_Y:
            continue
        info.append({"xy": xy, "n": int(len(ys)), "bbox": (int(x0), int(y0), int(x1), int(y1)),
                     "px": (float(xs.mean()), float(ys.mean())), "ys": ys, "xs": xs, "z": None})
        if len(info) >= max_comps:
            break
    if not info:
        return []
    zs_known = False
    if bp is not None:
        pix, owner = [], []
        for k, c in enumerate(info):
            for p in _sel_pixels(c["ys"], c["xs"], per):
                pix.append(p)
                owner.append(k)
        try:
            P = bp(pix)
        except Exception:
            P = None
        if P is not None and len(P) == len(pix):
            zs_known = True
            owner = np.array(owner)
            for k, c in enumerate(info):
                z = P[owner == k, 2]
                z = z[np.isfinite(z)]
                c["z"] = float(np.median(z)) if len(z) else None
                c["zmax"] = float(z.max()) if len(z) else None
    out = []
    for c in info:
        if zs_known:
            if c["z"] is None:
                continue
            if not (-0.012 < c["z"] < 0.022) or c["zmax"] > 0.03:
                continue
        elif tcp is not None:
            # plane-only fallback: drop blobs in the image column above the projected tool (arm body)
            uv = project_front(np.array([tcp[0], tcp[1], max(tcp[2], 0.02)]))[0]
            if abs(c["px"][0] - uv[0]) < 28 and c["px"][1] < uv[1] + 6:
                continue
        out.append(c)
    # merge ring fragments of the same disk
    merged = []
    for c in sorted(out, key=lambda c: -c["n"]):
        for m in merged:
            if np.linalg.norm(m["xy"] - c["xy"]) < 0.03:
                w = m["n"] + c["n"]
                m["xy"] = (m["xy"] * m["n"] + c["xy"] * c["n"]) / w
                m["n"] = w
                b, cb = m["bbox"], c["bbox"]
                m["bbox"] = (min(b[0], cb[0]), min(b[1], cb[1]), max(b[2], cb[2]), max(b[3], cb[3]))
                break
        else:
            merged.append({"xy": c["xy"].copy(), "n": c["n"], "bbox": c["bbox"], "px": c["px"], "z": c["z"]})
    return merged


def cube_box_mask(shape, tcp, half=0.026, pad=2):
    """Boolean image mask of the projected held-cube box around the TCP (front camera)."""
    m = np.zeros(shape[:2], bool)
    if tcp is None:
        return m
    c = np.asarray(tcp, float)[:3]
    pts = np.array([[c[0] + sx * half, c[1] + sy * half, c[2] + sz * half]
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    uv = project_front(pts)
    if not np.all(np.isfinite(uv)):
        return m
    u0, v0 = np.floor(uv.min(0)).astype(int) - pad
    u1, v1 = np.ceil(uv.max(0)).astype(int) + pad
    H, W = shape[:2]
    m[max(0, v0):min(H, v1 + 1), max(0, u0):min(W, u1 + 1)] = True
    return m


def red_fraction(front, bbox, pad=3, tcp=None):
    x0, y0, x1, y1 = bbox
    ya, yb, xa, xb = max(0, y0 - pad), y1 + pad + 1, max(0, x0 - pad), x1 + pad + 1
    reg = front[ya:yb, xa:xb]
    if reg.size == 0:
        return 0.0
    red = color_mask(reg, "red")
    if tcp is not None:
        ex = cube_box_mask(front.shape, tcp)[ya:yb, xa:xb]
        keep = ~ex
        if keep.sum() < 0.25 * keep.size:
            return 0.0  # target mostly hidden behind the held cube: no evidence
        return float(red[keep].mean())
    return float(red.mean())


def surround_red(front, bbox, inner=6, outer=14, tcp=None):
    """Red fraction in a frame around the target box (light patches redden the wood too)."""
    x0, y0, x1, y1 = bbox
    H, W = front.shape[:2]
    m = np.zeros((H, W), bool)
    m[max(0, y0 - outer):min(H, y1 + outer + 1), max(0, x0 - outer):min(W, x1 + outer + 1)] = True
    m[max(0, y0 - inner):min(H, y1 + inner + 1), max(0, x0 - inner):min(W, x1 + inner + 1)] = False
    if tcp is not None:
        m &= ~cube_box_mask(front.shape, tcp, pad=4)
    if m.sum() < 20:
        return 0.0
    return float(color_mask(front, "red")[m].mean())


class TargetTracker:
    def __init__(self, right, left, button_xy=None, log=print):
        self.xy = {"right": np.array(right["xyz"][:2], float), "left": np.array(left["xyz"][:2], float)}
        self.bbox = {"right": right.get("bbox"), "left": left.get("bbox")}
        self.seen = {"right": 0, "left": 0}
        self.button = None if button_xy is None else np.array(button_xy[:2], float)
        self.log = log
        self.gate = 0.15

    def update(self, front, bp=None, tcp=None):
        cands = flat_white_candidates(front, bp, tcp)
        if self.button is not None:
            keep = []
            for c in cands:
                db = np.linalg.norm(c["xy"] - self.button)
                dt = min(np.linalg.norm(c["xy"] - self.xy[k]) for k in self.xy)
                if db < 0.035 and db < dt:
                    continue
                keep.append(c)
            cands = keep
        names = ["right", "left"]
        best = None
        n = len(cands)
        opts = list(range(n)) + [None]
        for i in opts:
            for j in opts:
                if i is not None and i == j:
                    continue
                cost = 0.0
                ok = True
                for name, k in zip(names, (i, j)):
                    if k is None:
                        cost += self.gate
                    else:
                        d = float(np.linalg.norm(cands[k]["xy"] - self.xy[name]))
                        if d > self.gate:
                            ok = False
                        cost += d
                if ok and (best is None or cost < best[0]):
                    best = (cost, i, j)
        res = {}
        if best is not None:
            for name, k in zip(names, best[1:]):
                if k is not None:
                    self.xy[name] = cands[k]["xy"].copy()
                    self.bbox[name] = cands[k]["bbox"]
                    self.seen[name] += 1
                    res[name] = True
                else:
                    res[name] = False
        return res, cands

    def red(self, front, name, tcp=None):
        b = self.bbox.get(name)
        if b is None:
            return 0.0
        return red_fraction(front, b, tcp=tcp)

    def sred(self, front, name, tcp=None):
        b = self.bbox.get(name)
        if b is None:
            return 0.0
        return surround_red(front, b, tcp=tcp)
