"""Color-blob perception for rearrange_blocks on the head camera image.

rgb: HxWx3 uint8 numpy array. backproject(list[(u,v)]) -> list of xyz or None.
"""
import numpy as np

TABLE_Z = 0.741
SLOT_DX = 0.12


def masks(rgb):
    r = rgb[..., 0].astype(int); g = rgb[..., 1].astype(int); b = rgb[..., 2].astype(int)
    red = (r > 110) & (r - g > 60) & (r - b > 60)
    blue = (b > 120) & (b - r > 70) & (g > 60)
    return red, blue


def label(mask):
    """4-connected component labelling without scipy (pure numpy BFS)."""
    H, W = mask.shape
    lab = np.zeros((H, W), dtype=np.int32)
    n = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
    return lab, n


def blobs(mask, min_px=12):
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        vs, us = np.nonzero(lab == i)
        if len(us) >= min_px:
            out.append((us, vs))
    return out


def sample_pixels(us, vs, k):
    idx = np.linspace(0, len(us) - 1, min(k, len(us))).astype(int)
    return [(int(us[i]), int(vs[i])) for i in idx]


def detect(rgb, backproject, log=print):
    red, blue = masks(rgb)
    reds = blobs(red); blues = blobs(blue)
    log(f"perception: {len(reds)} red blobs {[len(b[0]) for b in reds]}, {len(blues)} blue blobs {[len(b[0]) for b in blues]}")
    objs = []
    for kind, bl in (("red", reds), ("blue", blues)):
        for us, vs in bl:
            px = sample_pixels(us, vs, 40)
            pts = backproject(px)
            P = np.array([p for p in pts if p is not None and np.all(np.isfinite(p))], dtype=float)
            if len(P) < 3:
                continue
            # discard outliers (depth bleeding onto table/background)
            P = P[(P[:, 2] > TABLE_Z - 0.03) & (P[:, 2] < TABLE_Z + 0.12)]
            if len(P) < 3:
                continue
            zmax = np.percentile(P[:, 2], 90)
            top = P[P[:, 2] > zmax - 0.008]
            o = dict(kind=kind, npx=len(us), uv=(float(us.mean()), float(vs.mean())),
                     zmax=float(zmax),
                     top_xy=top[:, :2].mean(0),
                     bbox_xy=(P[:, :2].min(0) + P[:, :2].max(0)) / 2,
                     mean_xy=P[:, :2].mean(0))
            objs.append(o)
    return objs


def interpret(objs, log=print):
    """Return dict with center_block, mat_block, empty_mat, button (xy arrays) and flags."""
    reds = [o for o in objs if o["kind"] == "red" and o["zmax"] > TABLE_Z + 0.015]
    blues = [o for o in objs if o["kind"] == "blue"]
    # button lies left of the mats (demo x in [-0.25,-0.15]); blocks at x >= 0
    res = {}
    btn = [o for o in reds if o["top_xy"][0] < -0.07]
    blk = [o for o in reds if o["top_xy"][0] >= -0.07]
    if not btn and len(reds) >= 3:
        reds.sort(key=lambda o: o["top_xy"][0])
        btn, blk = reds[:1], reds[1:]
    res["button"] = max(btn, key=lambda o: o["npx"])["top_xy"] if btn else None
    blocks = sorted(blk, key=lambda o: -o["npx"])[:2]
    blocks.sort(key=lambda o: o["top_xy"][0])
    mats = sorted(blues, key=lambda o: -o["npx"])[:2]
    mats.sort(key=lambda o: o["bbox_xy"][0])
    res["mats"] = [m["bbox_xy"] for m in mats]
    res["blocks"] = [b["top_xy"] for b in blocks]

    def near_mat(b):
        if not mats:
            return 1.0
        return min(np.linalg.norm(b["top_xy"] - m["mean_xy"]) for m in mats)
    if len(blocks) == 2:
        d = [near_mat(b) for b in blocks]
        ci = int(np.argmax(d))
        center, matb = blocks[ci], blocks[1 - ci]
        # sanity: center block lies between the mats in x; prefer middle one by x when ambiguous
        if len(mats) == 2:
            mid = sorted([blocks[0], blocks[1]] , key=lambda o: abs(o["top_xy"][0] - (mats[0]["bbox_xy"][0] + mats[1]["bbox_xy"][0]) / 2))
            if abs(d[0] - d[1]) < 0.03:
                center, matb = mid[0], mid[1]
        res["center_block"] = center["top_xy"]; res["mat_block"] = matb["top_xy"]
        res["center_z"] = center["zmax"]; res["mat_block_z"] = matb["zmax"]
        if len(mats) == 2:
            dm = [np.linalg.norm(matb["top_xy"] - m["bbox_xy"]) for m in mats]
            occ = int(np.argmin(dm))
            res["empty_mat"] = mats[1 - occ]["bbox_xy"]
            res["occupied_mat"] = mats[occ]["bbox_xy"]
        else:
            # mirror the occupied mat about the center block
            res["empty_mat"] = 2 * center["top_xy"] - matb["top_xy"]
            res["empty_mat_from_mirror"] = True
    log("interpret: " + ", ".join(f"{k}={np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v}" for k, v in res.items()))
    return res
