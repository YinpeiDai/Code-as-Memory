"""Depth-based scene parsing: cubes (coloured, top z~0.04), button (grey cap), highlight disks (white on table)."""
import numpy as np
from scipy import ndimage as ndi
from perception import rgb_to_hsv, square_yaw
from robot import obs_pw

CUBE_TOP = 0.04


def segment(im, pw, zlo=0.02, zhi=0.075, min_px=8, xy_lim=(-0.45, 0.30, -0.45, 0.45)):
    im = im[..., :3]
    h, s, v = rgb_to_hsv(im)
    z = pw[..., 2]
    zz = np.nan_to_num(z, nan=-1.0)
    obj = (zz > zlo) & (zz < zhi)
    lab, n = ndi.label(obj)
    white = (s < 40) & (v > 215) & (zz < 0.012) & (zz > -0.01)
    cubes, buttons = [], []
    for i in range(1, n + 1):
        m = lab == i
        a = int(m.sum())
        if a < min_px:
            continue
        ys, xs = np.nonzero(m)
        pts = pw[m]
        xy = np.median(pts[:, :2], 0)
        if not (xy_lim[0] < xy[0] < xy_lim[1] and xy_lim[2] < xy[1] < xy_lim[3]):
            continue
        sat = float(np.median(s[m]))
        d = {"u": float(xs.mean()), "v": float(ys.mean()), "area": a, "sat": sat,
             "hue": float(np.median(h[m])), "xy": xy, "ztop": float(np.percentile(pts[:, 2], 95)),
             "pix": (ys, xs)}
        if sat > 45:
            cubes.extend(split_blob(d, pw))
        else:
            buttons.append(d)
    return cubes, buttons, white


def split_blob(d, pw, max_ext=0.062):
    """Split a blob of touching cubes using top-face points (k-means on xy)."""
    ys, xs = d["pix"]
    pts = pw[ys, xs]
    ok = np.isfinite(pts).all(1)
    top = ok & (pts[:, 2] > 0.033)
    if top.sum() < 10:
        return [d]
    txy = pts[top, :2]
    ext = np.ptp(txy, 0)
    diag = np.linalg.norm(ext)
    if diag < max_ext * 1.414 and max(ext) < max_ext:
        return [d]
    best = None
    for k in (2, 3):
        # farthest-point init then lloyd
        cen = [txy[0]]
        for _ in range(k - 1):
            dd = np.min([np.linalg.norm(txy - c, axis=1) for c in cen], 0)
            cen.append(txy[int(np.argmax(dd))])
        cen = np.array(cen)
        for _ in range(15):
            lab = np.argmin(np.linalg.norm(txy[:, None] - cen[None], axis=-1), 1)
            cen = np.array([txy[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
        sizes = [np.ptp(txy[lab == j], 0).max() if (lab == j).sum() > 3 else 0 for j in range(k)]
        if max(sizes) < max_ext or k == 3:
            best = (k, cen, lab)
            break
    k, cen, lab = best
    out = []
    tys, txs = ys[top], xs[top]
    for j in range(k):
        m = lab == j
        if m.sum() < 5:
            continue
        e = dict(d)
        e["xy"] = cen[j]
        e["pix"] = (tys[m], txs[m])
        e["u"] = float(txs[m].mean()); e["v"] = float(tys[m].mean())
        e["area"] = int(m.sum()); e["split"] = k
        out.append(e)
    return out or [d]


def highlight_score(xy, white, pw, r_in=0.028, r_out=0.045):
    d = np.linalg.norm(np.nan_to_num(pw[..., :2], nan=9.0) - np.asarray(xy), axis=-1)
    ann = (d > r_in) & (d < r_out) & (np.nan_to_num(pw[..., 2], nan=1.0) < 0.012)
    if ann.sum() < 5:
        return None
    return float(white[ann].mean())


def parse_scene(ob, cam="wrist"):
    pw = obs_pw(ob, cam)
    if pw is None or cam not in ob.rgb:
        return [], [], None
    cubes, buttons, white = segment(ob.rgb[cam], pw)
    for c in cubes:
        c["hl"] = highlight_score(c["xy"], white, pw)
    return cubes, buttons, pw


def cube_top(pw, pix):
    """xy centre and yaw from top-face points of a cube blob."""
    ys, xs = pix
    pts = pw[ys, xs]
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 5:
        return None
    zmax = np.percentile(pts[:, 2], 95)
    top = pts[pts[:, 2] > zmax - 0.006]
    if len(top) < 8:
        return {"xy": np.median(pts[:, :2], 0), "yaw": None, "ztop": float(zmax), "n": len(top)}
    yaw = square_yaw(top[:, :2])
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    p = top[:, :2] @ R.T
    cen = (p.min(0) + p.max(0)) / 2
    ext = p.max(0) - p.min(0)
    return {"xy": cen @ R, "yaw": yaw, "ztop": float(zmax), "n": int(len(top)), "ext": ext}


def button_xy(b, pw):
    ys, xs = b["pix"]
    pts = pw[ys, xs]
    pts = pts[np.isfinite(pts).all(1)]
    top = pts[pts[:, 2] > np.percentile(pts[:, 2], 60)]
    return (top[:, :2].min(0) + top[:, :2].max(0)) / 2, float(np.percentile(pts[:, 2], 95))
