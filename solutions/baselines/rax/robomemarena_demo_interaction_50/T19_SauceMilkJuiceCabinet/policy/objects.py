import numpy as np
from scipy import ndimage


def color_masks(rgb):
    rgb = rgb.astype(float)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1); mn = rgb.min(-1)
    return dict(
        yellow=(R > 120) & (G > 0.55 * R) & (B < 0.45 * R),
        orange=(R > 120) & (G > 0.3 * R) & (G <= 0.55 * R) & (B < 0.3 * R),
        red=(R > 90) & (G < 0.3 * R) & (B < 0.35 * R),
        white=(mn > 150),
        grey=(mx - mn < 30) & (mx > 50) & ~(mn > 150),
    )


def clusters(o, cam, zmin, zmax=0.95, min_px=15):
    P = o.points(cam)
    z = P[..., 2]
    m = (z > zmin) & (z < zmax)
    lab, n = ndimage.label(m)
    cm = color_masks(o.rgb[cam])
    out = []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < min_px:
            continue
        q = P[mm]
        vs, us = np.nonzero(mm)
        ztop = np.percentile(q[:, 2], 95)
        top = q[q[:, 2] > ztop - 0.012]
        d = dict(n=int(mm.sum()), uv=(float(us.mean()), float(vs.mean())), xyz=np.median(q, 0),
                 top_xy=np.median(top[:, :2], 0), ztop=float(ztop), ext=q.max(0) - q.min(0))
        for k, c in cm.items():
            d[k] = float((mm & c).sum()) / mm.sum()
        out.append(d)
    return out


def hue_feats(o, cam, mask):
    from PIL import Image
    hsv = np.array(Image.fromarray(o.rgb[cam]).convert('HSV')).astype(float)
    h = hsv[..., 0][mask] * 360 / 255
    s = hsv[..., 1][mask] / 255
    sat = s > 0.4
    n = max(1, mask.sum())
    return dict(
        yel=float((sat & (h >= 38) & (h <= 75)).sum()) / n,
        org=float((sat & (h >= 15) & (h < 38)).sum()) / n,
        red=float((sat & ((h < 15) | (h > 340))).sum()) / n,
        grn=float((sat & (h > 75) & (h < 170)).sum()) / n,
        unsat=float((s < 0.25).sum()) / n,
    )


def _cluster_dict(o, cam, P, mm):
    q = P[mm]
    ztop = float(np.percentile(q[:, 2], 95))
    top = q[q[:, 2] > ztop - 0.012]
    d = dict(n=int(mm.sum()), xy=np.median(top[:, :2], 0), ztop=ztop, pts=q[:, :2], top_pts=top[:, :2],
             ext=q.max(0) - q.min(0), mask=mm)
    d.update(hue_feats(o, cam, mm))
    return d


def _xy_extent(c):
    lo, hi = np.percentile(c["pts"], 5, 0), np.percentile(c["pts"], 95, 0)
    return float(np.max(hi - lo))


def _split2(o, cam, P, c):
    """Split a merged cluster in two with 2-means on xy (init along principal axis)."""
    mm = c["mask"]
    vs, us = np.nonzero(mm)
    xy = P[vs, us, :2]
    mu = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - mu).T))
    ax = V[:, np.argmax(w)]
    proj = (xy - mu) @ ax
    cent = np.array([mu + ax * np.percentile(proj, 20), mu + ax * np.percentile(proj, 80)])
    for _ in range(15):
        dist = np.linalg.norm(xy[:, None, :] - cent[None], axis=2)
        lab = dist.argmin(1)
        new = np.array([xy[lab == k].mean(0) if np.any(lab == k) else cent[k] for k in range(2)])
        if np.allclose(new, cent, atol=1e-5):
            break
        cent = new
    out = []
    for k in range(2):
        m2 = np.zeros_like(mm)
        m2[vs[lab == k], us[lab == k]] = True
        if m2.sum() >= 20:
            out.append(_cluster_dict(o, cam, P, m2))
    return out


def segment(o, cam, cab_box, top_z, zmax=None, min_px=40, expected=None):
    """Clusters of points above the cabinet top inside cab_box=(xmin,xmax,ymin,ymax).

    If expected is given and fewer clusters are found, oversized clusters are split."""
    if zmax is None:
        zmax = top_z + 0.14
    P = o.points(cam)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    with np.errstate(invalid='ignore'):
        m = (z > top_z + 0.012) & (z < zmax) & (x > cab_box[0]) & (x < cab_box[1]) & (y > cab_box[2]) & (y < cab_box[3])
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < min_px:
            continue
        out.append(_cluster_dict(o, cam, P, mm))
    if expected:
        for _ in range(3):
            if len(out) >= expected:
                break
            big = [c for c in out if _xy_extent(c) > 0.085]
            if not big:
                break
            c = max(big, key=_xy_extent)
            parts = _split2(o, cam, P, c)
            if len(parts) == 2:
                out.remove(c)
                out.extend(parts)
            else:
                break
    return out


LABELS = ("sauce", "milk", "juice")


def label_scores(c):
    return dict(
        juice=2.0 * c["yel"] + 0.5 * c["org"] - 0.5 * c["unsat"],
        milk=1.5 * c["red"] - 2.0 * c["yel"] - 0.3 * c["unsat"],
        sauce=1.5 * c["unsat"] + 0.5 * c["grn"] - 0.5 * c["yel"] + 3.0 * max(0.0, c["ztop"] - c.get("_zmed", c["ztop"])),
    )


def assign(clist, labels=LABELS):
    """Best one-to-one assignment of labels to clusters. Returns {label: cluster}."""
    import itertools
    if not clist or not labels:
        return {}
    zmed = float(np.median([c["ztop"] for c in clist]))
    for c in clist:
        c["_zmed"] = zmed
        c["scores"] = label_scores(c)
    best, bestv = {}, -1e9
    k = min(len(labels), len(clist))
    for labs in itertools.permutations(labels, k):
        for idx in itertools.permutations(range(len(clist)), k):
            v = sum(clist[i]["scores"][l] for l, i in zip(labs, idx))
            if v > bestv:
                bestv, best = v, {l: clist[i] for l, i in zip(labs, idx)}
    return best


def box_yaw(top_pts):
    """Dominant edge orientation (mod 90 deg) of a box's top points via min-area rectangle search."""
    best, by = 1e9, 0.0
    c = top_pts - top_pts.mean(0)
    for a in np.radians(np.arange(0, 90, 3)):
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        q = c @ R.T
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if area < best:
            best, by = area, a
    return by  # in [0, pi/2)


def choose_yaw(target, others, candidates, finger_off=0.05):
    """Pick yaw whose finger positions keep the most clearance from other objects' points."""
    best, by = -1, candidates[0]
    for yw in candidates:
        cdir = np.array([-np.sin(yw), np.cos(yw)])
        f1, f2 = target + finger_off * cdir, target - finger_off * cdir
        cl = 1.0
        for pts in others:
            if len(pts):
                cl = min(cl, np.min(np.linalg.norm(pts - f1, axis=1)), np.min(np.linalg.norm(pts - f2, axis=1)))
        # prefer small |yaw|
        score = min(cl, 0.04) - 0.002 * abs(yw)
        if score > best:
            best, by = score, yw
    return by, best
