"""Point-cloud perception via plus_pixel_to_position."""
import math
import numpy as np

from geom import fit_plane, min_area_rect, voxel_clusters, dlt_fit, project, unit
from ipio import log


def grid_pixels(u0, u1, v0, v1, step, W=256, H=256):
    u0, v0 = max(0, int(u0)), max(0, int(v0))
    u1, v1 = min(W - 1, int(u1)), min(H - 1, int(v1))
    us = list(range(u0, u1 + 1, step))
    vs = list(range(v0, v1 + 1, step))
    return [(u, v) for v in vs for u in us]


def sample(robot, camera, pix, obs):
    pts = robot.pix2pos(camera, pix, step_id=obs.get("step_id"))
    uv, P = [], []
    for (u, v), p in zip(pix, pts):
        if p is not None:
            uv.append((u, v))
            P.append(p)
    return np.array(uv, float).reshape(-1, 2), np.array(P, float).reshape(-1, 3)


def sample_all(robot, camera, pix, obs):
    pts = robot.pix2pos(camera, pix, step_id=obs.get("step_id"))
    return list(pix), pts


def table_height(P, ref_xy, radius=0.9):
    if len(P) == 0:
        return 0.0
    d = np.linalg.norm(P[:, :2] - ref_xy[None], axis=1)
    Q = P[d < radius]
    if len(Q) < 50:
        Q = P
    z = Q[:, 2]
    bins = np.arange(np.percentile(z, 1) - 0.01, np.percentile(z, 99) + 0.01, 0.002)
    if len(bins) < 3:
        return float(np.median(z))
    h, e = np.histogram(z, bins)
    i = int(np.argmax(h))
    zc = 0.5 * (e[i] + e[i + 1])
    near = z[np.abs(z - zc) < 0.004]
    return float(np.median(near)) if len(near) else float(zc)


def cluster_features(P, idx, table):
    Q = P[idx]
    zmin, zmax = Q[:, 2].min(), Q[:, 2].max()
    top = Q[Q[:, 2] > zmax - 0.006]
    f = {"idx": idx, "n": len(idx), "zmin": zmin, "zmax": zmax, "height": zmax - table,
         "touch": zmin < table + 0.025}
    if len(top) >= 3:
        c = top[:, :2].mean(0)
        X = top[:, :2] - c
        w, V = np.linalg.eigh(X.T @ X / max(1, len(X)))
        ax = V[:, 1]
        t = X @ ax
        s = X @ np.array([-ax[1], ax[0]])
        f["top_len"] = float(np.percentile(t, 99) - np.percentile(t, 1))
        f["top_wid"] = float(np.percentile(s, 99) - np.percentile(s, 1))
    else:
        f["top_len"] = f["top_wid"] = 0.0
    allxy = Q[:, :2]
    f["xy_ext"] = float(np.linalg.norm(allxy.max(0) - allxy.min(0)))
    f["center"] = Q.mean(0)
    return f


def grid_clusters(uv, P, idx, step, thr=0.03):
    """Connected components over the sampled pixel grid (8-neighbours), joined if 3-D gap < thr."""
    key = {(int(uv[i, 0]), int(uv[i, 1])): i for i in idx}
    seen = set()
    out = []
    nbs = [(du, dv) for du in (-step, 0, step) for dv in (-step, 0, step) if (du, dv) != (0, 0)]
    for k0 in key:
        if k0 in seen:
            continue
        seen.add(k0)
        stack = [k0]
        comp = []
        while stack:
            q = stack.pop()
            i = key[q]
            comp.append(i)
            for du, dv in nbs:
                nb = (q[0] + du, q[1] + dv)
                j = key.get(nb)
                if j is None or nb in seen:
                    continue
                if np.linalg.norm(P[i] - P[j]) < thr:
                    seen.add(nb)
                    stack.append(nb)
        if len(comp) >= 4:
            out.append(np.array(comp))
    out.sort(key=len, reverse=True)
    return out


def sample_spacing(uv, P, table, step):
    """Median 3-D distance between horizontally adjacent grid samples on the table."""
    key = {(int(u), int(v)): i for i, (u, v) in enumerate(uv)}
    d = []
    for (u, v), i in key.items():
        j = key.get((u + step, v))
        if j is not None and abs(P[i, 2] - table) < 0.004 and abs(P[j, 2] - table) < 0.004:
            d.append(np.linalg.norm(P[i] - P[j]))
    return float(np.median(d)) if d else 0.012


def merge_clusters(P, cl, table, xy_gap=0.02, z_gap=0.02, flat_gap=0.05):
    """Union clusters that are close in xy and either both rest on the table or stack vertically."""
    cl = [c for c in cl if len(c) >= 2]
    info = []
    for c in cl:
        Q = P[c]
        info.append((Q, Q[:, 2].min(), Q[:, 2].max(), Q[:, 2].min() < table + 0.025))
    n = len(cl)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            Qi, zi0, zi1, ti = info[i]
            Qj, zj0, zj1, tj = info[j]
            lo = np.minimum(Qi[:, :2].min(0), Qj[:, :2].min(0))
            # quick bbox reject
            g = max(xy_gap, flat_gap)
            if np.any(Qi[:, :2].min(0) - g > Qj[:, :2].max(0)) or np.any(Qj[:, :2].min(0) - g > Qi[:, :2].max(0)):
                continue
            A = Qi[:: max(1, len(Qi) // 150), :2]
            B = Qj[:: max(1, len(Qj) // 150), :2]
            dmin = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min()
            stacked = (zi0 <= zj1 + z_gap) and (zj0 <= zi1 + z_gap)
            same_top = abs(zi1 - zj1) < 0.008 and zi1 > table + 0.08
            if dmin <= xy_gap and ((ti and tj) or stacked):
                parent[find(i)] = find(j)
            elif dmin <= flat_gap and same_top:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = [np.concatenate([cl[i] for i in g]) for g in groups.values()]
    out.sort(key=len, reverse=True)
    return out


def merge_peg_fragments(P, cl, table, gap=0.09):
    """Join low table-resting clusters that together still look like one thin bar (a peg split by occlusion)."""
    cl = list(cl)
    changed = True
    while changed:
        changed = False
        low = [i for i, c in enumerate(cl)
               if P[c][:, 2].min() < table + 0.025 and 0.012 < P[c][:, 2].max() - table < 0.075]
        best = None
        for a in range(len(low)):
            for b in range(a + 1, len(low)):
                i, j = low[a], low[b]
                Qi, Qj = P[cl[i]], P[cl[j]]
                if abs(Qi[:, 2].max() - Qj[:, 2].max()) > 0.012:
                    continue
                A = Qi[:: max(1, len(Qi) // 100), :2]
                B = Qj[:: max(1, len(Qj) // 100), :2]
                dmin = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min()
                if dmin > gap:
                    continue
                f = cluster_features(P, np.concatenate([cl[i], cl[j]]), table)
                if f["top_len"] <= 0.30 and f["top_wid"] <= 0.06 and f["top_len"] >= 2.5 * f["top_wid"]:
                    if best is None or dmin < best[0]:
                        best = (dmin, i, j)
        if best is not None:
            _, i, j = best
            cl[i] = np.concatenate([cl[i], cl[j]])
            del cl[j]
            changed = True
    cl.sort(key=len, reverse=True)
    return cl


def detect_objects(P, table, ref_xy, uv=None, step=None):
    d = np.linalg.norm(P[:, :2] - ref_xy[None], axis=1)
    m = (P[:, 2] > table + 0.007) & (P[:, 2] < table + 0.45) & (d < 1.0)
    idx_all = np.nonzero(m)[0]
    if len(idx_all) < 5:
        return None, None, []
    if uv is not None and step is not None:
        sp = sample_spacing(uv, P, table, step)
        thr = float(np.clip(2.5 * sp, 0.03, 0.08))
        cl = grid_clusters(uv, P, idx_all, step, thr=thr)
        cl = merge_clusters(P, cl, table, xy_gap=float(np.clip(2.2 * sp, 0.02, 0.06)),
                            flat_gap=float(np.clip(6.0 * sp, 0.06, 0.12)))
        cl = merge_peg_fragments(P, cl, table)
        log("cluster spacing=%.4f thr=%.3f" % (sp, thr))
        feats = [cluster_features(P, c, table) for c in cl]
    else:
        cl = voxel_clusters(P[idx_all], voxel=0.012, min_pts=4)
        feats = [cluster_features(P, idx_all[c], table) for c in cl]
    box = peg = None
    best_b = best_p = 1e9
    for f in feats:
        if not f["touch"]:
            continue
        h = f["height"]
        # box: cube-ish, height 0.1-0.32
        if 0.09 <= h <= 0.34 and f["top_len"] < 0.45:
            sc = abs(f["top_len"] - h) + abs(f["top_wid"] - h) * 0.5 - 0.0005 * min(f["n"], 400)
            if sc < best_b:
                best_b, box = sc, f
        if 0.015 <= h <= 0.075 and 0.05 <= f["top_len"] <= 0.36:
            sc = abs(f["top_len"] - 0.2) + abs(f["top_wid"] - h) * 2 - 0.0002 * min(f["n"], 400)
            if f["top_wid"] > 0.09:
                sc += 1.0
            if sc < best_p:
                best_p, peg = sc, f
    return box, peg, feats


def bbox_uv(uv, pad=4):
    return uv[:, 0].min() - pad, uv[:, 0].max() + pad, uv[:, 1].min() - pad, uv[:, 1].max() + pad


def peg_model(P, uv, table, rgb, instruction=None):
    """From dense peg points: centre, axis, half-length L, half-width r, head direction."""
    zmax = np.percentile(P[:, 2], 98)
    r = max(0.008, min(0.04, (zmax - table) / 2))
    top_m = P[:, 2] > zmax - 0.004
    T = P[top_m]
    Tuv = uv[top_m]
    c = T[:, :2].mean(0)
    X = T[:, :2] - c
    w, V = np.linalg.eigh(X.T @ X / len(X))
    ax = V[:, 1]
    t = X @ ax
    lo, hi = np.percentile(t, 0.5), np.percentile(t, 99.5)
    # half-length; add half a sample spacing
    L = (hi - lo) / 2 + 0.002
    center = c + ax * (lo + hi) / 2
    perp = np.array([-ax[1], ax[0]])
    s = X @ perp
    center = center + perp * (np.percentile(s, 2) + np.percentile(s, 98)) / 2
    # colors
    head_sign, why, cdiff = 1.0, "default", None
    try:
        if rgb is not None:
            tt = (T[:, :2] - center) @ ax
            cols = _colors(rgb, Tuv)
            a = cols[tt > 0.25 * L]
            b = cols[tt < -0.25 * L]
            if len(a) > 2 and len(b) > 2:
                ma, mb = a.mean(0), b.mean(0)
                choice = choose_end(ma, mb, instruction)
                head_sign = 1.0 if choice >= 0 else -1.0
                cdiff = float(np.linalg.norm(ma - mb))
                why = "colors +%s -%s" % (np.round(ma).astype(int).tolist(), np.round(mb).astype(int).tolist())
    except Exception as ex:
        why = "color error %r" % ex
    head_dir = ax * head_sign
    return {"center": np.array([center[0], center[1], table + r]), "axis": ax, "head_dir": head_dir,
            "L": float(L), "r": float(r), "why": why, "n_top": int(len(T)),
            "color_diff": cdiff}


def _colors(rgb, uv):
    u = np.clip(uv[:, 0].astype(int), 0, rgb.shape[1] - 1)
    v = np.clip(uv[:, 1].astype(int), 0, rgb.shape[0] - 1)
    return rgb[v, u].astype(float)


COLOR_WORDS = {
    "red": (220, 60, 50), "orange": (236, 115, 87), "white": (237, 246, 249), "blue": (40, 80, 220),
    "green": (40, 180, 60), "yellow": (240, 220, 60), "black": (20, 20, 20), "gray": (128, 128, 128),
    "grey": (128, 128, 128), "pink": (240, 140, 170), "purple": (140, 60, 180), "brown": (130, 80, 40),
}


def redness(c):
    return c[0] - 0.5 * (c[1] + c[2])


def choose_end(ma, mb, instruction):
    """Return +1 if end a is the head (to insert), -1 for end b."""
    if instruction:
        low = instruction.lower()
        # find colour words mentioned near "end"/"side"/"head"
        found = [w for w in COLOR_WORDS if w in low]
        if len(found) == 1:
            ref = np.array(COLOR_WORDS[found[0]], float)
            da, db = np.linalg.norm(ma - ref), np.linalg.norm(mb - ref)
            return 1 if da <= db else -1
    return 1 if redness(ma) >= redness(mb) else -1


def box_model(P, table, peg_center, cam_xy=None):
    zmax = np.percentile(P[:, 2], 99.5)
    H = zmax - table
    top = P[P[:, 2] > zmax - 0.006]
    # footprint from every box point above the peg's height: visible side faces lie on the footprint edges
    foot = P[(P[:, 2] > table + 0.07) & (P[:, 2] < zmax + 0.005)]
    if len(foot) < 20:
        foot = top
    c2, (s1, s2), t = min_area_rect(foot[:, :2])
    u1 = np.array([math.cos(t), math.sin(t)])
    u2 = np.array([-math.sin(t), math.cos(t)])
    # grow sizes by half sample spacing
    s1 += 0.003
    s2 += 0.003
    # the box is (nominally) a cube: a footprint side much shorter than H means its far part was hidden;
    # extend it to H keeping the edge nearer the camera (or the peg) fixed
    fixed = []
    ref = np.asarray(cam_xy if cam_xy is not None else peg_center[:2], float)[:2]
    for k, u in enumerate((u1, u2)):
        sz = (s1, s2)[k]
        if sz < H - 0.02 and H < 0.32:
            sg = 1.0 if u @ (ref - c2) >= 0 else -1.0
            near_edge = c2 + u * sg * sz / 2
            c2 = near_edge - u * sg * H / 2
            fixed.append((k, round(float(sz), 4)))
            if k == 0:
                s1 = H
            else:
                s2 = H
    d = unit(peg_center[:2] - c2)
    cands = []
    for u, sz in ((u1, s1), (u2, s2)):
        sg = 1.0 if u @ d >= 0 else -1.0
        o = u * sg  # outward normal toward peg side
        cands.append({"o": o, "half": sz / 2, "align": abs(u @ d)})
    cands.sort(key=lambda x: -x["align"])
    # also the opposite faces as later candidates
    more = [{"o": -c["o"], "half": c["half"], "align": -c["align"]} for c in cands]
    return {"center": np.array([c2[0], c2[1], table + H / 2]), "H": float(H), "sizes": (s1, s2),
            "u1": u1, "u2": u2, "faces": cands + more, "n_top": int(len(top)), "fixed": fixed}


def face_frame(box, face):
    o = np.r_[face["o"], 0.0]
    n = -o  # into box
    lat = np.cross(np.array([0, 0, 1.0]), n)  # horizontal lateral
    fc = box["center"] + o * face["half"]
    return fc, n, lat


def hole_from_points(pix, pts, fc, n, lat, H, table, step, expect_half=None, plane_tol=0.003):
    """Find a square hole on the face plane.

    P/uv: sampled points (valid) with pixel coords on a regular grid of spacing `step`.
    Returns dict(center, normal, half_w, half_h, n_face, quality) or None.
    """
    valid = [i for i, p in enumerate(pts) if p is not None]
    if len(valid) < 30:
        return None
    P = np.array([pts[i] for i in valid], float)
    uv = np.array([pix[i] for i in valid], float)
    invalid_pix = [tuple(int(x) for x in pix[i]) for i, p in enumerate(pts) if p is None]
    dn = (P - fc) @ n  # signed distance into box
    # plane fit with points near expected face
    near = np.abs(dn) < 0.03
    lw = (P - fc) @ lat
    zz = P[:, 2] - fc[2]
    inface = near & (np.abs(lw) < 0.2) & (P[:, 2] > table + 0.004) & (P[:, 2] < table + H + 0.01)
    if inface.sum() < 20:
        return None
    Q = P[inface]
    d0 = (Q - fc) @ n
    Q0 = Q[np.abs(d0 - np.median(d0)) < 0.01]
    if len(Q0) >= 20:
        Q = Q0
    c, nn = fit_plane(Q)
    Q = P[inface]
    for _ in range(4):
        if nn @ n < 0:
            nn = -nn
        dist = (Q - c) @ nn
        keep = np.abs(dist) < 0.003
        if keep.sum() < 20:
            break
        c, nn = fit_plane(Q[keep])
    if nn @ n < 0:
        nn = -nn
    # normal should be near-horizontal & near expected
    if abs(nn[2]) > 0.25 or nn @ n < 0.85:
        log("hole: plane normal off", np.round(nn, 3), "expected", np.round(n, 3))
        return None
    nh = unit(np.r_[nn[:2], 0.0])
    lat2 = np.cross(np.array([0, 0, 1.0]), nh)
    dist_all = (P - c) @ nh
    on_plane = np.abs(dist_all) < plane_tol
    behind = dist_all > plane_tol
    # face extents (lateral and vertical) from on-plane points
    lw = (P - c) @ lat2
    zz = P[:, 2]
    OP = on_plane & (zz > table + 0.003) & (zz < table + H + 0.005)
    if OP.sum() < 20:
        return None
    # pixel grid
    key = {}
    for i, (u, v) in enumerate(uv.astype(int)):
        key[(u, v)] = i
    cls = {}
    for (u, v), i in key.items():
        if OP[i]:
            cls[(u, v)] = 1
        elif behind[i]:
            cls[(u, v)] = 2
        else:
            cls[(u, v)] = 3
    # sampled pixels without depth (looking through the hole) count as hole pixels
    for q in invalid_pix:
        cls[q] = 2
    # connected components of class-2 pixels
    seen = set()
    best = None
    face_uv = uv[OP]
    fu0, fu1 = face_uv[:, 0].min(), face_uv[:, 0].max()
    fv0, fv1 = face_uv[:, 1].min(), face_uv[:, 1].max()
    for k0, cl in cls.items():
        if cl != 2 or k0 in seen:
            continue
        comp = []
        stack = [k0]
        seen.add(k0)
        border = []
        touches_edge = False
        while stack:
            q = stack.pop()
            comp.append(q)
            for du, dv in ((step, 0), (-step, 0), (0, step), (0, -step)):
                nb = (q[0] + du, q[1] + dv)
                c2 = cls.get(nb)
                if c2 is None:
                    touches_edge = True
                    continue
                if c2 == 2 and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
                elif c2 == 1:
                    border.append(nb)
        if len(comp) < 3 or len(border) < 8:
            continue
        cu = np.mean([q[0] for q in comp])
        cv = np.mean([q[1] for q in comp])
        if not (fu0 < cu < fu1 and fv0 < cv < fv1):
            continue
        bi = np.array([key[b] for b in set(border) if b in key])
        B = P[bi]
        bl = (B - c) @ lat2
        bz = B[:, 2]
        frac_face = len(set(border)) / max(1, len(comp))
        lo_l, hi_l = np.percentile(bl, 3), np.percentile(bl, 97)
        lo_z, hi_z = np.percentile(bz, 3), np.percentile(bz, 97)
        hw, hh = (hi_l - lo_l) / 2, (hi_z - lo_z) / 2
        score = len(comp)
        if expect_half is not None:
            score = -abs(hw - expect_half) - abs(hh - expect_half)
        if hw < 0.008 or hh < 0.008 or hw > 0.06 or hh > 0.06:
            continue
        ratio = hw / max(hh, 1e-6)
        if ratio < 0.6 or ratio > 1.6:
            continue
        cu_all = [q[0] for q in comp]
        cv_all = [q[1] for q in comp]
        cand = {"lat": (lo_l + hi_l) / 2, "z": (lo_z + hi_z) / 2, "half_w": hw, "half_h": hh,
                "uv_bbox": (min(cu_all), max(cu_all), min(cv_all), max(cv_all)),
                "n_comp": len(comp), "n_border": len(set(border)), "edge": touches_edge, "score": score}
        if best is None or cand["score"] > best["score"]:
            best = cand
    if best is None:
        return None
    center = np.array([c[0] + lat2[0] * best["lat"], c[1] + lat2[1] * best["lat"], best["z"]])
    # project centre onto plane
    center = center - ((center - c) @ nh) * nh
    best.update({"center": center, "normal": nh, "lat_axis": lat2, "plane_c": c, "n_face": int(OP.sum())})
    return best


def peg_in_hand(P, tcp, xdir, ydir, a_head_sign, r, a_head):
    """Estimate the held peg's pitch from points on its head side (beyond the fingers).

    xdir: horizontal head direction; ydir: lateral horizontal. Returns dict or None.
    Uses the top edge (max z per 1 cm bin) and a Theil-Sen slope; bins with few points are
    skipped because partly occluded bins under-report the top height.
    """
    if len(P) < 10:
        return None
    rel = P - tcp
    t = (rel @ xdir) * a_head_sign
    w = rel @ ydir
    z = rel[:, 2]
    tmax = (a_head - 0.008) if a_head else 0.35
    m = (np.abs(w) < r + 0.012) & (z > -0.06 - r) & (z < r + 0.012) & (t > 0.04) & (t < tmax)
    if m.sum() < 10:
        return None
    t, w, z = t[m], w[m], z[m]
    bins = np.floor(t / 0.01).astype(int)
    counts = {b: int((bins == b).sum()) for b in np.unique(bins)}
    med = np.median(list(counts.values()))
    tops_t, tops_z = [], []
    for b, c in counts.items():
        if c >= max(4, 0.5 * med):
            sel = bins == b
            tops_t.append(t[sel].mean())
            tops_z.append(z[sel].max())
    if len(tops_t) < 5:
        return None
    tops_t, tops_z = np.array(tops_t), np.array(tops_z)
    slopes = []
    for i in range(len(tops_t)):
        for j in range(i + 1, len(tops_t)):
            if abs(tops_t[j] - tops_t[i]) > 0.02:
                slopes.append((tops_z[j] - tops_z[i]) / (tops_t[j] - tops_t[i]))
    if len(slopes) < 3:
        return None
    slope = float(np.median(slopes))
    icpt = float(np.median(tops_z - slope * tops_t))
    res = tops_z - (slope * tops_t + icpt)
    mad = float(np.median(np.abs(res)))
    tip = float(np.percentile(t, 99.5))
    return {"pitch_slope": slope, "dz_axis": icpt - r, "mad": mad, "n_bins": int(len(tops_t)), "tip": tip,
            "n": int(m.sum()), "t_range": (float(t.min()), float(t.max()))}
