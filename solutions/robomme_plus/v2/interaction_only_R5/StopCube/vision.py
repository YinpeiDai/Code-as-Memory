"""Perception helpers for StopCube: height map from front depth, object components, classification."""

TABLE_X = (-0.42, 0.40)
TABLE_Y = (-0.48, 0.48)
OBJ_ZMIN = 0.006
OBJ_ZMAX = 0.07


def _world_map(depth, K, E):
    """Back-project an aligned depth image (int16 mm) into world XYZ (HxWx3) and a valid mask."""
    d = np.asarray(depth).astype(float) / 1000.0
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    R = E[:, :3]
    t = E[:, 3]
    P = ((pc - t) @ R).reshape(H, W, 3)
    return P, d > 0


def _object_mask(P, valid):
    """Pixels on the table area raised above the tabletop."""
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    return (valid & (Z > OBJ_ZMIN) & (Z < OBJ_ZMAX) & (X > TABLE_X[0]) & (X < TABLE_X[1])
            & (Y > TABLE_Y[0]) & (Y < TABLE_Y[1]))


def _components(mask, min_pixels=12):
    """4-connected components of a boolean mask; returns list of (rows, cols) index arrays."""
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    rs, cs = np.nonzero(mask)
    comps = []
    for r0, c0 in zip(rs.tolist(), cs.tolist()):
        if seen[r0, c0]:
            continue
        stack = [(r0, c0)]
        seen[r0, c0] = True
        pr = []
        pcl = []
        while stack:
            r, c = stack.pop()
            pr.append(r)
            pcl.append(c)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr = r + dr
                cc = c + dc
                if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        if len(pr) >= min_pixels:
            comps.append((np.array(pr), np.array(pcl)))
    return comps


def _color_classes(rgb):
    im = np.asarray(rgb).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    white = (mn > 195)
    gray = (mx - mn < 18) & (mx > 110) & (mn <= 195)
    purple = (b > g + 40) & (r > g + 20) & (b > 150)
    return white, gray, purple


def _scene(rgb, depth, K, E):
    """Find target disc and button in one front frame by geometry only (colours vary in Plus).

    Height signatures measured on R001-R003 first frames (world z, metres):
      button  : base plate z50 ~0.0165, cap z95 ~0.034, footprint ~0.075 m
      target  : flat disc z95 ~0.0166, footprint 0.045-0.07 m (size varies)
      cube    : top surface z50 ~0.031
    Returns dict with 'target', 'button' (world xyz or None), 'target_r' (disc radius),
    'others' list of (xyz centroid, n pixels, z95).
    """
    P, valid = _world_map(depth, K, E)
    obj = _object_mask(P, valid)
    comps = _components(obj)
    feats = []
    for rr, cc in comps:
        z = P[rr, cc, 2]
        xy = P[rr, cc, :2]
        z50 = float(np.percentile(z, 50))
        z95 = float(np.percentile(z, 95))
        ext = xy.max(0) - xy.min(0)
        feats.append((rr, cc, len(rr), z50, z95, float(max(ext[0], ext[1])), float(min(ext[0], ext[1]))))
    target = None
    button = None
    best_t = 0.0
    best_b = 0.0
    for i, f in enumerate(feats):
        rr, cc, n, z50, z95, emax, emin = f
        if z95 > 0.0325 and z50 < 0.024 and emin > 0.04 and emax < 0.12:
            sb = float(n)
            if sb > best_b:
                best_b = sb
                button = i
        if z95 < 0.022 and 0.025 < emax < 0.10 and emin > 0.02 and emax < 1.6 * emin and n >= 30:
            st = float(n)
            if st > best_t:
                best_t = st
                target = i
    res = {"target": None, "button": None, "target_r": None, "others": [], "P": P, "obj": obj}
    if target is not None:
        rr, cc = feats[target][0], feats[target][1]
        zt = P[rr, cc, 2]
        topt = zt > zt.max() - 0.003
        res["target"] = P[rr[topt], cc[topt]].mean(0)
        res["target_r"] = 0.5 * 0.5 * (feats[target][5] + feats[target][6])
        res["target_px"] = (rr, cc)
    if button is not None:
        rr, cc = feats[button][0], feats[button][1]
        z = P[rr, cc, 2]
        top = z > z.max() - 0.006
        res["button"] = P[rr[top], cc[top]].mean(0)
        res["button_top"] = float(np.percentile(z, 97))
        res["button_px"] = (rr, cc)
    for i, f in enumerate(feats):
        if i != target and i != button:
            res["others"].append((P[f[0], f[1]].mean(0), f[2], f[4]))
    return res


def _dilate(mask, k=2):
    m = mask.copy()
    for _ in range(k):
        n = m.copy()
        n[1:, :] |= m[:-1, :]
        n[:-1, :] |= m[1:, :]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        m = n
    return m


def _cube_xy(rgb, depth, K, E, target_xy, button_xy, target_r=0.035):
    """Cube centroid (world xy) of raised pixels that are not the static target disc or button.

    Pixels over the target disc count only if they rise clearly above the disc top.
    Returns (xy or None, n_pixels).
    """
    P, valid = _world_map(depth, K, E)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    obj = _object_mask(P, valid) & (Z < 0.045)
    dt = np.hypot(X - target_xy[0], Y - target_xy[1])
    db = np.hypot(X - button_xy[0], Y - button_xy[1])
    m = obj & (db > 0.05) & ((dt > target_r) | (Z > 0.024))
    comps = _components(m, min_pixels=8)
    if not comps:
        return None, 0
    rr, cc = max(comps, key=lambda q: len(q[0]))
    z = Z[rr, cc]
    top = z > z.max() - 0.008
    xy = P[rr[top], cc[top], :2].mean(0)
    return [float(xy[0]), float(xy[1])], int(len(rr))
