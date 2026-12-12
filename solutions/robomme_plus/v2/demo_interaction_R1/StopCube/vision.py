"""Perception helpers for StopCube (RoboMME-Plus): colour-free, front-camera depth geometry.

Everything is computed from the aligned front depth image back-projected to world XYZ:
  - tall band  (0.022 < z < 0.048 m): cube body (top ~0.032) and button cap (top ~0.034)
  - flat band  (0.009 < z < 0.021 m): target disc (top ~0.016) and the button base plate
The button is the tall component that does not move between frames, the cube is the
tall component that moves, the target is the flat region that stays occupied over time.
"""

TABLE_X = (-0.48, 0.45)
TABLE_Y = (-0.50, 0.50)
TALL_Z = (0.022, 0.048)
CUBE_Z = (0.024, 0.045)
FLAT_Z = (0.009, 0.021)
BUTTON_EXCL_R = 0.055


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


def _frame_world(frame):
    return _world_map(frame.front_depth, frame.front_K, frame.front_extrinsic)


def _on_table(P, valid):
    X, Y = P[..., 0], P[..., 1]
    return valid & (X > TABLE_X[0]) & (X < TABLE_X[1]) & (Y > TABLE_Y[0]) & (Y < TABLE_Y[1])


def _components(mask, min_pixels=4):
    """4-connected components of a boolean mask; returns list of (rows, cols) index arrays."""
    H, W = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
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


def _tall_components(P, valid):
    """Raised objects (cube / button cap): list of dicts with xy centroid, n pixels, zmax, footprint."""
    Z = P[..., 2]
    m = _on_table(P, valid) & (Z > TALL_Z[0]) & (Z < TALL_Z[1])
    out = []
    for rr, cc in _components(m, 6):
        p = P[rr, cc]
        out.append({"xy": [float(p[:, 0].mean()), float(p[:, 1].mean())], "n": int(len(rr)),
                    "zmax": float(p[:, 2].max())})
    return out


def _footprint(P, valid, xy, r=0.05):
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    return int((valid & (Z > FLAT_Z[0]) & (Z < TALL_Z[1]) & (np.hypot(X - xy[0], Y - xy[1]) < r)).sum())


def _find_button(P0, v0, P1, v1, max_shift=0.005):
    """Button = tall component present at the same place in two frames taken a few steps apart.

    Returns (button dict or None, info dict)."""
    c0 = _tall_components(P0, v0)
    c1 = _tall_components(P1, v1)
    static = []
    for c in c1:
        best = None
        for d in c0:
            s = math.hypot(c["xy"][0] - d["xy"][0], c["xy"][1] - d["xy"][1])
            if best is None or s < best:
                best = s
        if best is not None and best < max_shift and abs(c["n"] - 0) > 0:
            c = dict(c)
            c["shift"] = best
            c["foot"] = _footprint(P1, v1, c["xy"])
            static.append(c)
    info = {"tall0": len(c0), "tall1": len(c1), "static": len(static)}
    if static:
        b = max(static, key=lambda q: q["foot"])
        return b, info
    return None, info


def _button_top(P, valid, bxy, r=0.05):
    """Refine the button from one frame: centroid of its cap top pixels and the cap top height."""
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    near = valid & (np.hypot(X - bxy[0], Y - bxy[1]) < r) & (Z > TALL_Z[0]) & (Z < TALL_Z[1])
    if near.sum() < 4:
        return None
    zt = Z[near].max()
    top = near & (Z > zt - 0.006)
    return [float(X[top].mean()), float(Y[top].mean()), float(zt)]


def _cube_xy(P, valid, bxy):
    """Cube centroid (world xy) of tall-band pixels away from the button. Returns (xy or None, n)."""
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    m = _on_table(P, valid) & (Z > CUBE_Z[0]) & (Z < CUBE_Z[1])
    if bxy is not None:
        m = m & (np.hypot(X - bxy[0], Y - bxy[1]) > BUTTON_EXCL_R)
    n = int(m.sum())
    if n < 4:
        return None, n
    comps = _components(m, 4)
    if not comps:
        return None, n
    rr, cc = max(comps, key=lambda q: len(q[0]))
    return [float(X[rr, cc].mean()), float(Y[rr, cc].mean())], int(len(rr))


def _flat_mask(P, valid, bxy):
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    m = _on_table(P, valid) & (Z > FLAT_Z[0]) & (Z < FLAT_Z[1])
    if bxy is not None:
        m = m & (np.hypot(X - bxy[0], Y - bxy[1]) > 0.065)
    return m


def _target_from_occupancy(occ, nfr, P, frac=0.7):
    """Target disc = largest flat region occupied in >= frac of the observed frames."""
    if nfr <= 0:
        return None
    st = occ >= max(1.0, frac * nfr)
    comps = _components(st, 10)
    if not comps:
        return None
    rr, cc = max(comps, key=lambda q: len(q[0]))
    p = P[rr, cc]
    return [float(p[:, 0].mean()), float(p[:, 1].mean()), int(len(rr))]
