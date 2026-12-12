"""Target-ring perception (no imports; np and math are supplied).

Targets are flat discs of concentric coloured and white rings. In RoboMME-Plus the
band colour varies (pink and purple seen in demos 0-2); the table texture varies too.
Ring-band pixels are back-projected onto the table plane and fitted with an annulus."""

RING_Z = 0.002


def _ring_mask(rgb, rc=None):
    """Coloured band of a target ring. Default (rc None): blue exceeds green and red clearly
    exceeds green (pink 201,96,132 / purple 187,90,224 and their shadows); excludes the orange
    table, the red/green/blue cubes and the white/grey robot and button. With rc (a learned
    chromaticity [r, g, b] summing to 1): pixels of that chromaticity and some saturation."""
    im = np.asarray(rgb)[..., :3].astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    if rc is None:
        return (b - g > 20) & (r - g > 35) & (r > 90)
    tot = (r + g + b).astype(float) + 1e-6
    d = np.sqrt((r / tot - rc[0]) ** 2 + (g / tot - rc[1]) ** 2 + (b / tot - rc[2]) ** 2)
    sat = im.max(-1) - im.min(-1)
    return (d < 0.05) & (sat > 30) & (tot > 120)


def _shift_or(m, k):
    out = m.copy()
    for dv in range(-k, k + 1):
        for du in range(-k, k + 1):
            if dv == 0 and du == 0:
                continue
            sh = np.zeros_like(m)
            v0, v1 = max(0, dv), m.shape[0] + min(0, dv)
            u0, u1 = max(0, du), m.shape[1] + min(0, du)
            sh[v0:v1, u0:u1] = m[v0 - dv:v1 - dv, u0 - du:u1 - du]
            out |= sh
    return out


def _learn_ring_color(frame, calib):
    """Learn the ring-band chromaticity from one frame (fallback when the default mask finds
    no targets): saturated, table-height pixels adjacent to white table-height pixels.
    Returns [r, g, b] chromaticity or None."""
    depth = getattr(frame, 'front_depth', None)
    if depth is None:
        return None
    K, E = calib
    H, Wd = np.asarray(depth).shape
    vs, us = np.mgrid[0:H, 0:Wd]
    R = E[:, :3]
    t = E[:, 3]
    rays = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, Wd))], 0).reshape(3, -1)
    cc = -R.T @ t
    dw = R.T @ rays
    s = (0.0 - cc[2]) / dw[2]
    diff = np.asarray(depth, float) - (s * 1000.0).reshape(H, Wd)
    surf = (diff > -18) & (diff < -4)            # raised a few mm above the table: target discs
    im = np.asarray(frame.front_rgb)[..., :3].astype(np.int16)
    mn = im.min(-1)
    mx = im.max(-1)
    white = surf & (mn > 165) & (mx - mn < 35)
    if white.sum() < 20:
        return None
    cand = surf & _shift_or(white, 2) & ~white & (mx - mn > 40)
    if cand.sum() < 20:
        return None
    px = im[cand].astype(float)
    ch = px / (px.sum(1, keepdims=True) + 1e-6)
    q = np.floor(ch * 12).astype(int)
    key = q[:, 0] * 144 + q[:, 1] * 12 + q[:, 2]
    vals, counts = np.unique(key, return_counts=True)
    k = vals[int(np.argmax(counts))]
    sel = ch[key == k]
    return [float(v) for v in sel.mean(0)]


def _plane_pts(K, E, us, vs, z):
    R = E[:, :3]
    t = E[:, 3]
    us = np.asarray(us, float)
    vs = np.asarray(vs, float)
    rays = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(us)], 0)
    cc = -R.T @ t
    dirs = R.T @ rays
    s = (z - cc[2]) / dirs[2]
    return (cc[:, None] + dirs * s[None, :]).T


def _ring_points(frame, calib, rc=None):
    """World XY (Nx2) of ring-band pixels intersected with the table plane."""
    K, E = calib
    vs, us = np.nonzero(_ring_mask(frame.front_rgb, rc))
    if len(us) == 0:
        return np.zeros((0, 2))
    depth = getattr(frame, 'front_depth', None)
    if rc is not None and depth is not None:
        # learned colours may also match a cube or the arm: keep disc-height pixels only
        R = E[:, :3]
        t = E[:, 3]
        rays = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(us))], 0)
        dw = R.T @ rays
        s = (0.0 - (-R.T @ t)[2]) / dw[2]
        dd = np.asarray(depth, float)[vs, us]
        diff = dd - s * 1000.0
        ok = (dd <= 0) | ((diff > -20) & (diff < 0))
        vs, us = vs[ok], us[ok]
        if len(us) == 0:
            return np.zeros((0, 2))
    p = _plane_pts(K, E, us, vs, RING_Z)
    keep = (np.abs(p[:, 0]) < 0.45) & (np.abs(p[:, 1]) < 0.45)
    return p[keep, :2]


def _fast_ring_fit(P, pred, search):
    """Ring centre within `search` of pred maximising annulus support. Returns (centre, count)."""
    pred = np.asarray(pred, float)
    if len(P) == 0:
        return pred, 0
    near = P[np.sum((P - pred) ** 2, 1) < (search + RING_OUT + 0.004) ** 2]
    if len(near) < 3:
        return pred, 0
    best_c, best_s, best_n = pred, -1e9, 0
    center = pred
    for spacing, half in ((max(search / 3.0, 0.002), 3), (0.002, 2), (0.001, 1)):
        offs = np.arange(-half, half + 1) * spacing
        gx, gy = np.meshgrid(offs, offs)
        cand = np.stack([gx.ravel() + center[0], gy.ravel() + center[1]], 1)
        d2 = ((near[None, :, :] - cand[:, None, :]) ** 2).sum(2)
        cnt = ((d2 > RING_IN ** 2) & (d2 < RING_OUT ** 2)).sum(1)
        dist = np.sqrt(((cand - pred) ** 2).sum(1))
        score = cnt - 60.0 * dist * (cnt.max() / 100.0 + 0.1)
        score = np.where(dist <= search + 1e-9, score, -1e9)
        k = int(np.argmax(score))
        if score[k] > best_s:
            best_s, best_c, best_n = score[k], cand[k], int(cnt[k])
        center = best_c
    return np.asarray(best_c, float), best_n


def _sites_from(frame, calib, rc=None):
    """Resting target sites (ring centres) and their annulus support in one frame."""
    P = _ring_points(frame, calib, rc)
    if len(P) == 0:
        return [], [], P
    cl = _cluster(P, CLUSTER_R, 15)
    sites, refs = [], []
    for c, n in cl:
        c2, cnt = _fast_ring_fit(P, c, 0.012)
        if cnt >= 15:
            sites.append([float(c2[0]), float(c2[1])])
            refs.append(int(cnt))
    return sites, refs, P


def _sites_auto(frame, calib):
    """Sites with the default ring mask; if fewer than 2 are found, learn the ring colour from
    this frame and retry. Returns (sites, refs, rc) where rc is None for the default mask."""
    sites, refs, _ = _sites_from(frame, calib)
    if len(sites) >= 2:
        return sites, refs, None
    rc = _learn_ring_color(frame, calib)
    if rc is None:
        return sites, refs, None
    s2, r2, _ = _sites_from(frame, calib, rc)
    if len(s2) > len(sites):
        return s2, r2, rc
    return sites, refs, None
