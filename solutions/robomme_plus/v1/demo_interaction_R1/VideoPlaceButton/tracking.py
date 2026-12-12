"""Target-ring perception (no imports; np and math are supplied).

Targets are flat discs of concentric coloured and white rings. In RoboMME-Plus the
band colour varies (pink and purple seen in demos 0-2); the table texture varies too.
Ring-band pixels are back-projected onto the table plane and fitted with an annulus."""

RING_Z = 0.002


def _ring_mask(rgb):
    """Coloured band of a target ring: blue exceeds green and red clearly exceeds green
    (pink 201,96,132 / purple 187,90,224 and their shadows); excludes the orange table,
    the red/green/blue cubes and the white/grey robot and button."""
    im = np.asarray(rgb)[..., :3].astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (b - g > 20) & (r - g > 35) & (r > 90)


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


def _ring_points(frame, calib):
    """World XY (Nx2) of ring-band pixels intersected with the table plane."""
    K, E = calib
    vs, us = np.nonzero(_ring_mask(frame.front_rgb))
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


def _sites_from(frame, calib):
    """Resting target sites (ring centres) and their annulus support in one frame."""
    P = _ring_points(frame, calib)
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
