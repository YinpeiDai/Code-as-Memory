"""Classical perception: height-above-table segmentation + colour classes."""
import numpy as np, cv2

CLASSES = ['cube', 'target', 'ball', 'teal', 'ramp', 'slate', 'tan', 'pink', 'silver', 'other']


def classify(rgb):
    im = rgb.astype(np.int32); r, g, b = im[..., 0], im[..., 1], im[..., 2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lab = np.full(rgb.shape[:2], 9, np.int8)
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b)
    silver = (s < 45) & (v > 120)
    lab[silver] = 8
    slate = (s < 75) & (v < 110) & (b >= r)
    lab[slate] = 5
    teal = (h >= 80) & (h <= 98) & (s > 70) & (g > r + 30)
    lab[teal] = 3
    ramp = (h >= 95) & (h <= 115) & (s > 50) & (b > r + 30) & ~teal
    lab[ramp] = 4
    tan = (h >= 14) & (h <= 21) & (s >= 70) & (s < 140) & (v > 120)
    lab[tan] = 6
    pink = (h <= 12) & (s >= 60) & (s < 135) & (v > 120)
    lab[pink] = 7
    ball = (h >= 20) & (h <= 35) & (s > 130) & (v > 90)
    lab[ball] = 2
    target = (h >= 125) & (h <= 160) & (s > 50) & (v > 120)
    lab[target] = 1
    cube = (r > 90) & (g < 50) & (b < 50) & ((h <= 4) | (h >= 175)) & (s > 200)
    lab[cube] = 0
    return lab


def scene_masks(obs, cam='front', zmin=0.004):
    P = obs.cloud(cam)
    lab = classify(obs.rgb[cam])
    z = P[..., 2]
    valid = obs.depth[cam] > 0
    above = valid & (z > zmin) & (P[..., 0] > -0.75) & (P[..., 0] < 0.35) & (np.abs(P[..., 1]) < 0.6)
    return P, lab, above


def components(mask, min_px=3):
    n, cc, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_px:
            out.append(cc == i)
    out.sort(key=lambda m: -m.sum())
    return out


def _pts(P, m):
    return P[m]


def find_objects(obs, cam='front'):
    """Return dict with cube, target, ball, ramp, tools (list) in world coords."""
    P, lab, above = scene_masks(obs, cam)
    res = {'tools': []}
    robot_ok = P[..., 0] > -0.56
    # cube
    m = (lab == 0) & above & robot_ok
    if m.sum() > 5:
        comps = components(m)
        c = comps[0]; Q = P[c]
        top = Q[Q[:, 2] > Q[:, 2].max() - 0.006]
        res['cube'] = dict(xy=top[:, :2].mean(0), ztop=float(Q[:, 2].max()), n=int(c.sum()), pts=Q)
    # target (flat; allow not-above)
    m = (lab == 1) & (obs.depth[cam] > 0) & robot_ok & (P[..., 2] < 0.03)
    if m.sum() > 3:
        c = components(m, 2)[0]; Q = P[c]
        res['target'] = dict(xy=Q[:, :2].mean(0), n=int(c.sum()))
    # ball
    m = (lab == 2) & above & robot_ok
    if m.sum() > 3:
        c = components(m)[0]; Q = P[c]
        zt = Q[:, 2].max(); r = zt / 2
        top = Q[Q[:, 2] > zt - 0.004]
        res['ball'] = dict(xy=top[:, :2].mean(0), r=float(r), ztop=float(zt), n=int(c.sum()), pts=Q)
    # ramp
    m = (lab == 4) & above & robot_ok
    if m.sum() > 50:
        c = components(m)[0]; Q = P[c]
        res['ramp'] = dict(pts=Q, n=int(c.sum()))
    # handles (teal)
    m = (lab == 3) & above & robot_ok
    for c in components(m, 6):
        Q = P[c]
        if len(Q) < 40:
            continue
        xy = Q[:, :2]; mu = xy.mean(0)
        U, S, Vt = np.linalg.svd(xy - mu, full_matrices=False)
        ax = Vt[0]
        res['tools'].append(dict(handle_xy=mu, handle_ztop=float(np.percentile(Q[:, 2], 95)), axis=ax, n=int(c.sum()), pts=Q))
    res['_P'] = P; res['_lab'] = lab; res['_above'] = above
    return res


def tool_heads(res):
    """For each handle find shaft direction & pink head along it."""
    P, lab, above = res['_P'], res['_lab'], res['_above']
    ok = above & (P[..., 0] > -0.56)
    pinkm = (lab == 7) & ok
    silverm = (lab == 8) & ok
    pink_c = [P[c] for c in components(pinkm, 3)]
    silv = P[silverm]
    for t in res['tools']:
        mu, ax = t['handle_xy'], t['axis']
        # shaft side: silver points close to the axis line
        best = None
        for sgn in (1, -1):
            d = sgn * ax
            rel = silv[:, :2] - mu
            along = rel @ d; perp = np.abs(rel @ np.array([-d[1], d[0]]))
            k = ((along > 0.02) & (along < 0.5) & (perp < 0.012)).sum()
            if best is None or k > best[0]:
                best = (k, d)
        d = best[1]; t['dir'] = d
        # head: pink component whose centroid lies near the axis line beyond handle
        bestc = None
        for Q in pink_c:
            c = Q[:, :2].mean(0); rel = c - mu
            along = rel @ d; perp = abs(rel @ np.array([-d[1], d[0]]))
            if along > 0.05 and perp < 0.09:
                score = perp
                if bestc is None or score < bestc[0]:
                    bestc = (score, Q, along)
        if bestc is not None:
            Q = bestc[1]
            t['head_pts'] = Q
            t['head_xy'] = Q[:, :2].mean(0)
            t['length'] = float(bestc[2])
            # extent of head in tool frame
            rel = Q[:, :2] - mu
            al = rel @ d; pe = rel @ np.array([-d[1], d[0]])
            t['head_along'] = (float(al.min()), float(al.max()))
            t['head_perp'] = (float(pe.min()), float(pe.max()))
            t['head_area_px'] = len(Q)
            w = pe.max() - pe.min(); l = al.max() - al.min()
            t['head_w'] = float(w); t['head_l'] = float(l)
            cells = np.unique(np.floor(Q[:, :2] / 0.003).astype(int), axis=0)
            t['head_area'] = float(len(cells) * 0.003 ** 2)
            if t['length'] < 0.16:
                t['kind'] = 'scoop'
            elif max(w, l) > 0.046:
                t['kind'] = 'hook'
            else:
                t['kind'] = 'poke'
        else:
            t['kind'] = 'unknown'
    return res
