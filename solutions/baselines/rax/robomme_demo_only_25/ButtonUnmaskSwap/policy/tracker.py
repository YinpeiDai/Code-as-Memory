import numpy as np
from percep import white_mask, in_region, cube_positions

CONT_REGION = (-0.13, 0.30, -0.40, 0.40, 0.012, 0.13)
CUBE_REGION = (-0.13, 0.30, -0.40, 0.40, 0.005, 0.08)

def container_points(rgb, pw, valid):
    m = white_mask(rgb) & valid & in_region(pw, CONT_REGION)
    return pw[m]

def cluster_init(pts, min_pts=40, link=0.03):
    """simple grid-based connected components in xy."""
    if len(pts) == 0:
        return []
    xy = pts[:, :2]
    cell = 0.01
    keys = np.floor(xy / cell).astype(int)
    occ = {}
    for i, k in enumerate(map(tuple, keys)):
        occ.setdefault(k, []).append(i)
    labels = {}
    lab = 0
    for k in occ:
        if k in labels:
            continue
        stack = [k]; labels[k] = lab
        while stack:
            c = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (c[0] + dx, c[1] + dy)
                    if n in occ and n not in labels:
                        labels[n] = lab; stack.append(n)
        lab += 1
    groups = [[] for _ in range(lab)]
    for k, idx in occ.items():
        groups[labels[k]].extend(idx)
    cents = []
    for gidx in groups:
        if len(gidx) >= min_pts:
            cents.append(xy[gidx].mean(0))
    return cents

def track_update(pts, centers, iters=4, gate=0.06):
    """assign container points to nearest center and update."""
    centers = np.array(centers, dtype=float)
    if len(pts) == 0:
        return centers, np.zeros(len(centers), int)
    xy = pts[:, :2]
    counts = np.zeros(len(centers), int)
    for _ in range(iters):
        d = np.linalg.norm(xy[:, None, :] - centers[None], axis=-1)
        a = d.argmin(1)
        dm = d.min(1)
        new = centers.copy()
        for j in range(len(centers)):
            sel = (a == j) & (dm < gate)
            counts[j] = sel.sum()
            if counts[j] >= 15:
                new[j] = xy[sel].mean(0)
        centers = new
    return centers, counts

def init_containers(pts, cube_xy, gate=0.06, extra_min=120):
    """cube_xy: dict color->xy. Returns centers array, labels list."""
    cols = list(cube_xy.keys())
    centers = np.array([cube_xy[c] for c in cols], float)
    centers, _ = track_update(pts, centers, gate=gate)
    labels = list(cols)
    if len(pts):
        d = np.linalg.norm(pts[:, None, :2] - centers[None], axis=-1).min(1)
        rest = pts[d > 0.065]
        for c in cluster_init(rest, min_pts=extra_min):
            if np.linalg.norm(centers - c, axis=1).min() > 0.06:
                centers = np.vstack([centers, c]); labels.append('empty')
        if len(labels) > len(cols):
            centers, _ = track_update(pts, centers, gate=gate)
    return centers, labels
