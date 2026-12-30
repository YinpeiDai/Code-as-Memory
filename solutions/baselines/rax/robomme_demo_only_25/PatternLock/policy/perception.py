"""Pattern perception from the conditioning video (front camera RGB frames)."""
import numpy as np

FRONT_K = np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]])
FRONT_E = np.array([[0., 1., 0., 0.],
                    [0.8944272, 0., -0.44721365, -0.08944264],
                    [-0.44721377, 0., -0.8944272, 0.491935]])

GRIDS = {
    'easy': ([-0.2, -0.1, 0.0], [-0.1, 0.0, 0.1]),
    'medium': ([-0.25, -0.15, -0.05, 0.05], [-0.15, -0.05, 0.05, 0.15]),
    'hard': ([-0.3, -0.2, -0.1, 0.0, 0.1], [-0.2, -0.1, 0.0, 0.1, 0.2]),
}
BUTTON_Z = 0.005


def grid_nodes(name):
    xs, ys = GRIDS[name]
    return [(i, j, xs[i], ys[j]) for i in range(len(xs)) for j in range(len(ys))]


def project(p, K=FRONT_K, E=FRONT_E):
    pc = E[:, :3] @ np.asarray(p, float) + E[:, 3]
    uv = K @ pc
    return uv[:2] / uv[2]


def red_mask(img):
    img = img.astype(np.int32)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r > 90) & (g < 45) & (b < 45) & (r > 3 * g + 20)


def white_mask(img):
    img = img.astype(np.int32)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r > 150) & (g > 150) & (b > 150) & (np.abs(r - b) < 40)


def window(mask, uv, rad):
    u, v = int(round(uv[0])), int(round(uv[1]))
    h, w = mask.shape
    u0, u1 = max(0, u - rad), min(w, u + rad + 1)
    v0, v1 = max(0, v - rad), min(h, v + rad + 1)
    if u1 <= u0 or v1 <= v0:
        return 0.0
    return float(mask[v0:v1, u0:u1].mean())


def node_pixels(name, scale=1.0):
    out = {}
    for i, j, x, y in grid_nodes(name):
        out[(i, j)] = project([x, y, BUTTON_Z]) * scale
    return out


def button_score(img, name):
    """Mean fraction of button-colored (white or red) pixels at the grid's node positions."""
    s = img.shape[1] / 256.0
    wm = white_mask(img) | red_mask(img)
    px = node_pixels(name, s)
    return float(np.mean([window(wm, uv, max(2, int(3 * s))) for uv in px.values()]))


PRESENCE_Q = 0.6


def node_presence(frames, name):
    """Per node: upper-median over frames of button-colored fraction at the node pixel
    (rejects the arm passing over empty table, tolerates some occlusion)."""
    vals = []
    for img in frames:
        s = img.shape[1] / 256.0
        wm = white_mask(img) | red_mask(img)
        px = node_pixels(name, s)
        vals.append([window(wm, uv, max(2, int(3 * s))) for uv in px.values()])
    return np.quantile(np.array(vals), PRESENCE_Q, axis=0)


def detect_grid(frames):
    """Pick the grid whose node positions look like buttons. Robust to arm occlusion (max over frames)."""
    n = len(frames)
    idx = sorted(set([0, n - 1] + [int(round(k * (n - 1) / 7.0)) for k in range(8)])) if n else []
    picks = [frames[i] for i in idx]
    scores = {}
    pres = {name: node_presence(picks, name) > 0.15 for name in GRIDS}
    for name in GRIDS:
        scores[name] = float(np.mean(pres[name]))
    # hard-only nodes: hard nodes not in the easy grid
    hard_nodes = grid_nodes('hard')
    exs, eys = GRIDS['easy']
    hard_only = [k for k, (i, j, x, y) in enumerate(hard_nodes)
                 if not (min(abs(x - e) for e in exs) < 1e-6 and min(abs(y - e) for e in eys) < 1e-6)]
    scores['hard_only'] = float(np.mean(pres['hard'][hard_only]))
    if scores['medium'] >= 0.85 and scores['medium'] >= scores['easy'] and scores['medium'] > scores['hard_only'] + 0.2:
        best = 'medium'
    elif scores['hard_only'] > 0.5:
        best = 'hard'
    elif scores['medium'] > scores['easy']:
        best = 'medium'
    else:
        best = 'easy'
    return best, scores


def redness_series(frames, name):
    """Array [T, N] of red fraction at each node for each frame."""
    nodes = grid_nodes(name)
    out = np.zeros((len(frames), len(nodes)))
    for t, img in enumerate(frames):
        s = img.shape[1] / 256.0
        rm = red_mask(img)
        px = node_pixels(name, s)
        rad = max(2, int(3 * s))
        for k, (i, j, _, _) in enumerate(nodes):
            out[t, k] = window(rm, px[(i, j)], rad)
    return out


def adjacent(a, b):
    return a != b and max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1


def infer_path(frames, name=None, thr=0.12, start=None):
    """Return (grid_name, [(i,j), ...] ordered path, info)."""
    if name is None:
        name, gscores = detect_grid(frames)
    else:
        gscores = {}
    nodes = grid_nodes(name)
    keys = [(i, j) for i, j, _, _ in nodes]
    R = redness_series(frames, name)
    T = len(frames)
    # first activation: onset of the first red run (>=2 consecutive frames when the video is dense)
    first = {}
    need = 2 if T >= 40 else 1
    for k, key in enumerate(keys):
        on = R[:, k] > thr
        for t in range(T):
            if on[t:t + need].all() and (t + need <= T or need == 1 or R[t:, k].min() > 0.3):
                first[key] = t
                break
    if start is None:
        cands = [k for k in first if first[k] == min(first.values())] if first else []
        if len(cands) == 1:
            start = cands[0]
        elif cands:
            # most red in the earliest frame
            start = max(cands, key=lambda k: R[first[k], keys.index(k)])
    if start is not None and start not in first:
        first[start] = -1
    active = sorted(first, key=lambda k: (first[k], k))
    path = order_path(active, first, start)
    path = fill_gaps(path, name)
    info = {'grid': name, 'grid_scores': gscores, 'first': {str(k): v for k, v in first.items()},
            'start': start, 'n_frames': T}
    return name, path, info


def order_path(active, first, start):
    """Order active nodes into a chain of 8-neighbours from start, consistent with first-activation times."""
    if not active:
        return [start] if start is not None else []
    n = len(active)
    best = {'path': None, 'cost': 1e18}
    if start is None:
        start = active[0]

    import itertools
    sys_limit = [0]

    def dfs(path, used, cost):
        sys_limit[0] += 1
        if sys_limit[0] > 200000:
            return
        if cost >= best['cost']:
            return
        if len(path) == n:
            best['path'], best['cost'] = list(path), cost
            return
        last = path[-1]
        cands = [a for a in active if a not in used and adjacent(last, a)]
        cands.sort(key=lambda a: first[a])
        for a in cands:
            # cost: time-order inversions relative to the last node
            c = cost + max(0, first[last] - first[a]) * 10
            used.add(a); path.append(a)
            dfs(path, used, c)
            path.pop(); used.discard(a)

    dfs([start], {start}, 0)
    if best['path'] is not None:
        return best['path']
    # fallback: longest time-ordered chain, filling non-adjacent jumps as-is
    return [start] + [a for a in active if a != start]


def fill_gaps(path, name):
    """Insert a missing intermediate node where consecutive nodes are not neighbours (sparse video)."""
    if not path:
        return path
    xs, ys = GRIDS[name]
    valid = lambda n: 0 <= n[0] < len(xs) and 0 <= n[1] < len(ys)
    out = [path[0]]
    for nxt in path[1:]:
        cur = out[-1]
        if not adjacent(cur, nxt) and cur != nxt:
            di, dj = nxt[0] - cur[0], nxt[1] - cur[1]
            if max(abs(di), abs(dj)) == 2:
                mids = []
                for a in range(-1, 2):
                    for b in range(-1, 2):
                        m = (cur[0] + a, cur[1] + b)
                        if valid(m) and adjacent(cur, m) and adjacent(m, nxt) and m not in path:
                            mids.append(m)
                if mids:
                    # prefer the straight-line midpoint when it exists
                    mids.sort(key=lambda m: abs(m[0] - (cur[0] + nxt[0]) / 2) + abs(m[1] - (cur[1] + nxt[1]) / 2))
                    out.append(mids[0])
        out.append(nxt)
    return out


def node_xy(name, key):
    xs, ys = GRIDS[name]
    return xs[key[0]], ys[key[1]]


def nearest_node(name, xy, tol=0.025):
    best, bd = None, 1e9
    for i, j, x, y in grid_nodes(name):
        d = ((x - xy[0]) ** 2 + (y - xy[1]) ** 2) ** 0.5
        if d < bd:
            best, bd = (i, j), d
    return (best, bd) if bd <= tol else (None, bd)
