"""Perception helpers for StopCube (RoboMME-Plus): colour-agnostic, geometry from front RGB-D.

All objects are found from the height map obtained by back-projecting the front depth image:
  * button  = static raised object (cap top ~0.034 m) with the lowest colour saturation,
  * target  = static flat disc (top ~0.016 m),
  * cube    = moving raised object (top ~0.031 m).
Colours of cube and target vary between episodes, so colour is only a tie-breaker.
"""

ROBOT_X_MAX = -0.50       # robot base occupies x < -0.5 in the front view (static)
TALL_ZMIN = 0.021         # above the disc top (0.017) and the button base plate (~0.019)
TALL_ZMAX = 0.058         # below the fingers of a gripper hovering at TCP z >= 0.06
DISC_ZMIN = 0.0105
DISC_ZMAX = 0.0205
BUTTON_EXCL = 0.07        # exclusion radius around the button for cube/disc pixels
CELL = 0.01               # clustering grid (m)


def _world(frame):
    """Front depth -> world X, Y, Z maps (metres) and a validity mask."""
    d = np.asarray(frame.front_depth).astype(float) / 1000.0
    K = np.asarray(frame.front_K, dtype=float)
    E = np.asarray(frame.front_extrinsic, dtype=float)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    xc = (u - K[0, 2]) / K[0, 0] * d
    yc = (v - K[1, 2]) / K[1, 1] * d
    pc = np.stack([xc, yc, d], -1).reshape(-1, 3)
    R = E[:, :3]
    t = E[:, 3]
    P = ((pc - t) @ R).reshape(H, W, 3)
    ok = d > 0
    Z = P[..., 2]
    # heights relative to the table plane (median height of the valid scene; objects are small)
    sub = Z[::4, ::4][ok[::4, ::4]]
    sub = sub[np.abs(sub) < 0.1]
    z0 = float(np.median(sub)) if len(sub) > 100 else 0.0
    return P[..., 0], P[..., 1], Z - z0, ok


def _clusters(xs, ys, cell=CELL, min_pts=6):
    """Group points by 8-connected occupancy of a world-xy grid. Returns list of index arrays."""
    n = len(xs)
    if n == 0:
        return []
    gx = np.floor(np.asarray(xs) / cell).astype(int)
    gy = np.floor(np.asarray(ys) / cell).astype(int)
    cells = {}
    for i in range(n):
        key = (int(gx[i]), int(gy[i]))
        if key in cells:
            cells[key].append(i)
        else:
            cells[key] = [i]
    seen = set()
    out = []
    for key in cells:
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        members = []
        while stack:
            k = stack.pop()
            members.extend(cells[k])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (k[0] + dx, k[1] + dy)
                    if nb in cells and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        if len(members) >= min_pts:
            out.append(np.array(members, dtype=int))
    return out


def _tall_objects(frame):
    """Raised objects (button cap, cube) in one frame: list of dicts with xy, top xy, n, sat, ztop."""
    X, Y, Z, ok = _world(frame)
    m = ok & (Z > TALL_ZMIN) & (Z < TALL_ZMAX) & (X > ROBOT_X_MAX)
    rr, cc = np.nonzero(m)
    if len(rr) == 0:
        return []
    xs = X[rr, cc]
    ys = Y[rr, cc]
    zs = Z[rr, cc]
    rgb = np.asarray(frame.front_rgb).astype(float)[rr, cc]
    sat = rgb.max(1) - rgb.min(1)
    objs = []
    for idx in _clusters(xs, ys):
        z = zs[idx]
        top = idx[z > z.max() - 0.004]
        objs.append({"xy": [float(xs[top].mean()), float(ys[top].mean())],
                     "n": int(len(idx)), "sat": float(sat[idx].mean()), "ztop": float(z.max())})
    return objs


def _identify_button(first, later):
    """Button = static raised object, preferring the lowest saturation. first/later: frames."""
    a = _tall_objects(first)
    b = _tall_objects(later) if later is not None else []
    if not a:
        return None, a
    scored = []
    for o in a:
        disp = 1.0
        for q in b:
            dd = math.hypot(o["xy"][0] - q["xy"][0], o["xy"][1] - q["xy"][1])
            disp = min(disp, dd)
        if not b:
            disp = 0.0
        static = disp < 0.006
        # lower score is better: static first, then low saturation
        scored.append(((0 if static else 1), o["sat"], o))
    scored.sort(key=lambda s: (s[0], s[1]))
    best = scored[0]
    if best[0] == 1 and len(a) > 1:
        return None, a          # nothing static: ambiguous
    return best[2]["xy"], a


def _button_top(objs, button_xy):
    """Cap-top height (above the table plane) of the object at button_xy; demos: 0.033 m."""
    for o in objs:
        if math.hypot(o["xy"][0] - button_xy[0], o["xy"][1] - button_xy[1]) < 1e-6:
            return o["ztop"]
    return None


def _cube_xy(frame, button_xy, tcp=None):
    """World xy of the cube's top face, or None. Excludes the button area and the low gripper."""
    X, Y, Z, ok = _world(frame)
    m = ok & (Z > TALL_ZMIN) & (Z < TALL_ZMAX) & (X > ROBOT_X_MAX)
    m &= np.hypot(X - button_xy[0], Y - button_xy[1]) > BUTTON_EXCL
    if tcp is not None and float(tcp[2]) < 0.16:
        m &= np.hypot(X - float(tcp[0]), Y - float(tcp[1])) > 0.07
    rr, cc = np.nonzero(m)
    if len(rr) < 6:
        return None
    xs = X[rr, cc]
    ys = Y[rr, cc]
    zs = Z[rr, cc]
    cl = _clusters(xs, ys)
    if not cl:
        return None
    idx = max(cl, key=lambda q: len(q))
    z = zs[idx]
    top = idx[z > z.max() - 0.005]
    if len(top) < 3:
        top = idx
    return [float(xs[top].mean()), float(ys[top].mean())]


def _disc_xy(frame, button_xy, cube_xy):
    """World xy of the flat target disc, or None (pixels near the cube/button are excluded)."""
    X, Y, Z, ok = _world(frame)
    m = ok & (Z > DISC_ZMIN) & (Z < DISC_ZMAX) & (X > ROBOT_X_MAX)
    m &= np.hypot(X - button_xy[0], Y - button_xy[1]) > BUTTON_EXCL
    if cube_xy is not None:
        m &= np.hypot(X - cube_xy[0], Y - cube_xy[1]) > 0.045
    # remove pixels adjacent (in height) to taller structures: keep flat-topped disc only
    rr, cc = np.nonzero(m)
    if len(rr) < 10:
        return None
    xs = X[rr, cc]
    ys = Y[rr, cc]
    zs = Z[rr, cc]
    cl = _clusters(xs, ys, min_pts=10)
    if not cl:
        return None
    idx = max(cl, key=lambda q: len(q))
    z = zs[idx]
    top = idx[z > z.max() - 0.004]
    return [float(xs[top].mean()), float(ys[top].mean())]
