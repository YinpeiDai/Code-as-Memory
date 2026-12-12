"""RouteStick (RoboMME-Plus) policy: reproduce the stick route shown in the task video.

Observed (training episode 0, attempt 1): the instruction video ('demo' frames) shows
the drawing stick descending from the start pose to a start target disc and then
moving at z~0.07 m between target discs, going around the upright sticks.  At every
target the demo pauses (speed ~0 for several frames).  Retracing the demo route with
a corner-cutting pursuit controller missed a turnaround target by ~11 mm and the
episode failed.  This version therefore:
  * extracts the demonstrated TCP route from the video frames;
  * detects the pause points (targets) in the demo and keeps them as exact vertices;
  * tracks the route with a short-lookahead pursuit that never looks past the next
    target and must reach each target within STOP_TOL before continuing.

Route sources, in order of preference: tcp of demo frames; wrist extrinsic (TCP is
fixed in the wrist-camera frame); front depth tracker (coarse fallback).
"""

TCP_IN_WRIST_CAM = [0.02, 0.0465, 0.114]   # TCP position expressed in the wrist camera frame
FRONT_TIP_BIAS = [0.0045, -0.003]          # mean (estimate - tcp) of depth tracker, metres
WORK_X = [-0.40, 0.20]
WORK_Y = 0.40
MIN_EXTENT = 0.02            # a route must span at least 2 cm
SPACING = 0.002              # resampled route spacing, metres
MERGE_DIST = 0.025           # pauses closer than this belong to the same disc
STOP_SPEED = 0.001           # demo speed (m/frame) below which the stick is pausing
LOW_Z = 0.085                # stops only count at drawing height
LOOKAHEAD = 0.060            # maximum pursuit lookahead along the route, metres
MIN_LOOK = 0.008             # minimum lookahead (unless the next stop is nearer)
DEV_TOL = 0.0025             # lookahead chord may deviate at most this far from the route
MAX_LEAD = 0.050             # commanded target at most this far from tcp
SNAP_MIN = 0.008             # stops farther than this from the nearest detected disc are snapped
SNAP_MAX = 0.030
STOP_ENTER = 0.006           # xy distance to a stop at which the dwell begins
DWELL_DEFAULT = 12           # dwell steps when the demo pause length is unknown
DWELL_EXTRA = 3              # dwell beyond the demo pause length when no red light is seen
DWELL_MAX = 25
DWELL_MIN = 12               # dwell at least this long unless the disc is seen to light
TIP_MARGIN = 0.002           # dip leaves the short stick tip this much above the demo tip height
DIP_MIN = 0.012              # stick-tip height offsets above this are applied as dips at stops
DISC_Z = 0.012               # height of a target disc surface (table at z=0), for red check
RED_WIN = 9                  # px window around the projected disc in the front image
RED_RATIO = 0.35             # lit disc: green and blue below this fraction of red (wood ~0.55)
RED_MIN = 6                  # red pixels that mean the disc is lit (registered)
CONTACT_TILT = 0.012         # rad pitch disturbance treated as contact while dipping
STEP_BUDGET = 1400           # step calls per act (cap 1500)


def _extent(P):
    if len(P) < 2:
        return 0.0
    P = np.asarray(P, dtype=float)
    return float(np.max(np.linalg.norm(P[:, :2] - P[0, :2], axis=1)))


def _route_from_tcp(frames):
    out = []
    for f in frames:
        tcp = getattr(f, "tcp", None)
        if tcp is None:
            continue
        a = np.asarray(tcp, dtype=float).reshape(-1)
        if a.size >= 3 and np.all(np.isfinite(a[:3])):
            out.append(a[:3])
    return out


def _route_from_wrist(frames):
    out = []
    c = np.array(TCP_IN_WRIST_CAM)
    for f in frames:
        E = getattr(f, "wrist_extrinsic", None)
        if E is None:
            continue
        E = np.asarray(E, dtype=float)
        if E.shape[0] < 3 or E.shape[1] < 4 or not np.all(np.isfinite(E)):
            continue
        out.append(E[:3, :3].T @ (c - E[:3, 3]))
    return out


def _cloud(D, K, E):
    H, W = D.shape
    v, u = np.mgrid[0:H, 0:W]
    z = D.astype(float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    C = np.stack([x, y, z], -1).reshape(-1, 3)
    return ((C - E[:3, 3]) @ E[:3, :3]).reshape(H, W, 3)


def _route_from_front_depth(frames):
    fr = [f for f in frames if getattr(f, "front_depth", None) is not None]
    if len(fr) < 5:
        return []
    K = np.asarray(fr[0].front_K, dtype=float)
    E = np.asarray(fr[0].front_extrinsic, dtype=float)
    Ds = np.array([np.asarray(f.front_depth, dtype=float) for f in fr])
    med = np.median(Ds, 0)
    out = []
    for D in Ds:
        P = _cloud(D, K, E)
        m = ((np.abs(D - med) > 15) & (D > 0) & (P[..., 2] > 0.03) & (P[..., 2] < 0.15)
             & (P[..., 0] > WORK_X[0]) & (P[..., 0] < WORK_X[1]) & (np.abs(P[..., 1]) < WORK_Y))
        if m.sum() < 3:
            continue
        zmin = np.percentile(P[..., 2][m], 2)
        sel = m & (P[..., 2] < zmin + 0.012)
        xy = P[sel][:, :2].mean(0) - np.array(FRONT_TIP_BIAS)
        out.append(np.array([xy[0], xy[1], 0.07]))
    if len(out) >= 5:
        A = np.array(out)
        S = A.copy()
        for i in range(len(A)):
            S[i, :2] = np.median(A[max(0, i - 2):i + 3, :2], 0)
        out = list(S)
    return out


def _stop_frames(P):
    """(frame index, pause length) for each pause of the demo stick at drawing height.

    Consecutive pauses closer than MERGE_DIST (e.g. the descent overshoot next to the first
    disc) are merged into the later one, keeping the longer pause length.
    """
    A = np.asarray(P, dtype=float)
    n = len(A)
    if n < 5:
        return []
    v = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - 1), min(n - 1, i + 1)
        v[i] = np.linalg.norm(A[b] - A[a]) / max(1, b - a)
    slow = (v < STOP_SPEED) & (A[:, 2] < LOW_Z)
    runs = []
    i = 0
    while i < n:
        if slow[i]:
            k = i
            while k + 1 < n and slow[k + 1]:
                k += 1
            best = i + int(np.argmin(v[i:k + 1]))
            # pause length: frames within 1 mm of the pause point around this run
            a = best
            while a - 1 >= 0 and np.linalg.norm(A[a - 1] - A[best]) < 0.001:
                a -= 1
            b = best
            while b + 1 < n and np.linalg.norm(A[b + 1] - A[best]) < 0.001:
                b += 1
            runs.append([best, b - a + 1])
            i = k + 1
        else:
            i += 1
    out = []
    for r in runs:
        if out and np.linalg.norm(A[r[0], :2] - A[out[-1][0], :2]) < MERGE_DIST:
            out[-1] = [r[0], max(r[1], out[-1][1])]
        else:
            out.append(r)
    return out


def _resample_seg(A):
    """Resample polyline A (m x 3) at SPACING, keeping both ends exactly."""
    if len(A) < 2:
        return [A[0]]
    seg = np.linalg.norm(np.diff(A, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return [A[0]]
    n = max(2, int(math.ceil(s[-1] / SPACING)) + 1)
    q = np.linspace(0.0, s[-1], n)
    return list(np.stack([np.interp(q, s, A[:, k]) for k in range(3)], 1))


def _build_route(P):
    """Resampled route, indices (into it) of demo pause points, and their pause lengths."""
    A = np.asarray(P, dtype=float)
    sf = _stop_frames(A)
    stops = [r[0] for r in sf]
    plen = {r[0]: r[1] for r in sf}
    marks = sorted(set([0] + stops + [len(A) - 1]))
    route = [A[0]]
    stop_idx = []
    dwell = []
    for a, b in zip(marks[:-1], marks[1:]):
        seg = A[a:b + 1]
        keep = [seg[0]]
        for p in seg[1:-1]:
            if np.linalg.norm(p - keep[-1]) > 0.0005:
                keep.append(p)
        keep.append(seg[-1])
        rs = _resample_seg(np.array(keep))
        for p in rs[1:]:
            if np.linalg.norm(p - route[-1]) > 1e-5:
                route.append(p)
        if b in plen:
            if not stop_idx or stop_idx[-1] != len(route) - 1:
                stop_idx.append(len(route) - 1)
                dwell.append(int(plen[b]))
    end = len(route) - 1
    if not stop_idx or stop_idx[-1] != end:
        stop_idx.append(end)
        dwell.append(DWELL_DEFAULT)
    return [list(map(float, p)) for p in route], stop_idx, dwell


def _row_axis(route, stops):
    """Unit xy direction of the row of target discs (principal axis of the stop points)."""
    R = np.asarray(route, dtype=float)
    pts = []
    for i in stops:
        p = R[int(i), :2]
        if all(np.linalg.norm(p - q) > 0.02 for q in pts):
            pts.append(p)
    if len(pts) < 2:
        return [0.0, 1.0]
    Q = np.array(pts) - np.mean(pts, 0)
    w, V = np.linalg.eigh(Q.T @ Q)
    a = V[:, int(np.argmax(w))]
    return [float(a[0]), float(a[1])]


def perceive_route(obs):
    """Extract the demonstrated route and its pause points from instruction-video frames.

    Returns {"route": [[x,y,z],...] at 2 mm spacing, "stops": [route indices of pauses],
    "source": label, "n_demo": count}.
    """
    demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    if not demo:
        return {"route": [], "stops": [], "dwell": [], "source": "none", "n_demo": 0}
    for name, fn in (("tcp", _route_from_tcp), ("wrist_extrinsic", _route_from_wrist),
                     ("front_depth", _route_from_front_depth)):
        P = fn(demo)
        if len(P) >= 2 and _extent(P) >= MIN_EXTENT:
            Z = np.array(P)
            if not (np.all(Z[:, 2] > 0.02) and np.all(Z[:, 2] < 0.6)):
                continue
            route, stops, dwell = _build_route(P)
            return {"route": route, "stops": stops, "dwell": dwell, "source": name,
                    "n_demo": len(demo)}
    return {"route": [], "stops": [], "dwell": [], "source": "none", "n_demo": len(demo)}


STICK_NEAR = 0.2             # wrist-depth pixels nearer than this (m) at the high start pose are the stick
TIP_FRAC = 0.005             # deepest fraction of stick pixels averaged as its far end
MIN_STICK_PX = 30


def _stick_tip_offset(frame):
    """Stick far-end minus TCP, in the wrist-camera frame (m), from one wrist RGB-D frame."""
    D = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    tcp = getattr(frame, "tcp", None)
    if D is None or K is None or E is None or tcp is None:
        return None
    D = np.asarray(D, dtype=float) / 1000.0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    m = (D > 0.005) & (D < STICK_NEAR)
    if int(m.sum()) < MIN_STICK_PX:
        return None
    v, u = np.where(m)
    z = D[v, u]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    n = max(4, int(len(z) * TIP_FRAC))
    order = np.argsort(-z)[:n]
    tip = np.array([x[order].mean(), y[order].mean(), z[order].mean()])
    t = np.asarray(tcp, dtype=float).reshape(-1)[:3]
    tcp_cam = E[:3, :3] @ t + E[:3, 3]
    return tip - tcp_cam, E[:3, :3]


def perceive_stick_offset(obs):
    """World offset (m) to add to the TCP to get the execution stick tip, relative to the demo stick.

    Compares the wrist-depth stick far end in the first demo frame with the current execution
    frame (both normally at the same high start pose).  Returns {"offset": [dx,dy,dz],
    "demo_tip_cam": [...], "exec_tip_cam": [...], "ok": bool}.  The policy commands
    TCP = demo_route - offset so the actual stick tip retraces the demonstrated tip path.
    """
    demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    ex = [f for f in obs.frames if getattr(f, "phase", "") != "demo"]
    if not demo or not ex:
        return {"offset": [0.0, 0.0, 0.0], "ok": False}
    a = _stick_tip_offset(demo[0])
    b = _stick_tip_offset(ex[-1])
    if a is None or b is None:
        return {"offset": [0.0, 0.0, 0.0], "ok": False}
    dc = b[0] - a[0]
    dw = b[1].T @ dc
    if float(np.linalg.norm(dw)) < 0.004 or float(np.linalg.norm(dw)) > 0.15:
        dw = np.zeros(3)
    return {"offset": [float(q) for q in dw], "demo_tip_cam": [float(q) for q in a[0]],
            "exec_tip_cam": [float(q) for q in b[0]], "ok": True}


OBJ_X = [-0.45, 0.25]        # table work area for object detection (world, m)
OBJ_Y = 0.45
DISC_BAND = [0.006, 0.025]   # disc points (discs ~16 mm tall)
UPRIGHT_MIN_Z = 0.035        # upright stick points
UPRIGHT_MIN_PTS = 100
CELL = 0.01                  # clustering grid
LAYOUT_MAX_RES = 0.015       # max residual (m) of an accepted similarity fit


def _front_points(frame):
    D = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if D is None or K is None or E is None:
        return None
    P = _cloud(np.asarray(D, dtype=float), np.asarray(K, dtype=float),
               np.asarray(E, dtype=float)).reshape(-1, 3)
    ok = ((np.asarray(D).reshape(-1) > 0) & (P[:, 0] > OBJ_X[0]) & (P[:, 0] < OBJ_X[1])
          & (np.abs(P[:, 1]) < OBJ_Y) & (P[:, 2] > DISC_BAND[0]) & (P[:, 2] < 0.3))
    return P[ok]


def _grid_clusters(Q, min_pts):
    """Connected components of occupied CELL x CELL grid cells; returns [(centroid, count)]."""
    if Q is None or len(Q) == 0:
        return []
    ij = np.floor(Q[:, :2] / CELL).astype(int)
    keys, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    index = {}
    for n in range(len(keys)):
        index[(int(keys[n, 0]), int(keys[n, 1]))] = n
    label = [-1] * len(keys)
    nl = 0
    for n in range(len(keys)):
        if label[n] >= 0:
            continue
        stack = [n]
        label[n] = nl
        while stack:
            c = stack.pop()
            a, b = int(keys[c, 0]), int(keys[c, 1])
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    m = index.get((a + da, b + db))
                    if m is not None and label[m] < 0:
                        label[m] = nl
                        stack.append(m)
        nl += 1
    lab = np.asarray(label)[inv]
    out = []
    for q in range(nl):
        sel = lab == q
        cnt = int(sel.sum())
        if cnt >= min_pts:
            out.append((Q[sel].mean(0), cnt))
    return out


def _objects(frame):
    """(discs [n,2], uprights [m,2]) xy centroids seen by the front depth camera."""
    P = _front_points(frame)
    if P is None:
        return None, None
    up = [c for c, n in _grid_clusters(P[P[:, 2] > UPRIGHT_MIN_Z], UPRIGHT_MIN_PTS)]
    low = P[(P[:, 2] > DISC_BAND[0]) & (P[:, 2] < DISC_BAND[1])]
    discs = []
    for c, n in _grid_clusters(low, 8):
        if all(float(np.linalg.norm(c[:2] - u[:2])) > 0.02 for u in up):
            discs.append(c[:2])
    U = np.array([u[:2] for u in up]) if up else np.zeros((0, 2))
    return (np.array(discs) if discs else np.zeros((0, 2))), U


def _order_along(A):
    if len(A) < 2:
        return A
    c = A.mean(0)
    w, V = np.linalg.eigh((A - c).T @ (A - c))
    ax = V[:, int(np.argmax(w))]
    if ax[1] < 0:
        ax = -ax
    return A[np.argsort((A - c) @ ax)]


def _fit_similarity(A, B):
    ca, cb = A.mean(0), B.mean(0)
    A0, B0 = A - ca, B - cb
    U, S, Vt = np.linalg.svd(B0.T @ A0)
    d = 1.0 if float(np.linalg.det(U @ Vt)) >= 0 else -1.0
    Dm = np.diag([1.0, d])
    Rm = U @ Dm @ Vt
    s = float((S * np.diag(Dm)).sum() / max(1e-12, float((A0 ** 2).sum())))
    t = cb - s * (Rm @ ca)
    res = np.linalg.norm((s * (Rm @ A.T)).T + t - B, axis=1)
    return s, Rm, t, float(res.max())


def perceive_layout(obs):
    """Similarity map (scale, rotation, shift) from the demo scene to the execution scene.

    Discs and upright sticks are found in front depth of the first demo frame and of the current
    execution frame, ordered along the row and matched; returns {"layout": [s, angle, tx, ty],
    "ok": bool, "res_mm": residual, "n": [discs, uprights], "discs": exec disc xy,
    "uprights": exec upright xy}.  Identity when detection or matching fails.
    """
    demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    ex = [f for f in obs.frames if getattr(f, "phase", "") != "demo"]
    ident = {"layout": [1.0, 0.0, 0.0, 0.0], "ok": False, "res_mm": -1, "n": [0, 0],
             "discs": [], "uprights": []}
    if not demo or not ex:
        return ident
    d0, u0 = _objects(demo[0])
    d1, u1 = _objects(ex[-1])
    if d0 is None or d1 is None:
        return ident
    ident["discs"] = [[float(p[0]), float(p[1])] for p in d1]
    ident["uprights"] = [[float(p[0]), float(p[1])] for p in u1]
    A, B = [], []
    if len(d0) == len(d1) and len(d0) >= 2:
        A.append(_order_along(d0))
        B.append(_order_along(d1))
    if len(u0) == len(u1) and len(u0) >= 2:
        A.append(_order_along(u0))
        B.append(_order_along(u1))
    if not A or sum(len(a) for a in A) < 3:
        return ident
    A = np.vstack(A)
    B = np.vstack(B)
    s, Rm, t, res = _fit_similarity(A, B)
    ident["n"] = [int(len(d1)), int(len(u1))]
    ident["res_mm"] = round(res * 1000, 1)
    if res > LAYOUT_MAX_RES or not (0.7 < s < 1.4):
        return ident
    ident["layout"] = [float(s), float(math.atan2(Rm[1, 0], Rm[0, 0])), float(t[0]), float(t[1])]
    ident["ok"] = True
    return ident


def _apply_layout(route, layout):
    R = np.asarray(route, dtype=float).copy()
    if not layout or len(layout) != 4 or len(R) == 0:
        return R
    s, a, tx, ty = [float(v) for v in layout]
    c, sn = math.cos(a), math.sin(a)
    x = R[:, 0].copy()
    y = R[:, 1].copy()
    R[:, 0] = s * (c * x - sn * y) + tx
    R[:, 1] = s * (sn * x + c * y) + ty
    return R


DRAW_TIP_MARGIN = 0.004      # short stick: tip this much above the demo tip (drawing needs tip < ~0.079 m)


def _act_offset(off):
    """Offset passed to the follower: xy part only when the route was already lowered."""
    o = list(off or [0.0, 0.0, 0.0])
    if len(o) != 3:
        return [0.0, 0.0, 0.0]
    if float(o[2]) > DIP_MIN:
        o[2] = 0.0
    return [float(v) for v in o]


def _lower_for_stick(route, stops, off):
    """Short stick (offset z > DIP_MIN): lower the drawing part of the route (from the first stop)
    so the real tip draws continuously DRAW_TIP_MARGIN above the demo tip height; the approach
    before the first stop stays at demo height (the drop happens vertically at the first disc)."""
    R = np.asarray(route, dtype=float).copy()
    if off is None or len(off) != 3 or float(off[2]) <= DIP_MIN or len(R) == 0 or not stops:
        return R
    i0 = int(stops[0])
    low = float(off[2]) - DRAW_TIP_MARGIN
    R[i0:, 2] = R[i0:, 2] - low
    return R


HAND_HALF_NARROW = 0.04      # hand footprint half extents (m) around the TCP, from contacts R003/R008
HAND_HALF_WIDE = 0.08
UPRIGHT_R = 0.02             # upright half size used for clearance
UPRIGHT_BIAS_X = 0.008       # front-depth upright centroids are biased toward the camera (+x)
TILT_MAX = 0.0               # rad; DISABLED (R009: 0.70 tilt drove the wrist into an upright). Max tilt about the hand narrow axis
TILT_RAMP = 0.03             # m of wide-axis overlap over which the tilt ramps to TILT_MAX
TILT_SMOOTH = 25             # route points (2 mm) of smoothing half window
DEMO_TIP_ABOVE_TCP = 0.0016  # demo stick tip measured 1.6 mm above the TCP


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_axis(u, a):
    u = np.asarray(u, dtype=float)
    u = u / max(1e-12, float(np.linalg.norm(u)))
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def _euler_sxyz(R, ref):
    pitch = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    out = [roll, pitch, yaw]
    for q in (0, 2):
        while out[q] - ref[q] > math.pi:
            out[q] -= 2 * math.pi
        while out[q] - ref[q] < -math.pi:
            out[q] += 2 * math.pi
    return out


def _plan_tilts(route, stops, uprights, hand_yaw):
    """Per-route-point tilt (rad, about the hand narrow axis) for the short-stick drawing part.

    With the hand yawed to `hand_yaw` (world angle of the hand x axis), an upright within the
    footprint along the wide axis gets the facing side lifted by tilting (negative angle lifts
    the +y side).  Zero tilt where no upright is near.
    """
    R = np.asarray(route, dtype=float)
    N = len(R)
    th = np.zeros(N)
    if N == 0 or not uprights or not stops:
        return [0.0] * N
    U = np.asarray(uprights, dtype=float).reshape(-1, 2) - np.array([UPRIGHT_BIAS_X, 0.0])
    hx = np.array([math.cos(hand_yaw), math.sin(hand_yaw)])
    hy = np.array([hx[1], -hx[0]])   # hand y = Rz(yaw) Rx(pi) e_y = (sin, -cos): hx rotated -90 deg
    i0 = int(stops[0])
    for i in range(i0, N):
        d = U - R[i, :2]
        dn = d @ hx
        dw = d @ hy
        best = 0.0
        for q in range(len(U)):
            if abs(float(dn[q])) < HAND_HALF_NARROW + UPRIGHT_R:
                ov = HAND_HALF_WIDE + UPRIGHT_R - abs(float(dw[q]))
                if ov > 0:
                    need = min(1.0, ov / TILT_RAMP) * TILT_MAX
                    val = -need if dw[q] > 0 else need
                    if abs(val) > abs(best):
                        best = val
        th[i] = best
    sm = th.copy()
    for i in range(i0, N):
        a, b = max(i0, i - TILT_SMOOTH), min(N, i + TILT_SMOOTH + 1)
        w = th[a:b]
        k = int(np.argmax(np.abs(w)))
        sm[i] = float(w[k]) if abs(float(w[k])) > 0 else 0.0
    out = sm.copy()
    for i in range(i0, N):
        a, b = max(i0, i - TILT_SMOOTH), min(N, i + TILT_SMOOTH + 1)
        out[i] = float(np.mean(sm[a:b]))
    return [float(v) for v in out]


def _parse_last(last):
    """(progress, finished) from the previous act outcome (dict or JSON text)."""
    if isinstance(last, dict):
        p = last.get("progress")
        return (int(p) if isinstance(p, (int, float)) else None), bool(last.get("finished"))
    if not isinstance(last, str) or '"progress"' not in last:
        return None, False
    i = last.find('"progress"') + len('"progress"')
    rest = last[i:].lstrip(" :")
    num = ""
    for ch in rest:
        if ch.isdigit():
            num += ch
        else:
            break
    fin = ('"finished": true' in last) or ('"finished":true' in last)
    return (int(num) if num else None), fin


def _hand_yaw(obs, route, stops, offset):
    """(yaw_delta, wide_axis) turning the wrist-camera x axis (wide hand axis) across the disc row.

    Only used when the stick tip must dip (offset z > DIP_MIN); otherwise (0, None).
    """
    if offset is None or len(offset) != 3 or float(offset[2]) <= DIP_MIN or not stops:
        return 0.0, None
    E = getattr(obs.current, "wrist_extrinsic", None)
    if E is None:
        return 0.0, None
    E = np.asarray(E, dtype=float)
    c = E[0, :2]
    if float(np.linalg.norm(c)) < 1e-6:
        return 0.0, None
    c = c / float(np.linalg.norm(c))
    row = _row_axis(route, stops)
    n = np.array([-row[1], row[0]])
    ang = math.atan2(float(c[0] * n[1] - c[1] * n[0]), float(c @ n))
    while ang > math.pi / 2:
        ang -= math.pi
    while ang < -math.pi / 2:
        ang += math.pi
    return float(ang), [float(n[0]), float(n[1])]


def perceive_decide(obs, goal, memory, last):
    """Extract the video route once, follow it target by target from stored progress, then hold.

    Memory: route (positions, demo route mapped into the execution layout), stops (route indices
    of demo pauses), dwell (demo pause lengths), source (label), tip_offset (stick-tip shift exec
    vs demo), layout ([scale, angle, tx, ty, ok, residual_mm] demo->exec similarity), discs
    (execution disc xy centroids), yaw_delta (hand rotation for dips),
    wide_axis (desired wide hand axis), progress, follow_calls, done.
    """
    mem = dict(memory)
    for k in ("route", "stops", "dwell", "source", "tip_offset", "layout", "discs", "tilts",
              "stick_vec", "base_rpy", "yaw_delta", "wide_axis",
              "progress", "follow_calls", "done"):
        mem.setdefault(k, None)
    if mem["route"] is None:
        mem["tip_offset"] = perceive_stick_offset(obs)["offset"]
        r = perceive_route(obs)
        lay = perceive_layout(obs)
        mem["discs"] = lay["discs"] if lay["ok"] or lay["discs"] else []
        mem["layout"] = list(lay["layout"]) + [1.0 if lay["ok"] else 0.0, float(lay["res_mm"])]
        route = _apply_layout(r["route"], lay["layout"]) if r["route"] else np.zeros((0, 3))
        route = _lower_for_stick(route, r["stops"], mem["tip_offset"])
        mem["route"] = [[float(q) for q in p] for p in route]
        mem["stops"] = r["stops"]
        mem["dwell"] = r["dwell"]
        mem["source"] = r["source"]
        yd, wa = _hand_yaw(obs, mem["route"], r["stops"], mem["tip_offset"])
        mem["yaw_delta"] = yd
        mem["wide_axis"] = wa if wa is not None else [0.0, 0.0]
        t0 = np.asarray(obs.current.tcp, dtype=float).reshape(-1)
        mem["base_rpy"] = [float(t0[3]), float(t0[4]), float(t0[5]) + float(yd)]
        mem["tilts"] = []
        mem["stick_vec"] = [0.0, 0.0, 0.0]
        off = mem["tip_offset"] or [0.0, 0.0, 0.0]
        if wa is not None and float(off[2]) > DIP_MIN and lay["uprights"]:
            yaw0 = float(np.asarray(obs.current.tcp, dtype=float).reshape(-1)[5])
            # hand x axis world angle after the yaw: hand x = world x rotated by yaw
            hx = yaw0 + yd
            mem["tilts"] = _plan_tilts(mem["route"], r["stops"], lay["uprights"], hx)
            mem["stick_vec"] = [float(off[0]), float(off[1]), float(off[2]) + DEMO_TIP_ABOVE_TCP]
        mem["progress"] = 0
        mem["follow_calls"] = 0
        mem["done"] = False
    prog, fin = _parse_last(last)
    if prog is not None:
        mem["progress"] = prog
    if fin:
        mem["done"] = True
    route = mem["route"] or []
    calls = int(mem["follow_calls"] or 0)
    if len(route) >= 2 and not mem["done"] and calls < 6:
        mem["follow_calls"] = calls + 1
        wa = mem["wide_axis"]
        if not wa or (abs(wa[0]) + abs(wa[1])) < 1e-6:
            wa = None
        return {"memory": mem, "act": {"tool": "act_follow_route",
                                       "args": {"route": route, "stops": list(mem["stops"] or []),
                                                "start": int(mem["progress"] or 0),
                                                "offset": _act_offset(mem["tip_offset"]),
                                                "dwell": list(mem["dwell"] or []),
                                                "yaw_delta": float(mem["yaw_delta"] or 0.0),
                                                "wide_axis": wa,
                                                "discs": mem["discs"] or [],
                                                "tilts": list(mem["tilts"] or []),
                                                "stick_vec": list(mem["stick_vec"] or [0.0, 0.0, 0.0]),
                                                "base_rpy": mem["base_rpy"]}}}
    mem["done"] = True
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


def _cmd(robot, p, rpy):
    """One absolute TCP step.  A recoverable motion error (e.g. unreachable target) is ignored so
    the follower keeps its progress; episode end propagates (it is not an Exception)."""
    try:
        robot.step(float(p[0]), float(p[1]), float(p[2]), float(rpy[0]), float(rpy[1]),
                   float(rpy[2]), -1.0)
    except Exception:
        pass
    return np.asarray(robot.now().tcp, dtype=float).reshape(-1)


def _lookahead(R, s, j, nxt):
    """Furthest route index k<=nxt within LOOKAHEAD whose chord from R[j] stays within DEV_TOL."""
    k = j
    while k < nxt and s[k + 1] - s[j] <= LOOKAHEAD:
        c = k + 1
        if s[c] - s[j] > MIN_LOOK and c - j >= 2:
            a = R[j]
            d = R[c] - a
            L = float(np.linalg.norm(d))
            if L > 1e-9:
                u = d / L
                Q = R[j + 1:c] - a
                perp = Q - np.outer(Q @ u, u)
                if float(np.max(np.linalg.norm(perp, axis=1))) > DEV_TOL:
                    break
        k = c
    if k == j and j < nxt:
        k = j + 1
    return k


def _red_near(frame, p):
    """Count saturated-red pixels in the front image within RED_WIN px of world point p."""
    rgb = getattr(frame, "front_rgb", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if rgb is None or K is None or E is None:
        return -1
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    c = E[:3, :3] @ np.asarray(p, dtype=float) + E[:3, 3]
    if c[2] <= 0.05:
        return -1
    uv = K @ c
    u, v = int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))
    img = np.asarray(rgb)
    H, W = img.shape[0], img.shape[1]
    a, b = max(0, v - RED_WIN), min(H, v + RED_WIN + 1)
    l, r = max(0, u - RED_WIN), min(W, u + RED_WIN + 1)
    if a >= b or l >= r:
        return -1
    w = img[a:b, l:r].astype(int)
    r = np.maximum(w[..., 0], 1)
    red = (w[..., 0] > 120) & (w[..., 1] < RED_RATIO * r) & (w[..., 2] < RED_RATIO * r)
    return int(red.sum())


def _rpy_of(tcp):
    return np.asarray(tcp, dtype=float).reshape(-1)[3:6].copy()


def _tilted(R, tl, rpy, sv):
    """Tilted TCP route and per-point rpy keeping the real stick tip on the untilted route."""
    Rb = _rz(float(rpy[2])) @ _ry(float(rpy[1])) @ _rx(float(rpy[0]))
    vh = Rb.T @ np.asarray(sv, dtype=float)
    u = Rb[:, 0]
    Rt = np.asarray(R, dtype=float).copy()
    RP = np.tile(np.asarray(rpy, dtype=float), (len(Rt), 1))
    for i in range(len(Rt)):
        a = float(tl[i])
        if abs(a) < 1e-4:
            continue
        Rk = _rot_axis(u, a) @ Rb
        Rt[i] = Rt[i] + (Rb - Rk) @ vh
        RP[i] = _euler_sxyz(Rk, rpy)
    return Rt, RP


def act_follow_route(robot, route, stops=None, start=0, offset=None, dwell=None, yaw_delta=0.0,
                     wide_axis=None, discs=None, tilts=None, stick_vec=None, base_rpy=None):
    """Track route ([[x,y,z],...]) from index `start`, stopping and dwelling at each index in `stops`.

    `offset` (world, m) = execution stick tip minus demo stick tip relative to the TCP.  Its xy part
    shifts the whole path; a positive z part (shorter stick) is applied only as a vertical dip at
    each stop (descend, dwell, rise) so the hand stays at demo height between stops.  While dipping,
    a stalled descent (contact) stops the dip.  `yaw_delta` (rad) rotates the hand about the
    vertical for the whole route (used with dips so the wide hand axis is across the row);
    `wide_axis` [ax, ay] is the desired world direction of the wrist-camera x axis (sign checked).
    `dwell`: per-stop maximum dwell steps (demo pause lengths); the dwell ends early once the disc
    under the stop turns red in the front camera.  `discs`: execution disc xy centroids; a stop
    between SNAP_MIN and SNAP_MAX from a disc is moved onto that disc for the dwell.  `base_rpy`: hand orientation
    chosen at the first decision (so resumed calls do not re-add yaw_delta).  `tilts`
    (rad per route point) tilt the hand about its narrow axis keeping the real stick tip (TCP +
    `stick_vec` at the base orientation) on the route; the tilt convention is verified from the
    wrist camera and tilting is disabled if it does not match.  Returns progress/finished and logs.
    """
    R0 = np.asarray(route, dtype=float)
    off = np.zeros(3)
    if offset is not None and len(offset) == 3:
        off = np.asarray(offset, dtype=float)
    drop = float(off[2]) - TIP_MARGIN if off[2] > DIP_MIN else 0.0
    shift = off.copy()
    if drop > 0:
        shift[2] = 0.0
    R = R0 - shift[None, :]
    N = len(R)
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    rpy = tcp[3:6].copy()
    if base_rpy is not None and len(base_rpy) == 3:
        rpy = np.asarray(base_rpy, dtype=float).copy()   # orientation fixed at the first decision
        rpy0 = rpy.copy()
        rpy0[2] = rpy[2] - float(yaw_delta or 0.0)
    else:
        rpy0 = rpy.copy()
        rpy[2] = rpy0[2] + float(yaw_delta or 0.0)
    Rtip = R.copy()
    RP = np.tile(rpy, (N, 1))
    tl = list(tilts or [])
    tilt_on = (len(tl) == N and N > 0 and stick_vec is not None and len(stick_vec) == 3
               and max(abs(float(v)) for v in tl) > 1e-3)
    if tilt_on:
        R, RP = _tilted(Rtip, tl, rpy, stick_vec)
    tilt_checked = not tilt_on
    tilt_n = 0
    seg = np.linalg.norm(np.diff(R, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    stops = [int(i) for i in (stops or []) if 0 <= int(i) < N]
    dw = list(dwell or [])
    dmap = {}
    for q, i in enumerate(stops):
        dmap[i] = int(dw[q]) if q < len(dw) else DWELL_DEFAULT
    if (N - 1) not in dmap:
        dmap[N - 1] = DWELL_DEFAULT
    stops = sorted(dmap)
    j = max(0, min(int(start), N - 1))
    steps = 0
    log = []
    yaw_checked = not (abs(float(yaw_delta or 0.0)) > 1e-3 and wide_axis is not None)
    # gradual approach to the start/resume point if far from it
    while steps < 300 and np.linalg.norm(tcp[:3] - R[j]) > 0.006:
        d = R[j] - tcp[:3]
        L = np.linalg.norm(d)
        tgt = tcp[:3] + d * min(1.0, MAX_LEAD / max(L, 1e-9))
        tcp = _cmd(robot, tgt, RP[j])
        steps += 1
    pending = [k for k in stops if k > j]
    stall = 0
    best = 1e9
    while steps < STEP_BUDGET and pending:
        if not yaw_checked and steps >= 12:
            E = np.asarray(robot.now().wrist_extrinsic, dtype=float)
            ax = E[0, :2] / max(1e-9, float(np.linalg.norm(E[0, :2])))
            wa = np.asarray(wide_axis, dtype=float)
            if abs(float(ax @ wa)) < math.cos(math.radians(25.0)):
                rpy[2] = rpy0[2] - float(yaw_delta)
                log.append("yaw_flip")
                R = Rtip.copy()
                RP = np.tile(rpy, (N, 1))
                tilt_checked = True
                seg = np.linalg.norm(np.diff(R, axis=0), axis=1)
                s = np.concatenate([[0.0], np.cumsum(seg)])
            yaw_checked = True
        if not tilt_checked and tilt_n >= 6:
            E = np.asarray(robot.now().wrist_extrinsic, dtype=float)
            q = RP[min(N - 1, j)]
            Rk = _rz(float(q[2])) @ _ry(float(q[1])) @ _rx(float(q[0]))
            ang = math.acos(max(-1.0, min(1.0, float(E[2, :3] @ Rk[:, 2]))))
            log.append({"tilt_check_deg": round(math.degrees(ang), 1)})
            if ang > 0.15:
                R = Rtip.copy()
                RP = np.tile(rpy, (N, 1))
                seg = np.linalg.norm(np.diff(R, axis=0), axis=1)
                s = np.concatenate([[0.0], np.cumsum(seg)])
                log.append("tilt_off")
            tilt_checked = True
        nxt = pending[0]
        hi = min(nxt + 1, j + 30)
        dist = np.linalg.norm(R[j:hi] - tcp[:3], axis=1)
        j = max(j, j + int(np.argmin(dist)))
        k = _lookahead(R, s, j, nxt)
        de = float(np.linalg.norm(tcp[:2] - R[nxt, :2]))
        dz = abs(float(tcp[2] - R[nxt, 2]))
        if k >= nxt and de < STOP_ENTER and dz < 0.006:
            # at the stop: dip (if needed), dwell until the disc lights, rise
            goal = R[nxt].copy()
            tip = Rtip[nxt].copy()
            if discs:
                Dx = np.asarray(discs, dtype=float).reshape(-1, 2)
                dd = np.linalg.norm(Dx - tip[:2], axis=1)
                q = int(np.argmin(dd))
                if SNAP_MIN < float(dd[q]) < SNAP_MAX:
                    dlt = Dx[q] - tip[:2]
                    goal[:2] = goal[:2] + dlt
                    tip[:2] = tip[:2] + dlt
            goal_low = goal.copy()
            goal_low[2] = goal[2] - drop
            disc = tip.copy()
            disc[2] = DISC_Z
            floor = goal_low[2]
            maxd = max(DWELL_MIN, min(DWELL_MAX, dmap.get(nxt, DWELL_DEFAULT) + DWELL_EXTRA))
            n_in = 0
            lit = 0
            red_after = -1
            zs = []
            contact = False
            while steps < STEP_BUDGET and n_in < maxd + 40:
                tg = goal.copy()
                tg[2] = max(floor, goal_low[2])
                d = tg - tcp[:3]
                L = float(np.linalg.norm(d))
                if L > MAX_LEAD:
                    tg = tcp[:3] + d * (MAX_LEAD / L)
                tcp = _cmd(robot, tg, RP[nxt])
                steps += 1
                zs.append(float(tcp[2]))
                low_ok = ((tcp[2] - max(floor, goal_low[2])) < 0.004
                          and float(np.linalg.norm(tcp[:2] - goal[:2])) < STOP_ENTER)
                if drop > 0 and not contact and len(zs) >= 3:
                    ang = max(abs(((float(tcp[3] - rpy[0]) + math.pi) % (2 * math.pi)) - math.pi),
                              abs(((float(tcp[4] - rpy[1]) + math.pi) % (2 * math.pi)) - math.pi))
                    moved = zs[-3] - zs[-1]
                    if (not low_ok and moved < 0.001) or ang > CONTACT_TILT:
                        contact = True
                        floor = float(tcp[2]) + 0.006
                if low_ok or contact:
                    n_in += 1
                rn = _red_near(robot.now(), disc)
                if rn >= RED_MIN:
                    lit += 1
                    if red_after < 0:
                        red_after = n_in
                if lit >= 2 or n_in >= maxd:
                    break
            log.append({"i": nxt, "dwell": n_in, "red_at": red_after, "contact": contact,
                        "zmin": round(min(zs) if zs else 0.0, 4)})
            # rise back to route height before moving on
            while drop > 0 and steps < STEP_BUDGET and tcp[2] < goal[2] - 0.006:
                tg = goal.copy()
                d = tg - tcp[:3]
                L = float(np.linalg.norm(d))
                if L > MAX_LEAD:
                    tg = tcp[:3] + d * (MAX_LEAD / L)
                tcp = _cmd(robot, tg, RP[nxt])
                steps += 1
            j = nxt
            pending = pending[1:]
            stall = 0
            best = 1e9
            continue
        if k >= nxt:
            dd = de + dz
            if dd < best - 1e-4:
                best = dd
                stall = 0
            else:
                stall += 1
            if stall > 30:
                log.append({"i": nxt, "skipped_mm": round(de * 1000, 1)})
                j = nxt
                pending = pending[1:]
                stall = 0
                best = 1e9
                continue
        tgt = R[k].copy()
        d = tgt - tcp[:3]
        L = np.linalg.norm(d)
        if L > MAX_LEAD:
            tgt = tcp[:3] + d * (MAX_LEAD / L)
        tcp = _cmd(robot, tgt, RP[k])
        steps += 1
        if not tilt_checked and abs(float(tl[k])) > 0.25:
            tilt_n += 1
    return {"progress": int(j), "finished": bool(not pending), "steps": steps,
            "log": log[:30]}


def act_hold(robot, steps=40):
    """Hold the current pose for `steps` control steps (after the route is done)."""
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    n = 0
    for _ in range(int(steps)):
        _cmd(robot, tcp[:3], tcp[3:6])
        n += 1
    return {"held": n}
