"""InsertPeg policy (RoboMME-Plus): follow the demonstrated path, but re-locate the hole.

Plus evidence (attempt R001): objects start where the video shows them, yet the hole
opening on the box face sat ~8 mm laterally / ~7.5 mm lower than in the video, so pure
replay jammed. The policy measures the hole edges in the wrist RGB-D on demo frames and
execution frames at the same standoff and shifts the insertion path by the difference.

Original notes (regular RoboMME):

Evidence (25 assigned recordings): the execution scene is reset to exactly the
same configuration as the instruction video, and the expert execution repeats
the demo trajectory (TCP deviation <= 5.6 cm max, typically < 1 mm).  The
policy therefore reconstructs the demonstrated TCP path (from the demo frames'
tcp, or from the wrist-camera extrinsic through a fixed hand-eye transform)
and the grasp moment (finger widths), then tracks that path with a small
velocity lead and a final push along the demonstrated insertion direction.
"""

# Hand-eye: wrist camera pose expressed in the TCP frame (derived from recordings,
# std 0 over all 25 episodes).  cam_R_in_tcp maps camera axes to TCP axes.
_CAM_OFF = [0.0465, -0.0200, -0.0674]
_CAM_R = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
_OPEN_W = 0.04          # finger width when open
_CLOSE_THR = 0.03       # finger width below which the demo gripper is closed
_LEAD = 0.5             # velocity lead fitted on expert commands vs measured tcp
_PUSH_EXTRA = 0.08     # extra push beyond the demonstrated end (m)
_PUSH_STEP = 0.001      # push increment per control step (m)
_STALL_LAG = 0.0025     # along-axis command lead that counts as blocked (m)
_STALL_N = 2            # consecutive blocked steps before easing off
_SPIRAL_PITCH = 0.0006  # spiral search: radial growth per turn (m)
_SPIRAL_RMAX = 0.003    # spiral search radius (m)
_SPIRAL_DS = 0.00018    # spiral path length per step (m)
_PRESS = 0.0012         # commanded overlap past the contact during the search (m)
_ENTER = 0.001          # along-axis advance past contact that counts as entering the hole (m)


def _rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _R_to_rpy(R):
    p = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    r = math.atan2(float(R[2, 1]), float(R[2, 2]))
    y = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [r, p, y]


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _tcp_from_wrist_extrinsic(E):
    """World TCP pose [x,y,z,r,p,y] from a 3x4 world-to-wrist-camera matrix."""
    E = np.asarray(E, dtype=float)
    Rw, tw = E[:, :3], E[:, 3]
    Rc = Rw.T
    pc = -Rw.T @ tw
    Rt = Rc @ np.array(_CAM_R).T
    pt = pc - Rt @ np.array(_CAM_OFF)
    return [float(pt[0]), float(pt[1]), float(pt[2])] + _R_to_rpy(Rt)


def _frame_pose(f, source):
    if source == "tcp":
        v = getattr(f, "tcp", None)
        if v is None:
            return None
        v = np.asarray(v, dtype=float).ravel()
        if v.size < 6 or not np.isfinite(v[:6]).all():
            return None
        return [float(x) for x in v[:6]]
    E = getattr(f, "wrist_extrinsic", None)
    if E is None:
        return None
    E = np.asarray(E, dtype=float)
    if E.shape != (3, 4) or not np.isfinite(E).all():
        return None
    return _tcp_from_wrist_extrinsic(E)


def _finger(f):
    v = getattr(f, "fingers", None)
    if v is None:
        return None
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0 or not np.isfinite(v).all():
        return None
    return float(np.mean(v))


def _unwrap_rows(P):
    P = np.array(P, dtype=float)
    for k in (3, 4, 5):
        for i in range(1, len(P)):
            P[i, k] = P[i - 1, k] + _wrap(P[i, k] - P[i - 1, k])
    return P


def _build_reference(demo_frames):
    """Per-control-step reference [x,y,z,r,p,y,closed] and close index from demo frames."""
    for source in ("tcp", "wrist"):
        rows = []
        for f in demo_frames:
            pose = _frame_pose(f, source)
            if pose is None:
                continue
            rows.append((int(f.step), pose, _finger(f)))
        if len(rows) < 10:
            continue
        rows.sort(key=lambda r: r[0])
        steps, poses, fing = [], [], []
        for s, p, w in rows:
            if steps and s == steps[-1]:
                continue
            steps.append(s); poses.append(p); fing.append(w)
        P = _unwrap_rows(poses)
        travel = float(np.sum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)))
        if travel < 0.05:
            continue                    # no informative motion in this source
        st = np.array(steps, dtype=float)
        grid = np.arange(st[0], st[-1] + 1.0)
        Q = np.stack([np.interp(grid, st, P[:, k]) for k in range(6)], 1)
        if all(w is not None for w in fing):
            W = np.interp(grid, st, np.array(fing, dtype=float))
            idx = [i for i in range(len(W)) if W[i] < _CLOSE_THR]
            close = idx[0] if idx else -1
        else:
            close = -1
        if close < 0:
            # no finger evidence: grasp at the first lowest-z dwell in the first half
            half = max(2, len(Q) // 2)
            close = int(np.argmin(Q[:half, 2])) + 3
        ref = []
        for i in range(len(Q)):
            ref.append([float(v) for v in Q[i]] + [1.0 if i >= close else 0.0])
        return {"source": source, "ref": ref, "close": int(close), "travel": travel}
    return None


def _push_plan(ref):
    """Final insertion push: (unit xy direction, low-segment start index, insertion z).

    The demonstrated insertion happens after the last transport (z > 0.1 m) and
    descent; the peg slides along the gripper's yaw axis, the sign is taken from
    the demonstrated low-height displacement."""
    P = _unwrap_rows([r[:6] for r in ref])
    n = len(P)
    hi = [i for i in range(n) if P[i, 2] > 0.1]
    k = hi[-1] if hi else 0
    low = P[k:, 2]
    zmin = float(np.min(low))
    j = k
    while j < n - 1 and P[j, 2] > zmin + 0.006:
        j += 1
    zins = float(np.median(P[j:min(n, j + 10), 2]))
    yaw = float(P[j, 5])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    disp = P[-1, :2] - P[j, :2]
    if float(np.linalg.norm(disp)) < 0.01:
        return None, j, zins
    sgn = 1.0 if float(disp @ u) >= 0 else -1.0
    return [float(sgn * u[0]), float(sgn * u[1])], int(j), zins


def _cmd(robot, pose, grip, stats):
    try:
        return robot.step(pose[0], pose[1], pose[2], pose[3], pose[4], pose[5], grip)
    except Exception as e:     # IK/motion rejection; EpisodeEnd is not an Exception
        stats["rejected"] += 1
        stats["last_error"] = str(e)[:120]
        if "1500" in str(e):
            raise
        return robot.now()


def _pos_err(f, pose):
    return float(np.linalg.norm(np.asarray(f.tcp, dtype=float)[:3] - np.asarray(pose[:3])))




# ---------------------------------------------------------------- hole vision
_CELL = 0.0015          # face-plane grid cell (m)
_FACE_TOL = 0.0025      # |residual| for a face point (m)
_DEEP = 0.004           # residual beyond which a point lies behind the face (m)
_STANDOFF = 0.010       # peg tip to face distance at which execution stops to measure (m)
_MAX_SHIFT = 0.02       # largest accepted hole correction (m)
_MIN_EDGE = 10          # face/hole pixel pairs needed to trust an edge
_GAP_LO = 0.006         # demo/exec measurement window: peg tip 6..30 mm from the face
_GAP_HI = 0.03


def _frame_cloud(f):
    D = np.asarray(f.wrist_depth, dtype=float) / 1000.0
    K = np.asarray(f.wrist_K, dtype=float)
    E = np.asarray(f.wrist_extrinsic, dtype=float)
    H, W = D.shape
    vv, uu = np.mgrid[0:H, 0:W]
    dc = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(D)], -1)
    R = E[:, :3]
    C = -R.T @ E[:, 3]
    dw = dc @ R
    P = C + dw * D[..., None]
    return C, dw, P, D > 0


def _axes(u):
    u3 = np.array([u[0], u[1], 0.0])
    u3 = u3 / max(1e-9, float(np.linalg.norm(u3)))
    w3 = np.array([-u3[1], u3[0], 0.0])
    return u3, w3


def _components(mask):
    nz, nl = mask.shape
    lab = np.zeros(mask.shape, dtype=int)
    comps = []
    cid = 0
    idx = np.argwhere(mask)
    for k in range(len(idx)):
        i0, j0 = int(idx[k][0]), int(idx[k][1])
        if lab[i0, j0]:
            continue
        cid += 1
        stack = [(i0, j0)]
        lab[i0, j0] = cid
        cells = []
        while stack:
            i, j = stack.pop()
            cells.append((i, j))
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < nz and 0 <= b < nl and mask[a, b] and not lab[a, b]:
                    lab[a, b] = cid
                    stack.append((a, b))
        comps.append((cid, cells))
    return lab, comps


def _measure_peg(P, m, tcp, O, u3, w3, amax):
    """Peg held ahead of the TCP (between fingers and tip, never the box). Returns the
    tip distance along u (< amax), and the peg top height / lateral centre evaluated
    near the tip (planar fit along the peg, so in-hand pitch/yaw are accounted for)."""
    A = (P - tcp) @ u3
    Lt = (P - tcp) @ w3
    Z = P[..., 2]
    sel = m & (A > 0.02) & (A < 0.06) & (np.abs(Lt) < 0.025) & (Z > tcp[2] - 0.005) & (Z < tcp[2] + 0.03)
    if int(sel.sum()) < 50:
        return None
    h, b = np.histogram(Z[sel], bins=np.arange(tcp[2] - 0.005, tcp[2] + 0.03, 0.0005))
    zt = float(b[int(np.argmax(h))] + 0.00025)
    top = sel & (np.abs(Z - zt) < 0.0012)
    if int(top.sum()) < 30:
        return None
    L = (P - O) @ w3
    lo, hi = float(np.percentile(L[top], 1)), float(np.percentile(L[top], 99))
    ltc = float(np.median(Lt[top]))
    ext = m & (np.abs(Z - zt) < 0.003) & (A > 0.02) & (A < amax) & (np.abs(Lt - ltc) < 0.012)
    if int(ext.sum()) < 60:
        return {"ztop": zt, "lc": (lo + hi) / 2.0, "width": hi - lo, "tip": None}
    tip = float(np.percentile(A[ext], 99.5))
    # plane z = a + b*A + c*Lt on the top face, refit without outliers
    pts = ext & (A < tip - 0.003)
    if int(pts.sum()) < 60:
        return {"ztop": zt, "lc": (lo + hi) / 2.0, "width": hi - lo, "tip": tip}
    M = np.stack([np.ones(int(pts.sum())), A[pts], Lt[pts]], 1)
    c = np.linalg.lstsq(M, Z[pts], rcond=None)[0]
    keep = np.abs(Z[pts] - M @ c) < 0.0008
    if int(keep.sum()) > 40:
        c = np.linalg.lstsq(M[keep], Z[pts][keep], rcond=None)[0]
    aev = tip - 0.008
    # lateral centre along the peg: mid of extreme lateral extents per 5 mm slice
    As = A[pts]
    Ls = Lt[pts]
    xs, ys = [], []
    b0 = 0.02
    while b0 < tip - 0.005:
        q = (As >= b0) & (As < b0 + 0.005)
        if int(q.sum()) > 15:
            xs.append(b0 + 0.0025)
            ys.append((float(np.percentile(Ls[q], 2)) + float(np.percentile(Ls[q], 98))) / 2.0)
        b0 += 0.005
    if len(xs) >= 3:
        k = np.polyfit(np.array(xs), np.array(ys), 1)
        ltip = float(k[0] * aev + k[1])
    else:
        ltip = ltc
    ztip = float(c[0] + c[1] * aev + c[2] * ltip)
    return {"ztop": zt, "lc": (lo + hi) / 2.0, "width": hi - lo, "tip": tip,
            "ztip_rel": ztip - float(tcp[2]), "ltip_rel": ltip, "pitch_slope": float(c[1])}


def _measure_hole(f, O, u):
    """Hole opening on the box face ahead of the peg, from one wrist RGB-D frame.

    Coordinates: a along insertion direction u from origin O, l lateral (z-up x u), z world.
    Returns face distance from the TCP and hole edge estimates (l right/left, z top) with
    validity (an edge counts only where face pixels border it)."""
    if getattr(f, "wrist_depth", None) is None:
        return None
    O = np.asarray(O, dtype=float)
    u3, w3 = _axes(u)
    C, dw, P, m = _frame_cloud(f)
    tcp = np.asarray(f.tcp, dtype=float)[:3]
    atcp = float((tcp - O) @ u3)
    A = (P - O) @ u3
    L = (P - O) @ w3
    Z = P[..., 2]
    zc = float(O[2])
    sel = m & (Z > zc - 0.035) & (Z < zc + 0.035) & (A > atcp + 0.05) & (A < atcp + 0.3) & (np.abs(L - float((tcp - O) @ w3)) < 0.06)
    if int(sel.sum()) < 50:
        return None
    h, b = np.histogram(A[sel], bins=np.arange(atcp + 0.05, atcp + 0.3, 0.001))
    af = float(b[int(np.argmax(h))] + 0.0005)
    if int(np.max(h)) < 40:
        return None
    coef = np.array([af, 0.0, 0.0])
    ps = sel & (np.abs(A - af) < 0.003)
    for it in range(3):
        if int(ps.sum()) < 30:
            return None
        M = np.stack([np.ones(int(ps.sum())), L[ps], Z[ps] - zc], 1)
        coef = np.linalg.lstsq(M, A[ps], rcond=None)[0]
        res = A - (coef[0] + coef[1] * L + coef[2] * (Z - zc))
        ps = sel & (np.abs(res) < 0.002)
    c0, kl, kz = float(coef[0]), float(coef[1]), float(coef[2])
    res = A - (c0 + kl * L + kz * (Z - zc))
    Cu = float((C - O) @ u3)
    Cw = float((C - O) @ w3)
    Cz = float(C[2]) - zc
    du = dw @ u3
    dl = dw @ w3
    dz = dw[..., 2]
    den = du - kl * dl - kz * dz
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
    tt = (c0 + kl * Cw + kz * Cz - Cu) / den
    Il = Cw + tt * dl
    Iz = Cz + tt * dz + zc
    lt = float((tcp - O) @ w3)
    l0, l1, z0, z1 = lt - 0.06, lt + 0.06, zc - 0.04, zc + 0.05
    nl = int(round((l1 - l0) / _CELL))
    nz = int(round((z1 - z0) / _CELL))
    jl = np.floor((Il - l0) / _CELL).astype(int)
    iz = np.floor((z1 - Iz) / _CELL).astype(int)
    ok = m & (tt > 0) & (jl >= 0) & (jl < nl) & (iz >= 0) & (iz < nz)
    cnt = np.zeros((3, nz, nl))
    classes = [np.abs(res) < _FACE_TOL, res > _DEEP, res < -_DEEP]
    for ci in range(3):
        s = ok & classes[ci]
        np.add.at(cnt[ci], (iz[s], jl[s]), 1)
    tot = cnt.sum(0)
    G = np.where(tot > 0, np.argmax(cnt, 0) + 1, 0)
    hole = G == 2
    lab, comps = _components(hole)
    cands = []
    for cid, cells in comps:
        if len(cells) < 15:
            continue
        ca = np.array(cells)
        touch = ca[:, 0].min() == 0 or ca[:, 1].min() == 0 or ca[:, 1].max() == nl - 1
        el = (ca[:, 1].max() - ca[:, 1].min() + 1) * _CELL
        ez = (ca[:, 0].max() - ca[:, 0].min() + 1) * _CELL
        if touch or el > 0.05 or ez > 0.05:
            continue
        cands.append((len(cells), cid, ca))
    out = {"face": c0 - atcp, "atcp": atcp, "kl": kl, "kz": kz, "found": False}
    peg = _measure_peg(P, m, tcp, O, u3, w3, c0 - atcp - 0.004)
    if peg is not None:
        out["peg_lc"] = peg["lc"]
        out["peg_ztop"] = peg["ztop"]
        out["peg_w"] = peg["width"]
        if peg["tip"] is not None:
            out["peg_tip"] = peg["tip"]
        if peg.get("ztip_rel") is not None:
            out["peg_lc_rel"] = peg["ltip_rel"]
            out["peg_z_rel"] = peg["ztip_rel"]
            out["peg_pitch"] = peg["pitch_slope"]
    if not cands:
        return out
    cands.sort(key=lambda c: -c[0])
    n, cid, ca = cands[0]
    comp = lab == cid

    # sub-pixel edges: midpoints of image-adjacent (component hole pixel, face pixel) pairs
    grow = comp.copy()
    for it in range(2):
        g2 = grow.copy()
        g2[1:, :] |= grow[:-1, :]
        g2[:-1, :] |= grow[1:, :]
        g2[:, 1:] |= grow[:, :-1]
        g2[:, :-1] |= grow[:, 1:]
        grow = g2
    grow &= ~(hole & ~comp)
    inside = ok & grow[np.clip(iz, 0, nz - 1), np.clip(jl, 0, nl - 1)]
    Hp = inside & classes[1]
    Fp = ok & classes[0]
    pl, pz = [], []
    for dy, dx in ((0, 1), (1, 0)):
        h1 = Hp[:Hp.shape[0] - dy, :Hp.shape[1] - dx]
        f2 = Fp[dy:, dx:]
        f1 = Fp[:Fp.shape[0] - dy, :Fp.shape[1] - dx]
        h2 = Hp[dy:, dx:]
        pair = (h1 & f2) | (f1 & h2)
        l1 = Il[:Il.shape[0] - dy, :Il.shape[1] - dx]
        l2 = Il[dy:, dx:]
        z1_ = Iz[:Iz.shape[0] - dy, :Iz.shape[1] - dx]
        z2_ = Iz[dy:, dx:]
        pl.append(((l1 + l2) / 2.0)[pair])
        pz.append(((z1_ + z2_) / 2.0)[pair])
    pl = np.concatenate(pl)
    pz = np.concatenate(pz)
    lmn = float(l0 + ca[:, 1].min() * _CELL)
    lmx = float(l0 + (ca[:, 1].max() + 1) * _CELL)
    ztp = float(z1 - ca[:, 0].min() * _CELL)
    zbt = float(z1 - (ca[:, 0].max() + 1) * _CELL)
    hw = max(0.002, (lmx - lmn) / 2.0)
    lcen = (lmx + lmn) / 2.0
    hh = max(0.002, hw)                  # square opening; lower part is often hidden by the peg
    zcen = ztp - hh
    selR = (pl > lcen + 0.5 * hw) & (np.abs(pz - zcen) < 0.8 * hh + 0.003)
    selL = (pl < lcen - 0.5 * hw) & (np.abs(pz - zcen) < 0.8 * hh + 0.003)
    selT = (pz > zcen + 0.3 * hh) & (np.abs(pl - lcen) < 0.7 * hw)
    out["found"] = True
    out["n"] = int(n)
    out["nR"], out["nL"], out["nT"] = int(selR.sum()), int(selL.sum()), int(selT.sum())
    out["right"] = float(np.median(pl[selR])) if int(selR.sum()) >= _MIN_EDGE else None
    out["left"] = float(np.median(pl[selL])) if int(selL.sum()) >= _MIN_EDGE else None
    out["top"] = float(np.median(pz[selT])) if int(selT.sum()) >= _MIN_EDGE else None
    out["lmin"], out["lmax"], out["ztop"], out["zbot"] = lmn, lmx, ztp, zbt
    pw = out.get("peg_w") or 0.018
    if out["right"] is not None and out["left"] is not None and out["right"] - out["left"] < 0.8 * pw:
        if out["nL"] <= out["nR"]:
            out["left"] = None        # occlusion boundary of the peg, not the hole edge
        else:
            out["right"] = None
    return out


def _summarise(ms):
    """Median of edge estimates over several measurements (None where unavailable)."""
    out = {}
    for k in ("right", "left", "top", "face", "peg_lc", "peg_ztop", "peg_tip", "peg_lc_rel", "peg_z_rel"):
        v = [m[k] for m in ms if m is not None and m.get(k) is not None]
        out[k] = float(np.median(v)) if len(v) >= 1 else None
        out["n_" + k] = len(v)
    for k, e in (("nR", "right"), ("nL", "left"), ("nT", "top")):
        v = [m[k] for m in ms if m is not None and m.get(e) is not None and m.get(k) is not None]
        out[k] = float(np.median(v)) if v else 0.0
    return out


def _shift_from(dm, em):
    """World correction (lateral, vertical) = execution hole edges - demo hole edges,
    minus any change in the peg position in the hand."""
    # lateral: the edge best supported in the demo (the other side is usually hidden by the peg)
    sides = sorted((("right", "nR"), ("left", "nL")), key=lambda kc: -float(dm.get(kc[1]) or 0.0))
    dls = []
    for k, c in sides:
        if dm.get(k) is not None and em.get(k) is not None:
            dls.append(em[k] - dm[k])
            break
    dl = float(dls[0]) if dls else 0.0
    dz = 0.0
    if dm.get("top") is not None and em.get("top") is not None:
        dz = em["top"] - dm["top"]
    # peg-in-hand change (relative to its TCP): compensate
    pl = 0.0
    pz = 0.0
    if dm.get("peg_lc_rel") is not None and em.get("peg_lc_rel") is not None:
        pl = em["peg_lc_rel"] - dm["peg_lc_rel"]
    if dm.get("peg_z_rel") is not None and em.get("peg_z_rel") is not None:
        pz = em["peg_z_rel"] - dm["peg_z_rel"]
    if abs(pl) > 0.006:
        pl = 0.0
    if abs(pz) > 0.006:
        pz = 0.0
    dl, dz = dl - pl, dz - pz
    ok = bool(dls) or (dm.get("top") is not None and em.get("top") is not None)
    dl = max(-_MAX_SHIFT, min(_MAX_SHIFT, dl))
    dz = max(-_MAX_SHIFT, min(_MAX_SHIFT, dz))
    return dl, dz, ok, len(dls)


# ---------------------------------------------------------------- planning
def _insertion_frame(ref):
    """Insertion plan from the demonstrated path: start index j of the final low
    segment, unit insertion direction d (xy) and origin O (TCP at j)."""
    d, j, zins = _push_plan(ref)
    R = _unwrap_rows([r[:6] for r in ref])
    if d is None:
        disp = R[-1, :2] - R[j, :2]
        nrm = float(np.linalg.norm(disp))
        d = [float(disp[0] / nrm), float(disp[1] / nrm)] if nrm > 1e-6 else [1.0, 0.0]
    return d, int(j), [float(v) for v in R[j, :3]]


def _demo_hole(demo_frames, ref, d, j, O):
    """Measure the demonstrated hole edges on demo frames of the low insertion segment
    while the peg tip is 0..3 cm from the face. Returns summary and the frames used."""
    s0 = int(min(f.step for f in demo_frames))
    u3, w3 = _axes(d)
    cand = []
    for f in demo_frames:
        i = int(f.step) - s0
        if i < j or i >= len(ref):
            continue
        cand.append((i, f))
    cand.sort(key=lambda c: c[0])
    ms = []
    used = []
    for k in range(0, len(cand), 2):
        i, f = cand[k]
        if used and i - used[-1] > 10:
            break               # keep one contiguous approach window
        m = _measure_hole(f, O, d)
        if m is None or not m.get("found"):
            continue
        tip = m.get("peg_tip")
        if tip is None:
            continue
        gap = m["face"] - tip
        if gap < _GAP_LO:
            if ms:
                break           # peg tip near the face: later frames see an occluded hole
            continue
        if gap > _GAP_HI:
            continue
        if m.get("top") is None or (m.get("right") is None and m.get("left") is None):
            continue
        m["gap"] = gap
        m["i"] = i
        ms.append(m)
        used.append(i)
    return ms, used


def _stop_index(ref, j, d, O, face, tip):
    """First reference index after j where the peg tip is within _STANDOFF of the face."""
    u3, w3 = _axes(d)
    R = np.array([r[:3] for r in ref])
    for i in range(j, len(R)):
        a = float((R[i] - np.array(O)) @ u3)
        if face - (a + tip) <= _STANDOFF:
            return i
    return len(R) - 1


def _exec_hole(frames, O, d, tip):
    """Hole measurements on execution frames with the peg tip _GAP_LO.._GAP_HI from the face."""
    ms = []
    for f in frames:
        if getattr(f, "phase", "") == "demo":
            continue
        m = _measure_hole(f, O, d)
        if m is None or not m.get("found"):
            continue
        t = m.get("peg_tip") if m.get("peg_tip") is not None else tip
        gap = m["face"] - t
        if gap < _GAP_LO or gap > _GAP_HI:
            continue
        ms.append(m)
    return ms


_FIELDS = ("ref", "close_index", "plan", "demo_hole", "shift", "base_shift", "stage", "tries", "log")


def perceive_decide(obs, goal, memory, last):
    """First decision: rebuild the demonstrated TCP path from the task video, measure the
    demonstrated hole opening (wrist RGB-D) and follow the path to a standoff pose in
    front of the box face. Second: measure the execution hole from the approach frames,
    shift the remaining insertion path by (execution - demo) hole offset and insert.
    If that stalls: probe search (back off, offset, slow creep) around the measured offset;
    then retreat, re-measure and retry (insert, probe) with small search offsets."""
    mem = dict(memory)
    for k in _FIELDS:
        mem.setdefault(k, None)
    if mem["stage"] is None:
        demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
        built = _build_reference(demo) if demo else None
        if built is None:
            mem["stage"] = "no_demo"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
        ref = built["ref"]
        d, j, O = _insertion_frame(ref)
        ms, used = _demo_hole(demo, ref, d, j, O)
        dm = _summarise(ms) if ms else None
        tip = dm["peg_tip"] if dm and dm.get("peg_tip") is not None else 0.085
        face = dm["face"] if dm and dm.get("face") is not None else None
        if dm is not None:
            face_abs = float(np.median([m["face"] + m["atcp"] for m in ms]))
            stop = _stop_index(ref, j, d, O, face_abs, tip)
            alo = float(min(m["atcp"] for m in ms))
            ahi = float(max(m["atcp"] for m in ms))
        else:
            face_abs = None
            stop = None
            alo = ahi = None
        mem["ref"] = ref
        mem["close_index"] = built["close"]
        mem["plan"] = {"d": d, "j": j, "O": O, "stop": stop, "tip": tip, "face_abs": face_abs,
                       "alo": alo, "ahi": ahi, "n_demo": len(ms), "used": used[:40]}
        mem["demo_hole"] = dm
        mem["tries"] = 0
        mem["log"] = []
        if stop is None:
            mem["stage"] = "blind"
            return {"memory": mem, "act": {"tool": "act_follow_demo",
                                           "args": {"ref": ref, "close_index": built["close"]}}}
        mem["stage"] = "approach"
        return {"memory": mem, "act": {"tool": "act_follow_demo",
                                       "args": {"ref": ref[:stop + 1], "close_index": built["close"], "settle": 15}}}
    ref = mem["ref"]
    plan = mem["plan"]
    if mem["stage"] == "blind":
        mem["stage"] = "push"
        return {"memory": mem, "act": {"tool": "act_push", "args": {"ref": ref, "extra": _PUSH_EXTRA}}}
    if mem["stage"] in ("approach", "retry"):
        dm = mem["demo_hole"]
        if mem["stage"] == "approach":
            ms = _exec_hole([f for f in obs.frames if f.step % 2 == 0] + [obs.current], plan["O"], plan["d"], plan["tip"])
        else:
            ms = _exec_hole(obs.frames[-4:], plan["O"], plan["d"], plan["tip"])
        em = _summarise(ms) if ms else None
        if em is not None:
            dl, dz, ok, nl = _shift_from(dm, em)
        else:
            dl, dz, ok, nl = 0.0, 0.0, False, 0
        tries = int(mem["tries"] or 0)
        if mem["stage"] == "approach":
            base = [dl, dz]
        else:
            base = list(mem["base_shift"] or [0.0, 0.0])
            if ok:
                if abs(dl - base[0]) < 0.0012 and abs(dz - base[1]) < 0.0012:
                    base = [0.5 * (dl + base[0]), 0.5 * (dz + base[1])]
                else:
                    base = [dl, dz]       # the peg may have moved in the hand: trust the new view
            # small search around the measured offset
            pattern = [(0.0, 0.0008), (0.0008, 0.0), (-0.0008, 0.0), (0.0, -0.0008),
                       (0.0008, 0.0008), (-0.0008, 0.0008), (0.0, 0.0016), (0.0016, 0.0), (-0.0016, 0.0)]
            off = pattern[min(tries - 1, len(pattern) - 1)]
            dl, dz = base[0] + off[0], base[1] + off[1]
        mem["base_shift"] = [float(base[0]), float(base[1])]
        mem["shift"] = [float(dl), float(dz)]
        log = list(mem["log"] or [])
        log.append({"stage": mem["stage"], "n": len(ms), "ok": ok, "shift": [round(dl, 4), round(dz, 4)],
                    "em": None if em is None else {k: (None if em.get(k) is None else round(em[k], 4)) for k in ("right", "left", "top", "face", "peg_lc_rel", "peg_z_rel")},
                    "last": (last or "")[:300]})
        mem["log"] = log[-8:]
        mem["stage"] = "inserted"
        mem["tries"] = tries + 1
        return {"memory": mem, "act": {"tool": "act_insert",
                                       "args": {"ref": ref, "start": int(plan["stop"]), "d": plan["d"],
                                                "shift": [float(dl), float(dz)], "extra": _PUSH_EXTRA}}}
    if mem["stage"] == "inserted":
        # the straight insertion stalled at the face: compliant spiral search around it
        mem["stage"] = "spiraled"
        return {"memory": mem, "act": {"tool": "act_probe",
                                       "args": {"ref": ref, "start": int(plan["stop"]), "d": plan["d"],
                                                "shift": mem["base_shift"] or mem["shift"] or [0.0, 0.0],
                                                "extra": _PUSH_EXTRA}}}
    if mem["stage"] == "spiraled" and int(mem["tries"] or 0) < 6:
        log = list(mem["log"] or [])
        log.append({"stage": "spiral", "last": (last or "")[:300]})
        mem["log"] = log[-8:]
        mem["stage"] = "retry"
        return {"memory": mem, "act": {"tool": "act_retreat",
                                       "args": {"ref": ref, "start": int(plan["stop"]), "d": plan["d"],
                                                "shift": mem["shift"] or [0.0, 0.0]}}}
    mem["stage"] = "hold"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


def _wd(d, shift):
    u3, w3 = _axes(d)
    return np.array([w3[0] * shift[0], w3[1] * shift[0], shift[1]])


def act_follow_demo(robot, ref, close_index, settle=0):
    """Track the demonstrated per-step TCP reference [x,y,z,r,p,y,closed] with a
    velocity lead; waits at the grasp pose until reached before closing; then holds the
    last reference pose for `settle` steps."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "grasp_wait": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    closed = [r[6] > 0.5 for r in ref]
    n = len(R)
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    gap = _pos_err(f, R[0])
    nap = int(min(200, max(0, math.ceil(gap / 0.004))))
    for j in range(nap):
        a = (j + 1.0) / nap
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * R[0, :3]
        for k in (3, 4, 5):
            p[k] = cur[k] + a * _wrap(R[0, k] - cur[k])
        _cmd(robot, p, 1.0, stats); stats["steps"] += 1
    for i in range(n - 1):
        nxt = R[i + 1]
        tgt = nxt + _LEAD * (nxt - R[i])
        grip = -1.0 if closed[i + 1] else 1.0
        if closed[i + 1] and not closed[i]:
            for w in range(40):
                if _pos_err(robot.now(), R[i + 1]) < 0.003:
                    break
                _cmd(robot, R[i + 1], 1.0, stats); stats["grasp_wait"] += 1; stats["steps"] += 1
        _cmd(robot, tgt, grip, stats); stats["steps"] += 1
    grip = -1.0 if closed[-1] else 1.0
    for k in range(int(settle)):
        _cmd(robot, R[-1], grip, stats); stats["steps"] += 1
    f = robot.now()
    stats["final_err"] = _pos_err(f, R[-1])
    stats["fingers"] = _finger(f)
    return stats


def act_insert(robot, ref, start, d, shift, extra=0.08):
    """With the gripper closed: move from the standoff pose to ref[start] + shift
    (shift = [lateral, vertical] metres, lateral axis = z-up x d), follow the remaining
    demonstrated insertion path shifted by the same offset, then push `extra` metres
    further along d. Stops early (and eases off 1 mm) when the measured TCP lags the
    command along d by > _STALL_LAG for _STALL_N steps, so a jam does not twist the
    peg in the hand. Reports along-axis progress and whether it stalled."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "stalled": False}
    R = _unwrap_rows([r[:6] for r in ref])
    off = _wd(d, shift)
    u3, w3 = _axes(d)
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    tgt0 = R[start].copy()
    tgt0[:3] = tgt0[:3] + off
    nal = int(max(10, math.ceil(float(np.linalg.norm(tgt0[:3] - cur[:3])) / 0.0008)))
    for k in range(nal):
        a = (k + 1.0) / nal
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * tgt0[:3]
        for q in (3, 4, 5):
            p[q] = cur[q] + a * _wrap(tgt0[q] - cur[q])
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    for k in range(10):
        _cmd(robot, tgt0, -1.0, stats); stats["steps"] += 1
    stats["aligned_err"] = _pos_err(robot.now(), tgt0)
    a0 = float(np.asarray(robot.now().tcp, dtype=float)[:3] @ u3)
    targets = []
    for i in range(start, len(R) - 1):
        nxt = R[i + 1].copy(); nxt[:3] = nxt[:3] + off
        prv = R[i].copy(); prv[:3] = prv[:3] + off
        targets.append((nxt + _LEAD * (nxt - prv), nxt))
    last = R[-1].copy(); last[:3] = last[:3] + off
    nstep = int(max(1, math.ceil(extra / _PUSH_STEP)))
    for k in range(nstep):
        p = last.copy()
        p[0] = last[0] + d[0] * (k + 1.0) * _PUSH_STEP
        p[1] = last[1] + d[1] * (k + 1.0) * _PUSH_STEP
        targets.append((p, p))
    lagn = 0
    best = 0.0
    for cmdp, nominal in targets:
        _cmd(robot, cmdp, -1.0, stats); stats["steps"] += 1
        meas = np.asarray(robot.now().tcp, dtype=float)[:3]
        lag = float((nominal[:3] - meas) @ u3)
        best = max(best, float(meas @ u3) - a0)
        lagn = lagn + 1 if lag > _STALL_LAG else 0
        if lagn >= _STALL_N:
            stats["stalled"] = True
            break
    f = robot.now()
    hold = np.array([float(v) for v in f.tcp[:6]])
    if stats["stalled"]:
        hold[:3] = hold[:3] - u3 * 0.001
        hold[3:] = last[3:]
    for k in range(8 if stats["stalled"] else 30):
        _cmd(robot, hold, -1.0, stats); stats["steps"] += 1
    f = robot.now()
    stats["progress"] = best
    stats["final_tcp"] = [float(v) for v in f.tcp[:6]]
    stats["fingers"] = _finger(f)
    return stats


def act_spiral(robot, ref, start, d, shift, extra=0.08, max_steps=420):
    """Compliant spiral search on the box face, then insertion. From the current pose
    (just behind a stall) creep along d until contact, keep the tip pressed _PRESS past
    the contact and trace an Archimedean spiral (pitch _SPIRAL_PITCH, radius up to
    _SPIRAL_RMAX) in the lateral/vertical plane around ref[start] + shift. When the
    TCP advances _ENTER past the contact the peg has found the opening: push on along d
    by `extra` with stall detection. Returns the offset where it entered (if any)."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "found": False, "stalled": False}
    R = _unwrap_rows([r[:6] for r in ref])
    u3, w3 = _axes(d)
    z3 = np.array([0.0, 0.0, 1.0])
    off = _wd(d, shift)
    base = R[start].copy()
    base[:3] = base[:3] + off
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    a_cur = float((cur[:3] - base[:3]) @ u3)
    # lateral/vertical return to the base line, keep along position
    tgt = base.copy()
    tgt[:3] = base[:3] + u3 * a_cur
    for k in range(10):
        _cmd(robot, tgt, -1.0, stats); stats["steps"] += 1
    # creep to contact
    a_cmd = a_cur
    a_c = None
    lagn = 0
    for k in range(80):
        a_cmd += 0.0004
        p = base.copy(); p[:3] = base[:3] + u3 * a_cmd
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
        a_m = float((np.asarray(robot.now().tcp, dtype=float)[:3] - base[:3]) @ u3)
        lagn = lagn + 1 if a_cmd - a_m > 0.0015 else 0
        if lagn >= 2:
            a_c = a_m
            break
    if a_c is None:
        stats["no_contact"] = True
        a_c = a_cmd
    stats["a_contact"] = a_c
    # spiral
    th = 0.0
    found = None
    entern = 0
    used = stats["steps"]
    while stats["steps"] - used < max_steps:
        r = _SPIRAL_PITCH * th / (2.0 * math.pi)
        if r > _SPIRAL_RMAX:
            break
        th += _SPIRAL_DS / max(r, 0.0004)
        dl, dz = r * math.cos(th), r * math.sin(th)
        p = base.copy()
        p[:3] = base[:3] + u3 * (a_c + _PRESS) + w3 * dl + z3 * dz
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
        a_m = float((np.asarray(robot.now().tcp, dtype=float)[:3] - base[:3]) @ u3)
        entern = entern + 1 if a_m - a_c > _ENTER else 0
        if entern >= 2:
            found = [dl, dz]
            break
    stats["spiral_r"] = r
    if found is None:
        p = base.copy(); p[:3] = base[:3] + u3 * (a_c - 0.002)
        for k in range(8):
            _cmd(robot, p, -1.0, stats); stats["steps"] += 1
        return stats
    stats["found"] = True
    stats["offset"] = [float(shift[0] + found[0]), float(shift[1] + found[1])]
    # insert straight along d from here
    f = robot.now()
    p0 = np.array([float(v) for v in f.tcp[:6]])
    p0[3:] = base[3:]
    lat = base[:3] + w3 * found[0] + z3 * found[1]
    a0 = float((p0[:3] - base[:3]) @ u3)
    nstep = int(max(1, math.ceil((extra + 0.02) / _PUSH_STEP)))
    lagn = 0
    best = 0.0
    for k in range(nstep):
        a_t = a0 + (k + 1.0) * _PUSH_STEP
        p = base.copy(); p[:3] = lat + u3 * a_t
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
        a_m = float((np.asarray(robot.now().tcp, dtype=float)[:3] - base[:3]) @ u3)
        best = max(best, a_m - a_c)
        lagn = lagn + 1 if a_t - a_m > _STALL_LAG else 0
        if lagn >= 3:
            stats["stalled"] = True
            break
    stats["depth"] = best
    hold = np.array([float(v) for v in robot.now().tcp[:6]])
    hold[3:] = base[3:]
    for k in range(10):
        _cmd(robot, hold, -1.0, stats); stats["steps"] += 1
    return stats


def act_probe(robot, ref, start, d, shift, extra=0.08, spacing=0.00035, rings=2, max_steps=430):
    """Probe search for the opening after a stalled insertion. For the base offset
    ref[start] + shift and then ring offsets (ring k: radius k*spacing, 8k points) in the
    lateral/vertical plane: back off 1 mm from the face, move to the offset, creep
    along d at 0.35 mm/step until contact (command lead > 1.2 mm) or entry (TCP more than
    0.9 mm past the face contact). On entry push on along d by `extra` with stall
    detection. Creeping in from free space enters a tight hole that a pressed slide misses."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "found": False, "probes": 0, "stalled": False}
    R = _unwrap_rows([r[:6] for r in ref])
    u3, w3 = _axes(d)
    z3 = np.array([0.0, 0.0, 1.0])
    off = _wd(d, shift)
    base = R[start].copy()
    base[:3] = base[:3] + off
    pts = [(0.0, 0.0)]
    for k in range(1, int(rings) + 1):
        nk = 8 * k
        for j in range(nk):
            th = -0.5 * math.pi + 2.0 * math.pi * j / nk
            pts.append((k * spacing * math.cos(th), k * spacing * math.sin(th)))

    def along():
        return float((np.asarray(robot.now().tcp, dtype=float)[:3] - base[:3]) @ u3)

    def pose(a, dl, dz):
        p = base.copy()
        p[:3] = base[:3] + u3 * a + w3 * dl + z3 * dz
        return p

    a_face = None
    entered = None
    a_now = along()
    cur_l, cur_z = 0.0, 0.0
    for (dl, dz) in pts:
        if stats["steps"] > max_steps:
            break
        stats["probes"] += 1
        a_back = (a_face - 0.001) if a_face is not None else (a_now - 0.0015)
        for k in range(3):                       # back off, current lateral
            _cmd(robot, pose(a_back, cur_l, cur_z), -1.0, stats); stats["steps"] += 1
        for k in range(3):                       # move to the probe offset
            q = (k + 1.0) / 3.0
            _cmd(robot, pose(a_back, cur_l + q * (dl - cur_l), cur_z + q * (dz - cur_z)), -1.0, stats); stats["steps"] += 1
        cur_l, cur_z = dl, dz
        a_cmd = a_back
        lagn = 0
        for k in range(40):
            a_cmd += 0.00035
            _cmd(robot, pose(a_cmd, dl, dz), -1.0, stats); stats["steps"] += 1
            a_m = along()
            if a_face is not None and a_m > a_face + 0.0009:
                entered = (dl, dz)
                break
            lagn = lagn + 1 if a_cmd - a_m > 0.0012 else 0
            if lagn >= 2:
                a_face = a_m if a_face is None else min(a_face, a_m)
                break
        a_now = along()
        if entered is not None:
            break
    stats["a_face"] = a_face
    if entered is None:
        for k in range(6):
            _cmd(robot, pose((a_face if a_face is not None else a_now) - 0.002, cur_l, cur_z), -1.0, stats); stats["steps"] += 1
        return stats
    stats["found"] = True
    stats["offset"] = [float(shift[0] + entered[0]), float(shift[1] + entered[1])]
    a0 = along()
    nstep = int(max(1, math.ceil((extra + 0.02) / _PUSH_STEP)))
    lagn = 0
    best = 0.0
    for k in range(nstep):
        a_t = a0 + (k + 1.0) * _PUSH_STEP
        _cmd(robot, pose(a_t, entered[0], entered[1]), -1.0, stats); stats["steps"] += 1
        a_m = along()
        best = max(best, a_m - a0)
        lagn = lagn + 1 if a_t - a_m > _STALL_LAG else 0
        if lagn >= 3:
            stats["stalled"] = True
            break
    stats["depth"] = best
    hold = np.array([float(v) for v in robot.now().tcp[:6]])
    hold[3:] = base[3:]
    for k in range(10):
        _cmd(robot, hold, -1.0, stats); stats["steps"] += 1
    return stats


def act_retreat(robot, ref, start, d, shift):
    """Back the closed gripper straight out along -d to the shifted standoff pose
    ref[start] + shift, then hold still for measurement."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    off = _wd(d, shift)
    tgt = R[start].copy(); tgt[:3] = tgt[:3] + off
    u3, w3 = _axes(d)
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    # first along -d only (keep lateral/vertical), then to target
    back = float((cur[:3] - tgt[:3]) @ u3)
    mid = cur.copy()
    mid[:3] = cur[:3] - u3 * max(0.0, back)
    mid[3:] = tgt[3:]
    for seg_from, seg_to in ((cur, mid), (mid, tgt)):
        nn = int(max(5, math.ceil(float(np.linalg.norm(seg_to[:3] - seg_from[:3])) / 0.0015)))
        for k in range(nn):
            a = (k + 1.0) / nn
            p = seg_from.copy()
            p[:3] = (1 - a) * seg_from[:3] + a * seg_to[:3]
            for q in (3, 4, 5):
                p[q] = seg_from[q] + a * _wrap(seg_to[q] - seg_from[q])
            _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    for k in range(15):
        _cmd(robot, tgt, -1.0, stats); stats["steps"] += 1
    stats["err"] = _pos_err(robot.now(), tgt)
    return stats


def act_push(robot, ref, extra=0.08):
    """Continue the demonstrated final insertion push along the peg axis by
    `extra` metres beyond the demonstrated end (gripper closed), then hold."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    d, j, zins = _push_plan(ref)
    last = R[-1].copy()
    ori = R[j, 3:6]
    if d is None:
        for i in range(30):
            _cmd(robot, last, -1.0, stats); stats["steps"] += 1
        return stats
    nstep = int(max(1, math.ceil(extra / _PUSH_STEP)))
    p = list(last)
    for i in range(nstep):
        s = (i + 1.0) * _PUSH_STEP
        p = [last[0] + d[0] * s, last[1] + d[1] * s, zins, ori[0], ori[1], ori[2]]
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    for i in range(40):
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    return stats


def act_hold(robot, steps=30):
    """Hold the current TCP pose (gripper state from finger width) for `steps` steps."""
    f = robot.now()
    w = _finger(f)
    grip = -1.0 if (w is not None and w < _CLOSE_THR) else 1.0
    p = [float(v) for v in f.tcp[:6]]
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    for j in range(int(max(1, min(200, steps)))):
        _cmd(robot, p, grip, stats); stats["steps"] += 1
    return stats
