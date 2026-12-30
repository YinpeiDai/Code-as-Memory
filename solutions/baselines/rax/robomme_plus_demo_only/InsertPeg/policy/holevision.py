"""Hole localisation on the box side face from wrist-camera depth.

All positions are world frame.  The box is described by centre c (xy), unit long axis L (xy) and side s
(+1/-1): the target face is the plane along = s*(p-c).L = FACE_HALF.  A hole pixel is one whose depth
point lies clearly behind the face plane; the ray from the camera centre through that point is
intersected with the face plane, giving a point of the hole opening.  The opening centre (perp, z) is
the midpoint of robust extremes of those intersections.
"""
import numpy as np

FACE_HALF = 0.05
DEEP_GAP = 0.0025
# camera centre and camera->tcp rotation in the TCP frame (constant hand-eye, from demonstrations)
CAM_IN_TCP = np.array([0.0465, -0.02, -0.0674])
R_TCP_CAM = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])   # columns: cam axes in tcp frame
WRIST_K = np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]])


def tcp_R(yaw, R=None):
    if R is not None:
        return np.asarray(R, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    Rx = np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]])
    return Rz @ Rx


def wrist_extrinsic(tcp, yaw, R=None):
    """world->camera [R|t] predicted from the TCP pose."""
    Rw = tcp_R(yaw, R)
    Rcw = Rw @ R_TCP_CAM            # camera axes in world (camera->world rotation)
    C = np.asarray(tcp) + Rw @ CAM_IN_TCP
    Rwc = Rcw.T
    return np.hstack([Rwc, (-Rwc @ C)[:, None]])


def cam_centre(ext):
    ext = np.asarray(ext, dtype=np.float64)
    return -ext[:, :3].T @ ext[:, 3]


def camera_for_tcp(cam_target, yaw, R=None):
    """TCP position that puts the wrist camera centre at cam_target."""
    return np.asarray(cam_target) - tcp_R(yaw, R) @ CAM_IN_TCP


def backproject(depth_m, K, ext):
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    d = depth_m.astype(np.float64)
    x = (u + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d], -1)
    R = ext[:, :3].astype(np.float64); t = ext[:, 3].astype(np.float64)
    pw = (pc - t) @ R
    pw[~(d > 0)] = np.nan
    return pw


def detect_hole(W, C, c, L, s, box_top=0.08, half_w=0.04, min_px=25, min_face=40):
    """W: (N,3) world points (nan allowed), C: camera centre.  Returns dict or None.
    dict: perp (hole centre, perp coordinate relative to c along Pp=[-L1,L0]), z, width_p, height_z,
    n_hole, n_face, face_along (fitted face position), normal_angle_err (rad, face normal vs s*L)."""
    W = np.asarray(W, dtype=np.float64).reshape(-1, 3)
    ok = np.isfinite(W).all(1)
    W = W[ok]
    if len(W) < 50:
        return None
    L = np.asarray(L, dtype=np.float64); c = np.asarray(c, dtype=np.float64)
    Pp = np.array([-L[1], L[0]])
    d = W[:, :2] - c
    al = (d @ L) * s
    pp = d @ Pp
    z = W[:, 2]
    region = (np.abs(pp) < half_w + 0.004) & (z > 0.004) & (z < box_top - 0.003)
    face = region & (np.abs(al - FACE_HALF) < 0.006)
    nf = int(face.sum())
    if nf < min_face:
        return dict(ok=False, reason='face not visible', n_face=nf, n_hole=0)
    a_face = float(np.median(al[face]))
    # face normal refinement: fit al = a0 + k*pp (yaw error) on face points
    k = 0.0
    try:
        A = np.stack([np.ones(nf), pp[face]], 1)
        sol, *_ = np.linalg.lstsq(A, al[face], rcond=None)
        k = float(sol[1])
        # robust re-fit
        res = al[face] - A @ sol
        keep = np.abs(res) < 0.0025
        if keep.sum() > max(8, min(30, min_face)):
            sol, *_ = np.linalg.lstsq(A[keep], al[face][keep], rcond=None)
            k = float(sol[1])
            a0 = float(sol[0])
        else:
            a0 = a_face
    except Exception:
        a0 = a_face
    plane_al = lambda p: a0 + k * p
    depth_gap = al - plane_al(pp)
    deep = region & (depth_gap < -DEEP_GAP) & (al > -FACE_HALF - 0.004)
    Cd = C[:2] - c
    aC = (Cd @ L) * s; pC = Cd @ Pp; zC = C[2]
    X_al = al[deep]; X_pp = pp[deep]; X_z = z[deep]
    if len(X_al) < min_px:
        return dict(ok=False, reason='few hole px', n_face=nf, n_hole=int(len(X_al)), face_along=a0, k=k)
    t = np.full(len(X_al), 0.5)
    for _ in range(3):
        ip = pC + t * (X_pp - pC)
        t = (plane_al(ip) - aC) / (X_al - aC)
    ip = pC + t * (X_pp - pC)
    iz = zC + t * (X_z - zC)
    sel = (t > 0) & (t < 1.0) & (np.abs(ip) < half_w) & (iz > 0.0) & (iz < box_top)
    if sel.sum() < min_px:
        return dict(ok=False, reason='few intersections', n_face=nf, n_hole=int(sel.sum()), face_along=a0, k=k)
    mp, mz = np.median(ip[sel]), np.median(iz[sel])
    keep = sel & (np.abs(ip - mp) < 0.02) & (np.abs(iz - mz) < 0.02)
    if keep.sum() < min_px:
        return dict(ok=False, reason='scattered', n_face=nf, n_hole=int(keep.sum()), face_along=a0, k=k)
    ipk, izk = ip[keep], iz[keep]
    plo, phi = np.percentile(ipk, [1.5, 98.5])
    zlo, zhi = np.percentile(izk, [1.5, 98.5])
    # floor of the hole: lowest dense level of the deep points themselves (inside the box only)
    Xz = X_z[keep]; Xp = X_pp[keep]
    z4 = float(np.percentile(Xz, 4))
    band = Xz[(Xz > z4 - 0.001) & (Xz < z4 + 0.002)]
    z_floor = float(np.median(band)) if len(band) >= 5 else z4
    # side walls from the deep points (walls sit at perp = centre +- w/2)
    wlo, whi = np.percentile(Xp, [1.5, 98.5])
    width = float(phi - plo)  # raw (uncorrected) width
    # far-edge truncation: rays just inside an edge that diverges away from the camera hit that side wall
    # less than DEEP_GAP behind the face and are not counted; widen that edge by DEEP_GAP * tan(theta).
    dA = max(aC - a0, 1e-3)
    phi_c = phi + DEEP_GAP * max(0.0, phi - pC) / dA
    plo_c = plo - DEEP_GAP * max(0.0, pC - plo) / dA
    perp_c = float((plo_c + phi_c) / 2)
    width_c = float(phi_c - plo_c)
    w_adj = width_c + 0.0008          # percentile shaving: corrected width is ~0.8 mm short on all demos
    w_use = float(np.clip(w_adj, 0.0195, 0.0245))
    z_top = float(zhi)
    zA = z_floor + w_use / 2
    zB = (z_floor + z_top) / 2
    zc = zB if abs((z_top - z_floor) - w_use) < 0.0015 else zA
    return dict(ok=True, perp=perp_c, perp_raw=float((plo + phi) / 2), perp_walls=float((wlo + whi) / 2), z=float(zc),
                z_floor=z_floor, z_top=z_top, z_lo=float(zlo), width_p=width, width_c=width_c, zA=float(zA), zB=float(zB), height_z=float(z_top - z_floor),
                n_hole=int(keep.sum()), n_face=nf, face_along=a0, yaw_err=float(np.arctan(k)), k=k)


PEG_HALF_H = 0.0105     # peg half height used to go from its top surface to its centreline


def measure_peg_in_hand(W, tcp, R, forward=True):
    """Peg pose in the TCP frame from wrist-camera points (world, (N,3)).
    forward=True: free end of the peg along +tool x (camera side).  Returns dict or None:
    y0, ty: centreline lateral offset/slope (tool y = y0 + ty*x); z0, tz: top surface (tool z, down +);
    x_tip: tool-x of the free end; n."""
    W = np.asarray(W, dtype=np.float64).reshape(-1, 3)
    W = W[np.isfinite(W).all(1)]
    if len(W) < 30:
        return None
    Q = (W - np.asarray(tcp)) @ np.asarray(R)
    sx = 1.0 if forward else -1.0
    x = Q[:, 0] * sx
    sel = (x > 0.012) & (x < 0.10) & (np.abs(Q[:, 1]) < 0.018) & (Q[:, 2] < -0.003) & (Q[:, 2] > -0.02)
    if sel.sum() < 40:
        return dict(ok=False, n=int(sel.sum()))
    q = Q[sel]; xs = x[sel]
    # top surface: the highest layer (most negative tool z)
    zt = np.percentile(q[:, 2], 20)
    top = np.abs(q[:, 2] - zt) < 0.0035
    if top.sum() < 30:
        top = np.ones(len(q), bool)
    qt = q[top]; xt = xs[top]
    A = np.stack([np.ones(len(qt)), xt], 1)
    try:
        # lateral: centre between robust edges per x-bin
        bins = np.linspace(0.012, 0.10, 12)
        cx, cy = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (xt >= b0) & (xt < b1)
            if m.sum() >= 8:
                lo, hi = np.percentile(qt[m, 1], [3, 97])
                if 0.012 < hi - lo < 0.026:
                    cx.append((b0 + b1) / 2); cy.append((lo + hi) / 2)
        if len(cx) >= 3:
            ty, y0 = np.polyfit(cx, cy, 1)
        else:
            ty, y0 = 0.0, float(np.median(qt[:, 1]))
        sol = np.linalg.lstsq(A, qt[:, 2], rcond=None)[0]
        z0, tz = float(sol[0]), float(sol[1])
    except Exception:
        return dict(ok=False, n=int(sel.sum()))
    x_tip = float(np.percentile(xs, 98.5))
    # express slopes in true tool coordinates (x_tool = sx*x)
    return dict(ok=True, y0=float(y0), ty=float(ty) * sx, z0=z0, tz=tz * sx, x_tip=x_tip * sx, n=int(sel.sum()),
                forward=forward)


def peg_point_tool(m, x):
    """Centreline point of the held peg in tool coordinates at tool-x = x."""
    return np.array([x, m['y0'] + m['ty'] * x, m['z0'] + m['tz'] * x + PEG_HALF_H])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def insertion_pose(m, R_now, yaw_now, c, L, s, hole_perp, hole_z, along_ref, yaw_hint):
    """Target (tcp, yaw, R) placing the held peg's centreline on the hole axis, with the reference
    point (near the free end) at along-distance along_ref from the box centre.
    L must be the refined unit long axis."""
    L = np.asarray(L, dtype=np.float64)
    Pp = np.array([-L[1], L[0]])
    fwd = m.get('forward', True)
    ang_free = np.arctan2(-s * L[1], -s * L[0])        # direction box-ward
    # peg direction (towards free end) in world for yaw psi: psi - atan(ty) (+pi if backward)
    psi = ang_free + np.arctan(m['ty']) + (0.0 if fwd else np.pi)
    psi = psi + 2 * np.pi * np.round((yaw_hint - psi) / (2 * np.pi))
    R_t = Rz(psi - yaw_now) @ np.asarray(R_now)
    x_ref = (abs(m['x_tip']) - 0.012) * (1 if fwd else -1)
    q = peg_point_tool(m, x_ref)
    hp = np.asarray(c) + s * along_ref * L + hole_perp * Pp
    H = np.array([hp[0], hp[1], hole_z])
    tcp = H - R_t @ q
    return tcp, float(psi), R_t, float(abs(m['x_tip']) - 0.012)


def measure_peg_stub(W, tcp, R, peg_len=0.10):
    """Case B (free end along -tool x): measure the short grasped-end stub that sticks out along +tool x
    under the camera.  Returns an in-hand model compatible with peg_point_tool (forward=False)."""
    W = np.asarray(W, dtype=np.float64).reshape(-1, 3)
    W = W[np.isfinite(W).all(1)]
    if len(W) < 30:
        return None
    Q = (W - np.asarray(tcp)) @ np.asarray(R)
    sel = (Q[:, 0] > 0.009) & (Q[:, 0] < 0.05) & (np.abs(Q[:, 1]) < 0.016) & (Q[:, 2] < -0.003) & (Q[:, 2] > -0.02)
    if sel.sum() < 30:
        return dict(ok=False, n=int(sel.sum()))
    q = Q[sel]
    zt = np.percentile(q[:, 2], 20)
    top = np.abs(q[:, 2] - zt) < 0.0035
    qt = q[top] if top.sum() >= 20 else q
    x_end = float(np.percentile(qt[:, 0], 98.5))
    if not (0.012 < x_end < 0.045):
        return dict(ok=False, n=int(sel.sum()), x_end=x_end)
    bins = np.linspace(0.009, x_end, 5)
    cx, cy = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (qt[:, 0] >= b0) & (qt[:, 0] < b1)
        if m.sum() >= 6:
            lo, hi = np.percentile(qt[m, 1], [3, 97])
            if 0.012 < hi - lo < 0.026:
                cx.append((b0 + b1) / 2); cy.append((lo + hi) / 2)
    if len(cx) >= 3 and (cx[-1] - cx[0]) > 0.006:
        ty, y0 = np.polyfit(cx, cy, 1)
        ty = float(np.clip(ty, -0.08, 0.08))
    elif cy:
        ty, y0 = 0.0, float(np.mean(cy))
    else:
        ty, y0 = 0.0, float(np.median(qt[:, 1]))
    z0 = float(np.median(qt[:, 2]))
    if not (-0.0125 < z0 < -0.0085):
        z0 = -0.0105
    ty = 0.0   # a 1.5 cm stub cannot resolve the in-hand yaw; nominal
    return dict(ok=True, y0=float(y0), ty=float(ty), z0=z0, tz=0.0, x_tip=float(x_end - peg_len), n=int(sel.sum()),
                forward=False, stub=True)
