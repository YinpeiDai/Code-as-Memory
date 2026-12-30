"""Camera geometry: defaults fitted on the demonstrations, plus validation of live calibration."""
import numpy as np

WRIST_K = np.array([[125.10963579275574, 0.0, 127.5], [0.0, 166.8128477236743, 127.5], [0.0, 0.0, 1.0]])
AGENT_K = np.array([[231.76450198781714, 0.0, 127.5], [0.0, 309.01933598375615, 127.5], [0.0, 0.0, 1.0]])
AGENT_E = np.array([[-7.268184498698815e-08, 0.9999999999999858, -1.521152659944569e-07, 3.3935440507953763e-07],
                    [0.6282664504107425, -7.268184498698815e-08, -0.7779982437565529, 0.4477188634947732],
                    [-0.7779982437565529, -1.521152659944569e-07, -0.6282664504107283, 2.0169794929074567]])
# camera-to-world rotation = R_eef @ A ; camera centre = p + R_eef @ B  (exact on demos)
WRIST_A = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
WRIST_B = np.array([0.05, 0.0, -0.097])


def rotvec_to_matrix(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv)
    if th < 1e-9:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def matrix_to_rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def wrist_E_from_pose(pos, aa):
    Re = rotvec_to_matrix(aa)
    Rcw = Re @ WRIST_A
    C = np.asarray(pos, float) + Re @ WRIST_B
    R = Rcw.T
    t = -R @ C
    return np.concatenate([R, t[:, None]], 1)


def normalize_extrinsic(m):
    """Return (world->camera 3x4) candidates for a 3x4/4x4 matrix of unknown direction."""
    m = np.asarray(m, float)
    if m.shape == (4, 4):
        m = m[:3, :]
    R = m[:, :3]; t = m[:, 3]
    c1 = m.copy()
    Ri = R.T
    c2 = np.concatenate([Ri, (-Ri @ t)[:, None]], 1)
    return [c1, c2]


def camera_centre(E):
    R = E[:, :3]; t = E[:, 3]
    return -R.T @ t


def pick_wrist_E(cands, pos, aa):
    """Choose a live wrist extrinsic consistent with the pose model; else the pose model."""
    model = wrist_E_from_pose(pos, aa) if pos is not None and aa is not None else None
    best = None
    for key, m in cands or []:
        for E in normalize_extrinsic(m):
            if abs(np.linalg.det(E[:, :3]) - 1) > 0.05:
                continue
            # OpenCV vs OpenGL axes: try flipping y,z
            for flip in (np.diag([1, 1, 1]), np.diag([1, -1, -1])):
                E2 = flip @ E
                if model is not None:
                    dc = np.linalg.norm(camera_centre(E2) - camera_centre(model))
                    dr = np.linalg.norm(E2[:, :3] - model[:, :3])
                    score = dc + 0.1 * dr
                else:
                    # camera should look down (optical axis world-z negative)
                    score = E2[2, 2] + 1.0
                if best is None or score < best[0]:
                    best = (score, E2)
    if best is not None and (model is None or best[0] < 0.03):
        return best[1], 'live'
    return model, 'model'


def pick_agent_E(cands):
    best = None
    for key, m in cands or []:
        for E in normalize_extrinsic(m):
            for flip in (np.diag([1, 1, 1]), np.diag([1, -1, -1])):
                E2 = flip @ E
                d = np.linalg.norm(E2 - AGENT_E)
                if best is None or d < best[0]:
                    best = (d, E2)
    if best is not None and best[0] < 0.1:
        return best[1], 'live'
    return AGENT_E, 'model'


def depth_candidates(raw):
    """Yield (name, depth_m) interpretations of a raw depth array."""
    a = np.asarray(raw)
    if a.ndim == 3:
        a = a[..., 0]
    a = a.astype(np.float64)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return []
    mx = np.percentile(finite, 99)
    out = []
    if mx > 30:      # integer millimetres (or 0.1 mm)
        out.append(('mm', a / 1000.0))
        out.append(('0.1mm', a / 10000.0))
    else:
        out.append(('m', a))
        if mx <= 1.0:
            out.append(('m_x10', a * 10.0))
    res = []
    for n, d in out:
        res.append((n, d))
        res.append((n + '_flipud', d[::-1].copy()))
    return res


def backproject(depth_m, K, E):
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_m
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], -1)
    R = E[:, :3]; t = E[:, 3]
    pw = (pc - t) @ R
    bad = ~(z > 0.02) | ~np.isfinite(z)
    pw[bad] = np.nan
    return pw


def plane_score(P):
    """Fraction of points on the cabinet-top / table planes (wrist looking down over the scene)."""
    z = P[..., 2]
    ok = np.isfinite(z)
    if ok.sum() == 0:
        return 0.0
    zz = z[ok]
    return float(((np.abs(zz - 0.662) < 0.01) | (np.abs(zz - 0.43) < 0.012)).mean())
