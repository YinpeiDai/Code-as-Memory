"""Camera models derived from the 50 demonstrations (constant across all layouts)."""
import numpy as np

AGENT_K = np.array([[231.76450329, 0.0, 127.5], [0.0, 309.01933772, 127.5], [0.0, 0.0, 1.0]])
AGENT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.62827, 0.0, -0.77800, 0.44770],
                    [-0.77800, 0.0, -0.62827, 2.01700]])
WRIST_K = np.array([[125.10963579, 0.0, 127.5], [0.0, 166.81284772, 127.5], [0.0, 0.0, 1.0]])
# wrist camera pose in the TCP frame
CAM_IN_TCP_P = np.array([0.05, 0.0, -0.097])
CAM_IN_TCP_R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rotvec_to_matrix(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv)
    if th < 1e-9:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def wrist_extrinsic(tcp_pos, tcp_rotvec=None):
    """World->camera [R|t] for the wrist camera given the TCP pose."""
    Rw = rotvec_to_matrix(tcp_rotvec if tcp_rotvec is not None else [np.pi, 0, 0])
    Rc = Rw @ CAM_IN_TCP_R          # camera axes in world
    pc = np.asarray(tcp_pos, float) + Rw @ CAM_IN_TCP_P
    R = Rc.T
    t = -R @ pc
    return np.concatenate([R, t[:, None]], 1)


def project(K, E, pts):
    pts = np.atleast_2d(pts)
    pc = pts @ E[:, :3].T + E[:, 3]
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3], pc[:, 2]


def backproject_depth(K, E, uv, depth):
    """uv: Nx2 pixel coords, depth: N optical-axis metres -> Nx3 world."""
    uv = np.atleast_2d(uv).astype(float)
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * depth
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * depth
    pc = np.stack([x, y, depth], 1)
    return (pc - E[:, 3]) @ E[:, :3]


def ray_plane(K, E, uv, z_plane):
    """Intersect pixel rays with the world plane z=z_plane."""
    uv = np.atleast_2d(uv).astype(float)
    R = E[:, :3]; t = E[:, 3]
    c = -R.T @ t
    dc = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)
    dw = dc @ R
    s = (z_plane - c[2]) / dw[:, 2]
    return c + s[:, None] * dw


def matrix_to_rotvec(R):
    R = np.asarray(R, float)
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: axis from the largest diagonal element
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        ax = M[:, i] / np.sqrt(max(M[i, i], 1e-12))
        return ax * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


R_DOWN = np.diag([1.0, -1.0, -1.0])  # rotvec (pi, 0, 0): gripper pointing down, fingers close along world y


def orientation_error(rotvec):
    """World-frame rotation vector taking the current orientation to R_DOWN."""
    Rc = rotvec_to_matrix(rotvec)
    return matrix_to_rotvec(R_DOWN @ Rc.T)
