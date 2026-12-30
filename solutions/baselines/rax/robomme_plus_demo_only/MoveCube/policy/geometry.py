"""Fixed front-camera geometry (OpenCV convention, world->camera extrinsic)."""
import numpy as np

FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.8944000005722046, 0.0, -0.4472000002861023, -0.08940000087022781],
                    [-0.4472000002861023, 0.0, -0.8944000005722046, 0.4918999969959259]])


def set_front(K=None, E=None):
    global FRONT_K, FRONT_E
    if K is not None:
        FRONT_K = np.asarray(K, dtype=float).reshape(3, 3)
    if E is not None:
        E = np.asarray(E, dtype=float)
        FRONT_E = E[:3, :4]


def project(p, K=None, E=None):
    K = FRONT_K if K is None else K
    E = FRONT_E if E is None else E
    p = np.atleast_2d(np.asarray(p, dtype=float))
    pc = p @ E[:, :3].T + E[:, 3]
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3], pc[:, 2]


def ray(u, v, K=None, E=None):
    K = FRONT_K if K is None else K
    E = FRONT_E if E is None else E
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    d_cam = np.linalg.solve(K, np.array([u, v, 1.0]))
    d = R.T @ d_cam
    return C, d / np.linalg.norm(d)


def pixel_to_plane(u, v, z, K=None, E=None):
    C, d = ray(u, v, K, E)
    s = (z - C[2]) / d[2]
    return C + s * d


def pixels_to_plane(us, vs, z, K=None, E=None):
    K = FRONT_K if K is None else K
    E = FRONT_E if E is None else E
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    pix = np.stack([us, vs, np.ones_like(us)], 1).astype(float)
    dc = np.linalg.solve(K, pix.T).T
    d = dc @ R  # (R.T @ dc.T).T
    z = np.broadcast_to(np.asarray(z, dtype=float), (len(us),))
    s = (z - C[2]) / d[:, 2]
    return C + s[:, None] * d


def depth_to_points(depth_m, us, vs, K=None, E=None):
    """Back-project pixels with z-depth (metres along optical axis)."""
    K = FRONT_K if K is None else K
    E = FRONT_E if E is None else E
    R, t = E[:, :3], E[:, 3]
    pix = np.stack([us, vs, np.ones_like(us)], 1).astype(float)
    dc = np.linalg.solve(K, pix.T).T * depth_m[:, None]
    return (dc - t) @ R
