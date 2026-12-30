"""Franka Panda forward kinematics (modified DH) -> TCP pose in world (base offset fitted on demos)."""
import numpy as np

_A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
_D = [0.333, 0, 0.316, 0, 0.384, 0, 0]
_AL = [0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2]
BASE = np.array([-0.615, 0.0, 0.0])
TCP_OFFSET = 0.107 + 0.1034


def _mdh(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -sa * d],
                     [st * sa, ct * sa, ca, ca * d],
                     [0, 0, 0, 1]])


def fk(q, tcp_offset=None, base=None):
    T = np.eye(4)
    for i in range(7):
        T = T @ _mdh(_A[i], _D[i], _AL[i], q[i])
    F = np.eye(4)
    F[2, 3] = TCP_OFFSET if tcp_offset is None else tcp_offset
    c, s_ = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
    F[:2, :2] = [[c, -s_], [s_, c]]
    T = T @ F
    T[:3, 3] += BASE if base is None else base
    return T
