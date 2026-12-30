"""Panda forward kinematics (pure numpy), validated offline against demo tcp."""
import numpy as np

_DH = [  # a, d, alpha (modified DH, Craig)
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
]
BASE = np.array([-0.615, 0.0, 0.0])


def _tf(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca],
                     [0, 0, 0, 1.0]])


def fk(q, tcp_offset=0.1034, base=BASE):
    T = np.eye(4)
    T[:3, 3] = base
    for (a, d, al), th in zip(_DH, q[:7]):
        T = T @ _tf(a, d, al, th)
    T = T @ _tf(0, 0.107, 0, 0)  # flange
    c, s = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
    Rh = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, tcp_offset], [0, 0, 0, 1.0]])
    T = T @ Rh
    return T
