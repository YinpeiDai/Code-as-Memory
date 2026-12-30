"""Franka Panda forward kinematics (modified DH), world frame = base at BASE_POS."""
import numpy as np

BASE_POS = np.array([-0.615, 0.0, 0.0])
DH = [  # a, d, alpha  (Craig convention: transform = RotX(alpha) TransX(a) RotZ(theta) TransZ(d))
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
]
FLANGE_D = 0.107
TCP_D = 0.1034
HAND_YAW = -np.pi / 4
HOME_Q = np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, 0.7854])


def _T(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca],
                     [0, 0, 0, 1]])


def fk(q, tcp_d=TCP_D, hand_yaw=HAND_YAW, base=BASE_POS):
    T = np.eye(4)
    T[:3, 3] = base
    for (a, d, al), th in zip(DH, q[:7]):
        T = T @ _T(a, d, al, th)
    T = T @ _T(0, FLANGE_D, 0, hand_yaw)
    T = T @ _T(0, tcp_d, 0, 0)
    return T[:3, 3].copy(), T[:3, :3].copy()
