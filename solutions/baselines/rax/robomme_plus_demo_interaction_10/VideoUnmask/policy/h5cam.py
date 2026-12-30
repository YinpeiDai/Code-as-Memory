import numpy as np
from geom import Cam
FRONT_POSE = {'position_m': [0.30000004079654374, 0.0, 0.4000000783857871],
              'quaternion_wxyz': [0.6881909515745244, 0.1624598848052982, 0.16245988480529822, 0.6881909515745244]}
K = [[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]]
def front_cam():
    return Cam(FRONT_POSE, K)
def cam_from_cv_extrinsic(E):
    E = np.asarray(E, float); Rcv = E[:, :3]; t = E[:, 3]
    c = Cam(FRONT_POSE, K)
    Rwc = Rcv.T  # cam(cv)->world
    c.R = Rwc @ np.diag([1, -1, -1]); c.t = -Rcv.T @ t
    return c
