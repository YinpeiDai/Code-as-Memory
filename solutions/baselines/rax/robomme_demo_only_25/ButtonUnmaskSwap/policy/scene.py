"""Scene perception on parsed observations (front camera)."""
import json
import os

import numpy as np

from geom import backproject, plane_project
from percep import white_mask, in_region, cube_positions, square_yaw
from tracker import cluster_init, track_update, init_containers

HERE = os.path.dirname(os.path.abspath(__file__))
_C = json.load(open(os.path.join(HERE, 'calib.json')))
FRONT_K = np.array(_C['front_K'], dtype=np.float64)
FRONT_E = np.array(_C['front_E'], dtype=np.float64)

# offsets measured on 25 demos: expert grasp/press xy = perceived centroid + offset
OFF_DEPTH_ALL = np.array([-0.020, 0.0])
OFF_DEPTH_TOP = np.array([-0.010, 0.0])
OFF_PLANE_ALL = np.array([-0.011, 0.0])
OFF_PLANE_TOP = np.array([-0.015, 0.0])
OFF_BUTTON = np.array([-0.017, 0.0])

CONT_REGION_D = (-0.13, 0.32, -0.42, 0.42, 0.012, 0.13)
CUBE_REGION_D = (-0.13, 0.32, -0.42, 0.42, 0.005, 0.08)
CONT_REGION_P = (-0.10, 0.32, -0.42, 0.42, -1, 1)
CUBE_REGION_P = (-0.11, 0.32, -0.42, 0.42, -1, 1)

_P04 = plane_project(FRONT_K, FRONT_E, 0.04)
_P02 = plane_project(FRONT_K, FRONT_E, 0.02)
_P075 = plane_project(FRONT_K, FRONT_E, 0.075)
_ALL = np.ones((256, 256), bool)


def choose_calib(obs):
    """Return (K, E_w2c) for the front camera. Hard-coded demo calibration unless the
    observation provides a clearly different, plausible one."""
    K, E = FRONT_K, FRONT_E
    c = obs.calib.get('front') or {}
    note = 'hardcoded'
    for name, M in c.items():
        if name == 'K':
            continue
        M = np.asarray(M)[:3, :4]
        R, t = M[:, :3], M[:, 3]
        cands = [('w2c', M), ('c2w', np.hstack([R.T, (-R.T @ t)[:, None]]))]
        for conv, Mw2c in cands:
            Rw, tw = Mw2c[:, :3], Mw2c[:, 3]
            C = -Rw.T @ tw
            if np.allclose(Mw2c, FRONT_E, atol=2e-3):
                return K, E, 'hardcoded(matches %s %s)' % (name, conv)
        note = 'hardcoded(provided %s differs)' % name
    return K, E, note


class Perceiver:
    def __init__(self, log):
        self.log = log
        self.mode = None  # 'depth' or 'plane'
        self.K, self.E = FRONT_K, FRONT_E

    def front_points(self, obs):
        """returns (P HxWx3, valid HxW, mode)."""
        rgb = obs.rgb.get('front')
        d = obs.depth.get('front')
        if d is not None and d.shape == (256, 256):
            P, v = backproject(d * 1000.0, self.K, self.E)  # backproject expects mm
            # validate: table region near image bottom should be z~0
            tb = P[200:250, 60:200][..., 2][v[200:250, 60:200]]
            if tb.size > 500 and abs(np.median(tb)) < 0.012:
                if self.mode != 'depth':
                    self.log('perception mode -> depth (table z median %.4f)' % np.median(tb))
                self.mode = 'depth'
                return P, v, 'depth'
            else:
                if self.mode != 'plane':
                    self.log('depth present but invalid (table z median %s); using plane mode' % (np.median(tb) if tb.size else None))
        if self.mode != 'plane':
            self.log('perception mode -> plane')
        self.mode = 'plane'
        return _P04, _ALL, 'plane'

    def cubes(self, obs):
        rgb = obs.rgb.get('front')
        if rgb is None:
            return {}
        P, v, mode = self.front_points(obs)
        if mode == 'depth':
            c = cube_positions(rgb, P, v, CUBE_REGION_D)
        else:
            c = cube_positions(rgb, _P02, _ALL, CUBE_REGION_P)
        return {k: np.asarray(p[:2]) for k, (p, n) in c.items()}

    def container_pts(self, obs):
        rgb = obs.rgb.get('front')
        if rgb is None:
            return np.zeros((0, 3))
        P, v, mode = self.front_points(obs)
        reg = CONT_REGION_D if mode == 'depth' else CONT_REGION_P
        m = white_mask(rgb) & v & in_region(P, reg)
        return P[m]

    def buttons(self, obs):
        rgb = obs.rgb.get('front')
        if rgb is None:
            return []
        P, v, mode = self.front_points(obs)
        if mode == 'depth':
            m = v & (P[..., 0] < -0.12) & (P[..., 0] > -0.36) & (P[..., 2] > 0.003) & (P[..., 2] < 0.08) & (np.abs(P[..., 1]) < 0.32)
            pts = P[m]
        else:
            m = white_mask(rgb) & (_P02[..., 0] < -0.10) & (_P02[..., 0] > -0.36) & (np.abs(_P02[..., 1]) < 0.32)
            pts = _P02[m]
        cs = cluster_init(pts, min_pts=20)
        cs = [np.asarray(c) + OFF_BUTTON for c in cs]
        return cs

    def container_detail(self, obs, center):
        """refined grasp xy and yaw (in [-pi/4, pi/4)) for container near tracked center."""
        rgb = obs.rgb.get('front')
        P, v, mode = self.front_points(obs)
        if mode == 'depth':
            near = np.linalg.norm(P[..., :2] - center, axis=-1) < 0.04
            m = white_mask(rgb) & v & (P[..., 2] > 0.06) & (P[..., 2] < 0.095) & near
            if m.sum() >= 30:
                th, side = square_yaw(P[m][:, :2])
                return P[m][:, :2].mean(0) + OFF_DEPTH_TOP, th, int(m.sum()), side
            return center + OFF_DEPTH_ALL, None, int(m.sum()), None
        rgbi = rgb.astype(np.int32)
        near = np.linalg.norm(_P075[..., :2] - (center + np.array([0.004, 0])), axis=-1) < 0.04
        m = (rgbi.min(-1) >= 225) & (rgbi.max(-1) - rgbi.min(-1) < 10) & near
        if m.sum() >= 30:
            th, side = square_yaw(_P075[m][:, :2])
            return _P075[m][:, :2].mean(0) + OFF_PLANE_TOP, th, int(m.sum()), side
        return center + OFF_PLANE_ALL, None, int(m.sum()), None


class ContainerTracker:
    def __init__(self, log):
        self.log = log
        self.cubes = None
        self.cube_hist = []
        self.centers = None
        self.labels = None
        self.last_move_step = None
        self.hist = []
        self.n_updates = 0

    def update(self, perc, obs, step):
        pts = perc.container_pts(obs)
        if self.centers is None:
            c = perc.cubes(obs)
            if len(c) == 3:
                self.cubes = c
                return 'cubes'
            if self.cubes is None:
                if len(c) > 0:
                    # partial view; keep what we have
                    self.cube_hist.append(c)
                return 'nocubes'
            if len(pts) < 300:
                return 'waiting'
            self.centers, self.labels = init_containers(pts, self.cubes)
            self.last_move_step = step
            self.log('containers appeared at step %s: %s' % (step, [(l, np.round(c, 3).tolist()) for l, c in zip(self.labels, self.centers)]))
            return 'init'
        new, cnt = track_update(pts, self.centers)
        mv = np.linalg.norm(new - self.centers, axis=1)
        if mv.max() > 0.003:
            self.last_move_step = step
        self.centers = new
        self.n_updates += 1
        self.hist.append((step, np.round(new, 4).tolist(), cnt.tolist()))
        return 'track'

    def get(self, color):
        if self.labels is None or color not in self.labels:
            return None
        return self.centers[self.labels.index(color)].copy()
