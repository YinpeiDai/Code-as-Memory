"""Container tracking on top-face points (world xy), observation by observation.

Each container is a track.  Every frame, the top-face points (z near the container top)
are split among the tracks by nearest predicted position; a track with enough points
takes their centroid, otherwise it coasts on its velocity and then freezes.
"""
import numpy as np

TOP_ZMIN, TOP_ZMAX = 0.066, 0.084
WS_X = (-0.47, 0.26)
WS_Y = (-0.36, 0.36)
R_ASSIGN = 0.042
MIN_PTS = 8
MIN_PTS_WRIST = 25


class Track:
    def __init__(self, tid, xy, label=None):
        self.id = tid
        self.pos = np.array(xy, float)
        self.vel = np.zeros(2)
        self.label = label
        self.seen = -1          # last step it was measured
        self.miss = 0           # consecutive frames without measurement
        self.npts = 0
        self.held = False

    def __repr__(self):
        return f'T{self.id}({self.label},{self.pos[0]:+.3f},{self.pos[1]:+.3f},m{self.miss})'


def top_points(cloud, rgb, exclude_mask=None, tcp=None, arm_r=0.075, zmin=TOP_ZMIN, zmax=TOP_ZMAX):
    """Container-top points (Nx2 world xy) from a world point cloud and RGB image."""
    im = rgb.astype(np.int16)
    mn = im.min(-1)
    sp = im.max(-1) - mn
    z = cloud[..., 2]
    x = cloud[..., 0]
    y = cloud[..., 1]
    m = (mn > 120) & (sp < 45) & (z > zmin) & (z < zmax) & (x > WS_X[0]) & (x < WS_X[1]) & (y > WS_Y[0]) & (y < WS_Y[1])
    if exclude_mask is not None:
        m &= ~exclude_mask
    P = cloud[m][:, :2]
    if tcp is not None and tcp[2] < 0.24 and len(P):
        d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
        P = P[d > arm_r]
    return P


SIDE = 0.042
_ANG = np.radians(np.arange(-45, 45, 3.0))
_CA, _SA = np.cos(_ANG), np.sin(_ANG)


def rect_fit(Q):
    """Min-area rectangle (2/98 percentiles) over yaw in [-45,45): (yaw, centre, (ext_u, ext_v))."""
    u = Q[:, :1] * _CA + Q[:, 1:2] * _SA          # N x A
    v = -Q[:, :1] * _SA + Q[:, 1:2] * _CA
    ulo, uhi = np.percentile(u, [2, 98], axis=0)
    vlo, vhi = np.percentile(v, [2, 98], axis=0)
    area = (uhi - ulo) * (vhi - vlo)
    i = int(np.argmin(area))
    a = _ANG[i]
    cu, cv = 0.5 * (ulo[i] + uhi[i]), 0.5 * (vlo[i] + vhi[i])
    c = np.array([cu * np.cos(a) - cv * np.sin(a), cu * np.sin(a) + cv * np.cos(a)])
    return float(a), c, (float(uhi[i] - ulo[i]), float(vhi[i] - vlo[i]))


def fit_square(Q, pred, tr):
    """Centre of a container top from its visible points; partial views clamp the prediction
    into the set of centres consistent with the points (square of side SIDE, track yaw)."""
    if len(Q) >= 12:
        a, c, ext = rect_fit(Q)
        if min(ext) > SIDE - 0.009 and max(ext) < SIDE + 0.012:
            tr.yaw = a
            return c, True
    a = getattr(tr, 'yaw', 0.0)
    ca, sa = np.cos(a), np.sin(a)
    u = Q[:, 0] * ca + Q[:, 1] * sa
    v = -Q[:, 0] * sa + Q[:, 1] * ca
    pu = pred[0] * ca + pred[1] * sa
    pv = -pred[0] * sa + pred[1] * ca
    lo_u, hi_u = np.percentile(u, 98) - SIDE / 2, np.percentile(u, 2) + SIDE / 2
    lo_v, hi_v = np.percentile(v, 98) - SIDE / 2, np.percentile(v, 2) + SIDE / 2
    if lo_u > hi_u:
        cu = 0.5 * (lo_u + hi_u)
    else:
        cu = min(max(pu, lo_u), hi_u)
    if lo_v > hi_v:
        cv = 0.5 * (lo_v + hi_v)
    else:
        cv = min(max(pv, lo_v), hi_v)
    return np.array([cu * ca - cv * sa, cu * sa + cv * ca]), False


class ContainerTracker:
    def __init__(self, log=print):
        self.tracks = []
        self.log = log
        self.t = -1
        self.motion = []        # (t, max displacement this frame)
        self.started = False    # containers have appeared
        self.allow_new = False

    def add(self, xy, label=None):
        tr = Track(len(self.tracks), xy, label)
        self.tracks.append(tr)
        return tr

    def by_label(self, label):
        for tr in self.tracks:
            if tr.label == label:
                return tr
        return None

    def update(self, t, P, min_pts=MIN_PTS, hold_xy=None, occluded=None):
        """P: Nx2 top points.  hold_xy: xy of the gripper when a track is held.
        occluded(xy)->bool tells whether a position is hidden from this camera."""
        dt = max(1, t - self.t) if self.t >= 0 else 1
        self.t = t
        active = [tr for tr in self.tracks if not tr.held]
        for tr in self.tracks:
            if tr.held and hold_xy is not None:
                tr.pos = np.array(hold_xy, float)
                tr.vel[:] = 0
        if not active:
            return
        pred = np.array([tr.pos + tr.vel * dt * (0.9 ** min(tr.miss, 20)) for tr in active])
        maxd = 0.0
        nfull = 0
        if len(P) == 0:
            for tr, p in zip(active, pred):
                tr.miss += 1
                tr.pos = p if tr.miss < 8 else tr.pos
                tr.npts = 0
            self.motion.append((t, 0.0, 0, len(active)))
            return
        cen = pred.copy()
        assign = None
        for _ in range(3):
            D = np.hypot(P[:, None, 0] - cen[None, :, 0], P[:, None, 1] - cen[None, :, 1])
            assign = np.argmin(D, 1)
            dmin = D[np.arange(len(P)), assign]
            ok = dmin < R_ASSIGN
            new = cen.copy()
            for k in range(len(active)):
                sel = ok & (assign == k)
                if sel.sum() >= min_pts:
                    new[k] = P[sel].mean(0)
            if np.abs(new - cen).max() < 1e-4:
                cen = new
                break
            cen = new
        counts = np.array([(ok & (assign == k)).sum() for k in range(len(active))])
        if not self.started and counts.sum() >= min_pts * 2:
            self.started = True
            self.log(f't={t} containers appeared ({int(counts.sum())} top points)')
        for k, tr in enumerate(active):
            tr.npts = int(counts[k])
            if counts[k] >= min_pts:
                Q = P[ok & (assign == k)]
                c, full = fit_square(Q, pred[k], tr)
                d = c - tr.pos
                if tr.seen >= 0 and self.started:
                    tr.vel = 0.6 * tr.vel + 0.4 * d / dt
                if full and getattr(tr, 'full', False):
                    maxd = max(maxd, float(np.hypot(*d)) / dt)
                    nfull += 1
                tr.pos = c
                tr.seen = t
                tr.miss = 0
                tr.full = full
            else:
                tr.miss += 1
                if tr.miss < 8:
                    tr.pos = pred[k]
                else:
                    tr.vel[:] = 0
        # unexplained clusters: points far from every track
        far = ~ok
        if far.sum() >= min_pts * 2:
            Q = P[far]
            # greedy cluster
            used = np.zeros(len(Q), bool)
            for i in range(len(Q)):
                if used[i]:
                    continue
                d = np.hypot(Q[:, 0] - Q[i, 0], Q[:, 1] - Q[i, 1])
                sel = (d < 0.03) & ~used
                if sel.sum() >= min_pts * 2:
                    c = Q[sel].mean(0)
                    used |= sel
                    # re-acquire the longest-missing unlabeled-or-labeled track nearest to it
                    lost = [tr for tr in active if tr.miss >= 3]
                    if lost:
                        tr = min(lost, key=lambda tr: np.hypot(*(tr.pos - c)))
                        if np.hypot(*(tr.pos - c)) < 0.10:
                            self.log(f't={t} reacquire {tr} at {np.round(c, 3)}')
                            tr.pos = c
                            tr.vel[:] = 0
                            tr.miss = 0
                            tr.seen = t
                            continue
                    if self.started and self.allow_new:
                        tr = self.add(c)
                        tr.seen = t
                        self.log(f't={t} new track {tr}')
        self.motion.append((t, maxd, nfull, len(active)))

    def moving_recently(self, window=20, thresh=0.0015):
        """True if any track moved faster than thresh m/step in the last `window` updates."""
        rec = [m[1] for m in self.motion if m[0] > self.t - window]
        return any(m > thresh for m in rec)


class XYMask:
    """Coarse occupancy grid over the workspace (5 mm cells) for static exclusion zones."""
    def __init__(self, res=0.005):
        self.res = res
        self.x0, self.y0 = WS_X[0], WS_Y[0]
        self.nx = int((WS_X[1] - WS_X[0]) / res) + 1
        self.ny = int((WS_Y[1] - WS_Y[0]) / res) + 1
        self.g = np.zeros((self.nx, self.ny), bool)

    def _idx(self, P):
        i = np.clip(((P[:, 0] - self.x0) / self.res).astype(int), 0, self.nx - 1)
        j = np.clip(((P[:, 1] - self.y0) / self.res).astype(int), 0, self.ny - 1)
        return i, j

    def add_points(self, P, margin=0.015):
        if len(P) == 0:
            return
        i, j = self._idx(P)
        g = np.zeros_like(self.g)
        g[i, j] = True
        r = int(np.ceil(margin / self.res))
        out = g.copy()
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if di * di + dj * dj <= r * r:
                    out |= np.roll(np.roll(g, di, 0), dj, 1)
        self.g |= out

    def contains(self, P):
        if len(P) == 0:
            return np.zeros(0, bool)
        i, j = self._idx(P)
        return self.g[i, j]


def wrist_finger_mask():
    """Wrist-image pixels covered by the gripper fingers / palm (static in the wrist view)."""
    m = np.zeros((256, 256), bool)
    m[185:, :95] = True
    m[185:, 215:] = True
    m[235:, 95:215] = True
    return m
