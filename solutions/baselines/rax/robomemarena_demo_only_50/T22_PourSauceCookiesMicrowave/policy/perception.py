"""Object anchors from depth back-projection via arena_pixel_to_position.

The agentview camera is fixed (identical calibration in all 50 demos), so fixed pixel
windows cover each object; points are filtered by world-frame boxes.
"""
import math
import parse

# Demo agentview calibration (used only for pixel-convention checks / windows)
K_AV = [[231.76450198781714, 0.0, 127.5], [0.0, 309.01933598375615, 127.5], [0.0, 0.0, 1.0]]
E_AV = [[-7.268184498698815e-08, 0.9999999999999858, -1.521152659944569e-07, 3.3935440507953763e-07],
        [0.6282664504107425, -7.268184498698815e-08, -0.7779982437565529, 0.4477188634947732],
        [-0.7779982437565529, -1.521152659944569e-07, -0.6282664504107283, 2.0169794929074567]]
TABLE_Z = 0.4300

# windows (u0, u1, v0, v1) inclusive, step
WIN = {
    'sauce': (88, 115, 122, 154, 1),
    'cookie': (86, 113, 154, 183, 1),
    'micro': (172, 241, 90, 176, 2),
}
# world boxes (x0, x1, y0, y1, z0, z1)
BOX = {
    'sauce': (-0.15, 0.08, -0.32, -0.08, TABLE_Z + 0.012, 0.62),
    'cookie': (0.06, 0.30, -0.32, -0.08, TABLE_Z + 0.004, TABLE_Z + 0.05),
    'micro': (-0.25, 0.30, 0.22, 0.75, TABLE_Z + 0.02, 0.9),
}
# unit-weight offsets fitted on the demonstrations (experiments/calib_offsets.py)
OFF = {
    'S': (-0.0322, -0.0105),
    'C': (-0.0046, -0.0011),
    'K': (-0.0039, -0.0011),
    'H': (-0.1227, 0.0322),
}
NOMINAL = {'S': (-0.0330, -0.2052), 'C': (0.1681, -0.1950), 'H': (0.0474, 0.4258), 'K': (0.1690, -0.1960)}
BOUND = 0.06


def project(p):
    c = [sum(E_AV[r][i] * p[i] for i in range(3)) + E_AV[r][3] for r in range(3)]
    if c[2] <= 1e-6:
        return None
    return (K_AV[0][0] * c[0] / c[2] + K_AV[0][2], K_AV[1][1] * c[1] / c[2] + K_AV[1][2])


def ray_plane(u, v, z):
    """World point where pixel (u,v)'s ray meets the plane Z=z (demo calibration)."""
    d = [(u - K_AV[0][2]) / K_AV[0][0], (v - K_AV[1][2]) / K_AV[1][1], 1.0]
    R = [row[:3] for row in E_AV]
    t = [row[3] for row in E_AV]
    C = [-sum(R[r][i] * t[r] for r in range(3)) for i in range(3)]
    D = [sum(R[r][i] * d[r] for r in range(3)) for i in range(3)]
    s = (z - C[2]) / D[2]
    return [C[i] + s * D[i] for i in range(3)]


class Scanner:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.swap = False
        self.offset = [0.0, 0.0, 0.0]
        self.ok = None
        self.calls = 0

    def _query(self, sid, pix):
        sel = []
        for (u, v) in pix:
            if self.swap:
                u, v = v, u
            sel.append({'camera': 'agentview', 'u': float(u), 'v': float(v)})
        r = self.ctx.call('arena_pixel_to_position', observation_step_id=sid, selections=sel,
                          depth_window_radius=0)
        self.calls += 1
        return parse.points(parse.text_json(r), len(sel))

    def query(self, sid, pix):
        out = []
        for i in range(0, len(pix), 32):
            chunk = pix[i:i + 32]
            try:
                pts = self._query(sid, chunk)
            except Exception as e:
                self.log('pixel_to_position failed: %r' % (e,))
                pts = [None] * len(chunk)
            for p in pts:
                out.append(None if p is None else [p[0] - self.offset[0], p[1] - self.offset[1], p[2] - self.offset[2]])
        return out

    def check(self, sid):
        """Verify pixel convention and frame with table pixels."""
        pix = [(40, 185), (60, 160), (140, 185), (150, 150), (170, 190), (70, 130), (130, 125), (210, 185)]
        best = None
        for swap in (False, True):
            self.swap = swap
            pts = self.query(sid, pix)
            errs = []
            for (u, v), p in zip(pix, pts):
                if p is None:
                    continue
                exp = ray_plane(u, v, TABLE_Z)
                errs.append(math.sqrt(sum((p[i] - exp[i]) ** 2 for i in range(3))))
            if len(errs) >= 4:
                errs.sort()
                med = errs[len(errs) // 2]
                self.log('scan check swap=%s n=%d median_err=%.4f' % (swap, len(errs), med))
                if best is None or med < best[0]:
                    best = (med, swap)
            if best is not None and best[0] < 0.01:
                break
        if best is None:
            self.ok = False
            self.swap = False
            return False
        self.swap = best[1]
        self.ok = best[0] < 0.03
        return self.ok

    def object_points(self, sid, name, max_expand=2):
        u0, u1, v0, v1, st = WIN[name]
        x0, x1, y0, y1, z0, z1 = BOX[name]
        done = set()
        pts_all = []
        for it in range(max_expand + 1):
            pix = [(u, v) for v in range(v0, v1 + 1, st) for u in range(u0, u1 + 1, st) if (u, v) not in done]
            pix = [(u, v) for (u, v) in pix if 0 <= u <= 255 and 0 <= v <= 255]
            done.update(pix)
            pts = self.query(sid, pix)
            edge = set()
            for (u, v), p in zip(pix, pts):
                if p is None:
                    continue
                if x0 < p[0] < x1 and y0 < p[1] < y1 and z0 < p[2] < z1:
                    pts_all.append(p)
                    if u - st < u0: edge.add('l')
                    if u + st > u1: edge.add('r')
                    if v - st < v0: edge.add('t')
                    if v + st > v1: edge.add('b')
            if not edge or it == max_expand:
                break
            self.log('%s touches window edge %s; expanding' % (name, sorted(edge)))
            m = 6 * st
            if 'l' in edge: u0 -= m
            if 'r' in edge: u1 += m
            if 't' in edge: v0 -= m
            if 'b' in edge: v1 += m
        return pts_all


def pct(vals, q):
    s = sorted(vals)
    if not s:
        return None
    k = (len(s) - 1) * q / 100.0
    f = int(math.floor(k))
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def robust_min(vals, tol=0.004, need=3):
    s = sorted(vals)
    for i, v in enumerate(s):
        j = i
        while j < len(s) and s[j] - v <= tol:
            j += 1
        if j - i >= need:
            return v
    return s[0] if s else None


def robust_max(vals, tol=0.004, need=3):
    m = robust_min([-v for v in vals], tol, need)
    return None if m is None else -m


def mean(v):
    return sum(v) / len(v) if v else None


def _bounded(key, xy, log):
    n = NOMINAL[key]
    if xy is None or abs(xy[0] - n[0]) > BOUND or abs(xy[1] - n[1]) > BOUND:
        log('anchor %s out of bounds or missing (%s); using nominal %s' % (key, xy, n))
        return n, False
    return xy, True


def sauce_anchor(pts, log):
    if len(pts) < 20:
        return _bounded('S', None, log)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return _bounded('S', (pct(xs, 95) + OFF['S'][0], mean(ys) + OFF['S'][1]), log)


def cookie_feature(pts):
    if len(pts) < 15:
        return None
    return (mean([p[0] for p in pts]), mean([p[1] for p in pts]))


def micro_anchor(pts, log):
    if len(pts) < 100:
        return _bounded('H', None, log)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return _bounded('H', (robust_max(xs) + OFF['H'][0], robust_min(ys) + OFF['H'][1]), log)
