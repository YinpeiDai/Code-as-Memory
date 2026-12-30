"""Front-camera perception for StopCube v2 (static front camera, bundled empty-table background)."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None

FG = 25
CUBE_Z = 0.02
BTN_OFFSET = np.array([-0.0087, 0.0017])   # demo expert press xy - cap-top depth centroid (3 demos)


def load():
    bg = np.load(os.path.join(HERE, 'bg_front.npy')).astype(np.int16)
    cal = json.load(open(os.path.join(HERE, 'front_calib.json')))
    return bg, np.array(cal['K'], float), np.array(cal['E'], float)


def label(m):
    if ndi is not None:
        lab, n = ndi.label(m)
        return lab, n
    # simple BFS fallback
    h, w = m.shape
    lab = np.zeros((h, w), np.int32)
    n = 0
    for y0, x0 in zip(*np.nonzero(m)):
        if lab[y0, x0]:
            continue
        n += 1
        st = [(y0, x0)]
        lab[y0, x0] = n
        while st:
            y, x = st.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and m[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    st.append((yy, xx))
    return lab, n


def dilate(m, it=1):
    if ndi is not None:
        return ndi.binary_dilation(m, iterations=it)
    out = m.copy()
    for _ in range(it):
        o = out.copy()
        o[1:] |= out[:-1]; o[:-1] |= out[1:]; o[:, 1:] |= out[:, :-1]; o[:, :-1] |= out[:, 1:]
        out = o
    return out


def masks(im):
    im = im.astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    white = (r > 185) & (g > 185) & (b > 185)
    grey = (np.abs(r - g) < 20) & (np.abs(g - b) < 20) & (r <= 185) & (r > 60)
    return white, grey


def blobs(im, bg, exclude=None, min_px=8, thresh=FG):
    fg = np.abs(im.astype(np.int16) - bg).max(-1) > thresh
    if exclude is not None:
        fg &= ~exclude
    lab, n = label(fg)
    white, grey = masks(im)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        c = int(m.sum())
        if c < min_px:
            continue
        ys, xs = np.nonzero(m)
        out.append(dict(id=i, n=c, u=float(xs.mean()), v=float(ys.mean()), white=float(white[m].mean()),
                        grey=float(grey[m].mean()), mask=m))
    return out, lab


def backproject(us, vs, depth_m, K, E):
    R, t = E[:, :3], E[:, 3]
    z = depth_m
    xc = np.stack([(us - K[0, 2]) / K[0, 0] * z, (vs - K[1, 2]) / K[1, 1] * z, z], -1)
    return (xc - t) @ R


def pixel_to_plane(u, v, zp, K, E):
    R, t = E[:, :3], E[:, 3]
    c = -R.T @ t
    d = R.T @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    s = (zp - c[2]) / d[2]
    return c + s * d


def world_to_pixel(p, K, E):
    xc = E[:, :3] @ np.asarray(p, float) + E[:, 3]
    if xc[2] <= 1e-6:
        return None
    return np.array([K[0, 0] * xc[0] / xc[2] + K[0, 2], K[1, 1] * xc[1] / xc[2] + K[1, 2]])


def robot_exclusion(shape, K, E, tcp, base=(-0.615, 0.0, 0.35), width=22):
    h, w = shape
    m = np.zeros((h, w), bool)
    if tcp is None:
        return m
    yy, xx = np.mgrid[0:h, 0:w]
    tcp = np.asarray(tcp, float)
    pg = world_to_pixel(tcp, K, E)
    if pg is None:
        return m
    for zo in (0.0, 0.05, 0.10):
        p = world_to_pixel(tcp + np.array([0, 0, zo]), K, E)
        if p is not None:
            m |= (xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= width ** 2
    pb = world_to_pixel(np.asarray(base, float), K, E)
    if pb is not None:
        ab = pg - pb
        L2 = float(ab @ ab) + 1e-9
        tt = np.clip(((xx - pb[0]) * ab[0] + (yy - pb[1]) * ab[1]) / L2, 0, 1)
        m |= (xx - (pb[0] + tt * ab[0])) ** 2 + (yy - (pb[1] + tt * ab[1])) ** 2 <= width ** 2
    return m


def heights(depth_mm, K, E):
    h, w = depth_mm.shape
    vs, us = np.mgrid[0:h, 0:w].astype(float)
    dm = depth_mm / 1000.0
    p = backproject(us, vs, dm, K, E)
    z = p[..., 2]
    z[dm < 0.05] = np.nan
    return p, z


def find_static(im, depth_mm, bg, K, E, exclude=None):
    """Button (press xy) via cap-top depth points; target centre via white ring pixels at disc height."""
    res = dict(ok=False, notes=[])
    bl, lab = blobs(im, bg, exclude=exclude)
    white, grey = masks(im)
    pts, Z = heights(depth_mm, K, E)
    for b in bl:
        zb = Z[b['mask']]
        zb = zb[np.isfinite(zb)]
        b['zmax'] = float(np.percentile(zb, 97)) if len(zb) else np.nan
        wz = Z[b['mask'] & white]
        wz = wz[np.isfinite(wz)]
        b['wlow'] = float(np.mean((wz > 0.008) & (wz < 0.023))) if len(wz) else 0.0
        b['nwlow'] = int(np.sum((wz > 0.008) & (wz < 0.023))) if len(wz) else 0
    # button: white base + grey cap, cap top higher than the cube top (0.030)
    bc = [b for b in bl if b['grey'] > 0.2 and b['white'] > 0.1 and b['n'] >= 40]
    if not bc:
        bc = [b for b in bl if b['grey'] > 0.3 and b['n'] >= 40]
        res['notes'].append('button fallback (no white base)')
    if not bc:
        res['notes'].append('no button')
        return res
    btn = max(bc, key=lambda b: b['n'] * min(b['grey'], 0.6) * min(b['white'], 0.4) + 1e-3 * b['n'])
    res['button_mask'] = btn['mask']
    gm = btn['mask'] & grey & np.isfinite(Z) & (Z > 0.026)
    if gm.sum() < 8:
        gm = btn['mask'] & np.isfinite(Z)
    P3 = pts[gm]
    if len(P3) >= 8:
        zt = float(np.percentile(P3[:, 2], 98))
        top = P3[P3[:, 2] > zt - 0.004]
        res['button_top_z'] = zt
        res['button_cap_xy'] = top[:, :2].mean(0)
        res['button_xy'] = top[:, :2].mean(0) + BTN_OFFSET
    else:
        p = pixel_to_plane(btn['u'], btn['v'], 0.02, K, E)
        res['button_xy'] = p[:2]
        res['notes'].append('button no depth')
    res['button_px'] = (btn['u'], btn['v'])
    # target: white ring pixels lying at disc height (z ~0.016); a white cube's top is at ~0.03
    tc = [b for b in bl if b['id'] != btn['id'] and b['nwlow'] >= 12 and b['n'] >= 30]
    if not tc:
        res['notes'].append('no target')
        return res
    tb = max(tc, key=lambda b: b['nwlow'])
    wm = tb['mask'] & white & np.isfinite(Z) & (Z > 0.008) & (Z < 0.023)
    ys, xs = np.nonzero(wm)
    tpx = np.array([np.median(xs), np.median(ys)], float)
    res['target_px'] = tpx
    res['target_xy'] = pixel_to_plane(tpx[0], tpx[1], 0.0162, K, E)[:2]
    r = np.percentile(np.hypot(xs - tpx[0], ys - tpx[1]), 95)
    res['target_r_px'] = float(min(max(r * 1.25 + 2, 7), 16))
    res['target_blob_n'] = tb['n']
    res['ok'] = True
    return res


def disc(shape, c, r):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r


class Tracker:
    """Cube tracking against a scene background (bundled bg + button + clean target disc)."""

    def __init__(self, bg, K, E, static, frame0):
        self.bg0, self.K, self.E = bg, K, E
        self.st = static
        self.sb = bg.copy()
        bm = dilate(static['button_mask'], 2)
        self.sb[bm] = frame0.astype(np.int16)[bm]
        self.btn_excl = dilate(static['button_mask'], 3)
        self.tdisc = disc(bg.shape[:2], static['target_px'], static['target_r_px'])
        self.target_clean = False
        self.prev = None
        self.track = []        # (t, x, y, n)
        self.miss = 0
        self.thresh = FG

    def paste_target(self, frame):
        self.sb[self.tdisc] = frame.astype(np.int16)[self.tdisc]
        self.target_clean = True

    def update(self, t, frame, tcp):
        ex = robot_exclusion(frame.shape[:2], self.K, self.E, tcp) | self.btn_excl
        if not self.target_clean:
            ex = ex | self.tdisc
        bl, _ = blobs(frame, self.sb, exclude=ex, min_px=10, thresh=self.thresh)
        c = [b for b in bl if 10 <= b['n'] <= 700]
        if self.prev is not None:
            lim = 18 + 6 * min(self.miss, 5)
            c = [b for b in c if np.hypot(b['u'] - self.prev[0], b['v'] - self.prev[1]) <= lim]
            b = min(c, key=lambda b: np.hypot(b['u'] - self.prev[0], b['v'] - self.prev[1])) if c else None
        else:
            b = max(c, key=lambda b: b['n']) if c else None
        if b is None:
            self.miss += 1
            if self.miss > 12:
                self.prev = None
            return None
        self.miss = 0
        self.last_mask = b['mask']
        self.prev = (b['u'], b['v'])
        xy = pixel_to_plane(b['u'], b['v'], CUBE_Z, self.K, self.E)[:2]
        self.track.append((t, float(xy[0]), float(xy[1]), b['n']))
        d = float(np.hypot(*(xy - self.st['target_xy'])))
        if not self.target_clean and d > 0.06:
            self.paste_target(frame)
        return xy
