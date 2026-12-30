"""Perception from the fixed agentview camera: cabinet handle position, cookies and butter."""
import numpy as np


class Perception:
    def __init__(self, params, log):
        self.p = params
        self.log = log
        self.K = np.array(params['K'])
        E = np.array(params['E'])
        self.R = E[:, :3]
        self.t = E[:, 3]
        self.C = -self.R.T @ self.t
        self.ref_agent = np.array(params['ref_agent'])
        self.ref_wrist = np.array(params['ref_wrist'])

    # ------------------------------------------------------------ camera id
    @staticmethod
    def _small(img):
        h, w = img.shape[:2]
        if h % 64 or w % 64:
            ys = (np.arange(64) * h // 64)
            xs = (np.arange(64) * w // 64)
            return img[ys][:, xs].astype(float)
        return img.astype(float).reshape(64, h // 64, 64, w // 64, 3).mean((1, 3))

    def pick_agentview(self, imgs):
        """Return (img in demo orientation, transform name, index, score) or None."""
        best = None
        for i, im in enumerate(imgs):
            if im is None or im.ndim != 3 or im.shape[0] < 64 or im.shape[1] < 64:
                continue
            for name, f in (('id', lambda a: a), ('flipud', lambda a: a[::-1]), ('fliplr', lambda a: a[:, ::-1]),
                            ('rot180', lambda a: a[::-1, ::-1])):
                a = f(im)
                s = np.abs(self._small(a) - self.ref_agent).mean()
                if best is None or s < best[3]:
                    best = (a, name, i, s)
        return best

    @staticmethod
    def to_raw_uv(u, v, transform, shape):
        h, w = shape[:2]
        if transform == 'flipud':
            return u, h - 1 - v
        if transform == 'fliplr':
            return w - 1 - u, v
        if transform == 'rot180':
            return w - 1 - u, h - 1 - v
        return u, v

    # ------------------------------------------------------------ geometry
    def ray_plane(self, u, v, z):
        d = self.R.T @ np.linalg.inv(self.K) @ np.array([u, v, 1.0])
        s = (z - self.C[2]) / d[2]
        return self.C + s * d

    # ------------------------------------------------------------ cabinet
    def cabinet_feats(self, img):
        s = img.astype(float).sum(2)
        roi = s[100:195, 160:252]
        w = np.clip((300 - roi) / 250, 0, 1)
        V, U = np.mgrid[100:195, 160:252]
        tot = w.sum()
        cu = (w * U).sum() / tot
        cv = (w * V).sum() / tot
        return np.array([cu, cv, tot])

    def cabinet_from_image(self, img):
        f = self.cabinet_feats(img)
        cols = self.p['cab_cols']
        x = np.r_[f[cols], 1.0]
        coef = np.array(self.p['cab_coef'])
        hx, hy = x @ coef
        lo = np.array(self.p['cab_feat_min'])
        hi = np.array(self.p['cab_feat_max'])
        span = hi - lo
        inrange = bool(np.all(f[cols] > lo - 0.5 * span - 1e-9) and np.all(f[cols] < hi + 0.5 * span + 1e-9))
        self.log('cabinet feats %s -> hx %.4f hy %.4f inrange %s' % (np.round(f, 2).tolist(), hx, hy, inrange))
        return float(hx), float(hy), inrange

    def plausible_handle(self, hx, hy, margin=0.03):
        a, b = self.p['hx_range']
        c, d = self.p['hy_range']
        return (a - margin) <= hx <= (b + margin) and (c - margin) <= hy <= (d + margin)

    @staticmethod
    def cabinet_grid():
        us = np.arange(172, 250, 4)
        vs = np.arange(100, 190, 4)
        return [(int(u), int(v)) for v in vs for u in us]

    @staticmethod
    def cabinet_from_points(pts):
        P = np.array([p for p in pts if p is not None], dtype=float)
        if len(P) < 30:
            return None
        m = (P[:, 1] > 0.3) & (P[:, 1] < 0.8) & (P[:, 0] > -0.2) & (P[:, 0] < 0.45) & (P[:, 2] > 0.5) & (P[:, 2] < 0.72)
        Q = P[m]
        if len(Q) < 30:
            return None
        xmax = np.percentile(Q[:, 0], 99)
        F = Q[Q[:, 0] < xmax - 0.03]
        if len(F) < 15:
            return None
        hx = xmax - 0.1251
        hy = np.percentile(F[:, 1], 20) - 0.0167
        return float(hx), float(hy)

    # ------------------------------------------------------------ small objects
    @staticmethod
    def _components(mask):
        h, w = mask.shape
        lab = np.zeros((h, w), dtype=int)
        comps = []
        n = 0
        for y in range(h):
            for x in range(w):
                if mask[y, x] and lab[y, x] == 0:
                    n += 1
                    stack = [(y, x)]
                    lab[y, x] = n
                    pts = []
                    while stack:
                        cy, cx = stack.pop()
                        pts.append((cy, cx))
                        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and lab[ny, nx] == 0:
                                lab[ny, nx] = n
                                stack.append((ny, nx))
                    comps.append(np.array(pts))
        return comps

    def detect_blob(self, img, nom_uv, win=14, thr=360, min_px=15):
        s = img.astype(float).sum(2)
        u0, v0 = int(round(nom_uv[0])), int(round(nom_uv[1]))
        sub = s[v0 - win:v0 + win + 1, u0 - win:u0 + win + 1]
        m = sub < thr
        best = None
        for c in self._components(m):
            if len(c) < min_px:
                continue
            vs, us = c[:, 0], c[:, 1]
            d = np.hypot(us.mean() - win, vs.mean() - win)
            if best is None or d < best[0]:
                best = (d, us, vs)
        if best is None:
            return None
        _, us, vs = best
        uc = (us.min() + us.max()) / 2 + u0 - win
        vc = (vs.min() + vs.max()) / 2 + v0 - win
        return float(uc), float(vc), int(len(us))

    def object_xy(self, img, which):
        nom_uv = self.p[which + '_uv']
        nom = np.array(self.p[which + '_nom'])
        off = np.array(self.p[which + '_off'])
        det = self.detect_blob(img, nom_uv) if img is not None else None
        if det is None:
            self.log('%s: no blob, using nominal %s' % (which, nom.tolist()))
            return nom, False
        uc, vc, npx = det
        P = self.ray_plane(uc, vc, self.p['obj_plane_z'])
        xy = P[:2] + off
        if np.linalg.norm(xy - nom) > 0.05 or npx < 25 or npx > 400:
            self.log('%s: implausible blob %s npx %d -> nominal' % (which, np.round(xy, 4).tolist(), npx))
            return nom, False
        self.log('%s: blob uv (%.1f,%.1f) npx %d -> xy %s' % (which, uc, vc, npx, np.round(xy, 4).tolist()))
        return xy, True
