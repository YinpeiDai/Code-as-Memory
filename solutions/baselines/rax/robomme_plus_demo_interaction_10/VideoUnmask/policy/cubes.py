"""Detect coloured cubes in a frame using RGB + depth back-projection, and cluster sightings over the video."""
import numpy as np
from color import rgb_to_hsv
try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
    ndi = None

COLORS = ('red', 'green', 'blue')

def color_masks(rgb):
    H, S, V = rgb_to_hsv(rgb)
    sat = (S > 0.45) & (V > 0.15)
    return {'red': sat & ((H < 15) | (H > 340)),
            'orange': sat & (H > 22) & (H < 42),
            'yellow': sat & (H > 48) & (H < 72),
            'green': sat & (H > 85) & (H < 160),
            'blue': sat & (H > 200) & (H < 265),
            'purple': sat & (H > 270) & (H < 320)}

def _label(m):
    if ndi is not None:
        return ndi.label(m)
    # simple fallback BFS
    lab = np.zeros(m.shape, int); n = 0
    H, W = m.shape
    for i in range(H):
        for j in range(W):
            if m[i, j] and not lab[i, j]:
                n += 1; st = [(i, j)]; lab[i, j] = n
                while st:
                    a, b = st.pop()
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        x, y = a + da, b + db
                        if 0 <= x < H and 0 <= y < W and m[x, y] and not lab[x, y]:
                            lab[x, y] = n; st.append((x, y))
    return lab, n

def detect(rgb, depth_m, cam, zmin=0.006, zmax=0.06, min_px=6):
    """Return list of dict(color, xyz, px, uv)."""
    P = cam.cloud(depth_m)
    z = P[..., 2]
    ok = (depth_m > 0) & (z > zmin) & (z < zmax)
    out = []
    for c, m in color_masks(rgb).items():
        m = m & ok
        if m.sum() < min_px:
            continue
        lab, n = _label(m)
        for k in range(1, n + 1):
            mk = lab == k
            npx = int(mk.sum())
            if npx < min_px:
                continue
            pts = P[mk]
            vv, uu = np.nonzero(mk)
            out.append({'color': c, 'xyz': np.median(pts, 0), 'px': npx,
                        'uv': (float(uu.mean()), float(vv.mean()))})
    return out

def cluster_sightings(sightings, radius=0.03):
    """sightings: list of (t, det, cam_name). Returns clusters per color with first/last time and xy."""
    clusters = []
    for t, d, cname in sightings:
        best = None
        for cl in clusters:
            if cl['color'] != d['color']:
                continue
            dist = np.linalg.norm(cl['xy'] - d['xyz'][:2])
            if dist < radius and (best is None or dist < best[0]):
                best = (dist, cl)
        if best is None:
            clusters.append({'color': d['color'], 'xy': d['xyz'][:2].copy(), 'n': 1, 'first': t, 'last': t,
                             'pts': [d['xyz'][:2]], 'w': [d['px']], 'cams': {cname}})
        else:
            cl = best[1]
            cl['pts'].append(d['xyz'][:2]); cl['w'].append(d['px']); cl['n'] += 1
            cl['last'] = max(cl['last'], t); cl['cams'].add(cname)
            w = np.array(cl['w'], float); p = np.array(cl['pts'])
            cl['xy'] = (p * w[:, None]).sum(0) / w.sum()
    return clusters
