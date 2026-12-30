"""Colour-agnostic static-scene detection and cube tracking for StopCube (front camera).

Static objects (from the bundled empty-table background):
  button: blob with a white base and a grey cap (largest white*grey score)
  target: other blob containing white ring pixels (ring colours vary) -> centre = centroid of
          its white pixels; mask = ellipse fitted to the white pixels, enlarged
  cube:   any other compact foreground blob (moves)
"""
import numpy as np
import perception as P

BTN_PLANE_Z = 0.015
BTN_OFFSET = np.array([-0.009, 0.0])     # demo-fitted: blob@0.015 -> between cap centre and expert press
TGT_PLANE_Z = 0.0155
TGT_OFFSET = np.array([0.005, 0.002])    # white-centroid@0.0155 vs depth target centre (3 demos)


def white_ellipse_mask(shape, xs, ys, scale=1.45, pad=1.5):
    h, w = shape
    mu = np.array([xs.mean(), ys.mean()])
    X = np.stack([xs - mu[0], ys - mu[1]], 1).astype(float)
    C = X.T @ X / max(1, len(xs) - 1)
    # white pixels of rings: roughly uniform on annuli -> max radius in Mahalanobis units
    try:
        Ci = np.linalg.inv(C + np.eye(2) * 0.25)
    except Exception:
        Ci = np.eye(2)
    md = np.sqrt(np.einsum('ij,jk,ik->i', X, Ci, X))
    rmax = np.percentile(md, 98) if len(md) else 1.0
    yy, xx = np.mgrid[0:h, 0:w]
    D = np.stack([xx - mu[0], yy - mu[1]], -1).astype(float)
    mdg = np.sqrt(np.einsum('...i,ij,...j->...', D, Ci, D))
    return mdg <= rmax * scale + pad / np.sqrt(max(1e-6, np.linalg.eigvalsh(C).min()))


def find_static2(im, bg, K, E):
    """Returns dict(ok, button_xy, target_xy, button_mask, target_mask, notes, cube_cands)."""
    res = dict(ok=False, notes=[])
    bl, lab = P.blobs(im, bg, min_px=8)
    imi = im.astype(np.int16)
    white, purple, grey = P.color_masks(imi)
    if not bl:
        res['notes'].append('no blobs')
        return res
    bc = [b for b in bl if b['white'] > 0.12 and b['grey'] > 0.2 and b['n'] >= 40]
    if not bc:
        res['notes'].append('no button blob')
        return res
    bb = max(bc, key=lambda b: b['n'] * b['grey'] * b['white'])
    res['button_mask'] = bb['mask']
    ys, xs = np.nonzero(bb['mask'])
    bxy = P.pixel_to_plane(xs.mean(), ys.mean(), BTN_PLANE_Z, K, E)[:2] + BTN_OFFSET
    res['button_xy'] = bxy
    res['button_px'] = (float(xs.mean()), float(ys.mean()))
    # target: non-button blobs with white ring pixels
    tc = [b for b in bl if b is not bb and b['white'] > 0.06 and b['grey'] < 0.35
          and (b['mask'] & white).sum() >= 8]
    if not tc:
        res['notes'].append('no target blob')
        return res
    tb = max(tc, key=lambda b: (b['mask'] & white).sum())
    wm = tb['mask'] & white
    ys, xs = np.nonzero(wm)
    tpx = (float(xs.mean()), float(ys.mean()))
    res['target_px'] = tpx
    res['target_xy'] = P.pixel_to_plane(tpx[0], tpx[1], TGT_PLANE_Z, K, E)[:2] + TGT_OFFSET
    ell = white_ellipse_mask(im.shape[:2], xs, ys)
    res['target_mask'] = ell & tb['mask']
    res['target_blob_n'] = tb['n']
    res['target_white_n'] = int(wm.sum())
    res['merged'] = bool((tb['mask'] & ~ell).sum() > 25)
    used = {bb['id'], tb['id']}
    res['cube_cands'] = [b for b in bl if b['id'] not in used and b['white'] < 0.1]
    res['ok'] = True
    return res


def scene_bg(bg, frame, static, dil=1):
    sb = bg.copy()
    m = np.zeros(bg.shape[:2], bool)
    for key in ('target_mask', 'button_mask'):
        if static.get(key) is not None:
            m |= static[key]
    if P._ndi is not None and dil:
        m = P._ndi.binary_dilation(m, iterations=dil)
    sb[m] = frame.astype(np.int16)[m]
    return sb


class CubeTracker:
    """Background-subtraction cube tracker in world xy (plane z=0.02)."""

    def __init__(self, K, E, bg, static, frame0):
        self.K, self.E = K, E
        self.bg = bg
        self.static = static
        self.sbg = scene_bg(bg, frame0, static)
        self.ts, self.xys, self.pxs = [], [], []
        self.prev_px = None
        self.unseen = 0
        self.refreshed = not static.get('merged', False)
        self.btn_excl = None
        if static.get('button_mask') is not None and P._ndi is not None:
            self.btn_excl = P._ndi.binary_dilation(static['button_mask'], iterations=3)

    def refresh_static(self, frame, static_new):
        """Replace the target patch once the cube has left the target (unmerged blob)."""
        if static_new.get('ok') and not static_new.get('merged'):
            st = dict(self.static)
            st['target_mask'] = static_new['target_mask']
            self.static = st
            self.sbg = scene_bg(self.bg, frame, st)
            self.refreshed = True
            return True
        return False

    def update(self, t, front, tcp):
        if front is None:
            return None
        ex = P.robot_exclusion(front.shape[:2], self.K, self.E, tcp) if tcp is not None else None
        if ex is None:
            ex = np.zeros(front.shape[:2], bool)
            ex[:22] = True
        if self.btn_excl is not None:
            ex = ex | self.btn_excl
        c = P.detect_cube(front, self.sbg, self.K, self.E, ex, prev_px=self.prev_px,
                          max_jump_px=30 + 10 * self.unseen, white_max=0.35)
        if c is None:
            self.unseen += 1
            if self.unseen > 8:
                self.prev_px = None
            return None
        self.unseen = 0
        self.prev_px = (c['u'], c['v'])
        if self.ts and self.ts[-1] == t:
            self.xys[-1] = np.asarray(c['xy'], float)
        else:
            self.ts.append(t)
            self.xys.append(np.asarray(c['xy'], float))
            self.pxs.append((c['u'], c['v'], c['n']))
        return c
