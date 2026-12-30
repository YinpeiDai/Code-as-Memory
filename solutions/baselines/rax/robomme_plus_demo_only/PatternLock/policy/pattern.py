"""Read the demonstrated sequence of grid cells from front-camera video frames."""
import numpy as np
from vision import (disc_candidates_rgb, apply_affine, red_mask, project)
from grid import fit_grid, merge_points
import os

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    A_RGB = np.load(os.path.join(HERE, 'rgb_affine.npy'))
except Exception:
    A_RGB = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
ON = 0.15


def grid_from_rgb(img, spacing_range=(0.06, 0.14)):
    P, W = disc_candidates_rgb(img)
    if len(P) < 6:
        return None
    P, W = merge_points(P, W, 0.025)
    P = apply_affine(A_RGB, P)
    g = fit_grid(P, W)
    if g is None:
        return None
    if not (spacing_range[0] <= g['spacing'] <= spacing_range[1]):
        return None
    return g


def cell_red_scores(img, cells, rad=4):
    m = red_mask(img)
    out = {}
    for k, c in cells.items():
        u, v = project((c[0], c[1], 0.021))
        u, v = int(round(u)), int(round(v))
        if not (0 <= u < 256 and 0 <= v < 256):
            out[k] = 0.0; continue
        win = m[max(0, v - rad):v + rad + 1, max(0, u - rad):u + rad + 1]
        out[k] = float(win.mean()) if win.size else 0.0
    return out


def best_video_grid(frames, log=print):
    """Grid of the video: fit on the first frames (robot at home), keep the best-supported fit."""
    best = None
    for idx in list(range(min(6, len(frames)))) + [len(frames) // 2]:
        try:
            g = grid_from_rgb(frames[idx], (0.07, 0.11))
        except Exception as e:
            log('grid fit failed on frame %d: %r' % (idx, e)); g = None
        if g is None:
            continue
        sc = g['n_inliers'] - 50 * g['rms']
        if best is None or sc > best[0]:
            best = (sc, g, idx)
        if g['n_inliers'] >= 24 and g['rms'] < 0.006:
            break
    return None if best is None else best[1]


def extract_sequence(frames, grid, log=print):
    """Ordered list of cell indices in order of first (debounced) lighting."""
    cells = grid['cells']
    lit_frames = [set(k for k, s in cell_red_scores(f, cells).items() if s >= ON) for f in frames]
    dense = len(frames) > 60
    seq = []
    seen = set()
    for t, lit in enumerate(lit_frames):
        new = [k for k in lit if k not in seen]
        if dense and t < len(lit_frames) - 2:
            # debounce: also lit in a neighbouring frame
            nb = set()
            if t + 1 < len(lit_frames): nb |= lit_frames[t + 1]
            if t > 0: nb |= lit_frames[t - 1]
            new = [k for k in new if k in nb]
        if not new:
            continue
        if len(new) > 1:
            # several cells appeared together (sparse frames): order by distance from tail
            tail = seq[-1] if seq else None
            if tail is not None:
                new.sort(key=lambda k: np.hypot(k[0] - tail[0], k[1] - tail[1]))
        for k in new:
            seq.append(k); seen.add(k)
    return seq


def robot_tip_xy(frame, ref, z=0.07):
    """Rough tcp xy from the lowest image point of pixels that changed versus a home-pose frame."""
    from vision import ray_plane
    try:
        from scipy import ndimage
    except Exception:
        return None
    d = np.abs(frame.astype(int) - ref.astype(int)).max(2) > 40
    d &= ~red_mask(frame) & ~red_mask(ref)
    d = ndimage.binary_opening(d, iterations=1)
    lab, n = ndimage.label(d)
    if n == 0:
        return None
    sizes = ndimage.sum(d, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    if sizes[k - 1] < 30:
        return None
    vs, us = np.nonzero(lab == k)
    vmax = vs.max()
    sel = vs >= vmax - 2
    u = float(us[sel].mean()); v = float(vmax)
    p = ray_plane(u, v, z)
    return p[:2]


def final_cell_fallback(frames, grid, seq, log=print):
    """The final cell lights only in the last 2 video frames; if those were not sampled, infer it
    from the drawn line / stick position in the last frames where seq[-1] is still lit."""
    if len(frames) < 3 or not seq:
        return None
    ref = frames[0]
    A = seq[-1]
    idx = []
    for i in range(len(frames) - 1, 0, -1):
        try:
            sc = cell_red_scores(frames[i], {A: grid['cells'][A]})
        except Exception:
            continue
        if sc.get(A, 0) >= ON:
            idx.append(i)
            if len(idx) >= 3:
                break
        elif idx:
            break
    votes = {}
    for r, i in enumerate(idx):
        k, s, m = predict_next_tip(frames[i], ref, grid, list(seq), log=log)
        if k is not None:
            votes[k] = votes.get(k, 0.0) + (1.0 if r == 0 else 0.4)
    log('final_cell_fallback: frames %s votes %s' % (idx, votes))
    if not votes:
        return None
    return max(votes.items(), key=lambda kv: kv[1])[0]


def predict_next_from_line(frame, ref, grid, visited, log=None, thr=30, cover_min=0.8, zl=0.07):
    """While moving A->B the video draws a line from A (last lit) toward the stick.  Pick the
    farthest unvisited cell whose image segment from A is mostly covered by changed pixels."""
    if not visited:
        return None
    A = visited[-1]
    d = np.abs(frame.astype(int) - ref.astype(int)).max(2) > thr
    try:
        from scipy import ndimage
        d = ndimage.binary_dilation(d, iterations=1)
    except Exception:
        pass
    ua, va = project((grid['cells'][A][0], grid['cells'][A][1], zl))
    best = None
    for k, c in grid['cells'].items():
        if k in visited:
            continue
        ub, vb = project((c[0], c[1], zl))
        L = np.hypot(ub - ua, vb - va)
        if L < 3:
            continue
        ts = np.linspace(0.0, 1.0, max(8, int(L)))
        ts = ts[(ts * L > 3.5)]            # skip the red disc of A itself
        us = np.round(ua + ts * (ub - ua)).astype(int); vs = np.round(va + ts * (vb - va)).astype(int)
        ok = (us >= 0) & (us < 256) & (vs >= 0) & (vs < 256)
        if ok.sum() < 3:
            continue
        cov = float(d[vs[ok], us[ok]].mean())
        dist = float(np.linalg.norm(c - grid['cells'][A]))
        if cov >= cover_min and (best is None or dist > best[0]):
            best = (dist, k, cov)
    if log:
        log('predict_next_from_line: A=%s -> %s' % (A, best))
    return None if best is None else best[1]


def _seg_cov(d, p0, p1, skip0=0.0, skip1=0.0):
    L = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    if L < 1:
        return None
    ts = np.linspace(0.0, 1.0, max(6, int(2 * L)))
    ts = ts[(ts * L >= skip0) & ((1 - ts) * L >= skip1)]
    us = np.round(p0[0] + ts * (p1[0] - p0[0])).astype(int)
    vs = np.round(p0[1] + ts * (p1[1] - p0[1])).astype(int)
    ok = (us >= 0) & (us < 256) & (vs >= 0) & (vs < 256)
    if ok.sum() < 2:
        return None
    return float(d[vs[ok], us[ok]].mean())


def predict_next_tip(frame, ref, grid, visited, log=None, thr=30, z_tip=0.07, stick=0.03,
                     z_line=0.021, beyond=0.04, wb=1.0, ws=1.0, side_px=6, side_up=3):
    """While moving A->C the video draws a line on the board from A's disc to the point under the
    stick tip.  Score each unvisited cell C by: line coverage A->C (board plane), stick coverage
    above C's tip pixel, minus coverage of the line's continuation beyond C."""
    if not visited:
        return None, 0.0, 0.0
    A = visited[-1]
    d = (np.abs(frame.astype(int) - ref.astype(int)).max(2) > thr) & ~red_mask(frame)
    try:
        from scipy import ndimage
        d = ndimage.binary_dilation(d, iterations=1)
    except Exception:
        pass
    ca = np.asarray(grid['cells'][A], float)
    pa = project((ca[0], ca[1], z_line))
    res = []
    for k, c in grid['cells'].items():
        if k in visited:
            continue
        c = np.asarray(c, float)
        pl = project((c[0], c[1], z_line))
        pc = project((c[0], c[1], z_tip))
        ps = project((c[0], c[1], z_tip + stick))
        u = (c - ca) / max(1e-6, np.linalg.norm(c - ca))
        e = c + beyond * u
        pe = project((e[0], e[1], z_line))
        lc = _seg_cov(d, pa, pl, skip0=4.0, skip1=1.0)
        sc = _seg_cov(d, pc, ps)
        bc = _seg_cov(d, pl, pe, skip0=3.0)
        if lc is None or sc is None:
            continue
        bc = 0.0 if bc is None else bc
        sv = []
        for du in (-side_px, -side_px - 1, side_px, side_px + 1):
            uu, vv = int(round(pc[0] + du)), int(round(pc[1] - side_up))
            if 0 <= uu < 256 and 0 <= vv < 256:
                sv.append(float(d[vv, uu]))
        sd = float(np.mean(sv)) if sv else 0.0
        res.append((lc + sc - wb * bc - ws * sd, k, lc, sc, bc, sd))
    if not res:
        return None, 0.0, 0.0
    res.sort(reverse=True)
    margin = res[0][0] - (res[1][0] if len(res) > 1 else 0.0)
    if log:
        log('predict_next_tip A=%s top=%s' % (A, [(r[1],) + tuple(round(x, 2) for x in r[2:]) for r in res[:3]]))
    return res[0][1], res[0][0], margin
