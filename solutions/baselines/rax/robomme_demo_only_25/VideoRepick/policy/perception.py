"""Colour-cube perception and video tracking for VideoRepick (numpy + cv2 only)."""
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

COLORS = ('red', 'green', 'blue')

# Front camera model observed in all 25 demonstrations (fallback when live calibration is absent).
FRONT_K = np.array([[128., 0, 128.], [0, 128., 128.], [0, 0, 1]])
FRONT_EXT = np.array([[0., 1., 0., 0.],
                      [0.8944272, 0., -0.44721365, -0.08944264],
                      [-0.44721377, 0., -0.8944272, 0.491935]])


def color_masks(img):
    hsv = cv2.cvtColor(np.ascontiguousarray(img[..., :3]).astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    sat = (s >= 170) & (v >= 50)
    return {
        'red': sat & ((h <= 6) | (h >= 172)),
        'green': sat & (h >= 40) & (h <= 85),
        'blue': sat & (h >= 100) & (h <= 140),
    }


def detect_blobs(img, min_area=12, typical_area=None):
    """Return list of dicts {color, x, y, area}. Large blobs are split by k-means."""
    out = []
    masks = color_masks(img)
    for c, m in masks.items():
        m8 = m.astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m8, 8)
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if a < min_area:
                continue
            out.append({'color': c, 'x': float(cents[i][0]), 'y': float(cents[i][1]), 'area': int(a), 'label': i,
                        '_lab': lab, '_id': i})
    if typical_area is None and out:
        typical_area = float(np.median([b['area'] for b in out]))
    final = []
    for b in out:
        k = 1
        if typical_area and b['area'] > 1.75 * typical_area:
            k = int(min(4, round(b['area'] / typical_area)))
        if k >= 2:
            ys, xs = np.nonzero(b['_lab'] == b['_id'])
            pts = np.stack([xs, ys], 1).astype(np.float32)
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
            _, labels, centers = cv2.kmeans(pts, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            for j in range(k):
                final.append({'color': b['color'], 'x': float(centers[j][0]), 'y': float(centers[j][1]),
                              'area': int((labels.ravel() == j).sum()), 'split': True})
        else:
            final.append({'color': b['color'], 'x': b['x'], 'y': b['y'], 'area': b['area']})
    return final


def track_video(frames, gate=45.0, log=None):
    """Track coloured cubes through a list of RGB frames (in order).

    Returns dict with the picked cube's colour and final (x, y) pixel in the last frame, plus diagnostics.
    The picked cube is the track with the largest upward (−v) displacement from its start position.
    """
    if not frames:
        return None
    b0 = detect_blobs(frames[0])
    typical = float(np.median([b['area'] for b in b0])) if b0 else None
    tracks = []
    for i, b in enumerate(b0):
        tracks.append({'id': i, 'color': b['color'], 'pos': np.array([b['x'], b['y']]), 'start': np.array([b['x'], b['y']]),
                       'vel': np.zeros(2), 'missing': 0, 'max_up': 0.0, 'max_disp': 0.0, 'hist': [(0, b['x'], b['y'])]})
    for t in range(1, len(frames)):
        blobs = detect_blobs(frames[t], typical_area=typical)
        for c in COLORS:
            tr = [k for k in tracks if k['color'] == c]
            bl = [b for b in blobs if b['color'] == c]
            if not tr or not bl:
                for k in tr:
                    k['missing'] += 1
                continue
            P = np.array([k['pos'] + k['vel'] for k in tr])
            B = np.array([[b['x'], b['y']] for b in bl])
            D = np.linalg.norm(P[:, None, :] - B[None, :, :], axis=2)
            g = np.array([gate * (1 + 0.5 * min(k['missing'], 6)) for k in tr])
            C = np.where(D <= g[:, None], D, 1e6)
            ri, ci = linear_sum_assignment(C)
            assigned = set()
            for r, cc in zip(ri, ci):
                if C[r, cc] >= 1e6:
                    continue
                k = tr[r]
                newp = B[cc]
                v = newp - k['pos']
                k['vel'] = 0.5 * v if k['missing'] == 0 else np.zeros(2)
                k['pos'] = newp
                k['missing'] = 0
                k['hist'].append((t, float(newp[0]), float(newp[1])))
                up = k['start'][1] - newp[1]
                k['max_up'] = max(k['max_up'], float(up))
                if up > 15 and k.get('t_up') is None:
                    k['t_up'] = t
                k['max_disp'] = max(k['max_disp'], float(np.linalg.norm(newp - k['start'])))
                assigned.add(r)
            for r, k in enumerate(tr):
                if r not in assigned:
                    k['missing'] += 1
                    k['vel'] = np.zeros(2)
    return tracks


def picked_track(tracks, frames_n=None):
    """Earliest track to rise >15 px above its start (the pick precedes any swap); fallback max rise."""
    if not tracks:
        return None
    risen = [k for k in tracks if k.get('t_up') is not None]
    if risen:
        return min(risen, key=lambda k: (k['t_up'], -k['max_up']))
    return max(tracks, key=lambda k: k['max_up'])


def project(K, ext, pts):
    pts = np.atleast_2d(pts)
    pc = (ext[:, :3] @ pts.T).T + ext[:, 3]
    uv = (K @ pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def pixel_to_plane(u, v, z, K=FRONT_K, ext=FRONT_EXT):
    """Intersect the camera ray through pixel (u, v) with world plane Z=z (OpenCV world->camera ext)."""
    R, t = ext[:, :3], ext[:, 3]
    cam = -R.T @ t
    d = R.T @ np.linalg.inv(K) @ np.array([u, v, 1.0])
    s = (z - cam[2]) / d[2]
    return cam + s * d


def _match(blobs, color, pt, r):
    best, bd = None, r
    for b in blobs:
        if b['color'] != color:
            continue
        d = ((b['x'] - pt[0]) ** 2 + (b['y'] - pt[1]) ** 2) ** 0.5
        if d <= bd:
            best, bd = b, d
    return best


def lifted_path(u, v, K=FRONT_K, ext=FRONT_EXT, z0=0.02, heights=(0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17)):
    w = pixel_to_plane(u, v, z0, K, ext)
    pts = np.array([[w[0], w[1], h] for h in heights])
    return project(K, ext, pts)


def _settled_frame(blobs, start, S, tol=2.0, need=2, allow=None):
    """First frame >= start where (almost) all S cubes are seen and stay put for `need` following frames."""
    T = len(blobs)
    if allow is None:
        allow = S // 7  # in cluttered scenes the parked arm may hide a cube
    for t in range(start, T):
        if not (S - allow <= len(blobs[t]) <= S):
            continue
        good = True
        for k in range(1, need + 1):
            if t + k >= T:
                good = (k > 1)
                break
            nb = blobs[t + k]
            if not (S - allow <= len(nb) <= S):
                good = False
                break
            for b in blobs[t]:
                m = _match(nb, b['color'], (b['x'], b['y']), tol)
                if m is None:
                    good = False
                    break
            if not good:
                break
        if good:
            return t
    return None


def track_from(blobs, t_s, init, gate=40.0):
    """Hungarian tracking of known identities `init` [(color, xy)] from frame t_s to the end.
    Returns final positions and the max per-frame displacement observed."""
    pos = [np.array(p, float) for _, p in init]
    vel = [np.zeros(2) for _ in init]
    miss = [0] * len(init)
    maxstep = 0.0
    for t in range(t_s + 1, len(blobs)):
        for c in COLORS:
            ids = [i for i, (cc, _) in enumerate(init) if cc == c]
            bl = [b for b in blobs[t] if b['color'] == c]
            if not ids:
                continue
            if not bl:
                for i in ids:
                    miss[i] += 1
                continue
            P_ = np.array([pos[i] + vel[i] for i in ids])
            B = np.array([[b['x'], b['y']] for b in bl])
            D = np.linalg.norm(P_[:, None] - B[None], axis=2)
            g = np.array([gate * (1 + 0.5 * min(miss[i], 6)) for i in ids])
            C = np.where(D <= g[:, None], D, 1e6)
            ri, ci = linear_sum_assignment(C)
            done = set()
            for r, cc in zip(ri, ci):
                if C[r, cc] >= 1e6:
                    continue
                i = ids[r]
                step = float(np.linalg.norm(B[cc] - pos[i]))
                if miss[i] == 0:
                    maxstep = max(maxstep, step)
                    vel[i] = 0.6 * (B[cc] - pos[i])
                else:
                    vel[i] = np.zeros(2)
                pos[i] = B[cc]
                miss[i] = 0
                done.add(r)
            for r, i in enumerate(ids):
                if r not in done:
                    miss[i] += 1
                    vel[i] = np.zeros(2)
    return pos, maxstep


def analyze_video(frames, log=None, K=FRONT_K, ext=FRONT_EXT):
    """Identify the cube picked in the video and where it is in the last frame.

    Returns dict(ok, color, pixel=(u, v) in the last frame, diagnostics...)."""
    res = {'ok': False}
    if not frames or len(frames) < 2:
        res['reason'] = 'no frames'
        return res
    b0 = detect_blobs(frames[0])
    if not b0:
        res['reason'] = 'no cubes in first frame'
        return res
    typical = float(np.median([b['area'] for b in b0]))
    blobs = [b0] + [detect_blobs(fr, typical_area=typical) for fr in frames[1:]]
    slots = [(b['color'], np.array([b['x'], b['y']])) for b in b0]
    S = len(slots)
    tracks = track_video(frames)
    pk = picked_track(tracks)
    picked, method, t_up = None, None, None
    # first frame where the arm disturbs any cube, then the first long-settled frame after it
    tdis = next((t for t in range(len(blobs)) if any(_match(blobs[t], c, p, 3.0) is None for c, p in slots)), None)
    need = max(2, int(0.05 * len(frames)))
    ts_pick = _settled_frame(blobs, tdis, S, tol=1.0, need=need, allow=0) if tdis is not None else None
    shifts = None
    if ts_pick is not None:
        shifts = []
        for c, p in slots:
            m = _match(blobs[ts_pick], c, p, 10.0)
            shifts.append(float(np.hypot(m['x'] - p[0], m['y'] - p[1])) if m else 0.0)
        res['shifts'] = [round(x, 2) for x in shifts]
    if pk is not None and pk.get('t_up') is not None and (ts_pick is None or pk['t_up'] < ts_pick):
        d = [np.hypot(*(pk['start'] - p)) if c == pk['color'] else 1e9 for c, p in slots]
        picked, method, t_up = int(np.argmin(d)), 'riser', int(pk['t_up'])
    elif shifts is not None and max(shifts) > 0.3:
        picked, method, t_up = int(np.argmax(shifts)), 'shift', int(ts_pick) - 1
    elif pk is not None and pk.get('t_up') is not None:
        d = [np.hypot(*(pk['start'] - p)) if c == pk['color'] else 1e9 for c, p in slots]
        picked, method, t_up = int(np.argmin(d)), 'riser-late', int(pk['t_up'])
    if picked is None:
        # fallback: slot whose appearance changed most between first frame and the end
        ch = []
        f0 = frames[0].astype(int); fl = frames[-1].astype(int)
        for c, p in slots:
            x, y = int(round(p[0])), int(round(p[1]))
            w0 = f0[max(0, y - 8):y + 9, max(0, x - 8):x + 9]; w1 = fl[max(0, y - 8):y + 9, max(0, x - 8):x + 9]
            ch.append(int((np.abs(w0 - w1).max(2) > 30).sum()))
        picked, method, t_up = int(np.argmax(ch)), 'change', 0
        res['change'] = ch
    res.update(picked_slot=picked, method=method, t_up=t_up, color=slots[picked][0],
               start_pixel=tuple(float(x) for x in slots[picked][1]), n_slots=S)
    # settled frame after the pick: everything visible and static
    t_s = ts_pick if (ts_pick is not None and ts_pick > t_up) else _settled_frame(blobs, t_up + 1, S)
    if t_s is None:
        # no settled frame (e.g. sparse video): fall back to the riser track's final position
        m = _match(blobs[-1], slots[picked][0], slots[picked][1], 8.0)
        px = (m['x'], m['y']) if m is not None else res['start_pixel']
        res.update(ok=True, pixel=(float(px[0]), float(px[1])), method2='start')
        return res
    # identities at t_s: nearest blob to each original slot (Hungarian per colour)
    init = []
    cur = blobs[t_s]
    for c in COLORS:
        ids = [i for i, (cc, _) in enumerate(slots) if cc == c]
        bl = [b for b in cur if b['color'] == c]
        if not ids:
            continue
        P_ = np.array([slots[i][1] for i in ids]); B = np.array([[b['x'], b['y']] for b in bl])
        D = np.linalg.norm(P_[:, None] - B[None], axis=2)
        ri, ci = linear_sum_assignment(D)
        mp = {ids[r]: B[cc] for r, cc in zip(ri, ci)}
        for i in ids:
            pass
        for i in ids:
            init.append((i, c, mp.get(i, slots[i][1])))
    init.sort()
    init_l = [(c, p) for _, c, p in init]
    pos, maxstep = track_from(blobs, t_s, init_l)
    p = pos[picked]
    res.update(ok=True, pixel=(float(p[0]), float(p[1])), t_settled=int(t_s), max_step=round(maxstep, 1),
               method2='track', slots=[(c, float(q[0]), float(q[1])) for c, q in init_l],
               final=[(float(q[0]), float(q[1])) for q in pos])
    return res


def find_button(img):
    """Locate the button (white base with grey cap). Returns dict(cap_uv, cap_pixels, base_bbox) or None."""
    hsv = cv2.cvtColor(np.ascontiguousarray(img[..., :3]).astype(np.uint8), cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    white = ((s < 40) & (v > 170)).astype(np.uint8)
    white[:28] = 0  # back wall / robot base band
    n, lab, st, ce = cv2.connectedComponentsWithStats(white, 8)
    best = None
    for i in range(1, n):
        x0, y0, w, h, a = st[i]
        if a < 25 or a > 2500:
            continue
        if w > 3.0 * h + 4 or h > 3.0 * w + 4:
            continue
        # the base must enclose a grey cap
        ys0, ys1 = max(0, y0 - 6), y0 + h
        sub = (s[ys0:ys1, x0:x0 + w] < 40) & (v[ys0:ys1, x0:x0 + w] > 60) & (v[ys0:ys1, x0:x0 + w] <= 170)
        g = int(sub.sum())
        score = a + 2 * g
        if g >= 8 and (best is None or score > best[0]):
            best = (score, i, (x0, y0, w, h), sub, ys0)
    if best is None:
        return None
    _, i, (x0, y0, w, h), sub, ys0 = best
    ys, xs = np.nonzero(sub)
    ys = ys + ys0
    xs = xs + x0
    order = np.argsort(ys)
    upper = order[: max(3, len(order) // 2)]
    return {'cap_uv': (float(xs.mean()), float(ys.mean())),
            'cap_upper_uv': (float(xs[upper].mean()), float(ys[upper].mean())),
            'cap_pixels': list(zip(xs.tolist(), ys.tolist())), 'base_bbox': (int(x0), int(y0), int(w), int(h))}
