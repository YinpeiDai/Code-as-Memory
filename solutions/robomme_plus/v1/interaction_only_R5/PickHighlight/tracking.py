"""Frame-by-frame cube tracking through the RoboMME-Plus cube swaps (colour agnostic)."""

TRACK_GATE = 0.035     # metres; max distance prediction->detection for a match
MOVE_EPS = 0.003       # metres per frame; a track moving faster than this marks a motion frame
VEL_KEEP = 0.3


def _frame_cubes(f, cams=('front', 'wrist')):
    """World xy of cube detections in one frame, merged across cameras. Returns (list of [x, y, ext])."""
    pts = []
    for cam in cams:
        c = _cam(f, cam)
        if c is None:
            continue
        if cam == 'wrist' and float(f.tcp[2]) < 0.25:
            continue    # low wrist views see only part of the scene and the held cube
        for d in _detect_cubes(c[0], c[1], c[2], c[3], want_yaw=False):
            x, y = d['xyz'][0], d['xyz'][1]
            hit = None
            for p in pts:
                if math.hypot(p[0] - x, p[1] - y) < 0.02:
                    hit = p
                    break
            if hit is None:
                pts.append([x, y, d['ext'], 1])
            else:
                k = hit[3]
                hit[0] = (hit[0] * k + x) / (k + 1)
                hit[1] = (hit[1] * k + y) / (k + 1)
                hit[3] = k + 1
    return pts


def _assign(pred, dets, gate):
    """Greedy nearest assignment; returns list det-index or -1 per prediction."""
    pairs = []
    for i, p in enumerate(pred):
        for j, d in enumerate(dets):
            dd = math.hypot(p[0] - d[0], p[1] - d[1])
            if dd < gate:
                pairs.append((dd, i, j))
    pairs.sort()
    a = [-1] * len(pred)
    used = set()
    for dd, i, j in pairs:
        if a[i] < 0 and j not in used:
            a[i] = j
            used.add(j)
    return a


def _track_update(tracks, vels, frame, cams=('front',), gate=None):
    """One tracking step. tracks/vels: lists of [x, y]. Returns (tracks, vels, moved_flag, n_det)."""
    dets = _frame_cubes(frame, cams)
    if not tracks:
        return [[d[0], d[1]] for d in dets], [[0.0, 0.0] for _ in dets], False, len(dets)
    pred = [[t[0] + v[0], t[1] + v[1]] for t, v in zip(tracks, vels)]
    a = _assign(pred, dets, TRACK_GATE if gate is None else gate)
    nt, nv = [], []
    moved = False
    for i, t in enumerate(tracks):
        if a[i] >= 0:
            d = dets[a[i]]
            dx, dy = d[0] - t[0], d[1] - t[1]
            if math.hypot(dx, dy) > MOVE_EPS:
                moved = True
            v = [VEL_KEEP * vels[i][0] + (1 - VEL_KEEP) * dx, VEL_KEEP * vels[i][1] + (1 - VEL_KEEP) * dy]
            if math.hypot(dx, dy) < 0.001:
                v = [0.0, 0.0]
            nt.append([d[0], d[1]])
            nv.append(v)
        else:
            # occluded / merged: coast on velocity
            nt.append(pred[i])
            nv.append([vels[i][0] * 0.9, vels[i][1] * 0.9])
    return nt, nv, moved, len(dets)
