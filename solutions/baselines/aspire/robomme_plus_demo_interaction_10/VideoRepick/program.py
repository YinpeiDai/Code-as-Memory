import math

# ======== pure-Python video tracker (sandbox-safe: only math, no underscores) ========

def rgb_hsv(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    v = mx / 255.0
    if mx <= 0:
        return (0.0, 0.0, 0.0)
    d = float(mx - mn)
    s = d / float(mx)
    if d <= 0:
        return (0.0, s, v)
    if mx == r:
        h = ((g - b) / d) % 6.0
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return (h * 60.0, s, v)


def hue_dist(a, b):
    d = abs(a - b) % 360.0
    if d > 180.0:
        d = 360.0 - d
    return d


def frame_rows(img, scale, y0, y1):
    # returns dict y -> list of (r,g,b) ints for rows y0..y1-1
    out = {}
    for y in range(max(0, y0), min(len(img), y1)):
        raw = img[y]
        conv = None
        try:
            conv = raw.tolist()
        except Exception:
            conv = None
        if conv is None:
            conv = [raw[x] for x in range(len(raw))]
        if scale != 1.0:
            conv = [[int(float(c) * scale) for c in px] for px in conv]
        out[y] = conv
    return out


def make_model(hue, htol, smin, vmin):
    return {'hue': hue, 'htol': htol, 'smin': smin, 'vmin': vmin, 'cache': {}}


def is_obj(model, px):
    r = int(px[0])
    g = int(px[1])
    b = int(px[2])
    key = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2)
    c = model['cache'].get(key)
    if c is None:
        h, s, v = rgb_hsv(r, g, b)
        c = s >= model['smin'] and v >= model['vmin'] and hue_dist(h, model['hue']) <= model['htol']
        model['cache'][key] = c
    return c


def grid_components(cells, stride):
    seen = set()
    comps = []
    for key in list(cells):
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        comp = []
        while len(stack) > 0:
            cur = stack.pop()
            comp.append(cur)
            for nb in ((cur[0] + stride, cur[1]), (cur[0] - stride, cur[1]), (cur[0], cur[1] + stride), (cur[0], cur[1] - stride),
                       (cur[0] + stride, cur[1] + stride), (cur[0] - stride, cur[1] - stride), (cur[0] + stride, cur[1] - stride), (cur[0] - stride, cur[1] + stride)):
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def learn_colour_model(img, scale, log):
    # Find the hue of the repeated compact objects in the first video frame.
    h = len(img)
    w = len(img[0])
    stride = 2
    rows = frame_rows(img, scale, 0, h)
    samples = []
    hist = [0.0] * 36
    for y in range(0, h, stride):
        rw = rows[y]
        for x in range(0, w, stride):
            p = rw[x]
            hh, s, v = rgb_hsv(int(p[0]), int(p[1]), int(p[2]))
            samples.append((x, y, hh, s, v))
            if s >= 0.18 and v >= 0.12:
                hist[int(hh // 10.0) % 36] += 1.0
    table_bin = 0
    for i in range(36):
        if hist[i] > hist[table_bin]:
            table_bin = i
    table_hue = table_bin * 10.0 + 5.0
    cands = []
    for i in range(36):
        if hist[i] < 6:
            continue
        c = i * 10.0 + 5.0
        if hue_dist(c, table_hue) < 35.0:
            continue
        if hist[i] >= hist[(i - 1) % 36] and hist[i] >= hist[(i + 1) % 36]:
            cands.append(c)
    best = None
    for c in cands:
        # refine the peak hue with the samples near it
        near = [sm for sm in samples if sm[3] >= 0.18 and sm[4] >= 0.12 and hue_dist(sm[2], c) <= 15.0]
        if len(near) < 6:
            continue
        hs = sorted([((sm[2] - c + 180.0) % 360.0) - 180.0 for sm in near])
        hc = (c + hs[len(hs) // 2]) % 360.0
        cells = set()
        for sm in near:
            if hue_dist(sm[2], hc) <= 15.0:
                cells.add((sm[0], sm[1]))
        comps = grid_components(cells, stride)
        sizes = sorted([len(cp) for cp in comps if len(cp) >= 5])
        if len(sizes) == 0:
            continue
        med = sizes[len(sizes) // 2]
        good = [cp for cp in comps if 0.45 * med <= len(cp) <= 2.2 * med and len(cp) >= 5]
        big = sum(len(cp) for cp in comps if len(cp) > 2.2 * med)
        score = len(good) - 0.02 * big / max(1.0, float(med))
        if log is not None:
            log.append({'cand_hue': round(hc, 1), 'n_good': len(good), 'med_cells': med, 'big_cells': big, 'score': round(score, 2)})
        if len(good) >= 2 and (best is None or score > best[0]):
            best = (score, hc, good)
    if best is None:
        return None
    hc = best[1]
    pix = []
    goodset = set()
    for cp in best[2]:
        for c in cp:
            goodset.add(c)
    for sm in samples:
        if (sm[0], sm[1]) in goodset:
            pix.append(sm)
    dh = sorted([hue_dist(sm[2], hc) for sm in pix])
    ss = sorted([sm[3] for sm in pix])
    vv = sorted([sm[4] for sm in pix])
    q90 = dh[int(0.9 * (len(dh) - 1))]
    htol = max(14.0, min(35.0, 2.0 * q90 + 6.0))
    smin = max(0.12, 0.55 * ss[int(0.1 * (len(ss) - 1))])
    vmin = max(0.08, 0.5 * vv[int(0.1 * (len(vv) - 1))])
    model = make_model(hc, htol, smin, vmin)
    model['table_hue'] = table_hue
    return model


def detect_objects(img, scale, model, box, stride, min_cells):
    x0, y0, x1, y1 = box
    rows = frame_rows(img, scale, y0, y1)
    cells = set()
    for y in range(max(0, y0), min(len(img), y1), stride):
        rw = rows[y]
        for x in range(max(0, x0), min(len(rw), x1), stride):
            if is_obj(model, rw[x]):
                cells.add((x, y))
    comps = grid_components(cells, stride)
    out = []
    for cp in comps:
        if len(cp) < min_cells:
            continue
        mx = sum(c[0] for c in cp) / float(len(cp))
        my = sum(c[1] for c in cp) / float(len(cp))
        out.append({'u': mx, 'v': my, 'n': len(cp) * stride * stride, 'cells': cp})
    return out


def init_tracks(img, scale, model):
    h = len(img)
    w = len(img[0])
    dets = detect_objects(img, scale, model, (0, 0, w, h), 1, 8)
    if len(dets) == 0:
        return None
    sizes = sorted([d['n'] for d in dets])
    med = sizes[len(sizes) // 2]
    good = [d for d in dets if 0.45 * med <= d['n'] <= 2.2 * med]
    tracks = []
    for d in good:
        tracks.append({'u': d['u'], 'v': d['v'], 'u0': d['u'], 'v0': d['v'], 'vu': 0.0, 'vv': 0.0, 'n0': float(d['n']),
                       'n': d['n'], 'lost': 0, 'lost_total': 0, 'maxd': 0.0, 'path': 0.0})
    return {'tracks': tracks, 'size': float(med), 'w': math.sqrt(float(med))}


def track_step(img, scale, model, state, t):
    tracks = state['tracks']
    w = state['w']
    R = 0.95 * w
    H = len(img)
    W = len(img[0])
    preds = []
    for tr in tracks:
        preds.append((tr['u'] + tr['vu'], tr['v'] + tr['vv']))
    xs = [p[0] for p in preds]
    ys = [p[1] for p in preds]
    bx0 = int(min(xs) - R - 2)
    bx1 = int(max(xs) + R + 3)
    by0 = int(min(ys) - R - 2)
    by1 = int(max(ys) + R + 3)
    rows = frame_rows(img, scale, by0, by1)
    # gather object pixels inside any window
    pix = []
    for k in range(len(preds)):
        pu = preds[k][0]
        pv = preds[k][1]
        for y in range(max(0, int(pv - R)), min(H, int(pv + R) + 2)):
            rw = rows.get(y)
            if rw is None:
                continue
            dy = y - pv
            for x in range(max(0, int(pu - R)), min(W, int(pu + R) + 2)):
                dx = x - pu
                if dx * dx + dy * dy > R * R:
                    continue
                if is_obj(model, rw[x]):
                    pix.append((x, y))
    pix = list(set(pix))
    centres = [list(p) for p in preds]
    counts = [0] * len(tracks)
    for it in range(3):
        sx = [0.0] * len(tracks)
        sy = [0.0] * len(tracks)
        counts = [0] * len(tracks)
        for p in pix:
            bk = -1
            bd = R * R
            for k in range(len(centres)):
                dx = p[0] - centres[k][0]
                dy = p[1] - centres[k][1]
                d = dx * dx + dy * dy
                if d <= bd:
                    bd = d
                    bk = k
            if bk >= 0:
                sx[bk] += p[0]
                sy[bk] += p[1]
                counts[bk] += 1
        for k in range(len(centres)):
            if counts[k] >= 3:
                centres[k] = [sx[k] / counts[k], sy[k] / counts[k]]
    lost_any = False
    for k in range(len(tracks)):
        tr = tracks[k]
        tr['n'] = counts[k]
        if counts[k] >= 0.3 * tr['n0']:
            du = centres[k][0] - tr['u']
            dv = centres[k][1] - tr['v']
            tr['path'] += math.sqrt(du * du + dv * dv)
            if tr['lost'] > 0:
                tr['vu'] = 0.0
                tr['vv'] = 0.0
            else:
                tr['vu'] = 0.6 * tr['vu'] + 0.4 * du
                tr['vv'] = 0.6 * tr['vv'] + 0.4 * dv
            tr['u'] = centres[k][0]
            tr['v'] = centres[k][1]
            tr['lost'] = 0
        else:
            tr['lost'] += 1
            tr['lost_total'] += 1
            tr['u'] = tr['u'] + tr['vu']
            tr['v'] = tr['v'] + tr['vv']
            tr['vu'] *= 0.85
            tr['vv'] *= 0.85
            lost_any = True
    if lost_any:
        reacquire(img, scale, model, state)


def reacquire(img, scale, model, state):
    tracks = state['tracks']
    w = state['w']
    H = len(img)
    W = len(img[0])
    box = state.get('roi', (0, 0, W, H))
    dets = detect_objects(img, scale, model, box, 2, 3)
    free = []
    for d in dets:
        if d['n'] < 0.35 * state['size'] or d['n'] > 3.0 * state['size']:
            continue
        claimed = False
        for tr in tracks:
            if tr['lost'] == 0 and (tr['u'] - d['u']) ** 2 + (tr['v'] - d['v']) ** 2 < (1.0 * w) ** 2:
                claimed = True
        if not claimed:
            free.append(d)
    lostk = [k for k in range(len(tracks)) if tracks[k]['lost'] > 0]
    pairs = []
    for k in lostk:
        for j in range(len(free)):
            d = math.sqrt((tracks[k]['u'] - free[j]['u']) ** 2 + (tracks[k]['v'] - free[j]['v']) ** 2)
            if d < 5.0 * w:
                pairs.append((d, k, j))
    pairs.sort()
    usedk = set()
    usedj = set()
    for pr in pairs:
        if pr[1] in usedk or pr[2] in usedj:
            continue
        usedk.add(pr[1])
        usedj.add(pr[2])
        tr = tracks[pr[1]]
        tr['u'] = free[pr[2]]['u']
        tr['v'] = free[pr[2]]['v']
        tr['vu'] = 0.0
        tr['vv'] = 0.0
        tr['lost'] = 0
        tr['reacq'] = tr.get('reacq', 0) + 1


def occupancy(img, scale, model, cells):
    if len(cells) == 0:
        return 0.0
    ys = [c[1] for c in cells]
    rows = frame_rows(img, scale, min(ys), max(ys) + 1)
    n = 0
    for c in cells:
        rw = rows.get(c[1])
        if rw is not None and is_obj(model, rw[c[0]]):
            n += 1
    return n / float(len(cells))


def analyse_video(frames, scale, report):
    # frames: front-camera frames in temporal order (last == current view).
    nf = len(frames)
    H = len(frames[0])
    W = len(frames[0][0])
    clog = []
    model = learn_colour_model(frames[0], scale, clog)
    report['colour_candidates'] = clog
    if model is None:
        report['error'] = 'no object colour model'
        return None
    report['model'] = {'hue': round(model['hue'], 1), 'htol': round(model['htol'], 1), 'smin': round(model['smin'], 2), 'vmin': round(model['vmin'], 2)}
    st0 = init_tracks(frames[0], scale, model)
    if st0 is None:
        report['error'] = 'no objects in first frame'
        return None
    objs0 = st0['tracks']
    size = st0['size']
    w = st0['w']
    n0 = len(objs0)
    report['n_objects0'] = n0
    report['obj_px'] = size
    # pixel sets of the first-frame objects
    dets0 = detect_objects(frames[0], scale, model, (0, 0, W, H), 1, 8)
    cellsets = []
    for o in objs0:
        best = None
        for d in dets0:
            dd = (d['u'] - o['u']) ** 2 + (d['v'] - o['v']) ** 2
            if best is None or dd < best[0]:
                best = (dd, d)
        cellsets.append(best[1]['cells'])
    # ---- shuffle start: last frame where (almost) all first-frame objects are still in place ----
    need = max(2, n0 - 2)
    if n0 <= 2:
        need = 1
    last_ok = 0
    occ_hist = []
    t = 1
    stepk = 2
    while t < nf:
        occ = [occupancy(frames[t], scale, model, cs) for cs in cellsets]
        stay = sum(1 for o in occ if o >= 0.6)
        occ_hist.append((t, stay))
        if stay >= need:
            last_ok = t
        t += stepk
    S = max(0, last_ok - 6)
    report['shuffle_start'] = S
    report['n_frames'] = nf
    # ---- snapshot at S: the first-frame spot that is empty is where the robot picked ----
    roi = (0, 0, W, H)
    occS = [occupancy(frames[S], scale, model, cs) for cs in cellsets]
    vacated = [k for k in range(n0) if occS[k] < 0.5]
    inplace = [k for k in range(n0) if occS[k] >= 0.5]
    report['occupancy_at_S'] = [round(o, 2) for o in occS]
    rows = frame_rows(frames[S], scale, 0, H)
    best = None
    for k in vacated:
        ou = objs0[k]['u0']
        ov = objs0[k]['v0']
        rad = 3.0 * w
        sx = 0.0
        sy = 0.0
        cnt = 0
        for y in range(max(0, int(ov - rad)), min(H, int(ov + rad) + 1)):
            rw = rows[y]
            for x in range(max(0, int(ou - rad)), min(W, int(ou + rad) + 1)):
                if (x - ou) ** 2 + (y - ov) ** 2 > rad * rad:
                    continue
                if not is_obj(model, rw[x]):
                    continue
                own = False
                for j in inplace:
                    if (x - objs0[j]['u0']) ** 2 + (y - objs0[j]['v0']) ** 2 <= (0.8 * w) ** 2:
                        own = True
                        break
                if own:
                    continue
                sx += x
                sy += y
                cnt += 1
        if cnt < 0.3 * size:
            continue
        cu = sx / cnt
        cv = sy / cnt
        # refine: mean-shift on the unexplained pixels near the estimate
        for it in range(4):
            sx = 0.0
            sy = 0.0
            c2 = 0
            for y in range(max(0, int(cv - w)), min(H, int(cv + w) + 1)):
                rw = rows[y]
                for x in range(max(0, int(cu - w)), min(W, int(cu + w) + 1)):
                    if (x - cu) ** 2 + (y - cv) ** 2 > (0.9 * w) ** 2:
                        continue
                    if is_obj(model, rw[x]):
                        sx += x
                        sy += y
                        c2 += 1
            if c2 < 3:
                break
            cu = sx / c2
            cv = sy / c2
        dist = math.sqrt((cu - ou) ** 2 + (cv - ov) ** 2)
        score = cnt - 2.0 * dist
        if best is None or score > best[0]:
            best = (score, k, cu, cv, cnt, dist)
    report['vacated'] = [(round(objs0[k]['u0'], 1), round(objs0[k]['v0'], 1)) for k in vacated]
    if best is None:
        report['error'] = 'picked object not identified'
        return None
    report['pick_origin'] = (round(objs0[best[1]]['u0'], 1), round(objs0[best[1]]['v0'], 1))
    report['pick_uv_at_S'] = (round(best[2], 1), round(best[3], 1))
    report['pick_unexplained_px'] = best[4]
    # ---- joint tracking from S to the end ----
    tracks = []
    for k in range(n0):
        if k == best[1]:
            continue
        o = objs0[k]
        tracks.append({'u': o['u0'], 'v': o['v0'], 'u0': o['u0'], 'v0': o['v0'], 'vu': 0.0, 'vv': 0.0, 'n0': o['n0'],
                       'n': o['n0'], 'lost': 0 if occS[k] >= 0.3 else 1, 'lost_total': 0, 'maxd': 0.0, 'path': 0.0})
    target = len(tracks)
    tracks.append({'u': best[2], 'v': best[3], 'u0': best[2], 'v0': best[3], 'vu': 0.0, 'vv': 0.0, 'n0': objs0[best[1]]['n0'],
                   'n': best[4], 'lost': 0, 'lost_total': 0, 'maxd': 0.0, 'path': 0.0})
    state = {'tracks': tracks, 'size': size, 'w': w, 'roi': roi}
    for t in range(S + 1, nf):
        track_step(frames[t], scale, model, state, t)
    tr = tracks[target]
    report['final_uv'] = (round(tr['u'], 1), round(tr['v'], 1))
    report['target_lost_total'] = tr['lost_total']
    report['target_lost_now'] = tr['lost']
    report['target_path'] = round(tr['path'], 1)
    report['n_tracks'] = len(tracks)
    others = [math.sqrt((o['u'] - tr['u']) ** 2 + (o['v'] - tr['v']) ** 2) for o in tracks if o is not tr]
    report['nearest_other_px'] = round(min(others), 1) if len(others) > 0 else None
    return {'u': tr['u'], 'v': tr['v'], 'model': model, 'w': w, 'size': size, 'tracks': tracks, 'target': target,
            'S': S, 'pick_uv_S': (best[2], best[3]), 'lost_total': tr['lost_total'], 'lost_now': tr['lost']}

# ======== camera geometry + wrist-view tracking (pure Python) ========

def quat_to_mat(q):
    w = float(q[0])
    x = float(q[1])
    y = float(q[2])
    z = float(q[3])
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def make_cam(K, R, C):
    # K: 3x3 intrinsics, R: camera->base rotation (OpenCV axes), C: camera centre in base
    return {'fx': float(K[0][0]), 'fy': float(K[1][1]), 'cx': float(K[0][2]), 'cy': float(K[1][2]),
            'R': [[float(R[i][j]) for j in range(3)] for i in range(3)], 'C': [float(C[0]), float(C[1]), float(C[2])]}


def project(cam, p):
    R = cam['R']
    d = [p[0] - cam['C'][0], p[1] - cam['C'][1], p[2] - cam['C'][2]]
    xc = R[0][0] * d[0] + R[1][0] * d[1] + R[2][0] * d[2]
    yc = R[0][1] * d[0] + R[1][1] * d[1] + R[2][1] * d[2]
    zc = R[0][2] * d[0] + R[1][2] * d[1] + R[2][2] * d[2]
    if zc <= 1e-6:
        return None
    return (cam['fx'] * xc / zc + cam['cx'], cam['fy'] * yc / zc + cam['cy'])


def backproject_plane(cam, u, v, zplane):
    R = cam['R']
    a = (u - cam['cx']) / cam['fx']
    b = (v - cam['cy']) / cam['fy']
    d = [R[i][0] * a + R[i][1] * b + R[i][2] for i in range(3)]
    if abs(d[2]) < 1e-9:
        return None
    s = (zplane - cam['C'][2]) / d[2]
    if s <= 0:
        return None
    return (cam['C'][0] + s * d[0], cam['C'][1] + s * d[1], zplane)


def cam_moved(a, b):
    dc = math.sqrt(sum((a['C'][i] - b['C'][i]) ** 2 for i in range(3)))
    dr = 0.0
    for i in range(3):
        for j in range(3):
            dr = max(dr, abs(a['R'][i][j] - b['R'][i][j]))
    return dc + 0.2 * dr


def find_release(grippers, eefs):
    # first close (gripper < 0.5) followed by the first re-open (> 0.9): the drop frame
    t_close = -1
    for t in range(len(grippers)):
        if grippers[t] is not None and grippers[t] < 0.5:
            t_close = t
            break
    if t_close < 0:
        return None
    for t in range(t_close + 1, len(grippers)):
        if grippers[t] is not None and grippers[t] > 0.9:
            return {'t_close': t_close, 't_release': t, 'xy': (eefs[t][0], eefs[t][1]), 'z': eefs[t][2], 'grasp_xy': (eefs[t_close][0], eefs[t_close][1])}
    return None


def parked_span(cams, t_from):
    # longest run of (almost) identical wrist camera poses after t_from
    best = None
    start = t_from
    for t in range(t_from + 1, len(cams) + 1):
        if t == len(cams) or cam_moved(cams[t], cams[start]) > 0.002:
            if best is None or t - start > best[1] - best[0]:
                best = (start, t)
            start = t
    return best


def wrist_track(frames, scale, model, t0, t1, seed_uv, report):
    # joint tracking in a static camera from t0 to t1-1; target = detection nearest seed_uv at t0
    H = len(frames[t0])
    W = len(frames[t0][0])
    dets = detect_objects(frames[t0], scale, model, (0, 0, W, H), 1, 8)
    if len(dets) == 0:
        report['wrist_error'] = 'no detections'
        return None
    sizes = sorted([d['n'] for d in dets])
    good = [d for d in dets if d['n'] >= 20]
    if len(good) == 0:
        report['wrist_error'] = 'no sizeable detections'
        return None
    gs = sorted([d['n'] for d in good])
    med = gs[len(gs) // 2]
    good = [d for d in good if 0.4 * med <= d['n'] <= 2.5 * med]
    best = None
    for d in good:
        dd = math.sqrt((d['u'] - seed_uv[0]) ** 2 + (d['v'] - seed_uv[1]) ** 2)
        if best is None or dd < best[0]:
            best = (dd, d)
    report['wrist_n_det'] = len(good)
    report['wrist_obj_px'] = med
    report['wrist_seed_err_px'] = round(best[0], 1)
    tracks = []
    target = -1
    for d in good:
        if d is best[1]:
            target = len(tracks)
        tracks.append({'u': d['u'], 'v': d['v'], 'u0': d['u'], 'v0': d['v'], 'vu': 0.0, 'vv': 0.0, 'n0': float(d['n']),
                       'n': d['n'], 'lost': 0, 'lost_total': 0, 'maxd': 0.0, 'path': 0.0})
    state = {'tracks': tracks, 'size': float(med), 'w': math.sqrt(float(med)), 'roi': (0, 0, W, H)}
    for t in range(t0 + 1, t1):
        track_step(frames[t], scale, model, state, t)
    tr = tracks[target]
    report['wrist_final_uv'] = (round(tr['u'], 1), round(tr['v'], 1))
    report['wrist_lost_total'] = tr['lost_total']
    report['wrist_lost_now'] = tr['lost']
    report['wrist_path'] = round(tr['path'], 1)
    others = [math.sqrt((o['u'] - tr['u']) ** 2 + (o['v'] - tr['v']) ** 2) for o in tracks if o is not tr]
    report['wrist_nearest_other_px'] = round(min(others), 1) if len(others) > 0 else None
    return {'u': tr['u'], 'v': tr['v'], 'tracks': tracks, 'target': target, 'w': state['w'], 'seed_err': best[0]}
def probe_attr(x, name):
    if name == 'cameras':
        return x.cameras
    if name == 'robot_state':
        return x.robot_state
    if name == 'timestamp':
        return x.timestamp
    if name == 'timestamp_s':
        return x.timestamp_s
    if name == 'task':
        return x.task
    if name == 'task_context':
        return x.task_context
    if name == 'step_index':
        return x.step_index
    if name == 'rgb':
        return x.rgb
    if name == 'depth':
        return x.depth
    if name == 'intrinsics':
        return x.intrinsics
    if name == 'extrinsics':
        return x.extrinsics
    if name == 'intrinsic':
        return x.intrinsic
    if name == 'extrinsic':
        return x.extrinsic
    if name == 'K':
        return x.K
    if name == 'pose':
        return x.pose
    if name == 'camera_pose':
        return x.camera_pose
    if name == 'world_from_camera':
        return x.world_from_camera
    if name == 'camera_to_world':
        return x.camera_to_world
    if name == 'frame':
        return x.frame
    if name == 'width':
        return x.width
    if name == 'height':
        return x.height
    if name == 'name':
        return x.name
    if name == 'metadata':
        return x.metadata
    if name == 'calibration':
        return x.calibration
    if name == 'end_effector_poses':
        return x.end_effector_poses
    if name == 'joint_positions':
        return x.joint_positions
    if name == 'gripper_positions':
        return x.gripper_positions
    if name == 'base_frame':
        return x.base_frame
    if name == 'position':
        return x.position
    if name == 'quaternion_wxyz':
        return x.quaternion_wxyz
    if name == 'depth_scale':
        return x.depth_scale
    if name == 'units':
        return x.units
    if name == 'camera_name':
        return x.camera_name
    if name == 'info':
        return x.info
    raise ValueError('unknown attr')

PROBE_NAMES = ['cameras', 'robot_state', 'timestamp', 'timestamp_s', 'task', 'task_context', 'step_index', 'rgb', 'depth', 'intrinsics', 'extrinsics', 'intrinsic', 'extrinsic', 'K', 'pose', 'camera_pose', 'world_from_camera', 'camera_to_world', 'frame', 'width', 'height', 'name', 'metadata', 'calibration', 'end_effector_poses', 'joint_positions', 'gripper_positions', 'base_frame', 'position', 'quaternion_wxyz', 'depth_scale', 'units', 'camera_name', 'info']


def probe_fields(x, depth):
    out = {}
    for name in PROBE_NAMES:
        try:
            y = probe_attr(x, name)
        except Exception:
            continue
        if y is None:
            out[name] = 'None'
            continue
        if depth < 2 and not is_image(y) and try_keys(y) is None and try_len(y) < 0:
            sub = probe_fields(y, depth + 1)
            if len(sub) > 0:
                out[name] = sub
                continue
        d = describe(y, 2)
        if try_keys(y) is not None and depth < 2:
            sub = {}
            for k in try_keys(y)[:6]:
                try:
                    sub[str(k)] = probe_fields(y[k], depth + 1)
                    if len(sub[str(k)]) == 0:
                        sub[str(k)] = describe(y[k], 2)
                except Exception:
                    sub[str(k)] = '?'
            out[name] = sub
            continue
        if not is_image(y) and try_len(y) > 0 and try_len(y) <= 16:
            try:
                d = str(d) + ' val=' + str([round(float(v), 4) for v in y])[:200]
            except Exception:
                try:
                    d = str(d) + ' val=' + str([[round(float(c), 4) for c in v] for v in y])[:300]
                except Exception:
                    pass
        out[name] = d
    return out

# ======================= VideoRepick main program =======================
# 1. read the conditioning video: learn the object colour, find the first-frame spot the robot
#    emptied (the picked object), then jointly track every object through the shuffle;
# 2. localise that object in the current front view (colour mask -> depth points);
# 3. pick it up / put it down N times in place (N parsed from the instruction); press the button.

report = {'version': 'v06'}
STEPS = {'total': 0}


def note(key, value):
    report[key] = value
    print('[VR] ' + str(key) + ': ' + str(value)[:1500])


def try_len(x):
    try:
        return len(x)
    except Exception:
        return -1


def try_keys(x):
    try:
        return list(x.keys())
    except Exception:
        return None


def is_str(x):
    try:
        r = (str(x) == x)
        return r is True
    except Exception:
        return False


def is_image(x):
    try:
        h = len(x)
        row = x[0]
        w = len(row)
        px = row[0]
        c = len(px)
        float(px[0])
    except Exception:
        return False
    return h >= 16 and w >= 16 and (c == 3 or c == 4)


ATTR_NAMES = ['frames', 'observations', 'obs', 'steps', 'images', 'rgb', 'front', 'front_rgb', 'cameras',
              'camera_frames', 'video', 'color', 'image', 'records', 'sequence', 'rgb_frames', 'camera', 'value',
              'front_image', 'rgb_image', 'observation', 'frame', 'views', 'data', 'array', 'pixels']


def get_attr(x, name):
    if name == 'frames':
        return x.frames
    if name == 'observations':
        return x.observations
    if name == 'obs':
        return x.obs
    if name == 'steps':
        return x.steps
    if name == 'images':
        return x.images
    if name == 'rgb':
        return x.rgb
    if name == 'front':
        return x.front
    if name == 'front_rgb':
        return x.front_rgb
    if name == 'cameras':
        return x.cameras
    if name == 'camera_frames':
        return x.camera_frames
    if name == 'video':
        return x.video
    if name == 'color':
        return x.color
    if name == 'image':
        return x.image
    if name == 'records':
        return x.records
    if name == 'sequence':
        return x.sequence
    if name == 'rgb_frames':
        return x.rgb_frames
    if name == 'camera':
        return x.camera
    if name == 'value':
        return x.value
    if name == 'front_image':
        return x.front_image
    if name == 'rgb_image':
        return x.rgb_image
    if name == 'observation':
        return x.observation
    if name == 'frame':
        return x.frame
    if name == 'views':
        return x.views
    if name == 'data':
        return x.data
    if name == 'array':
        return x.array
    if name == 'pixels':
        return x.pixels
    raise ValueError('unknown attr')


def apply_path(x, steps):
    cur = x
    for st in steps:
        kind = st[0]
        if kind == 'k':
            cur = cur[st[1]]
        elif kind == 'a':
            cur = get_attr(cur, st[1])
        elif kind == 'i':
            cur = cur[st[1]]
    return cur


def path_str(steps):
    out = ''
    for st in steps:
        if st[0] == 'k':
            out += '[' + str(st[1]) + ']'
        elif st[0] == 'a':
            out += '.' + str(st[1])
        else:
            out += '[' + str(st[1]) + ']'
    return out


def explore(x, steps, depth, out, allow_records):
    if depth > 7:
        return
    if is_image(x):
        out.append(('image', steps, None))
        return
    if is_str(x):
        return
    ks = try_keys(x)
    if ks is not None:
        for k in ks:
            try:
                y = x[k]
            except Exception:
                continue
            explore(y, steps + [('k', k)], depth + 1, out, allow_records)
        return
    n = try_len(x)
    if n > 0:
        try:
            first = x[0]
        except Exception:
            first = None
        if first is None:
            return
        if is_image(first):
            out.append(('stream', steps, []))
            return
        if allow_records:
            sub = []
            explore(first, [], depth + 1, sub, False)
            for d in sub:
                if d[0] == 'image':
                    out.append(('stream', steps, d[1]))
                elif d[0] == 'stream':
                    try:
                        m = len(apply_path(first, d[1]))
                    except Exception:
                        m = 0
                    for j in range(min(m, 4)):
                        out.append(('stream', steps, d[1] + [('i', j)]))
            if len(sub) > 0:
                return
        for i in range(min(n, 6)):
            try:
                y = x[i]
            except Exception:
                continue
            explore(y, steps + [('i', i)], depth + 1, out, False)
        return
    if n == 0:
        return
    for name in ATTR_NAMES:
        try:
            y = get_attr(x, name)
        except Exception:
            continue
        if y is None:
            continue
        explore(y, steps + [('a', name)], depth + 1, out, allow_records)


def describe(x, depth):
    if depth > 4:
        return '...'
    if is_image(x):
        try:
            return 'image ' + str(len(x)) + 'x' + str(len(x[0])) + 'x' + str(len(x[0][0]))
        except Exception:
            return 'image'
    if is_str(x):
        return 'str:' + x[:60]
    ks = try_keys(x)
    if ks is not None:
        out = {}
        for k in ks[:16]:
            try:
                out[str(k)] = describe(x[k], depth + 1)
            except Exception:
                out[str(k)] = '?'
        return out
    n = try_len(x)
    if n > 0:
        try:
            return 'seq[' + str(n) + '] of ' + str(describe(x[0], depth + 1))
        except Exception:
            return 'seq[' + str(n) + ']'
    try:
        v = float(x)
        return 'num:' + str(round(v, 4))
    except Exception:
        pass
    return 'obj'


def stream_frames(root, desc):
    seq = apply_path(root, desc[1])
    sub = desc[2]
    n = len(seq)
    if len(sub) == 0:
        return [seq[i] for i in range(n)]
    return [apply_path(seq[i], sub) for i in range(n)]


def name_score(text):
    t = text.lower()
    s = 0
    if 'front' in t:
        s += 10
    if 'wrist' in t or 'hand' in t or 'eye' in t:
        s -= 10
    if 'depth' in t or 'seg' in t or 'mask' in t:
        s -= 20
    if 'rgb' in t or 'color' in t or 'colour' in t:
        s += 1
    return s


def pixel_scale(img):
    mx = 0.0
    try:
        h = len(img)
        w = len(img[0])
        for k in range(1, 9):
            y = (h * k) // 10
            row = img[y]
            for j in range(1, 9):
                px = row[(w * j) // 10]
                for c in range(3):
                    v = float(px[c])
                    if v > mx:
                        mx = v
    except Exception:
        return 1.0
    if mx <= 1.0:
        return 255.0
    return 1.0


def image_diff(a, b):
    try:
        ha = len(a)
        wa = len(a[0])
        hb = len(b)
        wb = len(b[0])
        sa = pixel_scale(a)
        sb = pixel_scale(b)
        tot = 0.0
        cnt = 0
        for k in range(1, 20):
            for j in range(1, 20):
                pa = a[(ha * k) // 20][(wa * j) // 20]
                pb = b[(hb * k) // 20][(wb * j) // 20]
                for c in range(3):
                    tot += abs(float(pa[c]) * sa - float(pb[c]) * sb)
                    cnt += 1
        return tot / max(1, cnt)
    except Exception:
        return 999.0


def current_image(camera_word):
    try:
        obs = get_observation()
    except Exception as exc:
        note('obs_error', str(exc)[:200])
        return None
    found = []
    explore(obs, [], 0, found, False)
    best = None
    for d in found:
        if d[0] != 'image':
            continue
        label = path_str(d[1]).lower()
        if 'depth' in label or 'seg' in label or 'mask' in label:
            continue
        sc = 0
        if camera_word in label:
            sc += 10
        if 'rgb' in label or 'color' in label:
            sc += 1
        if best is None or sc > best[0]:
            best = (sc, d)
    if best is None:
        return None
    try:
        return apply_path(obs, best[1][1])
    except Exception:
        return None


def conditioning_streams(video):
    found = []
    explore(video, [], 0, found, True)
    streams = []
    for d in found:
        if d[0] == 'stream':
            streams.append(d)
    return streams


def pick_front_stream(video, streams, current):
    best = None
    for d in streams:
        label = path_str(d[1]) + path_str(d[2])
        try:
            frames = stream_frames(video, d)
        except Exception:
            continue
        if len(frames) < 2:
            continue
        sc = float(name_score(label))
        if current is not None:
            diff = image_diff(frames[len(frames) - 1], current)
            sc -= diff / 10.0
        else:
            diff = -1.0
        if best is None or sc > best[0]:
            best = (sc, frames, label, diff)
    return best


# ---------------- small math helpers ----------------
def quat_mul(a, b):
    w1 = a[0]
    x1 = a[1]
    y1 = a[2]
    z1 = a[3]
    w2 = b[0]
    x2 = b[1]
    y2 = b[2]
    z2 = b[3]
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def yaw_quat(theta):
    return (math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0))


def finger_axis_angle(q):
    # parallel-jaw fingers close along the end-effector y axis
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    return math.atan2(r11, r01)


def wrap_half(angle):
    # wrap to (-pi/2, pi/2]
    while angle > math.pi / 2.0:
        angle -= math.pi
    while angle <= -math.pi / 2.0:
        angle += math.pi
    return angle


def quantile(values, fraction):
    ordered = sorted(float(x) for x in values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def min_area_rect(pts2):
    best = None
    for k in range(45):
        ang = k * (math.pi / 2.0) / 45.0
        ca = math.cos(ang)
        sa = math.sin(ang)
        xs = [p[0] * ca + p[1] * sa for p in pts2]
        ys = [-p[0] * sa + p[1] * ca for p in pts2]
        x0 = quantile(xs, 0.03)
        x1 = quantile(xs, 0.97)
        y0 = quantile(ys, 0.03)
        y1 = quantile(ys, 0.97)
        area = (x1 - x0) * (y1 - y0)
        if best is None or area < best[0]:
            mx = 0.5 * (x0 + x1)
            my = 0.5 * (y0 + y1)
            cx = mx * ca - my * sa
            cy = mx * sa + my * ca
            best = (area, cx, cy, x1 - x0, y1 - y0, ang)
    return (best[1], best[2], best[3], best[4], best[5])


def parse_repetitions(text):
    t = ' ' + text.lower().replace(',', ' ').replace('.', ' ') + ' '
    table = [(' once ', 1), (' one time ', 1), (' twice ', 2), (' two times ', 2), (' 2 times ', 2),
             (' thrice ', 3), (' three times ', 3), (' 3 times ', 3), (' four times ', 4), (' 4 times ', 4),
             (' five times ', 5), (' 5 times ', 5)]
    for pat, n in table:
        if pat in t:
            return n
    return 1


# ---------------- perception helpers ----------------
def cloud_points(pc):
    try:
        pts = pc.points
    except Exception:
        return []
    out = []
    try:
        n = len(pts)
    except Exception:
        return []
    for i in range(n):
        p = pts[i]
        try:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
        except Exception:
            continue
        if x == x and y == y and z == z:
            out.append((x, y, z))
    return out


def seg_candidates(seg):
    out = []
    try:
        lst = list(seg.segmentations)
    except Exception:
        lst = None
    if lst is not None:
        for i in range(len(lst)):
            c = lst[i]
            box = None
            try:
                b = c.box_xyxy
                box = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            except Exception:
                box = None
            score = None
            try:
                score = float(c.score)
            except Exception:
                score = None
            out.append({'obj': c, 'box': box, 'score': score})
        return out
    try:
        masks = list(seg.masks)
    except Exception:
        return out
    boxes = None
    scores = None
    try:
        boxes = list(seg.boxes)
    except Exception:
        boxes = None
    try:
        scores = list(seg.scores)
    except Exception:
        scores = None
    for i in range(len(masks)):
        box = None
        if boxes is not None and i < len(boxes):
            try:
                b = boxes[i]
                box = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            except Exception:
                box = None
        score = None
        if scores is not None and i < len(scores):
            try:
                score = float(scores[i])
            except Exception:
                score = None
        out.append({'obj': masks[i], 'box': box, 'score': score})
    return out


def project_any(seg_or_mask, camera, frame):
    forms = [seg_or_mask]
    try:
        c = seg_candidates(seg_or_mask)
        if len(c) > 0:
            forms.append(c[0]['obj'])
            try:
                forms.append(c[0]['obj'].mask)
            except Exception:
                pass
    except Exception:
        pass
    try:
        forms.append(seg_or_mask.masks[0])
    except Exception:
        pass
    try:
        forms.append(seg_or_mask.mask)
    except Exception:
        pass
    last_err = ''
    for f in forms:
        try:
            pc = mask_to_point_cloud(f, camera, target_frame=frame)
            pts = cloud_points(pc)
            if len(pts) > 0:
                return pts
        except Exception as exc:
            last_err = str(exc)[:160]
    if last_err != '':
        print('[VR] project_any failed: ' + last_err)
    return []


def pixel_mask(h, w, cells):
    mask = [[False] * w for y in range(h)]
    for c in cells:
        if 0 <= c[1] < h and 0 <= c[0] < w:
            mask[c[1]][c[0]] = True
    return mask


def object_cells(img, scale, model, u, v, radius, others):
    # object-coloured pixels near (u, v) that are closer to (u, v) than to any other tracked object
    H = len(img)
    W = len(img[0])
    rows = frame_rows(img, scale, int(v - radius) - 1, int(v + radius) + 2)
    cells = []
    for y in range(max(0, int(v - radius)), min(H, int(v + radius) + 2)):
        rw = rows.get(y)
        if rw is None:
            continue
        for x in range(max(0, int(u - radius)), min(W, int(u + radius) + 2)):
            d0 = (x - u) ** 2 + (y - v) ** 2
            if d0 > radius * radius:
                continue
            if not is_obj(model, rw[x]):
                continue
            mine = True
            for o in others:
                if (x - o[0]) ** 2 + (y - o[1]) ** 2 < d0:
                    mine = False
                    break
            if mine:
                cells.append((x, y))
    return cells


def ring_cells(img, scale, model, u, v, r0, r1):
    H = len(img)
    W = len(img[0])
    rows = frame_rows(img, scale, int(v - r1) - 1, int(v + r1) + 2)
    cells = []
    for y in range(max(0, int(v - r1)), min(H, int(v + r1) + 2)):
        rw = rows.get(y)
        if rw is None:
            continue
        for x in range(max(0, int(u - r1)), min(W, int(u + r1) + 2)):
            d = (x - u) ** 2 + (y - v) ** 2
            if d < r0 * r0 or d > r1 * r1:
                continue
            if is_obj(model, rw[x]):
                continue
            cells.append((x, y))
    return cells


def object_geometry(pts, table_z):
    if len(pts) < 6:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    if table_z is None:
        table_z = quantile(zs, 0.02)
    keep = [p for p in pts if p[2] > table_z + 0.003 and p[2] < top + 0.01]
    if len(keep) < 6:
        keep = pts
    mx = quantile([p[0] for p in keep], 0.5)
    my = quantile([p[1] for p in keep], 0.5)
    keep = [p for p in keep if abs(p[0] - mx) < 0.05 and abs(p[1] - my) < 0.05]
    if len(keep) < 6:
        return None
    rect = min_area_rect([(p[0], p[1]) for p in keep])
    return {'cx': rect[0], 'cy': rect[1], 'top': top, 'table': table_z, 'side_a': rect[2], 'side_b': rect[3],
            'ang': rect[4], 'n': len(keep), 'mx': mx, 'my': my}


def cloud_summary(pts):
    if len(pts) < 5:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    cap = [p for p in pts if p[2] >= top - 0.008]
    cx = sum(p[0] for p in cap) / len(cap)
    cy = sum(p[1] for p in cap) / len(cap)
    ex = quantile([p[0] for p in pts], 0.95) - quantile([p[0] for p in pts], 0.05)
    ey = quantile([p[1] for p in pts], 0.95) - quantile([p[1] for p in pts], 0.05)
    return {'cx': cx, 'cy': cy, 'top': top, 'ex': ex, 'ey': ey, 'n': len(pts), 'bottom': quantile(zs, 0.05)}


def button_valid(s, obj):
    if s is None:
        return False
    if s['ex'] > 0.12 or s['ey'] > 0.12:
        return False
    if obj is not None:
        if s['top'] < obj['table'] + 0.004:
            return False
        if s['top'] > obj['table'] + 0.15:
            return False
        if abs(s['cx'] - obj['cx']) < 0.02 and abs(s['cy'] - obj['cy']) < 0.02:
            return False
    return True


def locate_button(obj, base_frame, img, scale, model):
    for prompt in ['button', 'white button', 'push button', 'round button']:
        try:
            seg = segment_text('front', prompt)
        except Exception as exc:
            note('button_seg_error', str(exc)[:200])
            continue
        cands = seg_candidates(seg)
        best = None
        for idx in range(min(len(cands), 6)):
            cand = cands[idx]
            score = cand['score']
            if score is None:
                score = 1.0 - 0.01 * idx
            pts = project_any(cand['obj'], 'front', base_frame)
            s = cloud_summary(pts)
            if not button_valid(s, obj):
                continue
            if best is None or score > best[0]:
                best = (score, s)
        if best is not None:
            note('button_prompt', prompt)
            return best[1]
    # fallback: bright neutral blobs -> SAM point prompt
    if img is not None:
        try:
            H = len(img)
            rows = frame_rows(img, scale, 0, H)
            cells = set()
            for y in range(0, H, 2):
                rw = rows[y]
                for x in range(0, len(rw), 2):
                    p = rw[x]
                    lo = min(p[0], p[1], p[2])
                    hi = max(p[0], p[1], p[2])
                    if lo >= 190 and hi - lo <= 25:
                        cells.add((x, y))
            comps = grid_components(cells, 2)
            order = sorted([(-len(comps[i]), i) for i in range(len(comps))])
            for entry in order[:6]:
                comp = comps[entry[1]]
                if len(comp) < 4:
                    continue
                cu = sum(c[0] for c in comp) / float(len(comp))
                cv = sum(c[1] for c in comp) / float(len(comp))
                seg = segment_points('front', [[int(round(cu)), int(round(cv))]])
                pts = project_any(seg, 'front', base_frame)
                s = cloud_summary(pts)
                if button_valid(s, obj):
                    note('button_prompt', 'white-blob@' + str((round(cu), round(cv))))
                    return s
        except Exception as exc:
            note('button_blob_error', str(exc)[:200])
    return None


# ---------------- motion helpers ----------------
def result_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def result_ok(res):
    try:
        return bool(res.ok)
    except Exception:
        return False


def result_err(res):
    out = ''
    try:
        out += str(res.status)
    except Exception:
        pass
    try:
        out += ' ' + str(res.error)[:200]
    except Exception:
        pass
    return out


CTRL = {'grip': 1.0, 'disabled': False, 'ended': False, 'variant': -1, 'joints_ok': True, 'emb': None}


def tcp_now():
    st = get_robot_state()
    p = st.end_effector_poses['primary']
    return [float(c) for c in p.position], [float(c) for c in p.quaternion_wxyz]


def quat_angle(a, b):
    d = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    d = min(1.0, d)
    return 2.0 * math.acos(d)


def step_ended(res):
    for k in range(2):
        try:
            if k == 0 and bool(res.terminated):
                return True
            if k == 1 and bool(res.truncated):
                return True
        except Exception:
            pass
    return False


def embodiment():
    if CTRL['emb'] is None:
        try:
            CTRL['emb'] = str(get_robot_state().embodiment)
        except Exception:
            CTRL['emb'] = 'cam_robomme'
    return CTRL['emb']


def make_action(t, g, variant):
    emb = embodiment()
    if variant == 0:
        return RobotAction({'primary': ArmCommand('joint_position', t, gripper_position=g)})
    if variant == 1:
        return RobotAction({'primary': ArmCommand('joint_position', t, gripper_position=g, embodiment=emb)})
    if variant == 2:
        return RobotAction({'primary': ArmCommand('joint_position', t, gripper_position=g)}, embodiment=emb)
    if variant == 3:
        return RobotAction({'primary': ArmCommand('joint_position', t, gripper_position=g, embodiment=emb)}, embodiment=emb)
    return RobotAction(arms={'primary': ArmCommand(mode='joint_position', target=tuple(t), gripper_position=g, embodiment=emb)}, embodiment=emb)


def res_text(res):
    out = ''
    try:
        out += str(res.status)
    except Exception:
        pass
    try:
        out += ' ' + str(res.error)[:300]
    except Exception:
        pass
    return out


def tick(t):
    # one control tick toward joint target t; returns (ok, ended)
    g = float(CTRL['grip'])
    t = [float(c) for c in t]
    if CTRL['variant'] >= 0:
        res = step(make_action(t, g, CTRL['variant']))
        return result_ok(res), step_ended(res)
    for variant in range(5):
        try:
            act = make_action(t, g, variant)
        except Exception as exc:
            note('action_variant_' + str(variant), 'construct failed: ' + str(exc)[:200])
            continue
        try:
            res = step(act)
        except Exception as exc:
            note('action_variant_' + str(variant), 'step raised: ' + str(exc)[:200])
            continue
        if result_ok(res):
            CTRL['variant'] = variant
            note('action_variant_used', variant)
            return True, step_ended(res)
        note('action_variant_' + str(variant), 'step not ok: ' + res_text(res))
    CTRL['disabled'] = True
    return False, False


def servo(pos, quat, base_frame, label, strategy, pos_tol, max_hold):
    # plan a joint path, step through it one control tick at a time, then hold the goal only
    # until the measured tool pose is within tolerance (move_to_pose's joint-space convergence
    # check never passes here: the native controller tracks the tool, not the joints)
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), base_frame)
    if strategy is None:
        plan = plan_motion(target)
    else:
        plan = plan_motion(target, strategy=strategy)
    if not bool(plan.ok):
        return None
    wps = plan.trajectory.joint_positions
    if len(wps) == 0:
        return None
    last = [float(c) for c in wps[len(wps) - 1]]
    if CTRL['disabled']:
        return joint_chunks(last, pos, quat, label, pos_tol, 60 + 2 * max_hold)
    n = 0
    for i in range(len(wps)):
        ok, ended = tick(wps[i])
        if not ok:
            if n == 0 and CTRL['disabled']:
                print('[VR] servo ' + label + ': step() unusable, switching to move_to_joints chunks')
                return joint_chunks(last, pos, quat, label, pos_tol, 60 + 2 * max_hold)
            break
        n += 1
        if ended:
            CTRL['ended'] = True
            STEPS['total'] += n
            print('[VR] servo ' + label + ' episode ended after ' + str(n) + ' ticks')
            return True
    perr = 1.0
    aerr = 1.0
    for h in range(max_hold + 1):
        p, q = tcp_now()
        perr = math.sqrt((p[0] - pos[0]) ** 2 + (p[1] - pos[1]) ** 2 + (p[2] - pos[2]) ** 2)
        aerr = quat_angle(q, quat)
        if perr < pos_tol and aerr < 0.05:
            break
        if h == max_hold:
            break
        ok, ended = tick(last)
        if not ok:
            break
        n += 1
        if ended:
            CTRL['ended'] = True
            break
    STEPS['total'] += n
    ok = perr < 2.5 * pos_tol and aerr < 0.12
    print('[VR] servo ' + label + ' ok=' + str(ok) + ' ticks=' + str(n) + ' wps=' + str(len(wps)) + ' perr=' + str(round(perr, 4)) + ' aerr=' + str(round(aerr, 3)) + ' total=' + str(STEPS['total']))
    return ok


def joint_chunks(goal, pos, quat, label, pos_tol, max_total):
    # move_to_joints honours max_steps as a cap: issue short chunks and stop on the measured tool pose
    n = 0
    perr = 1.0
    aerr = 1.0
    chunks = 0
    while n < max_total and CTRL['joints_ok']:
        try:
            r = move_to_joints(goal, tolerance=0.02, max_steps=10)
        except Exception as exc:
            note('move_to_joints_error', str(exc)[:200])
            CTRL['joints_ok'] = False
            return None
        k = result_steps(r)
        n += k
        chunks += 1
        err = result_err(r)
        if 'TERMINATED' in err or 'TRUNCATED' in err:
            CTRL['ended'] = True
            break
        p, q = tcp_now()
        perr = math.sqrt((p[0] - pos[0]) ** 2 + (p[1] - pos[1]) ** 2 + (p[2] - pos[2]) ** 2)
        aerr = quat_angle(q, quat)
        if perr < pos_tol and aerr < 0.05:
            break
        if k == 0:
            if chunks == 1:
                note('move_to_joints_zero', err[:200])
                CTRL['joints_ok'] = False
                return None
            break
    STEPS['total'] += n
    ok = perr < 2.5 * pos_tol and aerr < 0.12
    print('[VR] joints ' + label + ' ok=' + str(ok) + ' ticks=' + str(n) + ' chunks=' + str(chunks) + ' perr=' + str(round(perr, 4)) + ' aerr=' + str(round(aerr, 3)) + ' total=' + str(STEPS['total']))
    return ok


def go(pos, quat, base_frame, label, tol=0.035, max_steps=60, strategy=None, pos_tol=0.004, max_hold=25):
    if CTRL['ended']:
        return False
    if CTRL['joints_ok'] or not CTRL['disabled']:
        try:
            r = servo(pos, quat, base_frame, label, strategy, pos_tol, max_hold)
            if r is not None:
                return r
            print('[VR] servo ' + label + ': no usable plan/servo, using move_to_pose')
        except Exception as exc:
            CTRL['disabled'] = True
            CTRL['joints_ok'] = False
            note('servo_disabled', label + ': ' + str(exc)[:300])
    return go_mtp(pos, quat, base_frame, label, tol, max_steps, strategy)


def go_mtp(pos, quat, base_frame, label, tol=0.035, max_steps=60, strategy=None):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), base_frame)
    try:
        if strategy is None:
            res = move_to_pose(target, tolerance=tol, max_steps=max_steps)
        else:
            res = move_to_pose(target, tolerance=tol, max_steps=max_steps, strategy=strategy)
    except Exception as exc:
        print('[VR] move ' + label + ' raised ' + str(exc)[:200])
        return False
    n = result_steps(res)
    STEPS['total'] += n
    ok = result_ok(res)
    print('[VR] move ' + label + ' ok=' + str(ok) + ' steps=' + str(n) + ' total=' + str(STEPS['total']) + ('' if ok else ' err=' + result_err(res)))
    if 'TERMINATED' in result_err(res) or 'TRUNCATED' in result_err(res):
        CTRL['ended'] = True
    if not ok and n == 0:
        err = result_err(res)
        if 'max_steps' in err:
            return go_mtp(pos, quat, base_frame, label + '-retry', tol, max_steps * 2, strategy)
    return ok


def grip(close, label):
    if CTRL['ended']:
        return False
    CTRL['grip'] = 0.0 if close else 1.0
    try:
        res = close_gripper() if close else open_gripper()
    except Exception as exc:
        print('[VR] gripper ' + label + ' raised ' + str(exc)[:200])
        return False
    n = result_steps(res)
    STEPS['total'] += n
    print('[VR] gripper ' + label + ' ok=' + str(result_ok(res)) + ' steps=' + str(n) + ' total=' + str(STEPS['total']))
    return result_ok(res)


def gripper_opening():
    try:
        st = get_robot_state()
    except Exception:
        return None
    try:
        g = st.gripper_positions['primary']
        try:
            return float(g)
        except Exception:
            vals = [float(c) for c in g]
            return sum(vals) / len(vals)
    except Exception:
        pass
    try:
        g = st.grippers['primary']
        try:
            return float(g)
        except Exception:
            return float(g.position)
    except Exception:
        pass
    return None


# ======================= main =======================
lang = ''
try:
    lang = str(get_task_context().language)
except Exception as exc:
    note('context_error', str(exc)[:200])
note('language', lang)
reps = parse_repetitions(lang)
note('repetitions', reps)
try:
    note('controller', str(cam_robomme.get_controller_metadata())[:1500])
except Exception as exc:
    note('controller_error', str(exc)[:200])
try:
    note('task_meta', str(cam_robomme.get_task_metadata())[:800])
except Exception as exc:
    note('task_meta_error', str(exc)[:200])

state0 = get_robot_state()
base_frame = state0.base_frame
home_pose = state0.end_effector_poses['primary']
q_home = tuple(float(c) for c in home_pose.quaternion_wxyz)
note('home_pose', {'p': [round(float(c), 3) for c in home_pose.position], 'q': [round(c, 3) for c in q_home], 'frame': str(base_frame)})

# ---- 1. video analysis ----
current = current_image('front')
video = None
frames = None
try:
    video = cam_robomme.get_conditioning_video()
    note('video_structure', describe(video, 0))
    try:
        note('video_record_fields', probe_fields(video[0], 0))
        note('video_record_last_fields', probe_fields(video[len(video) - 1], 0))
    except Exception as exc:
        note('probe_error', str(exc)[:200])
    try:
        note('observation_fields', probe_fields(get_observation(), 0))
    except Exception as exc:
        note('probe_obs_error', str(exc)[:200])
except Exception as exc:
    note('video_error', str(exc)[:300])
streams = []
if video is not None:
    try:
        streams = conditioning_streams(video)
        info_streams = []
        for d in streams[:12]:
            lab = path_str(d[1]) + ('[*]' + path_str(d[2]) if len(d[2]) > 0 else '')
            try:
                n = len(apply_path(video, d[1]))
            except Exception:
                n = -1
            info_streams.append((lab, n))
        note('video_streams', info_streams)
    except Exception as exc:
        note('stream_error', str(exc)[:300])
best_stream = None
if len(streams) > 0:
    best_stream = pick_front_stream(video, streams, current)
if best_stream is not None:
    frames = best_stream[1]
    note('video_stream_used', {'path': best_stream[2], 'n': len(frames), 'last_vs_current_diff': round(best_stream[3], 2)})

vinfo = {}
vres = None
scale = 1.0
if frames is not None and len(frames) > 1:
    scale = pixel_scale(frames[0])
    try:
        vres = analyse_video(frames, scale, vinfo)
    except Exception as exc:
        vinfo['exception'] = str(exc)[:300]
        vres = None
note('video_info', vinfo)

# ---- 1b. geometry from the video records: drop location, camera poses ----
def rec_cam(rec, name):
    c = rec.cameras[name]
    pose = c.camera_pose
    return make_cam(c.intrinsics, quat_to_mat(pose.quaternion_wxyz), pose.position)


def rec_gripper(rec):
    try:
        g = rec.robot_state.gripper_positions['primary']
        try:
            return float(g)
        except Exception:
            vals = [float(c) for c in g]
            return sum(vals) / len(vals)
    except Exception:
        return None


def rec_eef(rec):
    try:
        p = rec.robot_state.end_effector_poses['primary'].position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


def obs_camera(name):
    obs = get_observation()
    c = obs.cameras[name]
    pose = c.camera_pose
    return c.rgb, make_cam(c.intrinsics, quat_to_mat(pose.quaternion_wxyz), pose.position)


release = None
front_cams = None
wrist_cams = None
wrist_frames = None
if video is not None:
    try:
        grips = [rec_gripper(video[t]) for t in range(len(video))]
        eefs = [rec_eef(video[t]) for t in range(len(video))]
        release = find_release(grips, eefs)
        note('release', release)
    except Exception as exc:
        note('release_error', str(exc)[:200])
    try:
        front_cams = [rec_cam(video[t], 'front') for t in range(len(video))]
        wrist_cams = [rec_cam(video[t], 'wrist') for t in range(len(video))]
        wrist_frames = [video[t].cameras['wrist'].rgb for t in range(len(video))]
    except Exception as exc:
        note('cams_error', str(exc)[:200])

model = None
if vres is not None:
    model = vres['model']
elif frames is not None:
    try:
        model = learn_colour_model(frames[0], scale, None)
    except Exception as exc:
        note('model_error', str(exc)[:200])

# table height: low quantile of non-object front pixels around the objects (occluders stand higher)
table_z = None
cur_scale = pixel_scale(current) if current is not None else 1.0
if current is not None and model is not None:
    try:
        H = len(current)
        W = len(current[0])
        rows = frame_rows(current, cur_scale, 0, H)
        cells = []
        objpx = []
        for y in range(0, H, 2):
            rw = rows[y]
            for x in range(0, W, 2):
                if is_obj(model, rw[x]):
                    objpx.append((x, y))
        if len(objpx) > 0:
            ou = sum(c[0] for c in objpx) / float(len(objpx))
            ov = sum(c[1] for c in objpx) / float(len(objpx))
        else:
            ou = W / 2.0
            ov = H / 2.0
        for y in range(max(0, int(ov - 40)), min(H, int(ov + 40)), 2):
            rw = rows[y]
            for x in range(max(0, int(ou - 40)), min(W, int(ou + 40)), 2):
                if not is_obj(model, rw[x]):
                    cells.append((x, y))
        tpts = project_any(pixel_mask(H, W, cells), 'front', base_frame)
        if len(tpts) > 20:
            table_z = quantile([p[2] for p in tpts], 0.25)
    except Exception as exc:
        note('table_error', str(exc)[:200])
note('table_z', table_z)
zt = table_z if table_z is not None else 0.0

# ---- 1c. is the front-view answer consistent with where the robot dropped the object? ----
front_ok = vres is not None
if vres is not None and release is not None and front_cams is not None:
    try:
        duv = project(front_cams[vres['S']], (release['xy'][0], release['xy'][1], zt + 0.02))
        dd = math.sqrt((duv[0] - vres['pick_uv_S'][0]) ** 2 + (duv[1] - vres['pick_uv_S'][1]) ** 2)
        note('front_drop_check', {'drop_uv': (round(duv[0], 1), round(duv[1], 1)), 'pick_uv_S': (round(vres['pick_uv_S'][0], 1), round(vres['pick_uv_S'][1], 1)), 'dist_px': round(dd, 1), 'w': round(vres['w'], 1)})
        if dd > 1.6 * vres['w']:
            front_ok = False
    except Exception as exc:
        note('front_check_error', str(exc)[:200])
if vres is not None and (vres['lost_now'] > 0 or vres['lost_total'] > 40):
    front_ok = False
note('front_ok', front_ok)

# ---- 1d. wrist-view fallback: the parked wrist camera sees the whole shuffle from above ----
wres = None
target_xy = None
if not front_ok and release is not None and wrist_cams is not None and model is not None:
    try:
        span = parked_span(wrist_cams, release['t_release'])
        note('wrist_parked_span', span)
        if span is not None and span[1] - span[0] > 20:
            seed = project(wrist_cams[span[0]], (release['xy'][0], release['xy'][1], zt + 0.02))
            winfo = {'seed': (round(seed[0], 1), round(seed[1], 1))}
            wscale = pixel_scale(wrist_frames[span[0]])
            wres = wrist_track(wrist_frames, wscale, model, span[0], span[1], seed, winfo)
            note('wrist_info', winfo)
            if wres is not None:
                p = backproject_plane(wrist_cams[span[1] - 1], wres['u'], wres['v'], zt + 0.02)
                if p is not None:
                    target_xy = (p[0], p[1])
                    note('wrist_target_xy', (round(p[0], 4), round(p[1], 4)))
    except Exception as exc:
        note('wrist_error', str(exc)[:300])


def wrist_localize(txy, label, quat=None, planned=True):
    # look down at txy with the wrist camera and measure the object nearest to it
    if quat is None:
        quat = q_home
    if planned:
        go((txy[0], txy[1], zt + 0.20), quat, base_frame, 'wrist-view-' + label, tol=0.035, max_steps=70,
           strategy=MotionStrategy(trajectory_planner='curobo'))
    else:
        go((txy[0], txy[1], zt + 0.20), quat, base_frame, 'wrist-view-' + label, tol=0.035, max_steps=40)
    img, cam = obs_camera('wrist')
    sc = pixel_scale(img)
    H = len(img)
    W = len(img[0])
    dets = [d for d in detect_objects(img, sc, model, (0, 0, W, H), 1, 8) if d['n'] >= 20]
    if len(dets) == 0:
        note('wrist_localize_' + label, 'no detections')
        return None
    puv = project(cam, (txy[0], txy[1], zt + 0.02))
    best = None
    for d in dets:
        dd = math.sqrt((d['u'] - puv[0]) ** 2 + (d['v'] - puv[1]) ** 2)
        if best is None or dd < best[0]:
            best = (dd, d)
    gs = sorted([d['n'] for d in dets])
    ww = math.sqrt(float(gs[len(gs) // 2]))
    others = [(d['u'], d['v']) for d in dets if d is not best[1]]
    u = best[1]['u']
    v = best[1]['v']
    for it in range(3):
        cells = object_cells(img, sc, model, u, v, 1.0 * ww, others)
        if len(cells) < 4:
            break
        u = sum(c[0] for c in cells) / float(len(cells))
        v = sum(c[1] for c in cells) / float(len(cells))
    cells = object_cells(img, sc, model, u, v, 1.1 * ww, others)
    pts = project_any(pixel_mask(H, W, cells), 'wrist', base_frame)
    geo = object_geometry(pts, table_z)
    note('wrist_localize_' + label, {'pred_uv': (round(puv[0], 1), round(puv[1], 1)), 'det_uv': (round(u, 1), round(v, 1)), 'err_px': round(best[0], 1),
                                     'cells': len(cells), 'n_det': len(dets), 'geo': None if geo is None else {k: round(geo[k], 4) for k in ['cx', 'cy', 'mx', 'my', 'top', 'table', 'side_a', 'side_b']}})
    return geo


# ---- 3. localise button (arm at home, view clear) ----
button = None
try:
    button = locate_button({'table': zt, 'cx': 1000.0, 'cy': 1000.0}, base_frame, current, pixel_scale(current) if current is not None else 1.0, None)
except Exception as exc:
    note('button_error', str(exc)[:300])
if button is not None:
    note('button', {k: round(button[k], 4) for k in ['cx', 'cy', 'top', 'ex', 'ey']})

# ---- 2. localise the target in the current view ----
def front_localize():
    img = current if current is not None else frames[len(frames) - 1]
    sc = pixel_scale(img)
    w = vres['w']
    u = vres['u']
    v = vres['v']
    others = []
    for k in range(len(vres['tracks'])):
        if k != vres['target']:
            others.append((vres['tracks'][k]['u'], vres['tracks'][k]['v']))
    # mean-shift on the current image (object-colour pixels nearer to this track than to others)
    for it in range(4):
        cells = object_cells(img, sc, model, u, v, 0.9 * w, others)
        if len(cells) < 4:
            break
        u = sum(c[0] for c in cells) / float(len(cells))
        v = sum(c[1] for c in cells) / float(len(cells))
    cells = object_cells(img, sc, model, u, v, 1.0 * w, others)
    note('target_uv_current', {'uv': (round(u, 1), round(v, 1)), 'cells': len(cells)})
    H = len(img)
    W = len(img[0])
    tz = table_z
    try:
        ring = ring_cells(img, sc, model, u, v, 1.3 * w, 2.2 * w)
        rpts = project_any(pixel_mask(H, W, ring), 'front', base_frame)
        if len(rpts) > 10:
            tz = quantile([p[2] for p in rpts], 0.5)
    except Exception as exc:
        note('ring_error', str(exc)[:200])
    pts = []
    if len(cells) >= 6:
        pts = project_any(pixel_mask(H, W, cells), 'front', base_frame)
    geo = object_geometry(pts, tz)
    if geo is None:
        try:
            seg = segment_points('front', [[int(round(u)), int(round(v))]])
            pts = project_any(seg, 'front', base_frame)
            geo = object_geometry(pts, tz)
            note('front_localize_via', 'segment_points')
        except Exception as exc:
            note('segment_points_error', str(exc)[:200])
    return geo


obj = None
how = 'none'
if front_ok:
    try:
        obj = front_localize()
        how = 'front_track'
    except Exception as exc:
        note('front_localize_error', str(exc)[:300])
if obj is None and target_xy is not None:
    try:
        obj = wrist_localize(target_xy, 'a')
        how = 'wrist_track'
    except Exception as exc:
        note('wrist_localize_error', str(exc)[:300])
if obj is None and vres is not None and not front_ok:
    try:
        obj = front_localize()
        how = 'front_track_unchecked'
    except Exception as exc:
        note('front_localize_error2', str(exc)[:300])
note('target_method', how)
if obj is not None:
    note('target_obj', {k: round(obj[k], 4) for k in ['cx', 'cy', 'mx', 'my', 'top', 'table', 'side_a', 'side_b', 'ang']})

if obj is None:
    note('fatal', 'target object could not be localised')

# ---- 4. manipulation ----
def grasp_plan(geo):
    # close the fingers across the shorter side of the footprint; squarish -> any quarter turn
    sa = geo['side_a']
    sb = geo['side_b']
    short_ang = geo['ang'] if sa <= sb else geo['ang'] + math.pi / 2.0
    dy = wrap_half(short_ang - finger_axis_angle(q_home))
    if max(sa, sb) < 1.25 * max(1e-4, min(sa, sb)):
        while dy > math.pi / 4.0:
            dy -= math.pi / 2.0
        while dy <= -math.pi / 4.0:
            dy += math.pi / 2.0
    height = max(0.01, geo['top'] - geo['table'])
    gz = geo['table'] + max(0.008, 0.5 * height)
    return {'x': 0.5 * (geo['cx'] + geo['mx']), 'y': 0.5 * (geo['cy'] + geo['my']), 'z': gz, 'dyaw': dy,
            'q': quat_mul(yaw_quat(dy), q_home), 'top': geo['top'], 'height': height}


def held(width):
    return width is not None and width > 0.06


if obj is not None:
    P = grasp_plan(obj)
    note('plan', {'grasp': [round(P['x'], 4), round(P['y'], 4), round(P['z'], 4)], 'dyaw_deg': round(math.degrees(P['dyaw']), 1), 'height': round(P['height'], 4)})
    g_open = gripper_opening()
    note('gripper_open_reading', g_open)
    hover_dz = 0.07
    if not go((P['x'], P['y'], P['top'] + hover_dz), P['q'], base_frame, 'hover-curobo', tol=0.035, max_steps=70, strategy=MotionStrategy(trajectory_planner='curobo')):
        go((P['x'], P['y'], P['top'] + hover_dz), P['q'], base_frame, 'hover', tol=0.035, max_steps=60, max_hold=15)
    go((P['x'], P['y'], P['z']), P['q'], base_frame, 'descend', tol=0.03, max_steps=40)
    done = 0
    attempts = 0
    while done < reps and attempts < reps + 2 and not CTRL['ended'] and STEPS['total'] < 1000:
        attempts += 1
        k = done
        grip(True, 'close-' + str(k))
        lift_z = P['z'] + 0.10
        go((P['x'], P['y'], lift_z), P['q'], base_frame, 'lift-' + str(k), tol=0.035, max_steps=40)
        width = gripper_opening()
        print('[VR] gripper reading after lift ' + str(k) + ': ' + str(width))
        if held(width):
            go((P['x'], P['y'], P['z'] + 0.004), P['q'], base_frame, 'putdown-' + str(k), tol=0.03, max_steps=40)
            grip(False, 'open-' + str(k))
            done += 1
        else:
            note('missed_grasp_' + str(attempts), width)
            grip(False, 'open-after-miss-' + str(attempts))
        if done >= reps:
            break
        # re-measure the object from above before (re)grasping: a released object can shift or tip
        geo = None
        try:
            geo = wrist_localize((P['x'], P['y']), 'r' + str(attempts), P['q'], False)
        except Exception as exc:
            note('relocalise_error', str(exc)[:200])
        if geo is not None and math.sqrt((geo['cx'] - P['x']) ** 2 + (geo['cy'] - P['y']) ** 2) < 0.06:
            P = grasp_plan(geo)
            note('replan_' + str(attempts), {'grasp': [round(P['x'], 4), round(P['y'], 4), round(P['z'], 4)], 'dyaw_deg': round(math.degrees(P['dyaw']), 1)})
        go((P['x'], P['y'], P['top'] + hover_dz), P['q'], base_frame, 'rehover-' + str(attempts), tol=0.035, max_steps=40)
        go((P['x'], P['y'], P['z']), P['q'], base_frame, 'redescend-' + str(attempts), tol=0.03, max_steps=40)
    note('cycles_done', done)
    go((P['x'], P['y'], P['top'] + hover_dz), P['q'], base_frame, 'retreat', tol=0.035, max_steps=40)

    # ---- 5. press the button ----
    if button is not None:
        bx = button['cx']
        by = button['cy']
        btop = button['top']
        go((bx, by, btop + 0.06), q_home, base_frame, 'button-hover', tol=0.035, max_steps=60, strategy=MotionStrategy(trajectory_planner='curobo'))
        grip(True, 'close-for-press')
        go((bx, by, btop + 0.01), q_home, base_frame, 'button-approach', tol=0.03, max_steps=50)
        go((bx, by, btop - 0.015), q_home, base_frame, 'button-press', tol=0.03, max_steps=40, max_hold=10)
        go((bx, by, btop + 0.05), q_home, base_frame, 'button-release', tol=0.035, max_steps=50)
    else:
        note('button_missing', True)

note('steps_total', STEPS['total'])
result = report
