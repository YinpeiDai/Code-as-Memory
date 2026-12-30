import math

# VideoRepick (v02): identify the object picked in the conditioning video by motion tracking
# (all objects may share one colour), then pick it up / put it down N times and press the button.

report = {'version': 'v02'}
FRAME_INFO = {'base': None}
STEPS = {'total': 0}

# ==== TRACKER BEGIN ====
# Pure-Python (math only) analysis of the conditioning video. Every object in the scene may share
# one colour, so identity comes from motion continuity, not from colour.

def hue_chroma(p):
    r = float(p[0])
    g = float(p[1])
    b = float(p[2])
    mx = r
    if g > mx:
        mx = g
    if b > mx:
        mx = b
    mn = r
    if g < mn:
        mn = g
    if b < mn:
        mn = b
    c = mx - mn
    if c <= 0.0:
        return (0.0, 0.0, mx)
    if mx == r:
        h = 60.0 * (((g - b) / c) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / c + 2.0)
    else:
        h = 60.0 * ((r - g) / c + 4.0)
    return (h, c, mx)


def hue_dist(a, b):
    d = abs(a - b) % 360.0
    if d > 180.0:
        d = 360.0 - d
    return d


def to_row(raw, scale):
    row = None
    try:
        row = raw.tolist()
    except Exception:
        row = None
    if row is None:
        row = [list(raw[x]) for x in range(len(raw))]
    if scale != 1.0:
        row = [[c * scale for c in px] for px in row]
    return row


def image_rows(image, scale, stride):
    # rows dict y -> list of pixels, for y on the stride grid
    out = {}
    h = len(image)
    for y in range(0, h, stride):
        out[y] = to_row(image[y], scale)
    return out


def comps_of(cells, stride):
    seen = set()
    comps = []
    for key in cells:
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        comp = []
        while len(stack) > 0:
            cur = stack.pop()
            comp.append(cur)
            cx = cur[0]
            cy = cur[1]
            for nb in ((cx + stride, cy), (cx - stride, cy), (cx, cy + stride), (cx, cy - stride),
                       (cx + stride, cy + stride), (cx - stride, cy - stride), (cx + stride, cy - stride), (cx - stride, cy + stride)):
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def learn_colour_model(rows, w, h):
    # table hue = dominant hue of chromatic pixels; object hue = dominant hue among compact,
    # object-sized components of chromatic pixels whose hue is far from the table's.
    hist = [0] * 36
    for y in range(0, h, 2):
        rw = rows[y]
        for x in range(0, w, 2):
            hc = hue_chroma(rw[x])
            if hc[1] >= 25.0:
                hist[int(hc[0] // 10.0) % 36] += 1
    best = 0
    for i in range(36):
        if hist[i] > hist[best]:
            best = i
    sx = 0.0
    sy = 0.0
    th0 = best * 10.0 + 5.0
    for y in range(0, h, 2):
        rw = rows[y]
        for x in range(0, w, 2):
            hc = hue_chroma(rw[x])
            if hc[1] >= 25.0 and hue_dist(hc[0], th0) <= 15.0:
                sx += math.cos(math.radians(hc[0]))
                sy += math.sin(math.radians(hc[0]))
    table_hue = math.degrees(math.atan2(sy, sx)) % 360.0
    nchrom = 0
    for i in range(36):
        nchrom += hist[i]
    table_grey = nchrom < 0.3 * float(((h + 1) // 2) * ((w + 1) // 2))
    if table_grey:
        # an achromatic table: every chromatic pixel is a candidate object pixel
        table_hue = -1000.0
    cand = {}
    for y in range(0, h, 1):
        rw = rows[y]
        for x in range(w):
            hc = hue_chroma(rw[x])
            if hc[1] >= 20.0 and (table_grey or hue_dist(hc[0], table_hue) >= 45.0):
                cand[(x, y)] = hc[0]
    ohist = [0.0] * 36
    good = 0
    good_comps = []
    for comp in comps_of(set(cand.keys()), 1):
        n = len(comp)
        if n < 8 or n > 900:
            continue
        xs = [c[0] for c in comp]
        ys = [c[1] for c in comp]
        bw = max(xs) - min(xs) + 1
        bh = max(ys) - min(ys) + 1
        if max(bw, bh) > 45:
            continue
        if n / float(bw * bh) < 0.3:
            continue
        good += 1
        good_comps.append(comp)
        for c in comp:
            ohist[int(cand[c] // 10.0) % 36] += 1.0
    sm = [ohist[(i - 1) % 36] + 2.0 * ohist[i] + ohist[(i + 1) % 36] for i in range(36)]
    ob = 0
    for i in range(36):
        if sm[i] > sm[ob]:
            ob = i
    sx = 0.0
    sy = 0.0
    oh0 = ob * 10.0 + 5.0
    for key in cand:
        hh = cand[key]
        if hue_dist(hh, oh0) <= 25.0:
            sx += math.cos(math.radians(hh))
            sy += math.sin(math.radians(hh))
    obj_hue = math.degrees(math.atan2(sy, sx)) % 360.0
    sats = []
    for comp in good_comps:
        for c in comp:
            if hue_dist(cand[c], obj_hue) <= 25.0:
                p = rows[c[1]][c[0]]
                mxv = max(p[0], p[1], p[2])
                if mxv > 0:
                    sats.append((mxv - min(p[0], p[1], p[2])) / float(mxv))
    sats.sort()
    sat_med = sats[len(sats) // 2] if len(sats) > 0 else 0.3
    if table_grey:
        table_hue = (obj_hue + 180.0) % 360.0
    return {'table_hue': table_hue, 'obj_hue': obj_hue, 'good_comps': good, 'peak': sm[ob], 'sat_med': sat_med,
            'table_grey': 1.0 if table_grey else 0.0}


def make_classifier(model, hue_tol, min_chroma):
    oh = model['obj_hue']
    th = model['table_hue']
    smin = 0.7 * model.get('sat_med', 0.3)

    def is_obj(p):
        r = p[0]
        g = p[1]
        b = p[2]
        mx = r
        if g > mx:
            mx = g
        if b > mx:
            mx = b
        mn = r
        if g < mn:
            mn = g
        if b < mn:
            mn = b
        c = mx - mn
        if c < min_chroma or c < smin * mx:
            return False
        if mx == r:
            hh = 60.0 * (((g - b) / c) % 6.0)
        elif mx == g:
            hh = 60.0 * ((b - r) / c + 2.0)
        else:
            hh = 60.0 * ((r - g) / c + 4.0)
        d = abs(hh - oh) % 360.0
        if d > 180.0:
            d = 360.0 - d
        if d > hue_tol:
            return False
        d2 = abs(hh - th) % 360.0
        if d2 > 180.0:
            d2 = 360.0 - d2
        return d2 >= 35.0
    return is_obj


def make_table_test(model):
    th = model['table_hue']
    grey = model.get('table_grey', 0.0) > 0.5

    def is_table(p):
        r = p[0]
        g = p[1]
        b = p[2]
        mx = max(r, g, b)
        mn = min(r, g, b)
        c = mx - mn
        if grey:
            return c < 20
        if c < 15:
            return False
        if mx == r:
            hh = 60.0 * (((g - b) / c) % 6.0)
        elif mx == g:
            hh = 60.0 * ((b - r) / c + 2.0)
        else:
            hh = 60.0 * ((r - g) / c + 4.0)
        d = abs(hh - th) % 360.0
        if d > 180.0:
            d = 360.0 - d
        return d <= 40.0
    return is_table


def is_grey(p):
    mx = max(p[0], p[1], p[2])
    mn = min(p[0], p[1], p[2])
    return (mx - mn) < 22


def cells_in(rows, is_obj, stride, w, h):
    cells = set()
    for y in range(0, h, stride):
        rw = rows[y]
        for x in range(0, w, stride):
            if is_obj(rw[x]):
                cells.add((x, y))
    return cells


def blobs_of(cells, stride, min_cells):
    out = []
    for comp in comps_of(cells, stride):
        if len(comp) < min_cells:
            continue
        mx = sum(c[0] for c in comp) / float(len(comp))
        my = sum(c[1] for c in comp) / float(len(comp))
        out.append({'u': mx, 'v': my, 'n': len(comp), 'cells': comp})
    return out


def pix(frame, scale, x, y):
    p = frame[y][x]
    if scale != 1.0:
        return (float(p[0]) * scale, float(p[1]) * scale, float(p[2]) * scale)
    return (int(p[0]), int(p[1]), int(p[2]))


def vacated_at(fr, scale, cl, is_table):
    vac = set()
    for c in cl:
        if is_table(pix(fr, scale, c[0], c[1])):
            vac.add(c)
    return vac


def find_pick(frames, scale, is_obj, is_table, stride, w, h, parked_grey):
    # The object picked in the video: frame-0 object cells that turn into bare table for several
    # frames (lifted away) and are then filled again by an object (put back) soon after.
    rows0 = image_rows(frames[0], scale, stride)
    cells0 = cells_in(rows0, is_obj, stride, w, h)
    blobs = blobs_of(cells0, stride, 3)
    info = {'n_blobs0': len(blobs)}
    if len(blobs) == 0:
        info['error'] = 'no object blobs in first frame'
        return info
    sizes = sorted(b['n'] for b in blobs)
    unit = sizes[len(sizes) // 2]
    info['unit'] = unit
    obj_w = stride * math.sqrt(float(unit))
    info['obj_px'] = obj_w
    nframes = len(frames)
    thr = max(3, int(0.45 * unit))
    cl = list(cells0)
    t_scan = 1
    t_limit = min(nframes - 4, max(60, int(0.6 * nframes)))
    rejected = []
    while t_scan < t_limit:
        run = 0
        last_c = None
        t_detect = -1
        for t in range(t_scan, t_limit):
            vac = vacated_at(frames[t], scale, cl, is_table)
            best = None
            if len(vac) >= thr:
                for comp in comps_of(vac, stride):
                    if len(comp) >= thr and (best is None or len(comp) > len(best)):
                        best = comp
            if best is None:
                run = 0
                last_c = None
                continue
            cc = (sum(c[0] for c in best) / float(len(best)), sum(c[1] for c in best) / float(len(best)))
            if last_c is not None and abs(cc[0] - last_c[0]) + abs(cc[1] - last_c[1]) < 0.7 * obj_w:
                run += 1
            else:
                run = 1
            last_c = cc
            if run >= 3:
                t_detect = t
                break
        if t_detect < 0:
            break
        spot = None
        t_pick = t_detect
        for t in range(t_detect, min(nframes, t_detect + 25)):
            for comp in comps_of(vacated_at(frames[t], scale, cl, is_table), stride):
                cc = (sum(c[0] for c in comp) / float(len(comp)), sum(c[1] for c in comp) / float(len(comp)))
                if abs(cc[0] - last_c[0]) + abs(cc[1] - last_c[1]) > 1.0 * obj_w:
                    continue
                if spot is None or len(comp) > len(spot):
                    spot = comp
                    t_pick = t
        if spot is None:
            t_scan = t_detect + 1
            continue
        best_blob = None
        sset = set(spot)
        for b in blobs:
            ov = len(sset & set(b['cells']))
            if ov > 0 and (best_blob is None or ov > best_blob[0]):
                best_blob = (ov, b)
        spot_cells = spot
        if best_blob is not None and best_blob[1]['n'] <= 1.6 * unit:
            spot_cells = best_blob[1]['cells']
        t_place = -1
        run_fill = 0
        for t in range(t_pick + 1, min(nframes, t_pick + 95)):
            fr = frames[t]
            nf = 0
            for c in spot_cells:
                if is_obj(pix(fr, scale, c[0], c[1])):
                    nf += 1
            if nf / float(len(spot_cells)) >= 0.4:
                run_fill += 1
            else:
                run_fill = 0
            if run_fill >= 3:
                t_place = t
                break
        su = sum(c[0] for c in spot_cells) / float(len(spot_cells))
        sv = sum(c[1] for c in spot_cells) / float(len(spot_cells))
        # the robot itself must have been at the spot around the lift (not a shuffle move)
        arm_near = 0
        r2 = (3.0 * obj_w) ** 2
        t_lo = max(0, t_detect - 40)
        t_hi = min(nframes, t_detect + 6)
        if parked_grey is None:
            t_hi = t_lo
        for t in range(t_lo, t_hi, 3):
            fr = frames[t]
            n = 0
            for y in range(int(sv - 3.0 * obj_w), int(sv + 3.0 * obj_w) + 1, stride):
                if y < 0 or y >= h:
                    continue
                for x in range(int(su - 3.0 * obj_w), int(su + 3.0 * obj_w) + 1, stride):
                    if x < 0 or x >= w:
                        continue
                    if (x - su) ** 2 + (y - sv) ** 2 > r2:
                        continue
                    key = (x - x % stride, y - y % stride)
                    if key in parked_grey:
                        continue
                    if is_grey(pix(fr, scale, x, y)):
                        n += 1
            if n > arm_near:
                arm_near = n
        if parked_grey is None:
            arm_near = 99
        else:
            # the same count while the robot is parked (noise / static clutter baseline)
            basel = 0
            for t in (nframes - 2, nframes - 2 - nframes // 6, nframes - 2 - nframes // 3):
                if t <= t_detect:
                    continue
                fr = frames[t]
                n = 0
                for y in range(int(sv - 3.0 * obj_w), int(sv + 3.0 * obj_w) + 1, stride):
                    if y < 0 or y >= h:
                        continue
                    for x in range(int(su - 3.0 * obj_w), int(su + 3.0 * obj_w) + 1, stride):
                        if x < 0 or x >= w:
                            continue
                        if (x - su) ** 2 + (y - sv) ** 2 > r2:
                            continue
                        key = (x - x % stride, y - y % stride)
                        if key in parked_grey:
                            continue
                        if is_grey(pix(fr, scale, x, y)):
                            n += 1
                if n > basel:
                    basel = n
            arm_near = arm_near - basel
        if t_place < 0 or t_place - t_pick > 90 or arm_near < 6:
            rejected.append((t_detect, round(su), round(sv), t_place, arm_near))
            t_scan = t_pick + 1
            if len(rejected) >= 40:
                break
            continue
        info['t_detect'] = t_detect
        info['t_pick'] = t_pick
        info['u'] = su
        info['v'] = sv
        info['spot'] = spot_cells
        info['t_place'] = t_place
        info['rejected'] = rejected
        return info
    info['rejected'] = rejected
    info['error'] = 'no object was seen lifted and put back'
    return info


def exclusion_mask(frames, scale, t0, t1, is_obj, stride, w, h, nsamp, use_grey):
    # cells that are robot / button / occluder (grey in many frames) or object-coloured almost
    # always (static clutter): never tracked.
    if t1 - t0 < 4:
        return set()
    step = max(1, (t1 - t0) // nsamp)
    grey = {}
    objc = {}
    ns = 0
    for t in range(t0, t1, step):
        rows = image_rows(frames[t], scale, stride)
        ns += 1
        for y in range(0, h, stride):
            rw = rows[y]
            for x in range(0, w, stride):
                p = rw[x]
                if use_grey and is_grey(p):
                    grey[(x, y)] = grey.get((x, y), 0) + 1
                elif is_obj(p):
                    objc[(x, y)] = objc.get((x, y), 0) + 1
    core = set()
    for c in grey:
        if grey[c] >= 0.4 * ns:
            core.add(c)
    for c in objc:
        if objc[c] >= 0.6 * ns:
            core.add(c)
    out = set(core)
    for c in core:
        for dx in (-2 * stride, -stride, 0, stride, 2 * stride):
            for dy in (-2 * stride, -stride, 0, stride, 2 * stride):
                out.add((c[0] + dx, c[1] + dy))
    return out


def split_blob(cells, k):
    # k-means (k centres) over a blob's cells, seeded along its principal axis
    n = float(len(cells))
    mx = sum(c[0] for c in cells) / n
    my = sum(c[1] for c in cells) / n
    if k <= 1:
        return [(mx, my)]
    sxx = sum((c[0] - mx) ** 2 for c in cells)
    syy = sum((c[1] - my) ** 2 for c in cells)
    sxy = sum((c[0] - mx) * (c[1] - my) for c in cells)
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ca = math.cos(ang)
    sa = math.sin(ang)
    proj = sorted((c[0] - mx) * ca + (c[1] - my) * sa for c in cells)
    cents = []
    for j in range(k):
        q = proj[int((j + 0.5) * len(proj) / k)]
        cents.append((mx + q * ca, my + q * sa))
    for it in range(8):
        sums = [[0.0, 0.0, 0] for j in range(k)]
        for c in cells:
            bj = 0
            bd = None
            for j in range(k):
                d = (c[0] - cents[j][0]) ** 2 + (c[1] - cents[j][1]) ** 2
                if bd is None or d < bd:
                    bd = d
                    bj = j
            sums[bj][0] += c[0]
            sums[bj][1] += c[1]
            sums[bj][2] += 1
        cents = [(sums[j][0] / sums[j][2], sums[j][1] / sums[j][2]) if sums[j][2] > 0 else cents[j] for j in range(k)]
    return cents


def init_tracks(cells, stride, unit, init_uv, max_d):
    # one track per object visible now (merged blobs split by area); target (nearest init_uv) first
    cents = []
    for b in blobs_of(cells, stride, max(2, int(0.3 * unit))):
        k = max(1, int(round(b['n'] / float(unit))))
        if k > 1 and b['n'] < 1.6 * unit:
            k = 1
        for c in split_blob(b['cells'], k):
            cents.append(c)
    if len(cents) == 0:
        return None, None
    best = 0
    for i in range(len(cents)):
        if (cents[i][0] - init_uv[0]) ** 2 + (cents[i][1] - init_uv[1]) ** 2 < (cents[best][0] - init_uv[0]) ** 2 + (cents[best][1] - init_uv[1]) ** 2:
            best = i
    d = math.sqrt((cents[best][0] - init_uv[0]) ** 2 + (cents[best][1] - init_uv[1]) ** 2)
    order = [best] + [i for i in range(len(cents)) if i != best]
    tracks = [{'u': cents[i][0], 'v': cents[i][1], 'vu': 0.0, 'vv': 0.0, 'lost': 0, 'n': unit} for i in order]
    if d > max_d:
        tracks = [{'u': init_uv[0], 'v': init_uv[1], 'vu': 0.0, 'vv': 0.0, 'lost': 0, 'n': unit}] + tracks
    return tracks, d


def detections(cells, stride, unit):
    out = []
    for b in blobs_of(cells, stride, max(2, int(0.3 * unit))):
        k = 1
        if b['n'] >= 1.6 * unit:
            k = max(2, int(round(b['n'] / float(unit))))
        if k == 1:
            out.append((b['u'], b['v'], b['n'], 1))
        else:
            for c in split_blob(b['cells'], k):
                out.append((c[0], c[1], b['n'] / float(k), k))
    return out


def track_target(frames, scale, t_start, tracks, is_obj, stride, w, h, obj_w, unit, n_max, excl):
    # Multi-target tracking by one-to-one association of per-frame object detections (merged
    # blobs split by area) with motion-predicted tracks, nearest pairs first. Track 0 = target.
    gate = 1.0 * obj_w
    hist = []
    nframes = len(frames)
    max_lost_tgt = 0
    for t in range(t_start + 1, nframes):
        rows = image_rows(frames[t], scale, stride)
        cells = cells_in(rows, is_obj, stride, w, h)
        if len(excl) > 0:
            cells = cells - excl
        # detections: blobs claimed by several tracks (touching / partly occluding objects) are
        # split by k-means seeded at those tracks' predictions and handed to them directly
        preds = [(tr['u'] + tr['vu'], tr['v'] + tr['vv']) for tr in tracks]
        dets = []
        fixed = []
        for b in blobs_of(cells, stride, max(2, int(0.3 * unit))):
            xs = [c[0] for c in b['cells']]
            ys = [c[1] for c in b['cells']]
            bx0 = min(xs) - 0.5 * obj_w
            bx1 = max(xs) + 0.5 * obj_w
            by0 = min(ys) - 0.5 * obj_w
            by1 = max(ys) + 0.5 * obj_w
            claim = []
            for i in range(len(tracks)):
                if tracks[i]['lost'] > 20:
                    continue
                pu = preds[i][0]
                pv = preds[i][1]
                if pu < bx0 or pu > bx1 or pv < by0 or pv > by1:
                    continue
                lim = (0.5 * obj_w) ** 2
                for c in b['cells']:
                    if (c[0] - pu) ** 2 + (c[1] - pv) ** 2 <= lim:
                        claim.append(i)
                        break
            ksz = max(1, int(round(b['n'] / float(unit))))
            if len(claim) >= 2 and b['n'] >= 1.15 * unit:
                k = min(len(claim), max(2, ksz + 1))
                # keep the k claimants whose predictions are closest to the blob centroid
                claim = [e[1] for e in sorted([((preds[i][0] - b['u']) ** 2 + (preds[i][1] - b['v']) ** 2, i) for i in claim])][:k]
                cents = [preds[i] for i in claim]
                for it in range(5):
                    sums = [[0.0, 0.0, 0] for j in range(k)]
                    for c in b['cells']:
                        bj = 0
                        bd = None
                        for j in range(k):
                            d = (c[0] - cents[j][0]) ** 2 + (c[1] - cents[j][1]) ** 2
                            if bd is None or d < bd:
                                bd = d
                                bj = j
                        sums[bj][0] += c[0]
                        sums[bj][1] += c[1]
                        sums[bj][2] += 1
                    cents = [(sums[j][0] / sums[j][2], sums[j][1] / sums[j][2]) if sums[j][2] > 0 else cents[j] for j in range(k)]
                for j in range(k):
                    fixed.append((claim[j], (cents[j][0], cents[j][1], b['n'] / float(k), k)))
                if ksz > k:
                    for c in split_blob(b['cells'], ksz)[k:]:
                        dets.append((c[0], c[1], b['n'] / float(ksz), ksz))
            elif ksz >= 2 and b['n'] >= 1.6 * unit:
                for c in split_blob(b['cells'], ksz):
                    dets.append((c[0], c[1], b['n'] / float(ksz), ksz))
            else:
                dets.append((b['u'], b['v'], b['n'], 1))
        ti_used = set()
        for fx in fixed:
            i = fx[0]
            d = fx[1]
            ti_used.add(i)
            tr = tracks[i]
            du = d[0] - tr['u']
            dv = d[1] - tr['v']
            tr['vu'] = 0.5 * tr['vu'] + 0.5 * du
            tr['vv'] = 0.5 * tr['vv'] + 0.5 * dv
            tr['u'] = d[0]
            tr['v'] = d[1]
            tr['lost'] = 0
        pairs = []
        for i in range(len(tracks)):
            if i in ti_used:
                continue
            tr = tracks[i]
            pu = tr['u'] + tr['vu']
            pv = tr['v'] + tr['vv']
            g = gate
            if tr['lost'] > 0:
                g = gate + 0.15 * obj_w * min(tr['lost'], 40)
            for j in range(len(dets)):
                d = math.sqrt((dets[j][0] - pu) ** 2 + (dets[j][1] - pv) ** 2)
                if d <= g:
                    pairs.append((d + (0.5 * obj_w if tr['lost'] > 0 else 0.0), i, j))
        pairs.sort()
        dj_used = set()
        for p in pairs:
            i = p[1]
            j = p[2]
            if i in ti_used or j in dj_used:
                continue
            ti_used.add(i)
            dj_used.add(j)
            tr = tracks[i]
            du = dets[j][0] - tr['u']
            dv = dets[j][1] - tr['v']
            if tr['lost'] > 0:
                du = 0.0
                dv = 0.0
            tr['vu'] = 0.5 * tr['vu'] + 0.5 * du
            tr['vv'] = 0.5 * tr['vv'] + 0.5 * dv
            tr['u'] = dets[j][0]
            tr['v'] = dets[j][1]
            tr['lost'] = 0
            tr['n'] = dets[j][2]
        for i in range(len(tracks)):
            if i in ti_used:
                continue
            tr = tracks[i]
            tr['lost'] += 1
            tr['vu'] *= 0.8
            tr['vv'] *= 0.8
            tr['u'] += tr['vu']
            tr['v'] += tr['vv']
        for j in range(len(dets)):
            if j in dj_used:
                continue
            # an unexplained detection: hand it to the nearest lost track if one is plausible,
            # else start a new track while fewer tracks than objects exist
            bi = -1
            bd = None
            for i in range(len(tracks)):
                tr = tracks[i]
                if tr['lost'] == 0 or i in ti_used:
                    continue
                d = math.sqrt((dets[j][0] - tr['u']) ** 2 + (dets[j][1] - tr['v']) ** 2)
                if d <= 2.0 * obj_w + 0.2 * obj_w * min(tr['lost'], 60) and (bd is None or d < bd):
                    bd = d
                    bi = i
            if bi >= 0:
                tr = tracks[bi]
                ti_used.add(bi)
                tr['u'] = dets[j][0]
                tr['v'] = dets[j][1]
                tr['vu'] = 0.0
                tr['vv'] = 0.0
                tr['lost'] = 0
            elif len(tracks) < n_max and dets[j][2] >= 0.5 * unit:
                tracks.append({'u': dets[j][0], 'v': dets[j][1], 'vu': 0.0, 'vv': 0.0, 'lost': 0, 'n': dets[j][2]})
        # duplicate suppression: two active tracks sitting on one spot -> drop the non-target one
        drop = set()
        for i in range(len(tracks)):
            for k in range(i + 1, len(tracks)):
                if k in drop or i in drop:
                    continue
                a = tracks[i]
                c = tracks[k]
                if a['lost'] == 0 and c['lost'] == 0 and (a['u'] - c['u']) ** 2 + (a['v'] - c['v']) ** 2 < (0.3 * obj_w) ** 2:
                    drop.add(k)
        if len(drop) > 0:
            tracks = [tracks[i] for i in range(len(tracks)) if i not in drop]
        if tracks[0]['lost'] > max_lost_tgt:
            max_lost_tgt = tracks[0]['lost']
        hist.append((t, round(tracks[0]['u'], 1), round(tracks[0]['v'], 1), tracks[0]['lost'], len(dets)))
    return {'u': tracks[0]['u'], 'v': tracks[0]['v'], 'lost': tracks[0]['lost'], 'max_lost': max_lost_tgt,
            'n_tracks': len(tracks), 'hist': hist,
            'others': [(round(tr['u'], 1), round(tr['v'], 1), tr['lost']) for tr in tracks[1:]]}


def stray_grey(frame, scale, excl_grey, stride, w, h):
    rows = image_rows(frame, scale, stride)
    n = 0
    for y in range(0, h, stride):
        rw = rows[y]
        for x in range(0, w, stride):
            if (x, y) not in excl_grey and is_grey(rw[x]):
                n += 1
    return n


def find_t_init(frames, scale, t_from, excl_grey, stride, w, h):
    # first frame after the pick where the robot is back in its parked pose: no more grey pixels
    # outside the grey cells of the parked-robot period than while parked, for 3 frames.
    run = 0
    nframes = len(frames)
    samples = []
    for k in range(6):
        t = nframes - 2 - k * max(1, (nframes // 2) // 6)
        if t > t_from:
            samples.append(stray_grey(frames[t], scale, excl_grey, stride, w, h))
    samples.sort()
    base = 6
    if len(samples) > 0:
        base = samples[len(samples) - 1] + 6
    for t in range(t_from, nframes):
        rows = image_rows(frames[t], scale, stride)
        n = 0
        for y in range(0, h, stride):
            rw = rows[y]
            for x in range(0, w, stride):
                if (x, y) not in excl_grey and is_grey(rw[x]):
                    n += 1
        if n <= base:
            run += 1
            if run >= 3:
                return t
        else:
            run = 0
    return -1


def grey_mask(frames, scale, t0, t1, stride, w, h, nsamp):
    if t1 - t0 < 2:
        return set()
    step = max(1, (t1 - t0) // nsamp)
    grey = {}
    ns = 0
    for t in range(t0, t1, step):
        rows = image_rows(frames[t], scale, stride)
        ns += 1
        for y in range(0, h, stride):
            rw = rows[y]
            for x in range(0, w, stride):
                if is_grey(rw[x]):
                    grey[(x, y)] = grey.get((x, y), 0) + 1
    out = set()
    for c in grey:
        if grey[c] >= 0.25 * ns:
            out.add(c)
    grown = set(out)
    for c in out:
        for dx in (-stride, 0, stride):
            for dy in (-stride, 0, stride):
                grown.add((c[0] + dx, c[1] + dy))
    return grown


def analyse_front_video(frames, scale):
    h = len(frames[0])
    w = len(frames[0][0])
    stride = 2
    rows0 = image_rows(frames[0], scale, 1)
    model = learn_colour_model(rows0, w, h)
    is_obj = make_classifier(model, 35.0, 18.0)
    is_table = make_table_test(model)
    info = {'model': {k: round(model[k], 2) for k in model}, 'n_frames': len(frames), 'w': w, 'h': h}
    nf = len(frames)
    # parked-robot period: the second half of the video (the arm parks right after the put-back)
    ts0 = nf // 2
    grey_table = model.get('table_grey', 0.0) > 0.5
    gm = None
    if not grey_table:
        gm = grey_mask(frames, scale, ts0, nf - 1, stride, w, h, 16)
    pk = find_pick(frames, scale, is_obj, is_table, stride, w, h, gm)
    for k in pk:
        if k != 'spot':
            info['pick_' + k] = pk[k]
    if 'error' in pk:
        info['error'] = pk['error']
        return info
    ts0 = max(pk['t_place'] + 1, nf // 2)
    excl = exclusion_mask(frames, scale, ts0, nf - 1, is_obj, stride, w, h, 24, not grey_table)
    t_init = -1
    if gm is not None:
        t_init = find_t_init(frames, scale, pk['t_place'], gm, stride, w, h)
    if t_init < 0:
        t_init = min(nf - 1, pk['t_place'] + 40)
        info['t_init_fallback'] = True
    info['t_init'] = t_init
    spot = pk['spot']
    for c in spot:
        if c in excl:
            excl.discard(c)
    info['excl_cells'] = len(excl)
    rows = image_rows(frames[t_init], scale, stride)
    cells = cells_in(rows, is_obj, stride, w, h) - excl
    tracks, d0 = init_tracks(cells, stride, pk['unit'], (pk['u'], pk['v']), 1.5 * pk['obj_px'])
    if tracks is None:
        tracks = [{'u': pk['u'], 'v': pk['v'], 'vu': 0.0, 'vv': 0.0, 'lost': 0, 'n': pk['unit']}]
        info['init_warning'] = 'no objects at t_init'
    else:
        info['init_offset_px'] = round(d0, 1)
        info['init_tracks'] = len(tracks)
    c0 = cells_in(image_rows(frames[0], scale, stride), is_obj, stride, w, h) - excl
    n0 = 0
    for b in blobs_of(c0, stride, 3):
        if b['n'] >= 0.4 * pk['unit']:
            n0 += max(1, int(round(b['n'] / float(pk['unit']))))
    info['n_objects0'] = n0
    res = track_target(frames, scale, t_init, tracks, is_obj, stride, w, h, pk['obj_px'], pk['unit'],
                       max(len(tracks), n0), excl)
    info['final_uv'] = (round(res['u'], 1), round(res['v'], 1))
    info['final_lost'] = res['lost']
    info['max_lost'] = res['max_lost']
    info['n_tracks'] = res['n_tracks']
    info['others'] = res['others']
    info['hist'] = res['hist']
    info['colour_model'] = model
    return info
# ==== TRACKER END ====

# ==== WRIST TRACKER BEGIN ====
# The wrist camera rides on the arm: it holds the picked object fixed in view from grasp to
# release, then (after the arm parks) watches the shuffle from above, free of front-view occluders.

def wrist_blobs(frame, scale, is_obj, stride, w, h, min_cells):
    rows = image_rows(frame, scale, stride)
    cells = cells_in(rows, is_obj, stride, w, h)
    return cells, blobs_of(cells, stride, min_cells)


def frame_motion(fa, fb, scale, w, h):
    # median abs difference of 3x3-averaged samples on a sparse grid: camera motion changes almost
    # every table sample, moving light patches / objects / sensor noise change few or little
    vals = []
    for y in range(8, h - 8, 12):
        ras = [fa[y - 1], fa[y], fa[y + 1]]
        rbs = [fb[y - 1], fb[y], fb[y + 1]]
        for x in range(8, w - 8, 12):
            d = 0.0
            for ch in range(3):
                sa = 0.0
                sb = 0.0
                for k in range(3):
                    ra = ras[k]
                    rb = rbs[k]
                    sa += float(ra[x - 1][ch]) + float(ra[x][ch]) + float(ra[x + 1][ch])
                    sb += float(rb[x - 1][ch]) + float(rb[x][ch]) + float(rb[x + 1][ch])
                d += abs(sa - sb) / 9.0
            vals.append(d)
    vals.sort()
    if len(vals) == 0:
        return 0.0
    return scale * vals[len(vals) // 2] / 3.0


def find_held_phase(frames, scale, is_obj, stride, w, h, t_max):
    # longest run of frames with a large object blob touching the lower image half that keeps its
    # place in the image (moves with the camera) while the camera moves over the table
    big = 0.012 * w * h / float(stride * stride)
    prev = None
    run = []
    best = None
    for t in range(0, t_max):
        cells, bl = wrist_blobs(frames[t], scale, is_obj, stride, w, h, int(big))
        cand = None
        for b in bl:
            ys = [c[1] for c in b['cells']]
            if max(ys) < 0.55 * h:
                continue
            if cand is None or b['n'] > cand['n']:
                cand = b
        ok = False
        if cand is not None and prev is not None:
            if abs(cand['u'] - prev['u']) + abs(cand['v'] - prev['v']) < 0.03 * w and 0.75 < cand['n'] / float(prev['n']) < 1.33:
                ok = True
        if ok:
            run.append((t, cand))
        else:
            if len(run) >= 12 and (best is None or len(run) >= len(best) - 5):
                best = run
            run = []
        prev = cand
    if len(run) >= 12 and (best is None or len(run) >= len(best) - 5):
        best = run
    return best


def wrist_track(frames, scale, t0, t1, init, is_obj, stride, w, h):
    # size-adaptive multi-object tracking (objects change apparent size as the camera moves);
    # track 0 = target. init = list of (u, v, n).
    tracks = []
    for c in init:
        tracks.append({'u': c[0], 'v': c[1], 'vu': 0.0, 'vv': 0.0, 'lost': 0, 'n': float(c[2])})
    hist = []
    max_lost = 0
    for t in range(t0, t1):
        cells, bl = wrist_blobs(frames[t], scale, is_obj, stride, w, h, 3)
        preds = [(tr['u'] + tr['vu'], tr['v'] + tr['vv']) for tr in tracks]
        dets = []
        fixed = []
        for b in bl:
            xs = [c[0] for c in b['cells']]
            ys = [c[1] for c in b['cells']]
            claim = []
            for i in range(len(tracks)):
                tr = tracks[i]
                if tr['lost'] > 15:
                    continue
                r = 0.35 * stride * math.sqrt(tr['n'])
                pu = preds[i][0]
                pv = preds[i][1]
                if pu < min(xs) - r or pu > max(xs) + r or pv < min(ys) - r or pv > max(ys) + r:
                    continue
                for c in b['cells']:
                    if (c[0] - pu) ** 2 + (c[1] - pv) ** 2 <= r * r:
                        claim.append(i)
                        break
            if len(claim) >= 2:
                big = 0.0
                for i in claim:
                    if tracks[i]['n'] > big:
                        big = tracks[i]['n']
                if b['n'] >= 1.15 * big:
                    k = len(claim)
                    cents = [preds[i] for i in claim]
                    for it in range(5):
                        sums = [[0.0, 0.0, 0] for j in range(k)]
                        for c in b['cells']:
                            bj = 0
                            bd = None
                            for j in range(k):
                                d = (c[0] - cents[j][0]) ** 2 + (c[1] - cents[j][1]) ** 2
                                if bd is None or d < bd:
                                    bd = d
                                    bj = j
                            sums[bj][0] += c[0]
                            sums[bj][1] += c[1]
                            sums[bj][2] += 1
                        cents = [(sums[j][0] / sums[j][2], sums[j][1] / sums[j][2]) if sums[j][2] > 0 else cents[j] for j in range(k)]
                    for j in range(k):
                        fixed.append((claim[j], cents[j], b['n'] / float(k)))
                    continue
            dets.append((b['u'], b['v'], float(b['n'])))
        used = set()
        for fx in fixed:
            i = fx[0]
            if i in used:
                continue
            used.add(i)
            tr = tracks[i]
            du = fx[1][0] - tr['u']
            dv = fx[1][1] - tr['v']
            tr['vu'] = 0.5 * tr['vu'] + 0.5 * du
            tr['vv'] = 0.5 * tr['vv'] + 0.5 * dv
            tr['u'] = fx[1][0]
            tr['v'] = fx[1][1]
            tr['lost'] = 0
        pairs = []
        for i in range(len(tracks)):
            if i in used:
                continue
            tr = tracks[i]
            pu = tr['u'] + tr['vu']
            pv = tr['v'] + tr['vv']
            gate = 0.5 * stride * math.sqrt(tr['n']) + 4.0
            if tr['lost'] > 0:
                gate += 2.0 * min(tr['lost'], 30)
            for j in range(len(dets)):
                d = math.sqrt((dets[j][0] - pu) ** 2 + (dets[j][1] - pv) ** 2)
                ratio = dets[j][2] / max(1.0, tr['n'])
                if d <= gate and 0.3 < ratio < 3.0:
                    pairs.append((d + (gate if tr['lost'] > 0 else 0.0), i, j))
        pairs.sort()
        dused = set()
        for p in pairs:
            i = p[1]
            j = p[2]
            if i in used or j in dused:
                continue
            used.add(i)
            dused.add(j)
            tr = tracks[i]
            du = dets[j][0] - tr['u']
            dv = dets[j][1] - tr['v']
            if tr['lost'] > 0:
                du = 0.0
                dv = 0.0
            tr['vu'] = 0.5 * tr['vu'] + 0.5 * du
            tr['vv'] = 0.5 * tr['vv'] + 0.5 * dv
            tr['u'] = dets[j][0]
            tr['v'] = dets[j][1]
            tr['n'] = 0.7 * tr['n'] + 0.3 * dets[j][2]
            tr['lost'] = 0
        for i in range(len(tracks)):
            if i in used:
                continue
            tr = tracks[i]
            tr['lost'] += 1
            tr['vu'] *= 0.8
            tr['vv'] *= 0.8
            tr['u'] += tr['vu']
            tr['v'] += tr['vv']
        # new objects entering the view become tracks (lost tracks may re-acquire them)
        for j in range(len(dets)):
            if j in dused:
                continue
            bi = -1
            bd = None
            for i in range(len(tracks)):
                tr = tracks[i]
                if tr['lost'] == 0:
                    continue
                d = math.sqrt((dets[j][0] - tr['u']) ** 2 + (dets[j][1] - tr['v']) ** 2)
                lim = stride * math.sqrt(tr['n']) + 3.0 * min(tr['lost'], 40)
                ratio = dets[j][2] / max(1.0, tr['n'])
                if d <= lim and 0.3 < ratio < 3.0 and (bd is None or d < bd):
                    bd = d
                    bi = i
            if bi >= 0:
                tr = tracks[bi]
                tr['u'] = dets[j][0]
                tr['v'] = dets[j][1]
                tr['vu'] = 0.0
                tr['vv'] = 0.0
                tr['lost'] = 0
                tr['n'] = dets[j][2]
            elif len(tracks) < 30:
                tracks.append({'u': dets[j][0], 'v': dets[j][1], 'vu': 0.0, 'vv': 0.0, 'lost': 0, 'n': dets[j][2]})
        if tracks[0]['lost'] > max_lost:
            max_lost = tracks[0]['lost']
        hist.append((t, round(tracks[0]['u'], 1), round(tracks[0]['v'], 1), tracks[0]['lost'], round(tracks[0]['n'])))
    return {'u': tracks[0]['u'], 'v': tracks[0]['v'], 'lost': tracks[0]['lost'], 'max_lost': max_lost, 'hist': hist,
            'n': tracks[0]['n'], 'tracks': tracks}


def fit_similarity(pa, pb):
    # least-squares similarity b = s R a + t from point pairs
    n = float(len(pa))
    ax = sum(p[0] for p in pa) / n
    ay = sum(p[1] for p in pa) / n
    bx = sum(p[0] for p in pb) / n
    by = sum(p[1] for p in pb) / n
    sxx = 0.0
    sxy = 0.0
    saa = 0.0
    for i in range(len(pa)):
        x = pa[i][0] - ax
        y = pa[i][1] - ay
        u = pb[i][0] - bx
        v = pb[i][1] - by
        sxx += x * u + y * v
        sxy += x * v - y * u
        saa += x * x + y * y
    if saa < 1e-9:
        return None
    a = sxx / saa
    b = sxy / saa
    return (a, b, bx - (a * ax - b * ay), by - (b * ax + a * ay))


def apply_sim(S, p):
    return (S[0] * p[0] - S[1] * p[1] + S[2], S[1] * p[0] + S[0] * p[1] + S[3])


def ransac_similarity(pa, pb, tol, smin, smax):
    # pa, pb: point sets without correspondences. Returns (S, inliers) or (None, 0).
    best = None
    na = len(pa)
    nb = len(pb)
    for i in range(na):
        for j in range(na):
            if i == j:
                continue
            da = math.sqrt((pa[i][0] - pa[j][0]) ** 2 + (pa[i][1] - pa[j][1]) ** 2)
            if da < 3.0:
                continue
            for k in range(nb):
                for l in range(nb):
                    if k == l:
                        continue
                    db = math.sqrt((pb[k][0] - pb[l][0]) ** 2 + (pb[k][1] - pb[l][1]) ** 2)
                    s = db / da
                    if s < smin or s > smax:
                        continue
                    S = fit_similarity([pa[i], pa[j]], [pb[k], pb[l]])
                    if S is None:
                        continue
                    if abs(math.atan2(S[1], S[0])) > 0.6:
                        continue
                    inl = []
                    for m in range(na):
                        q = apply_sim(S, pa[m])
                        bd = None
                        bm = -1
                        for r in range(nb):
                            d = (q[0] - pb[r][0]) ** 2 + (q[1] - pb[r][1]) ** 2
                            if bd is None or d < bd:
                                bd = d
                                bm = r
                        if bd is not None and bd <= tol * tol:
                            inl.append((m, bm))
                    if best is None or len(inl) > len(best[1]):
                        best = (S, inl)
    if best is None or len(best[1]) < 3:
        return None, 0
    S = fit_similarity([pa[m] for (m, r) in best[1]], [pb[r] for (m, r) in best[1]])
    return S, len(best[1])


def analyse_wrist_video(frames, scale, model):
    h = len(frames[0])
    w = len(frames[0][0])
    stride = 2
    is_obj = make_classifier(model, 35.0, 18.0)
    nf = len(frames)
    info = {'n_frames': nf}
    # parked period: the last long run of a still camera (the final frame may already be home).
    # Motion thresholds are relative to the image-noise floor of this video.
    mot = {}
    for t in range(1, nf):
        mot[t] = frame_motion(frames[t], frames[t - 1], scale, w, h)
    vals = sorted(mot[t] for t in mot)
    floor = vals[int(0.25 * (len(vals) - 1))]
    thr = floor + 1.2
    info['motion_floor'] = round(floor, 2)
    t_end = nf - 1
    while t_end > nf - 6 and mot[t_end] > floor + 4.0:
        t_end -= 1
    t_ws = t_end
    still = 0
    t = t_end
    while t > 1:
        if mot[t] > thr:
            still += 1
            if still >= 3:
                break
        else:
            still = 0
            t_ws = t
        t -= 1
    info['t_parked'] = t_ws
    info['t_last_parked'] = t_end
    held = find_held_phase(frames, scale, is_obj, stride, w, h, max(2, t_ws))
    if held is None:
        info['error'] = 'no held object seen by the wrist camera'
        return info
    t_rel = held[len(held) - 1][0]
    blob = held[len(held) - 1][1]
    info['held'] = (held[0][0], t_rel, round(blob['u'], 1), round(blob['v'], 1), blob['n'])
    cells, bl = wrist_blobs(frames[t_rel], scale, is_obj, stride, w, h, 3)
    init = [(blob['u'], blob['v'], blob['n'])]
    for b in bl:
        if abs(b['u'] - blob['u']) + abs(b['v'] - blob['v']) < 2.0:
            continue
        init.append((b['u'], b['v'], b['n']))
    res = wrist_track(frames, scale, t_rel + 1, t_end + 1, init, is_obj, stride, w, h)
    info['parked_uv'] = (round(res['u'], 1), round(res['v'], 1))
    info['parked_lost'] = res['lost']
    info['max_lost'] = res['max_lost']
    info['hist'] = res['hist']
    # objects at the last parked frame, for registration to the current (home) wrist view
    pts = []
    for tr in res['tracks']:
        if tr['lost'] == 0:
            pts.append((tr['u'], tr['v']))
    info['parked_objects'] = pts
    return info
# ==== WRIST TRACKER END ====

def note(key, value):
    report[key] = value
    print('[VR] ' + str(key) + ': ' + str(value))


# ---------------- generic structure exploration (no getattr in the sandbox) ----------------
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
        elif st[0] == '*':
            out += '[*]'
        else:
            out += '[' + str(st[1]) + ']'
    return out


def explore(x, steps, depth, out, allow_records):
    # Collect ('image', steps) and ('stream', steps, sub_steps) descriptors reachable from x.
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
                    # each record holds a list of images (e.g. one per camera): index into it
                    try:
                        m = len(apply_path(first, d[1]))
                    except Exception:
                        m = 0
                    for j in range(min(m, 4)):
                        out.append(('stream', steps, d[1] + [('i', j)]))
            if len(sub) > 0:
                return
        # tuple-like record: look at a few elements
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
    # bounded structural description (never str() a large container)
    if depth > 4:
        return '...'
    if is_image(x):
        try:
            return 'image ' + str(len(x)) + 'x' + str(len(x[0])) + 'x' + str(len(x[0][0]))
        except Exception:
            return 'image'
    if is_str(x):
        return 'str:' + x[:40]
    ks = try_keys(x)
    if ks is not None:
        out = {}
        for k in ks[:10]:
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
    # mean abs RGB difference on a sparse grid; images may differ in size (sampled proportionally)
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


def current_front_image():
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
        sc = name_score(path_str(d[1]))
        if best is None or sc > best[0]:
            best = (sc, d)
    if best is None:
        note('obs_images', 'none found')
        return None
    note('obs_front_path', path_str(best[1][1]))
    try:
        return apply_path(obs, best[1][1])
    except Exception:
        return None


def conditioning_front_frames(current):
    video = cam_robomme.get_conditioning_video()
    try:
        note('video_structure', describe(video, 0))
    except Exception:
        pass
    found = []
    explore(video, [], 0, found, True)
    streams = []
    for d in found:
        if d[0] == 'stream':
            streams.append(d)
    note('video_streams', [path_str(d[1]) + ('[*]' + path_str(d[2]) if len(d[2]) > 0 else '') for d in streams][:12])
    if len(streams) == 0:
        # maybe a single image list at top level that explore classified as 'image'
        return None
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
    if best is None:
        return None
    note('video_stream_used', {'path': best[2], 'n': len(best[1]), 'last_vs_current_diff': round(best[3], 2)})
    return best[1]




def wrist_name_score(text):
    t = text.lower()
    s = 0
    if 'wrist' in t or 'hand' in t or 'eye' in t:
        s += 10
    if 'front' in t:
        s -= 10
    if 'depth' in t or 'seg' in t or 'mask' in t:
        s -= 20
    if 'rgb' in t or 'color' in t or 'colour' in t:
        s += 1
    return s


def conditioning_streams(cur_front, cur_wrist):
    # front and wrist RGB streams of the conditioning video (None where not found)
    video = cam_robomme.get_conditioning_video()
    try:
        note('video_structure', describe(video, 0))
    except Exception:
        pass
    found = []
    explore(video, [], 0, found, True)
    streams = []
    for d in found:
        if d[0] == 'stream':
            streams.append(d)
    note('video_streams', [path_str(d[1]) + ('[*]' + path_str(d[2]) if len(d[2]) > 0 else '') for d in streams][:12])
    out = {'front': None, 'wrist': None}
    cands = []
    for d in streams:
        label = path_str(d[1]) + path_str(d[2])
        try:
            frames = stream_frames(video, d)
        except Exception:
            continue
        if len(frames) < 2:
            continue
        df = image_diff(frames[len(frames) - 1], cur_front) if cur_front is not None else -1.0
        dw = image_diff(frames[len(frames) - 1], cur_wrist) if cur_wrist is not None else -1.0
        cands.append((label, frames, df, dw))
    bestf = None
    for c in cands:
        sc = float(name_score(c[0]))
        if c[2] >= 0:
            sc -= c[2] / 10.0
        if bestf is None or sc > bestf[0]:
            bestf = (sc, c)
    if bestf is not None:
        out['front'] = bestf[1][1]
        note('video_front_stream', {'path': bestf[1][0], 'n': len(bestf[1][1]), 'last_vs_current_diff': round(bestf[1][2], 2)})
    bestw = None
    for c in cands:
        if bestf is not None and c[0] == bestf[1][0]:
            continue
        sc = float(wrist_name_score(c[0]))
        if c[3] >= 0:
            sc -= c[3] / 10.0
        if sc < -3.0:
            continue
        if bestw is None or sc > bestw[0]:
            bestw = (sc, c)
    if bestw is not None:
        out['wrist'] = bestw[1][1]
        note('video_wrist_stream', {'path': bestw[1][0], 'n': len(bestw[1][1]), 'last_vs_current_diff': round(bestw[1][3], 2)})
    return out


# ======================= perception helpers (runtime) =======================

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
        x0 = min(xs)
        x1 = max(xs)
        y0 = min(ys)
        y1 = max(ys)
        area = (x1 - x0) * (y1 - y0)
        if best is None or area < best[0]:
            mx = 0.5 * (x0 + x1)
            my = 0.5 * (y0 + y1)
            best = (area, mx * ca - my * sa, mx * sa + my * ca, x1 - x0, y1 - y0, ang)
    return (best[1], best[2], best[3], best[4], best[5])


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
            score = None
            try:
                score = float(c.score)
            except Exception:
                score = None
            out.append({'obj': c, 'score': score})
        return out
    try:
        masks = list(seg.masks)
    except Exception:
        return out
    scores = None
    try:
        scores = list(seg.scores)
    except Exception:
        scores = None
    for i in range(len(masks)):
        score = None
        if scores is not None and i < len(scores):
            try:
                score = float(scores[i])
            except Exception:
                score = None
        out.append({'obj': masks[i], 'score': score})
    return out


PROJ_ERR = {'last': ''}
WRIST_TABLE = {'z': None}
MODEL_REF = {'m': None}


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
    for f in forms:
        try:
            pc = mask_to_point_cloud(f, camera, target_frame=FRAME_INFO['base'])
            pts = cloud_points(pc)
            if len(pts) > 0:
                return pts
        except Exception as exc:
            PROJ_ERR['last'] = str(exc)[:160]
    return []


def cells_mask(cells, w, h, stride):
    # boolean HxW mask covering each stride cell fully
    mask = [[False] * w for y in range(h)]
    for c in cells:
        for dy in range(stride):
            yy = c[1] + dy
            if yy >= h:
                continue
            row = mask[yy]
            for dx in range(stride):
                xx = c[0] + dx
                if xx < w:
                    row[xx] = True
    return mask


def mask_points(cells, camera, w, h, stride):
    mask = cells_mask(cells, w, h, stride)
    pts = project_any(mask, camera, FRAME_INFO['base'])
    if len(pts) == 0:
        mask2 = [[1 if v else 0 for v in row] for row in mask]
        pts = project_any(mask2, camera, FRAME_INFO['base'])
    return pts


def object_geometry(pts, table_z):
    # top-face centre, top height, footprint, yaw of an object cloud (z up)
    if len(pts) < 6:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    bottom = quantile(zs, 0.03)
    if table_z is None:
        table_z = bottom
    hgt = top - table_z
    band = max(0.004, 0.25 * hgt)
    face = [p for p in pts if p[2] >= top - band]
    if len(face) < 4:
        face = [p for p in pts if p[2] >= quantile(zs, 0.5)]
    mxy = (quantile([p[0] for p in face], 0.5), quantile([p[1] for p in face], 0.5))
    face = [p for p in face if abs(p[0] - mxy[0]) < 0.04 and abs(p[1] - mxy[1]) < 0.04]
    if len(face) < 3:
        return None
    rect = min_area_rect([(p[0], p[1]) for p in face])
    allxy = [p for p in pts if abs(p[0] - mxy[0]) < 0.05 and abs(p[1] - mxy[1]) < 0.05]
    ex = quantile([p[0] for p in allxy], 0.97) - quantile([p[0] for p in allxy], 0.03)
    ey = quantile([p[1] for p in allxy], 0.97) - quantile([p[1] for p in allxy], 0.03)
    return {'cx': rect[0], 'cy': rect[1], 'top': top, 'bottom': bottom, 'table': table_z, 'height': hgt,
            'side_a': rect[2], 'side_b': rect[3], 'yaw': rect[4], 'ex': ex, 'ey': ey, 'n': len(pts), 'n_face': len(face)}


def geometry_plausible(geo):
    if geo is None:
        return False
    if geo['n'] < 6:
        return False
    if geo['height'] < 0.006 or geo['height'] > 0.09:
        return False
    if max(geo['ex'], geo['ey']) > 0.09:
        return False
    if max(geo['side_a'], geo['side_b']) > 0.08:
        return False
    return True


def table_height(img, model, camera, u, v, radius, w, h):
    # median height of bare-table pixels in a ring around (u, v)
    try:
        sc = pixel_scale(img)
        is_table = make_table_test(model)
        is_obj = make_classifier(model, 35.0, 18.0)
        cells = []
        r0 = 1.2 * radius
        r1 = 2.6 * radius
        for y in range(max(0, int(v - r1)), min(h, int(v + r1) + 1), 2):
            for x in range(max(0, int(u - r1)), min(w, int(u + r1) + 1), 2):
                d2 = (x - u) ** 2 + (y - v) ** 2
                if d2 < r0 * r0 or d2 > r1 * r1:
                    continue
                p = pix(img, sc, x, y)
                if is_table(p) and not is_obj(p):
                    cells.append((x, y))
        if len(cells) < 6:
            return None
        pts = mask_points(cells, camera, w, h, 2)
        if len(pts) < 6:
            return None
        return quantile([p[2] for p in pts], 0.5)
    except Exception as exc:
        note('table_height_error', str(exc)[:160])
        return None


def current_image(camera):
    try:
        obs = get_observation([camera])
    except Exception:
        try:
            obs = get_observation()
        except Exception as exc:
            note('obs_error_' + camera, str(exc)[:200])
            return None
    found = []
    explore(obs, [], 0, found, False)
    best = None
    for d in found:
        if d[0] != 'image':
            continue
        label = path_str(d[1]).lower()
        sc = 0
        if camera in label:
            sc += 10
        other = 'wrist' if camera == 'front' else 'front'
        if other in label:
            sc -= 10
        if 'depth' in label or 'seg' in label or 'mask' in label:
            sc -= 20
        if 'rgb' in label or 'color' in label or 'colour' in label or 'image' in label:
            sc += 1
        if best is None or sc > best[0]:
            best = (sc, d)
    if best is None:
        return None
    try:
        img = apply_path(obs, best[1][1])
        if is_image(img):
            return img
    except Exception:
        pass
    return None


def image_blobs(img, model, stride, unit):
    h = len(img)
    w = len(img[0])
    sc = pixel_scale(img)
    rows = image_rows(img, sc, stride)
    is_obj = make_classifier(model, 35.0, 18.0)
    cells = cells_in(rows, is_obj, stride, w, h)
    return blobs_of(cells, stride, max(2, int(0.25 * unit))), w, h


def localise_front_blob(img, model, u, v, obj_px, unit, excl):
    # object blob at/near (u, v) in the current front image, then SAM point prompt / own mask
    blobs, w, h = image_blobs(img, model, 2, unit)
    best = None
    for b in blobs:
        cells = [c for c in b['cells'] if c not in excl]
        if len(cells) < 2:
            continue
        mu = sum(c[0] for c in cells) / float(len(cells))
        mv = sum(c[1] for c in cells) / float(len(cells))
        d = math.sqrt((mu - u) ** 2 + (mv - v) ** 2)
        # a merged blob: keep the cells closest to the tracked point
        if len(cells) > 1.6 * unit:
            cells = [c for c in cells if (c[0] - u) ** 2 + (c[1] - v) ** 2 <= (0.6 * obj_px) ** 2]
            if len(cells) < 2:
                continue
            mu = sum(c[0] for c in cells) / float(len(cells))
            mv = sum(c[1] for c in cells) / float(len(cells))
            d = math.sqrt((mu - u) ** 2 + (mv - v) ** 2)
        if d <= 1.3 * obj_px and (best is None or d < best[0]):
            best = (d, mu, mv, cells)
    if best is None:
        return None, 'no object blob near the tracked pixel'
    mu = best[1]
    mv = best[2]
    tz = table_height(img, model, 'front', mu, mv, 0.6 * obj_px, w, h)
    tries = []
    try:
        seg = segment_points('front', [[int(round(mu)), int(round(mv))]])
        pts = project_any(seg, 'front', FRAME_INFO['base'])
        geo = object_geometry(pts, tz)
        tries.append(('sam', None if geo is None else round(geo['height'], 3)))
        if geometry_plausible(geo):
            geo['uv'] = (mu, mv)
            geo['how'] = 'front_sam'
            return geo, tries
    except Exception as exc:
        tries.append(('sam_error', str(exc)[:120]))
    try:
        pts = mask_points(best[3], 'front', w, h, 2)
        geo = object_geometry(pts, tz)
        tries.append(('own', None if geo is None else round(geo['height'], 3)))
        if geometry_plausible(geo):
            geo['uv'] = (mu, mv)
            geo['how'] = 'front_own_mask'
            return geo, tries
    except Exception as exc:
        tries.append(('own_error', str(exc)[:120]))
    return None, tries


def wrist_objects(model, unit_hint):
    # 3D positions of every object-coloured blob seen by the wrist camera now
    img = current_image('wrist')
    if img is None:
        return [], 'no wrist image'
    blobs, w, h = image_blobs(img, model, 2, 1)
    if len(blobs) == 0:
        return [], 'no wrist blobs'
    sizes = sorted(b['n'] for b in blobs)
    big = sizes[len(sizes) // 2]
    # table height under the wrist view: all bare-table pixels on a sparse grid
    sc = pixel_scale(img)
    is_table = make_table_test(model)
    is_obj = make_classifier(model, 35.0, 18.0)
    tcells = []
    for y in range(4, h - 4, 8):
        for x in range(4, w - 4, 8):
            p = pix(img, sc, x, y)
            if is_table(p) and not is_obj(p):
                tcells.append((x, y))
    tz = None
    if len(tcells) >= 6:
        tpts = mask_points(tcells, 'wrist', w, h, 1)
        if len(tpts) >= 6:
            tz = quantile([p[2] for p in tpts], 0.5)
    WRIST_TABLE['z'] = tz
    out = []
    for b in blobs:
        if b['n'] < 0.3 * big:
            continue
        pts = []
        try:
            seg = segment_points('wrist', [[int(round(b['u'])), int(round(b['v']))]])
            pts = project_any(seg, 'wrist', FRAME_INFO['base'])
        except Exception:
            pts = []
        geo = object_geometry(pts, tz) if len(pts) >= 6 else None
        if not geometry_plausible(geo):
            pts = mask_points(b['cells'], 'wrist', w, h, 2)
            geo = object_geometry(pts, tz) if len(pts) >= 6 else None
        if geometry_plausible(geo):
            geo['uv'] = (b['u'], b['v'])
            out.append(geo)
        if len(out) >= 14:
            break
    return out, 'ok'


def pixel_world(camera, u, v, w, h):
    # world point seen at one pixel (depth back-projection through the public API)
    cells = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x = int(round(u)) + dx
            y = int(round(v)) + dy
            if 0 <= x < w and 0 <= y < h:
                cells.append((x, y))
    pts = mask_points(cells, camera, w, h, 1)
    if len(pts) == 0:
        return None
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5), quantile([p[2] for p in pts], 0.5))


def solve_lin(A, b):
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = c
        for r in range(c, n):
            if abs(M[r][c]) > abs(M[piv][c]):
                piv = r
        if abs(M[piv][c]) < 1e-12:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit_projection(pairs):
    # DLT with P[2][3] = 1: pairs of ((u, v), (x, y, z)); 11 unknowns, least squares
    rows = []
    rhs = []
    for (uv, X) in pairs:
        u = uv[0]
        v = uv[1]
        x = X[0]
        y = X[1]
        z = X[2]
        rows.append([x, y, z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u * z])
        rhs.append(u)
        rows.append([0.0, 0.0, 0.0, 0.0, x, y, z, 1.0, -v * x, -v * y, -v * z])
        rhs.append(v)
    if len(rows) < 11:
        return None
    AtA = [[sum(rows[k][i] * rows[k][j] for k in range(len(rows))) for j in range(11)] for i in range(11)]
    Atb = [sum(rows[k][i] * rhs[k] for k in range(len(rows))) for i in range(11)]
    sol = solve_lin(AtA, Atb)
    if sol is None:
        return None
    return [sol[0:4], sol[4:8], sol[8:11] + [1.0]]


def project_pt(P, X):
    a = P[0][0] * X[0] + P[0][1] * X[1] + P[0][2] * X[2] + P[0][3]
    b = P[1][0] * X[0] + P[1][1] * X[1] + P[1][2] * X[2] + P[1][3]
    c = P[2][0] * X[0] + P[2][1] * X[1] + P[2][2] * X[2] + P[2][3]
    if abs(c) < 1e-9:
        return None
    return (a / c, b / c)


def backproject_plane(P, u, v, z):
    # pixel (u, v) -> world point on the horizontal plane at height z
    A = [[P[0][0] - u * P[2][0], P[0][1] - u * P[2][1]], [P[1][0] - v * P[2][0], P[1][1] - v * P[2][1]]]
    b = [-(P[0][2] - u * P[2][2]) * z - (P[0][3] - u * P[2][3]), -(P[1][2] - v * P[2][2]) * z - (P[1][3] - v * P[2][3])]
    sol = solve_lin(A, b)
    if sol is None:
        return None
    return (sol[0], sol[1], z)


def calibrate_front(w, h):
    pairs = []
    for fy in (0.35, 0.5, 0.65, 0.8, 0.95):
        for fx in (0.1, 0.3, 0.5, 0.7, 0.9):
            u = fx * (w - 1)
            v = fy * (h - 1)
            X = pixel_world('front', u, v, w, h)
            if X is not None:
                pairs.append(((u, v), X))
    if len(pairs) < 8:
        return None, len(pairs)
    P = None
    err = 0.0
    for rnd in range(3):
        P = fit_projection(pairs)
        if P is None:
            return None, len(pairs)
        errs = []
        for (uv, X) in pairs:
            q = project_pt(P, X)
            if q is None:
                errs.append(999.0)
            else:
                errs.append(abs(q[0] - uv[0]) + abs(q[1] - uv[1]))
        err = max(errs)
        if err <= 3.0:
            break
        keep = [pairs[i] for i in range(len(pairs)) if errs[i] <= max(3.0, 0.5 * err)]
        if len(keep) < 8:
            break
        pairs = keep
    note('front_calib_max_err_px', round(err, 2))
    if err > 6.0:
        return None, len(pairs)
    return P, len(pairs)


# ---------------- small math ----------------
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


def quat_yaw_of_x_axis(q):
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    return math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))


def yaw_quat(theta):
    return (math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0))


def wrap_quarter(angle):
    q = math.pi / 2.0
    while angle > q / 2.0:
        angle -= q
    while angle <= -q / 2.0:
        angle += q
    return angle


def parse_repetitions(text):
    t = ' ' + text.lower().replace(',', ' ').replace('.', ' ') + ' '
    table = [(' once ', 1), (' one time ', 1), (' twice ', 2), (' two times ', 2), (' 2 times ', 2),
             (' thrice ', 3), (' three times ', 3), (' 3 times ', 3), (' four times ', 4), (' 4 times ', 4),
             (' five times ', 5), (' 5 times ', 5)]
    for pat, n in table:
        if pat in t:
            return n
    return 1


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


def go(pos, quat, label, tol=0.01, max_steps=150, strategy=None):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])),
                  (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), FRAME_INFO['base'])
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
    if not ok and n == 0:
        err = result_err(res)
        if 'max_steps' in err and max_steps < 400:
            return go(pos, quat, label + '-retry', tol, max_steps * 2, strategy)
    return ok


def grip(close, label):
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


def ee_position():
    try:
        p = get_robot_state().end_effector_poses['primary'].position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


def button_summary(pts):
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


def button_valid(s, table_z, obj_xy):
    if s is None:
        return False
    if s['ex'] > 0.07 or s['ey'] > 0.07:
        return False
    if s['top'] < table_z + 0.012 or s['top'] > table_z + 0.07:
        return False
    if obj_xy is not None and abs(s['cx'] - obj_xy[0]) < 0.02 and abs(s['cy'] - obj_xy[1]) < 0.02:
        return False
    return True


def mask_obj_fraction(maskobj, img, is_obj):
    # fraction of a mask's pixels that look like the (coloured) objects; None if unreadable
    try:
        m = maskobj
        try:
            m = maskobj.mask
        except Exception:
            m = maskobj
        h = len(img)
        w = len(img[0])
        if len(m) != h:
            return None
        sc = pixel_scale(img)
        tot = 0
        hit = 0
        for y in range(0, h, 2):
            row = m[y]
            try:
                row = row.tolist()
            except Exception:
                pass
            for x in range(0, w, 2):
                if row[x]:
                    tot += 1
                    if is_obj(pix(img, sc, x, y)):
                        hit += 1
        if tot == 0:
            return None
        return hit / float(tot)
    except Exception:
        return None


def locate_button(camera, table_z, obj_xy):
    img = None
    is_obj = None
    try:
        if MODEL_REF['m'] is not None:
            img = current_image(camera)
            is_obj = make_classifier(MODEL_REF['m'], 35.0, 18.0)
    except Exception:
        img = None
    for prompt in ['button', 'white button', 'push button', 'round button']:
        try:
            seg = segment_text(camera, prompt)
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
            s = button_summary(project_any(cand['obj'], camera, FRAME_INFO['base']))
            if not button_valid(s, table_z, obj_xy):
                continue
            if img is not None and is_obj is not None:
                fr = mask_obj_fraction(cand['obj'], img, is_obj)
                if fr is not None and fr > 0.6:
                    continue
            if best is None or score > best[0]:
                best = (score, s)
        if best is None and len(cands) == 0:
            s = button_summary(project_any(seg, camera, FRAME_INFO['base']))
            if button_valid(s, table_z, obj_xy):
                best = (0.0, s)
        if best is not None:
            note('button_prompt', camera + ':' + prompt)
            return best[1]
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
    note('controller', str(cam_robomme.get_controller_metadata())[:800])
except Exception as exc:
    note('controller_error', str(exc)[:200])
try:
    note('task_meta', str(cam_robomme.get_task_metadata())[:600])
except Exception as exc:
    note('task_meta_error', str(exc)[:200])

state0 = get_robot_state()
FRAME_INFO['base'] = state0.base_frame
home_pose = state0.end_effector_poses['primary']
q_home = tuple(float(c) for c in home_pose.quaternion_wxyz)
p_home = tuple(float(c) for c in home_pose.position)
note('home_pose', {'p': [round(c, 3) for c in p_home], 'q': [round(c, 3) for c in q_home], 'frame': str(FRAME_INFO['base'])})

# ---- 1. conditioning video: which object was picked, and where is it now ----
current = current_image('front')
current_w = current_image('wrist')
streams = {'front': None, 'wrist': None}
try:
    streams = conditioning_streams(current, current_w)
except Exception as exc:
    note('video_error', str(exc)[:300])
frames = streams['front']
wframes = streams['wrist']
video_scale = 1.0
info = None
if frames is not None and len(frames) > 1:
    video_scale = pixel_scale(frames[0])
    try:
        info = analyse_front_video(frames, video_scale)
    except Exception as exc:
        note('analyse_error', str(exc)[:300])
        info = None
model = None
if info is not None:
    model = info.get('colour_model')
    brief = {}
    for k in info:
        if k in ('hist', 'colour_model', 'others'):
            continue
        if k == 'pick_rejected':
            brief[k] = len(info[k])
            continue
        brief[k] = info[k]
    note('video_info', brief)
    try:
        hh = info.get('hist', [])
        note('track_samples', [hh[i] for i in range(0, len(hh), max(1, len(hh) // 25))])
    except Exception:
        pass
if model is None and current is not None:
    try:
        sc0 = pixel_scale(current)
        model = learn_colour_model(image_rows(current, sc0, 1), len(current[0]), len(current))
        note('colour_model_from_current', model)
    except Exception as exc:
        note('colour_model_error', str(exc)[:200])

# wrist view of the same video: independent of front-view occluders
winfo = None
if wframes is not None and len(wframes) > 20 and model is not None:
    try:
        winfo = analyse_wrist_video(wframes, pixel_scale(wframes[0]), model)
        note('wrist_video_info', {k: winfo[k] for k in winfo if k not in ('hist', 'parked_objects')})
        hh = winfo.get('hist', [])
        note('wrist_track_samples', [hh[i] for i in range(0, len(hh), max(1, len(hh) // 20))])
    except Exception as exc:
        note('wrist_analyse_error', str(exc)[:300])
        winfo = None

target_uv = None
obj_px = 10.0
unit = 25
excl_now = set()
if info is not None:
    obj_px = info.get('pick_obj_px', obj_px)
    unit = info.get('pick_unit', unit)
    if 'final_uv' in info:
        target_uv = info['final_uv']
        if current is not None and frames is not None:
            try:
                sx = float(len(current[0])) / float(len(frames[0][0]))
                sy = float(len(current)) / float(len(frames[0]))
                if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
                    target_uv = (target_uv[0] * sx, target_uv[1] * sy)
                    obj_px = obj_px * sx
                    note('uv_rescaled', target_uv)
            except Exception:
                pass

# ---- 2. localise the target in 3D ----
front_w = 256
front_h = 256
if current is not None:
    front_w = len(current[0])
    front_h = len(current)


def wrist_target_geometry():
    # wrist-video answer -> current (home) wrist image -> 3D
    if winfo is None or 'parked_uv' not in winfo or winfo.get('parked_lost', 99) != 0 or current_w is None:
        return None, 'no confident wrist track'
    sc = pixel_scale(current_w)
    ww = len(current_w[0])
    wh = len(current_w)
    is_obj = make_classifier(model, 35.0, 18.0)
    cells, bl = wrist_blobs(current_w, sc, is_obj, 1, ww, wh, 3)
    home = [(b['u'], b['v']) for b in bl]
    pa = winfo.get('parked_objects', [])
    if len(pa) < 3 or len(home) < 3:
        return None, 'too few objects to register parked and home wrist views'
    S, ninl = ransac_similarity(pa, home, 0.02 * ww, 0.15, 1.2)
    if S is None:
        return None, 'wrist registration failed'
    q = apply_sim(S, winfo['parked_uv'])
    best = None
    for b in bl:
        d = math.sqrt((b['u'] - q[0]) ** 2 + (b['v'] - q[1]) ** 2)
        if best is None or d < best[0]:
            best = (d, b)
    note('wrist_registration', {'S': [round(c, 3) for c in S], 'inliers': ninl, 'n_parked': len(pa), 'n_home': len(home), 'mapped': (round(q[0], 1), round(q[1], 1)), 'blob_dist': None if best is None else round(best[0], 1)})
    if best is None or best[0] > 0.03 * ww:
        return None, 'no wrist blob at the mapped pixel'
    b = best[1]
    tz = None
    try:
        objs, msg = [], ''
        tcells = []
        is_table = make_table_test(model)
        for y in range(4, wh - 4, 8):
            for x in range(4, ww - 4, 8):
                p = pix(current_w, sc, x, y)
                if is_table(p) and not is_obj(p):
                    tcells.append((x, y))
        if len(tcells) >= 6:
            tpts = mask_points(tcells, 'wrist', ww, wh, 1)
            if len(tpts) >= 6:
                tz = quantile([p[2] for p in tpts], 0.5)
    except Exception:
        tz = None
    WRIST_TABLE['z'] = tz
    geo = None
    try:
        seg = segment_points('wrist', [[int(round(b['u'])), int(round(b['v']))]])
        geo = object_geometry(project_any(seg, 'wrist', FRAME_INFO['base']), tz)
    except Exception:
        geo = None
    if not geometry_plausible(geo):
        geo = object_geometry(mask_points(b['cells'], 'wrist', ww, wh, 1), tz)
    if not geometry_plausible(geo):
        return None, 'wrist geometry implausible'
    geo['how'] = 'wrist_video'
    geo['uv'] = (b['u'], b['v'])
    return geo, 'ok'


cube = None
how = 'none'
loc_tries = None
front_geo = None
front_ok = info is not None and 'final_uv' in info and info.get('final_lost', 99) == 0
if target_uv is not None and current is not None and model is not None and front_ok:
    try:
        front_geo, loc_tries = localise_front_blob(current, model, target_uv[0], target_uv[1], obj_px, unit, excl_now)
        note('front_localise_tries', loc_tries)
    except Exception as exc:
        note('front_localise_error', str(exc)[:300])
wrist_geo = None
if model is not None:
    try:
        wrist_geo, wmsg = wrist_target_geometry()
        note('wrist_target', wmsg if wrist_geo is None else [round(wrist_geo['cx'], 4), round(wrist_geo['cy'], 4), round(wrist_geo['top'], 4)])
    except Exception as exc:
        note('wrist_target_error', str(exc)[:300])
if front_geo is not None and wrist_geo is not None:
    dd = math.sqrt((front_geo['cx'] - wrist_geo['cx']) ** 2 + (front_geo['cy'] - wrist_geo['cy']) ** 2)
    note('front_wrist_disagreement_m', round(dd, 4))
    if dd <= 0.03:
        cube = front_geo
        how = front_geo['how'] + '+wrist_agrees'
    else:
        # trust the track that was interrupted less
        fl = info.get('max_lost', 0)
        wl = winfo.get('max_lost', 0)
        if wl < fl:
            cube = wrist_geo
            how = 'wrist_video(front_disagrees)'
        else:
            cube = front_geo
            how = front_geo['how'] + '(wrist_disagrees)'
elif front_geo is not None:
    cube = front_geo
    how = front_geo['how']
elif wrist_geo is not None:
    cube = wrist_geo
    how = 'wrist_video'
W_OBJS = {'list': None}
if cube is None and model is not None:
    # neither view tracked the target to the end: map the front estimate to the table and take
    # the nearest object the wrist camera sees from home
    try:
        objs, msg = wrist_objects(model, unit)
        W_OBJS['list'] = objs
        note('wrist_objects', [(round(o['cx'], 3), round(o['cy'], 3), round(o['top'], 3)) for o in objs])
        guess = None
        if target_uv is not None:
            P, npair = calibrate_front(front_w, front_h)
            note('front_calib_pairs', npair)
            if P is not None and len(objs) > 0:
                tzw = WRIST_TABLE['z']
                if tzw is None:
                    tzw = quantile([o['table'] for o in objs], 0.5)
                zmid = tzw + 0.5 * (quantile([o['top'] for o in objs], 0.5) - tzw)
                guess = backproject_plane(P, target_uv[0], target_uv[1], zmid)
                note('target_world_guess', guess)
        if len(objs) > 0:
            best = None
            for o in objs:
                if guess is not None:
                    d = math.sqrt((o['cx'] - guess[0]) ** 2 + (o['cy'] - guess[1]) ** 2)
                else:
                    d = 0.0
                if best is None or d < best[0]:
                    best = (d, o)
            if best is not None and (guess is None or best[0] < 0.08):
                cube = best[1]
                how = 'wrist_nearest' if guess is not None else 'wrist_any'
    except Exception as exc:
        note('wrist_localise_error', str(exc)[:300])
if cube is None and target_uv is not None and current is not None and model is not None:
    try:
        cube, loc_tries = localise_front_blob(current, model, target_uv[0], target_uv[1], 2.0 * obj_px, unit, excl_now)
        if cube is not None:
            how = 'front_loose'
    except Exception as exc:
        note('front_loose_error', str(exc)[:200])
note('target_method', how)
if cube is not None:
    note('target_cube', {k: round(cube[k], 4) for k in ['cx', 'cy', 'top', 'table', 'height', 'side_a', 'side_b', 'yaw', 'ex', 'ey']})

# ---- 3. button (arm still at home, view clear) ----
MODEL_REF['m'] = model
table_z = 0.0
if cube is not None:
    table_z = cube['table']
button = None
try:
    button = locate_button('front', table_z, None if cube is None else (cube['cx'], cube['cy']))
    if button is None:
        button = locate_button('wrist', table_z, None if cube is None else (cube['cx'], cube['cy']))
except Exception as exc:
    note('button_error', str(exc)[:300])
if button is not None:
    note('button', {k: round(button[k], 4) for k in ['cx', 'cy', 'top', 'ex', 'ey']})


# ---- 4. pick up / put down the target `reps` times ----
def grasp_plan(geo):
    hgt = max(0.008, geo['top'] - geo['table'])
    gz = geo['table'] + max(0.5 * hgt, hgt - 0.02)
    gz = min(gz, geo['top'] - 0.004)
    gz = max(gz, geo['table'] + 0.008)
    psi0 = quat_yaw_of_x_axis(q_home)
    dyaw = wrap_quarter(geo['yaw'] - psi0)
    return {'x': geo['cx'], 'y': geo['cy'], 'z': gz, 'dyaw': dyaw, 'q': quat_mul(yaw_quat(dyaw), q_home), 'h': hgt}


def alt_quat(dy):
    alt = dy + math.pi / 2.0 if dy <= 0 else dy - math.pi / 2.0
    return quat_mul(yaw_quat(alt), q_home)


def relocalise_near(xy, top_ref, radius):
    # after a put-down: the wrist camera looks down at the scene; nearest object to xy
    objs, msg = wrist_objects(model, unit)
    best = None
    for o in objs:
        if abs(o['top'] - top_ref) > 0.03:
            continue
        d = math.sqrt((o['cx'] - xy[0]) ** 2 + (o['cy'] - xy[1]) ** 2)
        if d <= radius and (best is None or d < best[0]):
            best = (d, o)
    if best is None:
        return None
    return best[1]


cycles_done = 0
if cube is None:
    note('fatal', 'target could not be localised')
else:
    plan = grasp_plan(cube)
    note('plan', {'grasp': [round(plan['x'], 4), round(plan['y'], 4), round(plan['z'], 4)], 'dyaw_deg': round(math.degrees(plan['dyaw']), 1), 'h': round(plan['h'], 4)})
    hover_dz = 0.07
    lift_dz = 0.06
    grip(False, 'open-initial')
    g_open = gripper_opening()
    note('gripper_open_reading', g_open)
    if not go((plan['x'], plan['y'], plan['z'] + hover_dz), plan['q'], 'hover', tol=0.01, max_steps=200):
        qa = alt_quat(plan['dyaw'])
        if go((plan['x'], plan['y'], plan['z'] + hover_dz), qa, 'hover-altyaw', tol=0.01, max_steps=200):
            plan['q'] = qa
    for k in range(reps):
        if not go((plan['x'], plan['y'], plan['z']), plan['q'], 'descend-' + str(k), tol=0.008, max_steps=100):
            qa = alt_quat(plan['dyaw'])
            if go((plan['x'], plan['y'], plan['z']), qa, 'descend-altyaw-' + str(k), tol=0.008, max_steps=100):
                plan['q'] = qa
        grip(True, 'close-' + str(k))
        go((plan['x'], plan['y'], plan['z'] + lift_dz), plan['q'], 'lift-' + str(k), tol=0.01, max_steps=80)
        width = gripper_opening()
        ratio = None
        if width is not None and g_open is not None and g_open > 1e-6:
            ratio = width / g_open
        note('grip_after_lift_' + str(k), [width, ratio])
        # an exactly-zero reading is a commanded value, not a measured width: no evidence of a miss
        if ratio is not None and width != 0.0 and ratio < 0.06 and STEPS['total'] < 330:
            # closed on nothing: look again from above and retry this cycle once
            grip(False, 'open-after-miss-' + str(k))
            go((plan['x'], plan['y'], plan['z'] + 0.12), plan['q'], 'look-' + str(k), tol=0.015, max_steps=80)
            o = None
            try:
                o = relocalise_near((plan['x'], plan['y']), cube['top'], 0.06)
            except Exception as exc:
                note('relocalise_error', str(exc)[:200])
            if o is not None:
                o['table'] = cube['table']
                plan = grasp_plan(o)
                note('replan_after_miss', [round(plan['x'], 4), round(plan['y'], 4), round(plan['z'], 4)])
            go((plan['x'], plan['y'], plan['z'] + 0.03), plan['q'], 'reapproach-' + str(k), tol=0.01, max_steps=100)
            go((plan['x'], plan['y'], plan['z']), plan['q'], 'redescend-' + str(k), tol=0.008, max_steps=60)
            grip(True, 'reclose-' + str(k))
            go((plan['x'], plan['y'], plan['z'] + lift_dz), plan['q'], 'relift-' + str(k), tol=0.01, max_steps=80)
        # put it down where it came from
        go((plan['x'], plan['y'], plan['z'] + 0.004), plan['q'], 'putdown-' + str(k), tol=0.008, max_steps=80)
        grip(False, 'open-' + str(k))
        cycles_done += 1
        if k < reps - 1:
            go((plan['x'], plan['y'], plan['z'] + 0.10), plan['q'], 'retreat-' + str(k), tol=0.015, max_steps=80)
            # the release can nudge the object: find it again before the next pick
            o = None
            try:
                o = relocalise_near((plan['x'], plan['y']), cube['top'], 0.05)
            except Exception as exc:
                note('relocalise_error', str(exc)[:200])
            if o is not None:
                o['table'] = cube['table']
                newp = grasp_plan(o)
                note('relocalised_' + str(k), [round(newp['x'], 4), round(newp['y'], 4), round(newp['z'], 4), round(math.degrees(newp['dyaw']), 1)])
                plan = newp
            go((plan['x'], plan['y'], plan['z'] + 0.03), plan['q'], 'reapproach-' + str(k + 1), tol=0.01, max_steps=100)
        else:
            go((plan['x'], plan['y'], plan['z'] + 0.06), plan['q'], 'retreat-' + str(k), tol=0.015, max_steps=60)
note('cycles_done', cycles_done)

# ---- 5. press the button ----
if button is not None:
    bx = button['cx']
    by = button['cy']
    btop = button['top']
    ep = ee_position()
    hz = btop + 0.06
    if ep is not None:
        hz = max(hz, min(ep[2], btop + 0.10))
    grip(True, 'close-for-press')
    go((bx, by, hz), q_home, 'button-hover', tol=0.012, max_steps=200)
    go((bx, by, btop + 0.01), q_home, 'button-approach', tol=0.01, max_steps=60)
    go((bx, by, btop - 0.012), q_home, 'button-press', tol=0.008, max_steps=40)
    go((bx, by, btop + 0.05), q_home, 'button-release', tol=0.02, max_steps=60)
else:
    note('button_missing', True)

note('steps_total', STEPS['total'])
result = report

