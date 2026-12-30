import math

# ---- pure-Python video tracking helpers (sandbox-safe) ----
# Foreground = pixels standing above the table (depth + camera calibration), optionally
# restricted to saturated colours (excludes the gray arm) and outside exclusion boxes (button).


def to_list(row):
    try:
        return row.tolist()
    except Exception:
        return [row[i] for i in range(len(row))]


def sat_of(p):
    r = float(p[0])
    g = float(p[1])
    b = float(p[2])
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx <= 0:
        return 0.0
    return (mx - mn) / mx


def hue_of(p):
    r = float(p[0])
    g = float(p[1])
    b = float(p[2])
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    if d <= 0:
        return -1.0
    if mx == r:
        return 60.0 * (((g - b) / d) % 6.0)
    if mx == g:
        return 60.0 * ((b - r) / d + 2.0)
    return 60.0 * ((r - g) / d + 4.0)


def hue_dist(a, b):
    d = abs(a - b) % 360.0
    if d > 180.0:
        d = 360.0 - d
    return d


def hue_mode(hues):
    bins = [0] * 36
    for h in hues:
        if h >= 0:
            bins[int(h / 10.0) % 36] += 1
    best = 0
    bs = -1
    for i in range(36):
        sm = bins[(i - 1) % 36] + bins[i] + bins[(i + 1) % 36]
        if sm > bs:
            bs = sm
            best = i
    # refine: circular mean of hues within 20 deg of the bin centre
    c = best * 10.0 + 5.0
    sx = 0.0
    sy = 0.0
    for h in hues:
        if h >= 0 and hue_dist(h, c) <= 20.0:
            sx += math.cos(math.radians(h))
            sy += math.sin(math.radians(h))
    if sx == 0.0 and sy == 0.0:
        return c
    return math.degrees(math.atan2(sy, sx)) % 360.0


def quat_to_rot(q):
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def make_calib(cam_pose_pos, cam_pose_quat, K, conv):
    R = quat_to_rot(cam_pose_quat)
    # conv: 1 = OpenCV (x right, y down, z forward); -1 = OpenGL (x right, y up, z backward)
    return {'R': R, 't': (float(cam_pose_pos[0]), float(cam_pose_pos[1]), float(cam_pose_pos[2])),
            'fx': float(K[0][0]), 'fy': float(K[1][1]), 'cx': float(K[0][2]), 'cy': float(K[1][2]),
            'sy': 1.0 if conv == 1 else -1.0, 'sz': 1.0 if conv == 1 else -1.0, 'zc': {}}


def zcoef_row(calib, y, w):
    c = calib['zc'].get(y)
    if c is not None:
        return c
    R = calib['R']
    b = R[2][1] * calib['sy'] * (y - calib['cy']) / calib['fy'] + R[2][2] * calib['sz']
    a = R[2][0] / calib['fx']
    cx = calib['cx']
    c = [a * (x - cx) + b for x in range(w)]
    calib['zc'][y] = c
    return c


def world_xyz(calib, x, y, d):
    R = calib['R']
    X = (x - calib['cx']) / calib['fx']
    Y = calib['sy'] * (y - calib['cy']) / calib['fy']
    Z = calib['sz']
    t = calib['t']
    return (t[0] + d * (R[0][0] * X + R[0][1] * Y + R[0][2] * Z),
            t[1] + d * (R[1][0] * X + R[1][1] * Y + R[1][2] * Z),
            t[2] + d * (R[2][0] * X + R[2][1] * Y + R[2][2] * Z))


def depth_val(v):
    try:
        return float(v)
    except Exception:
        return float(v[0])


def make_view(rgb, depth, scale, calib):
    return {'rgb': rgb, 'depth': depth, 'scale': scale, 'calib': calib, 'h': len(rgb), 'w': len(rgb[0]),
            'rows': {}, 'drows': {}}


def view_rgb_row(view, y):
    r = view['rows'].get(y)
    if r is None:
        r = to_list(view['rgb'][y])
        if view['scale'] != 1.0:
            sc = view['scale']
            r = [[float(c) * sc for c in px] for px in r]
        view['rows'][y] = r
    return r


def view_h_row(view, y):
    r = view['drows'].get(y)
    if r is None:
        dr = to_list(view['depth'][y])
        if len(dr) > 0:
            try:
                float(dr[0])
            except Exception:
                dr = [float(v[0]) for v in dr]
        zc = zcoef_row(view['calib'], y, view['w'])
        tz = view['calib']['t'][2] - view['calib'].get('table_z', 0.0)
        r = [(tz + d * c) if d > 0 else -1.0 for d, c in zip(dr, zc)]
        view['drows'][y] = r
    return r


def make_fg(params):
    hmin = params['hmin']
    hmax = params['hmax']
    smin = params['smin']
    boxes = params['boxes']
    hues = params.get('hues', [])
    htol = params.get('htol', 35.0)

    def fg(view, x, y):
        hr = view_h_row(view, y)
        hv = hr[x]
        if hv < hmin or hv > hmax:
            return False
        for b in boxes:
            if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                return False
        if smin > 0 or len(hues) > 0:
            p = view_rgb_row(view, y)[x]
            if smin > 0 and sat_of(p) < smin:
                return False
            if len(hues) > 0:
                hh = hue_of(p)
                okh = False
                for hc in hues:
                    if hh >= 0 and hue_dist(hh, hc) <= htol:
                        okh = True
                        break
                if not okh:
                    return False
        return True
    return fg


def fg_cells_full(view, fg):
    cells = set()
    for y in range(view['h']):
        for x in range(view['w']):
            if fg(view, x, y):
                cells.add((x, y))
    return cells


def comps_of(cells):
    seen = set()
    out = []
    for key in list(cells):
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        comp = []
        while len(stack) > 0:
            cur = stack.pop()
            comp.append(cur)
            for nb in ((cur[0] + 1, cur[1]), (cur[0] - 1, cur[1]), (cur[0], cur[1] + 1), (cur[0], cur[1] - 1)):
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        out.append(comp)
    return out


def mean_xy(pts):
    n = float(len(pts))
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


def farthest(pts, cents):
    best = None
    bd = -1.0
    for p in pts:
        d = min((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 for c in cents)
        if d > bd:
            bd = d
            best = p
    return best


def kmeans_split(pts, k, iters):
    c0 = mean_xy(pts)
    cents = []
    far = farthest(pts, [c0])
    cents.append((float(far[0]), float(far[1])))
    while len(cents) < k:
        far = farthest(pts, cents)
        cents.append((float(far[0]), float(far[1])))
    groups = []
    for it in range(iters):
        groups = [[] for c in cents]
        for p in pts:
            bi = 0
            bd = 1e18
            for i in range(len(cents)):
                d = (p[0] - cents[i][0]) ** 2 + (p[1] - cents[i][1]) ** 2
                if d < bd:
                    bd = d
                    bi = i
            groups[bi].append(p)
        cents = [mean_xy(g) if len(g) > 0 else cents[i] for i, g in enumerate(groups)]
    return cents, [len(g) for g in groups]


def init_objects(view, fg, min_px, keep=None):
    cells = fg_cells_full(view, fg)
    comps = [c for c in comps_of(cells) if len(c) >= min_px]
    if keep is not None:
        comps = [c for c in comps if keep(c)]
    if len(comps) == 0:
        return [], 0.0, comps
    sizes = sorted(len(c) for c in comps)
    # unit = size of a single object: lower-middle quantile is robust to merged pairs
    unit = float(sizes[(len(sizes) - 1) // 3]) if len(sizes) >= 3 else float(sizes[0])
    objs = []
    for c in comps:
        if len(c) < 0.2 * unit:
            continue
        k = int(math.floor(len(c) / unit + 0.35))
        if k < 1:
            k = 1
        if k == 1:
            m = mean_xy(c)
            objs.append({'x': m[0], 'y': m[1], 'area': float(len(c))})
        else:
            cents, ns = kmeans_split(c, k, 6)
            for i in range(k):
                objs.append({'x': cents[i][0], 'y': cents[i][1], 'area': float(ns[i])})
    return objs, unit, comps


def track_views(views, fg, objs, unit, log, every):
    n = len(objs)
    n_init = n
    births = []
    r_unit = math.sqrt(unit / math.pi)
    tr = []
    for o in objs:
        tr.append({'x': o['x'], 'y': o['y'], 'vx': 0.0, 'vy': 0.0, 'area': o['area'], 'lost': o.get('lost', 0), 'lost_total': 0})
    hist = []
    for t in range(len(views)):
        view = views[t]
        h = view['h']
        w = view['w']
        preds = []
        for k in range(n):
            T = tr[k]
            sp = math.sqrt(T['vx'] ** 2 + T['vy'] ** 2)
            preds.append((T['x'] + T['vx'], T['y'] + T['vy'], 1.7 * r_unit + 1.5 * sp + 3.0 + min(T['lost'], 10) * 1.0))
        pix = {}
        for k in range(n):
            px, py, rad = preds[k]
            for y in range(max(0, int(py - rad)), min(h, int(py + rad) + 1)):
                dy = (y - py) * (y - py)
                for x in range(max(0, int(px - rad)), min(w, int(px + rad) + 1)):
                    if (x, y) in pix:
                        continue
                    if (x - px) * (x - px) + dy > rad * rad:
                        continue
                    if fg(view, x, y):
                        pix[(x, y)] = 1
        plist = list(pix.keys())
        cents = [(p[0], p[1]) for p in preds]
        counts = [0] * n
        for it in range(3):
            sx = [0.0] * n
            sy = [0.0] * n
            counts = [0] * n
            for p in plist:
                bi = -1
                bd = 1e18
                for k in range(n):
                    d = (p[0] - cents[k][0]) ** 2 + (p[1] - cents[k][1]) ** 2
                    if d < bd and d <= preds[k][2] * preds[k][2]:
                        bd = d
                        bi = k
                if bi >= 0:
                    sx[bi] += p[0]
                    sy[bi] += p[1]
                    counts[bi] += 1
            newc = []
            for k in range(n):
                if counts[k] >= 3:
                    newc.append((sx[k] / counts[k], sy[k] / counts[k]))
                else:
                    newc.append(cents[k])
            cents = newc
        # lost tracks (e.g. behind an occluder) re-acquire from fg pixels no live track claims
        lostk = [k for k in range(n) if counts[k] < max(3, 0.12 * unit) and tr[k]['lost'] >= 2]
        if len(lostk) > 0:
            claimed = set()
            for p in plist:
                for k in range(n):
                    if k in lostk:
                        continue
                    if (p[0] - cents[k][0]) ** 2 + (p[1] - cents[k][1]) ** 2 <= (1.3 * preds[k][2]) ** 2:
                        claimed.add(p)
                        break
            for k in lostk:
                T = tr[k]
                big = min(8.0 * r_unit, 2.0 * r_unit + 1.5 * T['lost'])
                free = []
                for y in range(max(0, int(T['y'] - big)), min(h, int(T['y'] + big) + 1)):
                    for x in range(max(0, int(T['x'] - big)), min(w, int(T['x'] + big) + 1)):
                        if (x - T['x']) ** 2 + (y - T['y']) ** 2 > big * big:
                            continue
                        if (x, y) in claimed:
                            continue
                        near_live = False
                        for j in range(n):
                            if j in lostk:
                                continue
                            if (x - cents[j][0]) ** 2 + (y - cents[j][1]) ** 2 <= (1.3 * preds[j][2]) ** 2:
                                near_live = True
                                break
                        if near_live:
                            continue
                        if fg(view, x, y):
                            free.append((x, y))
                if len(free) >= max(4, 0.3 * unit):
                    comps = comps_of(set(free))
                    bestc = None
                    for c in comps:
                        if len(c) < max(4, 0.3 * unit):
                            continue
                        m = mean_xy(c)
                        dd = (m[0] - T['x']) ** 2 + (m[1] - T['y']) ** 2
                        if bestc is None or dd < bestc[0]:
                            bestc = (dd, m, len(c))
                    if bestc is not None:
                        cents[k] = bestc[1]
                        counts[k] = bestc[2]
                        T['vx'] = 0.0
                        T['vy'] = 0.0
                        T['x'] = bestc[1][0] - 0.0
                        T['y'] = bestc[1][1] - 0.0
                        T['reacq'] = T.get('reacq', 0) + 1
        for k in range(n):
            T = tr[k]
            if counts[k] >= max(3, 0.12 * unit):
                dx = cents[k][0] - T['x']
                dy = cents[k][1] - T['y']
                T['vx'] = 0.5 * T['vx'] + 0.5 * dx
                T['vy'] = 0.5 * T['vy'] + 0.5 * dy
                T['x'] = cents[k][0]
                T['y'] = cents[k][1]
                T['area'] = float(counts[k])
                T['lost'] = 0
            else:
                T['x'] = T['x'] + 0.5 * T['vx']
                T['y'] = T['y'] + 0.5 * T['vy']
                T['vx'] *= 0.5
                T['vy'] *= 0.5
                T['lost'] += 1
                T['lost_total'] += 1
        # births: an object-sized fg blob far from every track (an object that was hidden at the start)
        if t % 2 == 0:
            xs0 = min(T['x'] for T in tr) - 6.0 * r_unit
            xs1 = max(T['x'] for T in tr) + 6.0 * r_unit
            ys0 = min(T['y'] for T in tr) - 6.0 * r_unit
            ys1 = max(T['y'] for T in tr) + 6.0 * r_unit
            freec = set()
            for y in range(max(0, int(ys0)), min(h, int(ys1) + 1)):
                for x in range(max(0, int(xs0)), min(w, int(xs1) + 1)):
                    near = False
                    for T in tr:
                        if (x - T['x']) ** 2 + (y - T['y']) ** 2 <= (2.2 * r_unit + 2.0) ** 2:
                            near = True
                            break
                    if near:
                        continue
                    if fg(view, x, y):
                        freec.add((x, y))
            if len(freec) >= 0.5 * unit:
                for c in comps_of(freec):
                    if len(c) < 0.5 * unit:
                        continue
                    m = mean_xy(c)
                    far = True
                    for T in tr:
                        if (m[0] - T['x']) ** 2 + (m[1] - T['y']) ** 2 < (2.5 * r_unit) ** 2:
                            far = False
                            break
                    if far:
                        tr.append({'x': m[0], 'y': m[1], 'vx': 0.0, 'vy': 0.0, 'area': float(len(c)), 'lost': 0, 'lost_total': 0, 'born': t})
                        births.append((t, round(m[0]), round(m[1])))
                        n += 1
        hist.append([(T['x'], T['y'], T['area'], T['lost']) for T in tr[:n_init]])
        # free per-frame caches
        view['rows'] = {}
        view['drows'] = {}
        if log is not None and every > 0 and t % every == 0:
            log(str(t) + ' ' + ' '.join('%d:(%.0f,%.0f,%d)' % (k, tr[k]['x'], tr[k]['y'], tr[k]['area']) for k in range(n)))
    return {'tracks': tr, 'hist': hist, 'unit': unit, 'n': n_init, 'n_all': n, 'births': births, 'init': objs}


def pick_identity(res):
    # The picked object: the one that moves (lifted) while the others are still at rest.
    hist = res['hist']
    n = res['n']
    r_unit = math.sqrt(res['unit'] / math.pi)
    x0 = [o['x'] for o in res['init']]
    y0 = [o['y'] for o in res['init']]
    t_shuffle = len(hist)
    best = [0.0] * n
    lost = [0] * n
    for t in range(len(hist)):
        moved = 0
        for k in range(n):
            d = math.sqrt((hist[t][k][0] - x0[k]) ** 2 + (hist[t][k][1] - y0[k]) ** 2)
            if d > 0.6 * r_unit:
                moved += 1
        if moved >= 3:
            t_shuffle = t
            break
        for k in range(n):
            d = math.sqrt((hist[t][k][0] - x0[k]) ** 2 + (hist[t][k][1] - y0[k]) ** 2)
            if d > best[k]:
                best[k] = d
            if hist[t][k][3] > 0:
                lost[k] += 1
    top = 0
    for k in range(n):
        if best[k] > best[top]:
            top = k
    if best[top] < 1.0 * r_unit:
        # nobody visibly displaced: fall back to the one hidden longest (lifted out of view)
        for k in range(n):
            if lost[k] > lost[top]:
                top = k
    return top, t_shuffle, best, lost
def world_to_pixel(calib, X, Y, Z):
    R = calib['R']
    t = calib['t']
    dx = X - t[0]
    dy = Y - t[1]
    dz = Z - t[2]
    pcx = R[0][0] * dx + R[1][0] * dy + R[2][0] * dz
    pcy = R[0][1] * dx + R[1][1] * dy + R[2][1] * dz
    pcz = R[0][2] * dx + R[1][2] * dy + R[2][2] * dz
    d = pcz / calib['sz']
    if d <= 1e-4:
        return None
    u = calib['cx'] + calib['fx'] * pcx / d
    v = calib['cy'] + calib['fy'] * (pcy / d) / calib['sy']
    return (u, v, d)


# ==== MAIN ====
# VideoRepick (RoboMME-Plus): identical objects, varying colours/lighting, shuffled after the
# demonstrated pick.
# 1. foreground = pixels standing above the table (depth + calibration), saturated, not the button;
# 2. track every object through the conditioning video (k-means multi-target tracker);
#    the picked one is the object that moved while the rest were still at rest;
# 3. its final pixel -> own mask -> point cloud -> top-down grasp (neighbour-aware yaw);
# 4. pick up / put down N times; 5. press the button (ends the episode).

report = {'version': 'v09'}
STEPS = {'total': 0}


def note(key, value):
    report[key] = value
    print('[VR] ' + str(key) + ': ' + str(value))


def quantile(values, fraction):
    ordered = sorted(float(x) for x in values)
    if len(ordered) == 0:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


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
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    return math.atan2(r11, r01)


def wrap_half(a):
    while a > math.pi / 2.0:
        a -= math.pi
    while a <= -math.pi / 2.0:
        a += math.pi
    return a


def parse_repetitions(text):
    t = ' ' + text.lower().replace(',', ' ').replace('.', ' ') + ' '
    table = [(' once ', 1), (' one time ', 1), (' twice ', 2), (' two times ', 2), (' 2 times ', 2),
             (' thrice ', 3), (' three times ', 3), (' 3 times ', 3), (' four times ', 4), (' 4 times ', 4),
             (' five times ', 5), (' 5 times ', 5)]
    for pat, n in table:
        if pat in t:
            return n
    return 1


def cloud_points(pc):
    try:
        pts = pc.points
        n = len(pts)
    except Exception:
        return []
    out = []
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


def seg_list(seg):
    out = []
    try:
        lst = list(seg.segmentations)
    except Exception:
        lst = None
    if lst is None:
        try:
            lst = list(seg.masks)
        except Exception:
            lst = []
    for c in lst:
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


ERRS = {}


def project(mask_like, frame):
    forms = [mask_like]
    try:
        forms.append(mask_like.mask)
    except Exception:
        pass
    for f in forms:
        try:
            pc = mask_to_point_cloud(f, 'front', target_frame=frame)
            pts = cloud_points(pc)
            if len(pts) > 0:
                return pts
        except Exception as exc:
            ERRS['project'] = str(exc)[:200]
    return []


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


def go(pos, quat, frame, label, tol=0.04, max_steps=150, strategy=None):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), frame)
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
    if not ok and n == 0 and 'max_steps' in result_err(res):
        return go(pos, quat, frame, label + '-retry', tol, max_steps * 2, strategy)
    return ok


GSTATE = {'cmd': 1.0}
MODE = {'name': None, 'tried': False, 'emb': None, 'form': 0}


def make_action(name, q, g):
    cmd = ArmCommand(name, [float(c) for c in q], float(g))
    if MODE['form'] == 1:
        return RobotAction({'primary': cmd}, embodiment=MODE['emb'])
    if MODE['form'] == 2:
        return RobotAction({'primary': cmd})
    return RobotAction({'primary': cmd}, MODE['emb'])


def current_joints():
    st = get_robot_state()
    return [float(c) for c in st.joint_positions['primary']]


def servo(q, ticks, tol):
    try:
        res = move_to_joints([float(c) for c in q], tolerance=tol, max_steps=ticks)
    except Exception as exc:
        print('[VR] move_to_joints raised ' + str(exc)[:200])
        return False, 0, str(exc)[:120]
    n = result_steps(res)
    STEPS['total'] += n
    err = result_err(res)
    alive = not ('TERMINATED' in err or 'TRUNCATED' in err or 'ended' in err)
    return alive, n, err


def discover_mode():
    if MODE['tried']:
        return MODE['name'] is not None
    MODE['tried'] = True
    alive, n, err = servo(current_joints(), 2, 0.05)
    note('servo_probe', {'alive': alive, 'ticks': n, 'err': err[:120]})
    if alive and n <= 2:
        MODE['name'] = 'move_to_joints'
        return True
    return False


def tcp_error(pos):
    try:
        p = get_robot_state().end_effector_poses['primary'].position
        return math.sqrt(sum((float(p[i]) - pos[i]) ** 2 for i in range(3)))
    except Exception:
        return -1.0


def move(pos, quat, frame, label, settle=4, max_ticks=80):
    # plan (IK + joint interpolation) and stream the waypoints one tick each; the adapter's own
    # executor waits up to 120 ticks for a joint convergence the TCP-tracking controller never reaches
    if not discover_mode():
        return go(pos, quat, frame, label, tol=0.04, max_steps=60)
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), frame)
    plan = None
    ok = False
    wps = []
    try:
        plan = plan_motion(target)
        ok = bool(plan.ok)
        if ok:
            wps = plan.trajectory.joint_positions
    except Exception as exc:
        print('[VR] plan ' + label + ' raised ' + str(exc)[:200])
        ok = False
    if not ok or len(wps) < 1:
        print('[VR] plan ' + label + ' failed: ' + (result_err(plan) if plan is not None else 'exception'))
        return go(pos, quat, frame, label + '-mtp', tol=0.04, max_steps=60)
    n = len(wps)
    stride = 2
    if n > 2 * max_ticks:
        stride = int(math.ceil(n / float(max_ticks)))
    alive = True
    sent = 0
    i = stride
    while i < n - 1 and alive:
        alive, k, e = servo(wps[i], stride, 0.05)
        sent += k
        i += stride
        if k > stride + 1:
            # max_steps not honoured: stop streaming, use the planner-executor from here on
            note('servo_disabled', {'label': label, 'ticks': k, 'asked': stride})
            MODE['name'] = None
            return go(pos, quat, frame, label + '-mtp', tol=0.04, max_steps=60)
    last = wps[n - 1]
    if alive:
        alive, k, e = servo(last, settle + 2, 0.02)
        sent += k
    err = tcp_error(pos)
    print('[VR] move ' + label + ' waypoints=' + str(n) + ' ticks=' + str(sent) + ' tcp_err=' + str(round(err, 4)) + ' total=' + str(STEPS['total']))
    if alive and err > 0.01:
        alive, k, e = servo(last, 8, 0.01)
        err2 = tcp_error(pos)
        print('[VR]   extra settle ' + label + ' tcp_err=' + str(round(err2, 4)) + ' total=' + str(STEPS['total']))
        if alive and err2 > 0.015:
            return go(pos, quat, frame, label + '-mtp', tol=0.04, max_steps=60)
    return alive


def grip(close, label):
    GSTATE['cmd'] = 0.0 if close else 1.0
    try:
        res = close_gripper() if close else open_gripper()
    except Exception as exc:
        print('[VR] gripper ' + label + ' raised ' + str(exc)[:200])
        return False
    n = result_steps(res)
    STEPS['total'] += n
    print('[VR] gripper ' + label + ' ok=' + str(result_ok(res)) + ' steps=' + str(n) + ' total=' + str(STEPS['total']))
    return result_ok(res)


def grip_to(pos, label):
    if pos >= 0.999:
        return grip(False, label)
    GSTATE['cmd'] = pos
    try:
        res = set_gripper(pos)
    except Exception as exc:
        print('[VR] set_gripper ' + label + ' raised ' + str(exc)[:200])
        return grip(False, label + '-fullopen')
    n = result_steps(res)
    STEPS['total'] += n
    ok = result_ok(res)
    print('[VR] set_gripper(' + str(round(pos, 3)) + ') ' + label + ' ok=' + str(ok) + ' steps=' + str(n) + ' total=' + str(STEPS['total']))
    if not ok:
        return grip(False, label + '-fullopen')
    return ok


def gripper_opening():
    try:
        st = get_robot_state()
        g = st.gripper_positions['primary']
    except Exception:
        return None
    try:
        return float(g)
    except Exception:
        pass
    try:
        vals = [float(c) for c in g]
        return sum(vals) / len(vals)
    except Exception:
        return None


def img_scale(img):
    mx = 0.0
    try:
        h = len(img)
        w = len(img[0])
        for k in range(1, 9):
            row = img[(h * k) // 10]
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


def front_cam(obs):
    try:
        return obs.cameras['front']
    except Exception:
        return None


def cam_depth(cam):
    for k in range(3):
        try:
            if k == 0:
                d = cam.depth
            elif k == 1:
                d = cam.depth_m
            else:
                d = cam['depth']
            if d is not None:
                return d
        except Exception:
            pass
    return None


def object_geometry(pts):
    if len(pts) < 8:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    bottom = quantile(zs, 0.03)
    hgt = top - bottom
    body = [p for p in pts if p[2] > bottom + 0.25 * hgt]
    if len(body) < 5:
        body = pts
    mx = quantile([p[0] for p in body], 0.5)
    my = quantile([p[1] for p in body], 0.5)
    body = [p for p in body if abs(p[0] - mx) < 0.06 and abs(p[1] - my) < 0.06]
    if len(body) < 5:
        return None
    xs = [p[0] for p in body]
    ys = [p[1] for p in body]
    cx = 0.5 * (quantile(xs, 0.03) + quantile(xs, 0.97))
    cy = 0.5 * (quantile(ys, 0.03) + quantile(ys, 0.97))
    ex = quantile(xs, 0.97) - quantile(xs, 0.03)
    ey = quantile(ys, 0.97) - quantile(ys, 0.03)
    return {'cx': cx, 'cy': cy, 'top': top, 'bottom': bottom, 'height': hgt, 'ex': ex, 'ey': ey, 'n': len(pts), 'body': body}


def choose_closing(geo, neigh, half_open):
    # closing direction phi: avoid neighbour points in the finger sweep, then maximise contact
    pts = [p for p in geo['body'] if p[2] > geo['top'] - 0.5 * geo['height']]
    if len(pts) < 5:
        pts = geo['body']
    cands = []
    for k in range(12):
        phi = k * math.pi / 12.0
        d0 = math.cos(phi)
        d1 = math.sin(phi)
        nl = 0
        nr = 0
        amax = 0.0
        for p in pts:
            rx = p[0] - geo['cx']
            ry = p[1] - geo['cy']
            a = rx * d0 + ry * d1
            t = -rx * d1 + ry * d0
            if abs(a) > amax:
                amax = abs(a)
            if abs(t) > 0.009:
                continue
            if a > 0.004:
                nr += 1
            elif a < -0.004:
                nl += 1
        coll = 0
        for p in neigh:
            rx = p[0] - geo['cx']
            ry = p[1] - geo['cy']
            a = abs(rx * d0 + ry * d1)
            t = abs(-rx * d1 + ry * d0)
            if t < 0.016 and a < half_open + 0.014 and a > amax + 0.002:
                coll += 1
        cands.append((coll, min(nl, nr), phi, nl, nr))
    mc = min(c[0] for c in cands)
    ok = [c for c in cands if c[0] <= mc + 2]
    best = ok[0]
    for c in ok:
        if c[1] > best[1]:
            best = c
    return best, [(c[0], c[1]) for c in cands]


# ======================= main =======================
lang = ''
try:
    lang = str(get_task_context().language)
except Exception as exc:
    note('context_error', str(exc)[:200])
note('language', lang)
reps = parse_repetitions(lang)
note('repetitions', reps)

state0 = get_robot_state()
base_frame = state0.base_frame
home_pose = state0.end_effector_poses['primary']
q_home = tuple(float(c) for c in home_pose.quaternion_wxyz)
p_home = tuple(float(c) for c in home_pose.position)
note('home_pose', {'p': [round(c, 3) for c in p_home], 'q': [round(c, 3) for c in q_home], 'frame': str(base_frame)})

obs0 = get_observation()
cam0 = front_cam(obs0)
current = cam0.rgb
cur_depth = cam_depth(cam0)
cur_scale = img_scale(current)
H = len(current)
W = len(current[0])
note('front_meta', {'h': H, 'w': W, 'depth': cur_depth is not None, 'frame': str(cam0.frame)})

# ---- calibration: camera pose in the base frame; projection convention chosen from the table plane ----
cpose = cam0.camera_pose
cpos = [float(c) for c in cpose.position]
cquat = [float(c) for c in cpose.quaternion_wxyz]
Kmat = [[float(c) for c in r] for r in cam0.intrinsics]
calib = None
# reference: the public projection of one table pixel
ref_pt = None
try:
    ty = (3 * H) // 4
    tx = W // 2
    tmask = [[False] * W for y in range(H)]
    tmask[ty][tx] = True
    rp = cloud_points(mask_to_point_cloud(tmask, 'front', target_frame=base_frame))
    if len(rp) > 0:
        ref_pt = (tx, ty, rp[0])
except Exception as exc:
    note('ref_projection_error', str(exc)[:200])
best_conv = None
for conv in (1, -1):
    cb = make_calib(cpos, cquat, Kmat, conv)
    zs = []
    for k in range(4, 20):
        y = (H * k) // 20
        dr = to_list(cur_depth[y])
        for j in range(1, 20):
            x = (W * j) // 20
            d = depth_val(dr[x])
            if d > 0 and d == d:
                zs.append(world_xyz(cb, x, y, d)[2])
    if len(zs) < 10:
        continue
    med = quantile(zs, 0.5)
    err = 0.0
    if ref_pt is not None:
        d = depth_val(to_list(cur_depth[ref_pt[1]])[ref_pt[0]])
        p = world_xyz(cb, ref_pt[0], ref_pt[1], d)
        err = math.sqrt(sum((p[i] - ref_pt[2][i]) ** 2 for i in range(3)))
    else:
        # the camera looks down at the table: the table must lie below it
        err = 0.0 if med < cpos[2] else 1.0
    note('conv_' + str(conv), {'median_z': round(med, 4), 'ref_err': round(err, 4)})
    if best_conv is None or err < best_conv[0]:
        best_conv = (err, conv, med)
if best_conv is not None:
    calib = make_calib(cpos, cquat, Kmat, best_conv[1])
    calib['table_z'] = best_conv[2]
    note('calib', {'conv': best_conv[1], 'table_z': round(best_conv[2], 4), 'ref': None if ref_pt is None else [round(c, 4) for c in ref_pt[2]]})

table_z_c = 0.0 if best_conv is None else best_conv[2]

# ---- button (arm at home, view clear) ----


def box_mean_sat(img, scale, box):
    tot = 0.0
    n = 0
    x0 = box[0] + 0.25 * (box[2] - box[0])
    x1 = box[2] - 0.25 * (box[2] - box[0])
    y0 = box[1] + 0.25 * (box[3] - box[1])
    y1 = box[3] - 0.25 * (box[3] - box[1])
    for y in range(max(0, int(y0)), min(len(img), int(y1) + 1)):
        rw = to_list(img[y])
        for x in range(max(0, int(x0)), min(len(img[0]), int(x1) + 1)):
            p = rw[x]
            tot += sat_of([float(c) * scale for c in p])
            n += 1
    return tot / float(max(1, n))


def locate_button():
    found = []
    for prompt in ['button', 'white button', 'push button']:
        try:
            seg = segment_text('front', prompt)
        except Exception as exc:
            note('button_seg_error', str(exc)[:200])
            continue
        cands = seg_list(seg)
        for idx in range(min(len(cands), 6)):
            c = cands[idx]
            box = c['box']
            if box is None:
                continue
            bw = box[2] - box[0]
            bh = box[3] - box[1]
            if bw > 0.3 * W or bh > 0.3 * H:
                continue
            sat = box_mean_sat(current, cur_scale, box)
            pts = project(c['obj'], base_frame)
            if len(pts) < 5:
                continue
            zs = [p[2] for p in pts]
            top = quantile(zs, 0.9)
            s = {'cx': quantile([p[0] for p in pts], 0.5), 'cy': quantile([p[1] for p in pts], 0.5), 'top': top,
                 'ex': quantile([p[0] for p in pts], 0.95) - quantile([p[0] for p in pts], 0.05),
                 'ey': quantile([p[1] for p in pts], 0.95) - quantile([p[1] for p in pts], 0.05),
                 'sat': sat, 'prompt': prompt, 'score': c['score'], 'box': [round(v) for v in box]}
            found.append(s)
            if sat < 0.3 and s['ex'] < 0.12 and s['ey'] < 0.12 and top < 0.15:
                return s, found
    return None, found


button = None
try:
    button, bfound = locate_button()
    note('button_candidates', [{k: (round(v, 3) if k in ('cx', 'cy', 'top', 'ex', 'ey', 'sat') else v) for k, v in f.items()} for f in bfound])
except Exception as exc:
    note('button_error', str(exc)[:300])
if button is not None:
    note('button', {k: (round(button[k], 4) if k != 'box' else button[k]) for k in ['cx', 'cy', 'top', 'ex', 'ey', 'box']})

# ---- foreground model ----
boxes = []
if button is not None:
    b = button['box']
    boxes.append((b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2))
FGP = {'hmin': 0.008, 'hmax': 0.25, 'smin': 0.0, 'boxes': boxes}

# ---- video ----
video = cam_robomme.get_conditioning_video()
vcams = []
for i in range(len(video)):
    c = front_cam(video[i])
    if c is not None:
        vcams.append(c)
note('video_frames', len(vcams))
# ---- video: robot state gives the demonstrated pick and place ----
NV = len(video)
gser = []
pser = []
for i in range(NV):
    g = None
    p = None
    try:
        rs = video[i].robot_state
        p = tuple(float(c) for c in rs.end_effector_poses['primary'].position)
        gg = rs.gripper_positions['primary']
        try:
            g = float(gg)
        except Exception:
            g = sum(float(c) for c in gg) / len(gg)
    except Exception:
        pass
    gser.append(g)
    pser.append(p)
DEMO = {}
okser = len([g for g in gser if g is not None]) > 0.8 * NV and len([p for p in pser if p is not None]) > 0.8 * NV
if okser:
    gv = [g for g in gser if g is not None]
    gmax = max(gv)
    gmin = min(gv)
    t_g = -1
    for i in range(NV):
        if gser[i] is not None and gser[i] < gmax - 0.3 * (gmax - gmin) and gmax - gmin > 0.1:
            t_g = i
            break
    t_r = -1
    if t_g >= 0:
        gl = gser[t_g]
        for i in range(t_g + 1, NV):
            if gser[i] is not None and gser[i] < gl:
                gl = gser[i]
            if gser[i] is not None and gser[i] > gl + 0.5 * (gmax - gl) and i > t_g + 3:
                t_r = i
                break
    t_h = -1
    if t_r >= 0:
        for i in range(t_r + 1, NV - 6):
            if pser[i] is None or pser[i + 6] is None:
                continue
            mv = math.sqrt(sum((pser[i + 6][c] - pser[i][c]) ** 2 for c in range(3)))
            if mv < 0.002 and pser[i][2] > pser[t_r][2] + 0.08:
                t_h = i
                break
    DEMO = {'t_grasp': t_g, 't_release': t_r, 't_home': t_h, 'g_range': [round(gmin, 3), round(gmax, 3)]}
    if t_g >= 0:
        DEMO['p_grasp'] = [round(c, 4) for c in pser[t_g]]
    if t_r >= 0:
        DEMO['p_release'] = [round(c, 4) for c in pser[t_r]]
    if t_h >= 0:
        DEMO['p_home'] = [round(c, 4) for c in pser[t_h]]
note('demo', DEMO)
# compact gripper/TCP trace for diagnosis
try:
    note('demo_trace', [(i, None if gser[i] is None else round(gser[i], 2), None if pser[i] is None else [round(c, 3) for c in pser[i]]) for i in range(0, NV, 40)])
except Exception:
    pass

target_uv = None
others_uv = []
r_unit = 6.0
unit = 0.0
fg = None
if calib is not None and len(vcams) > 1 and cam_depth(vcams[0]) is not None:
    T0 = 0
    if DEMO.get('t_home', -1) >= 0 and len(vcams) == NV:
        T0 = DEMO['t_home']
    note('track_start_frame', T0)
    vscale = img_scale(vcams[T0].rgb)
    v0 = make_view(vcams[T0].rgb, cam_depth(vcams[T0]), vscale, calib)
    fg_h = make_fg(FGP)
    cells0 = fg_cells_full(v0, fg_h)
    # Object model from frame 0: components standing on the table. The objects are the majority;
    # anything much taller than the typical component (the arm) is not an object.
    stats = []
    for comp in comps_of(cells0):
        if len(comp) < 12:
            continue
        hq = quantile([view_h_row(v0, c[1])[c[0]] for c in comp], 0.9)
        cs = quantile([sat_of(view_rgb_row(v0, c[1])[c[0]]) for c in comp], 0.5)
        ch = hue_mode([hue_of(view_rgb_row(v0, c[1])[c[0]]) for c in comp])
        stats.append({'n': len(comp), 'h90': hq, 'sat': cs, 'hue': ch})
    hmed = quantile([st['h90'] for st in stats], 0.5) if len(stats) > 0 else 0.05
    HCAP = {'h': 1.6 * hmed + 0.01}
    good = [st for st in stats if st['h90'] <= HCAP['h']]
    msat = quantile([st['sat'] for st in good], 0.5) if len(good) > 0 else 0.0
    if msat >= 0.3:
        FGP['smin'] = 0.45 * msat
        hl = []
        for st in good:
            if st['sat'] < FGP['smin']:
                continue
            dup = False
            for hc in hl:
                if hue_dist(hc, st['hue']) < 20.0:
                    dup = True
            if not dup:
                hl.append(st['hue'])
        FGP['hues'] = hl
    note('components0', [(st['n'], round(st['h90'], 3), round(st['sat'], 2), round(st['hue'])) for st in stats])
    note('fg_model', {'cells0': len(cells0), 'h90_median': round(hmed, 4), 'height_cap': round(HCAP['h'], 4),
                      'median_sat': round(msat, 3), 'smin': round(FGP['smin'], 3), 'hues': [round(h) for h in FGP.get('hues', [])]})
    fg = make_fg(FGP)
    v0 = make_view(vcams[T0].rgb, cam_depth(vcams[T0]), vscale, calib)

    def keep_comp(comp):
        return quantile([view_h_row(v0, c[1])[c[0]] for c in comp], 0.9) <= HCAP['h']
    objs, unit, comps = init_objects(v0, fg, 12, keep_comp)
    note('init', {'n': len(objs), 'unit_px': unit, 'comp_sizes': sorted(len(c) for c in comps),
                  'objs': [(round(o['x']), round(o['y']), int(o['area'])) for o in objs]})
    if len(objs) > 0:
        SUB = 2
        idx = list(range(T0 + 1, len(vcams), SUB))
        if idx[len(idx) - 1] != len(vcams) - 1:
            idx.append(len(vcams) - 1)
        views = [make_view(vcams[i].rgb, cam_depth(vcams[i]), vscale, calib) for i in idx]
        PRE = {'k': -1}
        if T0 > 0:
            # the demonstrated object is where the gripper released it
            rp = DEMO['p_release']
            pr = world_to_pixel(calib, rp[0], rp[1], table_z_c + 0.5 * HCAP['h'] / 1.6)
            note('release_pixel', None if pr is None else (round(pr[0], 1), round(pr[1], 1)))
            if pr is not None:
                bd = None
                for k in range(len(objs)):
                    dd = math.sqrt((objs[k]['x'] - pr[0]) ** 2 + (objs[k]['y'] - pr[1]) ** 2)
                    if bd is None or dd < bd[0]:
                        bd = (dd, k)
                ru = math.sqrt(unit / math.pi)
                note('release_match', {'k': -1 if bd is None else bd[1], 'px_dist': None if bd is None else round(bd[0], 1), 'r_unit': round(ru, 1)})
                if bd is not None and bd[0] < 3.0 * ru:
                    PRE['k'] = bd[1]
                elif pr[0] >= 0 and pr[1] >= 0 and pr[0] < W and pr[1] < H:
                    # placed out of sight (occluded): a hidden track that acquires the object when it emerges
                    objs.append({'x': pr[0], 'y': pr[1], 'area': unit, 'lost': 3})
                    PRE['k'] = len(objs) - 1
                    note('hidden_target_track', (round(pr[0], 1), round(pr[1], 1)))
        res = track_views(views, fg, objs, unit, None, 0)
        r_unit = math.sqrt(unit / math.pi)
        pk, t_shuffle, best, lostc = pick_identity(res)
        if PRE['k'] >= 0:
            pk = PRE['k']
        note('tracking', {'picked': pk, 't_shuffle_frame': idx[min(t_shuffle, len(idx) - 1)],
                          'pick_disp': [round(b, 1) for b in best], 'lost_pre_shuffle': lostc})
        note('births', res.get('births', []))
        note('final_tracks', [(round(t['x'], 1), round(t['y'], 1), int(t['area']), t['lost'], t['lost_total']) for t in res['tracks']])
        T = res['tracks'][pk]
        target_uv = (T['x'], T['y'])
        others_uv = [(res['tracks'][k]['x'], res['tracks'][k]['y']) for k in range(len(res['tracks'])) if k != pk]
        note('target_uv', (round(target_uv[0], 1), round(target_uv[1], 1)))
else:
    note('fatal_video', 'no calibration/depth for the conditioning video')


def object_pixels(view, cx, cy, others, rad):
    out = []
    for y in range(max(0, int(cy - rad)), min(view['h'], int(cy + rad) + 1)):
        for x in range(max(0, int(cx - rad)), min(view['w'], int(cx + rad) + 1)):
            d = (x - cx) * (x - cx) + (y - cy) * (y - cy)
            if d > rad * rad:
                continue
            closer = False
            for o in others:
                if (x - o[0]) * (x - o[0]) + (y - o[1]) * (y - o[1]) < d:
                    closer = True
                    break
            if closer:
                continue
            if fg(view, x, y):
                out.append((x, y))
    return out


def neighbour_points(view, cx, cy, mine, rad):
    mset = set(mine)
    out = []
    for y in range(max(0, int(cy - rad)), min(view['h'], int(cy + rad) + 1)):
        dr = to_list(view['depth'][y])
        for x in range(max(0, int(cx - rad)), min(view['w'], int(cx + rad) + 1)):
            if (x, y) in mset:
                continue
            if fg(view, x, y):
                out.append(world_xyz(calib, x, y, depth_val(dr[x])))
    return out


def localise_at(uv, others, cam, label):
    view = make_view(cam.rgb, cam_depth(cam), img_scale(cam.rgb), calib)
    pix = object_pixels(view, uv[0], uv[1], others, 2.2 * r_unit)
    if len(pix) < 6:
        # the object may have been nudged: nearest fg component within a wider radius
        wide = object_pixels(view, uv[0], uv[1], [], 4.0 * r_unit)
        if len(wide) > 0:
            comps = comps_of(set(wide))
            bestc = None
            for c in comps:
                m = mean_xy(c)
                dd = (m[0] - uv[0]) ** 2 + (m[1] - uv[1]) ** 2
                if len(c) >= 0.3 * unit and (bestc is None or dd < bestc[0]):
                    bestc = (dd, c)
            if bestc is not None:
                pix = bestc[1]
    geo = None
    how = 'none'
    if len(pix) >= 6:
        mask = [[False] * view['w'] for y in range(view['h'])]
        for p in pix:
            mask[p[1]][p[0]] = True
        geo = object_geometry(project(mask, base_frame))
        how = 'own_mask'
    if geo is None and len(pix) > 0:
        m = mean_xy(pix)
        pp = pix[0]
        for p in pix:
            if (p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2 < (pp[0] - m[0]) ** 2 + (pp[1] - m[1]) ** 2:
                pp = p
        try:
            seg = segment_points('front', [[int(pp[0]), int(pp[1])]])
            cands = seg_list(seg)
            if len(cands) > 0:
                geo = object_geometry(project(cands[0]['obj'], base_frame))
                how = 'segment_points'
        except Exception as exc:
            note('segment_points_error', str(exc)[:200])
    neigh = []
    if geo is not None:
        try:
            neigh = neighbour_points(view, uv[0], uv[1], pix, 6.0 * r_unit)
        except Exception as exc:
            note('neighbour_error', str(exc)[:200])
    note(label, {'how': how, 'n_pix': len(pix), 'n_neigh': len(neigh), 'project_err': ERRS.get('project', ''),
                 'geo': None if geo is None else {k: round(geo[k], 4) for k in ['cx', 'cy', 'top', 'bottom', 'height', 'ex', 'ey']}})
    return geo, neigh


cube = None
neigh = []
if target_uv is not None:
    cube, neigh = localise_at(target_uv, others_uv, cam0, 'target_geo')

# ---- pick / place cycles ----
if cube is None:
    note('fatal', 'target could not be localised')
else:
    psi0 = finger_axis_angle(q_home)
    span = max(cube['ex'], cube['ey'])
    g_cmd = min(1.0, max(0.6, (span + 0.03) / 0.08))
    half_open = 0.5 * 0.08 * g_cmd

    def plan_grasp(geo, nb):
        bc, table = choose_closing(geo, nb, half_open)
        dy = wrap_half(bc[2] - psi0)
        hg = max(0.01, geo['height'])
        gz = max(geo['bottom'] + 0.012, geo['top'] - 0.45 * hg)
        note('closing', {'phi_deg': round(math.degrees(bc[2]), 1), 'coll': bc[0], 'zone': [bc[3], bc[4]], 'dyaw_deg': round(math.degrees(dy), 1),
                         'table': table})
        return quat_mul(yaw_quat(dy), q_home), gz

    q_grasp, grasp_z = plan_grasp(cube, neigh)
    cx = cube['cx']
    cy = cube['cy']
    hover_z = cube['top'] + 0.08
    lift_z = cube['top'] + 0.06
    note('plan', {'grasp': [round(cx, 4), round(cy, 4), round(grasp_z, 4)], 'hover_z': round(hover_z, 4), 'g_cmd': round(g_cmd, 3)})
    grip_to(g_cmd, 'open-initial')
    g_open = gripper_opening()
    note('gripper_open_reading', g_open)
    move((cx, cy, hover_z), q_grasp, base_frame, 'hover')
    retried = False
    k = 0
    cycles = 0
    while k < reps:
        move((cx, cy, grasp_z), q_grasp, base_frame, 'descend-' + str(k))
        grip(True, 'close-' + str(k))
        move((cx, cy, lift_z), q_grasp, base_frame, 'lift-' + str(k))
        width = gripper_opening()
        note('grip_width_' + str(k), width)
        if width is not None and width < 0.03 and not retried:
            retried = True
            grip_to(g_cmd, 'open-after-miss')
            move(p_home, q_home, base_frame, 'clear-view')
            cam1 = front_cam(get_observation())
            geo2, nb2 = localise_at(target_uv, others_uv, cam1, 'relocalised')
            if geo2 is not None:
                cube = geo2
                cx = cube['cx']
                cy = cube['cy']
                q_grasp, grasp_z = plan_grasp(cube, nb2)
            move((cx, cy, hover_z), q_grasp, base_frame, 'rehover')
            continue
        move((cx, cy, grasp_z + 0.004), q_grasp, base_frame, 'putdown-' + str(k))
        grip(False, 'open-' + str(k))
        move((cx, cy, lift_z), q_grasp, base_frame, 'retreat-' + str(k))
        cycles += 1
        k += 1
    note('cycles_done', cycles)

# ---- press the button (ends the episode) ----
if button is not None:
    bx = button['cx']
    by = button['cy']
    btop = button['top']
    grip(True, 'close-for-press')
    move((bx, by, btop + 0.06), q_home, base_frame, 'button-hover')
    move((bx, by, btop + 0.01), q_home, base_frame, 'button-approach')
    move((bx, by, btop - 0.015), q_home, base_frame, 'button-press')
    move((bx, by, btop + 0.06), q_home, base_frame, 'button-release')
else:
    note('button_missing', True)

note('steps_total', STEPS['total'])
result = report
