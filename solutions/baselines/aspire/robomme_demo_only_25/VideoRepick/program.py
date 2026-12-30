import math

# ---- pure-Python video analysis helpers (sandbox-safe: no imports besides math, no underscores) ----

def px_class(p):
    # p: [r, g, b] in 0..255. Returns 'R','G','B' for saturated cube colours, 'T' for wooden table, '' otherwise.
    r = p[0]
    g = p[1]
    b = p[2]
    if b > 100 and r < 60 and g < 60:
        return 'B'
    if g > 100 and r < 60 and b < 60:
        return 'G'
    if r > 100 and g < 60 and b < 60:
        return 'R'
    if r >= 50 and r > g + 15 and g > b + 5 and r > b + 35:
        return 'T'
    return ''


def make_reader(image, scale):
    # Wraps one HxWx3 image (nested lists, tuples or read-only arrays); caches converted rows.
    return {'image': image, 'scale': scale, 'rows': {}, 'height': len(image), 'width': len(image[0])}


def reader_row(reader, y):
    rows = reader['rows']
    cached = rows.get(y)
    if cached is not None:
        return cached
    raw = reader['image'][y]
    conv = None
    try:
        conv = raw.tolist()
    except Exception:
        conv = None
    if conv is None:
        conv = [raw[x] for x in range(reader['width'])]
    if reader['scale'] != 1.0:
        sc = reader['scale']
        conv = [[float(c) * sc for c in px] for px in conv]
    rows[y] = conv
    return conv


def reader_cls(reader, x, y):
    if x < 0 or y < 0 or x >= reader['width'] or y >= reader['height']:
        return ''
    return px_class(reader_row(reader, y)[x])


def find_blobs(reader, stride, x0, y0, x1, y1, colours, min_cells):
    # Connected components (4-neighbour on the stride grid) of cube-coloured cells.
    grid = {}
    for y in range(y0, y1, stride):
        rw = reader_row(reader, y)
        for x in range(x0, x1, stride):
            c = px_class(rw[x])
            if c != '' and c != 'T' and c in colours:
                grid[(x, y)] = c
    seen = set()
    blobs = []
    for key in list(grid.keys()):
        if key in seen:
            continue
        colour = grid[key]
        stack = [key]
        seen.add(key)
        cells = []
        while len(stack) > 0:
            cur = stack.pop()
            cells.append(cur)
            cx = cur[0]
            cy = cur[1]
            for nb in ((cx + stride, cy), (cx - stride, cy), (cx, cy + stride), (cx, cy - stride)):
                if nb in seen:
                    continue
                if grid.get(nb) == colour:
                    seen.add(nb)
                    stack.append(nb)
        if len(cells) >= min_cells:
            mx = sum(c[0] for c in cells) / float(len(cells))
            my = sum(c[1] for c in cells) / float(len(cells))
            blobs.append({'colour': colour, 'cells': cells, 'u': mx, 'v': my, 'n': len(cells)})
    return blobs


def mean_shift(reader, colour, u, v, radius, stride, iters):
    # Centroid of `colour` cells within `radius` of (u, v), iterated. Returns (u, v, count).
    cu = u
    cv = v
    count = 0
    for it in range(iters):
        sx = 0.0
        sy = 0.0
        count = 0
        r2 = radius * radius
        ylo = int(cv - radius)
        yhi = int(cv + radius) + 1
        xlo = int(cu - radius)
        xhi = int(cu + radius) + 1
        ylo = ylo - (ylo % stride)
        xlo = xlo - (xlo % stride)
        for y in range(max(0, ylo), min(reader['height'], yhi), stride):
            rw = reader_row(reader, y)
            dy = y - cv
            for x in range(max(0, xlo), min(reader['width'], xhi), stride):
                dx = x - cu
                if dx * dx + dy * dy > r2:
                    continue
                if px_class(rw[x]) == colour:
                    sx += x
                    sy += y
                    count += 1
        if count == 0:
            return (u, v, 0)
        nu = sx / count
        nv = sy / count
        moved = abs(nu - cu) + abs(nv - cv)
        cu = nu
        cv = nv
        if moved < 0.25:
            break
    return (cu, cv, count)


def components(cellset, stride):
    # Connected components (4-neighbour, stride grid) of a set of (x, y) cells.
    seen = set()
    comps = []
    for key in list(cellset):
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        comp = []
        while len(stack) > 0:
            cur = stack.pop()
            comp.append(cur)
            for nb in ((cur[0] + stride, cur[1]), (cur[0] - stride, cur[1]), (cur[0], cur[1] + stride), (cur[0], cur[1] - stride)):
                if nb in cellset and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def centroid(cells):
    n = float(len(cells))
    return (sum(c[0] for c in cells) / n, sum(c[1] for c in cells) / n)


def analyse_video(frames, scale, log):
    # frames: list of HxWx3 front-camera images in temporal order (last one == current view).
    # Returns dict with the picked cube's colour and its pixel position in the last frame.
    stride = 2
    nframes = len(frames)
    first = make_reader(frames[0], scale)
    blobs = find_blobs(first, stride, 0, 0, first['width'], first['height'], 'RGB', 6)
    info = {'n_frames': nframes, 'n_blobs0': len(blobs)}
    if len(blobs) == 0:
        info['error'] = 'no cube blobs in first frame'
        return info
    cells0 = {}
    for b in blobs:
        for c in b['cells']:
            cells0[c] = b['colour']
    sizes = sorted(b['n'] for b in blobs)
    unit = sizes[len(sizes) // 2]
    info['unit_cells'] = unit
    # apparent cube width in pixels (resolution independent scale for all pixel gates below)
    cube_w = stride * math.sqrt(float(unit))
    info['cube_px'] = round(cube_w, 1)
    # ---- 1. first sizeable region of cube cells that turns into visible table = picked cube's spot ----
    thr = max(6, int(0.45 * unit))
    run = 0
    last_c = None
    t_detect = -1
    for t in range(1, nframes):
        rd = make_reader(frames[t], scale)
        vac = set()
        for c in cells0:
            if reader_cls(rd, c[0], c[1]) == 'T':
                vac.add(c)
        best = None
        if len(vac) >= thr:
            for comp in components(vac, stride):
                if len(comp) >= thr and (best is None or len(comp) > len(best)):
                    best = comp
        if best is None:
            run = 0
            last_c = None
            continue
        cc = centroid(best)
        if last_c is not None and abs(cc[0] - last_c[0]) + abs(cc[1] - last_c[1]) < 0.7 * cube_w:
            run += 1
        else:
            run = 1
        last_c = cc
        if run >= 3:
            t_detect = t
            break
    if t_detect < 0:
        info['error'] = 'no cube left its spot'
        return info
    # refine: the largest vacated region near the detection over the next frames (cube fully lifted)
    spot = None
    t_pick = t_detect
    for t in range(t_detect, min(nframes, t_detect + 25)):
        rd = make_reader(frames[t], scale)
        vac = set()
        for c in cells0:
            if reader_cls(rd, c[0], c[1]) == 'T':
                vac.add(c)
        for comp in components(vac, stride):
            cc = centroid(comp)
            if abs(cc[0] - last_c[0]) + abs(cc[1] - last_c[1]) > 1.0 * cube_w:
                continue
            if spot is None or len(comp) > len(spot):
                spot = comp
                t_pick = t
    if spot is None:
        info['error'] = 'pick refine failed'
        return info
    votes = {}
    for c in spot:
        votes[cells0[c]] = votes.get(cells0[c], 0) + 1
    colour = sorted([(n, k) for k, n in votes.items()])[-1][1]
    su, sv = centroid(spot)
    info['colour'] = colour
    info['t_detect'] = t_detect
    info['t_pick'] = t_pick
    info['pick_uv'] = (round(su, 1), round(sv, 1))
    info['spot_cells'] = len(spot)
    # ---- 2. wait until the spot is refilled (cube put back) ----
    t_place = -1
    run_fill = 0
    for t in range(t_pick + 1, nframes):
        rd = make_reader(frames[t], scale)
        nf = 0
        for c in spot:
            if reader_cls(rd, c[0], c[1]) == colour:
                nf += 1
        if nf / float(len(spot)) >= 0.5:
            run_fill += 1
        else:
            run_fill = 0
        if run_fill >= 3:
            t_place = t
            break
    if t_place < 0:
        info['warning'] = 'spot never refilled'
        t_place = t_pick
    info['t_place'] = t_place
    # ---- 3. follow the cube from the placement to the end ----
    # static while its resting cells stay unvacated (occlusion by the arm does not count as moving);
    # mean-shift tracking with velocity once its cells show bare table; re-anchor once it stops.
    u = su
    v = sv
    rad = 0.5 * cube_w
    arad = 0.43 * cube_w
    anchor = spot
    res = (u, v, -1)
    mode = 'static'
    vu = 0.0
    vv = 0.0
    lost = 0
    still = 0
    moves = 0
    path_len = 0.0
    for t in range(t_place + 1, nframes):
        rd = make_reader(frames[t], scale)
        if mode == 'static':
            nt = 0
            for c in anchor:
                if reader_cls(rd, c[0], c[1]) == 'T':
                    nt += 1
            if nt / float(len(anchor)) < 0.3:
                continue
            mode = 'track'
            moves += 1
            vu = 0.0
            vv = 0.0
            still = 0
        pu = u + vu
        pv = v + vv
        res = mean_shift(rd, colour, pu, pv, rad, stride, 4)
        if res[2] >= 4:
            du = res[0] - u
            dv = res[1] - v
            step_len = math.sqrt(du * du + dv * dv)
            path_len += step_len
            vu = 0.5 * vu + 0.5 * du
            vv = 0.5 * vv + 0.5 * dv
            u = res[0]
            v = res[1]
            if step_len < 0.3:
                still += 1
            else:
                still = 0
        else:
            lost += 1
            vu = 0.0
            vv = 0.0
        if still >= 5:
            cells = []
            ylo = int(v - arad)
            ylo = ylo - (ylo % stride)
            xlo = int(u - arad)
            xlo = xlo - (xlo % stride)
            for y in range(max(0, ylo), min(rd['height'], int(v + arad) + 1), stride):
                for x in range(max(0, xlo), min(rd['width'], int(u + arad) + 1), stride):
                    if (x - u) * (x - u) + (y - v) * (y - v) <= arad * arad and reader_cls(rd, x, y) == colour:
                        cells.append((x, y))
            if len(cells) >= 4:
                anchor = cells
                mode = 'static'
            still = 0
    info['final_uv'] = (round(u, 1), round(v, 1))
    info['final_cells'] = res[2]
    info['track_moves'] = moves
    info['track_lost_frames'] = lost
    info['track_path_px'] = round(path_len, 1)
    return info

# ---- pure-Python geometry helpers (sandbox-safe) ----

def quantile(values, fraction):
    ordered = sorted(float(x) for x in values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def min_area_rect(pts2):
    # pts2: list of (x, y). Returns (cx, cy, side_a, side_b, angle_rad) with angle in [0, pi/2).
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
            cx = mx * ca - my * sa
            cy = mx * sa + my * ca
            best = (area, cx, cy, x1 - x0, y1 - y0, ang)
    return (best[1], best[2], best[3], best[4], best[5])


def cube_geometry(points):
    # points: iterable of [x, y, z] in a z-up frame. Returns dict(center xy, top z, side, yaw) or None.
    pts = []
    for p in points:
        try:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
        except Exception:
            continue
        if x == x and y == y and z == z:
            pts.append((x, y, z))
    if len(pts) < 8:
        return None
    top = quantile([p[2] for p in pts], 0.95)
    face = [p for p in pts if p[2] >= top - 0.006]
    if len(face) < 5:
        face = [p for p in pts if p[2] >= quantile([q[2] for q in pts], 0.5)]
    # drop xy outliers of the face (mask bleeding) with a median-distance gate
    mxy = (quantile([p[0] for p in face], 0.5), quantile([p[1] for p in face], 0.5))
    face = [p for p in face if abs(p[0] - mxy[0]) < 0.05 and abs(p[1] - mxy[1]) < 0.05]
    if len(face) < 5:
        return None
    rect = min_area_rect([(p[0], p[1]) for p in face])
    side = 0.5 * (rect[2] + rect[3])
    bottom = quantile([p[2] for p in pts], 0.03)
    return {'cx': rect[0], 'cy': rect[1], 'top': top, 'side': side, 'side_a': rect[2], 'side_b': rect[3],
            'yaw': rect[4], 'n_face': len(face), 'n': len(pts), 'bottom': bottom}


def wrap_quarter(angle):
    # wrap to (-pi/4, pi/4]
    q = math.pi / 2.0
    while angle > q / 2.0:
        angle -= q
    while angle <= -q / 2.0:
        angle += q
    return angle

# ======================= VideoRepick main program =======================
# 1. read the conditioning video, find the cube the robot picked there and follow it
#    through any later shuffling to its pixel in the current front view;
# 2. localise that cube (SAM point prompt -> point cloud) and the button;
# 3. pick it up / put it down N times (N parsed from the instruction); press the button.

report = {'version': 'v00'}
FRAME_INFO = {'origin_is_robot': False}
STEPS = {'total': 0}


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


def quat_yaw_of_x_axis(q):
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    return math.atan2(r10, r00)


def yaw_quat(theta):
    return (math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0))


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
            out.append((float(p[0]), float(p[1]), float(p[2])))
        except Exception:
            continue
    return out


def seg_candidates(seg):
    # Uniform view of a SegmentationSet: list of {'obj', 'box', 'score'} (either field layout).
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
    # Try the forms mask_to_point_cloud may accept; return list of points.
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


def geometry_ok(geo):
    if geo is None:
        return False
    a = geo['side_a']
    b = geo['side_b']
    if a <= 0 or b <= 0:
        return False
    ratio = max(a, b) / min(a, b)
    return ratio < 1.35 and geo['n_face'] >= 5


def box_of(cand):
    return cand['box']


def colour_word(code):
    if code == 'R':
        return 'red'
    if code == 'G':
        return 'green'
    if code == 'B':
        return 'blue'
    return ''


def own_mask(frame_img, scale, colour, u, v, radius):
    h = len(frame_img)
    w = len(frame_img[0])
    rd = make_reader(frame_img, scale)
    mask = []
    cnt = 0
    for y in range(h):
        row = [False] * w
        if abs(y - v) <= radius:
            for x in range(max(0, int(u - radius)), min(w, int(u + radius) + 1)):
                if (x - u) * (x - u) + (y - v) * (y - v) <= radius * radius and reader_cls(rd, x, y) == colour:
                    row[x] = True
                    cnt += 1
        mask.append(row)
    return mask, cnt


def locate_target(u, v, colour, frame_img, scale, base_frame):
    tries = []
    # A. SAM point prompt at the tracked pixel
    try:
        seg = segment_points('front', [[int(round(u)), int(round(v))]])
        ok = True
        try:
            ok = bool(seg.ok)
        except Exception:
            ok = True
        if ok:
            pts = project_any(seg, 'front', base_frame)
            geo = cube_geometry(pts)
            tries.append(('points', geo))
            if geometry_ok(geo):
                return geo, 'segment_points', tries
    except Exception as exc:
        note('segment_points_error', str(exc)[:200])
    # B. SAM text prompt, candidate whose box contains the pixel
    word = colour_word(colour)
    for prompt in [word + ' cube', word + ' block', 'cube']:
        try:
            seg = segment_text('front', prompt.strip())
        except Exception as exc:
            note('segment_text_error', str(exc)[:200])
            continue
        best = None
        for cand in seg_candidates(seg)[:20]:
            bx = box_of(cand)
            if bx is None:
                continue
            if not (bx[0] - 2 <= u <= bx[2] + 2 and bx[1] - 2 <= v <= bx[3] + 2):
                continue
            area = (bx[2] - bx[0]) * (bx[3] - bx[1])
            pts = project_any(cand['obj'], 'front', base_frame)
            geo = cube_geometry(pts)
            tries.append((prompt, geo))
            if geometry_ok(geo) and (best is None or area < best[0]):
                best = (area, geo)
        if best is not None:
            return best[1], 'segment_text:' + prompt, tries
    # C. own colour mask around the pixel
    if frame_img is not None:
        try:
            cpx = 14.0
            try:
                cpx = float(info['cube_px'])
            except Exception:
                cpx = 0.055 * float(len(frame_img[0]))
            for radius in [0.5 * cpx, 0.35 * cpx]:
                mask, cnt = own_mask(frame_img, scale, colour, u, v, radius)
                if cnt < 6:
                    continue
                pts = project_any(mask, 'front', base_frame)
                geo = cube_geometry(pts)
                tries.append(('own_mask_' + str(radius), geo))
                if geo is not None:
                    return geo, 'own_mask', tries
        except Exception as exc:
            note('own_mask_error', str(exc)[:200])
    # D. whatever geometry we got, even if not square
    for t in tries:
        if t[1] is not None:
            return t[1], 'fallback:' + t[0], tries
    return None, 'none', tries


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


def button_valid(s, cube):
    if s is None:
        return False
    if cube is None:
        return s['ex'] < 0.2 and s['ey'] < 0.2
    table = cube['top'] - cube['side']
    if s['top'] > cube['top'] + 0.3 * cube['side']:
        return False
    if s['top'] < table + 0.1 * cube['side']:
        return False
    if s['ex'] > 4.0 * cube['side'] or s['ey'] > 4.0 * cube['side']:
        return False
    if abs(s['cx'] - cube['cx']) < 0.6 * cube['side'] and abs(s['cy'] - cube['cy']) < 0.6 * cube['side']:
        return False
    if FRAME_INFO['origin_is_robot']:
        # the robot's own pedestal sits at the base-frame origin; the button is out on the table
        dc = math.sqrt(cube['cx'] * cube['cx'] + cube['cy'] * cube['cy'])
        db = math.sqrt(s['cx'] * s['cx'] + s['cy'] * s['cy'])
        if db < 0.4 * dc:
            return False
    return True


def locate_button(cube, base_frame, frame_img, scale):
    for prompt in ['button', 'white button', 'push button', 'round button', 'gray button']:
        try:
            seg = segment_text('front', prompt)
        except Exception as exc:
            note('button_seg_error', str(exc)[:200])
            continue
        cands = seg_candidates(seg)
        best = None
        for idx in range(min(len(cands), 8)):
            cand = cands[idx]
            score = cand['score']
            if score is None:
                score = 1.0 - 0.01 * idx
            pts = project_any(cand['obj'], 'front', base_frame)
            s = cloud_summary(pts)
            if not button_valid(s, cube):
                continue
            rank = score
            if cube is not None:
                rank -= 0.5 * math.sqrt((s['cx'] - cube['cx']) ** 2 + (s['cy'] - cube['cy']) ** 2)
            if best is None or rank > best[0]:
                best = (rank, s)
        if best is None and len(cands) == 0:
            # the set itself may carry a single mask
            pts = project_any(seg, 'front', base_frame)
            s = cloud_summary(pts)
            if button_valid(s, cube):
                best = (0.0, s)
        if best is not None:
            note('button_prompt', prompt)
            return best[1]
    # fallback: bright neutral blobs in the current image -> SAM point prompt
    if frame_img is not None:
        try:
            rd = make_reader(frame_img, scale)
            cells = set()
            for y in range(0, rd['height'], 2):
                rw = reader_row(rd, y)
                for x in range(0, rd['width'], 2):
                    p = rw[x]
                    lo = min(p[0], p[1], p[2])
                    hi = max(p[0], p[1], p[2])
                    if lo >= 190 and hi - lo <= 25:
                        cells.add((x, y))
            comps = components(cells, 2)
            order = sorted([(-len(comps[i]), i) for i in range(len(comps))])
            for entry in order[:6]:
                comp = comps[entry[1]]
                if len(comp) < 4:
                    continue
                cu, cv = centroid(comp)
                seg = segment_points('front', [[int(round(cu)), int(round(cv))]])
                pts = project_any(seg, 'front', base_frame)
                s = cloud_summary(pts)
                if button_valid(s, cube):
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


def go(pos, quat, base_frame, label, tol=0.01, max_steps=150, strategy=None):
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
    if not ok and n == 0:
        err = result_err(res)
        if 'max_steps' in err:
            return go(pos, quat, base_frame, label + '-retry', tol, max_steps * 2, strategy)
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
    note('controller', str(cam_robomme.get_controller_metadata())[:600])
except Exception as exc:
    note('controller_error', str(exc)[:200])
try:
    note('task_meta', str(cam_robomme.get_task_metadata())[:400])
except Exception as exc:
    note('task_meta_error', str(exc)[:200])

state0 = get_robot_state()
base_frame = state0.base_frame
FRAME_INFO['origin_is_robot'] = 'base' in str(base_frame).lower()
home_pose = state0.end_effector_poses['primary']
q_home = tuple(float(c) for c in home_pose.quaternion_wxyz)
note('home_pose', {'p': [round(float(c), 3) for c in home_pose.position], 'q': [round(c, 3) for c in q_home], 'frame': str(base_frame)})

# ---- 1. video analysis ----
current = current_front_image()
frames = None
info = None
try:
    frames = conditioning_front_frames(current)
except Exception as exc:
    note('video_error', str(exc)[:300])
video_scale = 1.0
if frames is not None and len(frames) > 1:
    video_scale = pixel_scale(frames[0])
    try:
        info = analyse_video(frames, video_scale, None)
    except Exception as exc:
        note('analyse_error', str(exc)[:300])
        info = None
note('video_info', info)

target_uv = None
colour = ''
last_img = None
if info is not None and 'final_uv' in info:
    target_uv = info['final_uv']
    colour = info['colour']
    last_img = frames[len(frames) - 1]
    # convert to current-image pixels if resolutions differ
    if current is not None:
        try:
            sx = float(len(current[0])) / float(len(last_img[0]))
            sy = float(len(current)) / float(len(last_img))
            if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
                target_uv = (target_uv[0] * sx, target_uv[1] * sy)
                note('uv_rescaled', target_uv)
        except Exception:
            pass

# ---- 2. localise target cube ----
cube = None
how = 'none'
if target_uv is not None:
    img_for_mask = current if current is not None else last_img
    sc = pixel_scale(img_for_mask) if img_for_mask is not None else 1.0
    cube, how, tries = locate_target(target_uv[0], target_uv[1], colour, img_for_mask, sc, base_frame)
    note('target_tries', [(t[0], None if t[1] is None else {k: round(t[1][k], 4) for k in ['cx', 'cy', 'top', 'side_a', 'side_b']}) for t in tries])
if cube is None:
    # last resort: any cube the segmenter offers (video evidence unavailable)
    for prompt in [colour_word(colour) + ' cube', 'cube', 'block']:
        try:
            loc = localize_object(prompt.strip(), camera_name='front', target_frame=base_frame)
            if loc.ok:
                geo = cube_geometry(cloud_points(loc.point_cloud))
                if geo is not None:
                    cube = geo
                    how = 'localize_object:' + prompt.strip()
                    break
        except Exception as exc:
            note('localize_error', str(exc)[:200])
note('target_method', how)
if cube is not None:
    note('target_cube', {k: round(cube[k], 4) for k in ['cx', 'cy', 'top', 'side', 'side_a', 'side_b', 'yaw', 'bottom']})

# ---- 3. localise button (arm still at home, view clear) ----
button = None
try:
    button = locate_button(cube, base_frame, current if current is not None else last_img,
                           pixel_scale(current) if current is not None else video_scale)
except Exception as exc:
    note('button_error', str(exc)[:300])
if button is not None:
    note('button', {k: round(button[k], 4) for k in ['cx', 'cy', 'top', 'ex', 'ey']})

# ---- 4. manipulation ----
if cube is None:
    note('fatal', 'target cube could not be localised; nothing to manipulate')

HAVE_CUBE = cube is not None
if HAVE_CUBE:
    side = min(cube['side_a'], cube['side_b'])
    psi0 = quat_yaw_of_x_axis(q_home)
    dyaw = wrap_quarter(cube['yaw'] - psi0)


    def finger_axis_angle(q):
        # Panda convention: the fingers close along the end-effector y axis
        w = q[0]
        x = q[1]
        y = q[2]
        z = q[3]
        r01 = 2.0 * (x * y - w * z)
        r11 = 1.0 - 2.0 * (x * x + z * z)
        return math.atan2(r11, r01)


    def scene_cube_points(img, scale):
        rd = make_reader(img, scale)
        mask = []
        cnt = 0
        for y in range(rd['height']):
            rw = reader_row(rd, y)
            row = [False] * rd['width']
            for x in range(rd['width']):
                c = px_class(rw[x])
                if c != '' and c != 'T':
                    row[x] = True
                    cnt += 1
            mask.append(row)
        if cnt < 10:
            return []
        return project_any(mask, 'front', base_frame)


    def finger_zone_count(points, cube, ang, side):
        d0 = math.cos(ang)
        d1 = math.sin(ang)
        n = 0
        for p in points:
            if p[2] < cube['top'] - 0.75 * side or p[2] > cube['top'] + 0.5 * side:
                continue
            rx = p[0] - cube['cx']
            ry = p[1] - cube['cy']
            a = abs(rx * d0 + ry * d1)
            t = abs(-rx * d1 + ry * d0)
            if 0.7 * side <= a <= 1.4 * side and t <= 0.35 * side:
                n += 1
        return n


    q_grasp = quat_mul(yaw_quat(dyaw), q_home)
    try:
        img_scene = current if current is not None else last_img
        if img_scene is not None:
            scene_pts = scene_cube_points(img_scene, pixel_scale(img_scene))
            if len(scene_pts) > 0:
                alt = dyaw + math.pi / 2.0 if dyaw <= 0 else dyaw - math.pi / 2.0
                q_alt = quat_mul(yaw_quat(alt), q_home)
                n0 = finger_zone_count(scene_pts, cube, finger_axis_angle(q_grasp), cube['side'])
                n1 = finger_zone_count(scene_pts, cube, finger_axis_angle(q_alt), cube['side'])
                note('finger_zone_counts', [n0, n1])
                if n1 + 3 < n0:
                    dyaw = alt
                    q_grasp = q_alt
                    note('yaw_switched_for_clearance', round(math.degrees(dyaw), 1))
    except Exception as exc:
        note('clearance_error', str(exc)[:200])
    cx = cube['cx']
    cy = cube['cy']
    grasp_z = cube['top'] - 0.5 * side
    hover_z = cube['top'] + 2.5 * side
    lift_z = grasp_z + 3.0 * side
    note('plan', {'grasp': [round(cx, 4), round(cy, 4), round(grasp_z, 4)], 'dyaw_deg': round(math.degrees(dyaw), 1), 'side': round(side, 4)})

    def alt_quat(dy):
        alt = dy + math.pi / 2.0 if dy <= 0 else dy - math.pi / 2.0
        return quat_mul(yaw_quat(alt), q_home)


    def relocalise(prev, colour_code):
        # find a cube still resting (same top height) within 0.8 side of the previous grasp centre
        word = colour_word(colour_code)
        best = None
        for prompt in [word + ' cube', 'cube']:
            try:
                seg = segment_text('front', prompt.strip())
            except Exception:
                continue
            for cand in seg_candidates(seg)[:20]:
                geo = cube_geometry(project_any(cand['obj'], 'front', base_frame))
                if not geometry_ok(geo):
                    continue
                d = math.sqrt((geo['cx'] - prev['cx']) ** 2 + (geo['cy'] - prev['cy']) ** 2)
                if abs(geo['top'] - prev['top']) > 0.3 * prev['side']:
                    continue
                if d < 0.8 * prev['side'] and (best is None or d < best[0]):
                    best = (d, geo)
            if best is not None:
                return best[1]
        return None


    GRASP = {'q': q_grasp, 'dyaw': dyaw}
    grip(False, 'open-initial')
    g_open = gripper_opening()
    note('gripper_open_reading', g_open)
    if not go((cx, cy, hover_z), GRASP['q'], base_frame, 'hover', tol=0.01, max_steps=200):
        qa = alt_quat(dyaw)
        if go((cx, cy, hover_z), qa, base_frame, 'hover-altyaw', tol=0.01, max_steps=200):
            GRASP['q'] = qa
        else:
            go((cx, cy, hover_z), GRASP['q'], base_frame, 'hover-curobo', tol=0.01, max_steps=300, strategy=MotionStrategy(trajectory_planner='curobo'))

    cycles_done = 0
    retried = False
    for k in range(reps):
        if not go((cx, cy, grasp_z), GRASP['q'], base_frame, 'descend-' + str(k), tol=0.01, max_steps=120):
            qa = alt_quat(GRASP['dyaw'])
            if go((cx, cy, grasp_z), qa, base_frame, 'descend-altyaw-' + str(k), tol=0.01, max_steps=120):
                GRASP['q'] = qa
        grip(True, 'close-' + str(k))
        go((cx, cy, lift_z), GRASP['q'], base_frame, 'lift-' + str(k), tol=0.01, max_steps=120)
        width = gripper_opening()
        ratio = None
        if width is not None and g_open is not None and g_open > 1e-6:
            ratio = width / g_open
        print('[VR] gripper reading after lift ' + str(k) + ': ' + str(width) + ' ratio=' + str(ratio))
        geo2 = None
        if not retried and (ratio is None or ratio < 0.15):
            try:
                geo2 = relocalise({'cx': cx, 'cy': cy, 'side': side, 'top': cube['top']}, colour)
            except Exception as exc:
                note('relocalise_error', str(exc)[:200])
                geo2 = None
        if geo2 is not None and not retried:
            # the cube is still resting where it was: the grasp missed. Re-grasp once.
            retried = True
            note('missed_grasp_cycle', k)
            grip(False, 'open-after-miss')
            if True:
                cx = geo2['cx']
                cy = geo2['cy']
                GRASP['dyaw'] = wrap_quarter(geo2['yaw'] - psi0)
                GRASP['q'] = quat_mul(yaw_quat(GRASP['dyaw']), q_home)
                note('relocalised', [round(cx, 4), round(cy, 4), round(math.degrees(GRASP['dyaw']), 1)])
            go((cx, cy, hover_z), GRASP['q'], base_frame, 'rehover-' + str(k), tol=0.01, max_steps=150)
            go((cx, cy, grasp_z), GRASP['q'], base_frame, 'redescend-' + str(k), tol=0.01, max_steps=120)
            grip(True, 'reclose-' + str(k))
            go((cx, cy, lift_z), GRASP['q'], base_frame, 'relift-' + str(k), tol=0.01, max_steps=120)
        go((cx, cy, grasp_z + 0.1 * side), GRASP['q'], base_frame, 'putdown-' + str(k), tol=0.01, max_steps=120)
        grip(False, 'open-' + str(k))
        retreat_z = hover_z if k == reps - 1 else grasp_z + 1.1 * side
        go((cx, cy, retreat_z), GRASP['q'], base_frame, 'retreat-' + str(k), tol=0.01, max_steps=120)
        cycles_done += 1
    note('cycles_done', cycles_done)

    # ---- 5. press the button ----
    if button is not None:
        bx = button['cx']
        by = button['cy']
        btop = button['top']
        go((bx, by, btop + 2.5 * side), q_home, base_frame, 'button-hover', tol=0.01, max_steps=200)
        grip(True, 'close-for-press')
        go((bx, by, btop + 0.5 * side), q_home, base_frame, 'button-approach', tol=0.01, max_steps=100)
        go((bx, by, btop - 0.7 * side), q_home, base_frame, 'button-press', tol=0.01, max_steps=40)
        go((bx, by, btop + 2.0 * side), q_home, base_frame, 'button-release', tol=0.02, max_steps=100)
    else:
        note('button_missing', True)

note('steps_total', STEPS['total'])
result = report
