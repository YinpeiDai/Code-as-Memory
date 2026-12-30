import math

# ===================== video analysis helpers (v01) =====================
# Frames are nested lists rows[y][x] = [r, g, b] with integer 0..255 values.


def cube_color_test(color):
    if color == "red":
        def test(p):
            return p[0] > 90 and p[1] * 2.5 < p[0] and p[2] * 2.5 < p[0]
    elif color == "green":
        def test(p):
            return p[1] > 90 and p[0] * 2.0 < p[1] and p[2] * 2.0 < p[1]
    elif color == "blue":
        def test(p):
            return p[2] > 90 and p[0] * 2.5 < p[2] and p[1] * 2.5 < p[2]
    elif color == "yellow":
        def test(p):
            return p[0] > 120 and p[1] > 120 and p[2] * 2.5 < min(p[0], p[1])
    else:
        def test(p):
            return False
    return test


def hue_chroma(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    c = mx - mn
    h = math.degrees(math.atan2(1.7320508 * (g - b), 2.0 * r - g - b)) % 360.0
    return h, c, mx, mn


def hue_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def qkey(p):
    return ((p[0] >> 3) << 10) | ((p[1] >> 3) << 5) | (p[2] >> 3)


def build_lut(pred):
    out = set()
    for r in range(32):
        for g in range(32):
            for b in range(32):
                if pred(r * 8 + 4, g * 8 + 4, b * 8 + 4):
                    out.add((r << 10) | (g << 5) | b)
    return out


def comps_gap(pts, gap):
    # connected components where pixels within Chebyshev distance `gap` are linked
    remaining = set(pts)
    if gap <= 0:
        offs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    else:
        offs = [(dx, dy) for dx in range(-gap, gap + 1) for dy in range(-gap, gap + 1) if dx != 0 or dy != 0]
    out = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        sx = 0.0
        sy = 0.0
        n = 0
        x0 = x1 = seed[0]
        y0 = y1 = seed[1]
        while stack:
            q = stack.pop()
            sx += q[0]
            sy += q[1]
            n += 1
            if q[0] < x0:
                x0 = q[0]
            if q[0] > x1:
                x1 = q[0]
            if q[1] < y0:
                y0 = q[1]
            if q[1] > y1:
                y1 = q[1]
            for dx, dy in offs:
                nq = (q[0] + dx, q[1] + dy)
                if nq in remaining:
                    remaining.remove(nq)
                    stack.append(nq)
        out.append([sx / n, sy / n, n, x0, y0, x1, y1])
    return out


def white_level(frame):
    """Threshold for 'white' from the brightest pixels (rings' white bands, button base)."""
    vals = []
    for row in frame[::2]:
        for p in row[::2]:
            vals.append(min(p[0], p[1], p[2]))
    vals.sort()
    top = vals[int(0.997 * (len(vals) - 1))]
    return max(140, min(200, int(0.82 * top)))


def learn_accent(frame, button_box, wthr=200):
    """Ring accent colour = dominant non-table hue among saturated pixels bordering white pixels."""
    h = len(frame)
    w = len(frame[0])
    # table hue: dominant hue over a coarse grid of saturated pixels
    hist = [0] * 36
    for y in range(0, h, 4):
        row = frame[y]
        for x in range(0, w, 4):
            p = row[x]
            hh, c, mx, mn = hue_chroma(p[0], p[1], p[2])
            if c > 30:
                hist[int(hh // 10) % 36] += 1
    tb = 0
    for k in range(36):
        if hist[k] > hist[tb]:
            tb = k
    table_hue = tb * 10 + 5.0
    white = set()
    for y in range(h):
        row = frame[y]
        for x in range(w):
            p = row[x]
            if p[0] > wthr and p[1] > wthr and p[2] > wthr:
                white.add((x, y))
    hist2 = [0.0] * 36
    samples = []
    seen = set()
    for (x, y) in white:
        for dy in range(-2, 3):
            yy = y + dy
            if yy < 0 or yy >= h:
                continue
            for dx in range(-2, 3):
                xx = x + dx
                if xx < 0 or xx >= w or (xx, yy) in white or (xx, yy) in seen:
                    continue
                seen.add((xx, yy))
                if button_box is not None and button_box[0] - 3 <= xx <= button_box[2] + 3 and button_box[1] - 3 <= yy <= button_box[3] + 3:
                    continue
                p = frame[yy][xx]
                hh, c, mx, mn = hue_chroma(p[0], p[1], p[2])
                if c < 35:
                    continue
                if hue_diff(hh, table_hue) < 28.0:
                    continue
                hist2[int(hh // 10) % 36] += 1
                samples.append((hh, c))
    best = 0
    for k in range(36):
        sc = hist2[k] + 0.5 * (hist2[(k - 1) % 36] + hist2[(k + 1) % 36])
        bs = hist2[best] + 0.5 * (hist2[(best - 1) % 36] + hist2[(best + 1) % 36])
        if sc > bs:
            best = k
    if hist2[best] < 10:
        return None
    center = best * 10 + 5.0
    sel = [s for s in samples if hue_diff(s[0], center) < 15.0]
    # circular mean hue, median chroma
    sx = sum(math.cos(math.radians(s[0])) for s in sel)
    sy = sum(math.sin(math.radians(s[0])) for s in sel)
    acc_h = math.degrees(math.atan2(sy, sx)) % 360.0
    cs = sorted(s[1] for s in sel)
    acc_c = cs[len(cs) // 2]
    return {"hue": acc_h, "chroma": acc_c, "table_hue": table_hue, "n": len(sel)}


def find_button(frame, wthr=200):
    """Button base = largest compact white component away from the top band (robot)."""
    h = len(frame)
    w = len(frame[0])
    pts = set()
    for y in range(int(0.08 * h), h):
        row = frame[y]
        for x in range(w):
            p = row[x]
            if p[0] > wthr and p[1] > wthr and p[2] > wthr:
                pts.add((x, y))
    best = None
    for c in comps_gap(pts, 1):
        bw = c[5] - c[3] + 1
        bh = c[6] - c[4] + 1
        fill = c[2] / float(bw * bh)
        if c[2] < 40 or fill < 0.45 or c[4] < 0.08 * h + 2:
            continue
        if best is None or c[2] > best[2]:
            best = c
    if best is None:
        return None
    return [best[3], best[4], best[5], best[6]]


def detect_discs(fr, ox, oy, lut, min_n, sc=1.0):
    pts = set()
    y = 0
    for row in fr:
        x = 0
        for p in row:
            if ((p[0] >> 3) << 10 | (p[1] >> 3) << 5 | (p[2] >> 3)) in lut:
                pts.add((x, y))
            x += 1
        y += 1
    comps = [c for c in comps_gap(pts, 0) if c[2] >= 2]
    # concentric grouping: rings and dot of one disc share a centroid
    n = len(comps)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            dx = comps[i][0] - comps[j][0]
            dy = comps[i][1] - comps[j][1]
            if dx * dx + dy * dy < (2.5 * sc) ** 2:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        total = sum(comps[i][2] for i in members)
        if len(members) >= 2 and total >= min_n:
            # centre from the smallest (innermost) member, robust to outer-ring occlusion
            inner = members[0]
            for i in members:
                if comps[i][2] < comps[inner][2]:
                    inner = i
            cx = sum(comps[i][0] for i in members) / len(members)
            cy = sum(comps[i][1] for i in members) / len(members)
            out.append([0.5 * (cx + comps[inner][0]) + ox, 0.5 * (cy + comps[inner][1]) + oy, total, len(members)])
    for members in groups.values():
        if len(members) == 1:
            c = comps[members[0]]
            if c[2] >= 3 * min_n:
                far = True
                for d in out:
                    if (d[0] - ox - c[0]) ** 2 + (d[1] - oy - c[1]) ** 2 < (10 * sc) ** 2:
                        far = False
                if far:
                    out.append([c[0] + ox, c[1] + oy, c[2], 1])
    return out


def cube_in(fr, ox, oy, test):
    sx = 0.0
    sy = 0.0
    n = 0
    y = 0
    for row in fr:
        x = 0
        for p in row:
            if test(p):
                sx += x
                sy += y
                n += 1
            x += 1
        y += 1
    if n == 0:
        return None
    return (sx / n + ox, sy / n + oy, n)



def best_perm(srcs, dsts, cost):
    # brute-force assignment srcs -> dsts (same length), cost(src, dst)
    best = [None, None]

    def rec(i, used, acc, cur):
        if best[0] is not None and acc >= best[0]:
            return
        if i == len(srcs):
            best[0] = acc
            best[1] = list(cur)
            return
        for j in range(len(dsts)):
            if j in used:
                continue
            used.add(j)
            cur.append(dsts[j])
            rec(i + 1, used, acc + cost(srcs[i], dsts[j]), cur)
            cur.pop()
            used.remove(j)
    rec(0, set(), 0.0, [])
    return best[1]


def track_permutations(slots, dets, samples, sc, step):
    """Follow discs through every motion window. Returns [t_start, t_end, {src_slot: dst_slot}, info]."""
    N = len(slots)
    T = len(samples)
    rest_r = 6.0 * sc
    out = []
    tracks = []
    quiet = 0
    t_first = None

    def nearest_slot(x, y):
        bi = -1
        bd = 1e9
        for si in range(N):
            dd = ((x - slots[si][0]) ** 2 + (y - slots[si][1]) ** 2) ** 0.5
            if dd < bd:
                bd = dd
                bi = si
        return bi, bd

    def close_window(t_end):
        srcs = [tr["src"] for tr in tracks]
        ends = []
        dsts = list(srcs)
        for tr in tracks:
            if tr["arrived"]:
                si, sd = tr["arr_slot"], 0.0
            else:
                si, sd = nearest_slot(tr["pos"][0], tr["pos"][1])
            ends.append((si, sd))
            if sd < 12.0 * sc and si not in dsts:
                dsts.append(si)
        # slots that received a disc without a seen departure: their disc left unseen
        for si in dsts:
            if si not in srcs:
                srcs.append(si)
        moved = {}
        for idx in range(len(tracks)):
            tr = tracks[idx]
            pos = tr["pos"]
            if tr["arrived"]:
                pos = [slots[tr["arr_slot"]][0], slots[tr["arr_slot"]][1]]
            moved[tr["src"]] = (pos, tr["travel"])

        def cost(sv, dv):
            if sv not in moved:
                return 0.0
            pos, travel = moved[sv]
            if travel < 10.0 * sc:
                return 0.0
            c = ((pos[0] - slots[dv][0]) ** 2 + (pos[1] - slots[dv][1]) ** 2) ** 0.5
            if dv == sv and travel > 10.0 * sc:
                c += 25.0 * sc
            return c
        perm = best_perm(srcs, dsts, cost)
        mp = {}
        for i in range(len(srcs)):
            if perm[i] != srcs[i]:
                mp[srcs[i]] = perm[i]
        if mp:
            out.append([t_first, t_end, mp, [[tr["src"], round(tr["pos"][0], 1), round(tr["pos"][1], 1), round(tr["travel"], 1), tr["nobs"], tr["arrived"]] for tr in tracks]])

    for k in range(T):
        D = dets[k]
        tr_d = []
        for d in D:
            si, sd = nearest_slot(d[0], d[1])
            if sd <= rest_r:
                continue
            if d[3] < 2 and sd < 10.0 * sc:
                continue
            tr_d.append(d)
        # match detections to live tracks
        pairs = []
        for ti in range(len(tracks)):
            tr = tracks[ti]
            gap = k - tr["k"]
            px = tr["pos"][0] + tr["vel"][0] * min(gap, 4)
            py = tr["pos"][1] + tr["vel"][1] * min(gap, 4)
            sp = abs(tr["vel"][0]) + abs(tr["vel"][1])
            gate = 6.0 * sc + 1.2 * sp + 2.0 * sc * min(gap, 6)
            for j in range(len(tr_d)):
                dd = ((px - tr_d[j][0]) ** 2 + (py - tr_d[j][1]) ** 2) ** 0.5
                if dd < gate:
                    pairs.append((dd, ti, j))
        pairs.sort()
        used_t = set()
        used_d = set()
        for dd, ti, j in pairs:
            if ti in used_t or j in used_d:
                continue
            used_t.add(ti)
            used_d.add(j)
            tr = tracks[ti]
            gap = max(1, k - tr["k"])
            nv = [(tr_d[j][0] - tr["pos"][0]) / gap, (tr_d[j][1] - tr["pos"][1]) / gap]
            tr["vel"] = [0.5 * tr["vel"][0] + 0.5 * nv[0], 0.5 * tr["vel"][1] + 0.5 * nv[1]]
            tr["pos"] = [tr_d[j][0], tr_d[j][1]]
            tr["k"] = k
            tr["nobs"] += 1
            tr["arrived"] = False
            dx = tr["pos"][0] - slots[tr["src"]][0]
            dy = tr["pos"][1] - slots[tr["src"]][1]
            tr["travel"] = max(tr["travel"], (dx * dx + dy * dy) ** 0.5)
        # arrival: an unmatched moving track next to a resting disc at a slot
        for ti in range(len(tracks)):
            tr = tracks[ti]
            if ti in used_t or tr["arrived"]:
                continue
            if tr["travel"] < 8.0 * sc:
                continue
            # arriving discs decelerate; a fast disc is only passing over a resting one
            if abs(tr["vel"][0]) + abs(tr["vel"][1]) > 3.0 * sc * step:
                continue
            gap = k - tr["k"]
            px = tr["pos"][0] + tr["vel"][0] * min(gap, 4)
            py = tr["pos"][1] + tr["vel"][1] * min(gap, 4)
            for d in D:
                si, sd = nearest_slot(d[0], d[1])
                if sd > rest_r or si == tr["src"]:
                    continue
                dd = ((px - d[0]) ** 2 + (py - d[1]) ** 2) ** 0.5
                if dd < 8.0 * sc + abs(tr["vel"][0]) + abs(tr["vel"][1]):
                    tr["arrived"] = True
                    tr["arr_slot"] = si
                    break
        # spawn tracks for unexplained detections from the nearest not-yet-departed slot
        resting = set()
        for d in D:
            si, sd = nearest_slot(d[0], d[1])
            if sd <= 3.0 * sc and d[2] >= 0.5 * slots[si][2]:
                resting.add(si)
        for j in range(len(tr_d)):
            if j in used_d:
                continue
            d = tr_d[j]
            taken = set(t["src"] for t in tracks) | resting
            bi = -1
            bd = 1e9
            for si in range(N):
                if si in taken:
                    continue
                dd = ((d[0] - slots[si][0]) ** 2 + (d[1] - slots[si][1]) ** 2) ** 0.5
                if dd < bd:
                    bd = dd
                    bi = si
            if bi >= 0 and bd < 20.0 * sc:
                if not tracks:
                    t_first = samples[k]
                dx = d[0] - slots[bi][0]
                dy = d[1] - slots[bi][1]
                tracks.append({"src": bi, "pos": [d[0], d[1]], "vel": [dx * 0.3, dy * 0.3], "k": k, "nobs": 1,
                               "travel": (dx * dx + dy * dy) ** 0.5, "arrived": False})
        if tr_d:
            quiet = 0
        else:
            quiet += 1
        settled = True
        for tr in tracks:
            if not tr["arrived"] and k - tr["k"] < 2:
                settled = False
            if tr["arrived"] and k - tr["k"] < 1:
                settled = False
        if tracks and quiet >= 1 and (settled or quiet * step >= 6):
            close_window(samples[k])
            tracks = []
    if tracks:
        close_window(samples[T - 1])
    return out


def parse_language(text):
    t = str(text).lower()
    color = None
    best = 10 ** 9
    for c in ("red", "green", "blue", "yellow", "purple", "orange", "white", "black", "pink", "cyan"):
        k = t.find(c + " cube")
        if k >= 0 and k < best:
            best = k
            color = c
    if color is None:
        for c in ("red", "green", "blue", "yellow"):
            if t.find(c) >= 0:
                color = c
                break
    before = False
    if t.find("before the button") >= 0 or t.find("before pressing") >= 0 or t.find("before it was pressed") >= 0:
        before = True
    elif t.find("after the button") >= 0 or t.find("after pressing") >= 0:
        before = False
    elif t.find("before") >= 0 and t.find("after") < 0:
        before = True
    which = "default"
    if t.find("first") >= 0:
        which = "first"
    elif t.find("last") >= 0 or t.find("final") >= 0 or t.find("most recent") >= 0:
        which = "last"
    return color, before, which


def run_analysis(nframes, full, sub, crop, lang):
    info = {}
    color, before, which = parse_language(lang)
    info["lang"] = [color, before, which]
    n = nframes
    last = full(n - 1)
    h = len(last)
    w = len(last[0])
    sc = w / 256.0
    wthr = white_level(last)
    info["white_thr"] = wthr
    bbox = find_button(last, wthr)
    info["button"] = bbox
    acc = learn_accent(last, bbox, wthr)
    info["ring"] = None if acc is None else [round(acc["hue"], 1), acc["chroma"], acc["table_hue"], acc["n"]]
    if acc is None:
        info["error"] = "no ring colour"
        return info, None
    ah = acc["hue"]
    ac = acc["chroma"]

    def is_acc(r, g, b):
        hh, c, mx, mn = hue_chroma(r, g, b)
        return hue_diff(hh, ah) < 16.0 and c > 0.55 * ac and c < 1.5 * ac + 20 and mn < wthr
    lut = build_lut(is_acc)
    min_n = max(4, int(5 * sc * sc))
    slots = detect_discs(last, 0, 0, lut, max(min_n, int(12 * sc * sc)), sc)
    info["slots"] = [[round(d[0], 1), round(d[1], 1), d[2]] for d in slots]
    if not slots:
        info["error"] = "no discs"
        return info, None
    test = cube_color_test(color)
    cl = cube_in(last, 0, 0, test)
    info["cube_last"] = None if cl is None else [round(cl[0], 1), round(cl[1], 1), cl[2]]
    # ROI: around discs and button, generous margin (discs travel on arcs between slots)
    xs = [d[0] for d in slots]
    ys = [d[1] for d in slots]
    if bbox is not None:
        xs += [bbox[0], bbox[2]]
        ys += [bbox[1], bbox[3]]
    m = int(40 * sc)
    rx0 = max(0, int(min(xs)) - m)
    ry0 = max(0, int(min(ys)) - m)
    rx1 = min(w, int(max(xs)) + m + 1)
    ry1 = min(h, int(max(ys)) + m + 1)
    info["roi"] = [rx0, ry0, rx1, ry1]
    min_sep = 1e9
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            dd = ((slots[i][0] - slots[j][0]) ** 2 + (slots[i][1] - slots[j][1]) ** 2) ** 0.5
            min_sep = min(min_sep, dd)
    # frame step: the swaps move a disc ~5 px/frame at the native 20 Hz
    step = 1
    if n > 3000:
        step = 2
    samples = list(range(n - 1, -1, -step))
    if samples[-1] != 0:
        samples.append(0)
    samples.reverse()
    T = len(samples)
    dets = [None] * T
    cubes = [None] * T
    bscore = [0.0] * T
    if bbox is not None:
        bref = [row[bbox[0]:bbox[2] + 1] for row in last[bbox[1]:bbox[3] + 1]]
        bnum = float(len(bref) * len(bref[0]))
    for k in range(T):
        i = samples[k]
        fr = last if i == n - 1 else crop(i, rx0, ry0, rx1, ry1)
        if i == n - 1:
            fr = [row[rx0:rx1] for row in last[ry0:ry1]]
        dets[k] = detect_discs(fr, rx0, ry0, lut, min_n, sc)
        cubes[k] = cube_in(fr, rx0, ry0, test)
        if bbox is not None:
            diff = 0
            for yy in range(bbox[1], bbox[3] + 1):
                row = fr[yy - ry0]
                rrow = bref[yy - bbox[1]]
                for xx in range(bbox[0], bbox[2] + 1):
                    p = row[xx - rx0]
                    q = rrow[xx - bbox[0]]
                    if abs(p[0] - q[0]) > 40 or abs(p[1] - q[1]) > 40 or abs(p[2] - q[2]) > 40:
                        diff += 1
            bscore[k] = diff / bnum
    # ---------------- disc permutation through motion windows ----------------
    N = len(slots)
    windows = track_permutations(slots, dets, samples, sc, step)
    events = windows
    info["events"] = events
    # ---------------- cube rest periods -> visits ----------------
    ref_n = 0
    for c in cubes[:5]:
        if c is not None:
            ref_n = max(ref_n, c[2])
    if cubes[T - 1] is not None:
        ref_n = max(ref_n, cubes[T - 1][2])
    init = None
    for c in cubes:
        if c is not None and c[2] >= 0.5 * ref_n:
            init = c
            break
    visit_r = min(11.0 * sc, 0.5 * min_sep) if min_sep < 1e8 else 11.0 * sc
    min_rest = max(3, int(20 / step))
    rests = []
    run = []
    prev = None
    for k in range(T):
        c = cubes[k]
        ok = c is not None and c[2] >= 0.5 * ref_n
        still = False
        if ok and prev is not None:
            still = ((c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2) ** 0.5 < 0.8 * sc * step
        if ok:
            prev = c
        if still:
            if not run:
                run = [k - 1]
            run.append(k)
        elif ok:
            if len(run) >= min_rest:
                rests.append(run)
            run = []
    if len(run) >= min_rest:
        rests.append(run)
    visits = []
    last_rest = None
    for r in rests:
        k0 = r[0]
        c = cubes[r[min(2, len(r) - 1)]]
        if last_rest is not None and ((c[0] - last_rest[0]) ** 2 + (c[1] - last_rest[1]) ** 2) ** 0.5 < 3.0 * sc:
            last_rest = c
            continue
        last_rest = c
        if init is not None and ((c[0] - init[0]) ** 2 + (c[1] - init[1]) ** 2) ** 0.5 < 3.0 * sc:
            continue
        best = -1
        bd = 1e9
        for i in range(N):
            p = slots[i]
            dd = ((c[0] - p[0]) ** 2 + (c[1] + 2.0 * sc - p[1]) ** 2) ** 0.5
            if dd < bd:
                bd = dd
                best = i
        if bd < visit_r:
            visits.append([best, samples[k0], round(bd, 1), [round(c[0], 1), round(c[1], 1)]])
    info["visits"] = visits
    # ---------------- button press ----------------
    press = None
    if bbox is not None:
        runs2 = []
        cur = None
        for k in range(T):
            if bscore[k] > 0.25:
                if cur is None:
                    cur = [k, k, bscore[k]]
                else:
                    cur[1] = k
                    cur[2] = max(cur[2], bscore[k])
            else:
                if cur is not None:
                    runs2.append(cur)
                cur = None
        if cur is not None:
            runs2.append(cur)
        info["button_runs"] = [[samples[a], samples[b], round(s, 2)] for a, b, s in runs2]
        bestr = None
        for r in runs2:
            ln = r[1] - r[0] + 1
            if ln * step >= 4 and (bestr is None or ln > bestr[1] - bestr[0] + 1):
                bestr = r
        if bestr is not None:
            press = samples[(bestr[0] + bestr[1]) // 2]
    info["press"] = press
    chosen = None
    if visits:
        if press is not None:
            aft = [v for v in visits if v[1] > press]
            bef = [v for v in visits if v[1] < press]
            if before:
                if bef:
                    chosen = bef[0] if which == "first" else bef[-1]
            else:
                if aft:
                    chosen = aft[-1] if which == "last" else aft[0]
        if chosen is None:
            if before:
                chosen = visits[0]
            else:
                chosen = visits[1] if len(visits) >= 2 else visits[0]
    info["chosen_visit"] = chosen
    k = None
    if chosen is not None:
        k = chosen[0]
        tv = chosen[1]
        for wdw in windows:
            if wdw[1] > tv and k in wdw[2]:
                k = wdw[2][k]
    info["target_track"] = k
    return info, k



def ring_colour_name(ring):
    if not ring:
        return "purple"
    h = ring[0]
    names = [(0, "red"), (30, "orange"), (55, "yellow"), (120, "green"), (180, "cyan"), (230, "blue"),
             (275, "purple"), (310, "magenta"), (335, "pink"), (360, "red")]
    best = "purple"
    bd = 1e9
    for c, nm in names:
        d = abs(h - c)
        if d < bd:
            bd = d
            best = nm
    return best

# ---------------------------------------------------------------------------
# Program body (appended after vidlib helpers). Only `import math` allowed.
# ---------------------------------------------------------------------------

report = {"version": "v01"}


def log(*parts):
    try:
        print(" ".join(str(p) for p in parts))
    except Exception:
        pass


# ---------------- generic accessors (no getattr available) ----------------

def fetch(o, name):
    if o is None:
        return None
    try:
        return o[name]
    except Exception:
        pass
    try:
        if name == "frames":
            return o.frames
        if name == "observations":
            return o.observations
        if name == "video":
            return o.video
        if name == "front":
            return o.front
        if name == "front_rgb":
            return o.front_rgb
        if name == "cameras":
            return o.cameras
        if name == "rgb":
            return o.rgb
        if name == "images":
            return o.images
        if name == "image":
            return o.image
        if name == "color":
            return o.color
        if name == "steps":
            return o.steps
        if name == "data":
            return o.data
        if name == "observation":
            return o.observation
        if name == "obs":
            return o.obs
        if name == "camera_frames":
            return o.camera_frames
        if name == "pixels":
            return o.pixels
        if name == "rgb_frames":
            return o.rgb_frames
    except Exception:
        pass
    return None


def follow(o, path):
    cur = o
    for name in path:
        cur = fetch(cur, name)
        if cur is None:
            return None
    return cur


def looks_like_image(x):
    try:
        h = len(x)
        row = x[0]
        w = len(row)
        px = row[0]
        c = len(px)
        v = float(px[0])
        return h >= 32 and w >= 32 and (c == 3 or c == 4) and v == v
    except Exception:
        return False


IMAGE_PATHS = [
    [],
    ["front_rgb"],
    ["cameras", "front", "rgb"],
    ["cameras", "front", "image"],
    ["cameras", "front", "color"],
    ["cameras", "front"],
    ["front", "rgb"],
    ["front", "image"],
    ["front", "color"],
    ["front"],
    ["rgb", "front"],
    ["images", "front"],
    ["images", "front_rgb"],
    ["observation", "cameras", "front", "rgb"],
    ["observation", "front_rgb"],
    ["observation", "front", "rgb"],
    ["obs", "cameras", "front", "rgb"],
    ["obs", "front_rgb"],
    ["rgb"],
    ["image"],
    [1],
    [1, "front_rgb"],
    [1, "cameras", "front", "rgb"],
    [1, "front", "rgb"],
    [1, "front"],
    [0, "front_rgb"],
    [0, "cameras", "front", "rgb"],
    [0, "front"],
    ["observation", "cameras", "front"],
    ["cameras", "front_rgb"],
]

SEQ_PATHS = [
    [],
    ["frames"],
    ["observations"],
    ["video"],
    ["front"],
    ["front_rgb"],
    ["cameras", "front"],
    ["cameras", "front", "rgb"],
    ["rgb", "front"],
    ["images", "front"],
    ["frames", "front"],
    ["frames", "front_rgb"],
    ["video", "front"],
    ["video", "frames"],
    ["camera_frames", "front"],
    ["rgb_frames", "front"],
    ["steps"],
    ["data"],
    ["observations", "front"],
    [0],
]


def resolve_video(v):
    for sp in SEQ_PATHS:
        seq = follow(v, sp)
        if seq is None:
            continue
        try:
            n = len(seq)
        except Exception:
            continue
        if n < 10:
            continue
        try:
            first = seq[0]
            lastitem = seq[n - 1]
        except Exception:
            continue
        for ip in IMAGE_PATHS:
            img0 = follow(first, ip)
            if img0 is None or not looks_like_image(img0):
                continue
            img1 = follow(lastitem, ip)
            if img1 is None or not looks_like_image(img1):
                continue
            return seq, sp, ip, n
    return None


def generic_rows(img, ys, xs):
    out = []
    for y in ys:
        row = img[y]
        try:
            rl = row.tolist()
            out.append([rl[x] for x in xs])
            continue
        except Exception:
            pass
        out.append([[row[x][0], row[x][1], row[x][2]] for x in xs])
    return out


def to_nested(img, mode, box, scale):
    out = None
    try:
        if mode == "sub":
            out = img[::2, ::2].tolist()
        elif mode == "crop":
            out = img[box[1]:box[3], box[0]:box[2]].tolist()
        else:
            out = img.tolist()
    except Exception:
        out = None
    if out is None:
        h = len(img)
        w = len(img[0])
        if mode == "sub":
            out = generic_rows(img, range(0, h, 2), range(0, w, 2))
        elif mode == "crop":
            out = generic_rows(img, range(box[1], min(h, box[3])), range(box[0], min(w, box[2])))
        else:
            out = generic_rows(img, range(h), range(w))
    if scale != 1.0:
        out = [[[int(px[0] * scale), int(px[1] * scale), int(px[2] * scale)] for px in row] for row in out]
    elif VID.get("float", False):
        out = [[[int(px[0]), int(px[1]), int(px[2])] for px in row] for row in out]
    return out


VID = {}


def vid_img(i):
    return follow(VID["seq"][i], VID["ip"])


def vid_full(i):
    return to_nested(vid_img(i), "full", None, VID["scale"])


def vid_sub(i):
    return to_nested(vid_img(i), "sub", None, VID["scale"])


def vid_crop(i, x0, y0, x1, y1):
    return to_nested(vid_img(i), "crop", (x0, y0, x1, y1), VID["scale"])


# ---------------- perception helpers ----------------

def seg_list(segset):
    out = []
    if segset is None:
        return out
    try:
        if not segset.ok:
            return out
    except Exception:
        pass
    segs = None
    try:
        segs = segset.segmentations
    except Exception:
        segs = None
    if segs is not None:
        for c in segs:
            box = None
            score = 0.0
            try:
                box = [float(v) for v in c.box_xyxy]
            except Exception:
                box = None
            try:
                score = float(c.score)
            except Exception:
                score = 0.0
            out.append([c, box, score])
        return out
    try:
        masks = segset.masks
        boxes = None
        scores = None
        try:
            boxes = segset.boxes
        except Exception:
            boxes = None
        try:
            scores = segset.scores
        except Exception:
            scores = None
        for k in range(len(masks)):
            box = None
            score = 0.0
            try:
                box = [float(v) for v in boxes[k]]
            except Exception:
                box = None
            try:
                score = float(scores[k])
            except Exception:
                score = 0.0
            out.append([masks[k], box, score])
    except Exception:
        pass
    return out


def cloud_points(cand):
    try:
        pc = mask_to_point_cloud(cand, "front", target_frame=BASE)
    except Exception as exc:
        log("mask_to_point_cloud failed", exc)
        return []
    try:
        pts = pc.points
    except Exception:
        return []
    try:
        pts = pts.tolist()
    except Exception:
        pts = [list(p) for p in pts]
    good = []
    for p in pts:
        try:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
        except Exception:
            continue
        if x == x and y == y and z == z and abs(x) < 5 and abs(y) < 5 and abs(z) < 5:
            good.append((x, y, z))
    return good


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return None
    return s[int((len(s) - 1) * q)]


def median_xyz(pts):
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5), quantile([p[2] for p in pts], 0.5))


def box_center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def segment_all(prompts):
    cands = []
    for pr in prompts:
        try:
            s = segment_text("front", pr)
        except Exception as exc:
            log("segment_text failed", pr, exc)
            continue
        lst = seg_list(s)
        log("segment_text", pr, "n", len(lst), [[round(v, 1) for v in c[1]] if c[1] else None for c in lst[:6]], [round(c[2], 2) for c in lst[:6]])
        for c in lst:
            c.append(pr)
            cands.append(c)
    return cands


def pick_by_pixel(cands, px, max_area):
    """Candidate whose box contains pixel px with smallest area; else nearest box center."""
    best = None
    best_key = None
    for c in cands:
        b = c[1]
        if b is None:
            continue
        area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        if area > max_area:
            continue
        cx, cy = box_center(b)
        d = ((cx - px[0]) ** 2 + (cy - px[1]) ** 2) ** 0.5
        inside = b[0] - 1 <= px[0] <= b[2] + 1 and b[1] - 1 <= px[1] <= b[3] + 1
        key = (0 if inside else 1, d, -c[2])
        if best_key is None or key < best_key:
            best_key = key
            best = c
    return best, best_key


def object_from_pixel(px, prompts, max_area, max_extent, label):
    """World points of the object seen at image pixel px (front camera)."""
    cands = segment_all(prompts)
    tried = []
    c, key = pick_by_pixel(cands, px, max_area)
    if c is not None and key[1] < 15.0:
        pts = cloud_points(c[0])
        ext = extent_xy(pts)
        log(label, "text-candidate", c[3], [round(v, 1) for v in c[1]], "key", [round(k, 2) for k in key], "pts", len(pts), "ext", ext)
        if len(pts) >= 5 and ext < max_extent:
            return pts, "text"
        tried.append("text-bad")
    # point prompt fallback; try (x, y) and then (y, x) ordering
    for order in ((px[0], px[1]), (px[1], px[0])):
        try:
            s = segment_points("front", [[float(order[0]), float(order[1])]])
        except Exception as exc:
            log(label, "segment_points failed", exc)
            continue
        lst = seg_list(s)
        for cc in lst[:3]:
            b = cc[1]
            if b is not None:
                inside = b[0] - 2 <= px[0] <= b[2] + 2 and b[1] - 2 <= px[1] <= b[3] + 2
                if not inside:
                    continue
            pts = cloud_points(cc[0])
            ext = extent_xy(pts)
            log(label, "point-candidate", order, b, "pts", len(pts), "ext", ext)
            if len(pts) >= 5 and ext < max_extent:
                return pts, "points"
    return [], "none"


def solve3(m, r):
    # Cramer's rule for 3x3
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if abs(d) < 1e-12:
        return None
    out = []
    for col in range(3):
        mm = [list(row) for row in m]
        for rr in range(3):
            mm[rr][col] = r[rr]
        out.append(det(mm) / d)
    return out


def affine_from_candidates(prompts, px):
    cands = segment_all(prompts)
    rows = []
    for c in cands:
        if c[1] is None:
            continue
        pts = cloud_points(c[0])
        if len(pts) < 5 or extent_xy(pts) > 0.1:
            continue
        u, v = box_center(c[1])
        w = median_xyz(pts)
        rows.append((u, v, w[0], w[1]))
    if len(rows) < 3:
        return None
    ata = [[0.0] * 3 for k in range(3)]
    atx = [0.0] * 3
    aty = [0.0] * 3
    for u, v, x, y in rows:
        a = (u, v, 1.0)
        for i in range(3):
            for j in range(3):
                ata[i][j] += a[i] * a[j]
            atx[i] += a[i] * x
            aty[i] += a[i] * y
    cx = solve3(ata, atx)
    cy = solve3(ata, aty)
    if cx is None or cy is None:
        return None
    return (cx[0] * px[0] + cx[1] * px[1] + cx[2], cy[0] * px[0] + cy[1] * px[1] + cy[2])


def extent_xy(pts):
    if not pts:
        return 99.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))


# ---------------- pose helpers ----------------

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def qrot(q, v):
    w, x, y, z = q
    p = (0.0, v[0], v[1], v[2])
    qc = (w, -x, -y, -z)
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def qyaw(deg):
    a = math.radians(deg) * 0.5
    return (math.cos(a), 0.0, 0.0, math.sin(a))


def cube_yaw_deg(pts, top_z):
    top = [p for p in pts if p[2] > top_z - 0.008]
    if len(top) < 6:
        top = pts
    if len(top) < 6:
        return 0.0
    mx = sum(p[0] for p in top) / len(top)
    my = sum(p[1] for p in top) / len(top)
    best = 0.0
    best_area = None
    for k in range(30):
        ang = k * 3.0
        c = math.cos(math.radians(ang))
        s = math.sin(math.radians(ang))
        us = [(p[0] - mx) * c + (p[1] - my) * s for p in top]
        vs = [-(p[0] - mx) * s + (p[1] - my) * c for p in top]
        area = (quantile(us, 0.97) - quantile(us, 0.03)) * (quantile(vs, 0.97) - quantile(vs, 0.03))
        if best_area is None or area < best_area:
            best_area = area
            best = ang
    return best


def wrap90(a):
    while a >= 90.0:
        a -= 180.0
    while a < -90.0:
        a += 180.0
    return a


def make_pose(xyz, q):
    return Pose((float(xyz[0]), float(xyz[1]), float(xyz[2])), (float(q[0]), float(q[1]), float(q[2]), float(q[3])), BASE)


def go(xyz, q, tol, steps, label):
    res = None
    for attempt in range(2):
        try:
            res = move_to_pose(make_pose(xyz, q), tolerance=tol, max_steps=steps)
        except Exception as exc:
            log("move", label, "exception", exc)
            return False
        nexec = -1
        try:
            nexec = int(res.steps_executed)
        except Exception:
            nexec = -1
        okk = False
        try:
            okk = bool(res.ok)
        except Exception:
            okk = False
        if okk or nexec != 0:
            break
        err = ""
        try:
            err = str(res.error)[:300]
        except Exception:
            pass
        log("move", label, "not executed; retry with more steps", err)
        steps = steps * 3
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    st = "?"
    try:
        st = str(res.status)
    except Exception:
        pass
    n = "?"
    try:
        n = res.steps_executed
    except Exception:
        pass
    log("move", label, [round(v, 3) for v in xyz], "ok", ok, "status", st, "steps", n)
    return ok


def gripper_value():
    st = get_robot_state()
    for name in ("gripper_positions", "grippers", "gripper"):
        try:
            if name == "gripper_positions":
                g = st.gripper_positions
            elif name == "grippers":
                g = st.grippers
            else:
                g = st.gripper
        except Exception:
            continue
        try:
            v = g["primary"]
        except Exception:
            v = g
        try:
            return float(v)
        except Exception:
            pass
        try:
            return float(v[0])
        except Exception:
            pass
        try:
            return float(v.position)
        except Exception:
            pass
    return None


def ee_pose():
    try:
        st = get_robot_state()
        p = st.end_effector_poses["primary"]
        try:
            log("ee frame", str(p.frame))
        except Exception:
            pass
        return [float(v) for v in p.position], [float(v) for v in p.quaternion_wxyz]
    except Exception as exc:
        log("ee pose read failed", exc)
        return None, [0.0, 1.0, 0.0, 0.0]


def ik_ok(xyz, q):
    try:
        r = solve_ik(make_pose(xyz, q))
        return bool(r.ok)
    except Exception as exc:
        log("solve_ik exception", exc)
        return True


def safe_call(fn, label):
    try:
        r = fn()
        try:
            log(label, "ok", r.ok, "steps", r.steps_executed)
        except Exception:
            pass
        return r
    except Exception as exc:
        log(label, "exception", exc)
        return None


# ===================== main =====================

ctx = get_task_context()
LANG = str(ctx.language)
COLOR, BEFORE, WHICH = parse_language(LANG)
report["language"] = LANG
report["color"] = COLOR
report["before"] = BEFORE
log("language:", LANG, "| color", COLOR, "| before", BEFORE)

STATE0 = get_robot_state()
BASE = STATE0.base_frame
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:600])
except Exception as exc:
    log("controller metadata failed", exc)

# ---------- video analysis ----------
target_px = None
cube_px = None
info = {}
try:
    video = cam_robomme.get_conditioning_video()
    try:
        log("video keys:", list(video.keys())[:20])
    except Exception:
        pass
    try:
        log("video item0:", str(video[0])[:300])
    except Exception:
        pass
    try:
        log("video frames item0:", str(video.frames[0])[:300])
    except Exception:
        pass
    try:
        log("video len:", len(video))
    except Exception:
        log("video has no len")
    rv = resolve_video(video)
    if rv is None:
        log("could not resolve video frames")
        report["video"] = "unresolved"
    else:
        seq, sp, ip, n = rv
        VID["seq"] = seq
        VID["ip"] = ip
        VID["scale"] = 1.0
        probe = vid_full(n - 1)
        mx = 0.0
        for row in probe[::16]:
            for px in row[::16]:
                mx = max(mx, float(px[0]), float(px[1]), float(px[2]))
        if mx <= 1.5:
            VID["scale"] = 255.0
        else:
            VID["float"] = str(probe[0][0][0]).find(".") >= 0
        report["video"] = {"seq_path": sp, "img_path": ip, "n": n, "max": mx, "hw": [len(probe), len(probe[0])]}
        log("video resolved", report["video"])
        info, k = run_analysis(n, vid_full, vid_sub, vid_crop, LANG)
        log("video info:", info)
        report["video_info"] = {"slots": info.get("slots"), "visits": info.get("visits"), "press": info.get("press"),
                                "ring": info.get("ring"), "button": info.get("button"), "chosen": info.get("chosen_visit"),
                                "windows": len(info.get("events", [])), "target_slot": k, "cube_last": info.get("cube_last")}
        if k is not None:
            s = info["slots"][k]
            target_px = (s[0], s[1])
        if info.get("cube_last"):
            cube_px = (info["cube_last"][0], info["cube_last"][1])
except Exception as exc:
    log("video analysis exception", exc)
    report["video_error"] = str(exc)

log("target_px", target_px, "cube_px", cube_px)
report["target_px"] = target_px
report["cube_px"] = cube_px

# ---------- localize cube ----------
cube_prompts = [str(COLOR) + " cube", str(COLOR) + " block"]
cube_pts = []
if cube_px is not None:
    cube_pts, how = object_from_pixel(cube_px, cube_prompts, 2500.0, 0.09, "cube")
    report["cube_how"] = how
if len(cube_pts) < 8:
    found = None
    for pr in cube_prompts:
        try:
            lo = localize_object(pr, camera_name="front", target_frame=BASE)
            if lo.ok:
                pts = cloud_points(lo.segmentation)
                if len(pts) >= 8:
                    found = pts
                    break
        except Exception as exc:
            log("localize cube failed", exc)
    if found is not None:
        cube_pts = found
        report["cube_how"] = "localize"
if len(cube_pts) < 8:
    raise ValueError("cube not localized")

cube_top = quantile([p[2] for p in cube_pts], 0.9)
cube_top_pts = [p for p in cube_pts if p[2] > cube_top - 0.004]
if len(cube_top_pts) >= 5:
    cube_c = median_xyz(cube_top_pts)
else:
    cube_c = median_xyz(cube_pts)
log("cube center", cube_c, "top", cube_top, "n", len(cube_pts))

# ---------- localize target ----------
RING = ring_colour_name(info.get("ring"))
target_prompts = [RING + " target", RING + " and white bullseye target", "round target", "bullseye target"]
log("ring colour", RING, info.get("ring"))
target_pts = []
if target_px is not None:
    target_pts, how = object_from_pixel(target_px, target_prompts, 3000.0, 0.12, "target")
    report["target_how"] = how
    if len(target_pts) < 5:
        est = affine_from_candidates(target_prompts + cube_prompts, target_px)
        if est is not None:
            log("target from affine pixel->xy map", est)
            target_pts = [(est[0], est[1], quantile([p[2] for p in cube_pts], 0.03))] * 8
            report["target_how"] = "affine"
if len(target_pts) < 5:
    # no video answer: fall back to best text candidate (guess)
    cands = segment_all(target_prompts[:1])
    for c in cands:
        pts = cloud_points(c[0])
        if len(pts) >= 8 and extent_xy(pts) < 0.12:
            target_pts = pts
            report["target_how"] = "guess"
            break
if len(target_pts) < 5:
    raise ValueError("target not localized")
tgt_c = median_xyz(target_pts)
table_z = quantile([p[2] for p in target_pts], 0.5)
log("target center", tgt_c, "table_z", table_z)
report["target_xyz"] = [round(v, 4) for v in tgt_c]
report["cube_xyz"] = [round(v, 4) for v in cube_c]

# ---------- grasp geometry ----------
cube_bottom = quantile([p[2] for p in cube_pts], 0.03)
if cube_bottom > table_z + 0.01 or cube_bottom < table_z - 0.03:
    cube_bottom = table_z - 0.005
cube_h = max(0.02, min(0.08, cube_top - cube_bottom))
grasp_z = cube_bottom + 0.5 * cube_h
grasp_z = max(grasp_z, cube_bottom + 0.012)
log("cube height", cube_h, "bottom", cube_bottom, "grasp_z", grasp_z)

pos0, q_home = ee_pose()
log("home ee", pos0, q_home)

yaw0 = cube_yaw_deg(cube_pts, cube_top)
# other cubes as obstacles for the fingers
others = []
try:
    oc = segment_all(["cube"])
    for c in oc:
        if c[1] is None:
            continue
        pts = cloud_points(c[0])
        if len(pts) < 5 or extent_xy(pts) > 0.09:
            continue
        cc = median_xyz(pts)
        if ((cc[0] - cube_c[0]) ** 2 + (cc[1] - cube_c[1]) ** 2) ** 0.5 > 0.025:
            others.append(cc)
except Exception as exc:
    log("other cubes failed", exc)
log("other cubes", others)

yaw_cands = []
for extra in (0.0, 90.0):
    yaw = wrap90(yaw0 + extra)
    for flip in (0.0,):
        q = qmul(qyaw(yaw), q_home)
        axis = qrot(q, (0.0, 1.0, 0.0))
        nrm = (axis[0] ** 2 + axis[1] ** 2) ** 0.5
        if nrm < 1e-6:
            continue
        ax = (axis[0] / nrm, axis[1] / nrm)
        clear = 1.0
        for o in others:
            for sgn in (1.0, -1.0):
                fx = cube_c[0] + sgn * ax[0] * 0.04
                fy = cube_c[1] + sgn * ax[1] * 0.04
                d = ((fx - o[0]) ** 2 + (fy - o[1]) ** 2) ** 0.5
                clear = min(clear, d)
        score = min(clear, 0.05) * 10.0 - abs(yaw) / 900.0
        log("grasp yaw cand", yaw, "clear", round(clear, 3), "score", round(score, 4))
        yaw_cands.append((score, yaw, q))
yaw_cands.sort()
yaw_cands.reverse()
q_grasp = q_home
for score, yaw, q in yaw_cands:
    g_ok = ik_ok((cube_c[0], cube_c[1], grasp_z), q)
    p_ok = ik_ok((tgt_c[0], tgt_c[1], grasp_z + 0.01), q)
    log("ik check yaw", yaw, g_ok, p_ok)
    if g_ok and p_ok:
        q_grasp = q
        report["grasp_yaw"] = yaw
        break

# ---------- pick ----------
hover = table_z + 0.13
safe_call(open_gripper, "open")
gv_open = gripper_value()
log("gripper open value", gv_open)
cx = cube_c[0]
cy = cube_c[1]
go((cx, cy, hover), q_grasp, 0.02, 200, "pre-grasp")
go((cx, cy, grasp_z), q_grasp, 0.008, 150, "grasp")
safe_call(close_gripper, "close")
gv = gripper_value()
log("gripper after close", gv)
go((cx, cy, hover), q_grasp, 0.02, 150, "lift")
gv2 = gripper_value()
log("gripper after lift", gv2)
report["gripper_after_lift"] = gv2

held = True
if gv2 is not None and gv_open is not None and gv_open > 0:
    if gv2 < 0.12 * gv_open:
        held = False
if not held:
    log("grasp appears empty; retrying once")
    safe_call(open_gripper, "open")
    pts2 = []
    for pr in cube_prompts:
        try:
            lo = localize_object(pr, camera_name="front", target_frame=BASE)
            if lo.ok:
                pts2 = cloud_points(lo.segmentation)
                if len(pts2) >= 8:
                    break
        except Exception:
            pass
    if len(pts2) >= 8:
        c2 = median_xyz(pts2)
        cx = c2[0]
        cy = c2[1]
    go((cx, cy, grasp_z + 0.04), q_grasp, 0.012, 150, "re-approach")
    go((cx, cy, grasp_z - 0.003), q_grasp, 0.008, 120, "re-grasp")
    safe_call(close_gripper, "close")
    go((cx, cy, hover), q_grasp, 0.02, 150, "re-lift")
    report["regrasp"] = True

# ---------- place ----------
tx = tgt_c[0]
ty = tgt_c[1]
go((tx, ty, hover), q_grasp, 0.015, 200, "above-target")
place_z = max(table_z, cube_bottom) + (grasp_z - cube_bottom) + 0.006
go((tx, ty, place_z), q_grasp, 0.01, 150, "place")
safe_call(open_gripper, "open")
go((tx, ty, place_z + 0.08), q_grasp, 0.03, 100, "retreat")

report["done"] = True
result = report
