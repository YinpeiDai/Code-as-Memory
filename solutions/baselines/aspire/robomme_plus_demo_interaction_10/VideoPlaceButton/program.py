import math

# Pure-python video analysis helpers (no imports except math). Pasted into the program.
# Frames are nested lists rows[y][x] = [r, g, b].
# v01: ring colours are estimated at runtime (flat-shaded colour pair with most adjacencies),
# and target swaps are detected over the WHOLE video (they happen at any time, not only at the end).


def ckey(p):
    return (int(p[0]) << 16) | (int(p[1]) << 8) | int(p[2])


def kdec(k):
    return (k >> 16, (k >> 8) & 255, k & 255)


def l1(p, c):
    return abs(p[0] - c[0]) + abs(p[1] - c[1]) + abs(p[2] - c[2])


def estimate_ring_colors(frames):
    """Bullseye targets are flat-shaded two-colour discs: the pair of exact colours that touch most."""
    adj = {}
    for frame in frames:
        h = len(frame)
        w = len(frame[0])
        keys = [[ckey(px) for px in row] for row in frame]
        counts = {}
        for row in keys:
            for k in row:
                counts[k] = counts.get(k, 0) + 1
        items = [(v, k) for k, v in counts.items() if v >= 15]
        items.sort()
        items.reverse()
        top = set(k for v, k in items[:40])
        for y in range(h):
            row = keys[y]
            nxt = keys[y + 1] if y + 1 < h else None
            for x in range(w):
                a = row[x]
                if a not in top:
                    continue
                if x + 1 < w:
                    b = row[x + 1]
                    if b != a and b in top:
                        kk = (min(a, b), max(a, b))
                        adj[kk] = adj.get(kk, 0) + 1
                if nxt is not None:
                    b = nxt[x]
                    if b != a and b in top:
                        kk = (min(a, b), max(a, b))
                        adj[kk] = adj.get(kk, 0) + 1
    if not adj:
        return None
    best = None
    for kk, v in adj.items():
        if best is None or v > best[0]:
            best = (v, kk)
    a = kdec(best[1][0])
    b = kdec(best[1][1])
    sat_a = max(a) - min(a)
    sat_b = max(b) - min(b)
    if sat_a >= sat_b:
        ring, light = a, b
    else:
        ring, light = b, a
    return {"ring": ring, "light": light, "adj": best[0]}


def cube_color_test(color, ring=None):
    if color == "red":
        def base(p):
            return p[0] > 90 and p[1] * 2.5 < p[0] and p[2] * 2.5 < p[0]
    elif color == "green":
        def base(p):
            return p[1] > 90 and p[0] * 2.0 < p[1] and p[2] * 2.0 < p[1]
    elif color == "blue":
        def base(p):
            return p[2] > 90 and p[0] * 2.5 < p[2] and p[1] * 2.5 < p[2]
    elif color == "yellow":
        def base(p):
            return p[0] > 120 and p[1] > 120 and p[2] * 2.5 < min(p[0], p[1])
    else:
        def base(p):
            return False
    if ring is None:
        return base

    def test(p):
        return base(p) and l1(p, ring) > 40
    return test


def components(mask_pts):
    # mask_pts: set of (x, y). 4-connected components -> list of (cx, cy, n, pts)
    remaining = set(mask_pts)
    out = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        pts = [seed]
        while stack:
            x, y = stack.pop()
            for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if q in remaining:
                    remaining.remove(q)
                    stack.append(q)
                    pts.append(q)
        sx = 0.0
        sy = 0.0
        for q in pts:
            sx += q[0]
            sy += q[1]
        out.append((sx / len(pts), sy / len(pts), len(pts), pts))
    return out


def group_components(comps, radius):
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
            if dx * dx + dy * dy < radius * radius:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def find_discs(frame, ring_test, sc=1.0, singles=True):
    # Target discs = groups of concentric ring-coloured components (outer ring, mid ring, dot).
    h = len(frame)
    w = len(frame[0])
    pts = set()
    for y in range(h):
        row = frame[y]
        for x in range(w):
            if ring_test(row[x]):
                pts.add((x, y))
    comps = [c for c in components(pts) if c[2] >= 3]
    groups = group_components(comps, 2.5 * sc)
    discs = []
    for members in groups:
        total = sum(comps[i][2] for i in members)
        if len(members) >= 2 and total >= 20 * sc * sc:
            cx = sum(comps[i][0] for i in members) / len(members)
            cy = sum(comps[i][1] for i in members) / len(members)
            big = max(comps[i][2] for i in members)
            discs.append([cx, cy, total, big, len(members)])
    for members in groups:
        if singles and len(members) == 1:
            c = comps[members[0]]
            if c[2] >= 60 * sc * sc:
                far = True
                for d in discs:
                    if (d[0] - c[0]) ** 2 + (d[1] - c[1]) ** 2 < (12 * sc) ** 2:
                        far = False
                if far:
                    discs.append([c[0], c[1], c[2], c[2], 1])
    discs.sort()
    return discs


def cube_centroid(frame, test, stride=2, box=None):
    h = len(frame)
    w = len(frame[0])
    x0, y0, x1, y1 = 0, 0, w, h
    if box is not None:
        x0 = max(0, int(box[0]))
        y0 = max(0, int(box[1]))
        x1 = min(w, int(box[2]))
        y1 = min(h, int(box[3]))
    sx = 0.0
    sy = 0.0
    n = 0
    for y in range(y0, y1, stride):
        row = frame[y]
        for x in range(x0, x1, stride):
            if test(row[x]):
                sx += x
                sy += y
                n += 1
    if n == 0:
        return None
    return (sx / n, sy / n, n)


def cube_components(frame, test):
    h = len(frame)
    w = len(frame[0])
    pts = set()
    for y in range(h):
        row = frame[y]
        for x in range(w):
            if test(row[x]):
                pts.add((x, y))
    comps = components(pts)
    keyed = [(-c[2], k) for k, c in enumerate(comps)]
    keyed.sort()
    comps = [comps[k] for (negsize, k) in keyed]
    return comps


def ring_blobs(fr, x0, y0, ring_test, sc):
    """Ring-coloured blobs in a 2x-subsampled crop whose origin is (x0, y0) in full-res pixels."""
    pts = set()
    for yy in range(len(fr)):
        row = fr[yy]
        for xx in range(len(row)):
            if ring_test(row[xx]):
                pts.add((xx, yy))
    comps = components(pts)
    comps = [(x0 + 2.0 * c[0], y0 + 2.0 * c[1], c[2]) for c in comps]
    groups = group_components(comps, 6.0 * sc)
    out = []
    for members in groups:
        tot = sum(comps[i][2] for i in members)
        if tot < 4:
            continue
        cx = sum(comps[i][0] * comps[i][2] for i in members) / tot
        cy = sum(comps[i][1] * comps[i][2] for i in members) / tot
        out.append((cx, cy, tot))
    return out


def detect_swaps(n, subcrop, slots, ring_test, sc, fstep, gap):
    """Swaps: two discs orbit the midpoint of their two slots, diametrically opposite each other,
    and both slots are empty meanwhile. A swap event of pair (a, b) = a maximal run of scanned frames in
    which both slots are empty, containing >= 2 frames with an off-slot blob pair centred on the pair's
    midpoint and a consistent rotation. Returns list of (t_start, t_end, a, b, 1, n_dets, rot)."""
    ns = len(slots)
    if ns < 2:
        return [], {}
    maxd = 0.0
    pairs = []
    for a in range(ns):
        for b in range(a + 1, ns):
            dx = slots[a][0] - slots[b][0]
            dy = slots[a][1] - slots[b][1]
            d = (dx * dx + dy * dy) ** 0.5
            maxd = max(maxd, d)
            pairs.append((a, b, (slots[a][0] + slots[b][0]) * 0.5, (slots[a][1] + slots[b][1]) * 0.5, d))
    min_sep = min(p[4] for p in pairs)
    off_r = max(3.0 * sc, min(6.0 * sc, 0.25 * min_sep))
    slot_r = max(3.0 * sc, min(7.0 * sc, 0.3 * min_sep))
    marg = 0.55 * maxd + 8.0 * sc
    bx0 = int(max(0, min(s[0] for s in slots) - marg)) // 2 * 2
    by0 = int(max(0, min(s[1] for s in slots) - marg)) // 2 * 2
    bx1 = int(max(s[0] for s in slots) + marg) + 2
    by1 = int(max(s[1] for s in slots) + marg) + 2
    # sub-sampled pixel offsets of each slot disk inside the crop
    slot_px = []
    for s in slots:
        lst = []
        cx = (s[0] - bx0) / 2.0
        cy = (s[1] - by0) / 2.0
        rr = slot_r / 2.0
        for yy in range(int(cy - rr) - 1, int(cy + rr) + 2):
            for xx in range(int(cx - rr) - 1, int(cx + rr) + 2):
                if yy >= 0 and xx >= 0 and (xx - cx) ** 2 + (yy - cy) ** 2 <= rr * rr:
                    lst.append((xx, yy))
        slot_px.append(lst)
    frames_i = []
    occ = []
    dets = []
    for i in range(0, n, fstep):
        fr = subcrop(i, bx0, by0, bx1, by1)
        hh = len(fr)
        ww = len(fr[0]) if hh else 0
        cnt = []
        for lst in slot_px:
            c = 0
            for (xx, yy) in lst:
                if yy < hh and xx < ww and ring_test(fr[yy][xx]):
                    c += 1
            cnt.append(c)
        frames_i.append(i)
        occ.append(cnt)
        blobs = ring_blobs(fr, bx0, by0, ring_test, sc)
        off = []
        for bl in blobs:
            dmin = 1e9
            for s in slots:
                dd = ((bl[0] - s[0]) ** 2 + (bl[1] - s[1]) ** 2) ** 0.5
                dmin = min(dmin, dd)
            if dmin > off_r:
                off.append(bl)
        fd = []
        for u in range(len(off)):
            for v in range(u + 1, len(off)):
                p = off[u]
                q = off[v]
                mx = (p[0] + q[0]) * 0.5
                my = (p[1] + q[1]) * 0.5
                dpq = ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5
                for (a, b, pmx, pmy, d) in pairs:
                    tol = max(4.0 * sc, 0.12 * d)
                    dm = ((mx - pmx) ** 2 + (my - pmy) ** 2) ** 0.5
                    if dm < tol and 0.45 * d < dpq < 1.7 * d:
                        ang = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
                        fd.append((a, b, ang, dm / d))
        dets.append(fd)
    nf = len(frames_i)
    # reference occupancy: a high quantile of each slot's count over the video
    ref = []
    for si in range(ns):
        vals = sorted(occ[k][si] for k in range(nf))
        ref.append(max(1, vals[int(0.9 * (nf - 1))]))
    empty = [[occ[k][si] <= 0.2 * ref[si] for si in range(ns)] for k in range(nf)]
    events = []
    for (a, b, pmx, pmy, d) in pairs:
        k = 0
        while k < nf:
            if not (empty[k][a] and empty[k][b]):
                k += 1
                continue
            k0 = k
            miss = 0
            k1 = k
            while k < nf:
                if empty[k][a] and empty[k][b]:
                    k1 = k
                    miss = 0
                else:
                    miss += 1
                    if miss > 1:
                        break
                k += 1
            nd = 0
            esum = 0.0
            rot = 0.0
            last = None
            for kk in range(k0, k1 + 1):
                angs = [ang for (aa, bb, ang, er) in dets[kk] if aa == a and bb == b]
                if not angs:
                    continue
                errs = [er for (aa, bb, ang2, er) in dets[kk] if aa == a and bb == b]
                esum += min(errs)
                nd += 1
                ang = angs[0]
                if last is not None:
                    best = None
                    for cand in angs:
                        da = cand - last
                        while da > 90.0:
                            da -= 180.0
                        while da < -90.0:
                            da += 180.0
                        if best is None or abs(da) < abs(best):
                            best = da
                            ang = cand
                    rot += best
                last = ang
            if nd >= 2 and abs(rot) >= 45.0:
                events.append((frames_i[k0], frames_i[k1], a, b, 1, nd, round(rot, 1), round(esum / nd, 4)))
            k = k1 + 1
    # conflicting events (overlapping in time, sharing a slot): keep the best midpoint fit
    dec = [(ev[7], -ev[5], ev) for ev in events]
    dec.sort()
    events = [x[2] for x in dec]
    kept = []
    dropped = []
    for ev in events:
        clash = False
        for kv in kept:
            ov = min(ev[1], kv[1]) - max(ev[0], kv[0])
            short = max(1, min(ev[1] - ev[0], kv[1] - kv[0]))
            share = ev[2] in (kv[2], kv[3]) or ev[3] in (kv[2], kv[3])
            if share and ov >= 0.5 * short:
                clash = True
                break
        if clash:
            dropped.append(ev)
        else:
            kept.append(ev)
    events = kept
    events.sort()
    diag = {"box": [bx0, by0, bx1, by1], "off_r": round(off_r, 2), "slot_r": round(slot_r, 2),
            "scanned": nf, "ref": ref, "dropped": dropped}
    return events, diag


def analyze_video(nframes, full, sub, subcrop, color):
    """full(i) -> nested list frame; sub(i) -> 2x-subsampled frame; subcrop(i,x0,y0,x1,y1) -> 2x-subsampled crop."""
    info = {}
    n = nframes
    last = full(n - 1)
    h = len(last)
    w = len(last[0])
    info["hw"] = [h, w]
    sc = w / 256.0
    rc = estimate_ring_colors([last])
    info["ring_colors"] = rc
    if rc is not None:
        # A bullseye has two flat colours. Track the saturated one unless it blends with the
        # table/robot (its pixel count then explodes relative to the other ring colour).
        cnt_r = 0
        cnt_l = 0
        for row in last:
            for p in row:
                if l1(p, rc["ring"]) <= 20:
                    cnt_r += 1
                if l1(p, rc["light"]) <= 20:
                    cnt_l += 1
        rc["count_ring"] = cnt_r
        rc["count_light"] = cnt_l
        if cnt_l >= 30 and cnt_r > 3 * cnt_l:
            rc["tracked"] = "light"
            ring = rc["light"]
        else:
            rc["tracked"] = "ring"
            ring = rc["ring"]

        def ring_test(p):
            return abs(p[0] - ring[0]) + abs(p[1] - ring[1]) + abs(p[2] - ring[2]) <= 20
    else:
        ring = None

        def ring_test(p):
            return p[2] > 150 and p[0] > 120 and p[1] < p[0] - 30 and p[1] < p[2] - 30
    discs = find_discs(last, ring_test, sc, rc is None or rc.get("tracked") != "light")
    if len(discs) < 2 and rc is not None:
        # colour estimate failed: fall back to the classic purple rings
        def ring_test(p):
            return p[2] > 150 and p[0] > 120 and p[1] < p[0] - 30 and p[1] < p[2] - 30
        ring = None
        discs = find_discs(last, ring_test, sc)
        info["ring_fallback"] = True
    info["slots"] = [[round(d[0], 1), round(d[1], 1), d[2]] for d in discs]
    if len(discs) == 0:
        info["error"] = "no discs"
        return info
    slots = [(d[0], d[1]) for d in discs]
    min_sep = 1e9
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            dd = ((slots[i][0] - slots[j][0]) ** 2 + (slots[i][1] - slots[j][1]) ** 2) ** 0.5
            min_sep = min(min_sep, dd)
    test = cube_color_test(color, ring)
    comps = cube_components(last, test)
    if comps:
        info["cube_last"] = [round(comps[0][0], 1), round(comps[0][1], 1), comps[0][2]]
    # --- cube trajectory on 2x-subsampled frames ---
    rate = min(1.0, n / 750.0)
    info["rate"] = round(rate, 3)
    fstep = 2
    if n > 1200:
        fstep = 3
    if rate < 0.55:
        fstep = 1
    traj = []
    for i in range(0, n, fstep):
        fr = sub(i)
        c = cube_centroid(fr, test, 1)
        if c is not None:
            c = (c[0] * 2.0, c[1] * 2.0, c[2])
        traj.append((i, c))
    ref_n = 0
    for i, c in traj[:5]:
        if c is not None:
            ref_n = max(ref_n, c[2])
    if comps:
        ref_n = max(ref_n, comps[0][2] / 4.0)
    visit_r = min(10.0 * sc, 0.45 * min_sep) if min_sep < 1e8 else 10.0 * sc
    runs = []
    prev = None
    for i, c in traj:
        ok = c is not None and c[2] >= 0.5 * ref_n
        k = -1
        if ok and prev is not None:
            moved = ((c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2) ** 0.5
            if moved < 1.0 * sc:
                best = -1
                bd = 1e9
                for si in range(len(slots)):
                    dd = ((c[0] - slots[si][0]) ** 2 + (c[1] + 2.0 * sc - slots[si][1]) ** 2) ** 0.5
                    if dd < bd:
                        bd = dd
                        best = si
                if bd < visit_r:
                    k = best
        if ok:
            prev = c
        if k >= 0:
            if runs and runs[-1][0] == k and i - runs[-1][2] <= max(3, int(30 * rate)):
                runs[-1][2] = i
                runs[-1][3] += 1
            else:
                runs.append([k, i, i, 1])
    min_run = max(2, int(4 * rate * 2.0 / fstep + 0.5))
    runs = [r for r in runs if r[3] >= min_run]
    visits = []
    for r in runs:
        if visits and visits[-1][0] == r[0]:
            visits[-1][2] = r[2]
            visits[-1][3] += r[3]
        else:
            visits.append(list(r))
    info["visits"] = visits
    # --- swaps over the whole video ---
    sstep = 2 if n > 400 else 1
    gap = max(2 * sstep, int(6 * rate) + sstep)
    swaps, diag = detect_swaps(n, subcrop, slots, ring_test, sc, sstep, gap)
    info["swap_diag"] = diag
    info["swaps"] = swaps
    return info


def resolve_target(info, before, last=False):
    visits = info.get("visits", [])
    if len(visits) == 0:
        return None
    if before:
        k = visits[0][0]
        tv = visits[0][1]
    elif last and len(visits) >= 2:
        k = visits[-1][0]
        tv = visits[-1][1]
    else:
        if len(visits) >= 2:
            k = visits[1][0]
            tv = visits[1][1]
        else:
            k = visits[0][0]
            tv = visits[0][1]
    for ev in info.get("swaps", []):
        t0, t1, a, b, half = ev[0], ev[1], ev[2], ev[3], ev[4]
        if t0 > tv and half % 2 == 1:
            if k == a:
                k = b
            elif k == b:
                k = a
    return k

# ---------------------------------------------------------------------------
# Program body (appended after vidlib helpers). Only `import math` allowed.
# ---------------------------------------------------------------------------

report = {"version": "v04"}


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
        elif mode == "subcrop":
            out = img[box[1]:box[3]:2, box[0]:box[2]:2].tolist()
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
        elif mode == "subcrop":
            out = generic_rows(img, range(box[1], min(h, box[3]), 2), range(box[0], min(w, box[2]), 2))
        else:
            out = generic_rows(img, range(h), range(w))
    if scale != 1.0:
        out = [[[px[0] * scale, px[1] * scale, px[2] * scale] for px in row] for row in out]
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


def vid_subcrop(i, x0, y0, x1, y1):
    return to_nested(vid_img(i), "subcrop", (x0, y0, x1, y1), VID["scale"])


# ---------------- language ----------------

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
    if t.find("before the button") >= 0 or t.find("before pressing") >= 0:
        before = True
    elif t.find("after the button") >= 0 or t.find("after pressing") >= 0:
        before = False
    elif t.find("before") >= 0 and t.find("after") < 0:
        before = True
    last = False
    for kw in ("last placed", "last put", "finally placed", "most recently placed", "last time"):
        if t.find(kw) >= 0:
            last = True
    return color, before, last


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
COLOR, BEFORE, LAST = parse_language(LANG)
report["language"] = LANG
report["color"] = COLOR
report["before"] = BEFORE
report["last"] = LAST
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
        report["video"] = {"seq_path": sp, "img_path": ip, "n": n, "max": mx, "hw": [len(probe), len(probe[0])]}
        log("video resolved", report["video"])
        info = analyze_video(n, vid_full, vid_sub, vid_subcrop, COLOR)
        log("video info:", info)
        report["video_info"] = {"slots": info.get("slots"), "visits": info.get("visits"), "swaps": info.get("swaps"),
                                "ring_colors": info.get("ring_colors"), "ring_fallback": info.get("ring_fallback"),
                                "swap_diag": info.get("swap_diag"), "cube_last": info.get("cube_last")}
        k = resolve_target(info, BEFORE, LAST)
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
target_prompts = ["round target", "bullseye target", "purple target"]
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
