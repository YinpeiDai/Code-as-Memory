"""Target-swap tracking and video analysis for VideoPlaceOrder (helpers only)."""

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
            "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6, "7th": 7, "8th": 8}
COLORS = ("red", "green", "blue")
PLACE_BIAS = 0.011     # purple-blob centres sit ~1 cm toward the front camera (visible disc rim)


def _parse_goal(goal):
    text = str(goal or "").lower().replace(",", " ").replace(".", " ")
    words = text.split()
    color = None
    for w in words:
        if w in COLORS:
            color = w
            break
    k = None
    for i, w in enumerate(words):
        if w in ORDINALS and i + 1 < len(words) and words[i + 1].startswith("target"):
            k = ORDINALS[w]
    if k is None:
        for w in words:
            if w in ORDINALS:
                k = ORDINALS[w]
                break
    if k is None and "last" in words:
        k = -1
    return color, (k if k is not None else 1)


def _get_slots(blob_seq, min_frac=0.3):
    """Rest positions of the targets: blob positions present in a large fraction of frames."""
    pts = []
    nf = 0
    for bl in blob_seq:
        nf += 1
        for b in bl:
            pts.append(b[:2])
    if not pts:
        return np.zeros((0, 2))
    pts = np.array(pts)
    slots = []
    left = np.ones(len(pts), bool)
    while left.any():
        i0 = int(np.flatnonzero(left)[0])
        c = pts[i0]
        for _ in range(5):
            sel = left & (((pts - c) ** 2).sum(1) < 0.015 ** 2)
            if not sel.any():
                break
            c = pts[sel].mean(0)
        sel = left & (((pts - c) ** 2).sum(1) < 0.015 ** 2)
        if sel.sum() > min_frac * nf:
            slots.append([float(c[0]), float(c[1]), int(sel.sum())])
        left = left & ~sel
        left[i0] = False
    slots.sort(key=lambda s: -s[2])
    out = []
    for s in slots:
        if all((s[0] - o[0]) ** 2 + (s[1] - o[1]) ** 2 > 0.045 ** 2 for o in out):
            out.append(s)
    return np.array([[s[0], s[1]] for s in out]).reshape(-1, 2)


def _split_long(segs, hs, max_len):
    """A swap lasts ~30 frames: split longer vote runs at their largest internal gaps."""
    out = []
    todo = list(segs)
    while todo:
        s, last, cnt = todo.pop(0)
        if last - s <= max_len:
            out.append((s, last, cnt))
            continue
        inside = hs[(hs >= s) & (hs <= last)]
        gaps = np.diff(inside)
        if len(gaps) == 0 or gaps.max() <= 1:
            out.append((s, last, cnt))
            continue
        k = int(np.argmax(gaps))
        a = inside[:k + 1]
        b = inside[k + 1:]
        todo.insert(0, (int(b[0]), int(b[-1]), int(len(b))))
        todo.insert(0, (int(a[0]), int(a[-1]), int(len(a))))
    return out


def _swap_events(blob_seq, slots, idx=None, tol=0.015, occ=0.02, gap=10, min_votes=10, min_vacant=0.6):
    """Pairwise target swaps. During a swap the two targets move point-symmetrically about the midpoint of
    their rest slots (path radius varies) and both slots look empty. Returns [start, end, a, b, votes]
    sorted by end frame (frame numbers from idx)."""
    S = len(slots)
    n = len(blob_seq)
    if idx is None:
        idx = list(range(n))
    pairs = [(a, b) for a in range(S) for b in range(a + 1, S)]
    if not pairs or n == 0:
        return []
    mid = np.array([(slots[a] + slots[b]) / 2 for a, b in pairs])
    pa = np.array([p[0] for p in pairs])
    pb = np.array([p[1] for p in pairs])
    hit = np.zeros((n, len(pairs)), bool)
    occ3 = np.zeros((n, S), bool)
    for i in range(n):
        bl = blob_seq[i]
        if not bl:
            continue
        P = np.array([b[:2] for b in bl])
        dsl = np.sqrt(((P[:, None, :] - slots[None, :, :]) ** 2).sum(2))
        occ3[i] = (dsl < 0.03).any(0)
        if len(bl) < 2:
            continue
        moving = dsl.min(1) > occ
        occupied = (dsl < occ).any(0)
        mv = P[moving]
        if len(mv) < 2:
            continue
        free = ~occupied[pa] & ~occupied[pb]
        for j in range(len(mv)):
            for k in range(j + 1, len(mv)):
                m = (mv[j] + mv[k]) / 2
                d = np.linalg.norm(mv[j] - mv[k]) / 2
                hit[i] |= (np.sqrt(((mid - m) ** 2).sum(1)) < tol) & (d > 0.06) & free
    step = max(1, int(round((idx[-1] - idx[0]) / max(1, n - 1)))) if n > 1 else 1
    g = max(2, gap // step)
    mv_need = max(3, min_votes // step)
    runs = []
    for pi in range(len(pairs)):
        hs = np.flatnonzero(hit[:, pi])
        if len(hs) == 0:
            continue
        s = hs[0]
        last = hs[0]
        cnt = 1
        segs = []
        for i in hs[1:]:
            if i - last <= g:
                last = i
                cnt += 1
            else:
                segs.append((s, last, cnt))
                s, last, cnt = i, i, 1
        segs.append((s, last, cnt))
        segs = _split_long(segs, hs, max(4, 36 // step))
        for (s, last, cnt) in segs:
            if cnt < mv_need:
                continue
            w0 = max(0, last - 26 // step)
            a, b = pairs[pi]
            vac = min(1.0 - occ3[w0:last + 1, a].mean(), 1.0 - occ3[w0:last + 1, b].mean())
            if vac < min_vacant:
                continue
            runs.append([int(idx[s]), int(idx[last]), a, b, int(cnt * step)])
    runs.sort(key=lambda r: r[0])
    events = []
    i = 0
    while i < len(runs):
        cl = [runs[i]]
        end = runs[i][1]
        j = i + 1
        while j < len(runs) and runs[j][0] <= end + 2:
            cl.append(runs[j])
            end = max(end, runs[j][1])
            j += 1
        used = set()
        for r in sorted(cl, key=lambda r: -r[4]):
            if r[2] in used or r[3] in used:
                continue
            used.add(r[2])
            used.add(r[3])
            events.append(r)
        i = j
    events.sort(key=lambda r: r[1])
    return events


def _gripper_events(frames, held_of):
    """Grasp / release events from measured finger width and low TCP height. None if state is missing."""
    n = len(frames)
    if n == 0 or getattr(frames[0], "fingers", None) is None or getattr(frames[0], "tcp", None) is None:
        return None
    w = np.array([float(np.mean(np.asarray(f.fingers, float))) for f in frames])
    z = np.array([float(np.asarray(f.tcp, float)[2]) for f in frames])
    out = []
    i = 1
    while i < n:
        if w[i - 1] > 0.03 and w[i] <= 0.03 and z[i] < 0.08:
            j = min(i + 15, n - 1)
            if 0.008 < w[j] < 0.03:
                p = np.asarray(frames[i].tcp, float)
                out.append(["grasp", i, float(p[0]), float(p[1]), held_of(i)])
                i = j
                continue
        if 0.008 < w[i - 1] < 0.03 and w[i] > w[i - 1] + 0.004 and z[i] < 0.08:
            p = np.asarray(frames[i].tcp, float)
            out.append(["release", i, float(p[0]), float(p[1]), None])
            i += 15
            continue
        i += 1
    return out


def _visual_placements(frames, color, cal, slots, stride=3):
    """Fallback without robot state: the goal cube coming to rest on a slot (low, >= 3 samples) after it
    was seen lifted (or on a different slot than the previous rest)."""
    out = []
    cur, run, start = None, 0, None
    lifted = True
    last_slot = None
    for i in range(0, len(frames), stride):
        c = _cube_xyz(frames[i], color, cal)
        s = None
        if c is not None and c[2] > 0.05:
            lifted = True
        if c is not None and c[2] < 0.035 and len(slots):
            d = np.sqrt(((slots - np.array(c[:2])) ** 2).sum(1))
            if d.min() < 0.04:
                s = int(np.argmin(d))
        if s is not None and s == cur:
            run += 1
            if run == 3 and (lifted or s != last_slot):
                out.append(["release", start, float(slots[s][0]), float(slots[s][1]), color])
                lifted = False
                last_slot = s
        else:
            cur, run, start = s, (1 if s is not None else 0), i
        if s is None:
            cur, run = None, 0
    return out


def _replay(slots, events, gev, color):
    """Apply swaps and gripper events in time order. Returns goal-cube placements
    [frame, slot, target_id, held_colour] and the final permutation perm[slot] = target_id."""
    S = len(slots)
    perm = list(range(S))
    holding = None
    placed = []
    timeline = [(e[1] + 0.5, "swap", e) for e in events] + [(g[1], g[0], g) for g in gev]
    timeline.sort(key=lambda q: q[0])
    for tt, kind, ev in timeline:
        if kind == "swap":
            a, b = ev[2], ev[3]
            perm[a], perm[b] = perm[b], perm[a]
        elif kind == "grasp":
            holding = ev[4]
        elif kind == "release":
            if ev[4] is not None:
                holding = ev[4]
            p = np.array([ev[2], ev[3]])
            if S:
                d = np.sqrt(((slots - p) ** 2).sum(1))
                if d.min() < 0.05:
                    s = int(np.argmin(d))
                    if holding is None or color is None or holding == color:
                        placed.append([int(ev[1]), s, perm[s], holding])
            holding = None
    return placed, perm


def _held_of_factory(video, color, cal):
    """Colour of the cube held after grasp at frame i: wrist camera, else front-camera goal cube lifted near TCP."""
    def held(i):
        j = min(i + 15, len(video) - 1)
        col, cnt = _held_color(video[j])
        if col is not None:
            return col
        k = min(i + 40, len(video) - 1)
        if cal is None or color is None:
            return None
        c = _cube_xyz(video[k], color, cal)
        p = np.asarray(video[k].tcp, float)
        if c is not None and c[2] > 0.05 and (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 < 0.04 ** 2:
            return color
        return "other" if c is not None else None
    return held


def _analyze_video(frames, goal):
    color, k = _parse_goal(goal)
    video = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
    cur = frames[-1]
    cal = _calib(cur)
    if cal is None:
        for f in frames:
            cal = _calib(f)
            if cal is not None:
                break
    info = {"color": color, "k": k, "n_video": len(video)}
    if not video or cal is None:
        return info
    n = len(video)
    stride = 1 if n <= 6000 else 2   # ~8.5 ms per frame; full rate keeps more swap votes than stride 2
    idx = list(range(0, n, stride))
    blob_seq = [_blobs(_purple_xy(video[i], cal)) for i in idx]
    slot_src = blob_seq[::max(1, 3 // stride)]
    slots = _get_slots(slot_src)
    info["n_slots"] = int(len(slots))
    if len(slots) == 0:
        return info
    events = _swap_events(blob_seq, slots, idx=idx)
    info["n_swaps"] = len(events)
    gev = _gripper_events(video, _held_of_factory(video, color, cal))
    if gev is None:
        gev = _visual_placements(video, color or "red", cal, slots)
        info["release_source"] = "visual"
    else:
        info["release_source"] = "robot_state"
    placed, perm = _replay(slots, events, gev, color)
    info["placed"] = [[p[0], p[1], p[2]] for p in placed]
    info["slots"] = [[round(float(s[0]), 4), round(float(s[1]), 4)] for s in slots]
    if not placed:
        return info
    kk = k - 1 if k > 0 else len(placed) - 1
    kk = max(0, min(kk, len(placed) - 1))
    tid = placed[kk][2]
    final_slot = perm.index(tid)
    sx, sy = float(slots[final_slot][0]), float(slots[final_slot][1])
    # refine with the current frame's blob, then remove the camera-ward bias
    now = _blobs(_purple_xy(cur, cal))
    for b in now:
        if (b[0] - sx) ** 2 + (b[1] - sy) ** 2 < 0.02 ** 2:
            sx, sy = 0.5 * (sx + b[0]), 0.5 * (sy + b[1])
            break
    K, E = cal
    camc = -E[:, :3].T @ E[:, 3]
    dv = np.array([camc[0] - sx, camc[1] - sy])
    nv = float(np.linalg.norm(dv))
    if nv > 1e-6:
        sx, sy = sx - PLACE_BIAS * dv[0] / nv, sy - PLACE_BIAS * dv[1] / nv
    info["target"] = [sx, sy]
    info["target_slot"] = final_slot
    info["target_id"] = tid
    return info
