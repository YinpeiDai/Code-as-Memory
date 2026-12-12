"""Reset-video analysis: classify the manner (tool / pick / push) and extract a cube/target-relative
TCP trajectory segment that can be re-targeted to a new layout."""


def _rot2(v, a):
    c, s = math.cos(a), math.sin(a)
    return [c * v[0] - s * v[1], s * v[0] + c * v[1]]


def _peg_type(peg):
    return peg.get("type", "hook")


def _cube_yaw(P):
    """Yaw (mod pi/2) of the cube's top face from red points."""
    comps = _components(_grid_mask(P.get("red", np.zeros((0, 3)))))
    if not comps:
        return 0.0
    pts = _pts_in_comp(P["red"], comps[0])
    zt = float(np.percentile(pts[:, 2], 95))
    top = pts[pts[:, 2] > zt - 0.006][:, :2]
    if len(top) < 6:
        return 0.0
    top = top - top.mean(0)
    best = None
    for a in np.linspace(0, math.pi / 2, 46)[:-1]:
        d1 = np.array([math.cos(a), math.sin(a)])
        d2 = np.array([-d1[1], d1[0]])
        e = float(np.ptp(top @ d1) + np.ptp(top @ d2))
        if best is None or e < best[0]:
            best = (e, a)
    return float(best[1])


def _track_cube(frames, stride=5):
    """Cube xy from the static front camera on sampled demo frames (None when not seen)."""
    idx, xy = [], []
    c0 = _find_cube(_frame_points(frames[0], ("front",)))
    n0 = c0["n"] if c0 is not None else 0
    for i in range(0, len(frames), stride):
        c = _find_cube(_frame_points(frames[i], ("front",)))
        if c is not None and c["n"] >= 15 and (not xy or c["n"] >= 0.6 * n0):
            idx.append(i)
            xy.append(c["xy"])
    return idx, xy


def _analyze_demo(frames):
    """Classify the demonstrated manner and extract a re-targetable trajectory segment."""
    if not frames:
        return {"mode": "none", "why": "no demo frames"}
    n = len(frames)
    s0 = _scene(frames[0])
    info = {"n_demo": n}
    if s0["cube"] is None or s0["target"] is None:
        info.update({"mode": "none", "why": "no cube/target in demo"})
        return info
    cube0 = np.array(s0["cube"]["xy"])
    targ = np.array(s0["target"]["xy"])
    info["cube0"], info["target0"] = cube0.tolist(), targ.tolist()
    info["cube_ztop"] = s0["cube"]["ztop"]
    info["cube_yaw"] = _cube_yaw(_frame_points(frames[0]))
    L = float(np.linalg.norm(targ - cube0))
    u = (targ - cube0) / max(L, 1e-6)
    fw = np.array([float(np.mean(f.fingers)) for f in frames])
    tcp = np.array([[float(v) for v in f.tcp] for f in frames])
    yaw = np.unwrap(tcp[:, 5])
    grip = np.where(fw < 0.037, -1.0, 1.0)
    # commanded closing happens before the fingers move: mark closure from the first decreasing frame
    for i in range(1, n):
        if fw[i] < fw[i - 1] - 1e-4 and fw[i] < 0.0395:
            grip[i] = -1.0
    idx, xy = _track_cube(frames)
    if len(idx) < 2:
        info.update({"mode": "none", "why": "cube not tracked"})
        return info
    idx = np.array(idx)
    xy = np.array(xy)
    disp = np.linalg.norm(xy - cube0, axis=1)
    big = disp > 0.012
    moved = [k for k in range(len(big) - 2) if big[k] and big[k + 1] and big[k + 2]]
    if len(moved) == 0:
        info.update({"mode": "none", "why": "cube never moved"})
        return info
    t_m = int(idx[moved[0]])
    sv = np.clip((xy - cube0) @ u / max(L, 1e-6), 0.0, 1.0)
    # smooth and interpolate s to every frame; s=0 before motion
    sv = np.array([float(np.median(sv[max(0, k - 2):k + 3])) for k in range(len(sv))])
    sv[idx < t_m] = 0.0
    s_all = np.interp(np.arange(n), idx, sv)
    s_all[np.arange(n) < t_m] = 0.0
    info["t_move"] = t_m
    # the TCP should follow the cube only while it moves with it: for impulsive manners (strike) the cube travels
    # farther than the tool, so cap progress by the TCP's own progress along the cube->target direction
    tprog = np.clip((tcp[:, :2] - tcp[t_m, :2]) @ u / max(L, 1e-6), 0.0, 1.0)
    tprog[np.arange(n) < t_m] = 0.0
    tprog = np.maximum.accumulate(tprog)
    ratio = float(tprog[-1]) / max(1e-3, float(s_all[-1]) - float(s_all[t_m]))
    info["tcp_cube_ratio"] = ratio
    if ratio < 0.6:
        # impulsive (strike): the tool motion is rigid relative to the initial cube pose
        info["impulsive"] = True
        s_all = np.zeros(n)
    else:
        # cube occluded at the end of the demo: continue its progress with the TCP's progress
        i_lv = int(idx[-1])
        for t in range(i_lv + 1, n):
            s_all[t] = min(1.0, float(s_all[i_lv]) + float(tprog[t] - tprog[i_lv]))
    closed = np.where(grip < 0)[0]
    tool = None
    t_g = None
    if len(closed) and closed[0] < t_m:
        ic = int(closed[0])
        w = float(fw[min(n - 1, ic + 20)])
        gxy = tcp[ic, :2]
        info.update({"close_index": ic, "grip_width": w, "grasp_xy": gxy.tolist(), "grasp_z": float(tcp[ic, 2])})
        dc = float(np.linalg.norm(gxy - cube0))
        bp = None
        for p in s0["pegs"]:
            dp = float(np.linalg.norm(gxy - np.array(p["handle"])))
            if bp is None or dp < bp[0]:
                bp = (dp, p)
        yb = s0.get("yball")
        dy = float(np.linalg.norm(gxy - np.array(yb["xy"]))) if yb else 9.0
        if w > 0.004 and bp is not None and bp[0] < 0.06 and bp[0] < dc and bp[0] < dy:
            tool = bp[1]
            t_g = ic
        hm = None
        for hh in s0.get("hammers", []):
            dh = float(np.linalg.norm(gxy - np.array(hh["handle"])))
            if dh < 0.05 and (hm is None or dh < hm[0]):
                hm = (dh, hh)
        if tool is None and w > 0.004 and hm is not None and hm[0] < dc and hm[0] < dy and (bp is None or hm[0] < bp[0]):
            tool = hm[1]
            t_g = ic
        elif tool is None and w > 0.004 and dy < 0.04 and dy < dc:
            tool = {"type": "yball", "handle": yb["xy"], "axis": 0.0, "tip_along": 0.0, "side": 1.0,
                    "handle_ztop": yb["ztop"]}
            t_g = ic
            # release (gripper re-opens) and the ramp
            rel = [i for i in range(ic + 5, n) if fw[i] > 0.035]
            rp = s0.get("ramp")
            if rel and rp is not None:
                ir = rel[0]
                rxy = tcp[ir, :2]
                up = np.array(rp["up"])
                perp = np.array([-up[1], up[0]])
                al = float((rxy - np.array(rp["low"])) @ up)
                if -0.05 < al < 0.4:
                    hd = float(rxy @ np.array(rp["coef"][:2]) + rp["coef"][2])
                    info.update({"mode": "ramp", "why": "ball released on ramp", "ramp": rp, "yball": yb,
                                 "release_z": float(tcp[ir, 2]), "release_h": hd, "release_al": al,
                                 "release_lat": float((rxy - np.array(rp["low"])) @ perp),
                                 "grasp_dz": float(tcp[ic, 2] - yb["ztop"]), "release_index": ir})
                    return info
    if tool is not None:
        mode = "tool"
        info["peg"] = tool
        a = np.array([math.cos(tool["axis"]), math.sin(tool["axis"])])
        rel = tcp[t_g, :2] - np.array(tool["handle"])
        info["grasp_off"] = [float(rel @ a), float(rel[1] * a[0] - rel[0] * a[1])]
        info["ptype"] = _peg_type(tool)
        info["delta"] = float(_wrap(yaw[t_g] - tool["axis"]))
        info["grasp_yaw"] = float(yaw[t_g])
    else:
        near_cube = len(closed) and float(np.linalg.norm(tcp[int(closed[0]), :2] - cube0)) < 0.05
        mode = "pick" if (near_cube and fw[min(n - 1, t_m)] > 0.004 and grip[t_m] < 0) else "push"
    # segment start: last frame before cube motion with TCP high (and after tool grasp)
    lo = (t_g + 1) if t_g is not None else 0
    cand = [i for i in range(lo, max(lo, t_m - 15)) if tcp[i, 2] >= 0.12]
    if mode == "tool":
        cand = [i for i in cand if grip[i] < 0]
    t_s = cand[-1] if cand else lo
    info["t_start"] = t_s
    seg = []
    step = 3
    keep = list(range(t_s, n, step))
    if keep[-1] != n - 1:
        keep.append(n - 1)
    # always keep frames where the gripper command changes
    ch = [i for i in range(t_s + 1, n) if grip[i] != grip[i - 1]]
    keep = sorted(set(keep) | set(ch))
    for i in keep:
        P = cube0 + s_all[i] * (targ - cube0)
        rel = tcp[i, :2] - P
        seg.append([float(rel[0]), float(rel[1]), float(tcp[i, 2]), float(tcp[i, 4]), float(yaw[i]),
                    float(grip[i]), float(s_all[i]), int(i)])
    info["seg"] = seg
    info["mode"] = mode
    info["why"] = {"tool": "grasped a %s tool" % info.get("ptype"), "pick": "grasped the cube",
                   "push": "cube moved without grasp"}[mode]
    return info


def _obstacle_cost(pts, obstacles, tip, axis_of):
    """Penalty for low trajectory points whose tool (TCP .. tip along the tool axis) enters an obstacle."""
    if not obstacles:
        return 0.0
    worst = 0.0
    for q in pts:
        if q[2] > 0.12:
            continue
        th = axis_of(q)
        for f in (0.0, 0.33, 0.66, 1.0):
            x = q[0] + f * tip * math.cos(th)
            y = q[1] + f * tip * math.sin(th)
            for o in obstacles:
                if o["type"] == "box":
                    if o["lo"][0] - 0.02 < x < o["hi"][0] + 0.02 and o["lo"][1] - 0.02 < y < o["hi"][1] + 0.02 and q[2] < o.get("ztop", 0.2) + 0.03:
                        worst = max(worst, 5.0)
                else:
                    dd = math.hypot(x - o["c"][0], y - o["c"][1])
                    if dd < o["r"]:
                        worst = max(worst, 5.0 * (1.0 - dd / o["r"]) + 1.0)
    return worst


def _retarget(demo, cube, target, peg=None, cube_yaw=0.0, dbg=None, obstacles=None):
    """Map the demo segment into the exec layout. Tries yaw offset / mirror options; returns best plan."""
    c0 = np.array(demo["cube0"])
    t0 = np.array(demo["target0"])
    ad = math.atan2(t0[1] - c0[1], t0[0] - c0[0])
    ce, te = np.array(cube), np.array(target)
    ae = math.atan2(te[1] - ce[1], te[0] - ce[0])
    da = ae - ad
    seg = demo["seg"]
    mode = demo["mode"]
    mirrors = [False, True]
    shift = 0.0
    dz = 0.0
    if mode == "tool":
        pd = demo["peg"]
        if peg["type"] == "hook":
            mirrors = [peg["side"] != pd["side"]]
        if peg["type"] == "yball":
            demo = dict(demo)
            demo["delta"] = 0.0
        if peg["type"] == "hammer":
            shift = 0.0
            dz = peg["handle_ztop"] - pd["handle_ztop"]
        shift = peg["tip_along"] - pd["tip_along"]
        dz = max(-0.006, min(0.006, peg["handle_ztop"] - pd["handle_ztop"]))
    tscale = 1.0
    if demo.get("impulsive"):
        Ld = float(np.linalg.norm(t0 - c0))
        Le = float(np.linalg.norm(te - ce))
        tscale = max(0.6, min(1.6, math.sqrt(Ld / max(0.03, Le))))
    zmin = 0.008
    if mode == "tool" and peg["type"] == "hammer":
        zmin = max(0.008, peg["handle_ztop"] + (demo["grasp_z"] - pd["handle_ztop"]))
    best = None
    for mir in mirrors:
        eps = 0.0
        if mode == "pick":
            cd = demo.get("cube_yaw", 0.0)
            ref = (2 * ad - cd + da) if mir else (cd + da)
            eps = (cube_yaw - ref + math.pi / 4) % (math.pi / 2) - math.pi / 4
        for dl in (0.0, math.pi):
            yaws = [((2 * ad - r[4] + da) if mir else (r[4] + da)) + eps + dl for r in seg]
            k = round((YAW_C - yaws[0]) / (2 * math.pi))
            for kk in (k - 1, k, k + 1):
                ys = [y + 2 * math.pi * kk for y in yaws]
                pts = []
                prev_i = None
                for r, y in zip(seg, ys):
                    rel = [r[0], r[1]]
                    if mir:
                        cr, sr = math.cos(2 * ad), math.sin(2 * ad)
                        rel = [cr * rel[0] + sr * rel[1], sr * rel[0] - cr * rel[1]]
                    rel = _rot2(rel, da)
                    P = ce + r[6] * (te - ce)
                    p = [P[0] + rel[0], P[1] + rel[1]]
                    if mode == "tool" and abs(shift) > 1e-6:
                        th = (y - dl + demo["delta"]) if mir else (y - dl - demo["delta"])
                        p = [p[0] - shift * math.cos(th), p[1] - shift * math.sin(th)]
                    gap = 1 if (prev_i is None or len(r) < 8) else max(1, int(r[7]) - prev_i)
                    prev_i = int(r[7]) if len(r) >= 8 else None
                    pts.append([p[0], p[1], max(zmin, r[2] + dz), r[3] * math.cos(dl), y, r[5],
                                max(1, int(round(gap * tscale)))])
                cost = _yaw_cost(ys) + max(_reach_cost([q[0], q[1], min(q[2], 0.06)]) for q in pts)
                if obstacles:
                    if mode == "tool":
                        dsg = demo["delta"]
                        tipl = max(0.05, peg.get("tip_along", 0.0) + 0.02)
                        ax = (lambda q, mir=mir, dl=dl: (q[4] - dl + dsg) if mir else (q[4] - dl - dsg))
                    else:
                        tipl = 0.0
                        ax = (lambda q: 0.0)
                    cost += _obstacle_cost(pts, obstacles, tipl, ax)
                yg = None
                if mode == "tool" and peg.get("type") == "yball":
                    yg = ys[0]
                elif mode == "tool":
                    g = (peg["axis"] - demo["delta"] + dl) if mir else (peg["axis"] + demo["delta"] + dl)
                    gc = None
                    for kg in (-1, 0, 1):
                        cand = g + 2 * math.pi * kg + 2 * math.pi * round((YAW_C - g) / (2 * math.pi))
                        cc = _yaw_cost([cand]) + 0.1 * abs(cand - ys[0])
                        if gc is None or cc < gc[0]:
                            gc = (cc, cand)
                    yg = gc[1]
                    cost = max(cost, _yaw_cost([yg])) + 0.1 * abs(yg - ys[0])
                if dbg is not None:
                    dbg.append([mir, dl, kk, round(cost, 3), round(min(ys), 2), round(max(ys), 2), yg])
                if best is None or cost < best[0]:
                    best = (cost, mir, dl, pts, yg)
    cost, mir, dl, pts, yg = best
    plan = {"cost": cost, "mirror": mir, "dl": dl, "traj": pts}
    if mode == "tool":
        plan["yaw_grasp"] = yg
    return plan
