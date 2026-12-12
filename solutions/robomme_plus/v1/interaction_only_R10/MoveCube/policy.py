"""MoveCube policy: imitate the manner shown in the reset video.

Decision 0 analyses the video: finger/TCP trajectory -> manner (tool / pick / push); objects in video frame 0
(cube, target, tools); the TCP path after the tool lift is simplified into keyframes, each expressed as the
tool-end pose relative to the cube (before the cube is carried / delivered), the target (after), or the previous
keyframe (vertical moves). Keyframes are re-mapped onto the exec scene objects.
"""

PULL_BACKOFF = 0.02     # extra distance (m) behind the cube for the approach before contact
TRANSIT_Z = 0.25        # TCP height after lifting a tool
FREE_Z = 0.15           # TCP height for free-space approach
BASE_XY = (-0.615, 0.0)  # approximate robot base position (reach checks)
MEM = ("stage", "manner", "params", "queue", "notes", "tries")


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rot(v, a):
    c = math.cos(a)
    s = math.sin(a)
    return [c * v[0] - s * v[1], s * v[0] + c * v[1]]


def _ang(v):
    return math.atan2(v[1], v[0])


def _wp(x, y, z, rpy, grip, speed, kind=0):
    return [float(x), float(y), float(z), float(rpy[0]), float(rpy[1]), float(rpy[2]), float(grip), float(speed),
            float(kind)]


def _segments(flags):
    segs = []
    start = None
    for i, fl in enumerate(flags):
        if fl and start is None:
            start = i
        if not fl and start is not None:
            segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, len(flags) - 1))
    return segs


def _rdp(P, tol):
    """Ramer-Douglas-Peucker on rows of P; returns sorted kept indices."""
    keep = {0, len(P) - 1}
    stack = [(0, len(P) - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        a = P[i0]
        b = P[i1]
        ab = b - a
        L = float(ab @ ab)
        seg = P[i0 + 1:i1]
        if L < 1e-12:
            d = np.linalg.norm(seg - a, axis=1)
        else:
            t = np.clip((seg - a) @ ab / L, 0, 1)
            d = np.linalg.norm(seg - (a + t[:, None] * ab), axis=1)
        k = int(np.argmax(d))
        if float(d[k]) > tol:
            m = i0 + 1 + k
            keep.add(m)
            stack.append((i0, m))
            stack.append((m, i1))
    return sorted(keep)


def _tool_offset_from_frames(frames, o_pred):
    offs = []
    for f in frames:
        tcp = np.asarray(f.tcp, dtype=float)
        if tcp[2] < 0.1:
            continue
        o = _pink_near(f, tcp, o_pred)
        if o is not None:
            offs.append(o)
    if not offs:
        return None
    o = np.median(np.asarray(offs), axis=0)
    return [float(o[0]), float(o[1])]


def _keyframes(D, T, Fw, start, cube, target, o, p0):
    """Keyframes from demo index `start`, each: anchor (cube / target / prev) + tool-end offset in the demo
    cube->target frame, TCP z, roll, pitch, tool angle relative to the cube->target direction, gripper."""
    ad = _ang(np.asarray(target[:2]) - np.asarray(cube[:2]))
    yaw_u = np.unwrap(T[:, 5])
    P = np.concatenate([T[start:, :3], 0.06 * yaw_u[start:, None], 0.06 * T[start:, 4:5], 0.06 * T[start:, 3:4],
                        0.5 * Fw[start:, None]], axis=1)
    idx = [start + k for k in _rdp(P, 0.008)]
    for i in range(start + 1, len(T)):
        if (Fw[i] > 0.035) != (Fw[i - 1] > 0.035):
            idx.append(i)
    idx = sorted(set(idx))
    c0 = np.asarray(cube[:2])
    tg = np.asarray(target[:2])
    has_o = (o[0] != 0 or o[1] != 0)
    cands = []
    carried = False
    for i in idx:
        c = _find_cube(D[i])
        state = "rest"
        if c is not None:
            if c[2] > 0.06:
                carried = True
            if carried and c[2] < 0.06 and float(np.linalg.norm(np.asarray(c[:2]) - tg)) < 0.05:
                carried = False
            if carried:
                state = "carried"
            elif float(np.linalg.norm(np.asarray(c[:2]) - tg)) < 0.04:
                state = "at_target"
            elif float(np.linalg.norm(np.asarray(c[:2]) - c0)) > 0.03:
                state = "moving"
        elif carried:
            state = "carried"
        elif cands:
            state = cands[-1]["state"]
        G = np.asarray(T[i, :2])
        yaw = float(T[i, 5])
        E = G + np.asarray(_rot(o, yaw)) if has_o else G
        phi = yaw + _ang(o) if has_o else yaw
        cands.append({"i": int(i), "state": state, "G": G, "E": E, "phi": phi, "z": float(T[i, 2])})
    # keep from the keyframe just above the first low keyframe
    first_low = None
    for k, c in enumerate(cands):
        if c["z"] < 0.07 or c["state"] != "rest":
            first_low = k
            break
    if first_low is None:
        first_low = len(cands) - 1
    cands = cands[max(0, first_low - 1):]
    kept = []
    for k, c in enumerate(cands):
        if c["state"] == "moving":
            nxt = [d["state"] for d in cands[k + 1:] if d["state"] != "moving"]
            if not (nxt and nxt[0] == "carried"):
                continue
            if k + 1 < len(cands) and cands[k + 1]["state"] == "moving":
                continue
        kept.append(c)
    kfs = []
    prev = None
    for c in kept:
        E = c["E"]
        strike_r = None
        if prev is not None and prev["state"] == "rest" and c["state"] == "at_target":
            tcp_disp = float(np.linalg.norm(c["G"] - prev["G"]))
            cube_disp = float(np.linalg.norm(tg - c0))
            if cube_disp > 1.4 * tcp_disp:
                # strike: cube flew further than the tool moved -> replace by a push from the contact pose
                ic = prev["i"]
                for j in range(prev["i"], c["i"] + 1):
                    cj = _find_cube(D[j])
                    if cj is not None and float(np.linalg.norm(np.asarray(cj[:2]) - c0)) > 0.006:
                        ic = max(prev["i"], j - 1)
                        break
                Ec = np.asarray(T[ic, :2]) + (np.asarray(_rot(o, float(T[ic, 5]))) if has_o else 0.0)
                strike_r = _rot(list(Ec - c0), -ad)
        if strike_r is not None:
            anchor = "target"
            r = strike_r
        elif prev is not None and float(np.linalg.norm(c["G"] - prev["G"])) < 0.015:
            anchor = "prev"
            r = _rot(list(E - prev["E"]), -ad)
        elif float(np.linalg.norm(E - c0)) <= float(np.linalg.norm(E - tg)):
            anchor = "cube"
            r = _rot(list(E - c0), -ad)
            if c["i"] <= p0:
                r = [r[0] - PULL_BACKOFF, r[1]]
        else:
            anchor = "target"
            r = _rot(list(E - tg), -ad)
        i = c["i"]
        kfs.append({"i": i, "anchor": anchor, "r": [float(r[0]), float(r[1])], "z": c["z"],
                    "roll": float(T[i, 3]), "pitch": float(T[i, 4]), "phi_rel": _wrap(c["phi"] - ad),
                    "grip": 1.0 if Fw[i] > 0.035 else -1.0, "low": bool(c["z"] < 0.07),
                    "carried": c["state"] == "carried", "state": c["state"],
                    "contact": bool(prev is not None and prev["state"] == "rest" and c["state"] != "rest"),
                    "strike": strike_r is not None})
        prev = c
    # stop after delivery: drop keyframes after the first at-target keyframe unless the cube is carried
    # (e.g. scoop dump) -- avoids lifting near the robot base
    for k, kf in enumerate(kfs):
        if kf["state"] == "at_target" and not any(x["carried"] for x in kfs[:k + 1]):
            kfs = kfs[:k + 1]
            break
    return kfs


def _analyse_demo(obs):
    D = [f for f in obs.frames if f.phase == "demo"]
    info = {"ok": False}
    if len(D) < 20:
        return info
    T = np.array([np.asarray(f.tcp, dtype=float) for f in D])
    Fw = np.array([float(np.mean(np.asarray(f.fingers, dtype=float))) for f in D])
    f0 = D[0]
    cube = _find_cube(f0)
    target = _find_target(f0)
    info.update({"cube": cube, "target": target, "n": len(D)})
    if cube is None or target is None:
        return info
    open_w = float(Fw[0])
    closed = [i for i in range(len(D)) if Fw[i] < open_w - 0.003]
    g = closed[0] if closed else None
    ball = _find_ball(f0)
    info["ball"] = ball
    if g is None:
        manner = "push"
    else:
        hold = float(np.median(Fw[g + 5:g + 40])) if g + 6 < len(D) else float(Fw[-1])
        gxy = T[g, :2]
        dc = float(np.linalg.norm(gxy - np.asarray(cube[:2])))
        db = float(np.linalg.norm(gxy - np.asarray(ball[:2]))) if ball is not None else 9.0
        tools0 = _find_tools(f0)
        dt = min([float(np.linalg.norm(gxy - np.asarray(t["handle"][:2]))) for t in tools0] + [9.0])
        if hold < 0.004:
            manner = "push"
        elif db < min(dc, dt) and db < 0.05:
            manner = "ball_ramp"
        elif dc <= dt and dc < 0.05:
            manner = "pick"
        else:
            manner = "tool"
    info["manner"] = manner
    info["grasp_idx"] = g
    info["dang"] = _ang(np.asarray(target[:2]) - np.asarray(cube[:2]))
    if manner == "tool":
        tools = _find_tools(f0)
        if not tools:
            return info
        gxy = T[g, :2]
        tool = min(tools, key=lambda t: float(np.linalg.norm(np.asarray(t["handle"][:2]) - gxy)))
        info["tool"] = tool
        phi = _ang(np.asarray(tool["end"][:2]) - np.asarray(tool["handle"][:2]))
        info["phi"] = phi
        info["grasp_rel"] = _rot(list(gxy - np.asarray(tool["handle"][:2])), -phi)
        info["grasp_z"] = float(T[g, 2])
        info["grasp_rpy"] = [float(T[g, 3]), float(T[g, 4]), float(T[g, 5])]
        info["hold_w"] = float(np.median(Fw[g + 5:g + 40]))
        lift = None
        for i in range(g + 5, len(D)):
            if T[i, 2] > T[g, 2] + 0.06 or float(np.linalg.norm(T[i, :2] - gxy)) > 0.03:
                lift = i
                break
        if lift is None:
            return info
        low = [bool(i > lift and T[i, 2] < 0.07) for i in range(len(D))]
        segs = [s for s in _segments(low) if s[1] - s[0] > 10]
        p0 = len(D) - 1
        if segs:
            s0 = segs[0][0]
            p0 = s0
            for i in range(s0, segs[0][1] + 1):
                if float(np.linalg.norm(T[i, :2] - T[s0, :2])) < 0.004:
                    p0 = i
        o_tab = _rot(list(np.asarray(tool["end"][:2]) - gxy), -float(T[g, 5]))
        sample = [D[i] for i in range(lift, p0 + 1, max(1, (p0 - lift) // 12))]
        o_air = _tool_offset_from_frames(sample, o_tab)
        o = o_air if o_air is not None else o_tab
        if tool["type"] == "sword":
            o = [0.0, 0.0]
        info["o_table"] = o_tab
        info["o_air"] = o_air
        info["o"] = o
        # keyframes start where the TCP leaves the grasp location
        start = lift
        for i in range(lift, len(D)):
            if float(np.linalg.norm(T[i, :2] - gxy)) > 0.02:
                start = max(lift, i - 1)
                break
        info["kf"] = _keyframes(D, T, Fw, start, cube, target, o, p0)
        k0 = info["kf"][0]["i"] if info["kf"] else len(D) - 1
        info["transit_z"] = float(max(min(float(np.max(T[g:k0 + 1, 2])), TRANSIT_Z), float(T[g, 2]) + 0.01))
        info["idx"] = [int(g), int(lift), int(p0), int(start)]
        info["ok"] = True
    elif manner == "ball_ramp":
        ramp = _find_ramp(f0)
        rel = [i for i in range(g + 5, len(D)) if Fw[i] > Fw[g + 5] + 0.003]
        if ramp is None or not rel:
            return info
        r = rel[0]
        a, b, c = ramp["coef"]
        h = a * T[r, 0] + b * T[r, 1] + c
        info["ramp"] = {k: ramp[k] for k in ("coef", "down", "grad", "zmax")}
        info["rel_h"] = float(h)
        info["rel_dz"] = float(T[r, 2] - h)
        info["grasp_dz"] = float(T[g, 2] - (ball[2] if ball else 0.019))
        info["grasp_rpy"] = [float(T[g, 3]), float(T[g, 4]), float(T[g, 5])]
        info["rel_rpy"] = [float(T[r, 3]), float(T[r, 4]), float(T[r, 5])]
        info["hold_w"] = float(np.median(Fw[g + 5:g + 40]))
        info["carry_z"] = float(max(T[g:r, 2]))
        info["cube_travel"] = float(np.linalg.norm(np.asarray(target[:2]) - np.asarray(cube[:2])))
        u = np.asarray(ramp["down"])
        q = np.asarray(T[r, :2]) - np.asarray(cube[:2])
        info["rel_lat"] = float(q[0] * u[1] - q[1] * u[0])
        info["idx"] = [int(g), int(r)]
        info["ok"] = True
    else:
        start = 0
        for i in range(len(D)):
            if T[i, 2] < 0.3:
                start = i
                break
        info["o"] = [0.0, 0.0]
        p0 = g if g is not None else len(D) - 1
        info["kf"] = _keyframes(D, T, Fw, start, cube, target, [0.0, 0.0], p0)
        info["ok"] = True
    return info


def _reach_penalty(pts):
    pen = 0.0
    for q in pts:
        r = math.hypot(q[0] - BASE_XY[0], q[1] - BASE_XY[1])
        pen += max(0.0, 0.30 - r) * 10 + max(0.0, r - 0.80) * 10
    return pen


def _map_keyframes(kfs, cube, target, o_e, mirror, speed_scale=1.0, phi_override=None, z_off=0.0):
    a = _ang(np.asarray(target[:2]) - np.asarray(cube[:2]))
    sg = -1.0 if mirror else 1.0
    out = []
    Eprev = None
    oe = o_e if (o_e[0] != 0 or o_e[1] != 0) else None
    zprev = None
    for kf in kfs:
        r = [kf["r"][0], sg * kf["r"][1]]
        if kf["anchor"] == "cube":
            E = np.asarray(cube[:2]) + np.asarray(_rot(r, a))
        elif kf["anchor"] == "target":
            E = np.asarray(target[:2]) + np.asarray(_rot(r, a))
        else:
            base = Eprev if Eprev is not None else np.asarray(cube[:2])
            E = base + np.asarray(_rot(r, a))
        phi = a + sg * kf["phi_rel"] if phi_override is None else a + phi_override
        if oe is not None:
            yaw = _wrap(phi - _ang(oe))
            G = E - np.asarray(_rot(oe, yaw))
        else:
            yaw = _wrap(phi)
            G = E
        low = kf["low"] and (zprev is None or zprev < 0.07)
        speed = 0.0025 if (low or kf.get("contact")) else (0.004 if kf["carried"] else (0.005 if kf["low"] else 0.008))
        out.append(_wp(G[0], G[1], max(0.01, kf["z"] + z_off), [kf["roll"], kf["pitch"], yaw], kf["grip"],
                       speed * speed_scale))
        Eprev = E
        zprev = kf["z"]
    return out


def _plan_manip(info, cube, target, o_e, mirror_ok, transit_z=None, yaw_ref=None, z_off=0.0):
    """Map keyframes to the exec scene. For a symmetric ball tip (mirror_ok) the shaft orientation is free:
    candidates (video, mirrored, cue-like, diagonals) are scored by reach comfort and wrist rotation."""
    cands = [(False, None)]
    if mirror_ok:
        cands = [(False, None), (True, None)] + [(False, k * math.pi / 4) for k in (0, 1, -1, 2, -2, 3, -3)]
    best = None
    for m, ph in cands:
        wps = _map_keyframes(info["kf"], cube, target, o_e, m, phi_override=ph, z_off=z_off)
        if not wps:
            continue
        if transit_z is not None:
            w0 = list(wps[0])
            w0[2] = max(transit_z, w0[2])
            w0[4] = 0.0
            w0[7] = 0.008
            wps = [w0] + wps
        pen = _reach_penalty([w[:2] for w in wps])
        score = pen
        if mirror_ok:
            score += sum(0.3 * abs(math.hypot(w[0] - BASE_XY[0], w[1] - BASE_XY[1]) - 0.55) for w in wps) / len(wps)
            if yaw_ref is not None:
                score += 0.15 * abs(_wrap(wps[0][5] - yaw_ref))
            score += 0.0 if ph is None else 0.05
        if best is None or score < best[0] - 1e-6:
            best = (score, wps, [m, ph])
    if best is None:
        return 0.0, [], [False, None]
    return best


def _finger_clear(W, ok, gxy, yaw, w_open, handle_half):
    """Count above-table points under the two finger pads for a grasp at gxy/yaw with opening w_open."""
    ca = np.array([-math.sin(yaw), math.cos(yaw)])
    cb = np.array([math.cos(yaw), math.sin(yaw)])
    P = W[ok]
    rel = P[:, :2] - np.asarray(gxy)
    a = rel @ ca
    b = rel @ cb
    m = (np.abs(b) < 0.014) & (np.abs(a) > max(w_open - 0.004, handle_half + 0.002)) & (np.abs(a) < w_open + 0.022) \
        & (P[:, 2] > 0.012)
    return int(m.sum())


def _center_on_handle(W, ok, gxy, yaw, zh):
    """Shift the grasp point across the handle to the centre of the raised handle profile."""
    ca = np.array([-math.sin(yaw), math.cos(yaw)])
    cb = np.array([math.cos(yaw), math.sin(yaw)])
    P = W[ok]
    rel = P[:, :2] - np.asarray(gxy)
    a = rel @ ca
    b = rel @ cb
    m = (np.abs(b) < 0.012) & (np.abs(a) < 0.03) & (P[:, 2] > 0.012) & (P[:, 2] < zh + 0.01)
    if int(m.sum()) < 5:
        return list(gxy), 0.012
    lo = float(np.percentile(a[m], 5))
    hi = float(np.percentile(a[m], 95))
    mid = 0.5 * (lo + hi)
    return [float(gxy[0] + mid * ca[0]), float(gxy[1] + mid * ca[1])], 0.5 * (hi - lo)


def _plan_tool_grasp(info, frame, params, notes):
    """Queue items: approach, grasp and lift the exec tool matching the demo tool type, then plan_manip."""
    tools = _find_tools(frame)
    notes["tools"] = [[t["type"], [round(v, 3) for v in t["handle"]]] for t in tools]
    if not tools:
        return []
    ref = info["tool"]
    same = [t for t in tools if t["type"] == ref["type"]]
    tool = min(same or tools, key=lambda t: abs(t["end_major"] - ref["end_major"]) / 0.01
               + abs(t["dist"] - ref["dist"]) / 0.05)
    phi_e = _ang(np.asarray(tool["end"][:2]) - np.asarray(tool["handle"][:2]))
    gr0 = np.asarray(tool["handle"][:2]) + np.asarray(_rot(info["grasp_rel"], phi_e))
    yaw_g = _wrap(info["grasp_rpy"][2] + phi_e - info["phi"])
    W, ok = _world(frame)
    zh = tool["handle"][2]
    if tool["type"] == "sword":
        gr, half = list(gr0), 0.012
    else:
        gr, half = _center_on_handle(W, ok, gr0, yaw_g, zh)
    cb = np.array([math.cos(yaw_g), math.sin(yaw_g)])
    cont = params.get("grip_f0")
    opens = [0.04]
    if cont:
        opens = [0.04, 0.03, 0.024]
    best = None
    for w in opens:
        for sl in (0.0, -0.01, 0.01, -0.02, 0.02):
            cand = [gr[0] + sl * cb[0], gr[1] + sl * cb[1]]
            n = _finger_clear(W, ok, cand, yaw_g, w, half)
            score = n + 2.0 * abs(sl) * 100 + (0.04 - w) * 50
            if best is None or score < best[0]:
                best = (score, cand, w, n, sl)
    score, gxy, w, n, sl = best
    gopen = 1.0
    if cont and w < 0.039:
        gopen = _grip_cmd(params, w)
    rpy = [info["grasp_rpy"][0], info["grasp_rpy"][1], yaw_g]
    gz = max(0.012, info["grasp_z"] + (zh - ref["handle"][2]))
    if tool["type"] == "sword":
        gz = max(0.03, gz - 0.015)   # more finger contact on the upright grip
    params["z_off"] = float(gz - info["grasp_z"])
    params["tool"] = tool
    params["yaw_g"] = yaw_g
    params["o_table"] = _rot(list(np.asarray(tool["end"][:2]) - np.asarray(gxy)), -yaw_g)
    notes["grasp"] = {"xy": [round(gxy[0], 3), round(gxy[1], 3)], "yaw": round(yaw_g, 3), "open": w, "pts": n,
                      "slide": sl, "gopen": round(gopen, 3), "z": round(gz, 3)}
    params["pending_grasp"] = [float(gxy[0]), float(gxy[1]), float(gz), rpy, float(gopen)]
    hz = max(FREE_Z, gz + 0.08)
    return [["path", [_wp(gxy[0], gxy[1], hz, rpy, gopen, 0.01)]], ["refine_tool"]]


def _refine_grasp_wrist(frame, params):
    """Top-down wrist view: shift the pending grasp across the handle onto the measured handle centre line."""
    gx, gy, gz, rpy, gopen = params["pending_grasp"]
    tool = params.get("tool", {})
    W, ok = _world(frame, "wrist")
    rgb = np.asarray(frame.wrist_rgb).astype(float)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    rr = np.maximum(r, 1.0)
    if tool.get("type") == "sword":
        m = (r < 110) & (g < 120) & (b < 130) & (b >= r) & (np.abs(g - r) < 25)
    else:
        m = (g > 60) & (np.abs(g - b) <= 7) & (g > 1.55 * rr)
    zh = float(tool.get("handle", [0, 0, 0.03])[2])
    yaw = rpy[2]
    ca = np.array([-math.sin(yaw), math.cos(yaw)])
    cb = np.array([math.cos(yaw), math.sin(yaw)])
    P = W[m & ok]
    shift = 0.0
    n = 0
    if len(P):
        rel = P[:, :2] - np.array([gx, gy])
        a = rel @ ca
        bb = rel @ cb
        sel = (np.abs(a) < 0.035) & (np.abs(bb) < 0.03) & (P[:, 2] > 0.008) & (P[:, 2] < zh + 0.02)
        n = int(sel.sum())
        if n >= 15:
            Q = P[sel]
            zt = float(Q[:, 2].max())
            top = (Q[:, 2] > zt - 0.008)
            aq = (Q[:, :2] - np.array([gx, gy])) @ ca
            if int(top.sum()) >= 8:
                aq = aq[top]
            shift = float(np.clip(0.5 * (np.percentile(aq, 10) + np.percentile(aq, 90)), -0.025, 0.025))
    nx = gx + shift * ca[0]
    ny = gy + shift * ca[1]
    return [float(nx), float(ny)], shift, n


def _grip_cmd(params, w):
    """Gripper command for a per-finger opening w (m), using the probed width f0 at command 0."""
    f0 = params.get("grip_f0")
    if not f0:
        return 1.0 if w > 0.02 else -1.0
    if w >= f0:
        return float(min(1.0, (w - f0) / max(0.04 - f0, 1e-3)))
    return float(max(-1.0, (w - f0) / (f0 + 0.01)))


def _plan_ball_grasp(info, frame, params, notes, cam="front"):
    ball = _find_ball(frame, cam)
    notes["ball_" + cam] = ball
    if ball is None:
        return []
    yaw = _wrap(float(np.asarray(frame.tcp, dtype=float)[5]))
    W, ok = _world(frame)
    best = None
    w = min(0.04, info.get("hold_w", 0.019) + 0.012)
    for dy in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5):
        n = _finger_clear(W, ok, ball[:2], yaw + dy, w, 0.02)
        if best is None or n < best[0]:
            best = (n, yaw + dy)
    yaw = _wrap(best[1])
    zc = max(0.012, ball[2] + info.get("grasp_dz", 0.0))
    rpy = [info["grasp_rpy"][0], info["grasp_rpy"][1], yaw]
    gopen = _grip_cmd(params, w)
    params["ball_xy"] = ball[:2]
    params["ball_grasp"] = [zc, rpy, gopen]
    return [["path", [_wp(ball[0], ball[1], FREE_Z, rpy, gopen, 0.01)]], ["refine_ball"]]


def _plan_ball_release(info, frame, params, notes):
    ramp = _find_ramp(frame)
    cube = params["cube"]
    target = params["target"]
    notes["ramp"] = None if ramp is None else {k: ramp[k] for k in ("coef", "down", "grad", "zmax")}
    if ramp is None or cube is None:
        return []
    a, b, c = ramp["coef"]
    u = np.asarray(ramp["down"])
    travel = float(np.linalg.norm(np.asarray(target[:2]) - np.asarray(cube[:2])))
    # cube travel ~ h * cos^2(slope) (ball keeps the horizontal velocity at the ramp/table kink); calibrate on video
    gd = float(info["ramp"]["grad"])
    ge = float(ramp["grad"])
    scale = (travel / max(info.get("cube_travel", travel), 1e-3)) * (1 + ge * ge) / (1 + gd * gd)
    scale = min(2.0, max(0.4, scale))
    h = info["rel_h"] * scale
    h = max(0.012, min(h, ramp["zmax"] - 0.01))
    base = np.asarray(cube[:2])
    hc = a * base[0] + b * base[1] + c
    s = (h - hc) / ramp["grad"]
    P = base - s * u
    z = h + info["rel_dz"]
    yaw = _wrap(float(np.asarray(frame.tcp, dtype=float)[5]))
    rpy = [info["rel_rpy"][0], info["rel_rpy"][1], yaw]
    carry = max(info.get("carry_z", 0.2), ramp["zmax"] + 0.08)
    gopen = _grip_cmd(params, min(0.04, info.get("hold_w", 0.019) + 0.012))
    notes["release"] = {"P": [round(float(P[0]), 3), round(float(P[1]), 3)], "z": round(z, 3), "h": round(h, 3),
                        "scale": round(scale, 2)}
    return [
        ["path", [_wp(P[0], P[1], carry, rpy, -1, 0.006), _wp(P[0], P[1], z + 0.03, rpy, -1, 0.004),
                  _wp(P[0], P[1], z, rpy, -1, 0.002)]],
        ["grip", gopen, 25],
        ["path", [_wp(P[0], P[1], z + 0.12, rpy, gopen, 0.004)]],
        ["wait", 60, gopen],
        ["check"],
    ]


def _note(mem, text):
    mem["notes"] = (str(mem["notes"] or "") + " | " + text)[-2500:]


def perceive_decide(obs, goal, memory, last):
    """Decision 0 analyses the reset video and the scene; later decisions run queued motion stages, with
    re-planning stages (gripper probe, grasp, manipulation from in-air tool offset, final check)."""
    mem = {k: memory.get(k) for k in MEM}
    cur = obs.current
    if mem["stage"] is None:
        info = _analyse_demo(obs)
        cube = _find_cube(cur)
        target = _find_target(cur)
        mem["stage"] = 0
        mem["tries"] = 0
        mem["manner"] = info.get("manner", "unknown")
        params = {"info": info, "cube": cube, "target": target}
        mem["notes"] = str({"manner": mem["manner"], "demo_cube": info.get("cube"), "demo_target": info.get("target"),
                            "idx": info.get("idx"), "o": info.get("o"), "tool": (info.get("tool") or {}).get("type"),
                            "nkf": len(info.get("kf") or []), "cube": cube, "target": target})
        queue = []
        if info.get("ok") and cube is not None and target is not None:
            if mem["manner"] in ("tool", "ball_ramp"):
                queue = [["grip", 0.0, 15], ["gprobe"]]
            else:
                pen, wps, m = _plan_manip(info, cube, target, [0.0, 0.0], False, FREE_Z)
                queue = []
                gprev = 1.0
                for w in wps:
                    w = list(w)
                    gnew = w[6]
                    w[6] = gprev
                    queue.append(["path", [w]])
                    if gnew != gprev:
                        queue.append(["grip", gnew, 20])
                        gprev = gnew
                queue.append(["check"])
        mem["params"] = params
        mem["queue"] = queue
    queue = list(mem["queue"] or [])
    params = mem["params"] or {}
    info = params.get("info", {})
    guard = 0
    while queue and queue[0][0] in ("gprobe", "plan_manip", "check", "refine_ball", "plan_release",
                                    "refine_tool") and guard < 6:
        guard += 1
        kind = queue.pop(0)[0]
        fingers = float(np.mean(np.asarray(cur.fingers, dtype=float)))
        if kind == "gprobe":
            # gripper command 0 held for 15 steps: a continuous gripper settles at a mid opening f0
            params["grip_f0"] = fingers if 0.006 < fingers < 0.034 else None
            _note(mem, "gprobe fingers=%.4f" % fingers)
            notes = {}
            if mem["manner"] == "ball_ramp":
                queue = [["grip", 1.0, 10]] + _plan_ball_grasp(info, cur, params, notes) + queue
            else:
                queue = [["grip", 1.0, 10]] + _plan_tool_grasp(info, cur, params, notes) + queue
            _note(mem, str(notes))
        elif kind == "refine_tool":
            gx, gy, gz, rpy, gopen = params["pending_grasp"]
            xy, shift, n = _refine_grasp_wrist(cur, params)
            _note(mem, "wrist refine shift=%.4f n=%d" % (shift, n))
            queue = [["path", [_wp(xy[0], xy[1], gz + 0.04, rpy, gopen, 0.006), _wp(xy[0], xy[1], gz, rpy, gopen, 0.003)]],
                     ["grip", -1.0, 20],
                     ["path", [_wp(xy[0], xy[1], gz + 0.03, rpy, -1, 0.003),
                               _wp(xy[0], xy[1], max(info.get("transit_z", TRANSIT_Z), gz + 0.08), rpy, -1, 0.006)]],
                     ["plan_manip"]] + queue
        elif kind == "refine_ball":
            notes = {}
            b = _find_ball(cur, "wrist")
            xy = params["ball_xy"]
            if b is not None and float(np.linalg.norm(np.asarray(b[:2]) - np.asarray(xy))) < 0.04:
                xy = b[:2]
            zc, rpy, gopen = params["ball_grasp"]
            notes["ball_wrist"] = b
            queue = [["path", [_wp(xy[0], xy[1], zc + 0.05, rpy, gopen, 0.006), _wp(xy[0], xy[1], zc, rpy, gopen, 0.003)]],
                     ["grip", -1.0, 20],
                     ["path", [_wp(xy[0], xy[1], zc + 0.04, rpy, -1, 0.003)]],
                     ["plan_release"]] + queue
            _note(mem, str(notes))
        elif kind == "plan_release":
            if fingers < 0.004:
                mem["tries"] = (mem["tries"] or 0) + 1
                _note(mem, "ball grasp failed fingers=%.4f" % fingers)
                queue = []
                if mem["tries"] <= 2:
                    notes = {}
                    tcp = np.asarray(cur.tcp, dtype=float)
                    queue = [["grip", 1.0, 15], ["path", [_wp(tcp[0], tcp[1], FREE_Z, [tcp[3], tcp[4], _wrap(tcp[5])], 1, 0.006)]],
                             ["replan_ball"]]
                break
            notes = {}
            queue = _plan_ball_release(info, cur, params, notes) + queue
            _note(mem, str(notes))
        elif kind == "plan_manip":
            if fingers < 0.004:
                mem["tries"] = (mem["tries"] or 0) + 1
                _note(mem, "grasp failed fingers=%.4f" % fingers)
                queue = []
                if mem["tries"] <= 2:
                    notes = {}
                    queue = [["grip", 1.0, 15]] + _plan_tool_grasp(info, cur, params, notes)
                    _note(mem, str(notes))
                break
            o_tab = params.get("o_table") or info["o"]
            o_air = _tool_offset_from_frames(obs.sampled(max(1, len(obs.frames) // 12))[-10:], info["o"])
            if o_air is None:
                o_air = _tool_offset_from_frames(obs.sampled(max(1, len(obs.frames) // 12))[-10:], o_tab)
            o_e = o_air if o_air is not None else info["o"]
            if params.get("tool", {}).get("type") == "sword":
                o_e = [0.0, 0.0]
            params["o_e"] = o_e
            mirror_ok = params.get("tool", {}).get("type") == "ball"
            zo = float(params.get("z_off") or 0.0)
            tz = max(info.get("transit_z", TRANSIT_Z) + zo, float(np.asarray(cur.tcp, dtype=float)[2]))
            pen, wps, m = _plan_manip(info, params["cube"], params["target"], o_e, mirror_ok, tz,
                                      params.get("yaw_g"), zo)
            params["mirror"] = m
            _note(mem, "o_air=%s o=%s mirror=%s pen=%.2f nwp=%d" % (str(o_air), str([round(v, 3) for v in o_e]),
                                                                   m, pen, len(wps)))
            queue = [["path", wps[k:k + 2]] for k in range(0, len(wps), 2)] + [["check"]] + queue
        elif kind == "check":
            cube = _find_cube(cur)
            target = params["target"]
            tries = mem["tries"] or 0
            if cube is not None:
                err = float(np.linalg.norm(np.asarray(cube[:2]) - np.asarray(target[:2])))
                _note(mem, "check cube=%s err=%.3f" % (str([round(c, 3) for c in cube]), err))
                ttype = params.get("tool", {}).get("type")
                if err > 0.012 and tries < 3 and mem["manner"] == "tool" and fingers > 0.004 and cube[2] < 0.06 \
                        and ttype in ("hook", "ball", "sword"):
                    dvec = np.asarray(target[:2]) - np.asarray(params["cube"][:2])
                    evec = np.asarray(target[:2]) - np.asarray(cube[:2])
                    dn = dvec / max(float(np.linalg.norm(dvec)), 1e-6)
                    along = float(evec @ dn)
                    moved = float(np.linalg.norm(np.asarray(cube[:2]) - np.asarray(params["cube"][:2])))
                    if 0.008 < along < 0.06 and moved > 0.5 * float(np.linalg.norm(dvec)) \
                            and abs(float(evec[0] * dn[1] - evec[1] * dn[0])) < 0.03:
                        mem["tries"] = tries + 1
                        tcp = np.asarray(cur.tcp, dtype=float)
                        step = dn * (along + 0.004)
                        wp = _wp(tcp[0] + step[0], tcp[1] + step[1], tcp[2], [tcp[3], tcp[4], _wrap(tcp[5])], -1, 0.002)
                        queue = [["path", [wp]], ["check"]] + queue
                        _note(mem, "continue push %.3f" % along)
    if mem["manner"] == "tool" and params.get("o_e") is not None and queue and queue[0][0] == "path" \
            and float(np.mean(np.asarray(cur.fingers, dtype=float))) < 0.003:
        # tool slipped out of the gripper: never touch the cube with the bare gripper; stop and lift
        tcp = np.asarray(cur.tcp, dtype=float)
        _note(mem, "tool lost")
        queue = [["path", [_wp(tcp[0], tcp[1], min(float(tcp[2]) + 0.12, 0.3), [tcp[3], 0.0, _wrap(tcp[5])], 1, 0.004)]]]
        params["o_e"] = None
    if queue and queue[0][0] == "replan_ball":
        queue.pop(0)
        notes = {}
        queue = _plan_ball_grasp(info, cur, params, notes) + queue
        _note(mem, str(notes))
    mem["stage"] = (mem["stage"] or 0) + 1
    if not queue:
        act = {"tool": "act_hold", "args": {"steps": 20}}
    else:
        item = queue.pop(0)
        if item[0] == "path":
            act = {"tool": "act_path", "args": {"waypoints": item[1]}}
        elif item[0] == "grip":
            act = {"tool": "act_grip", "args": {"value": item[1], "steps": item[2] if len(item) > 2 else 20}}
        elif item[0] == "wait":
            act = {"tool": "act_hold", "args": {"steps": item[1], "grip": item[2] if len(item) > 2 else None}}
        else:
            act = {"tool": "act_hold", "args": {"steps": 5}}
    mem["queue"] = queue
    mem["params"] = params
    return {"memory": mem, "act": act}
