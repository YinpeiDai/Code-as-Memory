"""Waypoint planners for each demonstrated manner.  A waypoint is
[x, y, z, roll, pitch, yaw, gripper, lin_step_m, ang_step_rad, hold_steps]."""

_ROLL = math.pi
_ZTR = 0.22
_CUBE_H = 0.02


def _wp(xy, z, yaw, grip, pitch=0.0, lin=0.008, ang=0.04, hold=0):
    return [float(xy[0]), float(xy[1]), float(z), _ROLL, float(pitch), float(yaw), float(grip),
            float(lin), float(ang), int(hold)]


def _tool_local(tool_world, grasp_tcp):
    """Map tool-frame keypoints (s, n, extra) to TCP-local coordinates using the
    measured grasp pose.  The fingers centre the handle and align it with the
    finger pads, so lateral offset and small axis misalignment are removed."""
    g = tool_world[0]
    u = _unit(tool_world[1])
    yaw = grasp_tcp[5]
    a_loc = _rot(-yaw, u)
    sig = 1.0 if a_loc[0] >= 0 else -1.0
    gl = _to_local([g[0], g[1]], [grasp_tcp[0], grasp_tcp[1]], yaw)
    out = []
    for kp in tool_world[2:]:
        out.append([gl[0] + sig * kp[0], sig * kp[1], kp[2] if len(kp) > 2 else 0.0])
    return out, sig, gl


def _push_line(C, T):
    v = [T[0] - C[0], T[1] - C[1]]
    return _unit(v), math.hypot(v[0], v[1])


def _plan_tool_push(C, T, loc, back0, back1, zg, tcp_now, c7, pitch=0.0, axis_req=None,
                    min_cos=0.26, z_lift=_ZTR, z_push_off=0.006, slow=0.003, axis_loc=None,
                    dev=0.0, dev_w=1.0, cos_w=1.2, low=False, obstacles=None):
    """Generic planar push/pull with a rigid tool point `loc` (TCP-local xy).
    The tool point moves from C - d*back0 to T - d*back1.  If axis_req is given
    ('+d' or '-d') the local direction axis_loc (default: loc) is aligned with it
    within +-dev rad; otherwise the yaw is searched with cos(TCP->point, d) >= min_cos.
    Returns (waypoints, info) or (None, info)."""
    d, D = _push_line(C, T)
    Q0 = _add(C, d, -back0)
    Q1 = _add(T, d, -back1)
    y_now = tcp_now[5]
    cands = []
    lv = [loc[0], loc[1]]
    la = _ang(lv if axis_loc is None else axis_loc)
    if axis_req is not None:
        w = d if axis_req == "+d" else [-d[0], -d[1]]
        nd = 1 if dev <= 0 else 9
        for k in range(nd):
            off = 0.0 if nd == 1 else -dev + 2.0 * dev * k / (nd - 1)
            cands.append((_ang(w) - la + off, abs(off)))
    else:
        for k in range(72):
            cands.append((2.0 * math.pi * k / 72.0, 0.0))
    best = None
    for psi, off in cands:
        bw = _rot(psi, lv)
        ax = _unit(bw)
        cosang = ax[0] * d[0] + ax[1] * d[1]
        if axis_req is None and cosang < min_cos:
            continue
        P0 = [Q0[0] - bw[0], Q0[1] - bw[1]]
        P1 = [Q1[0] - bw[0], Q1[1] - bw[1]]
        mid = [(P0[0] + P1[0]) / 2.0, (P0[1] + P1[1]) / 2.0]
        reach = _reach_cost(P0) + _reach_cost(P1) + _reach_cost(mid)
        rep, rcost = _choose_yaw(psi, y_now, 2.0 * math.pi, c7, [P0, P1])
        if low:
            rcost = rcost * 4.0
        if axis_req is None:
            clear = _seg_point_dist(C, P0, _add(Q0, ax, -0.03))
            cpen = 0.0 if clear > 0.045 else (0.045 - clear) * 40.0
            cost = 0.35 * rcost + 4.0 * reach + cos_w * (1.0 - cosang) + cpen
        else:
            cost = 0.35 * rcost + 4.0 * reach + dev_w * off
        if obstacles:
            cost += _obstacle_cost(obstacles, P0, Q0, P1, Q1)
        if best is None or cost < best[0]:
            best = (cost, rep, P0, P1, reach, cosang)
    info = {"D": D, "d": d}
    if best is None:
        return None, info
    cost, psi, P0, P1, reach, cosang = best
    info.update({"cost": cost, "reach": reach, "cos": cosang, "psi": psi, "P0": P0, "P1": P1})
    zp = zg + z_push_off
    cur = [tcp_now[0], tcp_now[1]]
    W = []
    if low and abs(psi - y_now) < 0.35 and tcp_now[2] < zp + 0.05:
        # tool already near the table next to the cube: short hop, no full lift
        zh = zp + 0.06
        W.append(_wp(cur, zh, y_now, -1, 0.0, lin=0.003))
        W.append(_wp(P0, zh, psi, -1, 0.0, lin=0.004, ang=0.02, hold=3))
    else:
        W.append(_wp(cur, max(z_lift, tcp_now[2]), y_now, -1, 0.0, lin=0.004))
        W.append(_wp(P0, z_lift, psi, -1, 0.0, lin=0.007, ang=0.03, hold=5))
    W.append(_wp(P0, zp + 0.04, psi, -1, pitch, lin=0.005, ang=0.02))
    W.append(_wp(P0, zp, psi, -1, pitch, lin=0.002, hold=8))
    Pm = _add(P1, d, -0.025)
    if _dist(P0, P1) > 0.03:
        W.append(_wp(Pm, zp, psi, -1, pitch, lin=slow))
    W.append(_wp(P1, zp, psi, -1, pitch, lin=0.0015, hold=25))
    return W, info


def _obstacle_cost(obstacles, P0, Q0, P1, Q1):
    """Penalty for other objects under the lowered tool (TCP->tool point segment)
    at the start/end poses or on the swept path of the tool point."""
    c = 0.0
    for ob in obstacles:
        dmin = min(_seg_point_dist(ob, P0, Q0), _seg_point_dist(ob, P1, Q1), _seg_point_dist(ob, Q0, Q1))
        if dmin < 0.035:
            c += (0.035 - dmin) * 30.0
    return c


def _finish_tool(W, P1, d, zp, psi, retreat, z_up, pitch=0.0):
    """Back off from the cube along -d (or +d) then lift for a clear view."""
    R = _add(P1, d, -retreat)
    W.append(_wp(R, zp, psi, -1, pitch, lin=0.002, hold=5))
    W.append(_wp(R, zp + 0.03, psi, -1, 0.0, lin=0.002))
    W.append(_wp(R, z_up, psi, -1, 0.0, lin=0.005, hold=30))
    return W


def _finish_partial(W, P1, d, zp, psi, pitch=0.0):
    """Stop after an intermediate push: back off 12 mm, rise 2 cm, keep the tool low."""
    R = _add(P1, d, -0.012)
    W.append(_wp(R, zp, psi, -1, pitch, lin=0.002, hold=3))
    W.append(_wp(R, zp + 0.02, psi, -1, 0.0, lin=0.002, hold=15))
    return W


def _plan_ballstick(C, T, kl, rb, zg, tcp_now, c7, ztr=_ZTR, partial=False, low=False, obstacles=None):
    W, info = _plan_tool_push(C, T, kl[0], rb + _CUBE_H + 0.018, rb + _CUBE_H - 0.002, zg, tcp_now, c7,
                              z_lift=ztr, low=low, obstacles=obstacles)
    if W is None:
        return None, info
    if partial:
        return _finish_partial(W, info["P1"], info["d"], zg + 0.006, info["psi"]), info
    return _finish_tool(W, info["P1"], info["d"], zg + 0.006, info["psi"], 0.03, ztr), info


def _plan_hook(C, T, kl, zg, tcp_now, c7, ztr=_ZTR, partial=False, low=False, obstacles=None):
    """kl[0] = pocket point (pull), kl[1] = outer crossbar face point (push)."""
    pocket, face = kl[0], kl[1]
    sig_head = 1.0 if pocket[0] >= 0 else -1.0
    pitch = 0.05 * sig_head
    shaft = [sig_head, 0.0]
    Wp, ip = _plan_tool_push(C, T, pocket, 0.015, 0.0, zg, tcp_now, c7, pitch=pitch, axis_req="-d",
                             z_push_off=0.008, z_lift=ztr, axis_loc=shaft, dev=0.35, dev_w=1.5, low=low,
                             obstacles=obstacles)
    Wf, iff = _plan_tool_push(C, T, face, 0.018, -0.002, zg, tcp_now, c7, pitch=pitch, axis_req="+d",
                              z_push_off=0.008, z_lift=ztr, axis_loc=shaft, dev=0.35, dev_w=2.0, low=low,
                              obstacles=obstacles)
    use_pull = Wp is not None and (Wf is None or ip["cost"] <= iff["cost"] + 0.6)
    if use_pull:
        W, info = Wp, ip
        info["mode"] = "pull"
        info["partial"] = False
        # pull ends with the crossbar against the cube: back the hook off along -d
        W = _finish_tool(W, info["P1"], info["d"], zg + 0.008, info["psi"], 0.015, ztr, pitch)
    elif Wf is not None:
        W, info = Wf, iff
        info["mode"] = "push"
        info["partial"] = partial
        if partial:
            W = _finish_partial(W, info["P1"], info["d"], zg + 0.008, info["psi"], pitch)
        else:
            W = _finish_tool(W, info["P1"], info["d"], zg + 0.008, info["psi"], 0.03, ztr, pitch)
    else:
        return None, ip
    return W, info


def _plan_cue(C, T, kl, zg, tcp_now, c7, ztr=_ZTR, partial=False, low=False, obstacles=None):
    tip = kl[0]
    lift = max(zg + 0.10, ztr)
    W, info = _plan_tool_push(C, T, tip, _CUBE_H + 0.008 + 0.025, _CUBE_H + 0.008 - 0.004, zg, tcp_now, c7,
                              axis_req="+d", z_lift=lift, z_push_off=0.003, dev=0.6, dev_w=1.5, low=low,
                              obstacles=obstacles)
    if W is None:
        return None, info
    if partial:
        return _finish_partial(W, info["P1"], info["d"], zg + 0.003, info["psi"]), info
    return _finish_tool(W, info["P1"], info["d"], zg + 0.003, info["psi"], 0.03, lift), info


def _plan_spatula(C, T, kl, zg, tcp_now, c7, obstacles, ztr=_ZTR):
    """Scoop the cube onto the plate (front tilted down), carry it, tilt to slide it onto T."""
    plate = kl[0]
    sig = 1.0 if plate[0] >= 0 else -1.0
    y_now = tcp_now[5]
    best = None
    for k in range(36):
        psi = 2.0 * math.pi * k / 36.0
        uw = _rot(psi, [sig, 0.0])
        pw = _rot(psi, [plate[0], plate[1]])
        start_plate = _add(C, uw, -0.075)
        P0 = [start_plate[0] - pw[0], start_plate[1] - pw[1]]
        P1 = _add(P0, uw, 0.11)
        reach = _reach_cost(P0) + _reach_cost(P1)
        rep, rc = _choose_yaw(psi, y_now, 2.0 * math.pi, c7, [P0, P1])
        open_pen = 0.0
        for ob in obstacles:
            dd = _seg_point_dist(ob, P0, start_plate)
            if dd < 0.06:
                open_pen += (0.06 - dd) * 30.0
            if _dist(ob, start_plate) < 0.07:
                open_pen += 1.0
        cost = 0.3 * rc + 4.0 * reach + open_pen
        if best is None or cost < best[0]:
            best = (cost, rep, P0, P1, uw)
    if best is None:
        return None, {}
    cost, psi, P0, P1, uw = best
    # dump pose: target ahead of the plate centre by 0.055 m along the axis
    dump_loc = [plate[0] + sig * 0.055, plate[1]]
    best2 = None
    for k in range(36):
        psi2 = 2.0 * math.pi * k / 36.0
        P3 = _tcp_for(T, dump_loc, psi2)
        rep2, rc2 = _choose_yaw(psi2, psi, 2.0 * math.pi, c7, [P3])
        cost2 = 0.3 * rc2 + 4.0 * _reach_cost(P3, 0.1)
        if best2 is None or cost2 < best2[0]:
            best2 = (cost2, rep2, P3)
    cost2, psi2, P3 = best2
    pitch_s = 0.127 * sig
    zs = zg + 0.021
    cur = [tcp_now[0], tcp_now[1]]
    W = []
    W.append(_wp(cur, max(ztr, tcp_now[2]), y_now, -1, 0.0, lin=0.004))
    W.append(_wp(P0, ztr, psi, -1, 0.0, lin=0.007, ang=0.03, hold=5))
    W.append(_wp(P0, zs + 0.05, psi, -1, pitch_s, lin=0.005, ang=0.01))
    W.append(_wp(P0, zs, psi, -1, pitch_s, lin=0.002, hold=8))
    W.append(_wp(P1, zs, psi, -1, pitch_s, lin=0.004, hold=5))
    P1b = _add(P1, uw, -0.02)
    P1c = _add(P1b, uw, 0.045)
    W.append(_wp(P1b, zs, psi, -1, pitch_s, lin=0.003))
    W.append(_wp(P1c, zs, psi, -1, pitch_s, lin=0.002, hold=5))
    W.append(_wp(P1c, zs + 0.012, psi, -1, 0.0, lin=0.001, ang=0.004, hold=5))
    W.append(_wp(P1c, zs + 0.04, psi, -1, 0.0, lin=0.002, hold=5))
    zc = max(0.17, ztr - 0.05)
    W.append(_wp(P1c, zc, psi, -1, 0.0, lin=0.003, hold=5))
    W.append(_wp(P3, zc, psi2, -1, 0.0, lin=0.003, ang=0.012, hold=10))
    zd = zg + 0.074
    W.append(_wp(P3, zd, psi2, -1, 0.0, lin=0.002, hold=10))
    W.append(_wp(P3, zd, psi2, -1, 0.30 * sig, lin=0.002, ang=0.005, hold=40))
    W.append(_wp(P3, zd + 0.06, psi2, -1, 0.30 * sig, lin=0.002, hold=10))
    W.append(_wp(P3, ztr, psi2, -1, 0.0, lin=0.004, ang=0.01, hold=20))
    return W, {"psi": psi, "psi2": psi2, "P0": P0, "P1": P1, "P3": P3, "cost": cost, "cost2": cost2}


def _ramp_release(ramp, C, T, rb):
    """Release point on the ramp (xy), surface height there, and expected path."""
    a, b, c = ramp[0]
    down = _unit([ramp[1][0], ramp[1][1]])
    perp = [-down[1], down[0]]
    lat_lo, lat_hi = ramp[2][0], ramp[2][1]
    s_lo, s_hi, ztop = ramp[3][0], ramp[3][1], ramp[3][2]
    cl = C[0] * perp[0] + C[1] * perp[1]
    tl = T[0] * perp[0] + T[1] * perp[1]
    lat = cl - 0.4 * (tl - cl)
    lat = max(lat_lo + 0.03, min(lat_hi - 0.03, lat)) if lat_hi - lat_lo > 0.07 else (lat_lo + lat_hi) / 2.0
    D = _dist(C, T)
    h = 0.034 + (D - 0.177) * 1.04
    h = max(0.02, min(0.8 * ztop, h))
    # walk along the down-slope line at this lateral offset and find surface height h
    best = None
    s = s_lo
    while s <= s_hi:
        p = [down[0] * s + perp[0] * lat, down[1] * s + perp[1] * lat]
        z = a * p[0] + b * p[1] + c
        if best is None or abs(z - h) < best[0]:
            best = (abs(z - h), p, z, s)
        s += 0.004
    if best is None:
        return None
    _, p, z, s = best
    s = max(s_lo + 0.02, min(s_hi - 0.03, s))
    p = [down[0] * s + perp[0] * lat, down[1] * s + perp[1] * lat]
    z = a * p[0] + b * p[1] + c
    return {"xy": p, "zsurf": z, "h": h, "lat": lat, "down": down}


def _plan_ramp_release(ramp, C, T, rb, tcp_now, c7):
    rel = _ramp_release(ramp, C, T, rb)
    if rel is None:
        return None, {}
    y_now = tcp_now[5]
    slope = math.hypot(ramp[0][0], ramp[0][1])
    # ball centre must sit r / cos(theta) above the sloped surface
    zr = rel["zsurf"] + rb * math.sqrt(1.0 + slope * slope) + 0.006
    cur = [tcp_now[0], tcp_now[1]]
    zt = max(0.26, ramp[3][2] + 0.09)
    up = _add(rel["xy"], rel["down"], -0.03)
    W = []
    W.append(_wp(cur, zt, y_now, -1, 0.0, lin=0.005))
    W.append(_wp(rel["xy"], zt, y_now, -1, 0.0, lin=0.006, hold=5))
    W.append(_wp(rel["xy"], zr + 0.03, y_now, -1, 0.0, lin=0.004))
    W.append(_wp(rel["xy"], zr, y_now, -1, 0.0, lin=0.0015, hold=15))
    W.append(_wp(rel["xy"], zr, y_now, 1, 0.0, lin=0.002, hold=10))
    W.append(_wp(up, zr + 0.06, y_now, 1, 0.0, lin=0.006))
    W.append(_wp(up, zt + 0.05, y_now, 1, 0.0, lin=0.008, hold=60))
    W.append(_wp([-0.25, 0.0], 0.40, 0.0 if abs(y_now) < 1.6 else y_now, 1, 0.0, lin=0.01, ang=0.04, hold=120))
    return W, rel


def _plan_grasp(xy, z, yaw, tcp_now, lift_to, approach_z=0.18, settle=5):
    cur = [tcp_now[0], tcp_now[1]]
    W = []
    za = max(approach_z, z + 0.06)
    if tcp_now[2] < za - 0.01:
        W.append(_wp(cur, za, tcp_now[5], 1, 0.0, lin=0.005))
    W.append(_wp(xy, za, yaw, 1, 0.0, lin=0.008, ang=0.04, hold=3))
    W.append(_wp(xy, z + 0.04, yaw, 1, 0.0, lin=0.005))
    W.append(_wp(xy, z, yaw, 1, 0.0, lin=0.0015, hold=settle))
    W.append(_wp(xy, z, yaw, -1, 0.0, lin=0.002, hold=22))
    W.append(_wp(xy, z + 0.03, yaw, -1, 0.0, lin=0.0015, hold=3))
    W.append(_wp(xy, lift_to, yaw, -1, 0.0, lin=0.003, hold=10))
    return W


def _plan_gripper_push(C, T, tcp_now, c7):
    d, D = _push_line(C, T)
    P0 = _add(C, d, -(_CUBE_H + 0.012 + 0.02))
    P1 = _add(T, d, -(_CUBE_H + 0.012))
    yaw, _ = _choose_yaw(_ang(d) + math.pi / 2.0, tcp_now[5], math.pi, c7, [P0, P1])
    cur = [tcp_now[0], tcp_now[1]]
    W = [_wp(cur, max(0.15, tcp_now[2]), tcp_now[5], -1, lin=0.006),
         _wp(P0, 0.15, yaw, -1, lin=0.008, hold=5),
         _wp(P0, 0.05, yaw, -1, lin=0.005),
         _wp(P0, 0.02, yaw, -1, lin=0.002, hold=5),
         _wp(_add(P1, d, -0.02), 0.02, yaw, -1, lin=0.003),
         _wp(P1, 0.02, yaw, -1, lin=0.0015, hold=20),
         _wp(_add(P1, d, -0.03), 0.02, yaw, -1, lin=0.002),
         _wp(_add(P1, d, -0.03), 0.20, yaw, -1, lin=0.005, hold=20)]
    return W, {"P0": P0, "P1": P1}


def _plan_place(T, tcp_now, zc):
    cur = [tcp_now[0], tcp_now[1]]
    W = [_wp(cur, 0.15, tcp_now[5], -1, lin=0.004),
         _wp(T, 0.15, tcp_now[5], -1, lin=0.006, hold=5),
         _wp(T, zc + 0.02, tcp_now[5], -1, lin=0.003),
         _wp(T, zc + 0.004, tcp_now[5], -1, lin=0.0015, hold=10),
         _wp(T, zc + 0.004, tcp_now[5], 1, lin=0.002, hold=15),
         _wp(T, 0.20, tcp_now[5], 1, lin=0.005, hold=20)]
    return W, {}
