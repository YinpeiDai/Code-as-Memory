"""Tool models and push planning for MoveCube (pure geometry on perceived world points)."""

CUBE_HALF = 0.02
BASE_XY = (-0.615, 0.0)
YAW_LO = -3.3
YAW_HI = 4.2


def _rot(v, a):
    c = math.cos(a)
    s = math.sin(a)
    return [c * v[0] - s * v[1], s * v[0] + c * v[1]]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tool_model(tool, ds=0.0):
    """Contact geometry of a perceived tool, relative to the planned grasp point (grasp-time world frame).
    ds shifts the grasp along the handle axis (towards the tool end if positive)."""
    kind = tool["kind"]
    gx, gy, gz = tool["grasp"]
    a = np.array(tool["axis"], dtype=float)
    a = a / (np.linalg.norm(a) + 1e-9)
    n = np.array([-a[1], a[0]])
    if kind == "club":
        g = [gx - 0.015 + ds * a[0], gy + ds * a[1], max(0.05, gz - 0.025)]
    else:
        g = [gx - 0.008 + ds * a[0], gy + ds * a[1], max(0.013, gz - 0.009)]
    E = np.asarray(tool["end_pts"], dtype=float)
    ec = np.asarray(tool["end_c"], dtype=float)
    m = {"kind": kind, "grasp": g, "phi0": float(math.atan2(a[1], a[0]))}
    if kind == "ballstick":
        r = float(np.clip(0.5 * float(E[:, 2].max()), 0.012, 0.025))
        c = [float(ec[0]) - 0.35 * r - g[0], float(ec[1]) - g[1]]
        m.update({"k": c, "r": r, "push_dz": 0.006})
        m["phi0"] = float(math.atan2(c[1], c[0]))
        L = math.hypot(c[0], c[1])
        m["contacts"] = [{"mode": "end", "k": c, "r": r, "pen": 0.0},
                         {"mode": "side", "k": [c[0] * 0.62, c[1] * 0.62], "r": 0.007, "pen": 0.3}]
    elif kind == "club":
        c = [float(ec[0]) - 0.004 - g[0], float(ec[1]) - g[1]]
        m.update({"k": c, "r": 0.012, "push_dz": 0.002})
        m["phi0"] = float(math.atan2(c[1], c[0]))
        m["contacts"] = [{"mode": "end", "k": c, "r": 0.012, "pen": 0.0},
                         {"mode": "side", "k": [c[0] * 0.8, c[1] * 0.8], "r": 0.012, "pen": 0.4}]
    elif kind == "hook":
        rel = E[:, :2] - np.array([gx, gy])
        s = rel @ a
        l = rel @ n
        side = 1.0 if float(np.mean(l)) > 0 else -1.0
        arm = float(np.max(np.abs(l)))
        # empirical (two demo pulls): cube centre sits 0.015 short of the arm's pink centroid, 0.02 inside its tip
        ps = float(np.mean(s)) - 0.015
        pl = side * float(np.clip(arm - 0.02, 0.04, 0.085))
        pocket = (a * ps + n * pl) + np.array([gx, gy]) - np.array(g[:2])
        m.update({"k": [float(pocket[0]), float(pocket[1])], "r": 0.0, "push_dz": 0.006,
                  "arm_s": float(np.mean(s)), "side": side, "arm": arm})
        shaft = a * (0.6 * float(np.mean(s))) + np.array([gx, gy]) - np.array(g[:2])
        m["contacts"] = [{"mode": "pull", "k": m["k"], "r": 0.0, "pen": 0.0},
                         {"mode": "side", "k": [float(shaft[0]), float(shaft[1])], "r": 0.007, "pen": 1.5}]
    elif kind == "spatula":
        S = np.asarray(tool["shaft_pts"], dtype=float)
        pts = E
        if len(S):
            near = S[np.sqrt(((S[:, :2] - ec[:2]) ** 2).sum(1)) < 0.07]
            if len(near):
                pts = np.concatenate([E, near], 0)
        rel = pts[:, :2] - np.array([gx, gy])
        s = rel @ a
        l = rel @ n
        w = float(np.clip(0.5 * (l.max() - l.min()), 0.025, 0.05))
        sc = float(ec[:2] @ a - np.array([gx, gy]) @ a)
        lc = float(0.5 * (l.max() + l.min()))
        c = (a * sc + n * lc) + np.array([gx, gy]) - np.array(g[:2])
        m.update({"k": [float(c[0]), float(c[1])], "r": w, "push_dz": 0.006,
                  "s_lo": float(s.min()), "s_hi": float(s.max())})
        m["contacts"] = [{"mode": "side", "k": m["k"], "r": w, "pen": 0.0}]
    return m


J7_LIM = 2.3
J7_HOME = 0.785


def _finger_clearance(obst, g, yaw):
    """Highest obstacle point under the open fingers (lateral band 2.8-6.4 cm each side of the TCP)."""
    if obst is None or len(obst) == 0:
        return 0.0
    c = math.cos(yaw)
    s_ = math.sin(yaw)
    rel = obst[:, :2] - np.array(g[:2])
    along = rel[:, 0] * c + rel[:, 1] * s_
    lat = -rel[:, 0] * s_ + rel[:, 1] * c
    m = (np.abs(along) < 0.016) & (np.abs(lat) > 0.026) & (np.abs(lat) < 0.066)
    if not m.any():
        return 0.0
    return float(obst[m, 2].max())


def _yaw_options(psi):
    """Representatives of yaw psi within +-2 turns (joint-7 feasibility is checked separately)."""
    return [psi + 2 * math.pi * k for k in (-2, -1, 0, 1, 2)]


def _base_ang(p):
    return math.atan2(p[1] - BASE_XY[1], p[0] - BASE_XY[0])


def _j7_pred(j7, p_from, yaw_from, p_to, yaw_to):
    """Approximate wrist joint 7 after moving the TCP (gripper down): yaw ~ j1 + j3 - j5 - j7 + c, and the
    shoulder terms follow the base bearing of the TCP (fitted on demo joints, rms 0.09 rad)."""
    return j7 + (_base_ang(p_to) - _base_ang(p_from)) - (yaw_to - yaw_from)


def _pick_yaw(psi, j7, p_from, yaw_from, p_to, extra=None):
    """Unwrapped yaw equivalent to psi that keeps joint 7 inside its range, closest to yaw_from."""
    best = None
    for y in _yaw_options(psi):
        j = _j7_pred(j7, p_from, yaw_from, p_to, y)
        js = [j]
        if extra is not None:
            js.append(_j7_pred(j7, p_from, yaw_from, extra, y))
        over = max(0.0, max(abs(q) for q in js) - J7_LIM)
        cost = over * 10 + abs(y - yaw_from)
        if best is None or cost < best[0]:
            best = (cost, y, j, over)
    return best


R_MIN = 0.36
R_MAX = 0.78


D_MIN = 0.33
D_MAX = 0.76


def _shoulder_d(p, z):
    """Shoulder (0.333 m above base) to wrist (0.21 m above a downward TCP) distance."""
    r = math.hypot(p[0] - BASE_XY[0], p[1] - BASE_XY[1])
    return math.hypot(r, z + 0.21 - 0.333)


def _reach_ok(p, z=None):
    """Keep the elbow (joint 4) off its limit near the base (IK flip in R002 at d = 0.28) and stay inside the
    outer reach (unreachable step + 100-step penalty in R004 at d = 0.78)."""
    if z is not None:
        d = _shoulder_d(p, z)
        return D_MIN <= d <= D_MAX and abs(p[1]) < 0.6
    d = math.hypot(p[0] - BASE_XY[0], p[1] - BASE_XY[1])
    return R_MIN <= d <= R_MAX and abs(p[1]) < 0.55


def _seg_min_r(a, b):
    ax, ay = a[0] - BASE_XY[0], a[1] - BASE_XY[1]
    bx, by = b[0] - BASE_XY[0], b[1] - BASE_XY[1]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, -(ax * dx + ay * dy) / L2))
    return math.hypot(ax + t * dx, ay + t * dy)


def _route(a, b, rmin=0.42):
    """Intermediate XY points so that the straight travel a->b stays away from the base."""
    if _seg_min_r(a, b) >= rmin:
        return []
    aa = math.atan2(a[1] - BASE_XY[1], a[0] - BASE_XY[0])
    ab = math.atan2(b[1] - BASE_XY[1], b[0] - BASE_XY[0])
    ra = max(rmin, math.hypot(a[0] - BASE_XY[0], a[1] - BASE_XY[1]))
    rb = max(rmin, math.hypot(b[0] - BASE_XY[0], b[1] - BASE_XY[1]))
    dang = _wrap(ab - aa)
    out = []
    for f in (0.33, 0.67):
        ang = aa + f * dang
        rr = max(rmin + 0.03, ra + f * (rb - ra))
        out.append([BASE_XY[0] + rr * math.cos(ang), BASE_XY[1] + rr * math.sin(ang)])
    return out


def _push_geometry(m, C, T, delta, back=0.03, contact=None):
    """Tool axis world angle, contact start/end and TCP start/end for one stroke with angle offset delta.
    contact modes: end (tool tip pushes, cue-like), side (shaft/rim pushes broadside), pull (hook pocket)."""
    if contact is None:
        contact = m.get("contacts", [{"mode": "end", "k": m["k"], "r": m["r"]}])[0]
    mode = contact["mode"]
    d = [T[0] - C[0], T[1] - C[1]]
    D = math.hypot(d[0], d[1])
    if D < 1e-6:
        d = [1.0, 0.0]
        D = 0.0
    dh = [d[0] / max(D, 1e-9), d[1] / max(D, 1e-9)]
    ang = math.atan2(dh[1], dh[0])
    kc = contact["k"]
    if mode == "pull":
        ref = m["phi0"]
        phi = ang + math.pi + delta
        c0 = [C[0] - back * dh[0], C[1] - back * dh[1]]
        c1 = [T[0], T[1]]
    else:
        ref = math.atan2(kc[1], kc[0]) if mode == "end" else m["phi0"]
        phi = ang + delta
        off = CUBE_HALF + contact["r"]
        c0 = [C[0] - (off + back) * dh[0], C[1] - (off + back) * dh[1]]
        c1 = [T[0] - (off - 0.002) * dh[0], T[1] - (off - 0.002) * dh[1]]
    rot = _wrap(phi - ref)
    k = _rot(kc, rot)
    p0 = [c0[0] - k[0], c0[1] - k[1]]
    p1 = [c1[0] - k[0], c1[1] - k[1]]
    return {"rot": rot, "p0": p0, "p1": p1, "c0": c0, "c1": c1, "dir": dh, "D": D}


def _tool_poly(m, model_pts, rot, p):
    """World XY of sampled tool points for TCP xy p and tool rotation rot."""
    out = []
    for q in model_pts:
        r = _rot(q, rot)
        out.append([p[0] + r[0], p[1] + r[1]])
    return np.array(out)


def _collisions(poly, obst, rad=0.02):
    if obst is None or len(obst) == 0 or len(poly) == 0:
        return 0
    d = np.sqrt(((poly[:, None, :] - obst[None, :, :2]) ** 2).sum(-1))
    return int((d.min(0) < rad).sum())


def _contact_deltas(mode):
    if mode == "side":
        return [b + e for b in (math.pi / 2, -math.pi / 2) for e in (0.0, 0.25, -0.25, 0.5, -0.5)]
    if mode == "pull":
        return [0.0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6, 0.8, -0.8]
    return [0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0]


def _choose_push(m, C, T, psi_g, model_pts=None, obst=None, deltas=None, j7_g=None, p_g=None, bad=None):
    """Pick contact, angle offset and wrist yaw for a stroke that is reachable, collision free and joint-7
    feasible. Returns (cost, delta, yaw, geometry, n_collisions, contact_index)."""
    if p_g is None:
        p_g = m["grasp"]
    contacts = m.get("contacts", [{"mode": "end", "k": m["k"], "r": m["r"], "pen": 0.0}])
    best = None
    for ci, ct in enumerate(contacts):
        dls = deltas if deltas is not None else _contact_deltas(ct["mode"])
        for dl in dls:
            if ct["mode"] == "pull" and dl * m.get("side", 1.0) < -0.21:
                continue  # oblique pull towards the arm tip would slide the cube off the hook
            if bad and any(b[0] == ci and abs(b[1] - dl) < 0.3 for b in bad):
                continue  # this contact/offset already failed to move the cube
            G = _push_geometry(m, C, T, dl, contact=ct)
            if j7_g is None:
                yaws = [(y, 0.0) for y in _yaw_options(psi_g + G["rot"])]
            else:
                pk = _pick_yaw(psi_g + G["rot"], j7_g, p_g, psi_g, G["p0"], G["p1"])
                yaws = [(pk[1], pk[3])]
            for yaw, over in yaws:
                dev = abs(dl) if ct["mode"] != "side" else abs(abs(dl) - math.pi / 2)
                cost = dev + ct.get("pen", 0.0) + 0.15 * abs(yaw - psi_g) + 10.0 * over
                gz = m["grasp"][2]
                for q in (G["p0"], G["p1"]):
                    if not (_reach_ok(q) and _reach_ok(q, gz + m.get("push_dz", 0.0)) and _reach_ok(q, gz + 0.2)):
                        rr = math.hypot(q[0] - BASE_XY[0], q[1] - BASE_XY[1])
                        cost += 10.0 + 20.0 * max(R_MIN - rr, rr - R_MAX, 0.0)
                if _seg_min_r(G["p0"], G["p1"]) < R_MIN:
                    cost += 10.0
                ncol = 0
                if model_pts is not None and obst is not None:
                    for f in (0.0, 0.5, 1.0):
                        p = [G["p0"][0] + f * (G["p1"][0] - G["p0"][0]), G["p0"][1] + f * (G["p1"][1] - G["p0"][1])]
                        ncol += _collisions(_tool_poly(m, model_pts, G["rot"], p), obst)
                    cost += 0.25 * ncol
                if best is None or cost < best[0]:
                    best = (cost, dl, yaw, G, ncol, ci)
    return best
