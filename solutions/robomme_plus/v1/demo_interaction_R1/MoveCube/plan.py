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


def _tool_model(tool):
    """Contact geometry of a perceived tool, relative to the planned grasp point (grasp-time world frame)."""
    kind = tool["kind"]
    gx, gy, gz = tool["grasp"]
    a = np.array(tool["axis"], dtype=float)
    a = a / (np.linalg.norm(a) + 1e-9)
    n = np.array([-a[1], a[0]])
    if kind == "club":
        g = [gx - 0.015, gy, max(0.05, gz - 0.025)]
    else:
        g = [gx - 0.008, gy, max(0.013, gz - 0.009)]
    E = np.asarray(tool["end_pts"], dtype=float)
    ec = np.asarray(tool["end_c"], dtype=float)
    m = {"kind": kind, "grasp": g, "phi0": float(math.atan2(a[1], a[0]))}
    if kind == "ballstick":
        r = float(np.clip(0.5 * float(E[:, 2].max()), 0.012, 0.025))
        c = [float(ec[0]) - 0.35 * r - g[0], float(ec[1]) - g[1]]
        m.update({"k": c, "r": r, "push_dz": 0.006})
        m["phi0"] = float(math.atan2(c[1], c[0]))
    elif kind == "club":
        c = [float(ec[0]) - 0.004 - g[0], float(ec[1]) - g[1]]
        m.update({"k": c, "r": 0.012, "push_dz": 0.002})
        m["phi0"] = float(math.atan2(c[1], c[0]))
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
    return m


J7_LIM = 2.6
J7_HOME = 0.785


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


def _reach_ok(p):
    d = math.hypot(p[0] - BASE_XY[0], p[1] - BASE_XY[1])
    return 0.18 <= d <= 0.80 and p[0] > -0.55 and abs(p[1]) < 0.55


def _push_geometry(m, C, T, delta, back=0.03):
    """Tool axis world angle, contact start/end and TCP start/end for one push with angle offset delta."""
    d = [T[0] - C[0], T[1] - C[1]]
    D = math.hypot(d[0], d[1])
    if D < 1e-6:
        d = [1.0, 0.0]
        D = 0.0
    dh = [d[0] / max(D, 1e-9), d[1] / max(D, 1e-9)]
    ang = math.atan2(dh[1], dh[0])
    kind = m["kind"]
    if kind == "hook":
        phi = ang + math.pi + delta
        c0 = [C[0] - back * dh[0], C[1] - back * dh[1]]
        c1 = [T[0], T[1]]
    elif kind == "spatula" or kind == "gripper":
        phi = ang + delta
        off = CUBE_HALF + m["r"]
        c0 = [C[0] - (off + back) * dh[0], C[1] - (off + back) * dh[1]]
        c1 = [T[0] - (off - 0.002) * dh[0], T[1] - (off - 0.002) * dh[1]]
    else:
        phi = ang + delta
        off = CUBE_HALF + m["r"]
        c0 = [C[0] - (off + back) * dh[0], C[1] - (off + back) * dh[1]]
        c1 = [T[0] - (off - 0.002) * dh[0], T[1] - (off - 0.002) * dh[1]]
    # rotation of the tool relative to grasp time
    kang = math.atan2(m["k"][1], m["k"][0]) if kind in ("ballstick", "club") else m["phi0"]
    rot = _wrap(phi - kang)
    k = _rot(m["k"], rot)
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


def _choose_push(m, C, T, psi_g, model_pts=None, obst=None, deltas=None, j7_g=None, p_g=None):
    """Pick an angle offset / wrist yaw for the push that is reachable, collision free and joint-7 feasible."""
    if deltas is None:
        if m["kind"] == "spatula":
            base = [math.pi / 2, -math.pi / 2]
            deltas = [b + e for b in base for e in (0.0, 0.25, -0.25, 0.5, -0.5)]
        elif m["kind"] == "hook":
            deltas = [0.0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6]
        else:
            deltas = [0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0]
    if p_g is None:
        p_g = m["grasp"]
    best = None
    for dl in deltas:
        G = _push_geometry(m, C, T, dl)
        if j7_g is None:
            yaws = [(y, 0.0) for y in _yaw_options(psi_g + G["rot"])]
        else:
            pk = _pick_yaw(psi_g + G["rot"], j7_g, p_g, psi_g, G["p0"], G["p1"])
            yaws = [(pk[1], pk[3])]
        for yaw, over in yaws:
            cost = abs(dl if m["kind"] != "spatula" else abs(dl) - math.pi / 2) * 1.0
            cost += 0.15 * abs(yaw - psi_g) + 10.0 * over
            if not (_reach_ok(G["p0"]) and _reach_ok(G["p1"])):
                cost += 10.0
            ncol = 0
            if model_pts is not None and obst is not None:
                for f in (0.0, 0.5, 1.0):
                    p = [G["p0"][0] + f * (G["p1"][0] - G["p0"][0]), G["p0"][1] + f * (G["p1"][1] - G["p0"][1])]
                    ncol += _collisions(_tool_poly(m, model_pts, G["rot"], p), obst)
                cost += 0.05 * ncol
            if best is None or cost < best[0]:
                best = (cost, dl, yaw, G, ncol)
    return best
