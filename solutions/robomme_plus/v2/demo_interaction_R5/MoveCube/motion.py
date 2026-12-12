"""Motion helpers: gradual absolute TCP targets with yaw/joint-7 handling."""

Q7_LIMIT = 2.65          # predicted |q7| we allow when choosing a yaw direction
STEP_CAP = 1440          # stay below the 1500 step calls per action


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _state(robot, grip):
    f = robot.now()
    tcp = np.asarray(f.tcp, dtype=float)
    return {"cmd": [float(tcp[0]), float(tcp[1]), float(tcp[2]), float(tcp[5])],
            "grip": float(grip), "n": 0}


def _q7(robot):
    j = getattr(robot.now(), "joints", None)
    if j is None or len(j) < 7:
        return 0.0
    return float(j[6])


def _choose_yaw(st, robot, desired):
    """Unwrapped yaw command equal to `desired` (mod 2pi) keeping joint 7 inside its range."""
    cur = st["cmd"][3]
    q7 = _q7(robot)
    base = _wrap(desired - cur)
    best = None
    for delta in (base, base - 2 * math.pi, base + 2 * math.pi):
        pred = q7 - delta
        ok = abs(pred) < Q7_LIMIT
        key = (0 if ok else 1, abs(delta) if ok else abs(pred))
        if best is None or key < best[0]:
            best = (key, delta)
    return cur + best[1]


def _send(robot, st, x, y, z, yaw, grip):
    if st["n"] >= STEP_CAP:
        return False
    robot.step(float(x), float(y), float(z), math.pi, 0.0, float(yaw), float(grip))
    st["n"] += 1
    st["cmd"] = [float(x), float(y), float(z), float(yaw)]
    st["grip"] = float(grip)
    return True


def _move(robot, st, xyz, yaw=None, grip=None, vmax=0.008, wmax=0.04, tol=0.004, settle_max=25):
    """Interpolate the commanded pose to (xyz, yaw) and wait until the measured TCP is close."""
    if yaw is None:
        yaw = st["cmd"][3]
    if grip is None:
        grip = st["grip"]
    tx, ty, tz = float(xyz[0]), float(xyz[1]), float(xyz[2])
    while True:
        c = st["cmd"]
        dp = np.array([tx - c[0], ty - c[1], tz - c[2]])
        dy = yaw - c[3]
        dist = float(np.linalg.norm(dp))
        if dist < 1e-6 and abs(dy) < 1e-6:
            break
        f = 1.0
        if dist > vmax:
            f = min(f, vmax / dist)
        if abs(dy) > wmax:
            f = min(f, wmax / abs(dy))
        if not _send(robot, st, c[0] + f * dp[0], c[1] + f * dp[1], c[2] + f * dp[2], c[3] + f * dy, grip):
            return False
    for _ in range(settle_max):
        tcp = np.asarray(robot.now().tcp, dtype=float)
        if np.linalg.norm(tcp[:3] - np.array([tx, ty, tz])) < tol and abs(_wrap(tcp[5] - yaw)) < 0.03:
            return True
        if not _send(robot, st, tx, ty, tz, yaw, grip):
            return False
    return True


def _hold(robot, st, n, grip=None):
    c = st["cmd"]
    g = st["grip"] if grip is None else grip
    for _ in range(n):
        if not _send(robot, st, c[0], c[1], c[2], c[3], g):
            return False
    return True


def _fingers(robot):
    f = getattr(robot.now(), "fingers", None)
    return float(np.sum(f)) if f is not None else -1.0
