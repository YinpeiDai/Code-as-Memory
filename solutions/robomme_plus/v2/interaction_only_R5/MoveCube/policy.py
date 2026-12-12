"""MoveCube policy: analyse the reset video (which manner/tool, cube-relative trajectory), re-target the
demonstrated trajectory to the new cube/target/tool layout, and execute it."""

ROLL = -math.pi
Z_SAFE = 0.15
Z_CARRY = 0.20
YAW_C = 0.785          # yaw at which wrist joint 7 is mid-range (start pose)
YAW_LO, YAW_HI = -1.5, 3.1
BASE = (-0.615, 0.0)   # assumed robot base location (start TCP is ~0.55 m in front of it)
MEM = ("stage", "mode", "demo", "scene", "plan", "log", "tries")


def _reach_cost(p):
    r = math.hypot(p[0] - BASE[0], p[1] - BASE[1])
    return 10.0 * max(0.0, 0.30 - r) + 10.0 * max(0.0, r - 0.80)


def _yaw_cost(ys):
    pen = sum(10.0 for y in ys if y < YAW_LO or y > YAW_HI)
    return pen + max(abs(y - YAW_C) for y in ys)


def _near_rep(a):
    """Representative of angle a (mod 2pi) closest to YAW_C."""
    return YAW_C + _wrap(a - YAW_C)


def _pose(x, y, z, yaw, pitch=0.0):
    return [float(x), float(y), float(z), ROLL, float(pitch), float(yaw)]


def _yaw_path(p0, p1, y0, y1, z0, z1, max_rot=0.8):
    """Waypoints from (p0,z0,y0) to (p1,z1,y1) with yaw increments <= max_rot (keeps rotation direction)."""
    n = int(max(1, math.ceil(abs(y1 - y0) / max_rot)))
    out = []
    for k in range(1, n + 1):
        t = k / n
        out.append(_pose(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, z0 + (z1 - z0) * t, y0 + (y1 - y0) * t))
    return out


def _ret(mem, stage, log, act):
    mem["stage"] = stage
    mem["log"] = log[-1500:]
    return {"memory": mem, "act": act}


def perceive_decide(obs, goal, memory, last):
    """State machine. 'init' analyses the reset video; 'perceive' localises cube/target/tool; then the policy
    grasps the demonstrated tool if any and replays the re-targeted demonstration segment."""
    mem = {k: memory.get(k) for k in MEM}
    stage = mem["stage"] or "init"
    cur = obs.current
    tcp = [float(v) for v in cur.tcp]
    log = mem["log"] or ""
    hold = {"tool": "act_gripper", "args": {"grip": 1.0, "steps": 3}}
    if stage == "init":
        demo = _analyze_demo([f for f in obs.frames if f.phase == "demo"])
        mem["demo"] = demo
        mem["mode"] = demo["mode"]
        mem["tries"] = 0
        log += "init mode=%s (%s); " % (demo["mode"], demo.get("why"))
        stage = "perceive"
    demo = mem["demo"]
    mode = mem["mode"]
    if mode == "none":
        return _ret(mem, "done", log, hold)
    if stage in ("perceive", "survey_done"):
        P = _frame_points(cur)
        sc = {"cube": _find_cube(P), "target": _find_target(P), "pegs": _find_pegs(P), "cube_yaw": _cube_yaw(P),
              "yball": _find_yball(P), "ramp": _find_ramp(P)}
        sc["pegs"] = sc["pegs"] + _find_hammers(P)
        if sc["yball"] is not None:
            yb = sc["yball"]
            sc["pegs"].append({"type": "yball", "handle": yb["xy"], "axis": 0.0, "tip_along": 0.0, "side": 1.0,
                               "handle_ztop": yb["ztop"], "pink_cells": 0})
        if stage == "survey_done" and mem["scene"]:
            old = mem["scene"]
            for k in ("cube", "target", "cube_yaw", "yball", "ramp"):
                if old.get(k) is not None:
                    sc[k] = old[k]
            sc["pegs"] = sc["pegs"] + list(old.get("pegs", []))
        if mode in ("tool", "ramp"):
            want = demo["ptype"] if mode == "tool" else "yball"
            cands = [p for p in sc["pegs"] if p["type"] == want]
            if not cands and stage == "perceive":
                mem["scene"] = sc
                log += "no %s tool visible, survey; " % want
                return _ret(mem, "survey_done", log, {"tool": "act_path", "args": {
                    "waypoints": [_pose(-0.30, 0.0, 0.40, 0.0)], "grip": 1.0}})
            if not cands:
                log += "tool %s not found, using best other; " % want
                cands = sorted(sc["pegs"], key=lambda p: -p["pink_cells"])
            sc["pegs"] = cands[:1]
        mem["scene"] = sc
        stage = "plan"
    sc = mem["scene"]
    if sc["cube"] is None or sc["target"] is None:
        return _ret(mem, "done", log + "missing cube/target; ", hold)
    cube, target = sc["cube"]["xy"], sc["target"]["xy"]
    if mode == "tool" and not sc["pegs"]:
        return _ret(mem, "done", log + "no tool at all; ", hold)
    if mode == "ramp":
        return _ramp_policy(mem, stage, log, sc, demo, cur, tcp)
    if stage == "plan":
        peg = sc["pegs"][0] if mode == "tool" else None
        mem["plan"] = _retarget(demo, cube, target, peg, sc.get("cube_yaw", 0.0))
        pl = mem["plan"]
        log += "plan cost=%.2f mir=%s dl=%.2f n=%d; " % (pl["cost"], pl["mirror"], pl["dl"], len(pl["traj"]))
        stage = "start" if mode == "tool" else "to_seg"
    pl = mem["plan"]
    tr = pl["traj"]
    if stage == "done":
        return _ret(mem, "done", log, {"tool": "act_gripper", "args": {"grip": tr[-1][5], "steps": 5}})
    if mode == "tool":
        peg = sc["pegs"][0]
        h = peg["handle"]
        zg = max(0.008, peg["handle_ztop"] + (demo["grasp_z"] - demo["peg"]["handle_ztop"]))
        yg = pl["yaw_grasp"]
        if stage == "start":
            y0 = yg + _wrap(tcp[5] - yg)
            z0 = max(min(tcp[2], 0.3), Z_SAFE)
            wps = [_pose(tcp[0], tcp[1], z0, y0)] + _yaw_path(tcp, h, y0, yg, z0, 0.12)
            return _ret(mem, "descend", log, {"tool": "act_path", "args": {"waypoints": wps, "grip": 1.0}})
        if stage == "descend":
            return _ret(mem, "close", log, {"tool": "act_path", "args": {"waypoints": [
                _pose(h[0], h[1], 0.06, yg), _pose(h[0], h[1], zg, yg)], "grip": 1.0, "lin_step": 0.004}})
        if stage == "close":
            return _ret(mem, "lift", log, {"tool": "act_gripper", "args": {"grip": -1.0, "steps": 15}})
        if stage == "lift":
            fw = float(np.mean(cur.fingers))
            log += "tool grip %.4f; " % fw
            if fw < 0.003 and (mem["tries"] or 0) < 1:
                mem["tries"] = (mem["tries"] or 0) + 1
                return _ret(mem, "perceive", log + "regrasp; ", {"tool": "act_path", "args": {
                    "waypoints": [_pose(tcp[0], tcp[1], 0.25, yg)], "grip": 1.0}})
            return _ret(mem, "to_seg", log, {"tool": "act_path", "args": {"waypoints": [
                _pose(h[0], h[1], Z_SAFE, yg)], "grip": -1.0, "lin_step": 0.006}})
    if stage == "to_seg":
        w = tr[0]
        if mode == "tool":
            y0 = pl["yaw_grasp"]
        else:
            y0 = w[4] + _wrap(tcp[5] - w[4])
        z0 = max(min(tcp[2], 0.3), Z_CARRY)
        wps = [_pose(tcp[0], tcp[1], z0, y0)] + _yaw_path(tcp, w, y0, w[4], z0, Z_CARRY)
        wps.append(_pose(w[0], w[1], w[2], w[4], w[3]))
        return _ret(mem, "replay", log, {"tool": "act_path", "args": {"waypoints": wps, "grip": w[5],
                                                                        "lin_step": 0.008, "rot_step": 0.04}})
    if stage == "replay":
        return _ret(mem, "post", log, {"tool": "act_replay", "args": {"traj": tr}})
    if stage == "post":
        P = _frame_points(cur, ("front",))
        c2 = _find_cube(P)
        if c2 is not None:
            log += "after replay cube=%s target=%s; " % (np.round(c2["xy"], 3).tolist(), np.round(target, 3).tolist())
        return _ret(mem, "done", log, {"tool": "act_gripper", "args": {"grip": tr[-1][5], "steps": 5}})
    return _ret(mem, "done", log, hold)


def _ramp_release(demo, rp, cube, target):
    """Release point on the exec ramp: same surface height as in the demo; lateral offset so the rolling ball's
    downhill line hits the cube on the side opposite the target."""
    up = np.array(rp["up"])
    perp = np.array([-up[1], up[0]])
    low = np.array(rp["low"])
    ce, te = np.array(cube), np.array(target)
    d = te - ce
    d = d / max(1e-6, float(np.linalg.norm(d)))
    q = ce - 0.04 * d
    lat = float((q - low) @ perp)
    base = low + lat * perp
    hb = float(base @ np.array(rp["coef"][:2]) + rp["coef"][2])
    a = (demo["release_h"] - hb) / max(0.05, rp["slope"])
    a = max(0.0, min(0.35, a))
    p = base + a * up
    return [float(p[0]), float(p[1])], a, lat


def _ramp_policy(mem, stage, log, sc, demo, cur, tcp):
    yb = sc.get("yball")
    rp = sc.get("ramp")
    hold = {"tool": "act_gripper", "args": {"grip": 1.0, "steps": 3}}
    if yb is None or rp is None:
        return _ret(mem, "done", log + "ramp mode: ball/ramp missing; ", hold)
    b = yb["xy"]
    zg = max(0.008, yb["ztop"] + demo["grasp_dz"])
    yaw = 0.0
    if stage == "plan":
        p, a, lat = _ramp_release(demo, rp, sc["cube"]["xy"], sc["target"]["xy"])
        mem["plan"] = {"release": p, "along": a, "lat": lat, "z": demo["release_z"], "traj": [[0, 0, 0, 0, 0, 1.0]]}
        log += "ramp release=%s a=%.3f lat=%.3f; " % (np.round(p, 3).tolist(), a, lat)
        stage = "start"
    pl = mem["plan"]
    r = pl["release"]
    if stage == "start":
        return _ret(mem, "descend", log, {"tool": "act_path", "args": {"waypoints": [
            _pose(tcp[0], tcp[1], max(min(tcp[2], 0.3), Z_SAFE), yaw), _pose(b[0], b[1], 0.12, yaw)], "grip": 1.0}})
    if stage == "descend":
        return _ret(mem, "close", log, {"tool": "act_path", "args": {"waypoints": [
            _pose(b[0], b[1], 0.06, yaw), _pose(b[0], b[1], zg, yaw)], "grip": 1.0, "lin_step": 0.004}})
    if stage == "close":
        return _ret(mem, "carry", log, {"tool": "act_gripper", "args": {"grip": -1.0, "steps": 15}})
    if stage == "carry":
        log += "ball grip %.4f; " % float(np.mean(cur.fingers))
        return _ret(mem, "lower", log, {"tool": "act_path", "args": {"waypoints": [
            _pose(b[0], b[1], Z_CARRY, yaw), _pose(r[0], r[1], Z_CARRY, yaw)], "grip": -1.0, "lin_step": 0.008}})
    if stage == "lower":
        return _ret(mem, "release", log, {"tool": "act_path", "args": {"waypoints": [
            _pose(r[0], r[1], pl["z"], yaw)], "grip": -1.0, "lin_step": 0.004}})
    if stage == "release":
        return _ret(mem, "retreat", log, {"tool": "act_gripper", "args": {"grip": 1.0, "steps": 10}})
    if stage == "retreat":
        return _ret(mem, "done", log, {"tool": "act_path", "args": {"waypoints": [
            _pose(r[0], r[1], Z_CARRY, yaw)], "grip": 1.0, "lin_step": 0.006}})
    return _ret(mem, "done", log, hold)
