"""Reading the task-provided video: which object did the demonstrator grasp?"""


def _fsum(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return None
    return float(np.sum(np.asarray(f, dtype=float)))


def _demo_frames(frames):
    return [f for f in frames if getattr(f, "phase", "") == "demo"]


def _first_grasp(demo):
    """Index of the first stable closed-gripper frame, TCP there, held width."""
    n = len(demo)
    s = [_fsum(f) for f in demo]
    if n < 5 or any(v is None for v in s):
        return None
    open_w = max(s)
    if open_w < 0.03:
        return {"index": -1, "tcp": None, "held": s[-1]}
    k0 = 0
    while k0 < n and s[k0] < open_w - 0.003:
        k0 += 1
    for k in range(k0, n - 3):
        if s[k] < open_w - 0.006 and s[k + 1] < open_w - 0.006 and s[k + 3] < open_w - 0.006:
            k2 = k
            while k2 + 1 < n and abs(s[k2 + 1] - s[k2]) > 0.0004 and k2 < k + 40:
                k2 += 1
            tcp = getattr(demo[k], "tcp", None)
            if tcp is None:
                return None
            tcp = [float(v) for v in np.asarray(tcp, dtype=float)]
            held = s[min(n - 1, k2 + 10)]
            return {"index": k, "tcp": tcp, "held": held}
    return {"index": -1, "tcp": None, "held": 0.0}


def _detect_manner(frames):
    """Return (manner, info).  manner in hook/ballstick/spatula/cue/ramp/pick/push/unknown."""
    demo = _demo_frames(frames)
    info = {"n_demo": len(demo)}
    if len(demo) < 5:
        return "unknown", info
    sc0 = _scene(demo[0])
    g = _first_grasp(demo)
    info["grasp"] = g
    if sc0 is None:
        return "unknown", info
    if g is not None and g["tcp"] is not None:
        if g["held"] < 0.004:
            return "push", info
        gx, gy, gz = g["tcp"][0], g["tcp"][1], g["tcp"][2]
        cands = []
        for t in sc0["tools"]:
            cands.append((_dist([gx, gy], t["grip"]), t["kind"], t))
        if sc0["ball"] is not None:
            cands.append((_dist([gx, gy], sc0["ball"]["xy"]), "ramp", None))
        if sc0["cube"] is not None:
            cands.append((_dist([gx, gy], sc0["cube"]["xy"]), "pick", None))
        if gz > 0.07:
            cues = [c for c in cands if c[1] == "cue"]
            if cues:
                cands = cues
        if cands:
            cands.sort(key=lambda q: q[0])
            d, kind, t = cands[0]
            info["match_dist"] = d
            if d < 0.08:
                if t is not None:
                    info["tool_len"] = t["length"]
                    sc_k = t["feat"].get("score")
                    info["scores"] = sc_k
                    if sc_k:
                        # held finger width as a weak tie-breaker (hook handles were
                        # wider in the recordings: ~0.028 vs ballstick ~0.022)
                        adj = dict(sc_k)
                        w = g["held"]
                        if w >= 0.026:
                            adj["hook"] = adj.get("hook", 0.0) + 0.4
                        elif w <= 0.0232:
                            adj["ballstick"] = adj.get("ballstick", 0.0) + 0.4
                        kind = max(adj, key=lambda q: adj[q])
                return kind, info
    elif g is not None and g["index"] < 0:
        return "push", info
    # fallback: which object moved during the video
    sc1 = _scene(demo[-1])
    if sc1 is not None:
        best = None
        for t in sc0["tools"]:
            moved = min([_dist(t["grip"], t2["grip"]) for t2 in sc1["tools"] if t2["kind"] == t["kind"]] or [1.0])
            if moved > 0.03 and (best is None or moved > best[0]):
                best = (moved, t["kind"])
        if best is not None:
            return best[1], info
        if sc0["ball"] is not None and (sc1["ball"] is None or _dist(sc0["ball"]["xy"], sc1["ball"]["xy"]) > 0.05):
            return "ramp", info
    return "push", info


def _select_tool(sc, kind, demo_len=None):
    best, bs = None, -1e9
    for t in sc["tools"]:
        if kind == "cue":
            if t["kind"] != "cue":
                continue
            s = 1.0
        else:
            if t["kind"] == "cue":
                continue
            s = float(t["feat"]["score"].get(kind, 0.0))
            if demo_len is not None and kind != "spatula":
                s -= 4.0 * abs(t["length"] - demo_len)
        if s > bs:
            best, bs = t, s
    return best
