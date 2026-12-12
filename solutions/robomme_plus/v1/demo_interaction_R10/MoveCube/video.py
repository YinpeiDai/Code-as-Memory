"""Reset-video analysis: which object did the demonstrator grasp, and what did it do with it."""


def _video_events(frames):
    """Gripper close/open events from measured finger widths of the demo-phase frames."""
    fw = [float(np.asarray(f.fingers, dtype=float).mean()) for f in frames]
    grasp = None
    release = None
    for i in range(1, len(fw)):
        if grasp is None and fw[i] < 0.033 and max(fw[: i + 1]) > 0.036:
            # wait until the fingers settle
            j = i
            while j + 1 < len(fw) and fw[j + 1] < fw[j] - 1e-4:
                j += 1
            grasp = j
        elif grasp is not None and release is None and i > grasp + 5 and fw[i] > 0.036:
            release = i
    return grasp, release, fw


def _classify_video(frames):
    """Return (manner, info) from the task-provided reset video frames."""
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    if len(demo) < 5:
        return "unknown", {"reason": "no video"}
    gi, ri, fw = _video_events(demo)
    if gi is None:
        return "unknown", {"reason": "no grasp in video"}
    g = np.asarray(demo[gi].tcp, dtype=float)
    S = _scene(demo[0])
    cands = []
    for tl in S["tools"]:
        d = math.hypot(tl["grasp"][0] - g[0], tl["grasp"][1] - g[1])
        cands.append((d, tl["kind"]))
    for b in S["balls"]:
        d = math.hypot(b["c"][0] - g[0], b["c"][1] - g[1])
        cands.append((d, "ramp"))
    if S["cube"] is not None:
        d = math.hypot(S["cube"][0] - g[0], S["cube"][1] - g[1])
        cands.append((d + 0.005, "pick"))
    cands.sort(key=lambda q: q[0])
    info = {"grasp_frame": int(gi), "release_frame": -1 if ri is None else int(ri),
            "grasp": [float(q) for q in g[:3]], "cands": [[round(c[0], 3), c[1]] for c in cands[:4]],
            "closed_width": round(fw[min(gi + 3, len(fw) - 1)], 4)}
    manner = "unknown"
    if cands and cands[0][0] < 0.06:
        manner = cands[0][1]
    # trajectory-based cross checks
    if g[2] > 0.07 and manner != "club":
        info["note"] = "high grasp suggests club"
        if any(c[1] == "club" and c[0] < 0.1 for c in cands):
            manner = "club"
    if ri is not None and manner not in ("ramp", "pick"):
        info["note2"] = "released mid video"
    return manner, info
