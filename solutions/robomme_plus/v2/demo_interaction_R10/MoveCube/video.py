"""Analyse the task-provided video (phase 'demo' frames) to infer the manner of moving the cube."""


def _demo_frames(frames):
    return [f for f in frames if getattr(f, "phase", "") == "demo"]


def _analyse_video(frames):
    """Return {'manner', 'ref_tool', 'info'} inferred from the video frames.

    manner: 'pick_place' (cube grasped and carried), 'tool' (a tool handle grasped and used
    to push), 'gripper_push' (gripper closes on nothing / never grasps)."""
    vid = _demo_frames(frames)
    info = {"n_video": len(vid)}
    if len(vid) < 5:
        return {"manner": "unknown", "ref_tool": None, "info": info}
    widths = []
    for f in vid:
        fw = getattr(f, "fingers", None)
        widths.append(float(np.sum(fw)) if fw is not None else -1.0)
    widths = np.array(widths)
    scene0 = _scene(vid[0])
    cube0 = scene0["cube"]
    info["cube0"] = cube0["xy"] if cube0 else None
    if widths.min() < 0:
        return _analyse_video_visual(vid, scene0, info)
    close_i = None
    for i in range(1, len(vid)):
        if widths[i] < 0.07 and widths[:i].max() > 0.075:
            close_i = i
            break
    if close_i is None:
        info["reason"] = "gripper never closed"
        return {"manner": "gripper_push", "ref_tool": None, "info": info}
    # width once the fingers settle
    seg = widths[close_i:min(len(vid), close_i + 60)]
    settle = close_i
    for i in range(close_i + 1, min(len(vid), close_i + 80)):
        if abs(widths[i] - widths[i - 1]) < 2e-4 and widths[i] < 0.07:
            settle = i
            break
    w = float(widths[settle])
    tcp = np.asarray(vid[close_i].tcp, dtype=float)
    P = tcp[:2]
    info.update({"close_i": close_i, "width": w, "grasp_xyz": [float(tcp[0]), float(tcp[1]), float(tcp[2])]})
    dcube = float(np.linalg.norm(P - np.array(cube0["xy"]))) if cube0 else 9.0
    best, dt = None, 9.0
    for t in scene0["tools"]:
        d = float(np.linalg.norm(P - np.array(t["handle"])))
        if d < dt:
            best, dt = t, d
    info["dcube"] = dcube
    info["dtool"] = dt
    ball0 = scene0["ball"]
    dball = float(np.linalg.norm(P - np.array(ball0["xyz"][:2]))) if ball0 else 9.0
    info["dball"] = dball
    # did the gripper re-open later (place)?
    reopened = bool(widths[settle:].max() > 0.075) if settle < len(widths) else False
    info["reopened"] = reopened
    if w < 0.008:
        manner = "gripper_push"
    elif dball < 0.03 and dball < dcube and dball < dt:
        manner = "ball"
    elif dcube < 0.035 and w > 0.028:
        manner = "pick_place"
    elif best is not None and dt < 0.06:
        manner = "tool"
    elif w > 0.032:
        manner = "pick_place"
    elif best is not None:
        manner = "tool"
    else:
        manner = "pick_place" if dcube < 0.06 else "gripper_push"
    # does the video lift the cube while a tool is held? (paddle used as a scoop / carrier)
    carry = False
    if manner == "tool":
        for f in vid[settle::max(1, (len(vid) - settle) // 60)]:
            zt = _cube_ztop_any(f)
            if zt is not None and zt > 0.062:
                carry = True
                break
    info["carry"] = carry
    return {"manner": manner, "ref_tool": best if manner == "tool" else None, "info": info, "carry": carry}


def _cube_ztop_any(frame):
    """95th-percentile height of red (cube) pixels, including a lifted cube; None if not visible."""
    pw, valid = _world_points(frame)
    a = np.asarray(frame.front_rgb, dtype=float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = (r > 70) & (g < 0.3 * r) & (b < 0.3 * r) & valid & (pw[..., 2] > 0.003) & (pw[..., 2] < 0.4)
    if red.sum() < 15:
        return None
    return float(np.percentile(pw[red][:, 2], 95))


def _analyse_video_visual(vid, scene0, info):
    """Fallback without proprioception: lifted cube -> pick_place; moved tool -> tool."""
    info["reason"] = "visual fallback"
    lifted = False
    for f in vid[:: max(1, len(vid) // 40)]:
        s = _scene(f)
        if s["cube"] and s["cube"]["ztop"] > 0.07:
            lifted = True
            break
    if lifted:
        return {"manner": "pick_place", "ref_tool": None, "info": info}
    last = _scene(vid[-1])
    moved = None
    for t in scene0["tools"]:
        near = min([float(np.linalg.norm(np.array(t["handle"]) - np.array(u["handle"]))) for u in last["tools"]] or [9.0])
        if near > 0.03:
            moved = t
    if moved is not None:
        return {"manner": "tool", "ref_tool": moved, "info": info}
    return {"manner": "gripper_push", "ref_tool": None, "info": info}
