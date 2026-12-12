"""Decision logic for ButtonUnmaskSwap (RoboMME-Plus).

Scene: several coloured cubes are visible for the first ~10 frames, then white containers appear over every
cube and wander around the table for ~230 frames. The goal asks to press both buttons, then pick the
containers hiding named cube colours in order. The policy records cube colours/positions while visible,
keeps the arm out of the camera's view of the containers while they move (so nothing is occluded), tracks
every container through all front RGB-D frames, presses both buttons once the scene is still, and then picks
the containers hiding the goal colours in goal order (non-final picks are put back down).
"""

TOP_BIAS = (-0.006, 0.001)     # grasp TCP minus detected container-top centre (regular RoboMME calibration)
BUTTON_BIAS_X = -0.023         # press TCP minus visible button-blob centroid
BUTTON_BIAS_Y_POS = 0.005      # for the +y button
BUTTON_BIAS_Y_NEG = -0.0013    # for the -y button
STATIC_FRAMES = 10             # tracked containers still for this many frames -> shuffling is over
HOVER_Z = 0.30                 # hover height: above the top edge of the front camera's view


def _parse_goal(goal):
    """Colour words that name cubes, in the order they appear in the goal."""
    words = str(goal).lower().replace(",", " ").replace(".", " ").replace(";", " ").split()
    out = []
    for i, w in enumerate(words):
        if w in COLOR_PROTOS:
            nxt = " ".join(words[i + 1:i + 3])
            if "cube" in nxt or "block" in nxt:
                out.append(w)
    if not out:
        out = [w for w in words if w in COLOR_PROTOS]
    return out


def _empty_memory():
    return {"stage": "start", "targets": [], "target_index": 0, "cube_colors": [], "cube_positions": [],
            "cube_rgbs": [], "containers": [], "velocities": [], "container_labels": [],
            "container_rgbs": [], "buttons": [], "frames_seen": 0, "static_frames": 0,
            "pick_attempts": 0, "last_pick": [], "tracking": True, "wait_calls": 0}


def _label_containers(C, mem):
    """Assign each container the cube closest to its first observed position (greedy, 6 cm gate)."""
    cpos = mem["cube_positions"]
    labels = ["none"] * len(C)
    rgbs = [[-1.0, -1.0, -1.0] for _ in C]
    used = set()
    pairs = []
    for i, c in enumerate(C):
        for j, p in enumerate(cpos):
            pairs.append((math.hypot(c[0] - p[0], c[1] - p[1]), i, j))
    pairs.sort()
    for d, i, j in pairs:
        if d < 0.06 and labels[i] == "none" and j not in used:
            labels[i] = mem["cube_colors"][j]
            rgbs[i] = mem["cube_rgbs"][j]
            used.add(j)
    return labels, rgbs


def _update_tracking(frames, mem):
    """Consume new frames: record cubes, initialise containers once they appear, then track them."""
    for f in frames:
        if getattr(f, "phase", "exec") == "demo":
            continue
        mem["frames_seen"] += 1
        if not mem["tracking"]:
            continue
        P = _container_points(f)
        if not mem["containers"]:
            comps = [c for c in _components(P) if c[2] > 150]
            if len(comps) >= 2 and mem["cube_positions"]:
                C = [[c[0], c[1]] for c in comps]
                mem["containers"] = C
                mem["velocities"] = [[0.0, 0.0] for _ in C]
                labels, rgbs = _label_containers(C, mem)
                mem["container_labels"] = labels
                mem["container_rgbs"] = rgbs
                mem["static_frames"] = 0
                continue
            cubes = _cubes(f, mem["buttons"])
            if len(cubes) >= len(mem["cube_colors"]) and len(cubes) > 0 and len(comps) == 0:
                mem["cube_positions"] = [c["xy"] for c in cubes]
                mem["cube_rgbs"] = [c["rgb"] for c in cubes]
                mem["cube_colors"] = [_name_color(c["rgb"]) for c in cubes]
            continue
        C0 = np.array(mem["containers"], dtype=np.float64)
        V0 = np.array(mem["velocities"], dtype=np.float64)
        C1, V1, got = _track_step(P, C0, V0)
        moved = float(np.abs(C1 - C0).max()) if len(C0) else 0.0
        mem["containers"] = [[float(a), float(b)] for a, b in C1]
        mem["velocities"] = [[float(a), float(b)] for a, b in V1]
        if moved > 0.0008:
            mem["static_frames"] = 0
        else:
            mem["static_frames"] += 1


def _yaw_choice(a):
    a = a % (math.pi / 2)
    if a > math.pi / 4:
        a -= math.pi / 2
    return a


def _target_container(mem, color):
    """Index of the container hiding the cube that best matches `color`."""
    best = None
    for i, rgb in enumerate(mem["container_rgbs"]):
        if rgb[0] < 0:
            continue
        d = _color_dist(rgb, color) if color in COLOR_PROTOS else (0.0 if mem["container_labels"][i] == color else 9.0)
        if best is None or d < best[0]:
            best = (d, i)
    return None if best is None else best[1]


def _target_pose(f, mem, idx):
    c = mem["containers"][idx]
    top = _container_top(f, c)
    if top is not None and math.hypot(top["x"] - c[0], top["y"] - c[1]) < 0.03 and top["n"] >= 15:
        return [top["x"] + TOP_BIAS[0], top["y"] + TOP_BIAS[1], _yaw_choice(top["yaw"])]
    return [c[0] - 0.006, c[1], 0.0]


def perceive_decide(obs, goal, memory, last):
    """Track containers in every new frame, then choose the next act: hover out of view while the containers
    shuffle, press both buttons, pick the goal containers in order (putting non-final ones back)."""
    mem = _empty_memory()
    for k in mem:
        if memory.get(k) is not None:
            mem[k] = memory[k]
    if not mem["targets"]:
        mem["targets"] = _parse_goal(goal)
    f = obs.current
    if not mem["buttons"]:
        out = []
        for b in [b for b in _buttons(f) if b[3] >= 60][:2]:
            dy = BUTTON_BIAS_Y_POS if b[1] > 0 else BUTTON_BIAS_Y_NEG
            out.append([b[0] + BUTTON_BIAS_X, b[1] + dy])
        mem["buttons"] = out
    _update_tracking(obs.frames, mem)
    stage = mem["stage"]
    act = {"tool": "act_hold", "args": {"steps": 10}}
    bx = float(np.mean([b[0] for b in mem["buttons"]])) if mem["buttons"] else -0.19
    by = float(np.mean([b[1] for b in mem["buttons"]])) if mem["buttons"] else 0.0

    if stage == "start":
        stage = "wait"

    if stage == "wait":
        ready = len(mem["containers"]) > 0 and mem["static_frames"] >= STATIC_FRAMES
        if ready or mem["wait_calls"] >= 4:
            mem["tracking"] = False
            stage = "press"
        else:
            mem["wait_calls"] += 1
            act = {"tool": "act_hover_wait", "args": {"x": bx, "y": by, "z": HOVER_Z, "max_steps": 320,
                                                     "min_steps": 60 if mem["wait_calls"] == 1 else 5}}

    if stage == "press":
        stage = "pick"
        if mem["buttons"]:
            act = {"tool": "act_press_buttons", "args": {"points": mem["buttons"]}}
            mem["stage"] = stage
            return {"memory": mem, "act": act}

    if stage == "picked" and last is not None:
        txt = str(last).lower().replace("'", '"')
        held = '"held": true' in txt
        idx = mem["target_index"]
        if not held:
            mem["pick_attempts"] += 1
            stage = "pick"
        elif idx + 1 < len(mem["targets"]):
            p = mem["last_pick"]
            act = {"tool": "act_place", "args": {"x": p[0], "y": p[1], "yaw": p[2]}}
            mem["target_index"] = idx + 1
            mem["pick_attempts"] = 0
            stage = "placed"
        else:
            stage = "done"
    elif stage == "placed":
        stage = "pick"

    if stage == "pick":
        idx = mem["target_index"]
        if idx >= len(mem["targets"]) or mem["pick_attempts"] >= 3:
            stage = "done"
        else:
            ci = _target_container(mem, mem["targets"][idx])
            if ci is None:
                stage = "done"
            else:
                pose = _target_pose(f, mem, ci)
                mem["last_pick"] = pose
                act = {"tool": "act_pick", "args": {"x": pose[0], "y": pose[1], "yaw": pose[2]}}
                stage = "picked"

    if stage == "done":
        act = {"tool": "act_hold", "args": {"steps": 30}}
    mem["stage"] = stage
    return {"memory": mem, "act": act}
