"""Decision logic for ButtonUnmaskSwap (RoboMME-Plus).

Scene: several coloured cubes are visible for the first ~10 frames, then white containers appear over every
cube and wander around the table for ~230 frames. The goal asks to press both buttons, then pick the
containers hiding named cube colours in order. The policy records cube colours/positions while visible,
keeps the arm out of the camera's view of the containers while they move (so nothing is occluded), tracks
every container through all front RGB-D frames, presses both buttons once the scene is still, and then picks
the containers hiding the goal colours in goal order (non-final picks are put back down).
"""

TOP_BIAS = (0.0, 0.0)          # grasp TCP minus container-top centre seen from above by the wrist camera
BUTTON_BIAS_X = -0.023         # press TCP minus visible button-blob centroid
BUTTON_BIAS_Y_POS = 0.005      # for the +y button
BUTTON_BIAS_Y_NEG = -0.0013    # for the -y button
STATIC_FRAMES = 10             # tracked containers still for this many frames -> shuffling is over
FIRST_HOLD = 0                 # extra steps the cap is kept down in the first press round (3-step presses
                               # ended the shuffle in easy/medium; harmless but ineffective in hard)
REPRESS_AFTER = 170            # frames after the presses without the shuffle ending -> press again
MOVING_TEST = False            # diagnostic (attempts 7-8 only): pick right after the presses
MOVING_AFTER = 150             # frames after the presses without the shuffle ending -> pick moving containers
REPRESS = False                # press again if the shuffle does not end (disabled: see task_analysis)
PRESS_FRAME = 75               # target frame of the first button contact
OBSERVE = (-0.15, 0.0, 0.36)   # TCP pose whose wrist camera sees the whole table from above while the
                               # hand stays above the front camera's field of view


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
            "pick_attempts": 0, "last_pick": [], "tracking": True, "wait_calls": 0, "obstacles": [],
            "tops": [], "pending": 0, "lost": [], "presses": 0, "press_end": 0, "moving": False,
            "settle_waits": 0, "final_lift": False}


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
        P = _container_points(f, obstacles=mem["obstacles"])
        if not mem["containers"]:
            comps = [c for c in _components(P) if c[2] > 150]
            if len(comps) >= 2 and mem["cube_positions"]:
                mem["pending"] += 1
                if len(comps) >= len(mem["cube_positions"]) or mem["pending"] >= 3:
                    C = [[c[0], c[1]] for c in comps]
                    mem["containers"] = C
                    mem["velocities"] = [[0.0, 0.0] for _ in C]
                    labels, rgbs = _label_containers(C, mem)
                    mem["container_labels"] = labels
                    mem["container_rgbs"] = rgbs
                    mem["static_frames"] = 0
                continue
            if len(comps) == 0:
                cubes = _cubes(f, mem["buttons"], mem["obstacles"])
                if len(cubes) >= len(mem["cube_colors"]) and len(cubes) > 0:
                    mem["cube_positions"] = [c["xy"] for c in cubes]
                    mem["cube_rgbs"] = [c["rgb"] for c in cubes]
                    mem["cube_colors"] = [_name_color(c["rgb"]) for c in cubes]
            continue
        C0 = np.array(mem["containers"], dtype=np.float64)
        V0 = np.array(mem["velocities"], dtype=np.float64)
        lost = list(mem["lost"]) if len(mem["lost"]) == len(C0) else [0] * len(C0)
        C1, V1, got = _track_step(P, C0, V0, lost=lost)
        C1, V1, got = _reacquire(P, C1, V1, got, lost)
        mem["lost"] = [0 if got[k] else lost[k] + 1 for k in range(len(C0))]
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
    others = [o for j, o in enumerate(mem["containers"]) if j != idx and math.hypot(o[0] - c[0], o[1] - c[1]) < 0.1]
    top = _container_top(f, c, others=others)
    if top is not None and math.hypot(top["x"] - c[0], top["y"] - c[1]) < 0.03 and top["n"] >= 15:
        return [top["x"] + TOP_BIAS[0], top["y"] + TOP_BIAS[1], _yaw_choice(top["yaw"])]
    return [c[0], c[1], 0.0]


def perceive_decide(obs, goal, memory, last):
    """Track containers in every new frame, then choose the next act: press both buttons right away, watch
    the shuffling containers from above, then pick the goal containers in order (putting non-final ones
    back)."""
    mem = _empty_memory()
    for k in mem:
        if memory.get(k) is not None:
            mem[k] = memory[k]
    f = obs.current
    first = mem["stage"] == "start"
    if first:
        mem["targets"] = _parse_goal(goal)
        mem["obstacles"] = _obstacle_cells(f)
        bt = _buttons_top(f)
        if len(bt) < 2:
            bt = []
            for b in [b for b in _buttons(f) if b[3] >= 60][:2]:
                dy = BUTTON_BIAS_Y_POS if b[1] > 0 else BUTTON_BIAS_Y_NEG
                bt.append([b[0] + BUTTON_BIAS_X, b[1] + dy])
        mem["buttons"] = bt
    _update_tracking(obs.frames, mem)
    stage = mem["stage"]
    act = {"tool": "act_hold", "args": {"steps": 10}}

    if stage == "start":
        # watch from the high observation pose (wrist camera sees the whole table, the hand is outside the
        # front camera's view) while the containers appear and start moving; press the buttons only from
        # about frame PRESS_FRAME on (attempt 3 pressed at frame 44 and failed at once; attempt 1 pressed at
        # frames ~75 and ~150 without failing; attempt 2 never pressed and failed at frame 179)
        stage = "press"
        mem["stage"] = stage
        n = max(10, PRESS_FRAME - mem["frames_seen"] - 14)
        return {"memory": mem, "act": {"tool": "act_hover_wait", "args": {
            "x": OBSERVE[0], "y": OBSERVE[1], "z": OBSERVE[2], "max_steps": n, "min_steps": n}}}

    if stage == "press" and not mem["containers"] and mem["frames_seen"] < 40:
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 3}}}

    if stage == "press":
        stage = "pressed"
        if mem["buttons"]:
            # press the button nearer to the current TCP first
            tcp = np.asarray(f.tcp, dtype=np.float64)
            pts = sorted(mem["buttons"], key=lambda b: math.hypot(b[0] - tcp[0], b[1] - tcp[1]))
            mem["presses"] += 1
            mem["stage"] = stage
            return {"memory": mem, "act": {"tool": "act_press_buttons",
                                           "args": {"points": pts, "return_to": list(OBSERVE),
                                                    "hold": FIRST_HOLD if mem["presses"] == 1 else 10}}}

    if stage == "pressed":
        mem["press_end"] = mem["frames_seen"]
        stage = "wait"

    if stage == "wait":
        since = mem["frames_seen"] - mem["press_end"]
        ready = len(mem["containers"]) > 0 and mem["static_frames"] >= STATIC_FRAMES
        if ready:
            mem["tracking"] = False
            mem["tops"] = [_target_pose(f, mem, i) for i in range(len(mem["containers"]))]
            stage = "pick"
        elif REPRESS and since > REPRESS_AFTER and mem["presses"] < 2 and mem["buttons"]:
            # the shuffle normally ends ~95 frames after the presses; press both buttons again, firmer
            tcp = np.asarray(f.tcp, dtype=np.float64)
            pts = sorted(mem["buttons"], key=lambda b: math.hypot(b[0] - tcp[0], b[1] - tcp[1]))
            mem["presses"] += 1
            mem["stage"] = "pressed"
            return {"memory": mem, "act": {"tool": "act_press_buttons",
                                           "args": {"points": pts, "return_to": list(OBSERVE), "hold": 10}}}
        elif (since > MOVING_AFTER and (mem["presses"] >= 2 or not REPRESS)) or (MOVING_TEST and since >= 0):
            # containers never stop: pick moving containers while tracking them
            mem["moving"] = True
            stage = "pick"
        else:
            mem["wait_calls"] += 1
            act = {"tool": "act_hover_wait", "args": {"x": OBSERVE[0], "y": OBSERVE[1], "z": OBSERVE[2],
                                                     "max_steps": 60, "min_steps": 5}}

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
            if mem["moving"]:
                # put it down where it is held and rise to the observation height to re-see everything
                tcp = np.asarray(f.tcp, dtype=np.float64)
                act = {"tool": "act_place", "args": {"x": float(tcp[0]), "y": float(tcp[1]),
                                                     "yaw": float(tcp[5]), "rise_z": 0.2,
                                                     "then": list(OBSERVE)}}
            mem["target_index"] = idx + 1
            mem["pick_attempts"] = 0
            stage = "placed"
        else:
            stage = "done"
    elif stage == "placed":
        stage = "pick"

    if stage == "pick":
        idx = mem["target_index"]
        if idx >= len(mem["targets"]) or mem["pick_attempts"] >= (8 if mem["moving"] else 3):
            stage = "done"
        else:
            ci = _target_container(mem, mem["targets"][idx])
            if ci is None:
                stage = "done"
            else:
                if mem["moving"] and any(l > 0 for l in mem["lost"]) and mem["settle_waits"] < 3:
                    # re-observe everything from the observation pose before committing to a target
                    mem["settle_waits"] += 1
                    mem["stage"] = "pick"
                    return {"memory": mem, "act": {"tool": "act_hover_wait", "args": {
                        "x": OBSERVE[0], "y": OBSERVE[1], "z": OBSERVE[2], "max_steps": 8, "min_steps": 8}}}
                if mem["moving"]:
                    mem["settle_waits"] = 0
                    c = mem["containers"][ci]
                    v = mem["velocities"][ci] if ci < len(mem["velocities"]) else [0.0, 0.0]
                    yaw = _target_pose(f, mem, ci)[2]
                    mem["last_pick"] = [c[0], c[1], yaw]
                    mem["stage"] = "picked"
                    return {"memory": mem, "act": {"tool": "act_pick_moving", "args": {
                        "x": c[0], "y": c[1], "vx": v[0], "vy": v[1], "yaw": yaw}}}
                pose = list(mem["tops"][ci]) if ci < len(mem["tops"]) else _target_pose(f, mem, ci)
                if mem["pick_attempts"] > 0:
                    # re-measure from the current view and jitter slightly after a failed grasp
                    alt = _target_pose(f, mem, ci)
                    pose = [alt[0], alt[1], alt[2]]
                mem["last_pick"] = pose
                act = {"tool": "act_pick", "args": {"x": pose[0], "y": pose[1], "yaw": pose[2]}}
                stage = "picked"

    if stage == "done":
        act = {"tool": "act_hold", "args": {"steps": 30}}
        if not mem["final_lift"] and mem["target_index"] < len(mem["targets"]):
            # the episode did not end after the last pick: lift higher in case the pick height was too low
            mem["final_lift"] = True
            act = {"tool": "act_lift", "args": {"z": 0.25, "steps": 10}}
    mem["stage"] = stage
    return {"memory": mem, "act": act}
