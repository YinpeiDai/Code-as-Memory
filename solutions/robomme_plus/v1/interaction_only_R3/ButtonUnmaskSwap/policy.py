"""Decision logic for ButtonUnmaskSwap (RoboMME-Plus).

Scene (observed in training attempt 1): up to 8 coloured cubes, each covered by a white container a few steps
after reset; the containers then shuffle around the table for ~230 steps and stop. Two buttons sit in a strip
near the robot. The goal names 1-3 cube colours in pick order.

Attempt 2 showed the episode fails (step 179) if the buttons are not pressed early, so the buttons are pressed
straight away with fast, high approaches (the arm stays high, keeping the table visible), then the arm parks at its
start pose (wrist camera looks straight down at the whole table). Every frame is tracked with fused front+wrist
container-top points (tall static obstacles masked). Once all containers have been still for a while, the
containers hiding the goal colours are lifted in order, non-final ones put back where they were.
"""

STATIC_NEED = 30       # still frames required before acting
MIN_TRACK = 60         # frames tracked after covering before stillness counts
MAX_WATCH = 700        # fallback: act anyway after this many frames
STILL_EPS = 0.0012     # metres per frame regarded as still
BUTTON_BIAS_X = -0.023         # press TCP minus visible button-blob centroid (from the supplied policy)
BUTTON_BIAS_Y_POS = 0.005      # for the +y button
BUTTON_BIAS_Y_NEG = -0.0013    # for the -y button


def _canon(w):
    w = SYNONYMS.get(w, w)
    return w


def _parse_goal(goal):
    words = str(goal).lower().replace(",", " ").replace(".", " ").split()
    out = []
    for i, w in enumerate(words):
        if w == "hiding" and i + 2 < len(words):
            for j in range(i + 1, min(i + 5, len(words))):
                c = _canon(words[j])
                if c in COLORS:
                    out.append(c)
                    break
    if not out:
        for w in words:
            c = _canon(w)
            if c in COLORS:
                out.append(c)
    return out


def _empty_memory():
    return {"stage": "start", "targets": [], "target_index": 0, "cube_colors": [], "cube_positions": [],
            "containers": [], "velocities": [], "container_labels": [], "buttons": [], "button_index": 0,
            "frames_seen": 0, "track_frames": 0, "static_frames": 0, "pick_attempts": 0, "last_pick": [],
            "tracking": True, "obstacles": [], "park": []}


def _label_containers(C, colors, cpos):
    labels = ["none"] * len(C)
    used = set()
    pairs = []
    for i, c in enumerate(C):
        for j, p in enumerate(cpos):
            pairs.append((math.hypot(c[0] - p[0], c[1] - p[1]), i, j))
    pairs.sort()
    for d, i, j in pairs:
        if d < 0.06 and labels[i] == "none" and j not in used:
            labels[i] = colors[j]
            used.add(j)
    return labels


def _update_tracking(frames, mem):
    """Consume new frames: record cubes until covered, initialise container tracks, then track them."""
    for f in frames:
        mem["frames_seen"] += 1
        if not mem["tracking"]:
            continue
        if not mem["containers"]:
            blobs = _container_blobs(f, mem["obstacles"])
            if len(blobs) < 2:
                cubes = _cubes(f, mem["obstacles"], mem["buttons"])
                if len(cubes) >= len(mem["cube_colors"]) and len(cubes) > 0:
                    mem["cube_colors"] = [c[0] for c in cubes]
                    mem["cube_positions"] = [[c[1], c[2]] for c in cubes]
                continue
            if mem["cube_colors"] and len(blobs) >= min(len(mem["cube_colors"]), 3):
                C = [[b[0], b[1]] for b in blobs]
                mem["containers"] = C
                mem["velocities"] = [[0.0, 0.0] for _ in C]
                mem["container_labels"] = _label_containers(C, mem["cube_colors"], mem["cube_positions"])
                mem["static_frames"] = 0
                mem["track_frames"] = 0
            continue
        P = _top_points(f, mem["obstacles"])[:, :2]
        C0 = np.array(mem["containers"], dtype=np.float64)
        C1, V1, cnt = _track_step(P, C0, np.array(mem["velocities"], dtype=np.float64))
        lost = [k for k in range(len(cnt)) if cnt[k] < 20]
        if lost:
            # re-acquire coasting trackers on container blobs that no tracked container explains
            free = []
            for b in _container_blobs(f, mem["obstacles"]):
                dn = min(math.hypot(b[0] - C1[k][0], b[1] - C1[k][1]) for k in range(len(C1)) if k not in lost) \
                    if len(lost) < len(C1) else 1.0
                if dn > 0.035 and b[2] >= 40:
                    free.append(b)
            for k in lost:
                best, bd = None, 0.12
                for j, b in enumerate(free):
                    d = math.hypot(b[0] - C1[k][0], b[1] - C1[k][1])
                    if d < bd:
                        best, bd = j, d
                if best is not None:
                    C1[k] = [free[best][0], free[best][1]]
                    V1[k] = [0.0, 0.0]
                    free.pop(best)
        moved = float(np.abs(C1 - C0).max()) if len(C0) else 0.0
        mem["containers"] = [[float(a), float(b)] for a, b in C1]
        mem["velocities"] = [[float(a), float(b)] for a, b in V1]
        mem["track_frames"] += 1
        if moved > STILL_EPS:
            mem["static_frames"] = 0
        else:
            mem["static_frames"] += 1


def _yaw_choice(a):
    a = a % (math.pi / 2)
    if a > math.pi / 4:
        a -= math.pi / 2
    return a


def _target_container(mem, color):
    labels = mem["container_labels"]
    if color in labels:
        return labels.index(color)
    # colour word not recognised among the cubes: nearest prototype among labelled containers
    best, bd = None, 1e9
    for i, l in enumerate(labels):
        if l == "none":
            continue
        d = _proto_dist(color, l)
        if d < bd:
            best, bd = i, d
    return best


def _target_pose(f, mem, color):
    k = _target_container(mem, color)
    if k is None:
        return None
    c = mem["containers"][k]
    top = _container_top(f, c, obst=mem["obstacles"])
    if top is not None and math.hypot(top["x"] - c[0], top["y"] - c[1]) < 0.03 and top["n"] >= 25:
        return [top["x"], top["y"], _yaw_choice(top["yaw"])]
    return [c[0], c[1], 0.0]


def perceive_decide(obs, goal, memory, last):
    """Track containers in every new frame; hold the parked arm until the shuffle ends, press both buttons,
    then pick the goal containers in order (putting non-final ones back)."""
    mem = _empty_memory()
    for k in mem:
        if memory.get(k) is not None:
            mem[k] = memory[k]
    if not mem["targets"]:
        mem["targets"] = _parse_goal(goal)
    if mem["stage"] == "start" and not mem["buttons"]:
        f0 = obs.frames[0]
        mem["obstacles"] = _obstacles(f0)
        t0 = [float(v) for v in f0.tcp]
        mem["park"] = [t0[0], t0[1], max(0.40, min(0.55, t0[2]))]
        bs = [b for b in _buttons(f0) if b[3] >= 60][:2]
        mem["buttons"] = [[b[0] + BUTTON_BIAS_X, b[1] + (BUTTON_BIAS_Y_POS if b[1] > 0 else BUTTON_BIAS_Y_NEG)]
                          for b in bs]
    _update_tracking(obs.frames, mem)
    f = obs.current
    stage = mem["stage"]
    act = {"tool": "act_hold", "args": {"steps": 10}}

    if stage == "start":
        stage = "press"

    if stage == "press":
        n = len(mem["buttons"])
        if mem["button_index"] < n:
            b = mem["buttons"][mem["button_index"]]
            mem["button_index"] += 1
            args = {"x": b[0], "y": b[1]}
            if mem["button_index"] >= n:
                pk = mem["park"]
                args.update({"park_x": pk[0], "park_y": pk[1], "park_z": pk[2]})
            act = {"tool": "act_press_button", "args": args}
        else:
            stage = "watch"

    if stage == "watch" and act["tool"] == "act_hold":
        ready = (len(mem["containers"]) > 0 and mem["track_frames"] >= MIN_TRACK
                 and mem["static_frames"] >= STATIC_NEED)
        if ready or mem["frames_seen"] >= MAX_WATCH:
            mem["tracking"] = False
            stage = "pick"
        else:
            need = STATIC_NEED - mem["static_frames"] if mem["track_frames"] >= MIN_TRACK else 30
            act = {"tool": "act_hold", "args": {"steps": int(max(10, min(30, need + 2)))}}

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
        if idx >= len(mem["targets"]) or mem["pick_attempts"] >= 4:
            stage = "done"
        else:
            pose = _target_pose(f, mem, mem["targets"][idx])
            if pose is None:
                stage = "done"
            else:
                mem["last_pick"] = pose
                act = {"tool": "act_pick", "args": {"x": pose[0], "y": pose[1], "yaw": pose[2]}}
                stage = "picked"

    if stage == "done":
        act = {"tool": "act_hold", "args": {"steps": 30}}
    mem["stage"] = stage
    return {"memory": mem, "act": act}
