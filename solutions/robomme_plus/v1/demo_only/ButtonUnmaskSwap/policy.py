"""Decision logic for ButtonUnmaskSwap (RoboMME-Plus).

Scene: 8-12 coloured cubes (distractor colours may repeat), one white container drops onto every cube ~10 frames
after reset, then the containers wander/swap. Medium/hard add a tall grey pillar in front of the front camera that
slides sideways; in hard the containers keep moving for the whole episode. The policy records cube colours before
covering, labels each container by the cube it covered, tracks every container in every observed frame (front +
wrist RGB-D), presses both buttons, watches from a high pose until the containers settle (or a time-out for the
never-settling case), then picks the goal containers in order (non-final ones are put back).
"""

SETTLE_MIN = 200        # earliest frame (after containers appear) at which picking may start
STATIC_FRAMES = 20      # consecutive frames with no container motion => settled
HARD_TIMEOUT = 330      # frames after containers appear; still moving => pick moving containers
MAX_PICK_TRIES = 3


def _parse_goal(goal):
    words = str(goal).lower().replace(",", " ").replace(".", " ").split()
    out = []
    for i, w in enumerate(words):
        if w == "hiding" and i + 3 < len(words) and words[i + 3].startswith("cube"):
            c = words[i + 2]
            if c in COLOR_NAMES:
                out.append(c)
    if not out:
        for w in words:
            if w in COLOR_NAMES and w not in out:
                out.append(w)
    return out


def _empty_memory():
    return {"stage": "start", "targets": [], "target_index": 0, "cubes": [], "tracks": [], "vels": [],
            "miss": [], "labels": [], "box": [], "buttons": [], "button_index": 0, "frames_seen": 0,
            "static_frames": 0, "held": -1, "pick_attempts": 0, "last_pick": [], "moving_seen": False,
            "decisions": 0, "settled": False}


def _label_tracks(tracks, cubes):
    """Colour of the cube each container covered (nearest cube within 4.5 cm, one cube per container)."""
    labels = ["none"] * len(tracks)
    pairs = []
    for i, c in enumerate(tracks):
        for j, cb in enumerate(cubes):
            pairs.append((math.hypot(c[0] - cb[1], c[1] - cb[2]), i, j))
    pairs.sort()
    used = set()
    for d, i, j in pairs:
        if d < 0.045 and labels[i] == "none" and j not in used:
            labels[i] = cubes[j][0]
            used.add(j)
    return labels


def _process_frames(frames, mem):
    """Consume new frames in order: cubes before covering, container initialisation, then tracking.
    Cube records are [colour, x, y, npix, source]; execution-frame cubes replace task-video ('demo') ones."""
    for f in frames:
        if getattr(f, "phase", "exec") == "demo":
            # task video frames: fallback source of cube colours only (never tracked)
            if not mem["tracks"] and not any(c[4] == "exec" for c in mem["cubes"]):
                fresh = _merge_cube_obs(_cube_obs(f, mem["box"]))
                if len(fresh) >= len(mem["cubes"]):
                    mem["cubes"] = [c + ["demo"] for c in fresh]
            continue
        mem["box"] = _occluder_box(f, mem["box"])
        if not mem["tracks"]:
            obs = _cube_obs(f, mem["box"])
            fresh = _merge_cube_obs(obs) if obs else []
            n_exec = len([c for c in mem["cubes"] if c[4] == "exec"])
            C = _detect_containers(f, mem["box"])
            if len(C) >= 3 and mem["cubes"] and len(fresh) <= max(1, len(mem["cubes"]) // 4):
                mem["tracks"] = [[c[0], c[1]] for c in C]
                mem["vels"] = [[0.0, 0.0] for _ in C]
                mem["miss"] = [0 for _ in C]
                mem["labels"] = _label_tracks(mem["tracks"], mem["cubes"])
                mem["frames_seen"] = 1
                continue
            if fresh and len(fresh) >= n_exec:
                mem["cubes"] = [c + ["exec"] for c in fresh]
            continue
        mem["frames_seen"] += 1
        tcp = np.asarray(f.tcp, dtype=np.float64)
        width = float(np.sum(np.asarray(f.fingers, dtype=np.float64)))
        gripping = 0.015 < width < 0.072
        held = mem["held"]
        if gripping and held < 0 and tcp[2] < 0.12:
            d = [math.hypot(p[0] - tcp[0], p[1] - tcp[1]) for p in mem["tracks"]]
            k = int(np.argmin(d))
            if d[k] < 0.045:
                held = k
        elif not gripping and held >= 0:
            mem["tracks"][held] = [float(tcp[0] - TOP_BIAS[0]), float(tcp[1] - TOP_BIAS[1])]
            mem["vels"][held] = [0.0, 0.0]
            mem["miss"][held] = 0
            held = -1
        blobs = _frame_blobs(f, mem["box"])
        if held >= 0:
            blobs = [b for b in blobs if math.hypot(b[0] - tcp[0], b[1] - tcp[1]) > 0.05]
        before = [p[:] for p in mem["tracks"]]
        T, V, M = _track_step(blobs, mem["tracks"], mem["vels"], mem["miss"], held)
        if held >= 0:
            T[held] = [float(tcp[0] - TOP_BIAS[0]), float(tcp[1] - TOP_BIAS[1])]
        moved = 0.0
        for k in range(len(T)):
            if k != held and M[k] == 0 and mem["miss"][k] == 0:
                moved = max(moved, math.hypot(T[k][0] - before[k][0], T[k][1] - before[k][1]))
        mem["tracks"], mem["vels"], mem["miss"] = T, V, M
        mem["held"] = held
        if moved > 0.002:
            mem["static_frames"] = 0
            mem["moving_seen"] = True
        else:
            mem["static_frames"] += 1


def _target_track(mem, color):
    if color in mem["labels"]:
        return mem["labels"].index(color)
    return -1


def _last_held(last):
    if last is None:
        return None
    txt = str(last).lower().replace("'", '"')
    if '"held": true' in txt:
        return True
    if '"held": false' in txt:
        return False
    return None


def _num_after(txt, key):
    """Number following '"key":' in a JSON-like result string, or None."""
    i = txt.find('"' + key + '":')
    if i < 0:
        return None
    j = i + len(key) + 3
    k = j
    while k < len(txt) and txt[k] in " -+.0123456789e":
        k += 1
    try:
        return float(txt[j:k])
    except ValueError:
        return None


def perceive_decide(obs, goal, memory, last):
    """Track containers through every new frame, then choose the next act: observe, press the buttons, watch
    until the containers settle, pick the goal containers in order (putting non-final ones back)."""
    mem = _empty_memory()
    for k in mem:
        if memory.get(k) is not None:
            mem[k] = memory[k]
    mem["decisions"] += 1
    if not mem["targets"]:
        mem["targets"] = _parse_goal(goal)
    f = obs.current
    if not mem["buttons"]:
        for fb in obs.frames:
            if getattr(fb, "phase", "exec") != "demo":
                mem["buttons"] = [[b[0], b[1]] for b in _buttons(fb)]
                break
    _process_frames(obs.frames, mem)
    stage = mem["stage"]
    act = {"tool": "act_hold", "args": {"steps": 10}}

    if stage == "start":
        if not mem["tracks"] and mem["decisions"] <= 6:
            # stay at the high start pose until the containers have dropped (cube colours recorded first)
            act = {"tool": "act_observe", "args": {"steps": 6}}
        else:
            stage = "press"

    if stage == "press":
        if mem["button_index"] < len(mem["buttons"]):
            b = mem["buttons"][mem["button_index"]]
            mem["button_index"] += 1
            act = {"tool": "act_press_button", "args": {"x": b[0], "y": b[1]}}
        else:
            stage = "wait"
            act = {"tool": "act_observe", "args": {"steps": 20}}
    elif stage == "wait":
        settled = mem["frames_seen"] >= SETTLE_MIN and mem["static_frames"] >= STATIC_FRAMES
        if settled or mem["frames_seen"] >= HARD_TIMEOUT or not mem["tracks"]:
            mem["settled"] = bool(settled)
            stage = "pick"
        else:
            act = {"tool": "act_observe", "args": {"steps": 20}}

    if stage == "picked":
        held = _last_held(last)
        idx = mem["target_index"]
        txt = str(last).lower().replace("'", '"')
        px, py, pyaw = _num_after(txt, "x"), _num_after(txt, "y"), _num_after(txt, "yaw")
        if held:
            if px is None or py is None:
                tc = np.asarray(f.tcp, dtype=np.float64)
                px, py, pyaw = float(tc[0]), float(tc[1]), float(tc[5])
            mem["last_pick"] = [px, py, pyaw if pyaw is not None else 0.0]
        if not held:
            mem["pick_attempts"] += 1
            stage = "pick"
            if mem["pick_attempts"] >= MAX_PICK_TRIES:
                stage = "done"
        elif idx + 1 < len(mem["targets"]) and mem["last_pick"]:
            p = mem["last_pick"]
            act = {"tool": "act_place", "args": {"x": p[0], "y": p[1], "yaw": p[2]}}
            mem["target_index"] = idx + 1
            mem["pick_attempts"] = 0
            stage = "placed"
        else:
            stage = "done"
    elif stage == "placed":
        stage = "pick"
        if not mem["settled"] and mem["static_frames"] < STATIC_FRAMES:
            # containers still moving: re-acquire them from the high pose before chasing the next one
            act = {"tool": "act_observe", "args": {"steps": 4}}
            mem["stage"] = "pick"
            return {"memory": mem, "act": act}

    if stage == "pick":
        idx = mem["target_index"]
        k = _target_track(mem, mem["targets"][idx]) if idx < len(mem["targets"]) else -1
        if idx >= len(mem["targets"]) or k < 0:
            stage = "done"
        else:
            act = {"tool": "act_pick", "args": {"target": k, "tracks": mem["tracks"], "vels": mem["vels"],
                                                "miss": mem["miss"], "box": mem["box"]}}
            stage = "picked"

    if stage == "done":
        act = {"tool": "act_hold", "args": {"steps": 30}}
    mem["stage"] = stage
    return {"memory": mem, "act": act}
