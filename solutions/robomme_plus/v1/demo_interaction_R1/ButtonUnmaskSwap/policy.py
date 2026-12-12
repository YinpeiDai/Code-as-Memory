"""Decision logic for ButtonUnmaskSwap (RoboMME-Plus).

Scene: coloured cubes (several distractor colours) lie on the table; identical white containers drop over
them and then wander around (bouncing) for a while - in hard variants they never stop.  A tall pillar may
occlude part of the front view.  The robot must press both buttons, then lift the containers hiding the
goal colours in goal order (non-final containers are put back).

Strategy: keep the arm at its initial high pose so the wrist camera overlooks the whole table, label one
track per cube from the first frames (front + wrist cameras), track every container through all frames
(both cameras fused), wait until the containers stop (or a timeout), press both buttons, then pick the
goal containers in order, chasing them if they still move.
"""

STATIC_FRAMES = 25      # consecutive exec frames without container motion = swaps finished
MIN_WAIT = 120          # do not decide "static" before this many exec frames
HARD_TIMEOUT = 330      # exec frames after which the containers are assumed to keep moving
MOVE_EPS = 0.0012       # metres per frame below which a measured track counts as still


def _parse_goal(goal):
    words = str(goal).lower().replace(",", " ").replace(".", " ").split()
    out = []
    for i, w in enumerate(words):
        if w == "hiding":
            for j in range(i + 1, min(i + 5, len(words))):
                if words[j] in COLOR_WORDS:
                    c = words[j]
                    out.append("gray" if c == "grey" else c)
                    break
    if not out:
        for w in words:
            if w in COLOR_WORDS and w not in out:
                out.append(w)
    return out


def _empty_memory():
    return {"stage": "start", "targets": [], "target_index": 0, "labels": [], "tracks": [], "velocities": [],
            "lost": [], "cubes": [], "cube_colors": [], "buttons": [], "button_index": 0, "obstacles": [],
            "frames_seen": 0, "static_frames": 0, "pick_attempts": 0, "last_pick": [], "hard": False,
            "tracking": False, "revealed": []}


def _same_color(a, b):
    syn = {"purple": "violet", "pink": "magenta", "grey": "gray"}
    return a == b or syn.get(a) == b or syn.get(b) == a


def _update_tracking(frames, mem):
    """Consume new frames: record cubes/buttons/obstacles, start one track per cube when the containers land,
    then track all containers."""
    for f in frames:
        if getattr(f, "phase", "exec") != "demo":
            mem["frames_seen"] += 1
        clouds = _clouds(f)
        if not mem["tracking"]:
            if not mem["cubes"]:
                mem["obstacles"] = _static_obstacles(f, clouds[0][0])
            P = _container_points(f, mem["obstacles"], clouds)
            if len(P) < 150:
                blobs = _low_blobs(f, clouds)
                btn, bc = _buttons_from_blobs(blobs)
                cubes = []
                for b in blobs:
                    if any(b is c for c in bc):
                        continue
                    if any(o[0] < b["x"] < o[1] and o[2] < b["y"] < o[3] for o in mem["obstacles"]):
                        continue
                    cubes.append(b)
                if len(cubes) >= len(mem["cubes"]):
                    mem["cubes"] = [[b["x"], b["y"]] for b in cubes]
                    mem["cube_colors"] = [_color_name(b["rgb"]) for b in cubes]
                if len(btn) == 2:
                    mem["buttons"] = [[b[0] - 0.003, b[1]] for b in btn]
                continue
            if not mem["cubes"]:
                continue
            mem["tracks"] = [list(c) for c in mem["cubes"]]
            mem["velocities"] = [[0.0, 0.0] for _ in mem["cubes"]]
            mem["lost"] = [0 for _ in mem["cubes"]]
            mem["labels"] = list(mem["cube_colors"])
            mem["tracking"] = True
        C = np.asarray(mem["tracks"], dtype=np.float64).reshape(-1, 2)
        V = np.asarray(mem["velocities"], dtype=np.float64).reshape(-1, 2)
        L = np.asarray(mem["lost"], dtype=np.int64)
        P = _container_points(f, mem["obstacles"], clouds)
        C1, V1, L1, labels, cnt = _track_step(P, C, V, L, mem["labels"], f)
        mem["tracks"] = [[float(a), float(b)] for a, b in C1]
        mem["velocities"] = [[float(a), float(b)] for a, b in V1]
        mem["lost"] = [int(v) for v in L1]
        mem["labels"] = list(labels)
        meas = [k for k in range(min(len(C), len(C1))) if L1[k] == 0 and L[k] == 0]
        moved = max([math.hypot(C1[k][0] - C[k][0], C1[k][1] - C[k][1]) for k in meas] + [0.0])
        if moved > MOVE_EPS:
            mem["static_frames"] = 0
        else:
            mem["static_frames"] += 1


def _result_list(txt, key):
    """Numbers of the JSON list stored under `key` in an act result string, or None."""
    i = txt.find('"' + key + '": [')
    if i < 0:
        return None
    j = txt.find("]", i)
    body = txt[txt.find("[", i) + 1:j]
    out = []
    for part in body.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except ValueError:
            return None
    return out


def _find_track(mem, color):
    for k, lab in enumerate(mem["labels"]):
        if _same_color(lab, color):
            return k
    return None


def perceive_decide(obs, goal, memory, last):
    """Track containers in every new frame, then choose the next act: observe until the containers stop,
    press both buttons, pick the goal containers in order (putting non-final ones back)."""
    mem = _empty_memory()
    for k in mem:
        if memory.get(k) is not None:
            mem[k] = memory[k]
    if not mem["targets"]:
        mem["targets"] = _parse_goal(goal)
    _update_tracking(obs.frames, mem)
    stage = mem["stage"]
    act = {"tool": "act_hold", "args": {"steps": 10}}

    if stage == "start":
        # both buttons must be pressed early (rollout 1: holding still failed at step 179)
        if len(mem["buttons"]) >= 2:
            mem["button_index"] = len(mem["buttons"])
            act = {"tool": "act_press_buttons", "args": {"buttons": mem["buttons"]}}
            stage = "observe"
        else:
            act = {"tool": "act_hold", "args": {"steps": 1}}
    elif stage == "observe":
        settled = (mem["tracking"] and mem["frames_seen"] >= MIN_WAIT and mem["static_frames"] >= STATIC_FRAMES)
        if mem["frames_seen"] >= HARD_TIMEOUT and not settled:
            mem["hard"] = True
            settled = True
        if settled:
            stage = "pick"
        else:
            act = {"tool": "act_observe", "args": {"max_steps": 120, "quiet_steps": 30}}

    if stage == "picked" and last is not None:
        txt = str(last).lower().replace("'", '"')
        held = '"held": true' in txt
        idx = mem["target_index"]
        if not held:
            mem["pick_attempts"] += 1
            stage = "pick"
        elif idx + 1 < len(mem["targets"]):
            g = _result_list(txt, "grasp")
            if g is not None and len(g) == 3:
                mem["last_pick"] = g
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
            k = _find_track(mem, mem["targets"][idx])
            if k is None:
                stage = "done"
            else:
                c = mem["tracks"][k]
                mem["last_pick"] = [c[0] - 0.014, c[1], 0.0]
                act = {"tool": "act_pick", "args": {"k": k, "C": mem["tracks"], "V": mem["velocities"],
                                                    "L": mem["lost"], "labels": mem["labels"],
                                                    "obstacles": mem["obstacles"]}}
                stage = "picked"

    if stage == "done":
        act = {"tool": "act_hold", "args": {"steps": 30}}
    mem["stage"] = stage
    return {"memory": mem, "act": act}
