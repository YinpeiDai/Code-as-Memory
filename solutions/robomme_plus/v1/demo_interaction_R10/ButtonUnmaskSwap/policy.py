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
HARD_TIMEOUT = 260      # exec frames after which the containers are assumed to keep moving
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
    a = str(a).rstrip("!")
    b = str(b).rstrip("!")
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
    """Track believed to hide `color`: a verified one ("colour!") first, else the first labelled one."""
    best = None
    for k, lab in enumerate(mem["labels"]):
        if _same_color(lab, color):
            if str(lab).endswith("!"):
                return k
            if best is None:
                best = k
    return best


def _nearest_track(mem, pick):
    """Index of the track nearest to a grasp pose [x, y, yaw] (grasp XY = container top centre + bias)."""
    if not pick or not mem["tracks"]:
        return None
    x, y = pick[0] + 0.006, pick[1] + 0.001
    d = [math.hypot(c[0] - x, c[1] - y) for c in mem["tracks"]]
    k = int(np.argmin(d))
    return k if d[k] < 0.06 else None


def _result_word(txt, key):
    i = txt.find('"' + key + '": "')
    if i < 0:
        return None
    j = i + len(key) + 5
    return txt[j:txt.find('"', j)]


def _relabel_after_mismatch(mem, k, seen, target):
    """The container tracked as `target` hides `seen`: fix its label and hand the target label to the most
    likely swap partner (an unverified track labelled `seen`, else an unlabelled one, else any unverified
    one), nearest to k first."""
    labels = list(mem["labels"])
    labels[k] = (str(seen) if seen else "unknown") + "!"
    ck = mem["tracks"][k]

    def near(cands):
        if not cands:
            return None
        return min(cands, key=lambda j: math.hypot(mem["tracks"][j][0] - ck[0], mem["tracks"][j][1] - ck[1]))

    unver = [j for j in range(len(labels)) if j != k and not str(labels[j]).endswith("!")]
    j = near([j for j in unver if seen and _same_color(labels[j], seen)])
    if j is None:
        j = near([j for j in unver if labels[j] == "unknown"])
    if j is None:
        j = near([j for j in unver if not _same_color(labels[j], target)])
    if j is not None:
        labels[j] = str(target)
    mem["labels"] = labels


def _fallback_track(mem, color):
    """No track carries the goal colour: try the nearest unverified unlabelled / other track."""
    unver = [j for j in range(len(mem["labels"])) if not str(mem["labels"][j]).endswith("!")]
    for j in unver:
        if mem["labels"][j] == "unknown":
            return j
    return unver[0] if unver else None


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
        target = mem["targets"][idx] if idx < len(mem["targets"]) else ""
        g = _result_list(txt, "grasp")
        if g is not None and len(g) == 3:
            mem["last_pick"] = g
        k = _nearest_track(mem, mem["last_pick"])
        if '"verdict": "mismatch"' in txt:
            seen = _result_word(txt, "seen")
            mem["pick_attempts"] += 1
            mem["revealed"] = list(mem["revealed"]) + [str(seen)]
            if k is not None:
                _relabel_after_mismatch(mem, k, seen, target)
            stage = "pick"
        elif not held:
            mem["pick_attempts"] += 1
            stage = "pick"
        else:
            if k is not None and '"verdict": "match"' in txt:
                mem["labels"][k] = str(target).rstrip("!") + "!"
            if idx + 1 < len(mem["targets"]):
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
        if idx >= len(mem["targets"]) or mem["pick_attempts"] >= 5:
            stage = "done"
        else:
            k = _find_track(mem, mem["targets"][idx])
            if k is None:
                k = _fallback_track(mem, mem["targets"][idx])
            if k is None:
                stage = "done"
            else:
                c = mem["tracks"][k]
                mem["last_pick"] = [c[0] - 0.014, c[1], 0.0]
                act = {"tool": "act_pick", "args": {"k": k, "C": mem["tracks"], "V": mem["velocities"],
                                                    "L": mem["lost"], "labels": mem["labels"],
                                                    "obstacles": mem["obstacles"],
                                                    "expect": mem["targets"][idx]}}
                stage = "picked"

    if stage == "done":
        act = {"tool": "act_hold", "args": {"steps": 30}}
    mem["stage"] = stage
    return {"memory": mem, "act": act}
