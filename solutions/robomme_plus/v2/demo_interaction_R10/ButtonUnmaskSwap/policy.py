"""Decision logic for ButtonUnmaskSwap (RoboMME-Plus).

Scene: several coloured cubes (8 colours, duplicates possible) are shown, white containers drop over them
and then wander around the table (in some episodes they never stop). A tall occluder may hide part of the
front view. The policy watches from the start pose (wrist camera looks straight down), tracks every container
through every observed frame with the front and wrist RGB-D cameras, keeps the colour of the cube each container
covered, presses both buttons, then picks the containers hiding the goal colours in goal order (non-final picks
are put back where they were taken).
"""

BUTTON_BIAS_X = -0.0085    # expert press TCP minus detected button centroid (3 demos, 6 presses)
BUTTON_BIAS_KY = 0.04      # y bias grows with |y| (perspective): +0.004 at y=0.07, -0.003 at y=-0.10
OBS_STATIC = 30            # frames without container motion that end the watching phase
OBS_MAX = 300              # frames after which we stop waiting for the containers to settle (hard: never)
SETTLE_MIN = 30            # frames watched from the start pose after the presses at least (moving scenes)


def _parse_goal(goal):
    words = str(goal).lower().replace(",", " ").replace(".", " ").split()
    out = []
    for i, w in enumerate(words):
        if w == "hiding" and i + 2 < len(words) and words[i + 2].startswith("cube"):
            c = words[i + 1]
            if c == "the" and i + 3 < len(words):
                c = words[i + 2]
            if c in COLORS:
                out.append(c)
        elif w == "hiding" and i + 3 < len(words) and words[i + 3].startswith("cube"):
            c = words[i + 2]
            if c in COLORS:
                out.append(c)
    if not out:
        for w in words:
            if w in COLORS and w not in out:
                out.append(w)
    return out


def _empty_memory():
    return {"stage": "observe", "targets": [], "target_index": 0, "cube_colors": [], "cube_positions": [],
            "tracks": [], "labels": [], "buttons": [], "button_index": 0, "occluder": [], "occ_done": False,
            "home": [], "frames_seen": 0, "static_frames": 0, "moving_frames": 0, "prev_count": -1,
            "held_track": -1, "frozen": False, "settle_start": 0, "pick_attempts": 0, "last_pick": [], "revealed": []}


def _num(txt, key):
    i = txt.find('"' + key + '": ')
    if i < 0:
        return None
    j = i + len(key) + 4
    k = j
    while k < len(txt) and txt[k] not in ",}]":
        k += 1
    try:
        return float(txt[j:k])
    except ValueError:
        return None


def _word(txt, key):
    i = txt.find('"' + key + '": "')
    if i < 0:
        return None
    j = i + len(key) + 5
    k = txt.find('"', j)
    return txt[j:k] if k > j else None


def perceive_decide(obs, goal, memory, last):
    """Track the containers in every new frame, then choose the next act: watch from the start pose until the
    containers settle, press both buttons, then pick the goal containers in order (putting non-final ones back)."""
    mem = _empty_memory()
    for k in mem:
        if memory.get(k) is not None:
            mem[k] = memory[k]
    if not mem["targets"]:
        mem["targets"] = _parse_goal(goal)
    if not mem["home"]:
        t0 = obs.frames[0].tcp
        mem["home"] = [float(t0[0]), float(t0[1]), float(t0[2])]
    st = {"nframes": mem["frames_seen"], "occ": mem["occluder"] if mem["occ_done"] else None,
          "buttons": mem["buttons"], "cubes": [[c, p[0], p[1]] for c, p in zip(mem["cube_colors"], mem["cube_positions"])],
          "tracks": mem["tracks"], "labels": mem["labels"], "held": mem["held_track"],
          "static": mem["static_frames"], "moving": mem["moving_frames"], "prev_n": mem["prev_count"],
          "frozen": bool(mem["frozen"])}
    for f in obs.frames:
        _scene_step(st, f)
    mem["frames_seen"] = st["nframes"]
    mem["occluder"] = st["occ"] if st["occ"] is not None else []
    mem["occ_done"] = st["occ"] is not None
    mem["buttons"] = st["buttons"]
    mem["cube_colors"] = [c[0] for c in st["cubes"]]
    mem["cube_positions"] = [[c[1], c[2]] for c in st["cubes"]]
    mem["tracks"] = st["tracks"]
    mem["labels"] = st["labels"]
    mem["held_track"] = st["held"]
    mem["static_frames"] = st["static"]
    mem["moving_frames"] = st["moving"]
    mem["prev_count"] = st["prev_n"]
    mem["frozen"] = st["frozen"]

    stage = mem["stage"]
    h = mem["home"]
    act = {"tool": "act_hold", "args": {"steps": 10}}
    txt = str(last).lower() if last is not None else ""

    if stage == "observe":
        # R001: the episode fails (step 179) if the buttons are not pressed early -> press first, then watch
        stage = "press"

    if stage == "press":
        if not mem["buttons"]:
            if mem["frames_seen"] < 5:
                act = {"tool": "act_hold", "args": {"steps": 2}}
            else:
                stage = "settle"
                mem["settle_start"] = mem["frames_seen"]
        elif mem["button_index"] < len(mem["buttons"]):
            b = mem["buttons"][mem["button_index"]]
            mem["button_index"] += 1
            act = {"tool": "act_press_button",
                   "args": {"x": b[0] + BUTTON_BIAS_X, "y": b[1] * (1.0 + BUTTON_BIAS_KY)}}
        else:
            stage = "settle"
            mem["settle_start"] = mem["frames_seen"]

    if stage == "settle" and act["tool"] == "act_hold":
        waited = mem["frames_seen"] - mem["settle_start"]
        ok = mem["tracks"] and mem["frozen"] and waited >= 10
        if ok or (mem["frames_seen"] >= OBS_MAX and waited >= SETTLE_MIN):
            stage = "pick"
        else:
            act = {"tool": "act_observe", "args": {"x": h[0], "y": h[1], "z": h[2], "steps": 25}}

    if stage == "picked":
        idx = mem["target_index"]
        held = '"held": true' in txt
        rv = _word(txt, "revealed")
        if rv:
            mem["revealed"] = mem["revealed"] + [rv]
        if not held:
            if '"not_ready": true' not in txt and '"blocked": true' not in txt:
                mem["pick_attempts"] += 1
            stage = "pick"
        elif idx + 1 < len(mem["targets"]):
            x, y, yaw = _num(txt, "x"), _num(txt, "y"), _num(txt, "yaw")
            if x is None or y is None:
                p = obs.current.tcp
                x, y, yaw = float(p[0]), float(p[1]), float(p[5])
            act = {"tool": "act_place", "args": {"x": x, "y": y, "yaw": yaw if yaw is not None else 0.0}}
            mem["target_index"] = idx + 1
            mem["pick_attempts"] = 0
            stage = "placed"
        else:
            stage = "done"
    elif stage == "placed":
        stage = "pick"

    if stage == "pick" and act["tool"] == "act_hold":
        idx = mem["target_index"]
        if idx >= len(mem["targets"]) or mem["pick_attempts"] >= 3:
            stage = "done"
        else:
            color = mem["targets"][idx]
            if color in mem["labels"]:
                k = mem["labels"].index(color)
                final = idx + 1 >= len(mem["targets"])
                act = {"tool": "act_pick", "args": {"tracks": mem["tracks"], "occ": mem["occluder"], "target": k,
                                                    "final": final, "frozen": bool(mem["frozen"])}}
                stage = "picked"
            else:
                stage = "done"

    if stage == "done":
        act = {"tool": "act_hold", "args": {"steps": 30}}
    mem["stage"] = stage
    return {"memory": mem, "act": act}
