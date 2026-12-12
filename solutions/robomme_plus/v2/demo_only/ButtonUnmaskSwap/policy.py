"""Decision logic for ButtonUnmaskSwap (RoboMME-Plus).

Scene (from the 3 assigned demos): 8-11 coloured cubes (red/green/blue targets plus distractor colours,
some duplicated) are visible for ~10 frames, then one white container appears over every cube and all
containers wander continuously; a tall static pillar may occlude part of the front view. The policy records
the cube colours, tracks every container through every observed frame (front + wrist RGB-D), presses both
buttons, watches from a high pose until the containers stop (or a timeout when they never stop), then
picks the containers hiding the goal colours in goal order, checking the revealed cube colour after each lift
(non-final picks are put back where they were grasped).
"""

PRESS_ORDER_DESC_Y = True
VIEW_POSE = (-0.08, 0.0, 0.38)    # high wrist-camera view over the whole container area
STILL_NEED = 25                   # consecutive still frames (measured while watching) before picking
WATCH_STEPS = 20
WAIT_MAX = 150                    # frames of watching after the presses before picking moving containers
MAX_ATTEMPTS = 3


def _parse_goal(goal):
    """Goal cube colours in the order the instruction mentions them (template: '... hiding the <colour> cube')."""
    words = str(goal).lower().replace(",", " ").replace(".", " ").replace(";", " ").split()
    out = []
    for w in words:
        if w in COLOR_NAMES and (not out or out[-1] != w):
            out.append(w)
    return out


def _empty_memory():
    return {"stage": "start", "targets": [], "target_index": 0, "cubes": [], "demo_cubes": [],
            "boxes": None, "buttons": [], "button_index": 0, "tracks": [], "vels": [], "miss": [],
            "labels": [], "held": -1, "grip_prev": -1.0, "pick_track": -1, "last_step": -1, "frames_seen": 0,
            "still_frames": 0, "watch_frames": 0, "pick_attempts": 0, "rejected": []}


def _demo_cubes(frames, mem):
    """Cube colours seen in task-video (demo-phase) frames; used only when no execution frame shows cubes."""
    best = []
    n = 0
    for f in frames:
        if getattr(f, "phase", "exec") != "demo":
            continue
        n += 1
        if n > 40:
            break
        cu = _detect_cubes(f, [])
        if len(cu) > len(best):
            best = cu
    if best and not mem["demo_cubes"]:
        mem["demo_cubes"] = [[c[0], c[1], c[2]] for c in best]


def _field(txt, key):
    """String value of "key": "value" in a JSON-ish result text, or None."""
    s = '"' + key + '": "'
    i = txt.find(s)
    if i < 0:
        return None
    j = txt.find('"', i + len(s))
    return txt[i + len(s):j] if j > 0 else None


def _numbers_after(txt, key, n):
    s = '"' + key + '": ['
    i = txt.find(s)
    if i < 0:
        return None
    j = txt.find("]", i)
    try:
        vals = [float(v) for v in txt[i + len(s):j].split(",")]
    except ValueError:
        return None
    return vals[:n] if len(vals) >= n else None


def _choose_track(mem, color):
    """Index of the tracked container labelled `color` (not rejected), else None."""
    cands = [k for k, l in enumerate(mem["labels"]) if l == color and k not in mem["rejected"]]
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    # duplicated colour: prefer the track that was observed most recently
    cands.sort(key=lambda k: mem["miss"][k] if k < len(mem["miss"]) else 99)
    return cands[0]


def _pick_act(mem, k, color, final):
    return {"tool": "act_pick", "args": {"tracks": mem["tracks"], "vels": mem["vels"], "miss": mem["miss"],
                                        "k": int(k), "boxes": mem["boxes"] or [], "color": color,
                                        "final": bool(final)}}


def perceive_decide(obs, goal, memory, last):
    """Track containers in every new frame, then choose the next act: press the buttons, watch until the
    containers stop (or time out), pick the goal containers in order and verify the revealed cube."""
    mem = _empty_memory()
    for key in mem:
        if memory.get(key) is not None:
            mem[key] = memory[key]
    if not mem["targets"]:
        mem["targets"] = _parse_goal(goal)
    if not mem["demo_cubes"] and mem["frames_seen"] == 0:
        _demo_cubes(obs.frames, mem)
    _replay(obs.frames, mem)
    stage = mem["stage"]
    txt = str(last if last is not None else "").replace("'", '"')
    act = {"tool": "act_hold", "args": {"steps": 10}}
    boxes = mem["boxes"] or []

    if stage == "start":
        if PRESS_ORDER_DESC_Y:
            mem["buttons"] = sorted(mem["buttons"], key=lambda b: -b[1])
        stage = "press"

    if stage == "press":
        if mem["button_index"] < len(mem["buttons"]):
            b = mem["buttons"][mem["button_index"]]
            mem["button_index"] += 1
            act = {"tool": "act_press_button", "args": {"x": b[0], "y": b[1], "cap_z": b[2], "boxes": boxes}}
        else:
            stage = "watch"
            mem["watch_frames"] = mem["frames_seen"]
            mem["still_frames"] = 0

    if stage == "watch" and act["tool"] == "act_hold":
        waited = mem["frames_seen"] - int(mem["watch_frames"])
        if mem["tracks"] and (mem["still_frames"] >= STILL_NEED or waited >= WAIT_MAX):
            stage = "pick"
        elif not mem["tracks"] and waited >= WAIT_MAX:
            stage = "pick"
        else:
            act = {"tool": "act_watch", "args": {"x": VIEW_POSE[0], "y": VIEW_POSE[1], "z": VIEW_POSE[2],
                                                 "steps": WATCH_STEPS, "boxes": boxes}}

    if stage == "picked":
        idx = mem["target_index"]
        final = idx + 1 >= len(mem["targets"])
        held = '"held": true' in txt
        grasp = _numbers_after(txt, "grasp", 3)
        rev = _field(txt, "revealed")
        color = mem["targets"][idx] if idx < len(mem["targets"]) else ""
        k = int(mem["pick_track"])
        if not held or grasp is None:
            mem["pick_attempts"] += 1
            stage = "pick"
        elif rev is not None and rev not in ("none", color):
            # wrong container: its cube is `rev`; swap labels with the track believed to hide `rev`
            labels = list(mem["labels"])
            if 0 <= k < len(labels):
                other = [j for j, l in enumerate(labels) if l == rev and j != k]
                if other:
                    labels[other[0]] = labels[k]
                labels[k] = rev
            mem["labels"] = labels
            if k not in mem["rejected"]:
                mem["rejected"] = list(mem["rejected"]) + [k]
            mem["pick_attempts"] += 1
            act = {"tool": "act_place", "args": {"x": grasp[0], "y": grasp[1], "yaw": grasp[2], "boxes": boxes}}
            stage = "pick"
        elif not final:
            act = {"tool": "act_place", "args": {"x": grasp[0], "y": grasp[1], "yaw": grasp[2], "boxes": boxes}}
            mem["target_index"] = idx + 1
            mem["pick_attempts"] = 0
            mem["rejected"] = []
            stage = "placed"
        else:
            mem["target_index"] = idx + 1
            stage = "done"

    elif stage == "placed":
        stage = "pick"

    if stage == "pick" and act["tool"] == "act_hold":
        idx = mem["target_index"]
        while idx < len(mem["targets"]) and mem["pick_attempts"] >= MAX_ATTEMPTS:
            idx += 1
            mem["pick_attempts"] = 0
            mem["rejected"] = []
        mem["target_index"] = idx
        if idx >= len(mem["targets"]) or not mem["tracks"]:
            stage = "done"
        else:
            color = mem["targets"][idx]
            k = _choose_track(mem, color)
            if k is None:
                # colour never seen: try the container nobody else explains (label none), else the nearest unknown
                spare = [j for j, l in enumerate(mem["labels"]) if l == "none" and j not in mem["rejected"]]
                k = spare[0] if spare else None
            if k is None:
                mem["pick_attempts"] = MAX_ATTEMPTS
                act = {"tool": "act_hold", "args": {"steps": 5}}
            else:
                mem["pick_track"] = int(k)
                act = _pick_act(mem, k, color, idx + 1 >= len(mem["targets"]))
                stage = "picked"

    if stage == "done":
        act = {"tool": "act_hold", "args": {"steps": 30}}
    mem["stage"] = stage
    return {"memory": mem, "act": act}
