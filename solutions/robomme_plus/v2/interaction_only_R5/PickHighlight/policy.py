"""Decision logic for PickHighlight (RoboMME-Plus).
Watch highlight discs -> (cubes shuffle) -> press button -> pick each highlighted cube, tracked
through shuffles, lift and put back -> press button to stop."""

HL_MIN = 25          # disc points around a cube that mark it highlighted
MAX_TRIES = 3


def _picked(frames):
    """True if >=5 consecutive frames show the gripper lifted with fingers steady on a cube."""
    run, prev = 0, None
    for f in frames:
        if f.phase != 'exec':
            continue
        w = float(min(f.fingers))
        ok = float(f.tcp[2]) > 0.09 and HELD_MIN < w < HELD_MAX and prev is not None and abs(w - prev) < 0.0015
        run = run + 1 if ok else 0
        prev = w
        if run >= 5:
            return True
    return False


def perceive_decide(obs, goal, memory, last):
    """Track cubes over all frames; state machine start -> press1 -> pick* -> press2 -> finished."""
    m = dict(memory)
    stage = m.get('stage') or 'start'
    tracks = m.get('tracks') or []
    hl = m.get('hl') or []
    button = m.get('button')
    starts = m.get('starts') or []
    ends = m.get('ends') or []
    motion = m.get('motion') or [False, 0, 0]
    last_step = m.get('last_step')
    last_step = -1 if last_step is None else int(last_step)
    targets = m.get('targets') or []
    done = m.get('done') or []
    cur = m.get('current')
    cur = -1 if cur is None else int(cur)
    tries = int(m.get('tries') or 0)
    nwatch = int(m.get('nwatch') or 0)

    st = _new_state(tracks, button, hl, starts, ends, motion[0], motion[1], last_step)
    st['active'] = int(motion[2])
    for f in obs.frames:
        _feed(st, f, watch_hl=(len(st['starts']) == 0))
    tracks, hl, button = st['tracks'], st['hl'], st['button']
    starts, ends, last_step = st['starts'], st['ends'], st['last_step']
    motion = [bool(st['moving']), int(st['quiet']), int(st['active'])]

    def out(tool, args):
        print('PD step', last_step, 'stage', stage, 'targets', targets, 'done', done, 'cur', cur, 'tries', tries,
              'starts', starts, 'ends', ends, 'hl', hl, '->', tool, '| last:', str(last)[:600])
        return {"memory": {"stage": stage, "tracks": tracks, "hl": hl, "button": button, "starts": starts,
                           "ends": ends, "motion": motion, "last_step": last_step, "targets": targets,
                           "done": done, "current": cur, "tries": tries, "nwatch": nwatch},
                "act": {"tool": tool, "args": args}}

    common = {"starts": starts, "ends": ends, "last_step": last_step, "motion": motion}

    if stage == 'start':
        if (len(ends) >= 1 or nwatch >= 3) and hl and max(hl) >= HL_MIN:
            top = max(hl)
            targets = [j for j, h in enumerate(hl) if h >= max(HL_MIN, 0.25 * top)]
            stage = 'press1'
        else:
            nwatch += 1
            return out('act_watch', dict(common, tracks=tracks, button=button, max_steps=150, until_end=True))

    if stage == 'press1':
        if button is not None:
            stage = 'pick'
            return out('act_press_button', dict(common, x=float(button[0]), y=float(button[1]), tracks=tracks))
        stage = 'pick'

    if stage == 'pick':
        if cur >= 0:
            if _picked(obs.frames):
                done = done + [cur]
                cur = -1
                tries = 0
            else:
                tries += 1
                if tries >= MAX_TRIES:
                    done = done + [cur]
                    cur = -1
                    tries = 0
        rest = [j for j in targets if j not in done]
        if rest:
            if cur < 0 or cur not in rest:
                p = obs.current.tcp
                cur = min(rest, key=lambda j: math.hypot(tracks[j][0] - p[0], tracks[j][1] - p[1]))
            return out('act_pick', dict(common, tracks=tracks, target=int(cur), button=button, place_back=True))
        stage = 'press2'

    if stage == 'press2':
        stage = 'finished'
        if button is not None:
            return out('act_press_button', dict(common, x=float(button[0]), y=float(button[1]), tracks=tracks))

    return out('act_watch', dict(common, tracks=tracks, button=button, max_steps=40, until_end=False))
