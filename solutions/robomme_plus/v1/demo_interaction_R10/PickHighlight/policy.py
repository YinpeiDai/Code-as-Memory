"""Decision logic for PickHighlight (RoboMME-Plus): watch the highlight discs from the start pose,
press the button, pick (and put back) every highlighted cube while tracking cube swaps, then press
the button again. The tracker state is carried in memory['tracker'] (compact text)."""

MAX_TRIES = 3
MAX_OBSERVE = 3
MAX_EXTRA_PRESS = 2
PICK_ORDER = 'nearest'    # 'nearest' (default); 'farthest' was used only for stress-test rollouts 5-6


def _targets_left(st):
    return [i for i, q in enumerate(st['tracks']) if (q[5] & HL_FLAG) and not (q[5] & DONE_FLAG)]


def perceive_decide(obs, goal, memory, last):
    """State machine: observe -> press -> pick each highlighted cube (tracked through swaps) -> press."""
    stage = memory.get('stage') or 'start'
    tries = int(memory.get('tries') or 0)
    cur = memory.get('current')
    cur = -1 if cur is None else int(cur)
    nobs = int(memory.get('observe_count') or 0)
    presses = int(memory.get('presses') or 0)
    skipped = list(memory.get('skipped') or [])
    note = ''

    st = _state_from_last(last)
    if st is None:
        st = _dec_state(memory.get('tracker')) if memory.get('tracker') else None
        if st is None:
            st = _new_state()
        # replay the frames of the previous action (or the initial frames)
        _process_frames(st, list(obs.frames))
        if last:
            note = 'state replayed from frames'

    def out(tool, args):
        enc = _enc_state(st)
        a = dict(args)
        if tool != 'act_none':
            a['state'] = enc
        return {"memory": {"stage": stage, "tracker": enc, "tries": tries, "current": cur,
                           "observe_count": nobs, "presses": presses, "skipped": skipped,
                           "note": note},
                "act": {"tool": tool, "args": a}}

    if stage == 'start':
        stage = 'observe'
        nobs = 1
        return out('act_observe', {"max_steps": 90})

    if stage == 'observe':
        if not st['hl_done']:
            if nobs < MAX_OBSERVE:
                nobs += 1
                return out('act_observe', {"max_steps": 60})
            _finalize_highlight(st)
            note = 'highlight finalized without clean end'
        stage = 'press1'
        return out('act_press', {})

    if stage == 'press1':
        presses += 1
        stage = 'pick'
        cur = -1
        tries = 0
        last = None

    if stage == 'pick':
        if cur >= 0 and last is not None:
            held = _field_from_last(last, 'held')
            if held:
                tries = 0
                cur = -1
            else:
                tries += 1
                if tries >= MAX_TRIES:
                    if 0 <= cur < len(st['tracks']):
                        st['tracks'][cur][5] = st['tracks'][cur][5] | DONE_FLAG
                    skipped = skipped + [cur]
                    tries = 0
                    cur = -1
        left = _targets_left(st)
        if left:
            if cur not in left:
                tcp = obs.current.tcp
                left.sort(key=lambda k: math.hypot(st['tracks'][k][0] - tcp[0], st['tracks'][k][1] - tcp[1]),
                          reverse=(PICK_ORDER == 'farthest'))
                cur = left[0]
            return out('act_pick', {"target": int(cur), "place_back": True})
        stage = 'press2'
        return out('act_press', {})

    if stage == 'press2':
        presses += 1
        # the episode did not end on the final press: the press may not have registered
        if presses < 2 + MAX_EXTRA_PRESS:
            note = 'episode still running after final press; pressing again'
            return out('act_press', {})
        stage = 'finished'
    return out('act_hold', {"steps": 20})
