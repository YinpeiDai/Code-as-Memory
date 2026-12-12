"""Decision logic for PickHighlight (RoboMME-Plus).

observe highlight discs from the start pose -> press button -> pick (lift + put back) each
highlighted cube, following it through the continuous shuffle -> press button again.
"""

MAX_FAILS = 5          # failed pick attempts after which a target is abandoned
MAX_LOOKS = 4          # overview looks per episode (re-acquire lost/stale tracks)
STALE_MISS = 40        # target unseen for this many frames -> look from the overview pose first


def _num_after(text, key):
    tag = '"' + key + '": '
    if tag not in text:
        return None
    rest = text.split(tag, 1)[1]
    num = ''
    for ch in rest:
        if ch in '0123456789.-eE+':
            num += ch
        else:
            break
    try:
        return float(num)
    except ValueError:
        return None


def _list_after(text, key):
    tag = '"' + key + '": ['
    if tag not in text:
        return None
    rest = text.split(tag, 1)[1]
    if ']' not in rest:
        return None
    body = rest.split(']', 1)[0].strip()
    if not body:
        return []
    out = []
    for tok in body.split(','):
        tok = tok.strip()
        try:
            out.append(float(tok))
        except ValueError:
            return None
    return out


def _bool_after(text, key):
    tag = '"' + key + '": '
    if tag not in text:
        return None
    rest = text.split(tag, 1)[1]
    if rest.startswith('true'):
        return True
    if rest.startswith('false'):
        return False
    return None


def _decode(s):
    out = []
    if not isinstance(s, str) or not s:
        return out
    for item in s.split(';'):
        v = item.split(',')
        if len(v) not in (6, 8):
            return None
        try:
            t = [float(v[0]), float(v[1]), float(v[2]), float(v[3]), int(float(v[4])), int(float(v[5]))]
            t += [float(v[6]), float(v[7])] if len(v) == 8 else [-1.0, -1.0]
        except ValueError:
            return None
        out.append(t)
    return out


def _parse_last(last):
    """Act result (dict or JSON text) -> dict with state(tracks), held, seen, highlight, button, steps."""
    if last is None:
        return None
    if isinstance(last, dict):
        if 'state' in last:
            r = dict(last)
            r['tracks'] = _decode(last.get('state'))
            return r
        for v in last.values():
            if isinstance(v, str) and '"state": "' in v:
                return _parse_last(v)
        return None
    if not isinstance(last, str) or '"state": "' not in last:
        return None
    s = last.split('"state": "', 1)[1]
    if '"' not in s:
        return None
    r = {'tracks': _decode(s.split('"', 1)[0])}
    for key in ('held', 'seen', 'found', 'pressed', 'mismatch'):
        r[key] = _bool_after(last, key)
    r['highlight'] = _list_after(last, 'highlight')
    r['button'] = _list_after(last, 'button')
    r['steps'] = _num_after(last, 'steps')
    return r


def _scan_highlight(frames, button):
    """Last frame index in `frames` with highlight discs, its cube list and flags (or None)."""
    best = None
    idx = list(range(len(frames)))
    for i in reversed(idx[-40:]):
        f = frames[i]
        if _cam(f, 'wrist') is None and _cam(f, 'front') is None:
            continue
        cur = _init_cubes(f, button)
        flags = [_is_highlighted(c) for c in cur]
        if sum(flags) >= 1:
            best = (i, cur, flags)
            break
    return best


def _retrack(tracks, frames, button):
    for f in frames:
        tracks, _ = _track_update(tracks, f, ('front', 'wrist'), button[:2] if button else None, None)
    return tracks


def _choose(tracks, hl, picked, fails, tcp):
    """Next target: unpicked highlighted track with the fewest failures, then fresh before stale,
    then nearest to the gripper.  None if nothing is left."""
    best = None
    for k in range(len(tracks)):
        if k >= len(hl) or not hl[k] or k in picked:
            continue
        nf = fails[k] if k < len(fails) else 0
        if nf >= MAX_FAILS:
            continue
        t = tracks[k]
        stale = 1 if t[4] > STALE_MISS else 0
        d = math.hypot(t[0] - tcp[0], t[1] - tcp[1])
        key = (nf, stale, d)
        if best is None or key < best[0]:
            best = (key, k)
    return None if best is None else best[1]


def perceive_decide(obs, goal, memory, last):
    """State machine: observe highlights -> press -> pick every highlighted (tracked) cube -> press."""
    m = dict(memory or {})
    stage = m.get('stage') or 'start'
    tracks = m.get('tracks') or []
    hl = m.get('highlight') or []
    picked = m.get('picked') or []
    button = m.get('button')
    fails = list(m.get('fails') or [])
    target = m.get('target')
    if target is None:
        target = -1
    looks = m.get('looks') or 0
    nobs = m.get('observe_count') or 0
    presses = m.get('presses') or 0
    steps = m.get('steps') or 0
    cur = obs.current
    tcp = [float(v) for v in cur.tcp[:3]]

    res = _parse_last(last)
    if res is not None and res.get('tracks') is not None and (len(res['tracks']) or not tracks):
        tracks = res['tracks']
    elif stage != 'start' and tracks:
        tracks = _retrack([list(t) for t in tracks], list(obs.frames), button)
    if res is not None and res.get('steps') is not None:
        steps = int(steps + res['steps'])

    def out(tool, args):
        return {"memory": {"stage": stage, "tracks": tracks, "highlight": hl, "picked": picked,
                           "button": button, "fails": fails, "target": target, "looks": looks,
                           "observe_count": nobs, "presses": presses, "steps": steps},
                "act": {"tool": tool, "args": args}}

    if stage == 'start':
        if button is None:
            b = _button_of(cur)
            if b is not None:
                button = b[:3]
        found = _scan_highlight(list(obs.frames), button)
        if found is not None:
            i, cubes, flags = found
            tracks = _tracks_from(cubes)
            hl = [1 if f else 0 for f in flags]
            tracks = _retrack(tracks, list(obs.frames)[i + 1:], button)
        stage = 'observe'
        nobs = 1
        return out('act_observe', {"steps": 120, "tracks": tracks, "button": button, "highlight": hl})

    if stage == 'observe':
        if res is not None:
            if res.get('button') and len(res['button']) >= 2:
                button = [float(v) for v in res['button']]
            if res.get('highlight') is not None and len(res['highlight']) == len(tracks):
                hl = [int(v) for v in res['highlight']]
        if (not hl or sum(hl) == 0) and nobs < 2:
            nobs += 1
            return out('act_observe', {"steps": 60, "tracks": tracks, "button": button, "highlight": hl})
        if button is None:
            b = _button_of(cur)
            if b is not None:
                button = b[:3]
        if button is None and nobs < 3:
            nobs += 1
            return out('act_look', {"steps": 5, "tracks": tracks, "button": None})
        stage = 'press1'
        if button is not None:
            return out('act_press_button', {"x": float(button[0]), "y": float(button[1]), "tracks": tracks})
        stage = 'pick'

    if stage == 'press1':
        presses += 1
        stage = 'pick'
        target = -1

    if stage == 'pick':
        while len(fails) < len(tracks):
            fails = fails + [0]
        failed_call = isinstance(last, str) and (last.startswith('the tool failed') or last.startswith('error'))
        if failed_call and target >= 0 and target < len(fails):
            fails[target] = fails[target] + 1
        if res is not None and target >= 0 and res.get('held') is not None:
            if res.get('held'):
                if target not in picked:
                    picked = picked + [target]
            elif target < len(fails):
                fails[target] = fails[target] + 1
            target = -1
        target = _choose(tracks, hl, picked, fails, tcp)
        if target is None:
            target = -1
        if target >= 0:
            if tracks[target][4] > STALE_MISS and looks < MAX_LOOKS:
                looks += 1
                return out('act_look', {"steps": 20, "tracks": tracks, "button": button})
            if fails[target] >= 2 and fails[target] % 2 == 0 and looks < MAX_LOOKS:
                looks += 1
                fails[target] = fails[target] + 1
                return out('act_look', {"steps": 20, "tracks": tracks, "button": button})
            return out('act_pick', {"target": int(target), "tracks": tracks, "button": button,
                                    "place_back": True})
        stage = 'press2'
        if button is not None:
            return out('act_press_button', {"x": float(button[0]), "y": float(button[1]), "tracks": tracks})

    if stage == 'press2':
        presses += 1
        stage = 'done'

    # still running after the final press: watch, then press again
    if button is not None and presses < 4:
        stage = 'press2'
        return out('act_press_button', {"x": float(button[0]), "y": float(button[1]), "tracks": tracks})
    return out('act_look', {"steps": 30, "tracks": tracks, "button": button})
