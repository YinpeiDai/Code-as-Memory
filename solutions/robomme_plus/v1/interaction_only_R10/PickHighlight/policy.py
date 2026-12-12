"""Decision logic for PickHighlight (RoboMME-Plus).

Observed task structure (training episode 0): a few cubes are highlighted by white discs for ~45 steps,
then subsets of cubes swap positions every ~140 steps (each swap lasting ~38 steps). The policy tracks
every cube through all frames with the static front camera, remembers which tracks were highlighted,
presses the button, picks & replaces each highlighted cube during quiet windows between swaps and
finally presses the button again."""

DEFAULT_PERIOD = 140      # steps between swap starts (measured in episode 0; re-estimated online)
DEFAULT_SWAP_LEN = 37     # steps a swap lasts (re-estimated online)
FIRST_HOLD = 100
MAX_OBSERVE = 6
MAX_TRIES = 3
PARKED_Z = 0.2            # TCP above this: arm does not disturb the front-camera view of cubes
EVENT_MIN_FRAMES = 3      # consecutive moving frames that start a swap event
QUIET_FRAMES = 2          # still frames that end it
PRESS_EST = 22            # steps a press needs beyond travel to hover height (until release)
PICK_EST = 29             # steps a pick needs beyond travel to hover height (until release)


def _period(events):
    """Swap period from event starts; gaps close to an integer multiple of the shortest plausible gap are
    normalised, irregular gaps (e.g. 1.5 periods) are ignored."""
    ev = sorted(events)
    d = [b - a for a, b in zip(ev[:-1], ev[1:]) if b - a > 50]
    if not d:
        return DEFAULT_PERIOD
    p0 = min(d)
    est = []
    for x in d:
        r = x / p0
        k = int(round(r))
        if k >= 1 and abs(r - k) < 0.2:
            est.append(x / k)
    if not est:
        return float(p0)
    est = sorted(est)
    return float(est[len(est) // 2])


def _next_start(events, now):
    if not events:
        return None
    last = max(events)
    p = _period(events)
    k = max(1, int(math.ceil((now - last) / p)))
    t = last + k * p
    return t


def _process(frames, st):
    """Advance tracker state `st` (dict) over new frames; detect swap events and highlights."""
    for f in frames:
        step = int(f.step)
        if step <= st['last_step']:
            continue
        st['last_step'] = step
        parked = float(f.tcp[2]) > PARKED_Z
        st['parked_run'] = st['parked_run'] + 1 if parked else 0
        tracks, vels = st['tracks'], st['vels']
        if parked:
            nt, nv, moved, nd = _track_update(tracks, vels, f, ('front',))
        else:
            # robot working: cubes are assumed still; tight gate, no velocity
            zv = [[0.0, 0.0] for _ in vels]
            nt, nv, moved, nd = _track_update(tracks, zv, f, ('front',), gate=0.02)
            nv = [[0.0, 0.0] for _ in nv]
            moved = False
        if not tracks:
            st['hl'] = [0] * len(nt)
            st['rmin'] = [-1] * len(nt)
            st['rmax'] = [-1] * len(nt)
        st['tracks'], st['vels'] = nt, nv
        if moved:
            st['run'] += 1
            st['quiet'] = 0
            if st['run'] >= EVENT_MIN_FRAMES and not st['moving']:
                st['moving'] = True
                st['mv_start'] = step - EVENT_MIN_FRAMES + 1
                s = step - EVENT_MIN_FRAMES + 1
                if st['parked_run'] >= EVENT_MIN_FRAMES + 2 and (not st['events'] or s - max(st['events']) > 50):
                    st['events'].append(s)
            st['rmin'] = [-1] * len(nt)
            st['rmax'] = [-1] * len(nt)
        else:
            st['run'] = 0
            st['quiet'] += 1
            if st['moving'] and st['quiet'] >= QUIET_FRAMES:
                st['moving'] = False
                end = step - QUIET_FRAMES
                if st['events'] and 20 < end - max(st['events']) < 60:
                    st['swap_len'] = end - max(st['events'])
                elif (parked and end - int(st['mv_start'] if st['mv_start'] is not None else end) >= 15
                      and (not st['events'] or end - max(st['events']) > 60)):
                    # start was not seen (arm busy): infer it from the end and the swap duration
                    sl = st['swap_len'] if st['swap_len'] else DEFAULT_SWAP_LEN
                    st['events'].append(int(end - sl))
            if parked and not st['moving'] and nt and step % 2 == 0:
                c = _cam(f, 'front')
                rc = _ring_counts(c[0], c[1], c[2], c[3], nt)
                for k, r in enumerate(rc):
                    if st['rmin'][k] < 0 or r < st['rmin'][k]:
                        st['rmin'][k] = r
                    if r > st['rmax'][k]:
                        st['rmax'][k] = r
                    if st['rmax'][k] - st['rmin'][k] >= HL_MIN:
                        if not st['hl'][k]:
                            st['hl_step'] = step
                        st['hl'][k] = 1
                st['hl_on'] = 1 if any((r - st['rmin'][k]) >= HL_MIN for k, r in enumerate(rc)) else 0
    return st


def perceive_decide(obs, goal, memory, last):
    """Track cubes and swaps; watch highlights -> press button -> pick (and replace) each highlighted cube
    in quiet windows -> press the button again to stop."""
    m = dict(memory)
    st = {
        'tracks': m.get('tracks') or [], 'vels': m.get('vels') or [], 'hl': m.get('hl') or [],
        'rmin': m.get('rmin') or [], 'rmax': m.get('rmax') or [], 'events': m.get('events') or [],
        'moving': bool(m.get('moving')), 'run': int(m.get('run') or 0), 'quiet': int(m.get('quiet') or 0),
        'last_step': int(m.get('last_step') if m.get('last_step') is not None else -1),
        'swap_len': m.get('swap_len'), 'parked_run': int(m.get('parked_run') or 0), 'mv_start': m.get('mv_start'), 'hl_on': int(m.get('hl_on') or 0), 'hl_step': m.get('hl_step'),
    }
    stage = m.get('stage') or 'start'
    done = list(m.get('done') or [])
    tries = int(m.get('tries') or 0)
    cur = m.get('current')
    nobs = int(m.get('observe_count') or 0)
    button = m.get('button')
    presses = int(m.get('presses') or 0)
    rounds = int(m.get('rounds') or 1)
    note = ''

    st = _process(obs.frames, st)
    f = obs.current
    now = int(f.step)
    if button is None and float(f.tcp[2]) > PARKED_Z:
        c = _cam(f, 'wrist')
        if c is not None:
            button = _detect_button(c[0], c[1], c[2], c[3])

    # previous pick outcome
    res = _parse_last(last)
    if res is not None and cur is not None and cur < len(st['tracks']):
        if res.get('x') is not None and not res.get('aborted'):
            st['tracks'][cur] = [float(res['x']), float(res['y'])]
        if res.get('held'):
            if cur not in done:
                done.append(cur)
            tries = 0
            cur = None
        elif not res.get('aborted'):
            tries += 1
            if tries >= MAX_TRIES:
                done.append(cur)
                tries = 0
                cur = None
    if last and isinstance(last, str) and last.startswith('act_press_button') and '"pressed": true' in last:
        presses += 1
    ms = _num_after(last, '"motion_start": ') if (isinstance(last, str) and last.startswith('act_park_wait')) else None
    if ms is not None and (not st['events'] or min(abs(ms - e) for e in st['events']) > 50):
        st['events'].append(int(ms))
        st['events'] = sorted(st['events'])

    def out(tool, args):
        mem = {"stage": stage, "tracks": st['tracks'], "vels": st['vels'], "hl": st['hl'],
               "rmin": st['rmin'], "rmax": st['rmax'], "events": st['events'], "moving": st['moving'],
               "run": st['run'], "quiet": st['quiet'], "last_step": st['last_step'],
               "swap_len": st['swap_len'], "parked_run": st['parked_run'], "mv_start": st['mv_start'], "hl_on": st['hl_on'], "hl_step": st['hl_step'],
               "done": done, "tries": tries, "current": cur, "observe_count": nobs, "button": button,
               "presses": presses, "rounds": rounds, "note": note}
        print('[last] %s' % (str(last)[:300],))
        print('[decide] step=%d stage=%s tool=%s args=%s note=%s hl=%s done=%s events=%s P=%.1f' % (
            now, stage, tool, args, note, st['hl'], done, st['events'], _period(st['events'])))
        return {"memory": mem, "act": {"tool": tool, "args": args}}

    if stage == 'start':
        stage = 'observe'
        nobs = 1
        return out('act_hold', {"steps": FIRST_HOLD})

    targets = [k for k, h in enumerate(st['hl']) if h and k not in done]
    tcp = f.tcp

    if stage == 'observe':
        seen_hl = any(st['hl'])
        ready = seen_hl and not st['hl_on'] and len(st['events']) >= 2 and not st['moving']
        if not ready and nobs < MAX_OBSERVE:
            nobs += 1
            note = 'observe hl=%d events=%s moving=%s' % (sum(st['hl']), st['events'], st['moving'])
            if seen_hl and not st['hl_on'] and button is not None and float(tcp[2]) > PARK_Z + 0.05:
                # pre-position above the button while waiting for the period measurement
                return out('act_park_wait', {"until_step": now + 20, "x": float(button[0]), "y": float(button[1]),
                                             "quiet": True, "max_extra": 160})
            return out('act_hold', {"steps": 30 if not st['moving'] else 10})
        stage = 'work'

    swap_len = st['swap_len'] if st['swap_len'] else DEFAULT_SWAP_LEN
    swap_len = max(30, min(60, swap_len))
    nxt = _next_start(st['events'], now)
    if nxt is None:
        nxt = now + 10000
    avail = nxt - now - 2

    in_swap = False
    if st['events']:
        P = _period(st['events'])
        lastev = max(st['events'])
        prev_pred = lastev + int(math.floor((now - lastev) / P)) * P if now >= lastev else lastev
        in_swap = -2 <= now - prev_pred < swap_len + 2
    last_wait = isinstance(last, str) and last.startswith('act_park_wait')
    if st['moving'] or (in_swap and not last_wait):
        note = 'swap in progress' if st['moving'] else 'predicted swap'
        return out('act_park_wait', {"until_step": now + 1, "quiet": True, "max_extra": 60, "need_motion": False})

    def wait(px, py):
        # hold from just before the predicted swap start until it has ended (start time is measured)
        return out('act_park_wait', {"until_step": int(max(now + 1, nxt - 8)), "x": float(px), "y": float(py),
                                     "quiet": True, "max_extra": int(swap_len + 45)})

    def travel(px, py):
        return math.hypot(px - tcp[0], py - tcp[1]) / MAX_LIN + abs(tcp[2] - 0.14) / MAX_LIN

    if stage == 'work' and presses == 0:
        if button is None:
            note = 'no button'
            presses = 1
        else:
            est = travel(button[0], button[1]) + PRESS_EST
            if avail < est:
                note = 'wait for press window avail=%d est=%d' % (avail, est)
                return wait(button[0], button[1])
            note = 'press1'
            return out('act_press_button', {"x": float(button[0]), "y": float(button[1])})

    if stage == 'work' and targets:
        if cur is None or cur not in targets:
            cur = min(targets, key=lambda k: math.hypot(st['tracks'][k][0] - tcp[0], st['tracks'][k][1] - tcp[1]))
        t = st['tracks'][cur]
        est = travel(t[0], t[1]) + PICK_EST
        if avail < est:
            note = 'wait for pick window avail=%d est=%d' % (avail, est)
            return wait(t[0], t[1])
        note = 'pick track %d' % cur
        return out('act_pick', {"x": float(t[0]), "y": float(t[1]), "deadline": int(nxt - 1)})

    if stage == 'work':
        stage = 'final'
    if stage == 'final' and presses < 2 and button is not None:
        est = travel(button[0], button[1]) + PRESS_EST
        if avail < est:
            note = 'wait for final press window avail=%d est=%d' % (avail, est)
            return wait(button[0], button[1])
        note = 'final press'
        return out('act_press_button', {"x": float(button[0]), "y": float(button[1])})
    if rounds < 2 and presses >= 2:
        # the episode did not end after the final press: some pick may not have counted; redo them once
        rounds += 1
        done = []
        presses = 1
        stage = 'work'
        note = 'retry round'
        return out('act_hold', {"steps": 1})
    stage = 'finished'
    return out('act_hold', {"steps": 20})


def _num_after(text, tag):
    """Number following `tag` in text, or None."""
    if not isinstance(text, str) or tag not in text:
        return None
    txt = text.split(tag)[1]
    num = ''
    for ch in txt:
        if ch in '0123456789.-eE+':
            num += ch
        else:
            break
    try:
        return float(num)
    except ValueError:
        return None


def _parse_last(last):
    """Extract held/aborted/x/y from the previous act_pick outcome text; None otherwise."""
    if isinstance(last, dict):
        return last if 'held' in last else None
    if not isinstance(last, str) or not last.startswith('act_pick') or '"held"' not in last:
        return None
    res = {'held': '"held": true' in last, 'aborted': '"aborted": true' in last}
    for key in ('x', 'y'):
        tag = '"' + key + '": '
        if tag in last:
            txt = last.split(tag)[1]
            num = ''
            for ch in txt:
                if ch in '0123456789.-eE+':
                    num += ch
                else:
                    break
            try:
                res[key] = float(num)
            except ValueError:
                res[key] = None
    return res
