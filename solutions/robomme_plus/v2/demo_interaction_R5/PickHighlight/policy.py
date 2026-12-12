"""Decision logic for PickHighlight (RoboMME-Plus).

Goal: press the button, pick up every highlighted cube one by one, press the button again.
Highlights (white discs) show briefly at the start; afterwards the cubes are shuffled
periodically, so every observed frame is fed to a multi-cube tracker whose state lives in memory.
"""

MAX_TRIES = 3
OBSERVE_LIMIT = 160   # total observation steps before giving up waiting
EXPLORE_WAIT = (17, 11)  # timing probe for exploratory rollouts; (0, 0) in deployment


def _state_from(m):
    tr = m.get('tracks') or []
    info = m.get('track_info') or []
    st = {'tracks': [[float(t[0]), float(t[1])] for t in tr], 'vel': [[0.0, 0.0] for _ in tr],
          'votes': [int(v) for v in (m.get('votes') or [0] * len(tr))], 'button': m.get('button'),
          'held': -1, 'still': 0, 'last_step': None}
    if len(st['votes']) != len(tr):
        st['votes'] = [0 for _ in tr]
    if len(info) >= 6:
        st['hlframes'] = int(info[0])
        st['hl_last'] = int(info[1])
        st['still'] = int(info[2])
        st['moving_last'] = int(info[3])
        st['held'] = int(info[4])
        st['last_step'] = int(info[5]) if info[5] is not None and int(info[5]) >= 0 else None
    if m.get('last_phase'):
        st['last_phase'] = m.get('last_phase')
    return st


def _highlighted(votes):
    if not votes:
        return []
    mv = max(votes)
    if mv < 2:
        return []
    thr = max(2, 0.4 * mv)
    return [i for i, v in enumerate(votes) if v >= thr]


def perceive_decide(obs, goal, memory, last):
    """Track cubes over all new frames, then: observe -> press -> pick each highlighted cube -> press."""
    m = dict(memory)
    stage = m.get('stage') or 'start'
    st = _state_from(m)
    _run_frames(list(obs.frames), st)
    targets = [int(v) for v in (m.get('targets') or [])]
    done = [int(v) for v in (m.get('done') or [])]
    tries = int(m.get('tries') or 0)
    cur = m.get('current')
    cur = -1 if cur is None else int(cur)
    presses = int(m.get('presses') or 0)
    nobs = int(m.get('observe_steps') or 0)
    lastp = str(last) if last is not None else ''
    f = obs.current
    stp = int(getattr(f, 'step', 0))

    def out(tool, args):
        info = [st.get('hlframes', 0), st.get('hl_last', -1), st.get('still', 0), st.get('moving_last', -1),
                st.get('held', -1), st['last_step'] if st.get('last_step') is not None else -1]
        mem = {"stage": stage, "tracks": st['tracks'], "votes": st['votes'], "track_info": info,
               "last_phase": st.get('last_phase', ''), "button": st.get('button'), "targets": targets,
               "done": done, "current": cur, "tries": tries, "presses": presses, "observe_steps": nobs}
        return {"memory": mem, "act": {"tool": tool, "args": args}}

    if lastp.startswith('act_observe') and '"steps": ' in lastp:
        nobs += _num_after(lastp, '"steps": ', 0)

    if stage in ('start', 'observe'):
        hlf = st.get('hlframes', 0)
        ended = hlf >= 3 and stp - st.get('hl_last', -1) >= 2
        settled = ended and st.get('moving_last', -1) > st.get('hl_last', -1) and st.get('still', 0) >= 4
        if not settled and nobs < OBSERVE_LIMIT and not (ended and nobs >= 120):
            stage = 'observe'
            return out('act_observe', {"tracks": st['tracks'], "votes": st['votes'],
                                       "hl_last": st.get('hl_last', -1), "hlframes": hlf,
                                       "max_steps": max(10, min(110, OBSERVE_LIMIT - nobs))})
        targets = _highlighted(st['votes'])
        stage = 'press1'
        b = st.get('button')
        if b is not None:
            return out('act_press_button', {"x": float(b[0]), "y": float(b[1]), "tracks": st['tracks']})
        stage = 'pick'

    if stage == 'press1':
        if lastp.startswith('act_press_button'):
            presses += 1
        stage = 'pick'
        cur = -1

    if stage == 'pick':
        if lastp.startswith('act_pick') and cur >= 0:
            if '"placed": true' in lastp:
                done.append(cur)
                tries = 0
            else:
                tries += 1
                if tries >= MAX_TRIES:
                    done.append(cur)
                    tries = 0
        left = [i for i in targets if i not in done and i < len(st['tracks'])]
        if left:
            if cur not in left:
                tx, ty = float(f.tcp[0]), float(f.tcp[1])
                left.sort(key=lambda i: math.hypot(st['tracks'][i][0] - tx, st['tracks'][i][1] - ty))
                cur = left[0]
            wait = EXPLORE_WAIT[0] + EXPLORE_WAIT[1] * ((len(done) + tries) % 3) if EXPLORE_WAIT[0] > 0 else 0
            return out('act_pick', {"tracks": st['tracks'], "target": int(cur), "min_wait": int(wait)})
        stage = 'press2'
        cur = -1
        b = st.get('button')
        if b is not None:
            return out('act_press_button', {"x": float(b[0]), "y": float(b[1]), "tracks": st['tracks']})

    if stage == 'press2':
        if lastp.startswith('act_press_button'):
            presses += 1
        b = st.get('button')
        if b is not None and presses < 4:
            return out('act_press_button', {"x": float(b[0]), "y": float(b[1]), "tracks": st['tracks']})
        stage = 'finished'
    return out('act_observe', {"tracks": st['tracks'], "max_steps": 20})


def _num_after(text, tag, default):
    if tag not in text:
        return default
    s = text.split(tag, 1)[1]
    num = ''
    for ch in s:
        if ch in '0123456789.-':
            num += ch
        else:
            break
    if not num:
        return default
    v = float(num)
    return int(v)
