"""Decision logic for PickHighlight (RoboMME-Plus).

Episode (from the 3 demos): white highlight discs mark the target cubes from step ~10 for
23-44 steps; right after they vanish, cube pairs start swapping positions periodically
(period 140/100/80 steps for easy/medium/hard, ~37 steps per swap). The policy tracks every
cube through every observed frame, remembers which tracks were highlighted, presses the
button, picks (lifts and puts back) each highlighted cube and finally presses the button."""

HL_COVER = 11          # of 16 angular sectors around a cube covered by disc pixels
HL_FRAME_MIN = 150     # disc pixels in a frame for it to count as a highlight frame
MAX_TRIES = 2          # pick decisions per target (each act_pick also retries internally)
MAX_FINAL_PRESS = 3
SOFT_BUDGET = 1300     # episode frames we aim to stay within (expert demos: 1264-1345)
PICK_EST = 110         # frames per pick without optional waits
FINAL_EST = 110        # frames for the final press


def _scan(frames, st, votes, hl_frames, button, want_hl):
    """Track all cubes through `frames` with tracker state `st` (swap starts included); when
    want_hl accumulate highlight votes per track. Returns (votes, hl_frames, last disc count)."""
    last_disc = 0
    for f in frames:
        if want_hl:
            P, D = _frame_points(f, want_disc=True)
            if len(D) and button is not None:
                D = D[np.hypot(D[:, 0] - button[0], D[:, 1] - button[1]) > 0.07]
            last_disc = int(len(D))
            _track_step(st, f, P)
            if len(D) >= HL_FRAME_MIN:
                hl_frames += 1
                for k, (ring, cover) in enumerate(_highlight_scores(st['tracks'], D)):
                    if cover >= HL_COVER and k < len(votes):
                        votes[k] += 1
        else:
            _track_step(st, f)
    return votes, hl_frames, last_disc


def _after(last, key):
    """Text following '"key": ' in the previous act result, or None."""
    if not isinstance(last, str):
        return None
    tag = '"' + key + '": '
    i = last.find(tag)
    if i < 0:
        return None
    return last[i + len(tag):]


def _parse_int(last, key):
    s = _after(last, key)
    if s is None:
        return None
    num = ''
    for ch in s:
        if ch in '0123456789-':
            num += ch
        else:
            break
    try:
        return int(num)
    except ValueError:
        return None


def _parse_int_list(last, key):
    s = _after(last, key)
    if s is None or not s.startswith('['):
        return None
    j = s.find(']')
    if j < 0:
        return None
    out = []
    for part in s[1:j].split(','):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            return None
    return out


def _parse_tracks(last, n):
    """Track list returned by the previous act tool (JSON text after '->'), or None."""
    s = _after(last, 'tracks')
    if s is None or not s.startswith('['):
        return None
    if s.startswith('[]'):
        return [] if n == 0 else None
    j = s.find(']]')
    if j < 0:
        return None
    out = []
    for part in s[1:j + 1].split(']'):
        part = part.replace('[', '').replace(',', ' ').strip()
        if not part:
            continue
        nums = part.split()
        if len(nums) != 2:
            return None
        try:
            out.append([float(nums[0]), float(nums[1])])
        except ValueError:
            return None
    if len(out) != n:
        return None
    return out


def _last_held(last):
    if not isinstance(last, str) or '"held"' not in last:
        return None
    return '"held": true' in last


def _initial_button(frame):
    b = _detect_button(frame, 'wrist')
    if b is None:
        b = _detect_button(frame, 'front')
    return b


def perceive_decide(obs, goal, memory, last):
    """State machine: watch highlights (tracking all cubes) -> press button -> pick each
    highlighted cube (lift, put back) -> press button again."""
    m = dict(memory)
    stage = m.get('stage') or 'start'
    tracks = m.get('tracks') or []
    targets = m.get('targets') or []
    done = m.get('done') or []
    failed = m.get('failed') or []
    votes = m.get('votes') or []
    hl_frames = m.get('hl_frames') or 0
    button = m.get('button')
    presses = m.get('presses') or 0
    tries = m.get('tries') or 0
    cur = m.get('cur')
    if cur is None:
        cur = -1
    frame_idx = m.get('frame_idx') or 0
    swaps = m.get('swaps') or []
    last_motion = m.get('last_motion')
    if last_motion is None:
        last_motion = -999
    ndec = (m.get('n_dec') or 0) + 1
    frames = list(obs.frames)

    def out(tool, args):
        return {"memory": {"stage": stage, "tracks": tracks, "targets": targets, "done": done,
                           "failed": failed, "votes": votes, "hl_frames": hl_frames,
                           "button": button, "presses": presses, "tries": tries, "cur": cur,
                           "n_dec": ndec, "frame_idx": frame_idx, "swaps": swaps,
                           "last_motion": last_motion},
                "act": {"tool": tool, "args": args}}

    def trk_args():
        return {"tracks": tracks, "frame_idx": int(frame_idx), "swaps": swaps, "last_motion": int(last_motion)}

    if stage == 'start':
        f0 = frames[0]
        tracks = _detect_cubes(f0)
        button = _initial_button(f0)
        votes = [0] * len(tracks)
        st = _new_track_state(tracks, 0, [], None)
        votes, hl_frames, last_disc = _scan(frames[1:], st, votes, 0, button, True)
        tracks, frame_idx, swaps, last_motion = st['tracks'], st['idx'], st['swaps'], st['last_motion']
        if hl_frames >= 3 and last_disc < 100:
            stage = 'decide'
        else:
            stage = 'watch'
            return out('act_watch', {"max_steps": 150, "button": button})

    if stage == 'watch':
        st = _new_track_state(tracks, frame_idx, swaps, last_motion)
        votes, hl_frames, last_disc = _scan(frames, st, votes, hl_frames, button, True)
        tracks, frame_idx, swaps, last_motion = st['tracks'], st['idx'], st['swaps'], st['last_motion']
        if (hl_frames < 3 or last_disc >= 100) and ndec <= 3:
            return out('act_watch', {"max_steps": 150, "button": button})  # highlight not over yet
        stage = 'decide'

    if stage == 'decide':
        if button is None:
            button = _initial_button(obs.current)
        need = max(2, int(math.ceil(0.5 * hl_frames)))
        targets = [k for k in range(len(tracks)) if votes[k] >= need]
        stage = 'press1'
        if button is not None:
            args = trk_args()
            args.update({"x": float(button[0]), "y": float(button[1])})
            return out('act_press_button', args)
        stage = 'pick'  # no button seen (unexpected): go straight to the cubes

    # later decisions: take the tracker state from the act result, else re-track the frames
    if stage in ('press1', 'pick', 'final') and ndec > 1:
        tr = _parse_tracks(last, len(tracks))
        fi = _parse_int(last, 'frame_idx')
        sw = _parse_int_list(last, 'swaps')
        lm = _parse_int(last, 'last_motion')
        if tr is not None and fi is not None and sw is not None and lm is not None:
            tracks, frame_idx, swaps, last_motion = tr, fi, sw, lm
        else:
            st = _new_track_state(tracks, frame_idx, swaps, last_motion)
            _scan(frames, st, [], 0, button, False)
            tracks, frame_idx, swaps, last_motion = st['tracks'], st['idx'], st['swaps'], st['last_motion']
        swaps = swaps[-12:]

    if stage == 'press1':
        presses += 1
        stage = 'pick'
        cur = -1

    if stage == 'pick':
        if cur >= 0:
            held = _last_held(last)
            if held:
                if cur not in done:
                    done.append(cur)
                tries = 0
            else:
                tries += 1
                lost = isinstance(last, str) and '"lost": true' in last
                if tries >= MAX_TRIES or lost:
                    failed.append(cur)
                    tries = 0
            if cur in done or cur in failed:
                cur = -1
        remaining = [k for k in targets if k not in done and k not in failed and 0 <= k < len(tracks)]
        if remaining:
            if cur < 0 or cur not in remaining:
                t = obs.current.tcp
                cur = min(remaining, key=lambda k: math.hypot(tracks[k][0] - t[0], tracks[k][1] - t[1]))
            slack = SOFT_BUDGET - int(frame_idx) - PICK_EST * len(remaining) - FINAL_EST
            args = trk_args()
            args.update({"target": int(cur), "place": True, "button": button, "slack": int(slack)})
            return out('act_pick', args)
        stage = 'final'
        cur = -1
        if button is not None:
            presses += 1
            args = trk_args()
            args.update({"x": float(button[0]), "y": float(button[1])})
            return out('act_press_button', args)

    if stage == 'final':
        # the episode did not end after the final press: press again a few times, then wait
        if button is not None and presses < 1 + MAX_FINAL_PRESS:
            presses += 1
            args = trk_args()
            args.update({"x": float(button[0]), "y": float(button[1])})
            return out('act_press_button', args)
    return out('act_watch', {"max_steps": 20, "button": button})
