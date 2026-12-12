"""Decision entry point for VideoPlaceButton."""


def _match_exec_target(frame, xy):
    """Snap a target location to the nearest target disc seen in the current frame."""
    if xy is None:
        return None
    setup = _target_setup(frame)
    if setup is None:
        return list(xy)
    best, bd = None, 1e9
    for p in _detect_targets_frame(frame, setup, 0.6):
        d = float(np.hypot(p[0] - xy[0], p[1] - xy[1]))
        if d < bd:
            best, bd = p, d
    if best is None or bd > 0.03:
        return list(xy)
    return [float(best[0]), float(best[1])]


def perceive_decide(obs, goal, memory, last):
    """Watch the instruction video once: find the release of the goal-coloured cube the
    goal refers to (first placement after / last before the button press), the target
    under it, and follow that target through every pairwise swap to its final site.
    Then pick the goal-coloured cube and place it on that target; verify and retry."""
    mem = dict(memory)
    for k in ('target', 'analysed', 'attempts', 'stage', 'info', 'color'):
        mem.setdefault(k, None)
    cur = obs.current
    color, when, which = _parse_goal(goal)
    mem['color'] = color
    if not mem['analysed']:
        demo = [f for f in obs.frames if getattr(f, 'phase', '') == 'demo']
        res = None
        if len(demo) >= 10:
            stride = 1 if len(demo) <= 2600 else (2 if len(demo) <= 5200 else 3)
            res = _analyse_video(demo + [cur], goal, stride)
        xy = None
        info = 'no video (%d demo frames)' % len(demo)
        if res is not None:
            xy = res.get('target_xy')
            info = 'method=%s when=%s/%s rel=%s press=%s site=%s ident=%s final=%s nswaps=%d sites=%s' % (
                res.get('method'), when, which, res.get('releases'), res.get('press'),
                res.get('place_site'), res.get('ident'), res.get('final_site'),
                len(res.get('swaps', [])), [[round(a, 3), round(b, 3)] for a, b in res.get('sites', [])])
        if xy is None:
            # no usable video evidence: fall back to the nearest visible target to the cube
            setup = _target_setup(cur)
            dets = _detect_targets_frame(cur, setup, 0.6) if setup is not None else []
            cube = _detect_cube(cur, color)
            if dets:
                if cube is not None:
                    dets = sorted(dets, key=lambda t: (t[0] - cube[0]) ** 2 + (t[1] - cube[1]) ** 2)
                xy = dets[0][:2]
                info += ' fallback-target'
        xy = _match_exec_target(cur, xy)
        mem['target'] = xy
        mem['analysed'] = True
        mem['attempts'] = 0
        mem['stage'] = 'place'
        mem['info'] = info[:1500]
    tgt = mem['target']
    if tgt is None:
        return {'memory': mem, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
    cube = _detect_cube(cur, color)
    on_target = False
    if cube is not None:
        on_target = float(np.hypot(cube[0] - CUBE_X_BIAS - tgt[0], cube[1] - tgt[1])) < 0.02 and cube[2] < 0.06
    attempts = int(mem['attempts'] or 0)
    if attempts > 0 and cube is None:
        # cube not visible after an attempt (occluded or held): do not disturb it blindly
        return {'memory': mem, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
    if mem['stage'] == 'done' or (attempts > 0 and on_target):
        mem['stage'] = 'done'
        return {'memory': mem, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
    if attempts >= 4:
        mem['stage'] = 'done'
        return {'memory': mem, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
    mem['attempts'] = attempts + 1
    args = {'color': color, 'target_x': float(tgt[0]), 'target_y': float(tgt[1])}
    if cube is not None:
        args['cube_x'] = float(cube[0] - CUBE_X_BIAS)
        args['cube_y'] = float(cube[1])
    return {'memory': mem, 'act': {'tool': 'act_pick_place', 'args': args}}
