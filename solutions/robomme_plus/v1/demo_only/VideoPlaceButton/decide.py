"""Decision entry point for VideoPlaceButton."""

MAX_ATTEMPTS = 3
DONE_TOL = 0.008       # cube top-face centre (grasp frame) within this of the target centre (expert: 2.6-5.1 mm)


def _snap_target(frame, xy):
    """Snap a remembered target location to the nearest disc visible now (within 4 cm)."""
    if xy is None:
        return None
    try:
        dets = _detect_targets(frame)
    except (ValueError, TypeError, IndexError):
        return [float(xy[0]), float(xy[1])]
    best, bd = None, 1e9
    for c in dets:
        d = float(np.hypot(c[0] - xy[0], c[1] - xy[1]))
        if d < bd:
            best, bd = c, d
    if best is None or bd > 0.04:
        return [float(xy[0]), float(xy[1])]
    if bd < 0.012:
        # the video site estimate is from an unoccluded first frame; keep it unless clearly moved
        return [float(xy[0]), float(xy[1])]
    return [float(best[0]), float(best[1])]


def _init_memory(memory):
    mem = {}
    for k in ('target', 'analysed', 'attempts', 'stage', 'info', 'color'):
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    return mem


def perceive_decide(obs, goal, memory, last):
    """Analyse the task video once (goal cube's first on-target release after the button
    press, followed through all target swaps), then pick the goal-coloured cube and place it
    on that target; verify with the front camera and retry a bounded number of times."""
    mem = _init_memory(memory)
    cur = obs.current
    color, when, ordinal = _parse_goal(goal)
    mem['color'] = color
    if not mem['analysed']:
        demo = [f for f in obs.frames if getattr(f, 'phase', '') == 'demo']
        if len(demo) < 10 and len(obs.frames) > 10:
            # unexpected phase labels: treat every frame before the current one as the video
            demo = list(obs.frames[:-1])
        res = None
        if len(demo) >= 10:
            stride = 1 if len(demo) <= 3000 else int(math.ceil(len(demo) / 3000.0))
            res = _analyse_video(demo, goal, stride)
        xy = None
        info = 'no video'
        if res is not None:
            xy = res.get('target_xy')
            info = 'method=%s note=%s rel=%s site0=%s final=%s swaps=%s h=%s mode=%s' % (
                res.get('method'), res.get('note'), res.get('release'), res.get('site0'),
                res.get('final_site'), res.get('n_swaps'), res.get('h'), res.get('mode'))
        if xy is None:
            # no usable video evidence: fall back to the visible target nearest to the cube
            dets = _detect_targets(cur)
            cube = _detect_cube(cur, color)
            if dets:
                if cube is not None:
                    dets = sorted(dets, key=lambda t: (t[0] - cube[0]) ** 2 + (t[1] - cube[1]) ** 2)
                xy = dets[0]
                info += ' fallback-target'
        mem['target'] = _snap_target(cur, xy)
        mem['analysed'] = True
        mem['attempts'] = 0
        mem['stage'] = 'place'
        mem['info'] = info[:400]
    tgt = mem['target']
    attempts = int(mem['attempts'] or 0)
    mem['attempts'] = attempts
    if tgt is None:
        mem['stage'] = 'no-target'
        return {'memory': mem, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
    cube = _detect_cube(cur, color)
    if attempts > 0 and cube is None:
        # cube not visible after an attempt (occluded or held): do not disturb it blindly
        return {'memory': mem, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
    on_target = False
    if cube is not None:
        on_target = float(np.hypot(cube[0] - CUBE_X_BIAS - tgt[0], cube[1] - tgt[1])) < DONE_TOL
    if mem['stage'] == 'done' or (attempts > 0 and on_target) or attempts >= MAX_ATTEMPTS:
        mem['stage'] = 'done'
        return {'memory': mem, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
    mem['attempts'] = attempts + 1
    mem['stage'] = 'place'
    args = {'color': color, 'target_x': float(tgt[0]), 'target_y': float(tgt[1])}
    if cube is not None:
        args['cube_x'] = float(cube[0] - CUBE_X_BIAS)
        args['cube_y'] = float(cube[1])
    return {'memory': mem, 'act': {'tool': 'act_pick_place', 'args': args}}
