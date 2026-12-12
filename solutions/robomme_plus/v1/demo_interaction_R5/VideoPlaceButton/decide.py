"""Decision entry point for VideoPlaceButton."""


def _match_exec_target(frame, xy, rc=None):
    """Snap a remembered target location to the nearest target ring seen in the current frame."""
    if xy is None:
        return None
    K, E = _cam(frame)
    if K is None or E is None:
        return list(xy)
    sites, refs, _ = _sites_from(frame, (K, E), rc)
    best, bd = None, 1e9
    for s in sites:
        d = float(np.hypot(s[0] - xy[0], s[1] - xy[1]))
        if d < bd:
            best, bd = s, d
    if best is None or bd > 0.04:
        return list(xy)
    return [float(best[0]), float(best[1])]


def perceive_decide(obs, goal, memory, last):
    """Watch the instruction video once (goal cube's chosen placement relative to the button
    press, followed through all target exchanges), then pick the goal-coloured cube and place
    it on that target; verify with the front camera and retry a few times."""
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
            stride = 1 if len(demo) <= 4000 else int(math.ceil(len(demo) / 4000.0))
            res = _analyse_video(demo, goal, stride)
        xy = None
        info = 'no video'
        if res is not None:
            xy = res.get('target_xy')
            info = 'method=%s %s/%s place=%s@%s site0=%s path=%s nswaps=%d segs=%s' % (
                res.get('method'), which, when, res.get('place_xy'), res.get('place_idx'),
                res.get('site0'), res.get('path'), len(res.get('swaps', [])), res.get('segments'))
        if xy is None:
            # no usable video evidence: fall back to the visible target nearest to the cube
            K, E = _cam(cur)
            sites = _sites_auto(cur, (K, E))[0] if K is not None else []
            cube = _detect_cube(cur, color)
            if sites:
                if cube is not None:
                    sites = sorted(sites, key=lambda t: (t[0] - cube[0]) ** 2 + (t[1] - cube[1]) ** 2)
                xy = sites[0]
                info += ' fallback-target'
        xy = _match_exec_target(cur, xy, res.get('ring_color') if res is not None else None)
        mem['target'] = xy
        mem['analysed'] = True
        mem['attempts'] = 0
        mem['stage'] = 'place'
        mem['info'] = info[:900]
    tgt = mem['target']
    if tgt is None:
        return {'memory': mem, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
    cube = _detect_cube(cur, color)
    on_target = False
    if cube is not None:
        on_target = float(np.hypot(cube[0] - CUBE_X_BIAS - tgt[0], cube[1] - tgt[1])) < 0.03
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
