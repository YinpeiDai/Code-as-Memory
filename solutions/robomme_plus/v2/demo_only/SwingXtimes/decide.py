"""Top-level decision logic for SwingXtimes (RoboMME-Plus).

Plan: parse colour / swing count / first side from the goal; locate cube, both targets and the button in the
first front RGB-D frame; refine the cube with the wrist camera and grasp it; then perform 2*count target visits
alternating first side / other side. Each visit is one closed-loop act_visit call that tracks the (possibly
sliding) target and stops when the target lights red (registered visit). Finally put the cube back down at its
pick location and press the button."""

FIELDS = ('stage', 'color', 'count', 'first', 'cube', 'cube_yaw', 'cube_home', 'target_r', 'target_l',
          'button', 'legs', 'tries', 'home', 'pending', 'note')


def _holding(frame):
    f = float(np.sum(np.asarray(frame.fingers, dtype=float)))
    return 0.012 < f < 0.065


def _grip_yaw(yaw):
    return float((yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def _front_world(frame):
    return _world_points(frame.front_depth, frame.front_K, frame.front_extrinsic)


def _update_targets(m, frame):
    dets = _detect_targets(frame)
    a = _assign_targets(dets, m['target_r'], m['target_l'])
    if a['R'] is not None:
        m['target_r'] = [float(a['R']['xy'][0]), float(a['R']['xy'][1])]
    if a['L'] is not None:
        m['target_l'] = [float(a['L']['xy'][0]), float(a['L']['xy'][1])]
    return a


def _place_spot(m, f):
    """Put-down point: the cube's original pick location unless a (moved) target now lies there; then the
    nearest of a few offsets that keeps >= 7 cm from both targets and the button."""
    base = m['cube_home'] if m['cube_home'] is not None else [float(f.tcp[0]), float(f.tcp[1])]
    avoid = [p for p in (m['target_r'], m['target_l'], m['button']) if p is not None]
    cands = [base] + [[base[0] + dx, base[1] + dy] for dx, dy in
                      ((0.06, 0.0), (0.0, 0.06), (0.0, -0.06), (0.06, 0.06), (0.06, -0.06), (0.1, 0.0))]
    for c in cands:
        if all(math.hypot(c[0] - p[0], c[1] - p[1]) >= 0.07 for p in avoid):
            return [float(c[0]), float(c[1])]
    return [float(base[0]), float(base[1])]


def _place_args(m, f, ph):
    """act_place arguments; the target not visited last is passed so the carry path avoids it."""
    total = 2 * int(m['count'])
    first = m['first']
    other_side = 'L' if first == 'R' else 'R'
    last_side = first if (total - 1) % 2 == 0 else other_side
    avoid = m['target_l'] if last_side == 'R' else m['target_r']
    args = {'x': float(ph[0]), 'y': float(ph[1]), 'yaw': float(f.tcp[5])}
    if avoid is not None:
        args['ox'] = float(avoid[0])
        args['oy'] = float(avoid[1])
    return args


def _ret(m, tool, args):
    return {'memory': m, 'act': {'tool': tool, 'args': args}}


def _go_home(m, f, note):
    h = m['home']
    m['note'] = note
    return _ret(m, 'act_move', {'x': h[0], 'y': h[1], 'z': min(h[2], 0.45), 'yaw': 0.0,
                                'gripper': 1.0 if not _holding(f) else -1.0, 'lift_first': True})


def perceive_decide(obs, goal, memory, last):
    """SwingXtimes policy (see module docstring). Memory holds the parsed goal, the cube / target / button
    estimates, the number of registered visits (legs) and the stage machine."""
    m = {}
    for k in FIELDS:
        m[k] = memory.get(k) if isinstance(memory, dict) else None
    f = obs.current
    if m['color'] is None or m['count'] is None or m['first'] is None:
        g = _parse_goal(goal)
        m['color'], m['count'], m['first'] = g['color'], int(g['count']), g['first']
    if m['legs'] is None:
        m['legs'] = 0
    if m['tries'] is None:
        m['tries'] = 0
    if m['home'] is None:
        m['home'] = [float(v) for v in np.asarray(f.tcp)[:3]]
    if m['stage'] is None:
        m['stage'] = 'scan'
    if getattr(f, 'phase', 'exec') == 'demo':
        return _ret(m, 'act_wait', {'steps': 1})

    # consume the outcome of the previous visit
    if m['pending'] == 'visit':
        m['pending'] = None
        txt = last if isinstance(last, str) else ''
        if txt.startswith('act_visit') and '"visited": true' in txt:
            m['legs'] = int(m['legs']) + 1
            m['note'] = 'visit %d registered' % m['legs']
        else:
            m['tries'] = int(m['tries']) + 1
            m['note'] = 'visit not registered: ' + txt[:120]

    st = m['stage']
    total = 2 * int(m['count'])

    if st == 'scan':
        w, ok = _front_world(f)
        cube = _find_cube(w, ok, f.front_rgb, m['color'])
        if m['button'] is None:
            m['button'] = _find_button(w, ok)
        _update_targets(m, f)
        if cube is None:
            m['tries'] = int(m['tries']) + 1
            h = m['home']
            if math.dist([float(v) for v in np.asarray(f.tcp)[:3]], h) > 0.05:
                return _go_home(m, f, 'cube not seen; returning to view pose')
            m['note'] = 'cube not seen in front view'
            return _ret(m, 'act_wait', {'steps': 5})
        m['cube'] = [float(cube['xy'][0]), float(cube['xy'][1])]
        m['cube_yaw'] = _grip_yaw(cube['yaw'])
        if m['cube_home'] is None:
            m['cube_home'] = list(m['cube'])
        m['stage'] = 'refine'
        return _ret(m, 'act_move', {'x': m['cube'][0], 'y': m['cube'][1], 'z': 0.15, 'yaw': m['cube_yaw'],
                                    'gripper': 1.0, 'lift_first': True})

    if st == 'refine':
        c = None
        if getattr(f, 'wrist_depth', None) is not None and m['cube'] is not None:
            w, ok = _world_points(f.wrist_depth, f.wrist_K, f.wrist_extrinsic)
            c = _find_cube(w, ok, f.wrist_rgb, m['color'], (m['cube'][0], m['cube'][1], 0.07), min_px=30)
        if c is not None:
            m['cube'] = [float(c['xy'][0]), float(c['xy'][1])]
            m['cube_yaw'] = _grip_yaw(c['yaw'])
            m['note'] = 'wrist refined'
        elif int(m['tries']) > 0:
            m['stage'] = 'scan'
            return _go_home(m, f, 'cube not seen by wrist; rescanning')
        m['stage'] = 'grasped'
        return _ret(m, 'act_grasp', {'x': m['cube'][0], 'y': m['cube'][1], 'yaw': m['cube_yaw']})

    if st in ('grasped', 'swing'):
        if not _holding(f):
            m['tries'] = int(m['tries']) + 1
            if st == 'grasped':
                # still hovering over the cube: try the wrist refinement again
                m['stage'] = 'refine'
                m['note'] = 'grasp failed'
                return _ret(m, 'act_move', {'x': m['cube'][0], 'y': m['cube'][1], 'z': 0.15,
                                            'yaw': m['cube_yaw'], 'gripper': 1.0, 'lift_first': True})
            m['stage'] = 'scan'
            return _go_home(m, f, 'cube dropped during swing; rescanning')
        _update_targets(m, f)
        if int(m['legs']) < total:
            first = m['first']
            other = 'L' if first == 'R' else 'R'
            side = first if int(m['legs']) % 2 == 0 else other
            t = m['target_r'] if side == 'R' else m['target_l']
            o = m['target_l'] if side == 'R' else m['target_r']
            if t is None:
                # never seen: guess a side position; act_visit tracks it once visible
                t = [-0.12, -0.2] if side == 'R' else [-0.12, 0.2]
            m['stage'] = 'swing'
            m['pending'] = 'visit'
            args = {'side': side, 'tx': float(t[0]), 'ty': float(t[1])}
            if o is not None:
                args['ox'] = float(o[0])
                args['oy'] = float(o[1])
            return _ret(m, 'act_visit', args)
        m['stage'] = 'press'
        ph = _place_spot(m, f)
        m['note'] = 'all %d visits registered; putting cube down' % total
        return _ret(m, 'act_place', _place_args(m, f, ph))

    if st == 'press':
        if _holding(f):
            ph = _place_spot(m, f)
            m['tries'] = int(m['tries']) + 1
            return _ret(m, 'act_place', _place_args(m, f, ph))
        if m['button'] is None:
            w, ok = _front_world(f)
            m['button'] = _find_button(w, ok)
        if m['button'] is None:
            m['tries'] = int(m['tries']) + 1
            return _go_home(m, f, 'button unknown; returning to view pose')
        m['stage'] = 'done'
        b = m['button']
        return _ret(m, 'act_press', {'x': float(b[0]), 'y': float(b[1])})

    # done: press once more if the episode is still running, then idle
    if m['note'] != 'pressed twice' and m['button'] is not None:
        m['note'] = 'pressed twice'
        b = m['button']
        return _ret(m, 'act_press', {'x': float(b[0]), 'y': float(b[1])})
    return _ret(m, 'act_wait', {'steps': 20})
