"""Top-level decision logic for SwingXtimes (RoboMME-Plus)."""

HOVER_Z = 0.15
CARRY_Z = 0.10
VISIT_Z = 0.10
FIELDS = ('stage', 'color', 'count', 'order', 'cube', 'cube_yaw', 'target_r', 'target_l', 'button', 'legs',
          'tries', 'home', 'note')


def _holding(frame):
    f = float(np.sum(np.asarray(frame.fingers, dtype=float)))
    return 0.012 < f < 0.065


def _scan_front(frame, color):
    w, ok = _world_points(frame.front_depth, frame.front_K, frame.front_extrinsic)
    rgb = frame.front_rgb
    cube = _find_cube(w, ok, rgb, color)
    big = [t for t in _flat_targets(w, ok, 25) if t['n'] >= 60]
    targets = [t['xy'] for t in big[:2]]
    button = _button_geo(w, ok)
    if len(targets) < 2 or button is None:
        fx = _find_fixtures(w, ok, rgb)       # colour-based fallback
        if len(targets) < 2:
            targets = fx['targets']
        if button is None:
            button = fx['button']
    return cube, {'targets': targets, 'button': button}


def _scan_wrist(frame, color, near):
    w, ok = _world_points(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic)
    region = None if near is None else (near[0], near[1], 0.07)
    return _find_cube(w, ok, frame.wrist_rgb, color, region)


def _grip_yaw(yaw):
    return float((yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def _last_target(last):
    """Final target xy reported by the previous act_carry result string, or None."""
    if not isinstance(last, str) or not last.startswith('act_carry'):
        return None
    i = last.find('"target": [')
    if i < 0:
        return None
    j = last.find(']', i)
    try:
        v = [float(t) for t in last[i + 11:j].split(',')]
    except ValueError:
        return None
    return v if len(v) == 2 else None


def _refresh_targets(m, frame, last=None, prev_side=None):
    """Re-locate both targets (they slide away when approached): previous act_carry's final target, then
    the two side-extreme blobs of the front view, else nearest blob to each stored estimate."""
    lt = _last_target(last)
    if lt is not None and prev_side in ('right', 'left'):
        m['target_r' if prev_side == 'right' else 'target_l'] = lt
    w, ok = _world_points(frame.front_depth, frame.front_K, frame.front_extrinsic)
    allt = _flat_targets(w, ok, 20)
    big = sorted([t for t in allt if t['n'] >= 60], key=lambda t: t['xy'][1])
    if len(big) >= 2 and big[0]['xy'][1] < big[-1]['xy'][1] - 0.15:
        m['target_r'] = [float(v) for v in big[0]['xy']]
        m['target_l'] = [float(v) for v in big[-1]['xy']]
        return
    for k in ('target_r', 'target_l'):
        if m[k] is None:
            continue
        t = _track_target(frame, m[k], radius=0.12, cams=('front',))
        if t is not None and t['n'] >= 40:
            m[k] = [float(t['xy'][0]), float(t['xy'][1])]


def perceive_decide(obs, goal, memory, last):
    """SwingXtimes policy: parse cube colour, repetition count and side order from the goal; locate the cube,
    the two targets and the button with front RGB-D (targets/button by height); refine the cube with the wrist
    camera; grasp; alternate first/second-side target visits (right=-y, left=+y) `count` times with closed-loop
    target tracking (targets can slide away when approached); put the cube down on the last visited target;
    re-detect and press the button."""
    m = dict(memory)
    for k in FIELDS:
        if k not in m:
            m[k] = None
    f = obs.current
    if m['color'] is None or m['count'] is None or m['order'] is None:
        g = _parse_goal(goal)
        m['color'], m['count'], m['order'] = g['color'], g['count'], g['order']
    if m['legs'] is None:
        m['legs'] = 0
    if m['tries'] is None:
        m['tries'] = 0
    if m['home'] is None:
        m['home'] = [float(v) for v in np.asarray(f.tcp)[:3]]
    if m['stage'] is None:
        m['stage'] = 'scan'
    if getattr(f, 'phase', 'exec') == 'demo':
        return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 1}}}

    st = m['stage']
    if st == 'scan':
        cube, fx = _scan_front(f, m['color'])
        ts = sorted(fx['targets'], key=lambda p: p[1])
        if len(ts) >= 2 and m['target_r'] is None:
            m['target_r'], m['target_l'] = ts[0], ts[-1]
        if fx['button'] is not None and m['button'] is None:
            m['button'] = fx['button']
        if cube is None:
            m['tries'] += 1
            m['note'] = 'cube not seen in front view'
            if m['tries'] > 4:
                m['stage'] = 'press'
            return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 5}}}
        m['cube'] = cube['xy']
        m['cube_yaw'] = _grip_yaw(cube['yaw'])
        m['stage'] = 'refine'
        return {'memory': m, 'act': {'tool': 'act_move', 'args': {
            'x': m['cube'][0], 'y': m['cube'][1], 'z': HOVER_Z, 'yaw': m['cube_yaw'], 'gripper': 1.0,
            'lift_first': True}}}

    if st == 'refine':
        c = _scan_wrist(f, m['color'], m['cube'])
        if c is not None and c['n'] >= 30:
            m['cube'] = c['xy']
            m['cube_yaw'] = _grip_yaw(c['yaw'])
            m['note'] = 'wrist refined'
        m['stage'] = 'grasped'
        return {'memory': m, 'act': {'tool': 'act_grasp', 'args': {
            'x': m['cube'][0], 'y': m['cube'][1], 'yaw': m['cube_yaw']}}}

    if st in ('grasped', 'swing'):
        if not _holding(f):
            if st == 'swing' and m['legs'] > 0:
                m['legs'] -= 1
            m['tries'] += 1
            m['note'] = 'not holding cube'
            if m['tries'] > 4:
                m['stage'] = 'press'
                return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                    'x': f.tcp[0], 'y': f.tcp[1], 'z': HOVER_Z, 'yaw': 0.0, 'gripper': 1.0}}}
            m['stage'] = 'scan'
            h = m['home']
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': h[2], 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
        if m['target_r'] is None or m['target_l'] is None:
            m['stage'] = 'press'
            return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 1}}}
        prev_side = None
        if m['legs'] > 0 and m['order']:
            prev_side = m['order'][(m['legs'] - 1) % 2]
        _refresh_targets(m, f, last, prev_side)
        m['stage'] = 'swing'
        key = {'right': 'target_r', 'left': 'target_l'}
        order = m['order'] if m['order'] else ['right', 'left']
        if m['legs'] < 2 * m['count']:
            t = m[key[order[m['legs'] % 2]]]
            other = m[key[order[(m['legs'] + 1) % 2]]]
            m['legs'] += 1
            m['note'] = 'leg %d to %s' % (m['legs'], order[(m['legs'] - 1) % 2])
            return {'memory': m, 'act': {'tool': 'act_carry', 'args': {
                'x': t[0], 'y': t[1], 'z': CARRY_Z, 'yaw': m['cube_yaw'], 'visit_z': VISIT_Z,
                'avoid': [other], 'side': order[(m['legs'] - 1) % 2]}}}
        m['stage'] = 'rescan'
        t = m[key[order[1]]]
        return {'memory': m, 'act': {'tool': 'act_place', 'args': {'x': t[0], 'y': t[1], 'yaw': m['cube_yaw']}}}

    if st == 'rescan':
        w, ok = _world_points(f.front_depth, f.front_K, f.front_extrinsic)
        b = _button_geo(w, ok)
        if b is not None and (m['button'] is None or math.hypot(b[0] - m['button'][0], b[1] - m['button'][1]) < 0.12):
            m['button'] = b
        st = 'press'

    if st == 'press':
        if m['button'] is None:
            m['note'] = 'button unknown'
            m['stage'] = 'done'
            return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 5}}}
        m['stage'] = 'done'
        b = m['button']
        return {'memory': m, 'act': {'tool': 'act_press', 'args': {'x': b[0], 'y': b[1]}}}

    # done: press again once if the episode is still running, then idle
    if m['note'] != 'pressed twice' and m['button'] is not None:
        m['note'] = 'pressed twice'
        if isinstance(last, str) and last.startswith('act_press'):
            i = last.find('"button": [')
            if i >= 0:
                try:
                    v = [float(t) for t in last[i + 11:last.find(']', i)].split(',')]
                    if len(v) == 2:
                        m['button'] = v
                except ValueError:
                    pass
        b = m['button']
        return {'memory': m, 'act': {'tool': 'act_press', 'args': {'x': b[0], 'y': b[1]}}}
    return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
