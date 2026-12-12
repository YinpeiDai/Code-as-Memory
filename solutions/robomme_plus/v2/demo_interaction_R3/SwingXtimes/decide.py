"""Top-level decision logic for SwingXtimes (RoboMME-Plus: either swing order, dodging targets, lighting)."""

HOVER_Z = 0.15
CARRY_Z = 0.08


def _holding(frame):
    f = float(np.sum(np.asarray(frame.fingers, dtype=float)))
    return 0.010 < f < 0.065


def _scan_front(frame, color):
    w, ok = _world_points(frame.front_depth, frame.front_K, frame.front_extrinsic)
    rgb = frame.front_rgb
    cube = _find_cube(w, ok, rgb, color)
    fx = _find_fixtures(w, ok, rgb)
    return cube, fx


def _scan_wrist(frame, color, near):
    w, ok = _world_points(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic)
    region = None if near is None else (near[0], near[1], 0.07)
    return _find_cube(w, ok, frame.wrist_rgb, color, region)


def _grip_yaw(yaw):
    return float((yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def _num_list(text, key):
    """[floats] following '"key": [' in a JSON text, or None."""
    i = text.find('"' + key + '": [')
    if i < 0:
        return None
    j = text.find(']', i)
    if j < 0:
        return None
    vals = []
    for tok in text[text.find('[', i) + 1:j].split(','):
        tok = tok.strip()
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            return None
    return vals


def _parse_last(last):
    """Parse the previous act_visit result string ('act_visit -> {json}') into done/reason/target/other."""
    if not isinstance(last, str) or not last.startswith('act_visit'):
        return None
    tgt = _num_list(last, 'target')
    oth = _num_list(last, 'other')
    if tgt is None or oth is None or len(tgt) != 2 or len(oth) != 2:
        return None
    reason = None
    k = last.find('"reason": "')
    if k >= 0:
        reason = last[k + 11:last.find('"', k + 11)]
    return {'done': '"done": true' in last, 'reason': reason, 'target': tgt, 'other': oth}


FIELDS = ('stage', 'color', 'count', 'first', 'cube', 'pick', 'cube_yaw', 'target_r', 'target_l', 'button', 'legs',
          'tries', 'home', 'note')


def _side_of_leg(first, legs):
    second = 'left' if first == 'right' else 'right'
    return first if legs % 2 == 0 else second


def perceive_decide(obs, goal, memory, last):
    """SwingXtimes policy: parse cube colour, swing order (side named first) and repetition count from the goal;
    locate the cube, the two flat target discs and the button with front RGB-D; refine the cube with the wrist
    camera and grasp it yaw-aligned; then make 2*count closed-loop target visits alternating first/second side
    (each visit chases the target if it dodges and ends when it lights red); put the cube back down at its pickup
    spot; press the button."""
    m = dict(memory)
    for k in FIELDS:
        if k not in m:
            m[k] = None
    f = obs.current
    if m['color'] is None or m['count'] is None:
        g = _parse_goal(goal)
        m['color'], m['count'] = g['color'], g['count']
        m['first'] = _parse_order(goal)
    if m['first'] is None:
        m['first'] = _parse_order(goal)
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

    # results of the previous visit update the target estimates and the leg counter
    if m['stage'] == 'swing':
        res = _parse_last(last)
        if res is not None:
            side = _side_of_leg(m['first'], m['legs'])
            tk, ok_ = ('target_r', 'target_l') if side == 'right' else ('target_l', 'target_r')
            m[tk] = res['target']
            m[ok_] = res['other']
            if res['done']:
                m['legs'] += 1
                m['note'] = 'leg %d %s by %s' % (m['legs'], side, res.get('reason'))
            else:
                m['tries'] += 1
                m['note'] = 'leg %d %s not confirmed (%s)' % (m['legs'] + 1, side, res.get('reason'))

    st = m['stage']
    if st == 'scan':
        cube, fx = _scan_front(f, m['color'])
        if fx['button'] is not None and m['button'] is None:
            m['button'] = fx['button']
        if m['target_r'] is None or m['target_l'] is None:
            tr, tl = _initial_targets(f, m['button'])
            if tr is not None:
                m['target_r'], m['target_l'] = tr, tl
        if cube is None:
            m['tries'] += 1
            m['note'] = 'cube not seen in front view'
            if m['tries'] > 6:
                m['stage'] = 'press'
            h = m['home']
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': h[2], 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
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
        if m['pick'] is None:
            m['pick'] = list(m['cube'])
        m['stage'] = 'grasped'
        return {'memory': m, 'act': {'tool': 'act_grasp', 'args': {
            'x': m['cube'][0], 'y': m['cube'][1], 'yaw': m['cube_yaw']}}}

    if st in ('grasped', 'swing'):
        if not _holding(f):
            m['tries'] += 1
            m['note'] = 'not holding cube'
            if m['tries'] > 8:
                m['stage'] = 'press'
                return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                    'x': f.tcp[0], 'y': f.tcp[1], 'z': HOVER_Z, 'yaw': 0.0, 'gripper': 1.0}}}
            m['stage'] = 'scan'
            h = m['home']
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': h[2], 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
        if m['target_r'] is None or m['target_l'] is None:
            tr, tl = _initial_targets(f, m['button'])
            if tr is None:
                m['note'] = 'targets unknown'
                m['stage'] = 'putdown'
                return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 1}}}
            m['target_r'], m['target_l'] = tr, tl
        m['stage'] = 'swing'
        if m['legs'] < 2 * m['count'] and m['tries'] < 14:
            side = _side_of_leg(m['first'], m['legs'])
            t, o = (m['target_r'], m['target_l']) if side == 'right' else (m['target_l'], m['target_r'])
            b = m['button'] if m['button'] is not None else [None, None]
            return {'memory': m, 'act': {'tool': 'act_visit', 'args': {
                'tx': t[0], 'ty': t[1], 'ox': o[0], 'oy': o[1], 'bx': b[0], 'by': b[1], 'z': CARRY_Z,
                'yaw': m['cube_yaw']}}}
        m['stage'] = 'putdown'
        st = 'putdown'

    if st == 'putdown':
        m['stage'] = 'press'
        if _holding(f):
            p = m['pick'] if m['pick'] is not None else [f.tcp[0], f.tcp[1]]
            last_side = _side_of_leg(m['first'], max(0, m['legs'] - 1))
            o = m['target_l'] if last_side == 'right' else m['target_r']
            o = o if o is not None else [None, None]
            return {'memory': m, 'act': {'tool': 'act_putdown', 'args': {
                'x': p[0], 'y': p[1], 'ox': o[0], 'oy': o[1], 'yaw': m['cube_yaw']}}}
        st = 'press'

    if st == 'press':
        if m['button'] is None:
            cube, fx = _scan_front(f, m['color'])
            m['button'] = fx['button']
        if m['button'] is None:
            m['note'] = 'button unknown'
            return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 5}}}
        m['stage'] = 'done'
        b = m['button']
        return {'memory': m, 'act': {'tool': 'act_press', 'args': {'x': b[0], 'y': b[1]}}}

    # done: press again (slightly deeper) if the episode is still running, then idle
    if m['note'] != 'pressed twice' and m['button'] is not None:
        m['note'] = 'pressed twice'
        b = m['button']
        return {'memory': m, 'act': {'tool': 'act_press', 'args': {'x': b[0], 'y': b[1], 'press_z': 0.0}}}
    return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
