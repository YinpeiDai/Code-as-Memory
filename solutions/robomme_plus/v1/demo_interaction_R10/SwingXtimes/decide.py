"""Top-level decision logic for SwingXtimes (RoboMME-Plus: targets may jump away when approached)."""

HOVER_Z = 0.15
CARRY_Z = 0.075
FIELDS = ('stage', 'color', 'count', 'first', 'cube', 'cube_yaw', 'cube_home', 'target_r', 'target_l', 'button',
          'legs', 'pending', 'tries', 'home', 'note', 'log')


def _last_text(last):
    if last is None:
        return ''
    if isinstance(last, str):
        return last.replace("'", '"').replace('True', 'true')
    return str(last).replace("'", '"').replace('True', 'true')


def _holding(frame):
    f = float(np.sum(np.asarray(frame.fingers, dtype=float)))
    return 0.012 < f < 0.07


def _grip_yaw(yaw):
    return float((yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def _side_of_leg(m, k):
    other = 'left' if m['first'] == 'right' else 'right'
    return m['first'] if k % 2 == 0 else other


def _update_targets(m, ts):
    """Assign detected disks to the right(-y)/left(+y) targets: with two disks by y order, else nearest."""
    if not ts:
        return
    if len(ts) >= 2:
        ts = sorted(ts, key=lambda p: p[1])
        m['target_r'], m['target_l'] = [float(v) for v in ts[0]], [float(v) for v in ts[-1]]
        return
    if m['target_r'] is None or m['target_l'] is None:
        return
    p = ts[0]
    dr = math.hypot(p[0] - m['target_r'][0], p[1] - m['target_r'][1])
    dl = math.hypot(p[0] - m['target_l'][0], p[1] - m['target_l'][1])
    key = 'target_r' if dr < dl else 'target_l'
    m[key] = [float(p[0]), float(p[1])]


def _result_target(res):
    """Final target estimate reported by act_visit, or None."""
    i = res.find('"target": [')
    if i < 0:
        return None
    j = res.find(']', i)
    try:
        v = [float(t) for t in res[i + 11:j].split(',')]
    except ValueError:
        return None
    return v if len(v) == 2 else None


def _put_down_spot(m, f):
    """Original pick spot unless a target disk (or the button) is now near it; then the first clear candidate."""
    home = m['cube_home'] if m['cube_home'] is not None else [float(f.tcp[0]), float(f.tcp[1])]
    cands = [home, [home[0] + 0.1, home[1]], [home[0] - 0.08, home[1]], [-0.25, 0.0], [0.0, 0.0], [-0.1, 0.0]]
    obst = [t for t in (m['target_r'], m['target_l']) if t is not None]
    for c in cands:
        ok = all(math.hypot(c[0] - t[0], c[1] - t[1]) > 0.11 for t in obst)
        if m['button'] is not None and math.hypot(c[0] - m['button'][0], c[1] - m['button'][1]) < 0.08:
            ok = False
        if ok:
            return c
    return home


def _log(m, s):
    m['log'] = ((m['log'] or '') + s + ';')[-600:]


def perceive_decide(obs, goal, memory, last):
    """SwingXtimes policy: parse cube colour, swing count and first side from the goal; locate cube, the two
    flat targets and the button with wrist/front RGB-D at the home pose; grasp the cube (wrist-refined); visit
    the targets alternately (first side first) 2*count times with closed-loop tracking of the moving targets,
    put the cube back where it was picked, then press the button."""
    m = dict(memory)
    for k in FIELDS:
        if k not in m:
            m[k] = None
    f = obs.current
    if m['color'] is None or m['count'] is None or m['first'] is None:
        g = _parse_goal(goal)
        m['color'], m['count'], m['first'] = g['color'], g['count'], g['first']
    if m['legs'] is None:
        m['legs'] = 0
    if m['tries'] is None:
        m['tries'] = 0
    if m['pending'] is None:
        m['pending'] = False
    if m['home'] is None:
        m['home'] = [float(v) for v in np.asarray(f.tcp)[:3]]
    if m['stage'] is None:
        m['stage'] = 'scan'
    if getattr(f, 'phase', 'exec') == 'demo':
        return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 1}}}

    st = m['stage']
    if st == 'scan':
        sc = _scan_scene(f, m['color'])
        _update_targets(m, sc['targets'])
        if sc['button'] is not None and m['button'] is None:
            m['button'] = sc['button']
        cube = sc['cube']
        if cube is None:
            m['tries'] += 1
            m['note'] = 'cube not seen'
            if m['tries'] > 4:
                m['stage'] = 'press'
            h = m['home']
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': h[2], 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
        m['cube'] = cube['xy']
        if m['cube_home'] is None:
            m['cube_home'] = cube['xy']
        m['cube_yaw'] = _grip_yaw(cube['yaw'])
        m['stage'] = 'refine'
        m['note'] = 'cube via ' + cube['cam']
        return {'memory': m, 'act': {'tool': 'act_move', 'args': {
            'x': m['cube'][0], 'y': m['cube'][1], 'z': HOVER_Z, 'yaw': m['cube_yaw'], 'gripper': 1.0,
            'lift_first': True}}}

    if st == 'refine':
        c = _find_cube(f, m['color'], (m['cube'][0], m['cube'][1], 0.07), ('wrist',))
        if c is not None and c['n'] >= 30:
            m['cube'] = c['xy']
            m['cube_yaw'] = _grip_yaw(c['yaw'])
            m['note'] = 'wrist refined n=%d' % c['n']
        m['stage'] = 'grasped'
        return {'memory': m, 'act': {'tool': 'act_grasp', 'args': {
            'x': m['cube'][0], 'y': m['cube'][1], 'yaw': m['cube_yaw']}}}

    if st in ('grasped', 'swing'):
        if m['pending']:
            m['pending'] = False
            res = _last_text(last)
            tgt = _result_target(res)
            if tgt is not None:
                prev_side = _side_of_leg(m, m['legs'])
                m['target_r' if prev_side == 'right' else 'target_l'] = tgt
            if '"activated": true' in res or '"reason": "near"' in res:
                m['legs'] += 1
                _log(m, 'L%d%s' % (m['legs'], 'r' if '"activated": true' in res else 'n'))
            else:
                _log(m, 'miss%d' % (m['legs'] + 1))
        if not _holding(f):
            m['tries'] += 1
            m['note'] = 'not holding cube'
            _log(m, 'drop@leg%d' % m['legs'])
            if m['tries'] > 5:
                m['stage'] = 'press'
                return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                    'x': f.tcp[0], 'y': f.tcp[1], 'z': HOVER_Z, 'yaw': 0.0, 'gripper': 1.0}}}
            m['stage'] = 'scan'
            h = m['home']
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': h[2], 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
        if m['target_r'] is None or m['target_l'] is None:
            m['stage'] = 'press'
            m['note'] = 'targets unknown'
            return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 1}}}
        m['stage'] = 'swing'
        if m['legs'] < 2 * m['count']:
            side = _side_of_leg(m, m['legs'])
            key = 'target_r' if side == 'right' else 'target_l'
            # fresh look at the disks before each leg (targets may have moved)
            ts = []
            for cam in ('front',):
                ts = [d['xy'] for d in _disk_blobs(f, cam) if d['n'] >= 60]
            _update_targets(m, ts)
            t = m[key]
            o = m['target_l' if key == 'target_r' else 'target_r']
            m['pending'] = True
            m['note'] = 'leg %d -> %s' % (m['legs'] + 1, side)
            return {'memory': m, 'act': {'tool': 'act_visit', 'args': {
                'x': t[0], 'y': t[1], 'ox': o[0], 'oy': o[1], 'z': CARRY_Z, 'yaw': m['cube_yaw']}}}
        m['stage'] = 'press'
        _update_targets(m, [dd['xy'] for dd in _disk_blobs(f, 'front') if dd['n'] >= 60])
        t = _put_down_spot(m, f)
        return {'memory': m, 'act': {'tool': 'act_place', 'args': {'x': t[0], 'y': t[1], 'yaw': m['cube_yaw']}}}

    if st == 'press':
        if m['button'] is None:
            b = _button(f, 'front')
            if b is None:
                m['note'] = 'button unknown'
                m['stage'] = 'done'
                return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 5}}}
            m['button'] = b
        m['stage'] = 'done'
        b = m['button']
        return {'memory': m, 'act': {'tool': 'act_press', 'args': {'x': b[0], 'y': b[1]}}}

    # done: press again (lower) if the episode is still running, then idle
    if m['note'] != 'pressed twice' and m['button'] is not None:
        m['note'] = 'pressed twice'
        b = m['button']
        return {'memory': m, 'act': {'tool': 'act_press', 'args': {'x': b[0], 'y': b[1], 'press_z': 0.0}}}
    return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
