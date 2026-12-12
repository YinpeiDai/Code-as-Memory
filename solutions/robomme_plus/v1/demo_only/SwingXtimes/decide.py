"""Top-level decision logic for SwingXtimes (RoboMME-Plus)."""

HOVER_Z = 0.15
CARRY_Z = 0.08


def _grip_yaw(yaw):
    return float((yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def _holding(frame):
    f = float(np.sum(np.asarray(frame.fingers, dtype=float)))
    return 0.010 < f < 0.07


def _last_value(last, key):
    """Read a scalar or flat list value for `key` from the JSON text of the previous act result."""
    if not isinstance(last, str):
        return None
    tag = '"' + key + '": '
    i = last.find(tag)
    if i < 0:
        return None
    s = last[i + len(tag):]
    if s.startswith('['):
        j = s.find(']')
        if j < 0:
            return None
        vals = []
        for tok in s[1:j].split(','):
            tok = tok.strip()
            if not tok:
                continue
            try:
                vals.append(float(tok))
            except ValueError:
                return None
        return vals
    end = len(s)
    for ch in (',', '}'):
        j = s.find(ch)
        if 0 <= j < end:
            end = j
    tok = s[:end].strip()
    if tok == 'true':
        return True
    if tok == 'false':
        return False
    try:
        return float(tok)
    except ValueError:
        return tok.strip('"')


def _put_spot(m, frame):
    """Free spot for putting the cube down: the original pick location unless a (moved) target or the button
    is now within 0.1 m of it; then the first nearby alternative clear of them."""
    base = m['pick'] if m['pick'] is not None else [float(frame.tcp[0]), float(frame.tcp[1])]
    avoid = [p for p in (m['target_l'], m['target_r'], m['button']) if p is not None]
    cands = [base]
    for dx, dy in ((0.08, 0.0), (-0.08, 0.0), (0.0, 0.08), (0.0, -0.08), (0.08, 0.08), (0.08, -0.08),
                   (-0.08, 0.08), (-0.08, -0.08), (0.16, 0.0), (0.0, 0.16), (0.0, -0.16)):
        cands.append([base[0] + dx, base[1] + dy])
    for c in cands:
        if not (-0.35 < c[0] < 0.15 and abs(c[1]) < 0.35):
            continue
        if all(math.hypot(c[0] - a[0], c[1] - a[1]) > 0.1 for a in avoid):
            return [float(c[0]), float(c[1])]
    return [float(base[0]), float(base[1])]


def _scan_scene(frame, m):
    """Front RGB-D scan: cube (goal colour), button, the two targets. Writes into memory dict m."""
    w, ok = _front_world(frame)
    rgb = frame.front_rgb
    cube = _find_cube(w, ok, rgb, m['color'])
    if m['button'] is None:
        m['button'] = _find_button(w, ok, rgb)
    if m['target_l'] is None or m['target_r'] is None:
        ts = _find_targets(w, ok, rgb, m['button'])
        ts = sorted(ts[:2], key=lambda d: d['xy'][1])
        if len(ts) == 2:
            m['target_r'], m['target_l'] = ts[0]['xy'], ts[1]['xy']
    return cube


def _retrack(frame, m):
    """Refresh both target positions from the latest frame (nearest-pixel tracking)."""
    if m['target_l'] is None or m['target_r'] is None:
        return
    w, ok = _front_world(frame)
    cs = [m['target_r'], m['target_l']]
    res = _track_targets(w, ok, frame.front_rgb, cs, m['button'])
    res = _reacquire(w, ok, frame.front_rgb, cs, res, m['button'])
    m['target_r'], m['target_l'] = res[0]['xy'], res[1]['xy']


def perceive_decide(obs, goal, memory, last):
    """SwingXtimes policy: parse colour, swing count N and first side from the goal; locate cube, two targets
    and button with front RGB-D; grasp the cube (wrist refinement); then 2N legs alternating first/second
    target, each chasing the (possibly moving) target until it turns red; put the cube back at its pick
    location; press the button."""
    keys = ('stage', 'color', 'count', 'first', 'visits', 'cube', 'cube_yaw', 'pick', 'target_l', 'target_r',
            'button', 'tries', 'fails', 'home', 'note')
    m = {}
    for k in keys:
        m[k] = memory.get(k) if isinstance(memory, dict) else None
    f = obs.current
    if m['color'] is None or m['count'] is None or m['first'] is None:
        g = _parse_goal(goal)
        m['color'], m['count'], m['first'] = g['color'], g['count'], g['first']
    if m['visits'] is None:
        m['visits'] = 0
    if m['tries'] is None:
        m['tries'] = 0
    if m['fails'] is None:
        m['fails'] = 0
    if m['home'] is None:
        m['home'] = [float(v) for v in np.asarray(f.tcp)[:3]]
    if m['stage'] is None:
        m['stage'] = 'scan'
    if getattr(f, 'phase', 'exec') == 'demo':
        m['note'] = 'waiting for execution phase'
        return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 1}}}

    st = m['stage']
    if st == 'scan':
        cube = _scan_scene(f, m)
        if cube is None:
            m['tries'] += 1
            m['note'] = 'cube not seen in front view'
            if m['tries'] > 3:
                m['stage'] = 'press'
            h = m['home']
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': max(h[2], 0.3), 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
        if (m['target_l'] is None or m['target_r'] is None) and m['tries'] < 2:
            m['tries'] += 1
            m['note'] = 'targets not both seen; rescanning'
            return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 5}}}
        m['cube'] = cube['xy']
        m['cube_yaw'] = _grip_yaw(cube['yaw'])
        if m['pick'] is None:
            m['pick'] = cube['xy']
        m['stage'] = 'picked'
        m['note'] = 'pick from front estimate'
        return {'memory': m, 'act': {'tool': 'act_pick', 'args': {
            'x': m['cube'][0], 'y': m['cube'][1], 'yaw': m['cube_yaw'], 'color': m['color']}}}

    if st == 'picked':
        xy = _last_value(last, 'xy')
        yw = _last_value(last, 'yaw')
        if isinstance(xy, list) and len(xy) == 2:
            m['cube'] = xy
            if m['visits'] == 0:
                m['pick'] = xy
        if isinstance(yw, float):
            m['cube_yaw'] = yw
        if not _holding(f):
            m['tries'] += 1
            m['note'] = 'grasp failed'
            m['stage'] = 'scan' if m['tries'] <= 4 else 'press'
            h = m['home']
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': max(h[2], 0.3), 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
        m['stage'] = 'swing'
        st = 'swing'

    if st == 'swing':
        if isinstance(last, str) and last.startswith('act_visit'):
            side_prev = m['first'] if m['visits'] % 2 == 0 else ('left' if m['first'] == 'right' else 'right')
            tv = _last_value(last, 'target')
            ov = _last_value(last, 'other')
            if isinstance(tv, list) and len(tv) == 2 and isinstance(ov, list) and len(ov) == 2:
                if side_prev == 'left':
                    m['target_l'], m['target_r'] = tv, ov
                else:
                    m['target_r'], m['target_l'] = tv, ov
            if _last_value(last, 'visited') is True or _last_value(last, 'assumed') is True:
                m['visits'] += 1
                m['fails'] = 0
                m['note'] = 'visit %d confirmed' % m['visits']
            else:
                m['fails'] += 1
                m['note'] = 'visit not confirmed'
        if m['target_l'] is None or m['target_r'] is None:
            w, ok = _front_world(f)
            ts = sorted(_find_targets(w, ok, f.front_rgb, m['button'])[:2], key=lambda d: d['xy'][1])
            if len(ts) == 2:
                m['target_r'], m['target_l'] = ts[0]['xy'], ts[1]['xy']
        _retrack(f, m)
        if not _holding(f):
            m['tries'] += 1
            m['note'] = 'cube lost during swing'
            if m['tries'] > 5:
                m['stage'] = 'press'
                return {'memory': m, 'act': {'tool': 'act_release', 'args': {}}}
            m['stage'] = 'scan'
            h = m['home']
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': max(h[2], 0.3), 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
        if m['target_l'] is None or m['target_r'] is None or m['visits'] >= 2 * m['count'] or m['fails'] > 4:
            m['stage'] = 'put'
            st = 'put'
        else:
            second = 'left' if m['first'] == 'right' else 'right'
            side = m['first'] if m['visits'] % 2 == 0 else second
            t = m['target_l'] if side == 'left' else m['target_r']
            o = m['target_r'] if side == 'left' else m['target_l']
            b = m['button'] if m['button'] is not None else [None, None]
            yaw = m['cube_yaw'] if m['cube_yaw'] is not None else 0.0
            return {'memory': m, 'act': {'tool': 'act_visit', 'args': {
                'tx': t[0], 'ty': t[1], 'ox': o[0], 'oy': o[1], 'z': CARRY_Z, 'yaw': yaw,
                'bx': b[0], 'by': b[1]}}}

    if st == 'put':
        m['stage'] = 'press'
        if _holding(f):
            p = _put_spot(m, f)
            yaw = m['cube_yaw'] if m['cube_yaw'] is not None else 0.0
            m['note'] = 'putting cube down at pick location'
            av = [list(v) for v in (m['target_l'], m['target_r']) if v is not None]
            return {'memory': m, 'act': {'tool': 'act_place', 'args': {'x': p[0], 'y': p[1], 'yaw': yaw,
                                                                       'avoid': av}}}
        st = 'press'

    if st == 'press':
        if m['button'] is None:
            w, ok = _front_world(f)
            m['button'] = _find_button(w, ok, f.front_rgb)
        if m['button'] is None:
            m['tries'] += 1
            m['note'] = 'button unknown'
            h = m['home']
            if m['tries'] > 8:
                m['stage'] = 'done'
            return {'memory': m, 'act': {'tool': 'act_move', 'args': {
                'x': h[0], 'y': h[1], 'z': max(h[2], 0.3), 'yaw': 0.0, 'gripper': 1.0, 'lift_first': True}}}
        m['stage'] = 'done'
        m['note'] = 'pressing button'
        b = m['button']
        return {'memory': m, 'act': {'tool': 'act_press', 'args': {'x': b[0], 'y': b[1]}}}

    # done: if the episode is still running, re-detect the button and press again, then idle
    if m['note'] != 'pressed again' and m['button'] is not None:
        w, ok = _front_world(f)
        b2 = _find_button(w, ok, f.front_rgb)
        if b2 is not None and math.hypot(b2[0] - m['button'][0], b2[1] - m['button'][1]) < 0.05:
            m['button'] = b2
        m['note'] = 'pressed again'
        b = m['button']
        return {'memory': m, 'act': {'tool': 'act_press', 'args': {'x': b[0], 'y': b[1], 'press_z': 0.0}}}
    return {'memory': m, 'act': {'tool': 'act_wait', 'args': {'steps': 20}}}
