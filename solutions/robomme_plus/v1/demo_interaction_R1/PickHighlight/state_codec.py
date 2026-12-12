"""Compact text encoding of the tracker state so it can travel through act results and memory."""


def _enc_state(st):
    def f(v, d=5):
        return ('%.' + str(d) + 'f') % float(v)
    head = [str(int(st['last_key'])), str(int(st['hl_frames'])), str(int(st['hl_gone'])),
            '1' if st['hl_done'] else '0', str(int(st['frames'])), str(int(st['quiet'])), str(int(st['step']))]
    b = st['button']
    bs = '' if b is None else f(b[0]) + ',' + f(b[1])
    sw = ','.join(str(int(s)) for s in st['swaps'])
    tr = ';'.join(','.join([f(t[0]), f(t[1]), f(t[2]), f(t[3]), f(t[4], 1), str(int(t[5])), str(int(t[6])),
                            str(int(min(t[7], 9999))), f(t[8], 1)]) for t in st['tracks'])
    return 'v1|' + '|'.join(head) + '|' + bs + '|' + sw + '|' + tr


def _dec_state(s):
    """Inverse of _enc_state; returns None for anything unparsable."""
    if not isinstance(s, str) or not s.startswith('v1|'):
        return None
    parts = s.split('|')
    if len(parts) != 11:
        return None
    try:
        st = _new_state()
        st['last_key'] = int(parts[1])
        st['hl_frames'] = int(parts[2])
        st['hl_gone'] = int(parts[3])
        st['hl_done'] = parts[4] == '1'
        st['frames'] = int(parts[5])
        st['quiet'] = int(parts[6])
        st['step'] = int(parts[7])
        if parts[8]:
            b = parts[8].split(',')
            st['button'] = [float(b[0]), float(b[1])]
        st['swaps'] = [int(v) for v in parts[9].split(',')] if parts[9] else []
        tracks = []
        if parts[10]:
            for item in parts[10].split(';'):
                v = item.split(',')
                tracks.append([float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]),
                               int(v[5]), int(v[6]), int(v[7]), float(v[8])])
        st['tracks'] = tracks
        return st
    except (ValueError, IndexError):
        return None


def _state_from_last(last):
    """Find the encoded tracker state inside the previous act result text."""
    if isinstance(last, dict):
        return _dec_state(last.get('state'))
    if not isinstance(last, str):
        return None
    k = last.find('"state": "')
    if k < 0:
        return None
    rest = last[k + len('"state": "'):]
    e = rest.find('"')
    if e < 0:
        return None
    return _dec_state(rest[:e])


def _field_from_last(last, key):
    """Read a scalar (bool/number/string) field from the previous act result text."""
    if isinstance(last, dict):
        return last.get(key)
    if not isinstance(last, str):
        return None
    tag = '"' + key + '": '
    k = last.find(tag)
    if k < 0:
        return None
    rest = last[k + len(tag):]
    if rest.startswith('true'):
        return True
    if rest.startswith('false'):
        return False
    if rest.startswith('null'):
        return None
    if rest.startswith('"'):
        e = rest.find('"', 1)
        return rest[1:e] if e > 0 else None
    num = ''
    for ch in rest:
        if ch in '0123456789.-eE+':
            num += ch
        else:
            break
    try:
        return float(num)
    except ValueError:
        return None
