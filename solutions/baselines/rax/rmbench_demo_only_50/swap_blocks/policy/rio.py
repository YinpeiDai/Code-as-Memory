"""Defensive parsing of MCP replies (format never observed live)."""
import json
import numpy as np

LEFT_HOME = np.array([-0.298, -0.314, 0.942])
RIGHT_HOME = np.array([0.306, -0.313, 0.941])


def meta_of(reply):
    """First JSON text block of an MCP result (or merged dict of all JSON text blocks)."""
    out = {}
    if isinstance(reply, dict):
        if 'structuredContent' in reply and isinstance(reply['structuredContent'], dict):
            out.update(reply['structuredContent'])
        for b in reply.get('content', []) or []:
            if isinstance(b, dict) and b.get('type') == 'text':
                try:
                    v = json.loads(b.get('text', ''))
                except Exception:
                    continue
                if isinstance(v, dict):
                    for k, val in v.items():
                        out.setdefault(k, val)
                elif isinstance(v, list):
                    out.setdefault('_list', v)
    return out


def images_of(reply):
    ims = []
    if isinstance(reply, dict):
        for b in reply.get('content', []) or []:
            if isinstance(b, dict) and b.get('type') == 'image' and b.get('data'):
                ims.append(b)
    return ims


def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) <= 64:
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def find_key(meta, names, typ=None):
    """Value of the first key (any depth) whose lower-case name is in names."""
    names = [n.lower() for n in names]
    for path, v in walk(meta):
        if path and path[-1].lower() in names and (typ is None or isinstance(v, typ)):
            return v
    return None


def find_bool(meta, names):
    v = find_key(meta, names)
    if isinstance(v, bool):
        return v
    return None


def _score_layout(vec, lp, rp):
    v = np.asarray(vec, float)
    return float(np.linalg.norm(v[lp] - LEFT_HOME) + np.linalg.norm(v[rp] - RIGHT_HOME))


LAYOUTS = {
    # name: (lpos, lrot, lgrip, rpos, rrot, rgrip)
    'per_arm': ([0, 1, 2], [3, 4, 5], 6, [7, 8, 9], [10, 11, 12], 13),
    'pose_then_grip': ([0, 1, 2], [3, 4, 5], 12, [6, 7, 8], [9, 10, 11], 13),
    'pos_rot_grip': ([0, 1, 2], [6, 7, 8], 12, [3, 4, 5], [9, 10, 11], 13),
}


class StateParser:
    def __init__(self, log):
        self.log = log
        self.layout = None
        self.path = None

    def _vec_candidates(self, meta):
        cands = []
        for path, v in walk(meta):
            if isinstance(v, list) and len(v) == 14 and all(_is_num(x) for x in v):
                pri = 0
                low = '/'.join(path).lower()
                if 'state' in low or 'proprio' in low:
                    pri -= 2
                if 'action' in low:
                    pri += 3
                cands.append((pri, path, v))
        cands.sort(key=lambda c: c[0])
        return cands

    def _dict_state(self, meta):
        """Fallback: dicts like {'left': {'position':[..], 'axis_angle':[..], 'gripper': g}, ...}."""
        res = {}
        for path, v in walk(meta):
            if not isinstance(v, dict) or not path:
                continue
            name = path[-1].lower()
            arm = 'left' if 'left' in name else ('right' if 'right' in name else None)
            if arm is None or arm in res:
                continue
            pos = rot = grip = None
            for k, val in v.items():
                kl = k.lower()
                if isinstance(val, list) and len(val) == 3 and all(_is_num(x) for x in val):
                    if pos is None and ('pos' in kl or 'xyz' in kl or 'trans' in kl):
                        pos = val
                    elif rot is None and ('rot' in kl or 'axis' in kl or 'ori' in kl):
                        rot = val
                if _is_num(val) and grip is None and ('grip' in kl or 'open' in kl):
                    grip = float(val)
            if pos is not None and rot is not None:
                res[arm] = (np.array(pos, float), np.array(rot, float), 1.0 if grip is None else grip)
        if 'left' in res and 'right' in res:
            return res
        return None

    def parse(self, meta):
        cands = self._vec_candidates(meta)
        for pri, path, v in cands:
            if self.layout is None:
                best = min(LAYOUTS, key=lambda n: _score_layout(v, LAYOUTS[n][0], LAYOUTS[n][3]))
                score = _score_layout(v, LAYOUTS[best][0], LAYOUTS[best][3])
                if score > 0.3:
                    best = 'per_arm'
                self.layout = best
                self.path = path
                self.log(f'state layout={best} score={score:.3f} path={"/".join(path)} vec={np.round(v, 3).tolist()}')
            lp, lr, lg, rp, rr, rg = LAYOUTS[self.layout]
            v = np.asarray(v, float)
            return {'left': (v[lp], v[lr], float(v[lg])), 'right': (v[rp], v[rr], float(v[rg]))}
        d = self._dict_state(meta)
        if d is not None:
            if self.layout is None:
                self.layout = 'dict'
                self.log('state layout=dict')
            return d
        return None
