"""Phase table reverse-engineered from the 50 expert demonstrations.

The expert is a fixed-schedule P-controller:
  pos action = clip(6 * (target - pos), -1, 1)       (per axis)
  rot action = clip(2 * rotvec(R_t R_c^T), -0.5, 0.5)  (per axis, world frame)
  'zero' phases send zero motion with the gripper command.
Targets are functions of perceived object anchors:
  S  sauce grasp point, C  pour point (above cookies), H  microwave handle grasp,
  K  cookie grasp point (re-perceived before the grasp), FX final insertion x.
"""
from geom import clip, rot_error, ROTS, quat_from_rotvec, quat_mul, rotvec_from_quat

POS_GAIN = 6.0
ROT_GAIN = 2.0
ROT_CLIP = 0.5

Z_S_GRASP = 0.4682
Z_POUR = 0.6834
Z_K_ABOVE = 0.6332
Z_K_GRASP = 0.4034
Z_K_LIFT = 0.7334
Z_H = 0.5819
PLACE_ABOVE = (0.0, -0.2, 0.6)
PLACE = (0.0, -0.2, 0.5)
RETREAT = (-0.05, -0.1, 0.7)


def _add(p, d):
    return (p[0] + d[0], p[1] + d[1], p[2] + d[2])


# Each phase: (name, n_steps, kind, pos_fn(A, start_pos) or None, rot, grip)
PHASES = [
    ('s_pre',     60, 'move', lambda A, s: (A['S'][0], A['S'][1] + 0.01, Z_S_GRASP + 0.2), 'DOWN', -1),
    ('s_desc',   100, 'move', lambda A, s: (A['S'][0], A['S'][1], Z_S_GRASP), 'DOWN', -1),
    ('s_close',   30, 'zero', None, None, 1),
    ('s_lift',    50, 'move', lambda A, s: (A['S'][0], A['S'][1] + 0.01, Z_S_GRASP + 0.35), 'DOWN', 1),
    ('to_pour',   30, 'move', lambda A, s: (A['C'][0], A['C'][1], Z_POUR), 'DOWN', 1),
    ('tilt1',     30, 'move', lambda A, s: (A['C'][0], A['C'][1], Z_POUR), 'POUR', 1),
    ('hold1',     30, 'zero', None, None, 1),
    ('untilt1',   60, 'move', lambda A, s: (A['C'][0], A['C'][1], Z_POUR), 'DOWN', 1),
    ('tilt2',     30, 'move', lambda A, s: (A['C'][0], A['C'][1], Z_POUR), 'POUR', 1),
    ('hold2',     30, 'zero', None, None, 1),
    ('untilt2',   30, 'move', lambda A, s: (A['C'][0], A['C'][1], Z_POUR), 'DOWN', 1),
    ('place_abv', 30, 'move', lambda A, s: PLACE_ABOVE, 'DOWN', 1),
    ('place',     30, 'move', lambda A, s: PLACE, 'DOWN', 1),
    ('s_open',    20, 'zero', None, None, -1),
    ('retreat',   50, 'move', lambda A, s: RETREAT, 'DOWN', -1),
    ('h_pre',     30, 'move', lambda A, s: (A['H'][0], A['H'][1] - 0.15, Z_H), 'DOOR', -1),
    ('h_reach',   30, 'move', lambda A, s: (A['H'][0], A['H'][1], Z_H), 'DOOR', -1),
    ('h_close',   20, 'zero', None, None, 1),
    ('h_pull',    40, 'move', lambda A, s: (A['H'][0] - 0.5, A['H'][1] - 0.2, Z_H), 'DOOR', 1),
    ('h_open',    10, 'zero', None, None, -1),
    ('h_away',    30, 'move', lambda A, s: (A['H'][0] - 0.5, A['H'][1] - 0.3, Z_H), 'DOOR', -1),
    ('reorient',  30, 'move', lambda A, s: s, 'DOWN', -1),
    ('k_above',   60, 'move', lambda A, s: (A['K'][0], A['K'][1], Z_K_ABOVE), 'DOWN', -1),
    ('k_desc',    80, 'move', lambda A, s: (A['K'][0], A['K'][1], Z_K_GRASP), 'DOWN', -1),
    ('k_close',   30, 'zero', None, None, 1),
    ('k_lift',    50, 'move', lambda A, s: (A['K'][0], A['K'][1], Z_K_LIFT), 'DOWN', 1),
    ('k_carry',   40, 'move', lambda A, s: (A['K'][0] - 0.1504, A['K'][1] + 0.2, Z_K_LIFT - 0.0059), 'DOWN', 1),
    ('k_rot',     30, 'move', lambda A, s: s, 'DOOR', 1),
    ('insert',   120, 'move', lambda A, s: (A['FX'], A['H'][1] + 0.0302, Z_H), 'DOOR', 1),
]
PHASE_START = {}
_t = 0
for _p in PHASES:
    PHASE_START[_p[0]] = _t
    _t += _p[1]
NOMINAL_LEN = _t


def target_pos(phase, A, start_pos):
    fn = phase[3]
    return None if fn is None else tuple(fn(A, start_pos))


ROT_CORR = None  # optional body-frame correction quaternion (xyzw/wxyz per geom)


def target_rot(rot):
    if ROT_CORR is None:
        return ROTS[rot]
    return rotvec_from_quat(quat_mul(quat_from_rotvec(ROTS[rot]), ROT_CORR))


def action_for(phase, A, pos, rv, start_pos):
    """Expert-law action for one step given current pos and rotvec."""
    name, n, kind, fn, rot, grip = phase
    if kind == 'zero':
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(grip)]
    tp = target_pos(phase, A, start_pos)
    a = [clip(POS_GAIN * (tp[i] - pos[i]), -1.0, 1.0) for i in range(3)]
    e = rot_error(target_rot(rot), rv)
    a += [clip(ROT_GAIN * e[i], -ROT_CLIP, ROT_CLIP) for i in range(3)]
    a.append(float(grip))
    return a
