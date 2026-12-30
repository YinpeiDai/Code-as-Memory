"""Task steps for T03: cream -> basket, chocolate -> same basket.

Tunables are from 50 expert demos + exploration episode 1 (see memory/PROGRESS.md).
"""
import numpy as np
from robot import log, EpisodeEnded
from perception import detect_objects, detect_basket

GRASP_DZ = {'cream': 0.003, 'choc': 0.005}  # tcp z above table at grasp (demo 0.433/0.435, table 0.430)
APPROACH_DZ = 0.10      # pre-grasp height above table
CARRY_Z = 0.80          # transport height (demo 0.78-0.82)
RELEASE_Z = 0.655       # demo release height (basket rim ~0.566)
CLOSE_STEPS = 18
OPEN_STEPS = 15
MIN_FINGER = 0.008      # per-finger opening holding a box (cream 0.021, choc 0.023); ~0 = missed
DEFAULT_BASKET = (-0.02, 0.20)
BASKET_RIM_Z = 0.566     # agentview 98th pct height of near basket (demos 0.5658-0.5665)
DEFAULT_TABLE_Z = 0.430
HOME_VIEW = (-0.03, -0.01, 0.67)   # wrist view covering both objects and basket (demo start pose)
SCAN_Z = 0.60
NOMINAL = {'cream': (-0.02, -0.018), 'choc': (-0.02, -0.238)}


def fmt(d):
    try:
        return _fmt(d)
    except Exception as e:
        return f'<fmt error {e}>'


def _fmt(d):
    out = {}
    for k, v in d.items():
        if k == 'components':
            out[k] = v
            continue
        if isinstance(v, dict):
            out[k] = [round(float(v['xy'][0]), 4), round(float(v['xy'][1]), 4), round(v['z_top'], 3), v['n'], round(v['theta'], 2)]
        elif isinstance(v, (tuple, list)):
            out[k] = [round(float(x), 4) for x in v]
        else:
            out[k] = v if not isinstance(v, float) else round(v, 4)
    return out


def perceive(rb, basket=True):
    o = rb.obs
    K, E = o['cams']['wrist']
    d = detect_objects(o['imgs'][('wrist', 'rgb')], o['imgs'][('wrist', 'depth')] / 1000.0, K, E)
    d['basket'] = None
    if basket and 'agentview' in o['cams'] and ('agentview', 'depth') in o['imgs']:
        Ka, Ea = o['cams']['agentview']
        d['basket'] = detect_basket(o['imgs'][('agentview', 'depth')] / 1000.0, Ka, Ea)
    log('perceive @', np.round(rb.pos, 3).tolist(), fmt(d))
    return d


def grasp_yaw(det):
    if det is None or det.get('elong', 1) < 1.3:
        return 0.0
    return float(np.clip(det['theta'], -1.4, 1.4))


def holding(rb):
    f = rb.fingers
    return abs(f[0]) > MIN_FINGER and abs(f[1]) > MIN_FINGER


def pick(rb, name, det, table_z):
    """Pick object `name` at detection `det`. Returns True if held after lift."""
    xy = np.asarray(det['xy'], float)
    yaw = grasp_yaw(det)
    gz = max(table_z + GRASP_DZ[name], det['z_top'] - 0.035)
    rb.move_to([rb.pos[0], rb.pos[1], max(rb.pos[2], table_z + APPROACH_DZ + 0.05)], tol=0.02, grip=-1, max_steps=60)
    ok, en, n = rb.move_to([xy[0], xy[1], table_z + APPROACH_DZ], tol=0.006, grip=-1, max_steps=250, yaw=yaw)
    log(f'pick {name}: above ok={ok} en={en:.4f} n={n} yaw={yaw:.2f}')
    # refine from close wrist view
    d = perceive(rb, basket=False)
    nd = d.get(name)
    if nd is not None and np.linalg.norm(nd['xy'] - xy) < 0.04:
        xy = nd['xy']; yaw = grasp_yaw(nd); gz = max(table_z + GRASP_DZ[name], nd['z_top'] - 0.035)
        rb.move_to([xy[0], xy[1], table_z + APPROACH_DZ], tol=0.004, max_steps=80, yaw=yaw)
    ok, en, n = rb.move_to([xy[0], xy[1], gz], tol=0.004, max_steps=200, vmax=0.6, yaw=yaw)
    log(f'pick {name}: descend ok={ok} en={en:.4f} pos={np.round(rb.pos, 3).tolist()}')
    rb.hold(CLOSE_STEPS, grip=1, yaw=yaw)
    log(f'pick {name}: closed fingers={np.round(rb.fingers, 4).tolist()}')
    rb.move_to([xy[0], xy[1], CARRY_Z], tol=0.012, max_steps=150, yaw=yaw)
    held = holding(rb)
    log(f'pick {name}: lifted pos={np.round(rb.pos, 3).tolist()} fingers={np.round(rb.fingers, 4).tolist()} held={held}')
    return held


def place(rb, bxy):
    rb.move_to([bxy[0], bxy[1], CARRY_Z], tol=0.012, max_steps=200)
    if not holding(rb):
        log('place: object lost in transport')
        return False
    ok, en, n = rb.move_to([bxy[0], bxy[1], RELEASE_Z], tol=0.006, max_steps=150, vmax=0.7)
    log(f'place: at release ok={ok} pos={np.round(rb.pos, 3).tolist()} held={holding(rb)}')
    rb.hold(OPEN_STEPS, grip=-1)
    rb.move_to([bxy[0], bxy[1], CARRY_Z], tol=0.02, max_steps=100)
    log(f'place: retreated pos={np.round(rb.pos, 3).tolist()}')
    return True


def go_view(rb, xy=None, z=None):
    if xy is None:
        tgt = HOME_VIEW
    else:
        tgt = (xy[0], xy[1], z if z is not None else SCAN_Z)
    rb.move_to(tgt, tol=0.01, grip=-1, max_steps=200)
    rb.hold(3)
    return perceive(rb, basket=(xy is None))
