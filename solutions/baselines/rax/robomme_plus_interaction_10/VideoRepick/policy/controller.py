"""VideoRepick controller v2: find the object picked in the conditioning video (robot state at gripper close),
track it through the swaps with depth-based top-view segmentation, pick/place it N times, press the button."""
import math, os, re, sys, time, traceback
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from robot2 import Robot, EpisodeEnded, Obs           # noqa: E402
import percep                                       # noqa: E402
import video                                        # noqa: E402

OUT_DIR = '/workspace/output'
BUTTON = [None]          # (xy, top_z, n) shared with locate()
HOVER_Z = 0.15
GRASP_Z = 0.020
LIFT_Z = 0.15
PLACE_Z = 0.024
TOP_H = 0.035          # cells above this height are an object's top surface (objects ~0.04 high)
FINGER_HALF = 0.04     # open finger offset from TCP along closing axis
_NUM = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'once': 1, 'twice': 2, 'thrice': 3}


class Log:
    def __init__(self):
        self.t0 = time.time(); self.fh = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.fh = open(os.path.join(OUT_DIR, 'vr2_log.txt'), 'a')
        except Exception:
            pass

    def __call__(self, *a):
        s = f'[{time.time() - self.t0:7.1f}s] ' + ' '.join(str(x) for x in a)
        print(s, flush=True)
        if self.fh:
            try:
                self.fh.write(s + '\n'); self.fh.flush()
            except Exception:
                pass


def save_obs(o, name):
    try:
        from PIL import Image
        W = Image.new('RGB', (512, 256))
        W.paste(Image.fromarray(o.rgb['front']), (0, 0)); W.paste(Image.fromarray(o.rgb['wrist']), (256, 0))
        W.save(os.path.join(OUT_DIR, name + '.png'))
    except Exception:
        pass


def parse_count(instr):
    s = (instr or '').lower()
    m = re.search(r'for\s+(\w+)\s+times?', s) or re.search(r'(\w+)\s+times', s)
    if m:
        w = m.group(1)
        if w.isdigit():
            return int(w)
        if w in _NUM:
            return _NUM[w]
    for w, n in (('twice', 2), ('thrice', 3), ('once', 1)):
        if re.search(r'\b' + w + r'\b', s):
            return n
    if 'again' in s:
        return 1
    return 2


# ------------------------------------------------------------------ perception on live observations
def live_dets(o, unit=None, button=None):
    pts = []; grs = []
    for cam in ('front', 'wrist'):
        if cam in o.depth and cam in o.poses:
            P = o.points(cam); valid = o.depth[cam] > 0
            pts.append(P[valid])
            grs.append(percep.lowsat_mask(o.rgb[cam])[valid] if cam in o.rgb else None)
    G, H = percep.occ_grid(pts, grey_sets=grs)
    G = percep.mask_button(G, H, button)
    D = percep.detect(G, H, unit=unit)
    if unit:
        D = [d for d in D if d['n'] >= 0.2 * unit]
    return D, G, H


def find_button(o, log, prior=None):
    """Grey/white button in the live front view; falls back to the video's button."""
    b = None
    try:
        if 'front' in o.rgb and 'front' in o.depth:
            b = percep.find_button(o.points('front'), o.rgb['front'], o.depth['front'])
    except Exception:
        log('[button] live detection error\n' + traceback.format_exc())
    if b is not None and prior is not None and np.linalg.norm(np.asarray(b[0]) - prior[0]) > 0.03:
        log(f'[button] live ({b[0][0]:.3f},{b[0][1]:.3f}) disagrees with video ({prior[0][0]:.3f},{prior[0][1]:.3f}); using video')
        b = prior
    if b is None:
        b = prior
    if b is not None:
        log(f'[button] at ({b[0][0]:.3f},{b[0][1]:.3f}) top z {b[1]:.3f}')
    return b


def grasp_point(d):
    top = d['cells'][d['h'] > TOP_H]
    if len(top) < 5:
        top = d['cells'][d['h'] > d['h'].max() - 0.008]
    return top.mean(0)


def choose_yaw(G, gxy, own_cells, log):
    """Yaw (rad) whose finger footprints are freest of other objects' cells."""
    occ = G > 0
    own = set(map(tuple, np.round(own_cells / percep.CELL).astype(int)))
    best = None
    for yaw in (0.0, 0.4, -0.4, 0.8, -0.8, math.pi / 2):
        # closing axis = gripper y = world (-sin, cos) rotated by yaw
        ax = np.array([-math.sin(yaw), math.cos(yaw)]); perp = np.array([math.cos(yaw), math.sin(yaw)])
        cnt = 0
        for side in (-1, 1):
            for a in np.arange(0.032, 0.056, 0.004):
                for b in np.arange(-0.012, 0.0121, 0.004):
                    p = gxy + side * a * ax + b * perp
                    ix = int((p[0] - percep.X0) / percep.CELL); iy = int((p[1] - percep.Y0) / percep.CELL)
                    if 0 <= ix < percep.NX and 0 <= iy < percep.NY and occ[ix, iy]:
                        q = tuple(np.round(percep.cell_xy(ix, iy) / percep.CELL).astype(int))
                        if q not in own:
                            cnt += 1
        if best is None or cnt < best[1]:
            best = (yaw, cnt)
        if cnt == 0:
            break
    log(f'[grasp] yaw {best[0]:.2f} (finger-zone obstacle cells {best[1]})')
    return best[0]


def locate(robot, guess, unit, log, gate=0.05):
    o = robot.obs
    D, G, H = live_dets(o, unit=unit, button=BUTTON[0])
    D = [d for d in D if d['hmax'] > 0.02]
    if not D:
        log('[locate] no objects detected'); return None, None, G
    d = min(D, key=lambda d: np.linalg.norm(d['xy'] - guess))
    dist = float(np.linalg.norm(d['xy'] - guess))
    if dist > gate:
        log(f'[locate] nearest blob {dist:.3f} m from guess ({guess[0]:.3f},{guess[1]:.3f}) > gate'); return None, None, G
    return d, grasp_point(d), G


# ------------------------------------------------------------------ actions
def holding(robot, g=None, unit=None, log=print):
    f = robot.obs.state[6:8]
    ok = bool(min(f) > 0.003 and max(f) < 0.038)
    if ok and min(f) < 0.007 and g is not None:
        # thin grip: confirm the object left the table
        D, _, _ = live_dets(robot.obs, unit=unit, button=BUTTON[0])
        near = [d for d in D if np.linalg.norm(d['xy'] - g) < 0.015 and d['hmax'] > 0.02]
        log(f'[pick] thin grip; blobs still at grasp point: {len(near)}')
        ok = not near
    return ok


def pick(robot, guess, unit, log, tries=4):
    for t in range(tries):
        robot.grip = -1.0
        robot.move_to([guess[0], guess[1], HOVER_Z], yaw=0.0)
        d, g, G = locate(robot, guess, unit, log)
        if d is None:
            d, g, G = locate(robot, guess, unit, log, gate=0.09)
            if d is None:
                return None
        yaw = choose_yaw(G, g, d['cells'], log)
        robot.move_to([g[0], g[1], 0.10], yaw=yaw)
        d2, g2, G2 = locate(robot, g, unit, log, gate=0.03)
        if d2 is not None:
            if np.linalg.norm(g2 - g) > 0.004:
                log(f'[pick] refine ({g[0]:.3f},{g[1]:.3f}) -> ({g2[0]:.3f},{g2[1]:.3f})')
            g = g2
        gz = float(np.clip(0.5 * d['hmax'], 0.012, GRASP_Z))
        log(f'[pick] try {t}: grasp at ({g[0]:.3f},{g[1]:.3f}) yaw {yaw:.2f} z {gz:.3f}')
        robot.move_to([g[0], g[1], 0.06], yaw=yaw)
        robot.move_to([g[0], g[1], gz], yaw=yaw, vmax=0.01, max_steps=40)
        if robot.obs.pos[2] > gz + 0.015:
            log(f'[pick] descent blocked at z {robot.obs.pos[2]:.3f}; backing off and re-locating')
            robot.move_to([g[0], g[1], HOVER_Z], vmax=0.02)
            guess = g
            continue
        robot.hold(12, grip=1.0)
        log(f'[pick] fingers after close {np.round(robot.obs.state[6:8], 4).tolist()}')
        robot.move_to([g[0], g[1], LIFT_Z], vmax=0.015)
        ok = holding(robot, g, unit, log)
        log(f'[pick] lifted, fingers {np.round(robot.obs.state[6:8], 4).tolist()} holding={ok}')
        save_obs(robot.obs, f'lift_{robot.steps}')
        if ok:
            return g, yaw
        robot.hold(6, grip=-1.0)
        guess = g
    return None


def place(robot, xy, yaw, log):
    robot.move_to([xy[0], xy[1], 0.06], yaw=yaw)
    robot.move_to([xy[0], xy[1], PLACE_Z], vmax=0.01, max_steps=40)
    robot.hold(8, grip=-1.0)
    robot.move_to([xy[0], xy[1], 0.12], vmax=0.02)


def press_button(robot, bxy, log):
    robot.grip = 1.0
    robot.move_to([bxy[0], bxy[1], 0.12], yaw=0.0)
    robot.hold(6)
    try:
        o = robot.obs
        b = percep.find_button(o.points('wrist'), o.rgb['wrist'], o.depth['wrist'])
        if b is not None and np.linalg.norm(b[0] - bxy) < 0.03:
            log(f'[button] wrist refine ({bxy[0]:.3f},{bxy[1]:.3f}) -> ({b[0][0]:.3f},{b[0][1]:.3f})')
            bxy = b[0]
            robot.move_to([bxy[0], bxy[1], 0.10], yaw=0.0)
        else:
            log(f'[button] wrist refine rejected: {None if b is None else np.round(b[0], 3).tolist()}')
    except Exception:
        log('[button] wrist refine error\n' + traceback.format_exc())
    save_obs(robot.obs, 'button_above')
    robot.move_to([bxy[0], bxy[1], 0.07], vmax=0.015)
    for z in (0.05, 0.04, 0.03, 0.02, 0.012):
        robot.move_to([bxy[0], bxy[1], z], vmax=0.004, max_steps=25)
        log(f'[button] z {robot.obs.pos[2]:.3f}')
    robot.hold(5)


# ------------------------------------------------------------------ main
def main(ctx):
    log = Log()
    robot = Robot(ctx, log)
    try:
        _run(ctx, robot, log)
    except EpisodeEnded:
        log(f'[main] episode ended after {robot.steps} steps')
    except Exception:
        log('[main] ERROR\n' + traceback.format_exc())
        # fallback: try to at least press the button if we know where it is
    log('[main] done')


def _run(ctx, robot, log):
    o = robot.observe()
    instr = o.instruction
    N = parse_count(instr)
    log(f'[main] instruction: {instr!r} -> N={N}; state {np.round(o.state, 3).tolist()} limits {o.limits}')
    save_obs(o, 'start')
    # video
    target = None; unit = None; vbtn = None
    try:
        mp = video.find_manifest(o.meta, log)
        log(f'[video] manifest {mp}')
        if mp:
            res = video.analyse(mp, log)
            target = np.asarray(res['target']); unit = res.get('unit'); vbtn = res.get('button')
    except Exception:
        log('[video] analysis failed\n' + traceback.format_exc())
    BUTTON[0] = find_button(o, log, prior=vbtn)
    D, G, H = live_dets(o, unit=unit, button=BUTTON[0])
    D = [d for d in D if d['hmax'] > 0.02]
    log('[main] live objects: ' + ' '.join(f"({d['xy'][0]:.3f},{d['xy'][1]:.3f})n{d['n']}" for d in D))
    if target is None:
        if not D:
            raise RuntimeError('no target')
        target = D[0]['xy']; log('[main] FALLBACK target = first detection')
    if D:
        d = min(D, key=lambda d: np.linalg.norm(d['xy'] - target))
        log(f'[main] target ({target[0]:.3f},{target[1]:.3f}) -> live blob ({d["xy"][0]:.3f},{d["xy"][1]:.3f}) '
            f'd={np.linalg.norm(d["xy"] - target):.3f}')
        target = d['xy']
    if unit is None and D:
        unit = float(np.median([d['n'] for d in D]))
    cur = target.copy()
    done = 0; attempts = 0
    while done < N and attempts < N + 3:
        attempts += 1
        if robot.remaining() is not None and robot.remaining() < 150:
            log('[main] step budget low; skipping to button'); break
        r = pick(robot, cur, unit, log)
        if r is None:
            log(f'[main] pick for cycle {done + 1} failed (attempt {attempts})'); continue
        g, yaw = r
        place(robot, g, yaw, log)
        done += 1
        cur = g
        log(f'[main] cycle {done}/{N} done, steps {robot.steps}, remaining {robot.remaining()}')
    if BUTTON[0] is None:
        robot.move_to([robot.obs.pos[0], robot.obs.pos[1], 0.30])
        BUTTON[0] = find_button(robot.obs, log)
    if BUTTON[0] is None:
        raise RuntimeError('button not found')
    press_button(robot, BUTTON[0][0], log)
    log(f'[main] button pressed? ended={robot.ended}')
