"""VideoUnmaskSwap controller (env 2): depth-based shell-game tracking + pick in instruction order."""
import glob, json, math, os, re, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot  # noqa: E402
import track3d  # noqa: E402
from robot import log  # noqa: E402

VERSION = 'vus2-v2'
RUNS = '/workspace/runtime/autonomous_controller/runs'
HOME = (-0.06, 0.0, 0.45)
COLOR_WORDS = ['red', 'green', 'blue', 'yellow', 'orange', 'purple', 'cyan', 'pink', 'magenta',
               'white', 'black', 'brown', 'gray', 'grey', 'violet']
SYN = {'grey': 'gray', 'violet': 'purple'}


def parse_instruction(text):
    """-> list of (color, 'all'|'one') in order."""
    t = (text or '').lower()
    t = t.split('then', 1)[1] if 'watch' in t and 'then' in t else t
    clauses = re.split(r',|;|\bfollowed by\b|\bfinally\b|\bthen\b|\band\b', t)
    out = []
    for cl in clauses:
        for m in re.finditer(r'\b(' + '|'.join(COLOR_WORDS) + r')\b', cl):
            col = SYN.get(m.group(1), m.group(1))
            mode = 'all' if re.search(r'\b(all|both|every|each)\b', cl) or re.search(col + r'\s+cubes', cl) else 'one'
            out.append((col, mode))
    return out


def find_manifest(meta, wait_s=60):
    fs = (meta or {}).get('frame_sequence') or {}
    cands = []
    if fs.get('manifest_path'):
        p = fs['manifest_path']
        cands.append(p if os.path.isabs(p) else os.path.join('/workspace', p))
    t0 = time.time()
    while True:
        for p in cands:
            if os.path.exists(p):
                return p
        best = None
        for p in glob.glob(os.path.join(RUNS, '*', 'frames', 'sequence_*', 'manifest.json')):
            try:
                sz = os.path.getsize(p)
                if sz < 50000:
                    continue
                mt = os.path.getmtime(p)
                if best is None or mt > best[0]:
                    best = (mt, p)
            except Exception:
                pass
        if best:
            return best[1]
        if time.time() - t0 > wait_s:
            return None
        time.sleep(2)


STATIC = None


def views(o, rgb=False):
    return track3d.views_from_meta(o.meta, lambda cam, kind: o.image(cam, kind) if (rgb or kind == 'depth') else None)


def exec_points(o):
    vs = views(o)
    if not vs:
        return None
    return track3d.container_points(vs, STATIC)


def settle_tracking(r, T, max_steps=420, still_needed=15, still_v=0.0006):
    """Keep tracking containers with per-step observations at home until they stop moving."""
    still = 0; n = 0
    rows_hold = [0, 0, 0, 0, 0, 0, -1.0]
    while n < max_steps and not r.ended:
        o = r.step([rows_hold])
        n += 1
        pts = exec_points(o)
        if pts is None:
            continue
        v = T.update(pts, 1.0)
        if v is None:
            continue
        still = still + 1 if v < still_v else 0
        if n % 20 == 0:
            log(f'settle step {n}: vmax {v*1000:.2f} mm/step still {still} minsep {T.min_sep:.3f}')
        if still >= still_needed and n >= 5:
            break
    log(f'settled after {n} exec steps (still={still})')
    return n


def cube_under(o, xy, radius=0.025):
    """colour of cube visible on the table near xy in the front view (None if none)."""
    try:
        cols = []
        for cam, v in views(o, rgb=True).items():
            z = v.P[..., 2]
            sel = (z > 0.006) & (z < 0.036) & v.valid & (np.hypot(v.P[..., 0] - xy[0], v.P[..., 1] - xy[1]) < radius)
            if sel.sum() >= 10:
                cols.append(v.rgb[sel].astype(float))
        if not cols:
            return None
        return track3d.color_name(np.median(np.concatenate(cols), 0))
    except Exception as e:
        log('cube_under error', e)
        return None


HUE = {'red': 0, 'orange': 32, 'yellow': 60, 'green': 120, 'cyan': 180, 'blue': 230, 'purple': 278,
       'pink': 320, 'magenta': 310}
NEUTRAL = {'white', 'black', 'gray'}


def remap_goals(goals, contents):
    """Map instruction colour words that no detected cube carries to the nearest detected colour."""
    present = set(c for c in contents if c)
    out = []
    for col, mode in goals:
        if col in present or not present:
            out.append((col, mode)); continue
        best = None
        if col in HUE:
            sat = [c for c in present if c in HUE]
            if sat:
                def hd(c):
                    d = abs(HUE[c] - HUE[col]) % 360
                    return min(d, 360 - d)
                best = min(sat, key=hd)
        elif col in NEUTRAL:
            neu = [c for c in present if c in NEUTRAL]
            if neu:
                best = neu[0]
        log(f'goal colour {col} not detected; mapped to {best}')
        out.append((best or col, mode))
    return out


def plan_targets(goals, contents, positions):
    order = []
    used = set()
    cur = np.array(HOME[:2])
    for col, mode in goals:
        idx = [k for k, c in enumerate(contents) if c == col and k not in used]
        if not idx:
            log(f'WARNING: no container known to hide {col}')
            continue
        if mode == 'one':
            idx = [min(idx, key=lambda k: np.hypot(*(np.array(positions[k]) - cur)))]
        # nearest-neighbour ordering within the group
        while idx:
            k = min(idx, key=lambda k: np.hypot(*(np.array(positions[k]) - cur)))
            idx.remove(k); used.add(k); order.append((k, col))
            cur = np.array(positions[k])
    return order


def localize(r, T, n_cont):
    """Resting container centres/yaws from current front depth seeded by tracks."""
    o = r.observe()
    seeds = np.array(T.tracks)[:, :2]
    dets = track3d.seeded_containers(views(o), seeds, STATIC)
    pos = []
    for k in range(n_cont):
        c = dets[k]
        if c is not None and 30 < c['w'] < 50 and 30 < c['h'] < 50:
            pos.append((c['xy'][0], c['xy'][1], c['yaw']))
        else:
            log(f'container {k}: poor top-face detection {c}; using track estimate')
            pos.append((seeds[k][0], seeds[k][1], 0.0))
    return pos


def run(ctx):
    r = robot.Robot(ctx)
    o = r.observe()
    instr = o.meta.get('instruction', '')
    log(f'{VERSION} instruction: {instr}')
    goals = parse_instruction(instr)
    log(f'goals {goals}')
    man = find_manifest(o.meta)
    log(f'manifest {man}')
    if man is None:
        raise RuntimeError('no conditioning video manifest found')
    t0 = time.time()
    A = track3d.analyse(man, log=log)
    log(f'video analysed in {time.time()-t0:.1f}s; contents {A["contents"]}')
    global STATIC
    STATIC = A['static']
    T = track3d.Tracker(A['tracks'], A['vel'])
    contents = A['contents']
    N = len(contents)
    settle_tracking(r, T)
    # go to a high observation pose (already home) and localise
    pos = localize(r, T, N)
    for k in range(N):
        log(f'container {k} [{contents[k]}] at ({pos[k][0]:.4f},{pos[k][1]:.4f}) yaw {pos[k][2]:.3f}')
    goals = remap_goals(goals, contents)
    order = plan_targets(goals, contents, [p[:2] for p in pos])
    log(f'pick order {order}')
    queue = list(order); done = []; recoveries = 0; j = 0
    while queue and not r.ended:
        k, col = queue.pop(0)
        x, y, yaw = pos[k]
        held = False; seen = None
        for attempt in range(3):
            held = robot.pick(r, (x, y), yaw)
            if r.ended:
                break
            seen = cube_under(r.obs, (x, y))
            log(f'pick {j} container {k} want {col}: held={held} seen={seen} fingers={r.fingers:.4f} rem={r.obs.remaining()}')
            if held:
                break
            # missed: open, back up, re-localise this container and retry
            r.set_grip(-1.0, 6)
            r.move_to([x, y, 0.30], None, vmax=0.5, max_steps=30)
            r.move_to(list(HOME), 0.0, vmax=0.6, max_steps=50)
            pos = localize(r, T, N)
            x, y, yaw = pos[k]
        j += 1
        if r.ended:
            log('episode ended after pick', j - 1)
            break
        if held and seen is not None and seen != col and recoveries < 3:
            alt = [m for m in range(N) if contents[m] == seen and m != k and m not in done]
            log(f'WRONG container {k}: saw {seen}, wanted {col}; alternatives {alt}')
            recoveries += 1
            robot.place(r, (x, y)); pos[k] = (x, y, yaw)
            contents[k] = seen
            if alt:
                m = min(alt, key=lambda m: math.dist(pos[m][:2], pos[k][:2]))
                contents[m] = col
                queue.insert(0, (m, col))
            else:
                cand = [m for m in range(N) if m != k and m not in done and m not in [q[0] for q in queue]]
                if cand:
                    m = min(cand, key=lambda m: math.dist(pos[m][:2], pos[k][:2]))
                    queue.insert(0, (m, col))
            continue
        done.append(k)
        if queue:
            robot.place(r, (x, y))
            pos[k] = (x, y, yaw)
    # hold final state briefly
    if not r.ended:
        r.step([[0, 0, 0, 0, 0, 0, r.grip]] * 5)
    log(f'done: ended={r.ended} task_complete={r.task_complete} steps={r.steps}')


def main(ctx):
    os.makedirs('/workspace/output', exist_ok=True)
    robot.LOG = '/workspace/output/vus_log.txt'
    try:
        run(ctx)
    except Exception:
        log('ERROR ' + traceback.format_exc())
