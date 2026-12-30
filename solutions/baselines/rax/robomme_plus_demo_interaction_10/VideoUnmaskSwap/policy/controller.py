"""VideoUnmaskSwap controller v2: fused front+wrist depth tracking of the shell game,
then pick the containers hiding the instructed cubes in order."""
import base64, glob, io, json, math, os, re, time
import numpy as np
from PIL import Image

from geom import Cam, w2c_from_pose, K as K_DEFAULT
from track3d import Tracker, colour_name

VERSION = 'vus-v3'
LOG_PATH = '/workspace/output/vus_log.txt'
COLOURS = ['red', 'green', 'blue', 'yellow', 'orange', 'purple', 'white', 'black']

APPROACH_Z = 0.20
GRASP_Z = 0.063
LIFT_Z = 0.17
PLACE_Z = 0.072
OPEN, CLOSE = -1.0, 1.0
X_BIAS = -0.006   # refined top-face centre reads ~6.5 mm +x of expert grasp TCP (demos)

_t0 = time.time()


def log(*a):
    s = f'[{time.time() - _t0:7.1f}] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass


# ---------------------------------------------------------------- reply parsing
def parse_reply(res):
    content = res.get('content', []) if isinstance(res, dict) else []
    meta = {}
    for b in content:
        if b.get('type') == 'text':
            try:
                meta = json.loads(b['text']); break
            except Exception:
                continue
    imgs = {}
    for att in meta.get('attachments', []) or []:
        try:
            b = content[att['content_index']]
            im = Image.open(io.BytesIO(base64.b64decode(b['data'])))
            imgs[(att['camera'], att['kind'])] = np.array(im)
        except Exception:
            pass
    return meta, imgs


def make_cam(meta_like, cam):
    poses = meta_like.get('camera_poses') or {}
    if cam not in poses:
        return None
    try:
        K = np.array(meta_like['camera_intrinsics'][cam]['matrix'], float)
    except Exception:
        K = K_DEFAULT
    return Cam(w2c_from_pose(poses[cam]['position_m'], poses[cam]['quaternion_wxyz']), K)


def views_from(meta, imgs):
    views = []
    for cam in ('front', 'wrist'):
        rgb = imgs.get((cam, 'rgb')); dep = imgs.get((cam, 'depth'))
        c = make_cam(meta, cam)
        if rgb is None or dep is None or c is None:
            continue
        views.append((rgb[..., :3], dep.astype(float) * 0.001, c))
    return views


def rotvec_to_R(rv):
    rv = np.asarray(rv, float); th = np.linalg.norm(rv)
    if th < 1e-9:
        return np.eye(3)
    k = rv / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------- video loading
def find_video(episode_id):
    cands = []
    for mp in glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames/sequence_*/manifest.json'):
        try:
            m = json.load(open(mp))
        except Exception:
            continue
        frames = m.get('frames') or []
        nd = sum(1 for f in frames if f.get('phase') == 'demo')
        if nd < 50:
            continue
        eid = (m.get('transition') or {}).get('episode_id')
        score = (1 if (episode_id and eid == episode_id) else 0, os.path.getmtime(mp))
        cands.append((score, mp, m))
    if not cands:
        return None, None
    cands.sort(key=lambda c: c[0], reverse=True)
    log('video candidates:', [(c[1][-70:], c[0][0]) for c in cands[:3]])
    return cands[0][1], cands[0][2]


def frame_views(fr):
    files = {(f['camera'], f['kind']): f['path'] for f in fr.get('files', [])}
    views = []
    for cam in ('front', 'wrist'):
        pr, pd = files.get((cam, 'rgb')), files.get((cam, 'depth'))
        c = make_cam(fr, cam)
        if not pr or not pd or c is None:
            continue
        pr = pr if pr.startswith('/') else os.path.join('/workspace', pr)
        pd = pd if pd.startswith('/') else os.path.join('/workspace', pd)
        try:
            rgb = np.array(Image.open(pr))[..., :3]
            dep = np.array(Image.open(pd)).astype(float) * 0.001
        except Exception:
            continue
        views.append((rgb, dep, c))
    return views


# ---------------------------------------------------------------- instruction
def parse_targets(instr):
    """-> list of (colour, all_flag) in order of mention after 'then'"""
    s = instr.lower()
    if 'then' in s:
        s = s.split('then', 1)[1]
    out = []
    for m in re.finditer(r'(\ball\b[^,.]*?)?hiding\s+(?:the|a|an)?\s*(\w+)\s+(cubes?)', s):
        col = m.group(2)
        allf = bool(m.group(1)) or m.group(3) == 'cubes'
        if col in COLOURS:
            out.append((col, allf))
    if not out:
        for c in COLOURS:
            if c in s:
                out.append((c, False))
    return out


# ---------------------------------------------------------------- geometry refine
def refine_container(views, xy, radius=0.03):
    """top-face points near xy -> (centre_xy, yaw mod 90deg or None, n points)"""
    pts = []
    for rgb, dep, cam in views:
        P = cam.backproject(dep)
        m = (dep > 0.02) & (P[..., 2] > 0.064) & (P[..., 2] < 0.09)
        Q = P[m][:, :2]
        Q = Q[np.linalg.norm(Q - xy, axis=1) < radius]
        if len(Q):
            pts.append(Q)
    if not pts:
        return np.asarray(xy, float), None, 0
    Q = np.concatenate(pts)
    if len(Q) < 15:
        return np.asarray(xy, float), None, len(Q)
    best = None
    for deg in range(0, 90, 2):
        a = math.radians(deg); u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
        pu, pv = Q @ u, Q @ v
        lo_u, hi_u = np.percentile(pu, [2, 98]); lo_v, hi_v = np.percentile(pv, [2, 98])
        area = (hi_u - lo_u) * (hi_v - lo_v)
        if best is None or area < best[0]:
            c = u * (lo_u + hi_u) / 2 + v * (lo_v + hi_v) / 2
            best = (area, a, c, hi_u - lo_u, hi_v - lo_v)
    _, a, c, w, h = best
    if not (0.025 < w < 0.055 and 0.025 < h < 0.055):
        return Q.mean(0), None, len(Q)
    return c, a, len(Q)


# ---------------------------------------------------------------- robot
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = {}; self.imgs = {}
        self.ended = False; self.steps = 0; self.remaining = None
        self.grip = OPEN

    def _absorb(self, res):
        meta, imgs = parse_reply(res)
        if meta:
            self.meta = meta
        if imgs:
            self.imgs = imgs
        if meta.get('episode_ended'):
            self.ended = True
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
            if self.remaining <= 0:
                self.ended = True
        tr = meta.get('transition') or {}
        if tr.get('episode_ended'):
            self.ended = True
        for st in tr.get('steps', []) or []:
            if st.get('motion_error'):
                log('motion_error:', st.get('motion_error'))
        for k in ('task_complete', 'success', 'is_success'):
            if meta.get(k):
                log(f'flag {k}={meta.get(k)}')
        return meta

    def observe(self):
        return self._absorb(self.ctx.call('plus_observe'))

    def step(self, rows):
        if self.ended:
            return self.meta
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        res = self.ctx.call('plus_step', actions=rows)
        self.steps += len(rows)
        return self._absorb(res)

    @property
    def state(self):
        return np.asarray(self.meta.get('state', [0] * 8), float)

    @property
    def pos(self):
        return self.state[:3]

    @property
    def yaw(self):
        R = rotvec_to_R(self.state[3:6])
        return math.atan2(R[1, 0], R[0, 0])

    @property
    def fingers(self):
        s = self.state
        return float(s[6] + s[7]) if len(s) >= 8 else None

    def views(self):
        return views_from(self.meta, self.imgs)

    def move_to(self, target, yaw=None, grip=None, max_steps=80, tol=0.004, ytol=0.03, vmax=1.0,
                gain=0.9, slow_below=None):
        target = np.asarray(target, float)
        if grip is not None:
            self.grip = grip
        stall = 0; best = 1e9
        for i in range(max_steps):
            if self.ended:
                return False
            err = target - self.pos
            dist = float(np.linalg.norm(err))
            yerr = 0.0
            if yaw is not None:
                yerr = wrap(yaw - self.yaw)
                yerr = (yerr + math.pi / 2) % math.pi - math.pi / 2   # gripper symmetric mod pi
            if dist < tol and abs(yerr) < ytol:
                return True
            v = vmax
            if slow_below is not None and self.pos[2] < slow_below:
                v = min(v, 0.35)
            a = np.clip(gain * err / 0.05, -v, v)
            dr = float(np.clip(0.8 * yerr / 0.5, -0.6, 0.6)) if yaw is not None else 0.0
            self.step([[a[0], a[1], a[2], 0.0, 0.0, dr, self.grip]])
            if dist < best - 0.0005:
                best = dist; stall = 0
            else:
                stall += 1
                if stall > 12 and dist < 0.015:
                    return True
                if stall > 25:
                    log(f'move_to stall at {np.round(self.pos, 3).tolist()} target {np.round(target, 3).tolist()}')
                    return False
        return float(np.linalg.norm(target - self.pos)) < 0.01

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        for _ in range(n):
            if self.ended:
                return
            self.step([[0, 0, 0, 0, 0, 0, self.grip]])


# ---------------------------------------------------------------- main logic
def run(ctx):
    log(f'=== {VERSION} start ===')
    rb = Robot(ctx)
    meta = rb.observe()
    instr = meta.get('instruction', '')
    eid = meta.get('episode_id')
    log('instruction:', instr, '| episode', eid, '| step', meta.get('step_id'),
        '| state', np.round(rb.state, 4).tolist())
    targets = parse_targets(instr)
    log('targets:', targets)

    # --- conditioning video (+ any exec frames already on disk for this episode)
    tr = Tracker(log=log)
    mp, man = find_video(eid)
    nvid = 0
    if man is not None:
        frames = sorted(man.get('frames', []), key=lambda f: f.get('frame_index', 0))
        for fr in frames:
            v = frame_views(fr)
            if v:
                tr.update(v); nvid += 1
        log(f'video: {mp} frames used {nvid}, started={tr.started}')
    else:
        log('NO VIDEO FOUND')
    tr.update(rb.views())

    # --- keep tracking live until containers settle
    still = 0
    for k in range(160):
        if rb.ended:
            break
        rb.step([[0, 0, 0, 0, 0, 0, OPEN]])
        v = rb.views()
        if v:
            tr.update(v)
        mot = tr.motion(1) if tr.started else 1.0
        still = still + 1 if mot < 0.0008 else 0
        if still >= 12 and k >= 15:
            break
    log(f'settled after {rb.steps} steps; started={tr.started}')
    if not tr.started or tr.centres is None:
        log('tracker never started: no plan')
        return
    centres = tr.centres.copy(); contents = list(tr.contents)
    for i, (c, ct) in enumerate(zip(centres, contents)):
        log(f'  container {i}: {np.round(c, 3).tolist()} content={ct}')

    # --- plan
    plan = []; used = set()
    for col, allf in targets:
        idx = [i for i, ct in enumerate(contents) if ct == col and i not in used]
        if not idx:
            log(f'no tracked container for {col}; choose an unknown-content container')
            idx = [i for i, ct in enumerate(contents) if ct is None and i not in used][:1]
        if not allf:
            idx = idx[:1]
        ref = np.array(plan[-1][1]) if plan else rb.pos[:2]
        idx.sort(key=lambda i: np.linalg.norm(centres[i] - ref))
        for i in idx:
            used.add(i); plan.append((i, centres[i].copy(), col))
    log('plan:', [(i, np.round(c, 3).tolist(), col) for i, c, col in plan])

    # dev-only: VUS_FORCE_MISS=1 closes the first grasp in the air to exercise the retry path
    force_miss = bool(os.environ.get('VUS_FORCE_MISS'))

    # --- execute
    views_home = rb.views()
    for n, (i, xy, col) in enumerate(plan):
        last = n == len(plan) - 1
        if rb.ended:
            break
        c2, yaw_c, npts = refine_container(views_home, xy)
        if np.linalg.norm(c2 - xy) < 0.02:
            xy = c2 + np.array([X_BIAS, 0.0])
        yaw_t = None
        if yaw_c is not None:
            cy = rb.yaw
            yaw_t = yaw_c + round((cy - yaw_c) / (math.pi / 2)) * (math.pi / 2)
        log(f'pick {n}: cont {i} ({col}) at {np.round(xy, 3).tolist()} '
            f'yaw_c={None if yaw_c is None else round(math.degrees(yaw_c), 1)} npts={npts}')
        ok = pick(rb, xy, yaw_t, force_miss=force_miss and n == 0)
        seen = cube_colour_at(rb.views(), xy - np.array([X_BIAS, 0.0])) if not rb.ended else (None, 0)
        log(f'pick {n} done ok={ok} steps={rb.steps} pos={np.round(rb.pos, 3).tolist()} '
            f'fingers={rb.fingers} ended={rb.ended} seen={seen}')
        if not last and not rb.ended:
            place_back(rb, xy, yaw_t)
            views_home = rb.views()
    rb.hold(4)
    log(f'=== done: steps={rb.steps} ended={rb.ended} ===')


def cube_colour_at(views, xy, radius=0.028):
    """colour of a cube on the table at xy (container lifted), or None"""
    cols = []
    for rgb, dep, cam in views:
        P = cam.backproject(dep)
        m = (dep > 0.02) & (P[..., 2] > 0.008) & (P[..., 2] < 0.045)
        sel = np.linalg.norm(P[..., :2] - np.asarray(xy, float), axis=-1) < radius
        m &= sel
        if m.sum():
            cols.append(rgb[m])
    if not cols:
        return None, 0
    C = np.concatenate(cols)
    if len(C) < 15:
        return None, len(C)
    return colour_name(np.median(C, 0)), len(C)


def grasped(f):
    return f is not None and 0.015 < f < 0.065


def pick(rb, xy, yaw_t, force_miss=False):
    x, y = float(xy[0]), float(xy[1])
    rb.move_to([x, y, APPROACH_Z], yaw=yaw_t, grip=OPEN, max_steps=120, tol=0.006)
    for attempt in range(3):
        if rb.ended:
            return False
        rb.move_to([x, y, APPROACH_Z], yaw=yaw_t, grip=OPEN, max_steps=30, tol=0.003, ytol=0.02, vmax=0.4)
        gz = 0.15 if (force_miss and attempt == 0) else GRASP_Z - 0.004 * attempt
        rb.move_to([x, y, gz], yaw=yaw_t, grip=OPEN, max_steps=80, tol=0.003, slow_below=0.12, vmax=0.6)
        rb.hold(10, grip=CLOSE)
        f = rb.fingers
        if grasped(f) or rb.ended:
            break
        log(f'  grasp miss (attempt {attempt}) fingers={f}; reopen and re-localise')
        rb.hold(6, grip=OPEN)
        rb.move_to([x, y, APPROACH_Z], yaw=yaw_t, grip=OPEN, max_steps=60, tol=0.008)
        c2, yc, npts = refine_container(rb.views(), np.array([x, y]) - np.array([X_BIAS, 0.0]), radius=0.04)
        if npts >= 15:
            x, y = float(c2[0] + X_BIAS), float(c2[1])
            if yc is not None:
                yaw_t = yc + round((rb.yaw - yc) / (math.pi / 2)) * (math.pi / 2)
        log(f'  retry at {[round(x, 3), round(y, 3)]} npts={npts}')
    rb.move_to([x, y, LIFT_Z], yaw=yaw_t, grip=CLOSE, max_steps=60, tol=0.006, vmax=0.6)
    rb.hold(3)
    return grasped(rb.fingers)


def place_back(rb, xy, yaw_t):
    x, y = float(xy[0]), float(xy[1])
    rb.move_to([x, y, PLACE_Z], yaw=yaw_t, grip=CLOSE, max_steps=60, tol=0.003, slow_below=0.12, vmax=0.5)
    rb.hold(6, grip=OPEN)
    rb.move_to([x, y, APPROACH_Z], yaw=yaw_t, grip=OPEN, max_steps=60, tol=0.008)


def main(ctx):
    try:
        run(ctx)
    except Exception as e:
        import traceback
        log('FATAL', repr(e)); log(traceback.format_exc())
