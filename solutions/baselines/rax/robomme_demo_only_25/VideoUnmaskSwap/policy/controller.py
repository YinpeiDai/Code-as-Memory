"""VideoUnmaskSwap controller.

1. Read the conditioning video (front RGB frames), find the coloured cubes before the
   containers drop, track the containers through the pairwise CCW swaps.
2. Match tracked final container positions with the current front observation and localise
   the target container(s) in world coordinates (pixel_to_position, plane fallback).
3. Top-down grasp aligned to the box yaw, lift to z=0.2.  For two-target instructions the first
   container is put back down and released before the second is picked and held at z=0.2.
"""
import json, os, re, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import mcpio
from rot import interpret, yaw_of, down_yaw, mat_to_rotvec, wrap_pi
from tracker import analyse_video, detect_n, assign, white_blobs, COLORS
from perception import (cluster_pixels, box_from_points, box_from_plane, ray_plane, wrap90, PLANE_BIAS)
import video as videomod

OUT = '/workspace/output'
HOVER_Z = 0.20
GRASP_Z = 0.064
LIFT_Z = 0.20
PLACE_Z = 0.072
HOME = np.array([-0.06, 0.0, 0.45])
DEMO_HOME = np.array([-0.0605, 0.0, 0.5211])


class Log:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(os.path.join(OUT, 'controller_log.txt'), 'a')
        self.t0 = time.time()

    def __call__(self, *a):
        s = f'[{time.time() - self.t0:7.1f}] ' + ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        try:
            self.f.write(s + '\n'); self.f.flush()
        except Exception:
            pass


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.CLOSE, self.OPEN = 1.0, -1.0
        self.grip = self.OPEN
        self.steps = 0
        self.over = False
        self.last_meta = {}
        self.ori_mode = None
        self.off = np.zeros(3)

    def set_frame_offset(self):
        # demos always start the execution at TCP (-0.0605, 0, 0.5211) in world frame; if the live
        # state reports a different start, assume a constant frame offset (e.g. base frame / flange)
        st = self.obs.get('state')
        if st is None:
            return
        d = st[:3] - DEMO_HOME
        if np.linalg.norm(d) > 0.03:
            self.off = d
            self.log(f'WARNING: start pose {np.round(st[:3], 4)} differs from demo home; using offset {np.round(d, 4)}')

    # ---------------- observation -----------------
    def observe(self):
        r = self.ctx.call('robomme_observe')
        m = mcpio.meta(r)
        st, path = mcpio.find_state(m)
        imgs = mcpio.images(r)
        self.obs = dict(reply=r, meta=m, state=st, state_path=path, images=imgs,
                        step_id=mcpio.find_step_id(m))
        if st is not None:
            R, mode = interpret(st[3:6])
            if mode != self.ori_mode:
                self.log(f'orientation interpretation: {mode} (state {np.round(st, 4).tolist()})')
                self.ori_mode = mode
            self.obs['R'] = R
        over, k = mcpio.episode_over(m)
        if over:
            self.log(f'observe reports episode over ({k})')
        return self.obs

    def front_rgb(self, ref=None):
        imgs = [i for i in self.obs['images'] if i.get('kind') in ('rgb', 'gray') and len(i['arr'].shape) == 3]
        if not imgs:
            return None
        lab = [i for i in imgs if 'front' in i['label'] and 'wrist' not in i['label'].split('front')[-1][:5]]
        if ref is not None and len(imgs) > 1:
            def diff(i):
                a = i['arr']
                if a.shape != ref.shape:
                    return 1e9
                return float(np.abs(a.astype(int) - ref.astype(int)).mean())
            best = min(imgs, key=diff)
            return best['arr']
        if lab:
            return lab[0]['arr']
        return imgs[0]['arr']

    def pos(self):
        return self.obs['state'][:3] - self.off

    def fingers(self):
        st = self.obs['state']
        return None if st is None else st[6:8]

    # ---------------- action -----------------
    def step(self, rows):
        if self.over:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        r = self.ctx.call('robomme_step', actions=rows)
        self.steps += len(rows)
        m = mcpio.meta(r)
        self.last_meta = m
        over, k = mcpio.episode_over(m)
        if over:
            self.over = True
            self.log(f'episode over after {self.steps} steps ({k}): ' + json.dumps(
                {kk: m.get(kk) for kk in ('episode_ended', 'task_complete', 'success', 'episode_limits') if kk in m})[:400])
            raise EpisodeOver()
        return m

    def hold(self, n, grip=None):
        g = self.grip if grip is None else grip
        self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    def set_grip(self, g, n=6):
        self.grip = g
        self.hold(n, g)
        self.observe()

    def move_to(self, target, yaw=None, speed=0.6, tol=0.004, max_iter=40, yaw_tol=np.radians(2.0), chunk=4):
        target = np.asarray(target, float)
        for it in range(max_iter):
            self.observe()
            if self.obs['state'] is None:
                self.log('move_to: no state!'); return False
            p = self.pos(); err = target - p
            R = self.obs['R']
            if yaw is not None:
                Rt = down_yaw(yaw)
            else:
                Rt = down_yaw(yaw_of(R))
            rerr = mat_to_rotvec(Rt @ R.T)
            d = np.linalg.norm(err); ra = np.linalg.norm(rerr)
            if d < tol and (yaw is None or ra < yaw_tol):
                return True
            per = speed * 0.05
            n = int(np.clip(np.floor(d / per), 1, chunk)) if d > per else 1
            nr = int(np.clip(np.floor(ra / 0.25), 1, chunk))
            n = max(n, nr) if ra > 0.25 else n
            n = min(n, chunk)
            dp = err / n / 0.05
            if np.abs(dp).max() > speed:
                dp = dp * speed / np.abs(dp).max()
            if d < 0.02:
                dp = dp * 0.8
            dr = rerr / n / 0.5
            if np.abs(dr).max() > 0.5:
                dr = dr * 0.5 / np.abs(dr).max()
            row = list(dp) + list(dr) + [self.grip]
            self.step([row] * n)
        self.observe()
        self.log(f'move_to: not converged; pos {np.round(self.pos(), 4)} target {np.round(target, 4)}')
        return False

    def calibrate_gripper(self):
        f0 = self.fingers()
        if f0 is None:
            self.log('gripper: no finger state; trusting docs (+1 closes)'); return
        self.step([[0, 0, 0, 0, 0, 0, 1.0]] * 4)
        self.observe(); f1 = self.fingers()
        self.log(f'gripper test +1: fingers {np.round(f0, 4)} -> {np.round(f1, 4)}')
        if f1.mean() < f0.mean() - 0.004:
            self.CLOSE, self.OPEN = 1.0, -1.0
        else:
            self.step([[0, 0, 0, 0, 0, 0, -1.0]] * 4)
            self.observe(); f2 = self.fingers()
            self.log(f'gripper test -1: fingers -> {np.round(f2, 4)}')
            if f2.mean() < f1.mean() - 0.004:
                self.CLOSE, self.OPEN = -1.0, 1.0
        self.log(f'gripper convention: CLOSE={self.CLOSE}')
        self.grip = self.OPEN
        self.hold(6)
        self.observe()
        self.log(f'gripper reopened: fingers {np.round(self.fingers(), 4)}')


# ---------------------------------------------------------------------------
def parse_targets(instr):
    cols = re.findall(r'hiding the (\w+) cube', instr or '')
    cols = [c.lower() for c in cols if c.lower() in COLORS]
    return cols


def localise(robot, rgb, cents, idx, log):
    """World (xy, yaw) of container idx (pixel centroid list cents) in current front image."""
    us, vs = cluster_pixels(rgb, cents, idx)
    if len(us) < 10:
        log(f'localise: only {len(us)} pixels for container {idx}')
        P = ray_plane([cents[idx][0]], [cents[idx][1]], 0.074)[0, :2] + PLANE_BIAS
        return P, 0.0, 'centroid'
    plane_xy, plane_yaw = box_from_plane(us, vs)
    sid = robot.obs.get('step_id')
    rng = np.random.default_rng(idx)
    sel = rng.choice(len(us), min(160, len(us)), replace=False)
    pts = []
    try:
        for k in range(0, len(sel), 32):
            chunk = sel[k:k + 32]
            args = dict(selections=[dict(camera='front', u=float(us[i]), v=float(vs[i])) for i in chunk])
            if sid is not None:
                args['observation_step_id'] = int(sid)
            r = robot.ctx.call('robomme_pixel_to_position', **args)
            m = mcpio.meta(r)
            got = extract_points(m)
            if k == 0 and not getattr(robot, '_p2p_logged', False):
                robot._p2p_logged = True
                log('pixel_to_position sample reply: ' + json.dumps(m)[:600])
            pts += got
    except Exception as e:
        log(f'pixel_to_position failed: {e}')
    if len(pts) >= 10:
        res = box_from_points(np.array(pts), log)
        if res is not None:
            xy, yaw, info = res
            if np.linalg.norm(xy - plane_xy) < 0.05:
                log(f'localise idx {idx}: depth xy {np.round(xy, 4)} yaw {np.degrees(yaw):.1f} {info}; plane xy {np.round(plane_xy, 4)} yaw {np.degrees(plane_yaw):.1f}')
                return xy, yaw, 'depth'
            log(f'localise: depth/plane disagree {np.round(xy, 3)} vs {np.round(plane_xy, 3)}; using plane')
    log(f'localise idx {idx}: plane xy {np.round(plane_xy, 4)} yaw {np.degrees(plane_yaw):.1f}')
    return plane_xy, plane_yaw, 'plane'


def extract_points(m):
    pts = []
    # look for list of dicts with x,y,z or 'position'/'world' triples
    for path, v in mcpio.walk(m):
        if isinstance(v, dict):
            for key in ('position', 'world', 'world_position', 'xyz', 'point', 'position_m', 'world_xyz'):
                p = v.get(key)
                if isinstance(p, list) and len(p) == 3 and all(mcpio.is_num(x) for x in p):
                    pts.append(p); break
            else:
                if all(k in v for k in ('x', 'y', 'z')) and all(mcpio.is_num(v[k]) for k in ('x', 'y', 'z')):
                    pts.append([v['x'], v['y'], v['z']])
    if not pts:
        for path, v in mcpio.walk(m):
            if isinstance(v, list) and len(v) == 3 and all(mcpio.is_num(x) for x in v):
                if 'k' not in '/'.join(path).lower()[-2:]:
                    pts.append(v)
    return pts


def detect_world(robot, rgb, N, log):
    cents = detect_n(rgb, N, 420.0, None)
    if cents is None:
        return None, None
    W = ray_plane(cents[:, 0], cents[:, 1], 0.074)[:, :2] + PLANE_BIAS
    return cents, W


def grasp(robot, xy, yaw, log):
    """Hover, align, descend, close, lift. Returns True if fingers indicate a held box."""
    cur_yaw = yaw_of(robot.obs['R'])
    # choose equivalent yaw (mod 90 deg) nearest the current gripper yaw
    k = np.round((cur_yaw - yaw) / (np.pi / 2))
    tyaw = float(yaw + k * np.pi / 2)
    log(f'grasp: xy {np.round(xy, 4)} box yaw {np.degrees(yaw):.1f} -> gripper yaw {np.degrees(tyaw):.1f} (cur {np.degrees(cur_yaw):.1f})')
    robot.set_grip(robot.OPEN, 3)
    robot.move_to([xy[0], xy[1], HOVER_Z], yaw=tyaw, speed=0.6, tol=0.004, max_iter=30)
    robot.move_to([xy[0], xy[1], GRASP_Z + 0.04], yaw=tyaw, speed=0.4, tol=0.003, max_iter=20)
    robot.move_to([xy[0], xy[1], GRASP_Z], yaw=tyaw, speed=0.2, tol=0.003, max_iter=20)
    robot.set_grip(robot.CLOSE, 8)
    f = robot.fingers()
    log(f'grasp: closed fingers {None if f is None else np.round(f, 4)} at {np.round(robot.pos(), 4)}')
    robot.move_to([xy[0], xy[1], LIFT_Z], yaw=tyaw, speed=0.3, tol=0.006, max_iter=25)
    f = robot.fingers()
    held = True if f is None else bool(f.mean() > 0.008)
    log(f'grasp: after lift fingers {None if f is None else np.round(f, 4)} pos {np.round(robot.pos(), 4)} held={held}')
    return held, tyaw


def place(robot, xy, tyaw, log):
    robot.move_to([xy[0], xy[1], PLACE_Z + 0.03], yaw=tyaw, speed=0.4, tol=0.004, max_iter=25)
    robot.move_to([xy[0], xy[1], PLACE_Z], yaw=tyaw, speed=0.15, tol=0.003, max_iter=20)
    robot.set_grip(robot.OPEN, 8)
    robot.move_to([xy[0], xy[1], 0.15], yaw=tyaw, speed=0.4, tol=0.006, max_iter=20)


def retreat_and_look(robot, log):
    robot.move_to(HOME, yaw=None, speed=0.8, tol=0.01, max_iter=20)
    robot.hold(2)
    robot.observe()


def main(ctx):
    log = Log()
    log('controller start')
    robot = Robot(ctx, log)
    try:
        run(ctx, robot, log)
    except EpisodeOver:
        log('episode ended')
    except Exception as e:
        log('FATAL: ' + repr(e)); log(traceback.format_exc())
        # keep the episode alive gracefully: nothing else to do
    log(f'controller done; steps used {robot.steps}')


def run(ctx, robot, log):
    obs = robot.observe()
    robot.set_frame_offset()
    m = obs['meta']
    log('observe meta keys: ' + json.dumps(list(m.keys()))[:500])
    log('observe meta (trunc): ' + json.dumps(m, default=str)[:2500])
    log(f"images: {[(i.get('kind'), i.get('mode'), i.get('shape'), i.get('label', '')[:60]) for i in obs['images']]}")
    log(f"state: {obs['state']} from {obs['state_path']} step_id {obs['step_id']}")
    try:
        st = ctx.call('robomme_status')
        sm = mcpio.meta(st)
        log('robomme_status (trunc): ' + json.dumps(sm, default=str)[:2500])
    except Exception as e:
        sm = {}
        log(f'robomme_status failed: {e}')
    instr = mcpio.find_instruction(m, obs['reply']) or mcpio.find_instruction(sm)
    targets = parse_targets(instr)
    log(f'instruction: {instr!r} -> targets {targets}')
    if not targets:
        targets = ['green']
        log('WARNING: no target colour parsed; defaulting to green')

    # ---------------- video ----------------
    frames = []
    obs_rgbs = [i['arr'] for i in obs['images'] if i.get('kind') == 'rgb' and len(i['arr'].shape) == 3]
    if len(obs_rgbs) > 4:
        frames = [a if a.shape[:2] == (256, 256) else np.asarray(__import__('PIL.Image').Image.fromarray(a).resize((256, 256))) for a in obs_rgbs]
        log(f'video: using {len(frames)} RGB images from observe reply')
    dirs = videomod.candidate_dirs({'m': m, 's': sm}, log)
    fframes, fsteps = videomod.load_video_files(dirs, log)
    if len(fframes) > len(frames):
        frames = fframes
    res = None
    if len(frames) >= 3:
        try:
            res = analyse_video(frames, log=log)
        except Exception as e:
            log('analyse_video failed: ' + repr(e)); log(traceback.format_exc())
    ref = frames[-1] if frames else None
    rgb = robot.front_rgb(ref)
    if rgb is None:
        log('FATAL: no front image'); return
    try:
        from PIL import Image
        Image.fromarray(rgb).save(os.path.join(OUT, 'front_start.png'))
        if frames:
            Image.fromarray(frames[0]).save(os.path.join(OUT, 'video_first.png'))
            Image.fromarray(frames[-1]).save(os.path.join(OUT, 'video_last.png'))
    except Exception:
        pass

    if res and res.get('ok'):
        N = res['n']
    else:
        N = len(white_blobs(rgb))
        N = max(3, min(4, N))
    cents, W = detect_world(robot, rgb, N, log)
    if cents is None:
        log('FATAL: no containers detected in current front image'); return
    log(f'current containers px {np.round(cents, 1).tolist()} world {np.round(W, 3).tolist()}')

    target_idx = []
    if res and res.get('ok'):
        fin = np.array(res['final'])
        # map tracked final -> current detection
        perm = assign(fin, cents)  # perm[i] = current centroid assigned to track i
        mism = np.linalg.norm(perm - fin, axis=1)
        log(f'video final vs current mismatch px {np.round(mism, 1).tolist()}')
        cur_idx = [int(np.argmin(np.linalg.norm(cents - perm[i], axis=1))) for i in range(len(fin))]
        for c in targets:
            if c in res['owner']:
                target_idx.append(cur_idx[res['owner'][c]])
            else:
                log(f'colour {c} not seen in video; guessing')
                target_idx.append(None)
    else:
        log('WARNING: no usable video -> guessing containers')
        target_idx = [None] * len(targets)
    used = set(i for i in target_idx if i is not None)
    for j, t in enumerate(target_idx):
        if t is None:
            free = [i for i in range(len(cents)) if i not in used]
            t = free[0] if free else 0
            target_idx[j] = t; used.add(t)
    log(f'targets {targets} -> container idx {target_idx}')

    # localise all targets now (arm is out of view at start)
    locs = []
    for t in target_idx:
        locs.append(localise(robot, rgb, cents, t, log))

    robot.calibrate_gripper()

    for n, (c, t) in enumerate(zip(targets, target_idx)):
        xy, yaw, how = locs[n]
        log(f'=== target {n}: {c} container idx {t} at {np.round(xy, 4)} yaw {np.degrees(yaw):.1f} ({how})')
        ok = False
        for attempt in range(3):
            held, tyaw = grasp(robot, xy, yaw, log)
            if held:
                ok = True; break
            log(f'grasp attempt {attempt} failed; reopening and re-localising')
            robot.set_grip(robot.OPEN, 6)
            robot.move_to([robot.pos()[0], robot.pos()[1], 0.15], speed=0.4, tol=0.01, max_iter=10)
            retreat_and_look(robot, log)
            rgb2 = robot.front_rgb()
            c2, W2 = detect_world(robot, rgb2, N, log)
            if c2 is not None:
                j = int(np.argmin(np.linalg.norm(W2 - xy, axis=1)))
                if np.linalg.norm(W2[j] - xy) < 0.08:
                    xy, yaw, how = localise(robot, rgb2, c2, j, log)
                    # refresh remaining targets too
                    for mth in range(n + 1, len(targets)):
                        jj = int(np.argmin(np.linalg.norm(W2 - locs[mth][0], axis=1)))
                        if np.linalg.norm(W2[jj] - locs[mth][0]) < 0.08 and jj != j:
                            locs[mth] = localise(robot, rgb2, c2, jj, log)
        if not ok:
            log(f'target {c}: all grasp attempts failed')
        if n < len(targets) - 1:
            # put the container back where it was, release, look again
            place(robot, xy, tyaw, log)
            retreat_and_look(robot, log)
            rgb2 = robot.front_rgb()
            c2, W2 = detect_world(robot, rgb2, N, log)
            if c2 is not None:
                for mth in range(n + 1, len(targets)):
                    jj = int(np.argmin(np.linalg.norm(W2 - locs[mth][0], axis=1)))
                    dist = np.linalg.norm(W2[jj] - locs[mth][0])
                    log(f're-detect target {mth}: nearest container {jj} at dist {dist:.3f}')
                    if dist < 0.06:
                        locs[mth] = localise(robot, rgb2, c2, jj, log)
    # final: hold the last container up and wait for the episode to register success
    log('final hold')
    for _ in range(6):
        robot.hold(5)
    robot.observe()
    log(f'final state {np.round(robot.obs["state"], 4).tolist() if robot.obs["state"] is not None else None}')
