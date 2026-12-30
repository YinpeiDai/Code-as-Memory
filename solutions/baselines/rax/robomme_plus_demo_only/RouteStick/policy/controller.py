"""RouteStick controller v2: read the conditioning video, infer the stick route, redo it on
the current (possibly shifted / rotated / rescaled) layout.

Pipeline
1. Observe; parse tcp (proprio) and the current front image; find the video frames.
2. Targets: five white discs found in the first video frame (demo layout) and in the current
   observation (execution layout), both by RGB + ray-plane on the fixed front camera.
3. Per video frame: red visited-target marker -> target index; masked CNN -> tcp pixel -> xy.
4. Exhaustive timing search + DP over routes (start target, per move direction and side).
5. Execute: lift/translate above the start target, descend, then for each move wait for the
   next board to be at rest, follow the template arc at z=0.07 and dwell at the target.
Never raises: every stage has a fallback and everything is logged to /workspace/output.
"""
import json, os, sys, time, traceback, glob
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import io_utils as U
import cnn2
import percep
import route2

OUT = '/workspace/output'
DEMO_ROOTS = ['/workspace/runtime/demonstrations']
FRAME_ROOTS = [p for p in os.environ.get('RS_FRAME_ROOTS', '/workspace/runtime/autonomous_controller/runs').split(':') if p]
POS_SCALE = 0.05
GRIP = -1.0
LOG_PATH = os.path.join(OUT, 'routestick_log.txt')
T0 = time.time()


def log(*a):
    s = ' '.join(str(x) for x in a)
    line = f'[{time.time() - T0:7.1f}s] {s}'
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(LOG_PATH, 'a') as fh:
            fh.write(line + '\n')
    except Exception:
        pass


def dump_json(name, obj):
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, name), 'w') as fh:
            json.dump(obj, fh, indent=1, default=str)
    except Exception as e:
        log('dump failed', name, e)


def strip_reply(reply):
    try:
        r = dict(reply)
        r['content'] = [({k: (v if k != 'data' else f'<{len(v)} b64 chars>') for k, v in b.items()}) for b in reply.get('content', [])]
        return r
    except Exception:
        return str(reply)[:2000]


class Robot:
    """Robot I/O with defensive state parsing.

    State frame: whatever frame the reply's tcp is in (`state`). World frame: the
    demonstrations' frame (CNN outputs). world = state - offset.
    Control model: state delta per step = A @ command_xy (A estimated by a calibration move).
    """
    def __init__(self, ctx):
        self.ctx = ctx
        self.tcp = None          # last measured state-frame tcp xyz
        self.tcp_paths = None    # paths of (x, y, z) leaves once calibrated
        self.est = None          # state-frame estimate (measured or predicted)
        self.offset = np.zeros(2)
        self.A = np.eye(2) * POS_SCALE
        self.Ainv = np.linalg.inv(self.A)
        self.ended = False
        self.complete = False
        self.steps = 0
        self.last_js = {}
        self.n_calls = 0
        self.remaining = None
        self.measure_src = None
        self.cnn_tf = 'id'
        self.use_cnn_feedback = False

    # ---- parsing
    def _tcp_from_js(self, js):
        if self.tcp_paths is not None:
            try:
                return np.array([float(U.get_path(js, q)) for q in self.tcp_paths])
            except Exception:
                pass
        tcp, path = U.parse_tcp(js)
        return tcp

    def _flags(self, js):
        e, k = U.episode_ended(js)
        if U.task_complete(js):
            self.complete = True
        if e:
            self.ended = True
        for p, v in U.find_key_paths(js, lambda k, v: isinstance(k, str) and 'remaining' in k.lower() and isinstance(v, (int, float)) and not isinstance(v, bool)):
            self.remaining = v
            break

    def _absorb(self, reply, js, allow_observe=True):
        self.last_js = js
        self._flags(js)
        tcp = self._tcp_from_js(js)
        if tcp is None and allow_observe and not self.ended:
            try:
                r2 = self.ctx.call('plus_observe'); self.n_calls += 1
                j2 = U.text_json(r2); self._flags(j2)
                tcp = self._tcp_from_js(j2)
                if tcp is None:
                    reply = r2
                else:
                    self.last_js = j2
            except Exception as e:
                log('observe after step failed', e)
        if tcp is not None:
            self.tcp = tcp; self.est = tcp.copy(); self.measure_src = 'proprio'
            return True
        self.measure_src = 'openloop'
        return False

    def observe(self):
        reply = self.ctx.call('plus_observe')
        self.n_calls += 1
        js = U.text_json(reply)
        self._absorb(reply, js, allow_observe=False)
        return reply, js

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        pred = None
        if self.est is not None:
            pred = self.est.copy()
            for r in rows:
                pred[:2] += self.A @ np.array(r[:2])
                pred[2] += POS_SCALE * r[2]
        reply = self.ctx.call('plus_step', actions=rows)
        self.n_calls += 1
        self.steps += len(rows)
        js = U.text_json(reply)
        if pred is not None:
            self.est = pred  # prediction; replaced/blended by a measurement below
        self._absorb(reply, js)
        return reply, js

    def pos(self):
        return self.est

    def world_xy(self):
        return None if self.est is None else self.est[:2] - self.offset

    # ---- calibration of state leaves and control gain
    def calibrate(self, js0):
        """Small +x, +y, back moves; find which numeric leaves follow them."""
        try:
            L0 = U.flatten_numeric(js0)
            r1, j1 = self._raw_step([[0.2, 0, 0, 0, 0, 0, GRIP]])
            L1 = U.flatten_numeric(j1)
            r2, j2 = self._raw_step([[0, 0.2, 0, 0, 0, 0, GRIP]])
            L2 = U.flatten_numeric(j2)
            r3, j3 = self._raw_step([[-0.2, -0.2, 0, 0, 0, 0, GRIP]])
            L3 = U.flatten_numeric(j3)
            common = [k for k in L0 if k in L1 and k in L2]
            dx = {k: L1[k] - L0[k] for k in common}
            dy = {k: L2[k] - L1[k] for k in common}
            xs = [k for k in common if 0.003 < abs(dx[k]) < 0.03 and abs(dy[k]) < 0.4 * abs(dx[k]) and not U.bad_path(k)]
            ys = [k for k in common if 0.003 < abs(dy[k]) < 0.03 and abs(dx[k]) < 0.4 * abs(dy[k]) and not U.bad_path(k)]
            xs.sort(key=lambda k: -U.path_score(k)); ys.sort(key=lambda k: -U.path_score(k))
            pair = None
            _, ppath = U.parse_tcp(js0)
            if ppath is not None:
                kx, ky, kz = tuple(ppath) + (0,), tuple(ppath) + (1,), tuple(ppath) + (2,)
                if kx in xs and ky in ys:
                    pair = (kx, ky, kz)
            for kx in ([] if pair else xs):
                if isinstance(kx[-1], int):
                    ky = kx[:-1] + (kx[-1] + 1,)
                    kz = kx[:-1] + (kx[-1] + 2,)
                    if ky in ys and kz in L0:
                        pair = (kx, ky, kz); break
            if pair is None and xs and ys:
                kx, ky = xs[0], ys[0]
                kz = kx[:-1] + (kx[-1] + 2,) if isinstance(kx[-1], int) else None
                pair = (kx, ky, kz if kz in L0 else None)
            log('[calib] x-cands', xs[:5], 'y-cands', ys[:5], 'chosen', pair)
            if pair is None:
                return False
            kx, ky, kz = pair
            A = np.array([[dx[kx], dy[kx]], [dx[ky], dy[ky]]]) / 0.2
            gain = np.diag(A) / POS_SCALE
            log('[calib] A/POS_SCALE =', np.round(A / POS_SCALE, 3).tolist())
            if np.all(np.abs(gain) > 0.25) and np.all(np.abs(gain) < 1.6) and abs(np.linalg.det(A)) > 1e-8:
                self.A = A; self.Ainv = np.linalg.inv(A)
            if kz is not None:
                self.tcp_paths = (kx, ky, kz)
                L = L3 if all(k in L3 for k in self.tcp_paths) else L2
                self.tcp = np.array([L[k] for k in self.tcp_paths]); self.est = self.tcp.copy()
            return True
        except Exception as e:
            log('[calib] failed', e, traceback.format_exc())
            return False

    def _raw_step(self, rows):
        reply = self.ctx.call('plus_step', actions=rows)
        self.n_calls += 1; self.steps += len(rows)
        js = U.text_json(reply); self._flags(js)
        if not U.flatten_numeric(js) or self._tcp_from_js(js) is None:
            try:
                r2 = self.ctx.call('plus_observe'); self.n_calls += 1
                j2 = U.text_json(r2)
                if len(U.flatten_numeric(j2)) >= len(U.flatten_numeric(js)):
                    js = j2
            except Exception:
                pass
        self.last_js = js
        return reply, js


def _disk_frames(roots):
    frames = []; src = 'none'
    # (a) disk
    try:
        files = U.discover_video_files(roots=roots, log=log)
        mans = U.read_manifests(roots=roots)
        for p, m in mans[:5]:
            dump_json('manifest_' + str(abs(hash(p)) % 10000) + '.json', {'path': p, 'manifest': m if len(json.dumps(m, default=str)) < 200000 else 'big'})
        log('[frames] manifests:', [p for p, _ in mans][:10])
        try:
            U.apply_meta(files, U.manifest_meta(mans))
        except Exception as e:
            log('[frames] manifest meta failed', e)
        names = sorted(set(f['path'] for f in files))
        log('[frames] sample files:', names[:6], '...', names[-6:])
        demo = [f for f in files if f['tag'] in ('demo', 'video', 'condition', 'reset')]
        if not demo:
            # untagged: use every file that is not explicitly an exec frame
            demo = [f for f in files if f['tag'] != 'exec']
        # prefer camera-labelled front frames; else classify by appearance
        imgs = []
        for f in demo:
            if f['camera'] == 'wrist':
                continue
            try:
                a = np.array(U.Image.open(f['path']).convert('RGB'))
            except Exception:
                continue
            if not U.is_rgb256(a):
                continue
            if f['camera'] is None and not U.looks_front(a):
                continue
            imgs.append((f, a))
        if imgs:
            # choose the run dir with most frames (only our own run should exist)
            from collections import Counter
            root_of = lambda p: p.split('/frames/')[0] if '/frames/' in p else os.path.dirname(p)
            cnt = Counter(root_of(f['path']) for f, _ in imgs)
            best_root = max(cnt, key=lambda r: (cnt[r], max(f['mtime'] for f, _ in imgs if root_of(f['path']) == r)))
            imgs = [(f, a) for f, a in imgs if root_of(f['path']) == best_root]
            # within the run, keep the sequence directory holding the most frames (the video)
            cnt_d = Counter(f['dir'] for f, _ in imgs)
            if len(cnt_d) > 1:
                log('[frames] sequence dirs:', dict(cnt_d))
                best_dir = max(cnt_d, key=lambda d: (cnt_d[d], -min(f['mtime'] for f, _ in imgs if f['dir'] == d)))
                imgs = [(f, a) for f, a in imgs if f['dir'] == best_dir]
            # de-duplicate identical step numbers
            def key(fa):
                f = fa[0]
                return (f['frame'] if f['frame'] is not None else 10 ** 9, f['step'] if f['step'] is not None else 10 ** 9, f['name'])
            imgs.sort(key=key)
            seen = set(); uniq = []
            for f, a in imgs:
                k = (f['frame'], f['step'], f['name']) if f['frame'] is not None or f['step'] is not None else f['path']
                if k in seen:
                    continue
                seen.add(k); uniq.append((f, a))
            imgs = uniq
            steps = [f['step'] for f, _ in imgs]
            if all(s is not None for s in steps) and len(set(steps)) == len(steps):
                frames = [(float(s), a) for s, (f, a) in zip(steps, imgs)]
                src = 'disk-steps'
            else:
                frames = [(float(i), a) for i, (f, a) in enumerate(imgs)]
                src = 'disk-index'
            log(f'[frames] found {len(frames)} disk frames from {best_root} ({src})')
    except Exception as e:
        log('[frames] disk discovery failed', e, traceback.format_exc())
    return frames, src


def collect_video_frames(obs_reply, current_front):
    """Return list of (time, image) for front conditioning-video frames, and a source label."""
    frames, src = _disk_frames(FRAME_ROOTS)
    if not frames:
        alt = [r for r in DEMO_ROOTS if os.path.isdir(r)]
        if alt:
            log('[frames] no run frames; trying', alt)
            frames, src = _disk_frames(alt)
    disk = (frames, src) if frames else ([], 'none')
    # (b) extra images in the observe reply
    try:
        ims = [a for _, a, _ in U.image_blocks(obs_reply) if U.is_rgb256(a)]
        fronts = [a[..., :3] for a in ims if U.looks_front(a)]
        if len(fronts) > 2 and len(fronts) > len(disk[0]):
            log(f'[frames] using {len(fronts)} front images from observe reply (disk had {len(disk[0])})')
            return [(float(i), a) for i, a in enumerate(fronts)], 'reply-index'
    except Exception as e:
        log('[frames] reply parse failed', e)
    log(f'[frames] using {len(disk[0])} disk frames ({disk[1]})')
    return disk


def pick_current_front(obs_reply, quiet=False):
    ims = U.image_blocks(obs_reply)
    rgb = [(i, a[..., :3], m) for i, a, m in ims if U.is_rgb256(a)]
    if not quiet:
        log('[obs] image blocks:', [(i, a.shape, str(a.dtype), m) for i, a, m in ims][:8])
    fr = [a for i, a, m in rgb if U.looks_front(a)]
    if fr:
        return fr[0]
    return rgb[0][1] if rgb else None




# ----------------------------------------------------------------------------- v2 logic
WORLD_START = np.array([-0.0605, 0.0, 0.4745])  # reset pose in all demonstrations (world frame)
Z_ROUTE = 0.07       # demonstrated drawing height of the tcp
Z_SAFE = 0.25        # transit height (stick tip stays above the 0.13 m boards)
PERP_ABS = 0.62 * 0.16  # demonstrated arc amplitude (m); kept absolute on rescaled layouts
DWELL = 18           # steps resting on each target (activation)
PATH_SPACING = 0.0075


def world(robot):
    return None if robot.est is None else robot.est - robot.off3


def frame_observations(frames, tg_demo):
    """frames: list of (t, img). Returns list of dict(t, mk, xy) and the background."""
    ds = []
    for _, a in frames:
        try:
            ds.append(cnn2.downsample(a))
        except Exception:
            ds.append(None)
    good = [d for d in ds if d is not None]
    bg = cnn2.background(good) if len(good) >= 3 else None
    obs = []
    for (t, a), d in zip(frames, ds):
        mk = None; xy = None
        try:
            mk = percep.marker_index(a, tg_demo)
        except Exception as e:
            log('marker failed', e)
        try:
            if bg is not None and d is not None:
                uv = cnn2.predict_px(d, bg)
                xy = percep.px_to_world(uv[0], uv[1], Z_ROUTE)[:2]
        except Exception as e:
            log('cnn failed', e)
        obs.append(dict(t=float(t), mk=mk, xy=xy))
    return obs


def run_inference(obs, tg_demo, S0, L_known, src):
    """Returns best result dict (or None) and the candidate list."""
    if len(obs) < 2:
        return None, []
    if src == 'disk-steps' or src == 'given':
        sp = float(np.median(np.diff([o['t'] for o in obs])))
        res = route2.infer(tg_demo, S0, obs, L=L_known,
                           L_range=(obs[-1]['t'] + 1, obs[-1]['t'] + max(sp, 2)))
        return (res[0] if res else None), res
    # index-only frames: search the step spacing
    best = None; allres = []
    idx = np.array([o['t'] for o in obs])
    for dt in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 38, 40, 42, 45, 47, 50]:
        o2 = [dict(o, t=float(i * dt)) for i, o in zip(idx, obs)]
        if o2[-1]['t'] < 120 or o2[-1]['t'] > 1100:
            continue
        Lk = None if L_known is None else L_known * dt
        res = route2.infer(tg_demo, S0, o2, L=Lk, L_range=(o2[-1]['t'] + 1, o2[-1]['t'] + dt))
        if res:
            log(f'[infer] dt={dt} best cost {res[0]["cost"]:.1f} M={res[0]["M"]}')
            if best is None or res[0]['cost'] < best[0]['cost']:
                best = res
    if best is None:
        return None, []
    return best[0], best


def arc_points(A, B, side, spacing=PATH_SPACING):
    A = np.asarray(A, float); B = np.asarray(B, float)
    L = np.linalg.norm(B - A); u = (B - A) / max(L, 1e-9); n = route2.perp(u)
    T = route2.TEMPLATE
    P = A[None] + L * T[:, :1] * u[None] + (PERP_ABS / 0.62) * T[:, 1:2] * side * n[None]
    P[-1] = B
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    Lc = np.concatenate([[0], np.cumsum(seg)])
    k = max(2, int(np.ceil(Lc[-1] / spacing)))
    q = np.linspace(0, Lc[-1], k + 1)[1:]
    return np.stack([np.interp(q, Lc, P[:, 0]), np.interp(q, Lc, P[:, 1])], 1)


def follow(robot, pts_xyz, chunk=3, max_steps=10 ** 6):
    """Follow world-frame xyz points, one per step, with measured-pose feedback per chunk."""
    j = 0; n = len(pts_xyz); errs = []
    start_steps = robot.steps
    while j < n and not robot.ended and robot.steps - start_steps < max_steps:
        cur = world(robot)
        if cur is None:
            break
        pred = cur.copy(); rows = []
        for _ in range(chunk):
            if j >= n:
                break
            tgt = pts_xyz[j]
            c = robot.Ainv @ (tgt[:2] - pred[:2])
            dz = (tgt[2] - pred[2]) / POS_SCALE
            vec = np.array([c[0], c[1], dz]); m = np.max(np.abs(vec))
            if m > 1.0:
                vec = vec / m
            rows.append([vec[0], vec[1], vec[2], 0, 0, 0, GRIP])
            pred[:2] = pred[:2] + robot.A @ vec[:2]; pred[2] += POS_SCALE * vec[2]
            if np.linalg.norm(tgt - pred) < 0.004 or m <= 1.0:
                j += 1
        robot.step(rows)
        w = world(robot)
        if w is not None and j > 0:
            errs.append(float(np.linalg.norm(w - pts_xyz[min(j, n) - 1])))
    return errs


def settle(robot, target, tol=0.004, max_iter=10):
    for _ in range(max_iter):
        w = world(robot)
        if robot.ended or w is None:
            return
        e = np.asarray(target) - w
        if np.linalg.norm(e) < tol:
            return
        c = robot.Ainv @ e[:2]; dz = e[2] / POS_SCALE
        vec = np.clip(np.array([c[0], c[1], dz]), -0.5, 0.5)
        robot.step([[vec[0], vec[1], vec[2], 0, 0, 0, GRIP]])


def line_to(robot, target, max_d=0.02):
    w = world(robot)
    if w is None:
        return
    target = np.asarray(target, float)
    d = np.linalg.norm(target - w); k = max(1, int(np.ceil(d / max_d)))
    pts = np.array([w + (target - w) * (i + 1) / k for i in range(k)])
    follow(robot, pts)
    settle(robot, target, tol=0.005)


def dwell(robot, n):
    left = n
    while left > 0 and not robot.ended:
        k = min(left, 6)
        robot.step([[0, 0, 0, 0, 0, 0, GRIP]] * k); left -= k


def current_front(robot):
    try:
        reply, js = robot.observe()
        return pick_current_front(reply, quiet=True)
    except Exception as e:
        log('observe failed', e)
        return None


def wait_for_board(robot, ref, label, max_wait=170):
    """Wait while the board's resting footprint shows table (board displaced)."""
    if ref is None or ref.get('n', 0) < 15:
        return
    waited = 0; calm = 0; hist = []
    while waited < max_wait and not robot.ended:
        img = current_front(robot)
        if img is None:
            return
        fr = percep.board_moved_frac(img, ref); hist.append(round(fr, 2))
        if fr < 0.04:
            calm += 1
            if calm >= (1 if waited == 0 else 2):
                break
        else:
            calm = 0
        dwell(robot, 5); waited += 5
    if waited:
        log(f'[board] {label}: waited {waited} steps, moved-frac history {hist}')


def execute(robot, tg_exec, k0, route, board_refs, budget=None):
    ks = route2.route_targets(k0, route)
    if min(ks) < 0 or max(ks) >= len(tg_exec):
        log('[exec] route leaves the target range', ks); return
    dw = DWELL
    if budget is not None:
        need = 60 + len(route) * (45 + dw)
        if need > budget:
            dw = int(max(6, dw - (need - budget) / max(1, len(route))))
            log(f'[exec] budget {budget} tight (need {need}); dwell -> {dw}')
    w = world(robot)
    log('[exec] start world pose', None if w is None else np.round(w, 4).tolist())
    S = np.asarray(tg_exec[k0], float)
    # transit: rise to the safe height if below it, glide to above the start target, descend
    if w is not None and w[2] < Z_SAFE - 0.01:
        line_to(robot, np.array([w[0], w[1], Z_SAFE]))
    line_to(robot, np.array([S[0], S[1], Z_SAFE]))
    line_to(robot, np.array([S[0], S[1], Z_ROUTE]), max_d=0.015)
    log(f'[exec] at start target {k0}: world {np.round(world(robot), 4).tolist()} steps={robot.steps}')
    dwell(robot, dw)
    for i, (d, s) in enumerate(route):
        if robot.ended:
            break
        ka, kb = ks[i], ks[i + 1]
        b = min(ka, kb)
        wait_for_board(robot, board_refs.get(b), f'board {b} before move {i}')
        pts = arc_points(tg_exec[ka], tg_exec[kb], s)
        pts3 = np.concatenate([pts, np.full((len(pts), 1), Z_ROUTE)], 1)
        errs = follow(robot, pts3)
        settle(robot, np.array([tg_exec[kb][0], tg_exec[kb][1], Z_ROUTE]))
        w = world(robot)
        log(f'[exec] move {i}: {ka}->{kb} side {s:+d} pts={len(pts)} max_err={max(errs) if errs else -1:.4f} '
            f'end_err={np.linalg.norm(w[:2] - tg_exec[kb]) if w is not None else -1:.4f} steps={robot.steps} ended={robot.ended}')
        dwell(robot, dw)
    # stay on the final target until the episode ends (bounded)
    extra = 0
    while not robot.ended and extra < 60:
        dwell(robot, 6); extra += 6
    log(f'[exec] done steps={robot.steps} ended={robot.ended} complete={robot.complete}')


def main(ctx):
    log('RouteStick controller v2 start')
    robot = Robot(ctx)
    robot.off3 = np.zeros(3)
    budget = None
    try:
        st = ctx.call('plus_status'); dump_json('status.json', strip_reply(st))
        sj = U.text_json(st)
        log('[status]', json.dumps(sj, default=str)[:3000])
        robot._flags(sj); budget = robot.remaining
    except Exception as e:
        log('status failed', e); sj = {}
    try:
        obs_reply, js = robot.observe()
        dump_json('observe0.json', strip_reply(obs_reply))
        log('[obs] json head:', json.dumps(js, default=str)[:3000])
    except Exception as e:
        log('observe failed', e, traceback.format_exc()); obs_reply, js = {}, {}
    log('[obs] parsed tcp:', robot.tcp, U.parse_tcp(js)[1])
    cur_front = None
    try:
        cur_front = pick_current_front(obs_reply)
    except Exception as e:
        log('front pick failed', e)

    # --- video frames (read before any motion so only reset frames exist)
    frames, src = [], 'none'
    try:
        frames, src = collect_video_frames(obs_reply, cur_front)
    except Exception as e:
        log('frame collection failed', e, traceback.format_exc())

    # --- trailing frame = execution start (current observation): gives the video length
    L_known = None
    try:
        if len(frames) >= 3 and cur_front is not None:
            chg = lambda a: float(np.mean(np.abs(a[..., :3].astype(int) - cur_front[..., :3].astype(int)).max(-1) > 40))
            dlast = chg(frames[-1][1])
            log(f'[frames] changed-pixel fraction last-vs-current={dlast:.4f}')
            if dlast < 0.008:
                L_known = frames[-1][0]
                frames = frames[:-1]
                log('[frames] dropped trailing frame (execution start); L =', L_known)
    except Exception as e:
        log('trailing-frame check failed', e)

    # --- calibration wiggle (state leaves + gain), at the safe start height
    tcp0 = robot.tcp.copy() if robot.tcp is not None else None
    try:
        ok = robot.calibrate(js)
        log('[calib] ok=%s tcp=%s paths=%s A=%s' % (ok, robot.tcp, robot.tcp_paths, np.round(robot.A, 4).tolist()))
        robot.observe()
    except Exception as e:
        log('calibration failed', e, traceback.format_exc())
    if tcp0 is None and robot.tcp is not None:
        tcp0 = robot.tcp.copy()
    if tcp0 is not None:
        off = np.asarray(tcp0, float) - WORLD_START
        if np.linalg.norm(off[:2]) < 0.05 and abs(off[2]) < 0.05:
            off = np.zeros(3)
        elif np.linalg.norm(off[:2] - np.array([0.615, 0])) < 0.05 and abs(off[2]) < 0.05:
            off = np.array([0.615, 0.0, 0.0])
        robot.off3 = off
        log('[frame] state - world offset =', np.round(off, 4).tolist())
    else:
        log('[warn] no proprio; open loop from the nominal start pose')
        robot.est = WORLD_START.copy()

    # --- targets: execution layout (current image) and demo layout (first video frames)
    tg_exec = None; tg_demo = None
    try:
        if cur_front is not None:
            tg_exec, pts = percep.find_targets(cur_front)
            log('[scene] exec targets', None if tg_exec is None else np.round(tg_exec, 4).tolist(), 'raw', np.round(pts, 3).tolist())
    except Exception as e:
        log('exec targets failed', e, traceback.format_exc())
    for t, a in frames[:6]:
        try:
            tg_demo, pts = percep.find_targets(a)
            if tg_demo is not None:
                log(f'[scene] demo targets from frame t={t}', np.round(tg_demo, 4).tolist())
                break
        except Exception as e:
            log('demo targets failed', e)
    if tg_demo is None and tg_exec is not None:
        log('[warn] demo targets not found; using exec targets for inference')
        tg_demo = tg_exec
    if tg_exec is None and tg_demo is not None:
        log('[warn] exec targets not found; using demo targets')
        tg_exec = tg_demo

    # --- infer route
    best = None
    try:
        if tg_demo is not None and frames:
            obs = frame_observations(frames, tg_demo)
            for o in obs:
                log(f"   t={o['t']:6.1f} mk={o['mk']} xy={None if o['xy'] is None else np.round(o['xy'], 3).tolist()}")
            best, res = run_inference(obs, tg_demo, WORLD_START[:2], L_known, src)
            for r in route2.summarize(res, 6):
                log(f"[infer] cand cost={r['cost']:.1f} D={r['D']} T={r['T']} M={r['M']} k0={r['k0']} route={r['route']}")
            dump_json('inference.json', dict(obs=[dict(t=o['t'], mk=o['mk'], xy=None if o['xy'] is None else list(map(float, o['xy']))) for o in obs],
                                             best=best, src=src, L=L_known,
                                             tg_demo=np.asarray(tg_demo).tolist(), tg_exec=None if tg_exec is None else np.asarray(tg_exec).tolist()))
    except Exception as e:
        log('inference failed', e, traceback.format_exc())
    if best is None:
        log('[fallback] no route inferred; one move from the middle target')
        best = dict(k0=2, route=[(1, 1)])
    if tg_exec is None:
        log('[fatal] no targets found; nothing sensible to execute')
        return

    # --- board references (resting footprints) in the execution layout
    refs = {}
    try:
        if cur_front is not None:
            for b in range(len(tg_exec) - 1):
                refs[b] = percep.board_ref(cur_front, tg_exec[b], tg_exec[b + 1])
            log('[scene] board ref pixels', {b: r['n'] for b, r in refs.items()})
    except Exception as e:
        log('board refs failed', e)

    try:
        if robot.remaining is not None:
            budget = robot.remaining
        execute(robot, np.asarray(tg_exec, float), int(best['k0']), [tuple(x) for x in best['route']], refs, budget)
    except Exception as e:
        log('execution failed', e, traceback.format_exc())
    log(f'controller finished: steps={robot.steps} calls={robot.n_calls} ended={robot.ended} complete={robot.complete}')
