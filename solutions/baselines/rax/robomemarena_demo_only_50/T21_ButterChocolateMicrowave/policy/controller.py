"""T21 ButterChocolateMicrowave controller.

Strategy (from 50 expert demonstrations; scripted expert, identical timing):
  1. Localise the microwave handle (H) and chocolate grasp point (C) from the first
     agentview depth via arena_pixel_to_position samples + regression calibrated on demos.
  2. Pick the nearest demonstration in (H, C).
  3. Replay its actions with (a) a feed-forward term that shifts the trajectory by
     dH during microwave phases / dC during chocolate phases (linear plant model fitted
     on demos), and (b) PD feedback on measured TCP vs the shifted demo TCP.
  4. If the episode has not ended when the demo actions run out, push a little further
     into the microwave, then release.
"""
import json
import math
import os
import time

import mathx
import mcpparse as mp
import percep
import rgbpercep

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = '/workspace/output'

# Linear per-axis plant model of TCP velocity (fitted on demos):
# v_i = a1 v_{i-1} + a2 v_{i-2} + b1 u_i + b2 u_{i-1},  u in metres (= 0.05 * action)
MODEL = [(1.3736, -0.4656, 0.0737, -0.0521), (1.2566, -0.419, 0.1076, -0.0656), (1.2111, -0.4071, 0.1081, -0.0576)]
KP, KD, KR = 1.0, 1.0, 0.3
# Shift schedule keyframes: (frame, which) with 0 = none (butter is fixed), 1 = microwave dH, 2 = chocolate dC
KF = [(0, 0), (35, 1), (125, 1), (165, 0), (260, 0), (330, 1), (470, 1), (540, 2), (640, 2), (700, 1), (10 ** 6, 1)]
WALL_LIMIT = 4500.0
T_START = time.time()

_logf = None


def log(**kw):
    global _logf
    kw['t'] = round(time.time() - T_START, 2)
    line = json.dumps(kw, default=str)
    print(line)
    try:
        if _logf is None:
            os.makedirs(OUT, exist_ok=True)
            _logf = open(os.path.join(OUT, 'bcm_log.jsonl'), 'a')
        _logf.write(line + '\n'); _logf.flush()
    except Exception:
        pass


def sched(t, dH, dC):
    vals = {0: [0.0, 0.0, 0.0], 1: dH, 2: dC}
    for (t0, k0), (t1, k1) in zip(KF, KF[1:]):
        if t0 <= t <= t1:
            a = (t - t0) / float(t1 - t0) if t1 > t0 else 1.0
            a = 0.5 - 0.5 * math.cos(math.pi * min(1.0, a))
            return [vals[k0][i] * (1 - a) + vals[k1][i] * a for i in range(3)]
    return list(dH)


def feedforward(S):
    """Action-unit input that shifts the trajectory by S(t) under MODEL."""
    n = len(S)
    U = [[0.0] * 3 for _ in range(n)]
    for ax in range(3):
        a1, a2, b1, b2 = MODEL[ax]
        ds = [S[min(i + 1, n - 1)][ax] - S[i][ax] for i in range(n)]
        prev = 0.0
        for i in range(n):
            u = (ds[i] - a1 * (ds[i - 1] if i > 0 else 0) - a2 * (ds[i - 2] if i > 1 else 0) - b2 * prev) / b1
            U[i][ax] = u / 0.05
            prev = u
    return U


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.ended = False
        self.steps = 0
        self.call_times = []
        self.first_logged = set()

    def _raw_log(self, name, res):
        if name in self.first_logged:
            return
        self.first_logged.add(name)
        try:
            txt = [b.get('text', '')[:4000] for b in res.get('content', []) if b.get('type') == 'text']
            sc = res.get('structuredContent')
            log(ev='raw', tool=name, text=txt, structured=(json.dumps(sc)[:4000] if sc is not None else None),
                types=[b.get('type') for b in res.get('content', [])])
        except Exception as e:
            log(ev='rawlog_err', err=repr(e))

    def call(self, name, **kw):
        t0 = time.time()
        res = self.ctx.call(name, **kw)
        self.call_times.append((name, time.time() - t0))
        self._raw_log(name, res)
        return res

    def check_end(self, objs):
        e = mp.find_bool(objs, ['episode_ended', 'done', 'terminated', 'truncated'])
        c = mp.find_bool(objs, ['task_complete', 'success', 'task_success'])
        if e or c:
            self.ended = True
        return c

    def observe(self):
        res = self.call('arena_observe')
        self.last_obs_raw = res
        objs = mp.payloads(res)
        self.check_end(objs)
        return objs

    def step(self, rows):
        rows = [[mathx.clip(float(x)) for x in r] for r in rows]
        res = self.call('arena_step', actions=rows)
        self.steps += len(rows)
        objs = mp.payloads(res)
        comp = self.check_end(objs)
        return objs, comp


def step_time(robot):
    ts = [d for n, d in robot.call_times[-20:] if n == 'arena_step']
    return sum(ts) / len(ts) if ts else 1.0


def localise(robot, objs, calib):
    sid = mp.find_key(objs, ['step_id', 'observation_step_id'])
    if not isinstance(sid, int):
        sid = mp.find_key(objs, ['step'])
    if not isinstance(sid, int):
        sid = 0

    def sample(pix):
        pts = []
        for i in range(0, len(pix), 32):
            sel = [{'camera': 'agentview', 'u': float(u), 'v': float(v)} for u, v in pix[i:i + 32]]
            try:
                r = robot.call('arena_pixel_to_position', observation_step_id=sid, selections=sel, depth_window_radius=0)
                p = mp.find_points(mp.payloads(r), len(sel))
            except Exception as e:
                log(ev='p2p_err', err=repr(e)[:500])
                p = None
            pts.extend(p if p else [None] * len(sel))
        return pts

    H = C = None
    try:
        f = percep.mw_features(sample(percep.MW_PIX))
        log(ev='mw_feat', f=f)
        if f:
            H = percep.apply(calib['coef_H'], f)
    except Exception as e:
        log(ev='mw_err', err=repr(e)[:500])
    try:
        g = percep.ch_features(sample(percep.CH_PIX))
        log(ev='ch_feat', f=g)
        if g:
            C = percep.apply(calib['coef_C'], g)
    except Exception as e:
        log(ev='ch_err', err=repr(e)[:500])

    def ok(P, lo, hi, m):
        return P is not None and all(lo[i] - m <= P[i] <= hi[i] + m for i in range(2))
    Hok = ok(H, calib['Hmin'], calib['Hmax'], 0.03)
    Cok = ok(C, calib['Cmin'], calib['Cmax'], 0.03)
    # RGB pixel-space fallback / cross-check
    Hr = Cr = None
    try:
        imgs = rgbpercep.images_from(getattr(robot, 'last_obs_raw', {}) or {})
        best = rgbpercep.pick_agentview(imgs, calib['thumb'])
        log(ev='rgb_pick', n_imgs=len(imgs), mad=(best[0] if best else None))
        if best and best[0] < 25:
            mwf, chf = rgbpercep.features(best[1])
            log(ev='rgb_feat', mw=mwf, ch=chf)
            if mwf:
                Hr = percep.apply(calib['coef_rgb_H'], mwf)
            if chf:
                Cr = percep.apply(calib['coef_rgb_C'], chf)
    except Exception as e:
        log(ev='rgb_err', err=repr(e)[:500])
    log(ev='rgb_est', Hr=Hr, Cr=Cr)
    if not Hok and ok(Hr, calib['Hmin'], calib['Hmax'], 0.03):
        H, Hok = Hr, True
        log(ev='use_rgb_H')
    if not Cok and ok(Cr, calib['Cmin'], calib['Cmax'], 0.03):
        C, Cok = Cr, True
        log(ev='use_rgb_C')
    log(ev='localise', sid=sid, H=H, C=C, Hok=Hok, Cok=Cok)
    if not Hok:
        H = calib['Hmean']
    if not Cok:
        C = calib['Cmean']
    return H, C, Hok, Cok


def main(ctx):
    log(ev='start')
    robot = Robot(ctx)
    calib = json.load(open(os.path.join(HERE, 'calib.json')))
    demos = json.load(open(os.path.join(HERE, 'demos.json')))['demos']
    try:
        st = robot.call('arena_status')
        log(ev='status', p=mp.payloads(st))
    except Exception as e:
        log(ev='status_err', err=repr(e)[:300])
    budget = None
    try:
        b = mp.find_key(mp.payloads(st), ['remaining_steps', 'steps_remaining', 'remaining_native_steps', 'step_budget_remaining', 'remaining'])
        budget = b if isinstance(b, int) else None
    except Exception:
        pass

    objs = robot.observe()
    s0 = mp.find_state(objs)
    log(ev='state0', s=s0)
    H, C, Hok, Cok = localise(robot, objs, calib)

    # nearest demonstration
    def d2(dm):
        return sum((dm['H'][i] - H[i]) ** 2 + (dm['C'][i] - C[i]) ** 2 for i in range(2))
    base = min(demos, key=d2)
    A, TR = base['A'], base['T']
    N = len(A)
    dH = [H[0] - base['H'][0], H[1] - base['H'][1], 0.0]
    dC = [C[0] - base['C'][0], C[1] - base['C'][1], 0.0]
    log(ev='base', ep=base['ep'], dH=dH, dC=dC, budget=budget)
    S = [sched(t, dH, dC) for t in range(N + 1)]
    U = feedforward(S)

    # state frame handling
    p0demo, r0demo = TR[0][:3], TR[0][3:6]
    use_fb = s0 is not None
    pos_off = [0.0, 0.0, 0.0]
    rot_fb = False
    R_fix = None
    if use_fb:
        p, r = s0
        dist = math.sqrt(sum((p[i] - p0demo[i]) ** 2 for i in range(3)))
        if dist > 0.02:
            pos_off = [p0demo[i] - p[i] for i in range(3)]
            log(ev='pos_frame_offset', off=pos_off)
        if dist > 0.5:
            use_fb = False
        if r is not None:
            e = mathx.rot_err(r0demo, r)
            en = math.sqrt(sum(x * x for x in e))
            rot_fb = en < 0.15
            log(ev='rot0', err=en)
    log(ev='mode', use_fb=use_fb, rot_fb=rot_fb)

    def cur_state(o):
        s = mp.find_state(o)
        if s is None:
            return None, None
        p = [s[0][i] + pos_off[i] for i in range(3)]
        return p, s[1]

    dev = [0.0, 0.0, 0.0]
    w1 = [0.0, 0.0, 0.0]; w2 = [0.0, 0.0, 0.0]; du1 = [0.0, 0.0, 0.0]
    rot = None
    if use_fb:
        p, rot = cur_state(objs)
        dev = [p[i] - TR[0][i] for i in range(3)]
    t = 0
    n_chunk = 1
    p_first = None
    t_first = 0
    checked = False
    last_report = 0
    while t < N and not robot.ended:
        elapsed = time.time() - T_START
        remaining_wall = WALL_LIMIT - 700 - elapsed
        st_t = step_time(robot)
        need = (N - t + 60) * st_t
        if remaining_wall <= 0:
            n_chunk = 20
        else:
            n_chunk = max(1, min(20, int(math.ceil(need / remaining_wall))))
        n = min(n_chunk, N - t)
        rows = []
        pdev, pw1, pw2, pdu1 = list(dev), list(w1), list(w2), list(du1)
        for j in range(n):
            k = t + j
            row = list(A[k])
            if use_fb or True:
                for ax in range(3):
                    fb = 0.0
                    if use_fb:
                        e = S[k][ax] - pdev[ax]
                        ev = (S[k][ax] - (S[k - 1][ax] if k > 0 else 0.0)) - pw1[ax]
                        fb = (KP * e + KD * ev) / 0.05
                    row[ax] = mathx.clip(A[k][ax] + U[k][ax] + fb)
            if use_fb and rot_fb and rot is not None and j == 0:
                re = mathx.rot_err(TR[k][3:6], rot)
                for ax in range(3):
                    row[3 + ax] = mathx.clip(A[k][3 + ax] + KR * re[ax] / 0.5)
            rows.append(row)
            # predict deviation for the next row
            du = [(row[ax] - A[k][ax]) * 0.05 for ax in range(3)]
            w = [MODEL[ax][0] * pw1[ax] + MODEL[ax][1] * pw2[ax] + MODEL[ax][2] * du[ax] + MODEL[ax][3] * pdu1[ax] for ax in range(3)]
            pdev = [pdev[ax] + w[ax] for ax in range(3)]
            pw2, pw1, pdu1 = pw1, w, du
        try:
            o, comp = robot.step(rows)
        except Exception as e:
            log(ev='step_err', t=t, err=repr(e)[:500])
            try:
                o = robot.observe()
            except Exception:
                break
            comp = None
        t += n
        w2, w1, du1 = pw2, pw1, pdu1
        if use_fb:
            p, r = cur_state(o)
            if p is None:
                try:
                    o2 = robot.observe(); p, r = cur_state(o2)
                except Exception:
                    p = None
            if p is not None and t < len(TR):
                meas = [p[i] - TR[t][i] for i in range(3)]
                if p_first is None:
                    p_first, t_first = p, t
                if p_first is not None and t >= t_first + 10 and not checked:
                    checked = True
                    mv = math.sqrt(sum((p[i] - p_first[i]) ** 2 for i in range(3)))
                    ex = math.sqrt(sum((TR[t][i] - TR[t_first][i]) ** 2 for i in range(3)))
                    log(ev='motion_check', measured=mv, expected=ex)
                    if not (0.4 * ex < mv < 2.5 * ex):
                        use_fb = False
                        log(ev='fb_disabled', why='motion_check')
                if max(abs(x) for x in meas) > 0.06:
                    use_fb = False
                    log(ev='fb_disabled', why='large_dev', meas=meas, t=t)
                if n == 1:
                    w1 = [w1[i] + (meas[i] - pdev[i]) for i in range(3)]
                dev = meas
                rot = r
            else:
                dev = pdev
            if not use_fb:
                dev = pdev
        else:
            dev = pdev
        if t - last_report >= 50 or robot.ended:
            last_report = t
            err = [round((S[min(t, N)][i] - dev[i]) * 1000, 2) for i in range(3)]
            log(ev='prog', t=t, n=n, err_mm=err, ended=robot.ended, comp=comp, st=round(st_t, 3))

    log(ev='demo_done', t=t, ended=robot.ended, steps=robot.steps)
    if not robot.ended:
        extend(robot, TR, S, N, cur_state, use_fb, budget)
    log(ev='end', ended=robot.ended, steps=robot.steps, wall=round(time.time() - T_START, 1),
        calls=len(robot.call_times))


def extend(robot, TR, S, N, cur_state, use_fb, budget):
    """Push slightly further into the microwave, then release."""
    last = TR[N - 1]
    tgt = [last[i] + S[N][i] for i in range(3)]
    tgt[1] += 0.05
    for k in range(40):
        if robot.ended or time.time() - T_START > WALL_LIMIT - 120:
            return
        if use_fb:
            o = robot.observe(); p, r = cur_state(o)
        else:
            p = r = None
        row = [0.0] * 6 + [1.0]
        if p is not None:
            for ax in range(3):
                row[ax] = mathx.clip(0.5 * (tgt[ax] - p[ax]) / 0.05, -0.4, 0.4)
            if r is not None:
                re = mathx.rot_err(last[3:6], r)
                for ax in range(3):
                    row[3 + ax] = mathx.clip(0.3 * re[ax] / 0.5, -0.3, 0.3)
            if sum((tgt[i] - p[i]) ** 2 for i in range(3)) < 0.004 ** 2:
                break
        else:
            row[1] = 0.2
        robot.step([row])
    log(ev='extend_push_done', ended=robot.ended)
    for k in range(3):
        if robot.ended:
            return
        robot.step([[0, 0, 0, 0, 0, 0, -1.0]] * 5)
    log(ev='extend_release_done', ended=robot.ended)
    for k in range(4):
        if robot.ended:
            return
        robot.step([[0, -0.3, 0.1, 0, 0, 0, -1.0]] * 5)
    log(ev='extend_retreat_done', ended=robot.ended)
