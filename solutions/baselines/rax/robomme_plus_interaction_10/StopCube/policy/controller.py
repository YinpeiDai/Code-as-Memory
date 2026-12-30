"""StopCube controller v2 for cam_robomme_plus (plus_* tools, rgbd).

Task: "press the button to stop the cube just as it reaches the target for the Nth time".
Strategy (manual success ep1): track the cube in front-camera depth (world frame), count arrivals at
the target (passages with distance < ARR_IN, hysteresis), hover the closed gripper over the button,
and after N-1 arrivals start the press so that the tcp crosses the trigger height when the cube is
predicted (quadratic extrapolation) to be closest to the target. The episode ends on the press.

Modes: IDENT (first steps, descend while identifying button vs cube by motion) -> APPROACH (P-control to
button xy at HOVER) -> HOVER -> PRESS (dz=-1 until episode end / 10 rows) -> RECOVER (lift, re-hover).
The press trigger is evaluated every step in IDENT/APPROACH/HOVER.
"""
import json
import math
import os
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import sense as S  # noqa: E402
import percept as PC  # noqa: E402

VERSION = 'stopcube2-v3'
POS_SCALE = 0.05
KP = 0.8
HOVER = 0.060            # press from here: z 0.048 then 0.029 -> trigger (~0.038) unambiguously on row 2
Z_TRIG = 0.038          # episode ends when tcp z <~0.038 (ep1: 0.0388 no, rehearsal1: 0.0372 yes); cap top 0.0343
DROP = [0.012, 0.019, 0.0195, 0.0195, 0.0195, 0.0195, 0.0195, 0.0195, 0.0195, 0.0195]  # ep1 descent/step at row -1
ARR_IN = 0.035          # arrival: cube-target distance below this (ep1 true passes <0.01, side passes 0.06)
ARR_OUT = 0.045         # re-arm after the distance exceeds this
XY_OK = 0.012           # tcp xy error allowed for a press
TRIG_SLACK = 0.1         # quadratic predictor is ~0.2-0.7 steps early at 3 steps lead (ep1)
MAX_STEPS = 1450
DEFAULT_N = 3
ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7,
            'eighth': 8, 'ninth': 9, 'tenth': 10, 'once': 1, 'twice': 2, 'thrice': 3}
OUT_DIR = '/workspace/output'


class Log:
    def __init__(self):
        self.fh = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.fh = open(os.path.join(OUT_DIR, 'stopcube2_log.txt'), 'a')
        except Exception:
            self.fh = None

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        if self.fh:
            try:
                self.fh.write(s + '\n')
                self.fh.flush()
            except Exception:
                pass


log = Log()


def parse_N(text):
    if not text:
        return None
    t = text.lower()
    m = re.search(r'for the (\w+) time', t)
    if m:
        w = m.group(1)
        if w in ORDINALS:
            return ORDINALS[w]
        m2 = re.match(r'(\d+)', w)
        if m2:
            return int(m2.group(1))
    for w, n in ORDINALS.items():
        if re.search(r'\b' + w + r'\b', t):
            return n
    m = re.search(r'(\d+)(st|nd|rd|th)\b', t)
    if m:
        return int(m.group(1))
    return None


def steps_to_trigger(z, vdown=0.0):
    """Steps of dz=-1 rows until tcp z <= Z_TRIG. Descent model fitted on ep1:
    v_{k+1} = 0.385 v_k + 0.012 (m/step, downward), steady 0.0195; from rest 0.070 -> 3 steps."""
    v = max(0.0, min(0.025, vdown))
    for k in range(1, 60):
        v = 0.385 * v + 0.012
        z -= v
        if z <= Z_TRIG:
            return k
    return 60


class World:
    """Per-step perception: front depth -> world points; cube tracking; arrivals."""

    def __init__(self):
        self.target = None
        self.button = None
        self.cube_hist = []           # (t, xy)
        self.early = []               # (t, [tall blob xys]) for identification
        self.inside = False
        self.armed = True
        self.cur_min = None           # (d, t) during the current passage
        self.arrivals = []            # times of counted arrivals
        self.last_seen = None
        self.target_obs = []

    def ingest(self, t, j, ims):
        rgb = ims.get(('front', 'rgb'))
        dep = ims.get(('front', 'depth'))
        cam = S.cam_from(j, 'front')
        if dep is None or cam is None:
            return None
        W = cam.backproject(S.depth_m(dep, j, 'front'))
        tall = PC.tall_blobs(W)
        if rgb is not None and (self.target is None or (len(self.target_obs) < 9 and t < 60)):
            try:
                ex = [self.button] if self.button is not None else []
                tgt = PC.detect_target(W, rgb[..., :3], exclude_xy=ex)
                if tgt is None and t >= 6:
                    tgt = PC.detect_target(W, rgb[..., :3], exclude_xy=ex, use_color=False)
                    if tgt is not None:
                        log('target via plateau fallback', tgt)
                if tgt is not None:
                    # skip frames where a tall blob (cube) sits on/near the target (occlusion bias)
                    near = [b for b in tall if np.linalg.norm(b['xyz'][:2] - tgt['xy']) < 0.06
                            and (self.button is None or np.linalg.norm(b['xyz'][:2] - self.button) > 0.06)]
                    if not near or self.target is None:
                        if near and self.target is None:
                            self.target_tmp = True
                        elif getattr(self, 'target_tmp', False):
                            self.target_obs = []
                            self.target_tmp = False
                        self.target_obs.append(tgt['xy'])
                        self.target = np.median(np.array(self.target_obs), 0)
            except Exception as e:
                log('target detect error', repr(e))
        txys = [b['xyz'][:2] for b in tall if 30 <= b['n'] <= 2000]
        if self.button is None:
            self.early.append((t, txys, [PC.greyness(rgb[..., :3], b['mask']) if rgb is not None else 999 for b in tall if 30 <= b['n'] <= 2000]))
            self.try_identify()
            return None
        cands = [xy for xy in txys if np.linalg.norm(xy - self.button) > 0.06]
        c = None
        if cands:
            if self.cube_hist:
                p = self.cube_hist[-1][1]
                c = min(cands, key=lambda xy: np.linalg.norm(xy - p))
                gap = t - self.cube_hist[-1][0]
                if np.linalg.norm(c - p) > 0.05 + 0.03 * gap:
                    c = None
            else:
                c = min(cands, key=lambda xy: np.linalg.norm(xy - self.target)) if self.target is not None else cands[0]
        if c is not None:
            self.update_arrivals(t, c)
            self.cube_hist.append((t, np.asarray(c, float)))
        return c

    def try_identify(self):
        """Button = tall blob that stays still; cube = the one that moves."""
        if len(self.early) < 3:
            return
        t0, xy0, g0 = self.early[0]
        t1, xy1, g1 = self.early[-1]
        if len(xy0) < 2 or len(xy1) < 2:
            if len(self.early) > 12 and xy1:
                # fallback: greyest blob is the button
                i = int(np.argmin(g1))
                self.button = np.asarray(xy1[i], float)
                log('IDENT fallback grey button', self.button)
            return
        moves = []
        for i, p in enumerate(xy0):
            dmin = min(np.linalg.norm(p - q) for q in xy1)
            moves.append(dmin)
        i_static = int(np.argmin(moves))
        if max(moves) < 0.004 and len(self.early) < 12:
            return   # nothing moved yet
        bxy = np.asarray(xy0[i_static], float)
        # refine with the latest frame
        bxy = np.asarray(min(xy1, key=lambda q: np.linalg.norm(q - bxy)), float)
        self.button = bxy
        log('IDENT button', np.round(bxy, 4), 'moves', np.round(moves, 4), 'grey', g0)
        # seed the cube history from the early frames
        for (t, xys, _) in self.early:
            cands = [xy for xy in xys if np.linalg.norm(xy - self.button) > 0.06]
            if cands:
                if self.cube_hist:
                    p = self.cube_hist[-1][1]
                    c = min(cands, key=lambda xy: np.linalg.norm(xy - p))
                else:
                    c = max(cands, key=lambda xy: min(np.linalg.norm(xy - q) for q in xy1))
                if self.target is not None:
                    self.update_arrivals(t, c)
                self.cube_hist.append((t, np.asarray(c, float)))

    def update_arrivals(self, t, c):
        if self.target is None:
            return
        d = float(np.linalg.norm(np.asarray(c) - self.target))
        # gap handling: interpolate the segment since the last sample
        if self.cube_hist:
            tp, pp = self.cube_hist[-1]
            if t - tp > 1:
                seg = np.asarray(c) - pp
                w = np.clip(-((pp - self.target) @ seg) / (seg @ seg + 1e-12), 0, 1)
                dseg = float(np.linalg.norm(pp + w * seg - self.target))
                if self.armed and not self.inside and dseg < ARR_IN and d > ARR_OUT:
                    ta = tp + w * (t - tp)
                    self.arrivals.append(ta)
                    log('ARRIVAL (gap-interp) #%d at %.1f d=%.4f' % (len(self.arrivals), ta, dseg))
        if not self.inside:
            if d < ARR_IN and self.armed:
                self.inside = True
                self.cur_min = (d, t)
            elif d > ARR_OUT:
                self.armed = True
        else:
            if d < self.cur_min[0]:
                self.cur_min = (d, t)
            if d > ARR_OUT:
                self.inside = False
                self.arrivals.append(self.cur_min[1])
                log('ARRIVAL #%d at t=%d dmin=%.4f' % (len(self.arrivals), self.cur_min[1], self.cur_min[0]))
                self.cur_min = None

    def dist_trend(self):
        """d(now) - d(previous sample) if the last two samples are recent, else None."""
        if self.target is None or len(self.cube_hist) < 2:
            return None
        (t1, p1), (t2, p2) = self.cube_hist[-2:]
        if t2 - t1 > 3:
            return None
        return float(np.linalg.norm(p2 - self.target) - np.linalg.norm(p1 - self.target))

    def completed_arrivals(self):
        return len(self.arrivals)

    def predict_arrival(self, t_now):
        """(t_arr, dmin) of the next closest approach to the target from the last samples, or None."""
        if self.target is None or len(self.cube_hist) < 3:
            return None
        pts = [(t, p) for t, p in self.cube_hist[-5:] if t_now - t <= 7]
        if len(pts) < 3:
            return None
        ts = np.array([p[0] for p in pts], float) - t_now
        ps = np.array([p[1] for p in pts])
        deg = 2 if len(pts) >= 5 else 1
        cx = np.polyfit(ts, ps[:, 0], deg)
        cy = np.polyfit(ts, ps[:, 1], deg)
        tt = np.linspace(-1.0, 12.0, 261)
        dd = np.hypot(np.polyval(cx, tt) - self.target[0], np.polyval(cy, tt) - self.target[1])
        i = int(np.argmin(dd))
        if i == len(tt) - 1:
            return None
        return t_now + float(tt[i]), float(dd[i])


def main(ctx):
    t0 = time.time()
    log('=' * 20, VERSION, 'start', time.strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(ctx)
    except Exception:
        log('FATAL', traceback.format_exc())
    log('end; wall %.1fs' % (time.time() - t0))


def row_to(goal, tcp, vmax=1.0):
    d = (np.asarray(goal, float) - np.asarray(tcp, float)) * KP / POS_SCALE
    m = float(np.max(np.abs(d)))
    if m > vmax:
        d = d * (vmax / m)
    return d


def run(ctx):
    res = ctx.call('plus_observe')
    j = S.reply_json(res)
    ims = S.reply_images(res, j)
    instr = j.get('instruction') or ''
    N = parse_N(instr)
    log('instruction:', instr, '-> N =', N)
    if N is None:
        N = DEFAULT_N
    t = int(j.get('step_id') or 0)
    wd = World()
    wd.ingest(t, j, ims)
    mode = 'IDENT'
    n_press = 0
    press_t = None
    trace = []
    ended = False
    tcp0 = np.array(j['state'][:3], float)
    prev_z = None
    while not ended and t < MAX_STEPS:
        tcp = np.array(j['state'][:3], float)
        info = {}
        # --- press trigger
        if mode in ('IDENT', 'APPROACH', 'HOVER') and wd.button is not None and wd.target is not None:
            na = wd.completed_arrivals()
            if na == N - 1:
                pr = wd.predict_arrival(t)
                if pr is not None:
                    t_arr, dmin = pr
                    k = steps_to_trigger(tcp[2], vdown=(prev_z - tcp[2]) if prev_z is not None else 0.0)
                    info = dict(t_arr=round(t_arr, 2), dmin=round(dmin, 4), k=k)
                    xy_err = float(np.linalg.norm(tcp[:2] - wd.button))
                    dn = wd.dist_trend()
                    info['dn'] = dn
                    if (dmin < ARR_IN and t + 0.3 < t_arr <= t + k + TRIG_SLACK and xy_err < XY_OK
                            and dn is not None and dn < 0):
                        log('PRESS at t=%d tcp=%s t_arr=%.2f dmin=%.4f k=%d arrivals=%d xy_err=%.4f' %
                            (t, np.round(tcp, 4), t_arr, dmin, k, na, xy_err))
                        mode = 'PRESS'
                        press_t = t
            if na >= N and mode != 'PRESS':
                log('WARNING: N arrivals already passed (%d); pressing now' % na)
                mode = 'PRESS'
                press_t = t
        # --- action
        if mode == 'IDENT':
            row = list(row_to([tcp0[0], tcp0[1], 0.3], tcp)) + [0, 0, 0, 1.0]
            if wd.button is not None:
                mode = 'APPROACH'
        if mode == 'APPROACH':
            goal = [wd.button[0], wd.button[1], HOVER]
            row = list(row_to(goal, tcp)) + [0, 0, 0, 1.0]
            if np.linalg.norm(tcp - np.array(goal)) < 0.004:
                mode = 'HOVER'
                log('HOVER reached t=%d tcp=%s' % (t, np.round(tcp, 4)))
        if mode == 'HOVER':
            row = list(row_to([wd.button[0], wd.button[1], HOVER], tcp)) + [0, 0, 0, 1.0]
        if mode == 'PRESS':
            xy = row_to([wd.button[0], wd.button[1], tcp[2]], tcp)
            row = [xy[0], xy[1], -1.0, 0, 0, 0, 1.0]
            n_press += 1
            if n_press > 12:
                mode = 'RECOVER'
                log('press did not end the episode; recover')
        if mode == 'RECOVER':
            row = list(row_to([wd.button[0], wd.button[1], HOVER + 0.03], tcp)) + [0, 0, 0, 1.0]
        row = [float(max(-1.0, min(1.0, x))) for x in row]
        prev_z = float(tcp[2])
        try:
            res = ctx.call('plus_step', actions=[row])
            j2 = S.reply_json(res)
        except Exception as e:
            log('plus_step error at t=%d: %r' % (t, e))
            n_err = locals().get('n_err', 0) + 1
            if n_err > 5:
                raise
            j2 = {}
        if 'state' not in j2:
            log('step reply without state:', json.dumps(j2)[:500])
            try:
                res = ctx.call('plus_observe')
                j2 = S.reply_json(res)
            except Exception as e:
                log('plus_observe error: %r' % (e,))
                j2 = {}
            if 'state' not in j2:
                if j2.get('episode_ended'):
                    log('episode ended (observe)')
                    break
                time.sleep(0.5)
                continue
        j = j2
        ims = S.reply_images(res, j)
        t = int(j.get('step_id') if j.get('step_id') is not None else t + 1)
        ended = bool(j.get('episode_ended'))
        tr = j.get('transition') or {}
        if ended or tr.get('episode_ended'):
            ended = True
            log('EPISODE ENDED t=%d task_complete=%s mode=%s tcp=%s' % (t, tr.get('task_complete'), mode, np.round(j['state'][:3], 4)))
            if wd.cube_hist:
                log('last cube', wd.cube_hist[-1], 'target', wd.target)
            break
        try:
            c = wd.ingest(t, j, ims)
        except Exception as e:
            c = None
            log('ingest error', repr(e))
        rec = dict(t=t, mode=mode, tcp=[round(float(x), 4) for x in j['state'][:3]],
                   cube=None if c is None else [round(float(x), 4) for x in c],
                   d=None if (c is None or wd.target is None) else round(float(np.linalg.norm(c - wd.target)), 4),
                   na=wd.completed_arrivals(), inside=wd.inside, **info)
        trace.append(rec)
        if t % 10 == 0 or mode == 'PRESS':
            log(json.dumps(rec))
        if t == 3 or (t % 50 == 0):
            log('target', wd.target, 'button', wd.button)
    try:
        with open(os.path.join(OUT_DIR, 'stopcube2_trace.json'), 'w') as fh:
            json.dump(dict(N=N, target=None if wd.target is None else list(map(float, wd.target)),
                           button=None if wd.button is None else list(map(float, wd.button)),
                           arrivals=[float(a) for a in wd.arrivals], press_t=press_t, trace=trace), fh)
    except Exception as e:
        log('trace save failed', repr(e))
