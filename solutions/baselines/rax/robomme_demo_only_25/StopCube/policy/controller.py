"""StopCube controller: press the button exactly when the cube reaches the target for the Nth time.

Model (learned from 25 demonstrations): the cube oscillates sinusoidally along a line through the
target centre, amplitude 0.298 m, starting at an extreme at t=0, half-period H in {60,80,120}.
Arrival k happens at t = H/2 + (k-1)H.  The button fires on the first observation whose tcp z is
below ~0.031 m (h5/world frame), freezing the cube where it is in that frame.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import io_utils as IO          # noqa: E402
import perception as P         # noqa: E402

H5_TCP0 = np.array([-0.0605, 0.0, 0.5211])
HOVER_OFF = np.array([-0.0252, 0.0019])      # expert hover tcp minus RGB button estimate
TRIG_Z = 0.031                                # button fires below this tcp z (world frame)
CAP_TOP = 0.034
Z_CAL = 0.15
Z_LIFT = 0.13
PRESS_LEAD = 0.03                             # commanded drop per press row (m)
H_CANDS = (60.0, 80.0, 120.0)
DEFAULT_N = 4
WALL_LIMIT = 4100.0
OUT_DIR = '/workspace/output'


class Log:
    def __init__(self):
        self.f = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, 'stopcube_log.jsonl'), 'a')
        except Exception:
            self.f = None

    def __call__(self, kind, **kw):
        rec = dict(kind=kind, wall=round(time.time(), 3), **kw)
        try:
            s = json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
        except Exception:
            s = str(rec)
        if self.f:
            try:
                self.f.write(s + '\n'); self.f.flush()
            except Exception:
                pass
        if kind not in ('step',):
            print(s[:600], flush=True)


def pick_front(images):
    """Choose the front camera image among decoded images (handles flips)."""
    best = None
    for label, im in images:
        if im is None or im.ndim != 3:
            continue
        if im.shape[:2] != P.BG.shape[:2]:
            try:
                from PIL import Image
                im = np.array(Image.fromarray(im).resize((P.BG.shape[1], P.BG.shape[0]), Image.BILINEAR))
            except Exception:
                continue
        for k, cand in enumerate((im, im[::-1, ::-1], im[::-1], im[:, ::-1])):
            frac = float((np.abs(cand.astype(np.int16) - P.BG).sum(-1) <= 30).mean())
            bonus = 0.05 if 'front' in label.lower() else 0.0
            if best is None or frac + bonus > best[0]:
                best = (frac + bonus, cand, k, frac)
    if best is None:
        return None, 0.0, -1
    return best[1], best[3], best[2]


class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.t = 0
        self.ended = False
        self.pos = None
        self.fingers = None
        self.front = None
        self.flip = 0
        self.meta = {}
        self.call_times = []
        self.state_ok = False
        self.need_observe = False

    def _ingest(self, reply, source):
        meta, images = IO.split_reply(reply)
        self.meta = meta
        if not images:
            images = IO.load_path_images(meta)
        st = IO.find_state(meta)
        if st is not None:
            self.pos = st['pos']
            self.fingers = st['fingers']
            self.state_ok = True
        ended = IO.find_bool(meta, {'episode_ended', 'episode_done', 'terminated', 'truncated', 'task_complete'})
        if ended:
            self.ended = True
        front, frac, flip = pick_front(images)
        if front is not None and frac > 0.5:
            self.front = front
            self.flip = flip
            return True, frac
        return False, frac

    def observe(self):
        t0 = time.time()
        r = self.ctx.call('robomme_observe')
        self.call_times.append(time.time() - t0)
        ok, frac = self._ingest(r, 'observe')
        return ok, frac

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        t0 = time.time()
        r = self.ctx.call('robomme_step', actions=rows)
        self.call_times.append(time.time() - t0)
        self.t += len(rows)
        prev_front = self.front
        self.front = None
        ok, frac = self._ingest(r, 'step')
        ns = IO.find_number(self.meta, {'executed_steps', 'steps_executed', 'num_executed'})
        if isinstance(ns, (int, float)) and 0 <= ns < len(rows):
            self.log('short_step', executed=ns, requested=len(rows))
            self.t += int(ns) - len(rows)
        if not ok and not self.ended:
            try:
                ok, frac = self.observe()
            except Exception as e:
                self.log('observe_fail', err=str(e))
        if self.front is None:
            self.front = None
        return ok


def main(ctx):
    log = Log()
    wall0 = time.time()
    try:
        run(ctx, log, wall0)
    except Exception as e:
        log('fatal', err=str(e), tb=traceback.format_exc()[-2000:])


def run(ctx, log, wall0):
    rb = Robot(ctx, log)
    ok, frac = rb.observe()
    meta0 = rb.meta
    instr = IO.find_instruction(meta0)
    if instr is None:
        try:
            r = ctx.call('robomme_status')
            m2, _ = IO.split_reply(r)
            instr = IO.find_instruction(m2)
            log('status0', meta={k: v for k, v in m2.items() if k != '_texts'}, texts=[t[:800] for t in m2.get('_texts', [])])
        except Exception as e:
            log('status_fail', err=str(e))
    n = IO.parse_count(instr) or DEFAULT_N
    log('init', instr=instr, n=n, front_ok=ok, bg_frac=frac, flip=rb.flip, pos=rb.pos, fingers=rb.fingers,
        meta_keys=list(meta0.keys()), texts=[t[:1500] for t in meta0.get('_texts', [])])

    # frame offset between live state and h5 tcp frame
    if rb.pos is not None and np.all(np.isfinite(rb.pos)):
        off = rb.pos - H5_TCP0
    else:
        off = np.zeros(3)
    log('frame_offset', off=off)
    if rb.pos is None:
        rb.pos = H5_TCP0 + off     # dead reckoning fallback

    det, tracker = None, None
    if rb.front is not None:
        try:
            det = P.classify_frame0(rb.front)
            tracker = P.CubeTracker(rb.front, det)
            log('detect', Bxy=det['Bxy'], Txy=det['Txy'], Cxy=det['Cxy'], L0=tracker.L0, cube_err=det['cube_err'],
                cube_n=det['cube']['n'])
        except Exception as e:
            log('detect_fail', err=str(e), tb=traceback.format_exc()[-1500:])
    if det is None:
        log('abort_no_detection')
        # cannot localise the button: keep the arm still and return
        return

    # cross-check with the depth back-projection tool (logging only, plus gross-error fallback)
    Bxy = det['Bxy'].copy()
    try:
        step_id = IO.find_number(meta0, {'step_id', 'observation_step_id'})
        if step_id is not None:
            B, T = det['button'], det['target']
            sel = [dict(camera='front', u=float(B['u']), v=float(B['v'])), dict(camera='front', u=float(T['u']), v=float(T['v']))]
            r = ctx.call('robomme_pixel_to_position', observation_step_id=int(step_id), selections=sel, depth_window_radius=2)
            m3, _ = IO.split_reply(r)
            log('pix2pos', meta={k: v for k, v in m3.items() if k != '_texts'}, texts=[t[:800] for t in m3.get('_texts', [])])
    except Exception as e:
        log('pix2pos_fail', err=str(e))

    hover_xy = Bxy + HOVER_OFF + off[:2]
    trig_z = TRIG_Z + off[2]
    cap_z = CAP_TOP + off[2]
    z_cal = Z_CAL + off[2]
    log('targets', hover_xy=hover_xy, trig_z=trig_z)

    # ---------------- state --------------------------------------------------
    grip = 1.0                     # tool doc: +1 closes
    grip_checked = 0
    f0 = None
    samples_t, samples_s = [], []
    crossings = []                 # measured crossing times (interpolated)
    side = -1                      # s-L0 sign (start side is negative)
    L0 = tracker.L0
    H = None; toff = 0.0; T_n = None; H_src = None
    phase = 'approach'
    calib = []                     # z after each calibration press row
    calib_z0 = None
    z_h = cap_z + 0.009            # default hover height (refined by calibration)
    m_star = 1
    press_rows = 0
    press_done_t = None
    lift_t = None
    last_s = None
    last_t = 0

    def row_to(target, lim, g=None):
        d = (np.asarray(target) - rb.pos) / 0.05
        nrm = np.linalg.norm(d)
        if nrm > lim:
            d = d * (lim / nrm)
        return [d[0], d[1], d[2], 0.0, 0.0, 0.0, grip if g is None else g]

    def model_from_crossing():
        nonlocal H, toff, T_n, H_src
        c1 = crossings[0]
        best = None
        for Hc in H_CANDS:
            o = c1 - Hc / 2
            if abs(o) <= 3.5 and (best is None or abs(o) < abs(best[1])):
                best = (Hc, o)
        if best is not None:
            H = best[0]
            os_ = [c - (H / 2 + k * H) for k, c in enumerate(crossings[:2])]
            o = float(np.mean(os_))
            # demonstrations always have offset 0; tracker error is <= 0.6 step
            toff = 0.0 if abs(o) < 0.8 else float(round(o))
            H_src = 'snap'
            if len(crossings) >= 2 and abs((crossings[1] - crossings[0]) - H) > 2.0:
                H = crossings[1] - crossings[0]; toff = crossings[0] - H / 2; H_src = 'meas2'
        else:
            H = 2.0 * c1; toff = 0.0; H_src = 'raw'
            if len(crossings) >= 2:
                H = crossings[1] - crossings[0]; toff = crossings[0] - H / 2; H_src = 'meas2'
        T_n = toff + H / 2 + (n - 1) * H
        log('model', H=H, toff=toff, T_n=T_n, src=H_src, crossings=crossings)

    def early_fit_H():
        if len(samples_t) < 8:
            return None
        ts = np.array(samples_t, float); ss = np.array(samples_s, float)
        best = None
        for Hc in H_CANDS:
            pred = P.AMP * (1 - np.cos(np.pi * np.clip(ts, 0, Hc) / Hc))
            e = float(np.mean((pred - ss) ** 2))
            if best is None or e < best[0]:
                best = (e, Hc)
        return best[1]

    def press_start_t():
        return None if T_n is None else int(round(T_n)) - m_star

    while not rb.ended:
        if time.time() - wall0 > WALL_LIMIT:
            log('wall_limit', t=rb.t)
            break
        t = rb.t
        # ---------- perception update ----------
        if rb.front is not None and tracker is not None and phase not in ('lift', 'idle'):
            try:
                r = tracker.measure(rb.front, last_s)
            except Exception:
                r = None
            if r is not None:
                s = r[0]
                if last_s is None or abs(s - last_s) < 0.03 + 0.02 * (t - last_t):
                    samples_t.append(t); samples_s.append(s)
                    last_s = s; last_t = t
                    rel = s - L0
                    if (side < 0 and rel > 0.002) or (side > 0 and rel < -0.002):
                        # interpolate with previous sample on the other side
                        tc = None
                        for i in range(len(samples_t) - 2, -1, -1):
                            pr = samples_s[i] - L0
                            if np.sign(pr) == side and pr != 0:
                                t1, r1 = samples_t[i], pr
                                tc = t1 + (t - t1) * (r1 / (r1 - rel))
                                break
                        if tc is not None and tc >= 15 and (not crossings or tc - crossings[-1] > 15):
                            crossings.append(float(tc))
                            log('crossing', k=len(crossings), tc=tc, t=t)
                            if len(crossings) <= 2 and (press_start_t() is None or press_start_t() - t > 5):
                                model_from_crossing()
                        side = -side
                else:
                    log('reject_s', t=t, s=s, last_s=last_s)
        # fallback model if no crossing seen in a reasonable time
        if T_n is None and (t >= 75 or (n == 1 and t >= 14)):
            Hc = early_fit_H() or 120.0
            if t > Hc / 2 + 8 or n == 1:
                H, toff, H_src = Hc, 0.0, 'early_fit'
                T_n = H / 2 + (n - 1) * H
                log('model', H=H, toff=toff, T_n=T_n, src=H_src, crossings=crossings)

        # gripper sign check: the gripper starts open; if fingers have not moved after
        # commanding "close" for a few steps, the sign convention is the other one.
        if f0 is None and rb.fingers:
            f0 = float(np.mean(rb.fingers))
        if f0 is not None and grip_checked < 2 and t >= 6 * (grip_checked + 1) and rb.fingers:
            fm = float(np.mean(rb.fingers))
            moved = abs(fm - f0) > max(0.25 * abs(f0), 0.005)
            if grip_checked == 0:
                if not moved:
                    grip = -grip
                    log('grip_flip', fingers=rb.fingers, f0=f0, grip=grip, t=t)
                    f0 = fm
                    grip_checked = 1
                else:
                    grip_checked = 2
            else:
                if not moved:
                    grip = 1.0      # neither sign moved the fingers: trust the documentation
                    log('grip_revert', fingers=rb.fingers, t=t)
                grip_checked = 2
        # ---------- decide ----------
        ps = press_start_t()
        rows = None
        if phase == 'approach':
            tgt = np.array([hover_xy[0], hover_xy[1], z_cal])
            err = tgt - rb.pos
            if np.linalg.norm(err[:2]) < 0.004 and abs(err[2]) < 0.006:
                need = 3 + 10 + 4     # calib rows + re-descent + margin
                if ps is None or ps - t > need + 6:
                    phase = 'calib'; calib_z0 = float(rb.pos[2]); calib = []
                    log('phase', p='calib', t=t, pos=rb.pos)
                else:
                    phase = 'descend'
                    log('phase', p='descend_nocalib', t=t, pos=rb.pos)
            elif ps is not None and ps - t < 12:
                phase = 'descend'
                log('phase', p='descend_late', t=t, pos=rb.pos)
            if phase == 'approach':
                rows = [row_to(tgt, 0.5)]
        if phase == 'calib':
            if len(calib) < 3:
                rows = [[0, 0, -PRESS_LEAD / 0.05, 0, 0, 0, grip]]
            else:
                d1 = calib_z0 - calib[0]; d2 = calib_z0 - calib[1]; d3 = calib_z0 - calib[2]
                # smallest m whose midpoint hover height clears the cap by 6 mm
                zh, ms = None, None
                for m, (a, b) in enumerate(((0.0, d1), (d1, d2), (d2, d3)), 1):
                    cand = trig_z + (a + b) / 2
                    if b - a > 0.006 and cand >= cap_z + 0.006:
                        zh, ms = cand, m
                        break
                if zh is None:
                    zh, ms = cap_z + 0.009, 1
                z_h = float(min(zh, cap_z + 0.03)); m_star = ms
                log('calib', d1=d1, d2=d2, d3=d3, z_h=z_h, m_star=m_star, t=t)
                phase = 'descend'
        if phase == 'descend':
            tgt = np.array([hover_xy[0], hover_xy[1], z_h])
            err = tgt - rb.pos
            if np.linalg.norm(err[:2]) < 0.003 and abs(err[2]) < 0.0025:
                phase = 'hold'; log('phase', p='hold', t=t, pos=rb.pos)
            elif ps is not None and t >= ps:
                phase = 'press'; log('phase', p='press_unsettled', t=t, pos=rb.pos)
            else:
                rows = [row_to(tgt, 0.3 if rb.pos[2] > z_h + 0.02 else 0.15)]
        if phase == 'hold':
            if ps is not None and t >= ps:
                phase = 'press'
                log('phase', p='press', t=t, pos=rb.pos, T_n=T_n, last_s=last_s, L0=L0)
            else:
                tgt = np.array([hover_xy[0], hover_xy[1], z_h])
                rows = [row_to(tgt, 0.15)]
        if phase == 'press':
            if rb.pos[2] > trig_z and press_rows < 4:
                rows = [[0, 0, -PRESS_LEAD / 0.05, 0, 0, 0, grip]]
                press_rows += 1
            else:
                if press_done_t is None:
                    press_done_t = t
                    log('pressed', t=t, z=rb.pos[2], T_n=T_n, last_s=last_s, L0=L0)
                if t - press_done_t < 4:
                    rows = [row_to(np.array([hover_xy[0], hover_xy[1], off[2] + 0.018]), 0.2)]
                else:
                    phase = 'lift'; lift_t = t
        if phase == 'lift':
            tgt = np.array([hover_xy[0], hover_xy[1], Z_LIFT + off[2]])
            rows = [row_to(tgt, 0.3)]
            if t - lift_t > 40:
                log('done', t=t)
                break
        if rows is None:
            rows = [[0, 0, 0, 0, 0, 0, grip]]

        # ---------- act ----------
        try:
            rb.step(rows)
        except Exception as e:
            log('step_fail', err=str(e), t=rb.t)
            try:
                st = ctx.call('robomme_status')
                m2, _ = IO.split_reply(st)
                if IO.find_bool(m2, {'episode_ended', 'episode_done', 'terminated', 'truncated'}):
                    break
            except Exception:
                pass
            time.sleep(0.5)
            if not getattr(rb, '_fails', 0) < 5:
                break
            rb._fails = getattr(rb, '_fails', 0) + 1
            continue
        if not rb.state_ok:
            # dead reckoning
            rb.pos = rb.pos + np.array(rows[-1][:3]) * 0.05 * 0.8
        if phase == 'calib':
            calib.append(float(rb.pos[2]))
        log('step', t=rb.t, phase=phase, pos=rb.pos, s=last_s, row=rows[0])
    log('exit', t=rb.t, ended=rb.ended, phase=phase, T_n=T_n, crossings=crossings,
        mean_call=float(np.mean(rb.call_times)) if rb.call_times else None)
