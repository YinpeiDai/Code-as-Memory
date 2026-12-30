"""StopCube v2 controller: hover low over the button, track the cube in the front camera, count
visits to the target, press with a short calibrated latency at the extrapolated Nth arrival."""
import os, sys, json, time, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rio, percep as P

VERSION = 'stopcube2-v1.3'
OUT = '/workspace/output'
POS = 0.05
Z_SAFE = 0.10
Z_HOVER = 0.055
Z_PRESS_GOAL = 0.012        # commanded press depth (cap stops the tcp)
Z_TRIG = 0.035              # assumed trigger height (demo last obs 0.038 not triggered)
R_IN = 0.035                # visit radius
R_OUT = 0.045
DMIN_OK = 0.035             # predicted closest approach must be within this to press
DEFAULT_N = 5
TMPL_RMS = 0.0025


class Log:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(os.path.join(OUT, 'stopcube2_log.txt'), 'a')

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        try:
            self.f.write(s + '\n'); self.f.flush()
        except Exception:
            pass
        print(s, flush=True)


log = Log()


def pctrl(goal, pos, vmax=0.8, kp=0.8):
    d = (np.asarray(goal, float) - np.asarray(pos, float)) / POS * kp
    n = np.abs(d).max()
    if n > vmax:
        d = d * vmax / n
    return d


class Visits:
    def __init__(self, target_xy):
        self.tg = np.asarray(target_xy, float)
        self.count = 0          # completed visits
        self.inside = False
        self.dmin = 9
        self.d_prev = self.d_last = None
        self.tmins = []
        self.pos = {}
        self.events = []
        self.hist = []          # (t, x, y)

    def update(self, t, xy):
        if xy is None:
            return
        xy = np.asarray(xy, float)
        d = float(np.hypot(*(xy - self.tg)))
        if self.hist and not self.inside and t - self.hist[-1][0] > 1:
            # tracking gap: did the straight segment between sightings pass through the target?
            a = np.array(self.hist[-1][1:]) - self.tg
            b = xy - self.tg
            ab = b - a
            u = float(np.clip(-(a @ ab) / (ab @ ab + 1e-12), 0, 1))
            dm = float(np.hypot(*(a + u * ab)))
            if dm < R_IN and d > R_OUT and np.hypot(*a) > R_OUT:
                self.count += 1
                self.events.append((self.hist[-1][0], t, round(dm, 4), 'gap'))
                log('VISIT (gap)', self.count, 'between', self.hist[-1][0], t, 'dmin', round(dm, 4))
        self.hist.append((t, xy[0], xy[1]))
        self.pos[t] = xy - self.tg
        self.d_prev = getattr(self, 'd_last', None)
        self.d_last = d
        if not self.inside and d < R_IN:
            self.inside = True
            self.dmin = d
            self.t_in = t
            self.t_best = t
        elif self.inside:
            if d < self.dmin:
                self.t_best = t
            self.dmin = min(self.dmin, d)
            if d > R_OUT:
                self.inside = False
                tm = self.submin(self.t_best)
                if tm is not None:
                    self.tmins.append(tm)
                self.count += 1
                self.events.append((self.t_in, t, round(self.dmin, 4)))
                log('VISIT', self.count, 'in', self.t_in, 'out', t, 'dmin', round(self.dmin, 4))

    def submin(self, t):
        ts = [x for x in range(t - 2, t + 3) if x in self.pos]
        if len(ts) < 3:
            return float(t)
        A = np.array([self.pos[x] for x in ts]); tt = np.array(ts, float) - t
        cx = np.polyfit(tt, A[:, 0], 2); cy = np.polyfit(tt, A[:, 1], 2)
        ks = np.arange(-1.5, 1.5, 0.01)
        return float(t + ks[np.argmin(np.hypot(np.polyval(cx, ks), np.polyval(cy, ks)))])

    def _interp(self, tau):
        a = int(np.floor(tau)); f = tau - a
        pa, pb = self.pos.get(a), self.pos.get(a + 1)
        if pa is None or pb is None:
            return None
        return pa * (1 - f) + pb * f

    def predict_template(self, t, m=4):
        """Match the last m positions to earlier visits' approaches (path repeats); k = steps to min."""
        cur = [self.pos.get(x) for x in range(t - m + 1, t + 1)]
        if any(c is None for c in cur) or not self.tmins:
            return None, None
        cur = np.array(cur)
        best = (1e9, None)
        for tm in self.tmins:
            for tau in np.arange(tm - 9.0, tm + 1.5, 0.1):
                pts = [self._interp(tau - (m - 1 - j)) for j in range(m)]
                if any(p is None for p in pts):
                    continue
                err = float(np.sqrt(np.mean(np.sum((np.array(pts) - cur) ** 2, 1))))
                if err < best[0]:
                    best = (err, tm - tau)
        return best[1], best[0]

    def predict(self, t):
        """Closest approach (k steps ahead of t, dmin) by a quadratic (>=4 pts) or linear fit of
        the most recent cube positions."""
        h = [x for x in self.hist if x[0] >= t - 4]
        if len(h) < 2:
            return None
        H = np.array(h, float)
        tau = H[:, 0] - t
        P_ = H[:, 1:] - self.tg
        deg = 2 if len(H) >= 4 else 1
        try:
            cx = np.polyfit(tau, P_[:, 0], deg)
            cy = np.polyfit(tau, P_[:, 1], deg)
        except Exception:
            return None
        ks = np.arange(-1.0, 8.0, 0.02)
        px, py = np.polyval(cx, ks), np.polyval(cy, ks)
        dd = np.hypot(px, py)
        # first local minimum at or after k=-1
        i = int(np.argmin(dd))
        loc = np.nonzero((dd[1:-1] <= dd[:-2]) & (dd[1:-1] <= dd[2:]))[0]
        if len(loc):
            i = int(loc[0] + 1)
        v = np.hypot(np.polyval(np.polyder(cx), 0), np.polyval(np.polyder(cy), 0))
        d_now = float(np.hypot(*P_[-1]))
        out = dict(k=float(ks[i]) - (t - H[-1, 0]) * 0.0, dmin=float(dd[i]), d=d_now, v=float(v), t=float(H[-1, 0]), src=0.0)
        try:
            kt, err = self.predict_template(t)
        except Exception:
            kt, err = None, None
        if kt is not None and err < TMPL_RMS:
            out['k'] = float(kt)
            out['src'] = 1.0
            out['terr'] = float(err)
            j = int(np.argmin(np.abs(ks - kt)))
            out['dmin'] = min(float(dd[j]), DMIN_OK - 1e-3) if dd[j] < 0.06 else float(dd[j])
        return out


def main(ctx):
    t0 = time.time()
    log('=== start', VERSION, time.strftime('%H:%M:%S'))
    try:
        run(ctx, t0)
    except Exception:
        log('FATAL', traceback.format_exc())
    log('=== end wall', round(time.time() - t0, 1))


def run(ctx, t0, opts=None):
    opts = opts or {}
    rb = rio.Robot(ctx, log)
    j = rb.observe()
    instr = j.get('instruction') or ''
    N = rio.parse_N(instr) or DEFAULT_N
    log('instruction:', instr, 'N=', N)
    bg, K, E = P.load()
    st = P.find_static(rb.front, rb.fdepth, bg, K, E)
    log('static', st['notes'], 'button', st.get('button_xy'), 'top_z', st.get('button_top_z'),
        'target', st.get('target_xy'), 'r', st.get('target_r_px'))
    tries = 0
    while not st.get('ok') and tries < 15 and not rb.ended:
        tries += 1
        rb.step([0, 0, 0, 0, 0, 0, 1.0])
        st = P.find_static(rb.front, rb.fdepth, bg, K, E,
                           exclude=P.robot_exclusion(rb.front.shape[:2], K, E, rb.tcp))
        log('static retry', tries, st['notes'])
    if not st.get('ok'):
        if 'button_xy' in st:
            log('target not found: press at once as a last resort')
            st['target_xy'] = np.array([0.0, 0.0]); st['target_px'] = np.array([128.0, 128.0]); st['target_r_px'] = 10.0
        else:
            log('static detection failed; abort')
            return
    trk = P.Tracker(bg, K, E, st, rb.front)
    vis = Visits(st['target_xy'])
    rec = dict(N=N, static={k: (np.asarray(v).tolist() if k.endswith('xy') else v) for k, v in st.items()
                           if k in ('button_xy', 'target_xy', 'button_top_z', 'target_r_px')}, steps=[])
    bxy = np.asarray(st['button_xy'], float)
    grip = 1.0
    t = 0
    errs = [0]

    def do(row, tag=''):
        nonlocal t
        try:
            rb.step(list(row[:6]) + [grip])
        except Exception as ex:
            log('step error', repr(ex)[:300])
            errs[0] += 1
            if errs[0] > 20:
                raise
        t += 1
        xy = None
        try:
            xy = trk.update(t, rb.front, rb.tcp)
            vis.update(t, xy)
        except Exception as ex:
            log('track error', repr(ex)[:300])
        rec['steps'].append(dict(t=t, tag=tag, row=[round(float(x), 3) for x in row[:3]],
                                 tcp=None if rb.tcp is None else [round(float(x), 4) for x in rb.tcp],
                                 f=None if rb.fingers is None else [round(float(x), 4) for x in rb.fingers],
                                 cube=None if xy is None else [round(float(x), 4) for x in xy], vc=vis.count))
        return xy

    # 1) approach directly to the hover pose (z floor until xy is over the button)
    for k in range(90):
        if rb.ended:
            break
        dxy = float(np.hypot(*(bxy - rb.tcp[:2])))
        zg = Z_HOVER if dxy < 0.02 else max(Z_HOVER, min(rb.tcp[2], 0.09))
        goal = np.array([bxy[0], bxy[1], zg])
        d = pctrl(goal, rb.tcp, vmax=1.0, kp=0.9)
        do(list(d) + [0, 0, 0], 'approach')
        if k == 12 and rb.fingers is not None and rb.fingers.mean() > 0.03:
            grip = -grip
            log('fingers still open at t', t, rb.fingers, '-> flip gripper sign to', grip)
        if dxy < 0.004 and abs(rb.tcp[2] - Z_HOVER) < 0.004:
            break
        if vis.count == N - 1 and dxy < 0.015:
            break      # Nth visit coming: go to the press logic now
    log('approach done t', t, 'tcp', rb.tcp, 'fingers', rb.fingers)

    def latency(z):
        # steps from press command to trigger (live: from z .055 -> 2 steps)
        if z <= 0.062:
            return 2
        if z <= 0.085:
            return 3
        return 4
    # 3) hover and watch
    pressed = False
    while not rb.ended and t < 1400 and time.time() - t0 < 4000:
        e = (np.array([bxy[0], bxy[1], Z_HOVER]) - rb.tcp) / POS
        row = [e[0] * 0.8, e[1] * 0.8, e[2] * 0.8, 0, 0, 0]
        pr = vis.predict(t) if vis.count == N - 1 else None
        go = False
        if pr is not None:
            if pr['dmin'] < DMIN_OK and pr['k'] <= latency(rb.tcp[2]) + opts.get('lead', 0.5) and pr['k'] > -1.0:
                go = True
            if vis.inside and pr['d'] < 0.012:
                go = True
            if vis.inside and vis.d_prev is not None and vis.d_last > vis.d_prev + 0.001 and vis.dmin < R_IN:
                go = True      # already past the closest approach: press now
        if go:
            log('PRESS at t', t, 'pred', {k: round(v, 4) for k, v in pr.items()}, 'tcp', rb.tcp)
            rec['press'] = dict(t=t, pred=pr, z=float(rb.tcp[2]))
            for k in range(8):
                dz = (Z_PRESS_GOAL - rb.tcp[2]) / POS
                do([0, 0, max(dz, -1.0), 0, 0, 0], 'press')
                if rb.ended:
                    break
            pressed = True
            break
        do(row, 'hover')
    log('end loop t', t, 'ended', rb.ended, 'visits', vis.events, 'j', {k: rb.j.get(k) for k in ('episode_ended', 'task_complete', 'success', 'info') if k in rb.j})
    if pressed and not rb.ended:
        # watch after press
        for k in range(30):
            if rb.ended:
                break
            do([0, 0, 0.3, 0, 0, 0], 'post')
        log('post t', t, 'last json keys', list(rb.j.keys()))
    rec['visits'] = vis.events
    rec['t_call_mean'] = float(np.mean(rb.t_call)) if rb.t_call else None
    rec['final_json'] = {k: v for k, v in rb.j.items() if k not in ('camera_poses', 'camera_intrinsics', 'depth', 'attachments', 'frame_sequence')}
    with open(os.path.join(OUT, 'stopcube2_rec.json'), 'w') as fh:
        json.dump(rec, fh, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
