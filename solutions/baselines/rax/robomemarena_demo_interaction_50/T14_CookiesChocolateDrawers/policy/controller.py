"""T14 CookiesChocolateDrawers controller, v2: demo-trajectory tracking.

1. PERCEIVE: agentview depth -> cabinet (cx, ymin), cookie & chocolate centroids (perception.py/task.py).
2. SELECT: nearest expert demo by these features (tracker.DemoLib), excluding anomalous demos.
3. TRACK: follow the demo TCP trajectory (pos+rot) shifted by perception offsets
   (cabinet offset near the drawer, object offsets near picks), with demo actions as feedforward
   and P feedback on tracking error. Gripper commands copied from the demo.
   At the release after the top-drawer pull the measured handle y corrects the later close grasp.
4. FINISH: the environment ends the episode on success (normally while lowering the chocolate).
   If the reference runs out first: release, then retry placing chocolate with motion primitives.
"""
import os, sys, time, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motion import Robot, DOWN, SIDE, EpisodeEnded          # noqa: E402
import task as T                                             # noqa: E402
from tracker import DemoLib, offset_schedule, Reference      # noqa: E402

VERSION = 'v4'
EXCLUDE = (4, 16, 24, 29)    # demos whose drawer-close grasp deviates (offline check)
CHUNK = 2                    # rows per arena_step call near grasps / contact
FREE_CHUNK = 4               # rows per call in free-space transport (fewer calls -> less wall time)
KP, KR = 1.0, 1.0            # feedback gains (tested ep3)
MAX_OFF = 0.06               # refuse offsets larger than this (use nominal = no offset)
# Wall budget (s) for main() itself: formal limit 4500 s incl. container startup (~280 s seen) -> margin.
WALL_BUDGET = float(os.environ.get('DEV_WALL_BUDGET', '3900'))   # dev switch forces large chunks; unset in formal
CHUNKS = (2, 3, 4, 6, 8)


class Pacer:
    """Pick rows-per-call so the remaining reference fits the wall budget when the simulator is slow."""
    def __init__(self, t0):
        self.t0 = t0
        self.lat = 0.9          # EMA of seconds per arena_step call (incl. client overhead)
        self.last = None
        self.chunk = CHUNK

    def tick(self):
        now = time.time()
        if self.last is not None:
            self.lat = 0.85 * self.lat + 0.15 * (now - self.last)
        self.last = now

    def choose(self, steps_left, log):
        left = WALL_BUDGET - (time.time() - self.t0)
        need = steps_left + 150                     # + fallback reserve
        c = CHUNKS[-1]
        for c in CHUNKS:
            if need / c * self.lat < 0.8 * left:
                break
        if c != self.chunk:
            log('pacer: chunk %d -> %d (lat %.2fs, steps_left %d, time_left %.0fs)' % (
                self.chunk, c, self.lat, steps_left, left))
            self.chunk = c
        return c


class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs('/workspace/output', exist_ok=True)
            self.f = open('/workspace/output/controller_log.txt', 'a')
        except Exception:
            self.f = None

    def __call__(self, msg):
        line = '[%s %7.1fs] %s' % (VERSION, time.time() - self.t0, msg)
        print(line, flush=True)
        if self.f:
            try:
                self.f.write(line + '\n'); self.f.flush()
            except Exception:
                pass


def features(per, log):
    cab, ck, ch = per['cab'], per['cookie'], per['choc']
    f = [np.nan] * 6
    if cab is not None and 0.35 < cab['ymin'] < 0.6 and -0.05 < cab['cx'] < 0.35:
        f[0], f[1] = cab['cx'], cab['ymin']
    if ck is not None:
        f[2], f[3] = ck['x'], ck['y']
    if ch is not None:
        f[4], f[5] = ch['x'], ch['y']
    return np.array(f, float)


def clamp_off(o, log, name):
    o = np.asarray(o, float)
    if not np.all(np.isfinite(o)):
        log('%s offset not finite -> 0' % name)
        return np.zeros(2)
    n = np.linalg.norm(o)
    if n > MAX_OFF:
        log('%s offset %.3f too large -> 0' % (name, n))
        return np.zeros(2)
    return o


def build_reference(lib, f, log):
    ff = f.copy()
    # fill missing features with demo means so the nearest search still works
    mean = lib.feats.mean(0)
    ff[~np.isfinite(ff)] = mean[~np.isfinite(ff)]
    skip = int(os.environ.get('DEV_SKIP_NEAREST', '0'))   # exploration-only test switch; 0 in formal
    name, nf, dist = lib.nearest(ff, exclude=EXCLUDE, skip=skip)
    if skip:
        log('DEV_SKIP_NEAREST=%d active' % skip)
    min_off = float(os.environ.get('DEV_MIN_CAB_OFFSET', '0'))  # exploration-only test switch
    if min_off > 0:
        cand = [(np.linalg.norm(lib.feats[k][:2] - ff[:2]), k) for k in range(len(lib.names))
                if lib.names[k] not in EXCLUDE and np.linalg.norm(lib.feats[k][:2] - ff[:2]) >= min_off]
        d0, k0 = min(cand)
        name, nf, dist = lib.names[k0], lib.feats[k0], d0
        log('DEV_MIN_CAB_OFFSET=%.3f active -> demo %d' % (min_off, name))
    tcp, act, ev = lib.get(name)
    oc = clamp_off(ff[0:2] - nf[0:2], log, 'cab')
    ok = clamp_off(ff[2:4] - nf[2:4], log, 'cookie')
    oh = clamp_off(ff[4:6] - nf[4:6], log, 'choc')
    off = offset_schedule(len(tcp), ev, oc, ok, oh)
    log('demo %d dist=%.4f feat=%s demo_feat=%s off cab=%s cookie=%s choc=%s n=%d ev=%s' % (
        name, dist, np.round(ff, 3), np.round(nf, 3), np.round(oc, 3), np.round(ok, 3), np.round(oh, 3),
        len(tcp), list(ev)))
    return Reference(tcp, act, ev, off), off, name


def precision_mask(n, ev, guard=25):
    """True where the reference needs fine feedback: around gripper events, while a drawer handle is held,
    and during the final chocolate placement."""
    m = np.zeros(n, bool)
    for e in ev:
        m[max(0, e - guard):e + guard] = True
    for a, b in ((ev[0], ev[1]), (ev[4], ev[5]), (ev[6], ev[7])):
        m[max(0, a - guard):b + guard] = True
    m[max(0, ev[8] + 120):] = True
    return m


def track(robot, ref, log, t_start=0, t_end=None, pacer=None):
    t = t_start
    t_end = ref.n if t_end is None else t_end
    ev = ref.ev
    try:
        fine = precision_mask(ref.n, ev)
    except Exception:  # noqa: BLE001
        fine = np.ones(ref.n, bool)
    corrected = False
    stuck = 0
    maxe = 0.0
    while t < t_end:
        if robot.remaining is not None and robot.remaining <= 0:
            raise EpisodeEnded()
        a, e, re = ref.command(t, robot.pos, robot.rot, KP, KR)
        robot.grip = a[6]
        chunk = CHUNK
        if pacer is not None:
            pacer.tick()
            chunk = pacer.choose(t_end - t, log)
        free = not fine[t]
        if free:
            chunk = max(chunk, FREE_CHUNK)
        rows = []
        for k in range(chunk):
            if t + k >= t_end or (free and k > 0 and fine[t + k]):
                break
            ak = a.copy()
            ak[:6] = np.clip(ref.act[t + k, :6] + (a[:6] - ref.act[t, :6]), -1, 1)
            ak[6] = ref.act[t + k, 6]
            rows.append(list(ak))
        adv = robot.step(rows)
        t += max(0, min(adv, len(rows) + 4))
        stuck = stuck + 1 if adv == 0 else 0
        if stuck > 30:
            raise RuntimeError('simulator not advancing')
        maxe = max(maxe, e)
        if adv and t % 50 < adv:
            log('track t=%d step=%d err=%.4f rerr=%.3f finger=%.4f pos=%s' % (
                t, robot.step_id, e, re, robot.finger, np.round(robot.pos, 3)))
        # measured open-handle correction for the later close grasp
        if not corrected and t >= ev[1] - 2:
            corrected = True
            dy = robot.pos[1] - ref.pos[ev[1], 1]
            dx = robot.pos[0] - ref.pos[ev[1], 0]
            log('open handle measured vs ref: dx=%.4f dy=%.4f finger=%.4f' % (dx, dy, robot.finger))
            d = np.array([np.clip(dx, -0.02, 0.02), np.clip(dy, -0.02, 0.02), 0.0])
            if np.linalg.norm(d) > 0.003:
                tt = np.arange(ref.n)
                w = np.interp(tt, [ev[3] + 20, ev[4] - 40, ev[4] + 5, ev[5] - 30], [0, 1, 1, 0])
                ref.pos += w[:, None] * d[None]
                log('applied close-grasp correction %s' % np.round(d, 4))
        if adv and any(t - adv < x <= t for x in (ev[0] + 15, ev[6] + 15)):
            log('handle grasp check t=%d finger=%.4f' % (t, robot.finger))
    log('track done t=%d maxerr=%.4f' % (t, maxe))
    return t


def main(ctx):
    log = Logger()
    log('controller start')
    pacer = Pacer(time.time())
    r = Robot(ctx, log)
    try:
        per = T.perceive(r, log)
        f = features(per, log)
        lib = DemoLib()
        ref, off, name = build_reference(lib, f, log)
        track(r, ref, log, pacer=pacer)
        log('reference finished without episode end; step=%s' % r.step_id)
        # fallback: release and lower chocolate deeper / retry with primitives
        r.hold(-1, 10)
        p = r.pos
        r.move_to([p[0], p[1], 0.80], DOWN, tol=0.01, rtol=0.1, label='fallback_up')
        per = T.perceive(r, log)
        ch = per['choc']
        if ch is not None and np.hypot(ch['x'] - T.CHOC_NOMINAL[0], ch['y'] - T.CHOC_NOMINAL[1]) < 0.1:
            T.pick(r, (ch['x'] - 0.011, ch['y'] + 0.007), log=log, label='fb_choc')
            if r.finger > 0.02:
                ev = ref.ev
                tgt = ref.pos[ev[7]] + np.array([-0.005, 0.12, 0])
                T.place(r, [tgt[0], tgt[1], 0.73], via_z=0.78, log=log, label='fb_choc_place')
        log('fallback done step=%s' % r.step_id)
    except EpisodeEnded:
        log('episode ended at step %s (remaining %s)' % (r.step_id, r.remaining))
        return
    except Exception:
        log('EXCEPTION ' + traceback.format_exc())
    log('main returning step=%s' % r.step_id)
