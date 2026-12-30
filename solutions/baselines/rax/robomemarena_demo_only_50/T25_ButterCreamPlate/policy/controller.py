"""T25 ButterCreamPlate controller: butter plate1->plate2, then cream plate1->plate2.

Perception: colour segmentation in the fixed agentview camera + depth back-projection
through arena_pixel_to_position (ray/table-plane fallback with the fixed calibration).
Motion: model-predictive delta-EEF servo, replicating the expert's grasp yaw (-45 deg),
travel height and release height measured from the 50 demonstrations.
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

import obsparse  # noqa: E402
import perception  # noqa: E402
import motion  # noqa: E402

HOME_POS = np.array([-0.0585, 0.0, 0.6713])
GRASP_YAW = np.radians(-45.0)
PLACE_YAW = 0.0
TRAVEL_Z = 0.66
HOVER_Z = 0.60
RELEASE_Z = 0.525
Z_MIN, Z_MAX = 0.434, 0.452
LOG_PATH = '/workspace/output/bcp_log.txt'
WALL_LIMIT = 4200.0  # s; status.episode_timeout_seconds is 4500 incl. startup


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.t0 = time.time()
        try:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            self.logf = open(LOG_PATH, 'a')
        except Exception:
            self.logf = None
        try:
            self.ref_agent = np.load(os.path.join(HERE, 'ref_agentview.npy'))
        except Exception:
            self.ref_agent = None
        self.steps = 0
        self.step_limit = None
        self.offset = np.zeros(3)
        self.pos = HOME_POS.copy()
        self.aa = np.array([3.1403, 0.0008, -0.0892])
        self.fingers = np.array([0.039, -0.039])
        self.vel = np.zeros(3)
        self.have_state = False
        self.state_live = True      # positions from proprio (else dead reckoning)
        self.rot_live = True        # orientation from proprio (else integrate commands)
        self.grip_live = True       # finger readings usable
        self.g_open = 0.078
        self.last_obs = None
        self.ended = False
        self.success_seen = False

    # ------------------------------------------------------------ logging
    def log(self, *a):
        msg = '[%7.1fs s=%4d] ' % (time.time() - self.t0, self.steps) + ' '.join(str(x) for x in a)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        if self.logf:
            try:
                self.logf.write(msg + '\n'); self.logf.flush()
            except Exception:
                pass

    # ------------------------------------------------------------ io
    def _ingest(self, reply, need_images=True):
        o = obsparse.parse_reply(reply, self.ref_agent)
        if o.state is not None:
            st = np.array(o.state, float)
            if self.state_live:
                self.pos = st[:3] + self.offset
            if self.rot_live:
                self.aa = st[3:6]
            self.fingers = st[6:8]
            self.have_state = True
        if o.ended:
            self.ended = True
        if o.task_complete:
            self.success_seen = True
        if need_images and 'agentview' in o.rgb or o.step_id is not None:
            self.last_obs = o
        return o

    def observe(self):
        r = self.ctx.call('arena_observe')
        o = self._ingest(r)
        return o

    def status(self):
        try:
            r = self.ctx.call('arena_status')
            txt = next((b.get('text', '') for b in r.get('content', []) if b.get('type') == 'text'), '')
            self.log('arena_status:', txt[:1500])
            try:
                j = json.loads(txt)
            except Exception:
                j = {}
            lim = None; rem = None
            for path, v in obsparse._walk(j):
                if not path or not isinstance(v, int) or isinstance(v, bool):
                    continue
                k = path[-1].lower()
                if rem is None and 'remaining' in k and 'step' in '/'.join(path).lower():
                    rem = v
                if lim is None and ('max_steps' in k or 'step_limit' in k or k == 'horizon' or 'max_episode_steps' in k):
                    lim = v
            if rem is not None:
                self.step_limit = self.steps + rem
            elif lim is not None:
                self.step_limit = lim
            if self.step_limit is not None and self.step_limit < 300:
                self.log('ignoring implausible step limit', self.step_limit)
                self.step_limit = None
            if o_ended(j):
                self.ended = True
        except Exception as ex:
            self.log('arena_status failed', repr(ex))

    def remaining(self):
        if self.step_limit is None:
            return 10 ** 6
        return self.step_limit - self.steps

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(min(1.0, max(-1.0, x))) for x in r] for r in rows]
        if not self.state_live or not self.rot_live:
            p, v, R = self.pos.copy(), self.vel.copy(), motion.rotvec_to_mat(self.aa)
            for r in rows:
                v = motion.A_POS * v + motion.B_POS * np.array(r[:3])
                p = p + v
                R = motion.rotvec_to_mat(np.array(r[3:6]) * motion.B_ROT) @ R
            if not self.state_live:
                self.pos = p
            if not self.rot_live:
                self.aa = motion.mat_to_rotvec(R)
        if time.time() - self.t0 > WALL_LIMIT:
            self.log('wall-time guard reached')
            self.ended = True
            raise EpisodeEnded()
        for i in range(0, len(rows), 100):
            chunk = rows[i:i + 100]
            try:
                r = self.ctx.call('arena_step', actions=chunk)
            except Exception as ex:
                self.log('arena_step error: %r' % (ex,))
                try:
                    self.observe()
                except Exception:
                    self.ended = True
                if self.ended:
                    raise EpisodeEnded()
                r = self.ctx.call('arena_step', actions=chunk)
            self.steps += len(chunk)
            had = self.have_state
            self.have_state = False
            self._ingest(r, need_images=True)
            if not self.have_state:
                self.have_state = had
                if not self.ended:
                    self.observe()
            if self.ended:
                self.log('episode ended (success flag=%s)' % self.success_seen)
                raise EpisodeEnded()

    # ------------------------------------------------------------ motion
    def move(self, target, yaw, grip, tol=0.004, yaw_tol=np.radians(3), max_steps=80, chunk=4,
             vmax=1.0, kp=12.0, stall_steps=None, name=''):
        target = np.asarray(target, float)
        used = 0; best = 1e9; since_best = 0
        while used < max_steps:
            err = target - self.pos
            eyaw = motion.rot_error(self.aa, yaw)
            if np.linalg.norm(err) < tol and np.linalg.norm(eyaw) < yaw_tol and np.linalg.norm(self.vel) < 0.004:
                return True
            n = min(chunk, max_steps - used)
            rows, ppos, pvel = motion.plan_rows(self.pos, self.vel, self.aa, target, yaw, grip, n, kp=kp, vmax=vmax)
            before = self.pos.copy()
            self.step(rows)
            used += n
            # velocity estimate: blend model prediction with observed displacement
            obs_v = (self.pos - before) / max(1, n)
            self.vel = 0.5 * pvel + 0.5 * obs_v if n > 1 else (self.pos - before)
            d = np.linalg.norm(target - self.pos)
            if d < best - 0.001:
                best = d; since_best = 0
            else:
                since_best += n
            if stall_steps is not None and since_best >= stall_steps:
                self.log('move %s stalled at err %.4f' % (name, d))
                return False
        self.log('move %s timeout err %s' % (name, np.round(target - self.pos, 4)))
        return False

    def hold(self, grip, n, yaw=None):
        tgt = self.pos.copy()
        yaw = motion.yaw_of(self.aa) if yaw is None else yaw
        left = n
        while left > 0:
            k = min(left, 5)
            rows, _, _ = motion.plan_rows(self.pos, self.vel, self.aa, tgt, yaw, grip, k, kp=8.0, vmax=0.3)
            before = self.pos.copy()
            self.step(rows)
            self.vel = (self.pos - before) / k
            left -= k

    def gap(self):
        return float(abs(self.fingers[0]) + abs(self.fingers[1]))

    def holding(self):
        if not self.grip_live:
            return True
        return self.gap() > max(0.006, 0.08 * self.g_open)


def o_ended(j):
    for path, v in obsparse._walk(j):
        if path and path[-1].lower() in ('episode_ended',) and v is True:
            return True
    return False


# ---------------------------------------------------------------- perception glue
def make_locate(rb, obs):
    sid = obs.step_id

    def locate(pix):
        if sid is None:
            return None
        sel = [{'camera': 'agentview', 'u': float(u), 'v': float(v)} for (u, v) in pix[:32]]
        r = rb.ctx.call('arena_pixel_to_position', observation_step_id=int(sid), selections=sel,
                        depth_window_radius=0)
        pts = obsparse.parse_points(r)
        if pts is None:
            txt = next((b.get('text', '') for b in r.get('content', []) if b.get('type') == 'text'), '')
            rb.log('could not parse pixel_to_position reply:', txt[:600])
        return pts
    return locate


def perceive(rb, want, tries=3):
    det = {}
    for k in range(tries):
        o = rb.observe()
        if 'agentview' not in o.rgb:
            rb.log('no agentview image in observation; keys', list(o.meta.keys())[:20], 'n_images', len(o.images))
            continue
        det = perception.detect(o.rgb['agentview'], make_locate(rb, o), rb.log, want=want)
        summary = {n: (np.round(d['xy'], 4).tolist(), None if d.get('top') is None else round(d['top'], 4), d['method'], d.get('area'))
                   for n, d in det.items() if not n.startswith('_')}
        rb.log('perceive', want, summary)
        if all(w in det for w in want):
            return det
        rb.hold(-1, 2)
    return det


# ---------------------------------------------------------------- skills
def grasp_z(det_obj):
    top = det_obj.get('top')
    if top is None:
        return 0.442
    return float(np.clip(top - 0.020, Z_MIN, Z_MAX))


def pick(rb, name, det_obj):
    xy = np.asarray(det_obj['xy'], float)
    zg = grasp_z(det_obj)
    rb.log('pick %s at xy=%s zg=%.3f' % (name, np.round(xy, 4), zg))
    # 1. above the object, rotate to grasp yaw, open
    rb.move([xy[0], xy[1], max(HOVER_Z, rb.pos[2] - 0.0)], GRASP_YAW, -1, tol=0.008, yaw_tol=np.radians(4),
            max_steps=70, chunk=4, name='hover')
    # 2. fast descent to 3 cm above grasp height
    rb.move([xy[0], xy[1], zg + 0.03], GRASP_YAW, -1, tol=0.005, yaw_tol=np.radians(2.5), max_steps=50, chunk=3,
            vmax=0.8, name='pre-grasp')
    # 3. slow final descent
    rb.move([xy[0], xy[1], zg], GRASP_YAW, -1, tol=0.003, yaw_tol=np.radians(2.5), max_steps=40, chunk=2,
            vmax=0.3, stall_steps=10, name='descend')
    # 4. close
    rb.hold(1, 24, yaw=GRASP_YAW)
    rb.log('closed: gap=%.4f pos=%s' % (rb.gap(), np.round(rb.pos, 4)))
    # 5. lift slowly first, then to travel height
    rb.move([rb.pos[0], rb.pos[1], zg + 0.06], GRASP_YAW, 1, tol=0.01, max_steps=25, chunk=3, vmax=0.5, name='lift1')
    ok = rb.holding()
    rb.log('lifted: gap=%.4f holding=%s' % (rb.gap(), ok))
    return ok


def place(rb, name, plate_xy):
    px, py = float(plate_xy[0]), float(plate_xy[1])
    rb.move([rb.pos[0], rb.pos[1], TRAVEL_Z], GRASP_YAW, 1, tol=0.015, yaw_tol=np.radians(10), max_steps=30, chunk=4,
            name='lift2')
    rb.move([px, py, TRAVEL_Z], PLACE_YAW, 1, tol=0.008, yaw_tol=np.radians(4), max_steps=80, chunk=4, name='transit')
    if not rb.holding():
        rb.log('object lost during transit (gap %.4f)' % rb.gap())
    rb.move([px, py, RELEASE_Z], PLACE_YAW, 1, tol=0.004, yaw_tol=np.radians(3), max_steps=50, chunk=3, vmax=0.8,
            name='lower')
    rb.hold(1, 4, yaw=PLACE_YAW)
    rb.hold(-1, 15, yaw=PLACE_YAW)
    rb.log('released %s over plate2 at %s' % (name, np.round(rb.pos, 4)))
    rb.move([px, py, TRAVEL_Z], PLACE_YAW, -1, tol=0.015, yaw_tol=np.radians(10), max_steps=30, chunk=4, name='retreat')


def clear_view(rb):
    """Move the empty arm out of the table region seen by agentview."""
    rb.move([0.0, 0.0, TRAVEL_Z], motion.yaw_of(rb.aa), -1, tol=0.03, yaw_tol=np.radians(30), max_steps=40, chunk=5,
            name='clear')


def on_plate(rb, name, plate_xy, radius=0.07):
    o = rb.observe()
    if 'agentview' not in o.rgb:
        return None
    ok, loc = perception.object_near(o.rgb['agentview'], name, plate_xy, radius)
    rb.log('check %s on plate2: %s (%s)' % (name, ok, None if loc is None else np.round(loc['xy'], 3).tolist()))
    return ok


def transfer(rb, name, plate_xy, first_det, max_attempts=3):
    det_obj = first_det
    for attempt in range(max_attempts):
        if rb.remaining() < 120:
            rb.log('not enough steps left for %s attempt %d' % (name, attempt))
            return False
        if det_obj is None:
            clear_view(rb)
            d = perceive(rb, (name,))
            det_obj = d.get(name)
            if det_obj is None:
                rb.log('%s not found' % name)
                return False
        held = pick(rb, name, det_obj)
        if not held:
            rb.log('%s grasp failed (attempt %d)' % (name, attempt))
            rb.hold(-1, 8)
            rb.move([rb.pos[0], rb.pos[1], TRAVEL_Z], motion.yaw_of(rb.aa), -1, tol=0.02, max_steps=30, name='up')
            det_obj = None
            continue
        place(rb, name, plate_xy)
        res = on_plate(rb, name, plate_xy)
        if res is None or res:
            return True
        rb.log('%s not on plate2 after release; retrying' % name)
        det_obj = None
    return False


def run(rb):
    rb.status()
    o = rb.observe()
    rb.log('obs meta keys:', list(o.meta.keys())[:30], 'images:', [(lab[:80], a.shape, str(a.dtype)) for lab, a in o.images])
    rb.log('first reply text:', ' | '.join(t[:800] for t in o.texts))
    rb.log('state:', None if o.state is None else np.round(o.state, 4).tolist(), 'step_id:', o.step_id)
    if o.state is not None:
        st = np.array(o.state, float)
        p = st[:3]
        if np.linalg.norm(p - HOME_POS) > 0.05:
            if np.linalg.norm(p - HOME_POS) < 1.5:
                rb.offset = HOME_POS - p
                rb.log('state frame offset applied', np.round(rb.offset, 4))
            else:
                rb.state_live = False
                rb.log('WARNING: implausible state position; dead reckoning')
            rb.pos = HOME_POS.copy()
        R = motion.rotvec_to_mat(st[3:6])
        if R[2, 2] > -0.95 or abs(motion.yaw_of(st[3:6])) > np.radians(20):
            rb.rot_live = False
            rb.aa = np.array([3.1403, 0.0008, -0.0892])
            rb.log('WARNING: orientation not as expected (R22=%.3f); integrating rotation commands' % R[2, 2])
        g = abs(st[6]) + abs(st[7])
        rb.g_open = g
        if not (0.05 < g < 0.1):
            rb.grip_live = False
            rb.log('WARNING: finger readings unusable (gap %.4f); assuming grasps hold' % g)
    else:
        rb.state_live = rb.rot_live = rb.grip_live = False
        rb.log('WARNING: no proprio state parsed; using dead reckoning')
    det = perceive(rb, ('butter', 'cream', 'plate2'))
    if 'plate2' in det:
        plate_xy = det['plate2']['xy']
    else:
        plate_xy = np.array([0.175, 0.122])  # mean expert release point over the demos
        rb.log('plate2 not found; using prior centre', plate_xy)
    transfer(rb, 'butter', plate_xy, det.get('butter'))
    # cream: re-detect (it may have moved when the butter was removed)
    d2 = perceive(rb, ('cream',))
    cr = d2.get('cream')
    if cr is not None and 'cream' in det and np.linalg.norm(cr['xy'] - det['cream']['xy']) > 0.12:
        rb.log('cream re-detection jumped; clearing view and retrying')
        clear_view(rb)
        d2 = perceive(rb, ('cream',))
        cr = d2.get('cream', det.get('cream'))
    if cr is None:
        cr = det.get('cream')
    transfer(rb, 'cream', plate_xy, cr)
    rb.log('done; steps used', rb.steps)


def main(ctx):
    rb = Robot(ctx)
    try:
        run(rb)
    except EpisodeEnded:
        rb.log('episode ended; steps', rb.steps)
    except Exception:
        rb.log('controller error:\n' + traceback.format_exc())
        # keep going? try nothing more; never raise
    finally:
        try:
            rb.log('final: success_flag=%s ended=%s steps=%d' % (rb.success_seen, rb.ended, rb.steps))
        except Exception:
            pass
