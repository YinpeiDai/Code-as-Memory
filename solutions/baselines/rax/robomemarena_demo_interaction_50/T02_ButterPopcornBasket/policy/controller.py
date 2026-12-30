"""T02_ButterPopcornBasket controller: perceive -> pick butter -> basket -> pick popcorn -> same basket."""
import json, time, os, sys, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import percept as pc

LOG = []
OUT = '/workspace/output'

T0 = time.time()

def log(*a):
    s = '[%6.1f] ' % (time.time() - T0) + ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)

# ---------------- defaults (demo means, used only as fallback / sanity bounds) -------------
DEF_BUTTER = np.array([-0.021, -0.018])
DEF_POPCORN = np.array([-0.019, -0.238])
DEF_BASKET = np.array([-0.020, 0.200])
GRASP_Z = 0.433          # tcp z at grasp (table ~0.43)
RELEASE_Z = 0.655        # tcp z at release above basket
TRANSIT_Z = 0.80
VIEW_POSE = np.array([-0.058, 0.0, 0.671])   # start pose, wrist sees whole table
GAIN = 0.27  # measured: displacement per step / commanded delta (demo fit)
R_TGT = np.diag([1.0, -1.0, -1.0])           # gripper pointing down (axis-angle (pi,0,0))


def aa_to_R(v):
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx

def R_to_aa(R):
    c = (np.trace(R) - 1) / 2; c = np.clip(c, -1, 1); th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if np.pi - th < 1e-3:
        # near pi: axis from diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = np.argmax(ax)
        ax[(i + 1) % 3] = np.copysign(ax[(i + 1) % 3], R[i, (i + 1) % 3])
        ax[(i + 2) % 3] = np.copysign(ax[(i + 2) % 3], R[i, (i + 2) % 3])
        return ax / np.linalg.norm(ax) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = None
        self.ended = False
        self.steps = 0
        self.t0 = time.time()

    def _meta(self, reply):
        m = json.loads(reply['content'][0]['text'])
        self.meta = m
        self.ended = bool(m.get('episode_ended'))
        return m

    def observe(self):
        r = self.ctx.call('arena_observe')
        self._meta(r)
        return pc.decode_obs(r)

    @property
    def state(self):
        return np.array(self.meta['state'], float)

    def step(self, rows):
        if self.ended:
            return
        r = self.ctx.call('arena_step', actions=[list(map(float, x)) for x in rows])
        self._meta(r)
        self.steps += len(rows)
        return r

    def rot_cmd(self):
        Rc = aa_to_R(self.state[3:6])
        err = R_to_aa(R_TGT @ Rc.T)
        return np.clip(err / 0.5 * 1.0, -0.3, 0.3)

    def servo(self, target, grip, tol=0.004, vmax=1.0, k=1.5, max_steps=200, chunk=6, settle=0):
        """Closed-loop move of tcp to target xyz. Each call sends `chunk` rows planned with a
        first-order model (displacement/step ~= GAIN * commanded delta), then re-measures."""
        target = np.asarray(target, float)
        n = 0
        while n < max_steps and not self.ended:
            e = target - self.state[:3]
            if np.linalg.norm(e) < tol:
                break
            rot = self.rot_cmd()
            rows = []
            for _ in range(chunk):
                a = np.clip(e / 0.05 * k, -vmax, vmax)
                rows.append(list(a) + list(rot) + [grip])
                e = e - GAIN * 0.05 * a
                rot = rot * (1 - GAIN)
                if np.linalg.norm(e) < tol * 0.5:
                    break
            self.step(rows)
            n += len(rows)
        if settle and not self.ended:
            e = target - self.state[:3]
            a = np.clip(e / 0.05 * 1.0, -vmax, vmax)
            self.step([list(a) + list(self.rot_cmd()) + [grip]] + [[0, 0, 0, 0, 0, 0, grip]] * (settle - 1))
            n += settle
        return float(np.linalg.norm(target - self.state[:3])), n

    def gripper(self, grip, steps):
        """Hold pose, actuate gripper for `steps` (one call)."""
        if self.ended:
            return
        rot = self.rot_cmd()
        self.step([list(rot * 0) + [0, 0, 0] + [grip]] * steps)

    @property
    def finger_gap(self):
        s = self.state
        return float(s[6] - s[7])


# ---------------- perception ---------------------------------------------------------------
def perceive_objects(obs, basket=None):
    """Flat boxes on the table, outside basket regions. Butter = reddish, popcorn = not."""
    P = pc.backproject(obs['depth']['wrist'], obs['K']['wrist'], obs['E']['wrist'])
    zt, blobs = pc.detect_table_objects(obs['rgb']['wrist'], P)
    cand = []
    for b in blobs:
        exy = max(b['ext'][0], b['ext'][1])
        flat = b['ext'][2] < 0.03
        size_ok = 0.025 < exy < 0.12 and b['n'] > 80
        away = basket is None or np.abs(b['xyz'][:2] - basket).max() > 0.10
        away2 = basket is None or not (abs(b['xyz'][1] - basket[1]) < 0.11 and b['xyz'][0] > basket[0] - 0.1)
        ok = flat and size_ok and away and away2
        log('  blob n=%d xyz=%s ext=%s red=%.1f %s' % (b['n'], np.round(b['xyz'], 3), np.round(b['ext'], 3), b['redness'], 'OK' if ok else 'rej'))
        if ok:
            cand.append(b)
    reds = [b for b in cand if b['redness'] > 35]
    blues = [b for b in cand if b['redness'] <= 35]
    butter = min(reds, key=lambda b: np.linalg.norm(b['xyz'][:2] - DEF_BUTTER)) if reds else None
    popcorn = min(blues, key=lambda b: np.linalg.norm(b['xyz'][:2] - DEF_POPCORN)) if blues else None
    return zt, butter, popcorn


def perceive_basket(obs, prev=None):
    P = pc.backproject(obs['depth']['agentview'], obs['K']['agentview'], obs['E']['agentview'])
    Z = P[..., 2]
    m = np.isfinite(Z) & (Z > 0.53) & (Z < 0.63) & (P[..., 1] > 0.05) & (P[..., 1] < 0.4) & (P[..., 0] < 0.05) & (P[..., 0] > -0.3)
    p = P[m]
    if len(p) < 50:
        log('  basket: too few pts', len(p))
        return (prev if prev is not None else DEF_BASKET).copy()
    y = (np.percentile(p[:, 1], 1) + np.percentile(p[:, 1], 99)) / 2
    xmin = np.percentile(p[:, 0], 1)
    x = xmin + 0.078
    est = np.array([x, y])
    log('  basket pts=%d est=%s' % (len(p), np.round(est, 3)))
    if np.linalg.norm(est - DEF_BASKET) > 0.08:
        log('  basket estimate implausible -> previous/default')
        return (prev if prev is not None else DEF_BASKET).copy()
    return est


# ---------------- task phases -------------------------------------------------------------
def pick(rb, xy, name):
    log('pick %s at %s' % (name, np.round(xy, 3)))
    rb.servo([xy[0], xy[1], 0.53], -1, tol=0.006, vmax=1.0)
    rb.servo([xy[0], xy[1], GRASP_Z + 0.03], -1, tol=0.004, vmax=0.5)
    rb.servo([xy[0], xy[1], GRASP_Z], -1, tol=0.003, vmax=0.25, max_steps=80, settle=5)
    rb.gripper(1, 25)
    gap = rb.finger_gap
    log('  grasp gap=%.4f pos=%s' % (gap, np.round(rb.state[:3], 3)))
    rb.servo([xy[0], xy[1], GRASP_Z + 0.06], 1, tol=0.006, vmax=0.5)
    rb.servo([xy[0], xy[1], TRANSIT_Z], 1, tol=0.01, vmax=1.0)
    gap2 = rb.finger_gap
    log('  after lift gap=%.4f' % gap2)
    return gap2 > 0.01


def place(rb, bxy):
    log('place at %s' % np.round(bxy, 3))
    rb.servo([bxy[0], bxy[1], TRANSIT_Z], 1, tol=0.008, vmax=1.0)
    rb.servo([bxy[0], bxy[1], RELEASE_Z], 1, tol=0.004, vmax=0.6, settle=3)
    rb.gripper(-1, 15)
    rb.servo([bxy[0], bxy[1], TRANSIT_Z], -1, tol=0.01, vmax=1.0)


def go_view(rb, keep_grip=-1):
    p = rb.state[:3]
    if p[2] < 0.6:
        rb.servo([p[0], p[1], 0.7], keep_grip, tol=0.01)
    target = VIEW_POSE if keep_grip < 0 else np.array([VIEW_POSE[0], VIEW_POSE[1], TRANSIT_Z])
    rb.servo(target, keep_grip, tol=0.008, settle=3)
    return rb.observe()


def run(ctx):
    rb = Robot(ctx)
    obs = rb.observe()
    log('start state', np.round(rb.state, 3), 'ended', rb.ended)
    basket = perceive_basket(obs)
    done = {'butter': False, 'popcorn': False}
    for name in ['butter', 'popcorn']:
        for attempt in range(4):
            if rb.ended:
                break
            if attempt > 0 or name == 'popcorn':
                obs = go_view(rb)
            zt, butter, popcorn = perceive_objects(obs, basket)
            blob = butter if name == 'butter' else popcorn
            if blob is None:
                log('%s not found on table (attempt %d)' % (name, attempt))
                if attempt > 0:
                    # presumably already in basket
                    done[name] = True
                    break
                xy = DEF_BUTTER if name == 'butter' else DEF_POPCORN
            else:
                xy = blob['xyz'][:2]
            ok = pick(rb, xy, name)
            if not ok:
                log('  grasp failed, retry')
                continue
            obs_b = go_view(rb, keep_grip=1)
            basket = perceive_basket(obs_b, basket)
            place(rb, basket)
            # verify: object no longer on the table
            if rb.ended:
                done[name] = True
                break
            obs = go_view(rb)
            zt, b2, p2 = perceive_objects(obs, basket)
            still = b2 if name == 'butter' else p2
            if still is None:
                done[name] = True
                log('  %s placed (not on table)' % name)
                break
            log('  %s still on table at %s, retry' % (name, np.round(still['xyz'], 3)))
        if rb.ended:
            break
    log('finished: ended=%s steps=%d wall=%.1fs done=%s' % (rb.ended, rb.steps, time.time() - rb.t0, done))
    return rb


def main(ctx):
    try:
        run(ctx)
    except Exception:
        log('EXC ' + traceback.format_exc())
    finally:
        try:
            os.makedirs(OUT, exist_ok=True)
            with open(os.path.join(OUT, 'controller_log.txt'), 'w') as f:
                f.write('\n'.join(LOG))
        except Exception:
            pass
