"""InterceptMedium controller: block the rolling ball level with the target, then push it in.

Stages:
  block  - closed gripper goes to the ball's line (x = target_x - 0.205), stops at y ~ target_y + R_C
           and waits; the ball rolls into it and stops.
  push   - repeatedly: get behind the ball on the line target->ball (lifting over it if needed),
           then strike / follow along that line toward the target.
"""
import json, math, os, time, traceback
import numpy as np

from mcpio import parse_reply, parse_state, parse_step_id, parse_ended, parse_success, find_calibration, walk
from perception import ball_mask, ring_mask, largest_blob, ray_plane

FRONT_K = np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]])
FRONT_E = np.array([[0., 1., 0., 0.],
                    [0.78086877, 0., -0.62469506, 0.14055645],
                    [-0.62469506, 0., -0.78086877, 0.6559298]])
BALL_R = 0.02
PATH_DX = -0.205        # ball line x minus target x (56 demos: -0.205 +- 0.003)
R_C = 0.032             # ball centre to TCP contact distance (closed gripper), estimate
Z_LOW = 0.02
Z_HIGH = 0.075
KP, KD = 15.0, 15.0
MAX_ITERS = 400
CATCH = bool(int(os.environ.get('IC_CATCH', '1')))
G_PRIOR = 0.07
ARC = bool(int(os.environ.get('IC_ARC', '1')))
CATCH_ZONE_STEPS = float(os.environ.get('IC_CZ', '6'))
CATCH_SHIFT = float(os.environ.get('IC_CS', '0.05'))
CATCH_RATIO = float(os.environ.get('IC_CR', '0.5'))


def in_place_or_low(pos):
    return pos[2] < Z_LOW + 0.015
WALL_LIMIT = 3900.0
OUT = '/workspace/output'


def log(fh, **kw):
    try:
        fh.write(json.dumps(kw, default=lambda o: np.asarray(o).round(4).tolist()) + '\n'); fh.flush()
    except Exception:
        pass


def rotvec_to_mat(r):
    th = float(np.linalg.norm(r))
    if th < 1e-9:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2)); th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > math.pi - 1e-3:
        # near pi: axis from diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = int(np.argmax(ax)); ax = R[:, i] + np.eye(3)[:, i]; ax /= np.linalg.norm(ax)
        return ax * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


class BallTracker:
    def __init__(self):
        self.hist = []  # (t, xy)

    def add(self, t, xy):
        if self.hist:
            tp, pp = self.hist[-1]
            pred = self.predict(t)
            if pred is not None and np.linalg.norm(xy - pred) > 0.03:
                # collision / jump: restart history from the last point
                self.hist = [self.hist[-1]] if t - tp <= 2 else []
        self.hist.append((t, np.array(xy, float)))
        self.hist = self.hist[-6:]

    def vel(self):
        h = [x for x in self.hist[-4:]]
        if len(h) < 2:
            return np.zeros(2)
        ts = np.array([a for a, _ in h], float); ps = np.array([b for _, b in h])
        if ts[-1] - ts[0] <= 0:
            return np.zeros(2)
        A = np.c_[ts - ts.mean(), np.ones(len(ts))]
        sol = np.linalg.lstsq(A, ps, rcond=None)[0]
        return sol[0]

    def last(self):
        return self.hist[-1] if self.hist else None

    def predict(self, t):
        if not self.hist:
            return None
        tl, pl = self.hist[-1]
        return pl + self.vel() * (t - tl)


class Controller:
    def __init__(self, ctx):
        self.ctx = ctx
        os.makedirs(OUT, exist_ok=True)
        self.fh = open(os.path.join(OUT, 'controller_log.jsonl'), 'a')
        self.t0 = time.time()
        self.t = 0                 # executed env steps
        self.K, self.E = FRONT_K, FRONT_E
        self.target = None
        self.target_samples = []
        self.tracker = BallTracker()
        self.ball_seen_t = -1
        self.ball_x_samples = []
        self.prev_pos = None
        self.dyn_hist = []
        self.last_action = None
        self.vel = np.zeros(3)
        self.R0 = None
        self.rot_on = True
        self.rot_err_hist = []
        self.stage = 'block'
        self.yw = None
        self.catching = False
        self.caught = False
        self.hold_y = None
        self.s_catch = None
        self.sub = 'reposition'
        self.ended = False
        self.success = False
        self.state = None
        self.front = None
        self.step_id = None
        self.pos_offset = np.zeros(3)
        self.first_meta_saved = False

    # ---------------- I/O ----------------
    def _ingest(self, reply, source):
        p = parse_reply(reply)
        meta = p['meta']
        if not self.first_meta_saved and meta:
            try:
                with open(os.path.join(OUT, f'first_{source}_meta.json'), 'w') as f:
                    json.dump(meta, f, indent=1, default=str)
                    f.write('\n#images: %s\n' % [(l, list(im.shape)) for l, im in p['images']])
                self.first_meta_saved = source == 'observe'
            except Exception:
                pass
        if parse_ended(meta):
            self.ended = True
        if parse_success(meta):
            self.success = True
        st = parse_state(meta)
        sid = parse_step_id(meta)
        if sid is not None:
            self.step_id = sid
        if st is not None:
            self.state = st
        if p['front'] is not None:
            self.front = p['front']
        K, E = find_calibration(meta, 'front')
        if K is not None and E is not None and getattr(self, '_calib_checked', False) is False:
            self._calib_checked = True
            C1 = -E[:, :3].T @ E[:, 3]; C0 = -FRONT_E[:, :3].T @ FRONT_E[:, 3]
            log(self.fh, ev='calib', K=K, E=E, cam_center=C1, ref_center=C0)
            # use live calibration only if it looks like a sane rotation
            if abs(np.linalg.det(E[:, :3]) - 1) < 0.05 and np.linalg.norm(C1 - C0) < 0.3:
                self.K, self.E = K, E
        return p

    def observe(self):
        r = self.ctx.call('mikasa_observe')
        return self._ingest(r, 'observe')

    def step(self, action):
        a = [float(np.clip(x, -1, 1)) for x in action]
        self.prev_pos = self.tcp_pos()
        r = self.ctx.call('mikasa_step', actions=[a])
        self.t += 1
        self.front = None
        p = self._ingest(r, 'step')
        if self.front is None or self.state is None or p['meta'] == {} or parse_state(p['meta']) is None:
            if not self.ended:
                self.observe()
        cur = self.tcp_pos()
        if self.prev_pos is not None and cur is not None:
            vnew = cur - self.prev_pos
            self.dyn_hist.append((self.vel.copy(), np.array(a[:3]), vnew))
            self.vel = vnew

    def tcp_pos(self):
        if self.state is None:
            return None
        return self.state[0] + self.pos_offset

    # ---------------- perception ----------------
    def find_target(self):
        im = self.front
        if im is None:
            return None
        m = ring_mask(im)
        # never count ball pixels
        m &= ~ball_mask(im)
        ys, xs = np.nonzero(m)
        if len(ys) < 60:
            return None
        P = ray_plane(xs.astype(float), ys.astype(float), self.K, self.E, 0.0)[:, :2]
        c = np.median(P, 0)
        for _ in range(3):
            k = np.linalg.norm(P - c, axis=1) < 0.13
            if k.sum() < 30:
                return None
            c = P[k].mean(0)
        return c

    def find_ball(self):
        im = self.front
        if im is None:
            return None
        m = ball_mask(im)
        ys, xs = largest_blob(m)
        if len(ys) < 10:
            return None
        edge = xs.min() <= 1 or xs.max() >= im.shape[1] - 2 or ys.min() <= 1 or ys.max() >= im.shape[0] - 2
        u, v = xs.mean(), ys.mean()
        P = ray_plane(np.array([u]), np.array([v]), self.K, self.E, BALL_R)[0]
        return dict(xy=P[:2], n=int(len(ys)), edge=bool(edge))

    # ---------------- control ----------------
    def gain_estimate(self):
        """Steady-state velocity per unit action (m/step), fitted online: v' = alpha v + beta a."""
        H = self.dyn_hist[-25:]
        if len(H) < 6:
            return G_PRIOR
        X = []; Y = []
        for vp, a, vn in H:
            for ax in range(3):
                X.append([vp[ax], a[ax]]); Y.append(vn[ax])
        X = np.array(X); Y = np.array(Y)
        lam = 0.02
        A = X.T @ X + lam * np.eye(2); bvec = X.T @ Y + lam * np.array([0.6, 0.03])
        try:
            al, be = np.linalg.solve(A, bvec)
        except Exception:
            return G_PRIOR
        al = float(np.clip(al, 0.0, 0.9)); be = float(np.clip(be, 0.01, 0.06))
        return float(np.clip(be / (1 - al), 0.035, 0.12))

    def move_action(self, sp, grip=1.0, max_norm=1.0, v_ff=None):
        pos = self.tcp_pos()
        a = np.zeros(7)
        if pos is not None:
            err = np.asarray(sp, float) - pos
            vf = np.zeros(3) if v_ff is None else np.r_[np.asarray(v_ff, float)[:2], 0.0]
            g = self.gain_estimate()
            d = KP * err + KD * (vf - self.vel) + vf / g
            n = np.max(np.abs(d))
            if n > max_norm:
                d = d * (max_norm / n)
            a[:3] = d
        a[3:6] = self.rot_action()
        a[6] = grip
        return a

    def rot_action(self):
        if self.state is None or not self.rot_on:
            return np.zeros(3)
        try:
            Rc = rotvec_to_mat(self.state[1])
            if self.R0 is None:
                self.R0 = Rc
                return np.zeros(3)
            e = mat_to_rotvec(self.R0 @ Rc.T)
            en = float(np.linalg.norm(e))
            self.rot_err_hist.append(en)
            h = self.rot_err_hist[-5:]
            if len(h) == 5 and h[-1] > 0.15 and all(h[i + 1] > h[i] for i in range(4)):
                self.rot_on = False  # diverging: frame convention mismatch, stop correcting
                log(self.fh, ev='rot_disabled', err=h)
                return np.zeros(3)
            if en < 0.03:
                return np.zeros(3)
            return np.clip(0.3 * e / 0.1, -0.5, 0.5)
        except Exception:
            return np.zeros(3)

    def update_perception(self):
        if self.target is None or len(self.target_samples) < 3:
            tg = self.find_target()
            if tg is not None:
                self.target_samples.append(tg)
                self.target = np.median(np.array(self.target_samples), 0)
        b = self.find_ball()
        if b is not None and not b['edge'] and b['n'] >= 15:
            self.tracker.add(self.t, b['xy'])
            self.ball_seen_t = self.t
            if self.stage == 'block' and len(self.ball_x_samples) < 8:
                self.ball_x_samples.append(b['xy'][0])
        return b

    def ball_now(self):
        if self.ball_seen_t < 0:
            return None, None
        lost = self.t - self.ball_seen_t
        if lost > 6:
            return None, None
        return self.tracker.predict(self.t), self.tracker.vel()

    def decide(self):
        pos = self.tcp_pos()
        T = self.target
        b, vb = self.ball_now()
        info = {}
        if T is None:
            # cannot see target yet: hold a safe height
            return self.move_action([pos[0], pos[1], max(pos[2], 0.15)] if pos is not None else [0, 0, 0]), info
        if self.stage == 'block':
            xline = T[0] + PATH_DX
            if len(self.ball_x_samples) >= 3:
                xline = float(np.median(self.ball_x_samples))
            if self.yw is None:
                self.yw = T[1] - (CATCH_SHIFT if CATCH else 0.0)
            W = np.array([xline, self.yw + R_C, Z_LOW])
            if b is not None:
                vy = vb[1]
                # time check: will we be in place before the ball arrives?
                dxy = np.linalg.norm(W[:2] - pos[:2]); dz = abs(W[2] - pos[2])
                eta_robot = max(dxy, dz) / 0.03 + 3
                in_place = dxy < 0.015 and dz < 0.015
                if not in_place and vy > 0.005 and not self.catching:
                    eta_ball = (W[1] - R_C - b[1]) / vy
                    if eta_ball < eta_robot + 2:
                        self.yw = min(max(self.yw, b[1] + vy * (eta_robot + 3)), 0.32)
                        W[1] = self.yw + R_C
                info.update(W=W, vy=vy)
                gap = W[1] - R_C - b[1]
                if CATCH and in_place_or_low(pos) and vy > 0.008 and gap < CATCH_ZONE_STEPS * vy + 0.01 and not self.caught:
                    # soft catch: retreat in +y so the ball meets the gripper with small relative speed
                    self.catching = True
                if self.catching and not self.caught:
                    gap_now = pos[1] - R_C - b[1]
                    if self.s_catch is None:
                        self.s_catch = W[1]
                    rel_v = vy - self.vel[1]
                    if gap_now < 0.006 or (gap_now < 0.025 and rel_v < 0.004) or vy < self.vel[1] + 0.002:
                        self.caught = True
                        # stop smoothly ahead of the current position (never move back into the ball)
                        self.hold_y = pos[1] + max(self.vel[1], 0.0) * 2.0
                    else:
                        ramp = min(1.0, max(0.0, (CATCH_ZONE_STEPS * vy + 0.01 - gap) / (2.0 * vy)))
                        self.s_catch += CATCH_RATIO * vy * ramp
                        W = np.array([xline, self.s_catch + 2.0 * CATCH_RATIO * vy * ramp, Z_LOW])
                if self.caught:
                    W = np.array([xline, self.hold_y, Z_LOW])
                stopped = (b[1] > W[1] - R_C - 0.03) and vy < 0.006 and (not self.catching or self.caught)
                passed = b[1] > W[1] + 0.01
                bounced = vy < -0.003 and b[1] > W[1] - R_C - 0.08
                deflected = abs(b[0] - xline) > 0.03 and b[1] > W[1] - 0.1
                if stopped or passed or bounced or deflected:
                    self.stage = 'push'; self.sub = 'reposition'
                    log(self.fh, ev='to_push', t=self.t, why=dict(stopped=stopped, passed=passed, bounced=bounced, deflected=deflected), ball=b, vb=vb)
                    return self.decide()
            return self.move_action(W), info
        # ---------------- push ----------------
        if b is None:
            # lost ball: rise a little to unocclude and wait
            return self.move_action([pos[0], pos[1], max(pos[2], 0.12)]), dict(lost=True)
        spd = np.linalg.norm(vb)
        lead = 0.0
        if spd > 0.003:
            if self.sub == 'strike':
                lead = 0.0
            else:
                # intercept a slowly moving ball: lead by the expected repositioning time
                # (shrinks to 0 near the pre-push point; velocity feed-forward does the rest)
                lead = float(np.clip(np.linalg.norm(pos[:2] - (b - (R_C + 0.045) * (T - b) / max(np.linalg.norm(T - b), 1e-6))) / 0.03, 0, 12))
        bp = b + vb * lead
        d = T - bp; dist_bt = np.linalg.norm(d)
        u = d / max(dist_bt, 1e-6)
        p = pos[:2]
        rel = p - bp; rd = np.linalg.norm(rel)
        cosang = float(np.dot(rel / max(rd, 1e-6), -u))
        # moving toward target already and on course? then just follow gently behind
        P0 = bp - (R_C + 0.045) * u
        info.update(bp=bp, u=u, cos=cosang, rd=rd, sub=self.sub)
        along = float(np.dot(rel, -u)); lateral = float(abs(rel[0] * u[1] - rel[1] * u[0]))
        info.update(along=along, lat=lateral)
        if self.sub == 'strike':
            if cosang < 0.6 or rd > R_C + 0.12 or (along > R_C + 0.01 and lateral > 0.025):
                self.sub = 'reposition'
            else:
                sp = np.r_[bp - (R_C - 0.03) * u, Z_LOW]
                return self.move_action(sp, max_norm=0.6, v_ff=vb), info
        # reposition
        dP = np.linalg.norm(p - P0)
        low = pos[2] < 0.045
        if pos[2] < Z_LOW + 0.012 and (dP < 0.012 or (lateral < 0.008 and R_C < along < R_C + 0.08)):
            self.sub = 'strike'
            sp = np.r_[bp - (R_C - 0.03) * u, Z_LOW]
            return self.move_action(sp, max_norm=0.6, v_ff=vb), info
        if dP < 0.02:
            return self.move_action(np.r_[P0, Z_LOW], v_ff=vb), info
        # would a straight low path from p to P0 pass near the ball?
        seg = P0 - p; L = np.linalg.norm(seg)
        s = np.clip(np.dot(bp - p, seg) / max(L * L, 1e-9), 0, 1)
        clear = np.linalg.norm(p + s * seg - bp)
        if clear > R_C + 0.02 and cosang > 0.3:
            return self.move_action(np.r_[P0, Z_LOW], v_ff=vb), info
        if ARC and low and rd > R_C + 0.012:
            # circle around the ball at low height toward the pre-push point
            ra = R_C + 0.045
            phi_p = math.atan2(rel[1], rel[0]); r0 = P0 - bp; phi_0 = math.atan2(r0[1], r0[0])
            dphi = (phi_0 - phi_p + math.pi) % (2 * math.pi) - math.pi
            stepphi = float(np.clip(dphi, -math.radians(50), math.radians(50)))
            wp = bp + ra * np.array([math.cos(phi_p + stepphi), math.sin(phi_p + stepphi)])
            info.update(arc=True)
            return self.move_action(np.r_[wp, Z_LOW], v_ff=vb), info
        if low and pos[2] < Z_HIGH - 0.02:
            # lift straight up first (move slightly away from the ball)
            away = rel / max(rd, 1e-6) * 0.01 if rd < R_C + 0.02 else np.zeros(2)
            return self.move_action(np.r_[p + away, Z_HIGH + 0.01]), info
        return self.move_action(np.r_[P0, Z_HIGH], v_ff=vb), info

    def run(self):
        try:
            self.observe()
        except Exception as e:
            log(self.fh, ev='observe_fail', err=repr(e))
        if self.state is not None and self.state[0][0] > 0.3:
            # position looks like it is in the robot-base frame (base at x=-0.615)
            self.pos_offset = np.array([-0.615, 0.0, 0.0])
            log(self.fh, ev='pos_offset', state=self.state[0])
        it = 0
        while not self.ended and it < MAX_ITERS and time.time() - self.t0 < WALL_LIMIT:
            it += 1
            info = {}
            try:
                b = self.update_perception()
                if self.state is None:
                    a = np.zeros(7); a[6] = 1.0
                else:
                    a, info = self.decide()
            except Exception as e:
                log(self.fh, ev='decide_error', t=self.t, err=traceback.format_exc()[-800:])
                a = np.zeros(7); a[6] = 1.0
                b = None
            log(self.fh, t=self.t, stage=self.stage, tcp=self.tcp_pos(), target=self.target,
                ball=(b['xy'] if b else None), bn=(b['n'] if b else 0), vb=self.tracker.vel(), act=a, info=info)
            try:
                self.step(a)
                self.step_errors = 0
            except Exception as e:
                log(self.fh, ev='step_error', t=self.t, err=repr(e)[:800])
                self.step_errors = getattr(self, 'step_errors', 0) + 1
                if self.step_errors >= 3:
                    break
                msg = str(e).lower()
                if 'ended' in msg or 'no interactive episode' in msg or 'episode' in msg and 'over' in msg:
                    break
                try:
                    self.observe()
                except Exception:
                    break
        log(self.fh, ev='done', t=self.t, ended=self.ended, success=self.success, wall=time.time() - self.t0)


def main(ctx):
    Controller(ctx).run()
