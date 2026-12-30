"""ButtonUnmaskSwap controller (wood-table variant): press both buttons, track containers, lift targets in order."""
import math, os, re, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from robot2 import Robot, Log, wrap  # noqa
import globaltrack as GT  # noqa
from percep import initial_scene, detect_objects, heightmap, detect_containers, Tracker, rect_yaw, color_name, X0, Y0, CELL, COLORS  # noqa

P = dict(TRANSIT_Z=0.30, PRESS_DEADLINES=(70, 125), OBS=(-0.06, 0.0, 0.45), PRESS_HOVER_Z=0.12, PRESS_Z=0.012, HOVER_Z=0.20, GRASP_Z=0.062, LIFT_Z=0.20, PLACE_Z=0.066,
         V_FAST=0.025, V_SLOW=0.008, QUIET_SPEED=0.0006, QUIET_STEPS=15, MAX_WAIT_T=900, PICK_RESERVE=190, MOVING_T=1050)


def parse_targets(instr):
    s = instr.lower()
    names = [k for k in COLORS if k != 'grey']
    found = []
    for m in re.finditer(r'hiding the (\w+) cube', s):
        found.append(m.group(1))
    if not found:
        pos = sorted((s.find(k), k) for k in names if s.find(k) >= 0)
        found = [k for _, k in pos]
    return found


class Ctl:
    def __init__(self, ctx):
        self.log = Log()
        self.r = Robot(ctx, self.log)
        self.tr = Tracker(self.log)
        self.cubes = None
        self.buttons = None
        self.track_on = True
        self.ldets = []
        self.excl = None
        self.static = None
        self.ninit = []
        self.moving = False
        self.hist = []
        self.anchor = None
        self.need_relabel = False
        self.clean_run = 0
        self.carry = None
        try:
            self.fmask = np.load(os.path.join(HERE, 'finger_mask.npy')).reshape(-1)
        except Exception:
            self.fmask = None

    def on_obs(self, o):
        if not self.track_on or self.cubes is None:
            return
        p = np.array(o.state[:3])
        excl, r = (p[:2], 0.045) if p[2] < 0.16 else (None, 0)
        if self.excl is not None:
            excl, r = self.excl
        H = heightmap(o, exclude_xy=excl, exclude_r=r)
        dets = detect_containers(H, static=self.static)
        self.ldets = dets
        if not self.tr.tracks:
            n = len(dets)
            self.ninit.append(n)
            if n >= 2 and len(self.ninit) >= 3 and self.ninit[-2] == n and self.ninit[-3] == n:
                self.tr.init_from_cubes(dets, self.cubes, o.step_id)
                if self.tr.tracks:
                    self.anchor = (o.step_id, np.array([tr['xy'] for tr in self.tr.tracks]))
                    self.typ = float(np.median([d['area'] for d in dets]))
            return
        rec = dict(t=o.step_id, dets=[dict(xy=d['xy'], area=d['area']) for d in dets], tcp=p.copy())
        if self.carry is not None:
            rec['forced'] = [p[:2].copy()]
        self.hist.append(rec)
        self.tr.update(dets, o.step_id)
        if self.carry is not None:
            ct = self.tr.tracks[self.carry]
            ct['xy'] = p[:2].copy(); ct['v'] = np.zeros(2); ct['miss'] = 0
        self.check_relabel(rec)
        if o.step_id % 10 == 0:
            self.log('t', o.step_id, 'n', len(dets), 'spd', round(self.tr.speed(), 4), self.tr.summary())

    def check_relabel(self, rec):
        N = len(self.tr.tracks)
        good = [d for d in rec['dets'] if 0.3 * self.typ < d['area'] < 1.6 * self.typ]
        clean = rec['tcp'][2] > 0.35 and len(good) == N and len(rec['dets']) == N and self.carry is None
        if not clean:
            self.need_relabel = True; self.clean_run = 0
            return
        self.clean_run += 1
        if self.need_relabel and self.clean_run >= 3:
            self.relabel()

    def relabel(self):
        t_a, A = self.anchor
        frames = [h for h in self.hist if h['t'] > t_a]
        if not frames:
            return
        try:
            fin, info = GT.solve(frames, A, t_a, self.typ)
        except Exception as e:
            fin, info = None, dict(reason=repr(e))
        t = frames[-1]['t']
        if fin is None:
            self.log('relabel failed', info, 't', t)
            self.need_relabel = False   # keep greedy; anchor moves on
            self.anchor = (t, np.array([tr['xy'] for tr in self.tr.tracks]))
            return
        changed = []
        for i, tr in enumerate(self.tr.tracks):
            if np.linalg.norm(tr['xy'] - fin[i]) > 0.015:
                changed.append(tr['color'])
            if np.linalg.norm(tr['xy'] - fin[i]) > 0.005:
                tr['v'] = np.zeros(2)
            tr['xy'] = fin[i].copy(); tr['miss'] = 0
        self.log('relabel window', t_a, '->', t, 'frames', len(frames), 'tracklets', info.get('ntracklets'), 'changed', changed)
        self.anchor = (t, fin.copy())
        self.need_relabel = False

    # ---------------------------------------------------------------- phases
    def zone_count(self, b, horizon=12):
        bx, by = b['xy']
        n = 0
        for tr in self.tr.tracks:
            if tr['miss'] > 3:
                if tr['xy'][0] < bx + 0.12 and abs(tr['xy'][1] - by) < 0.2:
                    n += 1
                continue
            for k in (0, horizon // 2, horizon):
                p = tr['xy'] + tr['v'] * k
                if p[0] < bx + 0.05 and abs(p[1] - by) < 0.12:
                    n += 1
                    break
        return n

    def press(self, b, z_from, deadline):
        r = self.r
        bx, by = b['xy']
        r.grip = 1.0
        r.move_to([bx, by, z_from], vmax=0.05, tol=0.012, max_steps=40)
        waited = 0
        while not r.ended and r.t < deadline and self.zone_count(b) > 1:
            r.move_to([bx, by, z_from], vmax=0.02, tol=0.003, max_steps=1)
            r.hold(1)
            waited += 1
        self.log('press gate: waited', waited, 'zone', self.zone_count(b), 'lost', self.tr.nlost(), 't', r.t)
        r.move_to([bx, by, 0.07], vmax=0.05, tol=0.006, max_steps=30)
        ok = r.move_to([bx, by, P['PRESS_Z']], vmax=0.03, tol=0.002, max_steps=25, stall=(2, 0.0015))
        self.log('press bottom', np.round(r.pos(), 4).tolist(), 'reached', ok, 't', r.t)
        r.hold(1)

    def wait_quiet(self):
        r = self.r
        quiet = 0
        tmax = min(P['MOVING_T'], 1500 - P['PICK_RESERVE'] * max(1, self.ntargets))
        while not r.ended and r.t < tmax:
            r.hold(1)
            s = self.tr.speed()
            quiet = quiet + 1 if s < P['QUIET_SPEED'] else 0
            if quiet >= P['QUIET_STEPS']:
                if self.need_relabel:
                    self.log('quiet but relabel pending -> forced relabel attempt')
                    self.relabel()
                self.log('quiet at t', r.t, self.tr.summary())
                self.track_on = False
                return True
        self.log('not quiet by t', r.t, '-> moving mode')
        return False

    def wrist_container(self, near_xy, rmax=0.05):
        o = self.r.o
        H = heightmap(o, cams=('wrist',))
        dets = detect_containers(H, zmin=0.05, minarea=30)
        best = None
        for d in dets:
            dd = np.linalg.norm(d['xy'] - near_xy)
            if dd < rmax and (best is None or dd < best[0]):
                best = (dd, d)
        if best is None:
            return None
        d = best[1]
        xs, ys = d['cells']
        top = H[xs, ys] > d['ztop'] - 0.008
        xs, ys = xs[top], ys[top]
        yaw = math.radians(rect_yaw(xs, ys))
        c = np.array([X0 + (xs.mean() + 0.5) * CELL, Y0 + (ys.mean() + 0.5) * CELL])
        return dict(xy=c, yaw=yaw, ztop=d['ztop'], area=len(xs))

    def revealed_color(self, xy):
        """Colour of a cube visible near xy (front cam)."""
        o = self.r.o
        best = None
        try:
            cubes, _ = detect_objects(o)
        except Exception:
            return None
        for c in cubes:
            d = np.linalg.norm(c['xy'] - xy)
            if d < 0.05 and c['z'] < 0.05 and (best is None or d < best[0]):
                best = (d, c['color'])
        return best[1] if best else None

    def grasp_lift(self, tr):
        """Hover over track, refine with wrist, grasp, lift. Returns 'ok','miss'."""
        r = self.r
        xy = tr['xy'].copy()
        r.grip = -1.0
        r.move_to([xy[0], xy[1], P['HOVER_Z']], vmax=0.04, tol=0.008, max_steps=80)
        w = None
        for it in range(2):
            w = self.wrist_container(tr['xy'])
            if w is None:
                self.log('wrist: no container near', np.round(tr['xy'], 3).tolist())
                break
            yaw_t = r.yaw() + wrap(4 * (w['yaw'] - r.yaw())) / 4  # nearest equivalent mod 90deg
            self.log('wrist est', np.round(w['xy'], 4).tolist(), 'yaw', round(math.degrees(w['yaw']), 1), 'ztop', round(w['ztop'], 3),
                     'track', np.round(tr['xy'], 4).tolist())
            r.move_to([w['xy'][0], w['xy'][1], P['HOVER_Z'] - 0.03 * it], yaw_t=yaw_t, vmax=0.015, tol=0.003, max_steps=40)
        if w is None:
            gxy, yaw_t = tr['xy'], r.yaw()
        else:
            gxy = w['xy']
        self.excl = (gxy, 0.06)
        r.move_to([gxy[0], gxy[1], P['GRASP_Z'] + 0.03], yaw_t=yaw_t, vmax=0.025, tol=0.003, max_steps=60)
        r.move_to([gxy[0], gxy[1], P['GRASP_Z']], yaw_t=yaw_t, vmax=0.008, tol=0.002, max_steps=30, stall=(4, 0.001))
        self.log('grasp at', np.round(r.pos(), 4).tolist(), 'yaw', round(math.degrees(r.yaw()), 1))
        r.set_grip(1.0, 7)
        f = r.fingers()
        self.log('fingers after close', round(f, 4))
        if f < 0.01:
            r.set_grip(-1.0, 6)
            r.move_to([gxy[0], gxy[1], P['HOVER_Z']], vmax=0.02, tol=0.01, max_steps=40)
            self.excl = None
            return 'miss', gxy
        r.move_to([gxy[0], gxy[1], P['LIFT_Z']], vmax=0.02, tol=0.006, max_steps=60)
        r.hold(2)
        self.log('lifted; fingers', round(r.fingers(), 4), 'pos', np.round(r.pos(), 3).tolist())
        return 'ok', gxy

    def measure_wrist(self, c, r1=0.035, r2=0.026):
        o = self.r.o
        if 'wrist' not in o.depth:
            return None
        P = o.backproject('wrist').reshape(-1, 3)
        m = (P[:, 2] > 0.066) & (P[:, 2] < 0.08)
        if self.fmask is not None and len(self.fmask) == len(m):
            m &= ~self.fmask
        P = P[m]
        if len(P) < 20:
            return None
        cc = np.asarray(c, float)
        for rr in (r1, r2):
            k = np.hypot(P[:, 0] - cc[0], P[:, 1] - cc[1]) < rr
            if k.sum() < 20:
                return None
            cc = P[k, :2].mean(0)
        k = np.hypot(P[:, 0] - cc[0], P[:, 1] - cc[1]) < 0.03
        yaw = None
        if self.r.pos()[2] > 0.09 and k.sum() > 80:
            pts = P[k, :2]
            yaw = math.radians(rect_yaw(pts[:, 0], pts[:, 1]))
        return cc, yaw, int(k.sum())

    def grasp_lift_moving(self, tr, max_steps=160):
        """Servo over a moving container with the wrist camera, descend, close while following, lift."""
        r = self.r
        r.grip = -1.0
        c = tr['xy'].copy(); v = tr['v'].copy() if tr['miss'] <= 3 else np.zeros(2)
        yaw_t = None
        ztar = 0.16
        close_k = -1
        lastm = r.t
        self.excl = None
        for k in range(max_steps):
            if r.ended:
                return 'ended', c
            meas = self.measure_wrist(c + v) if r.pos()[2] < 0.24 else None
            if meas is None and r.pos()[2] >= 0.12:
                # use global tracker detection
                best = None
                for d in self.ldets:
                    dd = np.linalg.norm(d['xy'] - (c + v))
                    if dd < 0.05 and (best is None or dd < best[0]):
                        best = (dd, d['xy'])
                if best is not None:
                    meas = (best[1], None, -1)
            if close_k >= 0:
                meas = None
            if meas is not None and r.pos()[2] < 0.10 and np.linalg.norm(meas[0] - (c + v)) > 0.012:
                meas = None   # outlier near the bottom (cut-off top face / closing fingers)
            if meas is not None:
                nc = meas[0]
                dt = max(1, r.t - lastm)
                v = 0.6 * v + 0.4 * (nc - c) / dt
                c = nc; lastm = r.t
                if meas[1] is not None:
                    yy = r.yaw() + wrap(4 * (meas[1] - r.yaw())) / 4
                    yaw_t = yy if yaw_t is None else yaw_t + wrap(4 * (yy - yaw_t)) / 4 * 0.5
            else:
                c = c + v
            tr['xy'] = c.copy(); tr['v'] = v.copy(); tr['miss'] = 0
            pos = r.pos()
            goal = c + v * 2.0
            e = np.linalg.norm(c - pos[:2])
            if close_k < 0:
                if e < 0.012:
                    ztar = max(P['GRASP_Z'], ztar - 0.014)
                elif e > 0.03:
                    ztar = min(0.16, ztar + 0.01)
                if pos[2] < P['GRASP_Z'] + 0.004 and e < 0.008:
                    close_k = 0; r.grip = 1.0
                    s = np.linalg.norm(v); v_close = v if s < 0.0095 else v * 0.0095 / s
                    self.log('moving close at', np.round(pos, 4).tolist(), 'c', np.round(c, 4).tolist(), 'v', np.round(v, 4).tolist(), 't', r.t)
            else:
                close_k += 1
            if close_k < 0:
                dxy = 1.5 * (goal - pos[:2])
            else:   # closing: no visual feedback (the grasped container moves with the camera)
                dxy = v_close / 0.4 if close_k < 3 else np.zeros(2)
            dz = (ztar - pos[2]) * 1.2
            row = [dxy[0] / 0.05, dxy[1] / 0.05, max(-0.8, min(0.8, dz / 0.05)), 0, 0, 0, r.grip]
            if yaw_t is not None:
                ey = wrap(yaw_t - r.yaw())
                row[5] = max(-0.08, min(0.08, ey)) / 0.5
            r.step([row])
            if k % 10 == 0:
                self.log('mv k', k, 't', r.t, 'pos', np.round(pos, 3).tolist(), 'c', np.round(c, 3).tolist(), 'e', round(e, 4), 'meas', None if meas is None else meas[2])
            if close_k >= 6:
                break
        f = r.fingers()
        self.log('moving grasp fingers', round(f, 4), 't', r.t)
        if close_k < 0 or f < 0.01:
            r.grip = -1.0
            r.move_to([r.pos()[0], r.pos()[1], P['HOVER_Z']], vmax=0.04, tol=0.01, max_steps=30)
            return 'miss', c
        gxy = r.pos()[:2].copy()
        self.carry = [i for i, x in enumerate(self.tr.tracks) if x is tr][0]
        r.move_to([gxy[0], gxy[1], P['LIFT_Z']], vmax=0.03, tol=0.008, max_steps=40)
        self.log('lifted moving; fingers', round(r.fingers(), 4), 'pos', np.round(r.pos(), 3).tolist())
        return 'ok', gxy

    def settle(self, max_steps=40):
        """Moving mode: go to the observation pose and wait for a clean global relabel."""
        r = self.r
        r.move_to(list(P['OBS']), vmax=0.05, tol=0.02, max_steps=30)
        k = 0
        while self.need_relabel and k < max_steps and not r.ended:
            r.hold(1); k += 1
        quiet = 0
        for j in range(12):
            if r.ended:
                break
            r.hold(1)
            quiet = quiet + 1 if self.tr.speed() < P['QUIET_SPEED'] else 0
        self.log('settle: steps', k, 'need_relabel', self.need_relabel, 'quiet', quiet, 't', r.t)
        if quiet >= 10:
            if self.need_relabel:
                self.relabel()
            self.log('containers quiet -> static mode', self.tr.summary())
            self.moving = False
            self.track_on = False

    def place_back(self, gxy):
        r = self.r
        if self.moving:
            gxy = r.pos()[:2].copy()
            for k in range(40):
                near = [tr for i, tr in enumerate(self.tr.tracks) if i != self.carry and
                        min(np.linalg.norm(tr['xy'] + tr['v'] * h - gxy) for h in (0, 5, 10)) < 0.075]
                if not near:
                    break
                r.hold(1)
            self.log('place clearance wait', k, 'near', len(near), 't', r.t)
        r.move_to([gxy[0], gxy[1], P['PLACE_Z'] + 0.03], vmax=0.02, tol=0.004, max_steps=60)
        r.move_to([gxy[0], gxy[1], P['PLACE_Z']], vmax=0.006, tol=0.003, max_steps=30, stall=(4, 0.001))
        r.set_grip(-1.0, 6)
        self.carry = None
        r.move_to([gxy[0], gxy[1], P['HOVER_Z']], vmax=0.03, tol=0.01, max_steps=40)
        self.excl = None

    def pick_target(self, color, final):
        tried = set()
        for attempt in range(4):
            tr = self.tr.find(color)
            if tr is not None:
                self.log('pick', color, 'track', np.round(tr['xy'], 3).tolist(), 'miss', tr['miss'])
            if tr is None or self.r.ended:
                self.log('no track for', color); return False
            if self.moving:
                self.settle()
                tr = self.tr.find(color) or tr
            if self.moving:
                res, gxy = self.grasp_lift_moving(tr)
            else:
                res, gxy = self.grasp_lift(tr)
            if res == 'miss':
                self.log('grasp miss', color, 'attempt', attempt)
                continue
            rc = self.revealed_color(gxy)
            self.log('revealed', rc, 'want', color)
            if rc is None or rc == color:
                tr['xy'] = gxy.copy()
                if not final:
                    self.place_back(gxy)
                return True
            # wrong container: fix labels
            other = self.tr.find(rc)
            tr['color'] = rc
            if other is not None:
                other['color'] = color
            self.place_back(gxy)
            tr['xy'] = gxy.copy()
        return False

    def run(self):
        r = self.r
        o = r.observe()
        instr = o.instruction
        targets = parse_targets(instr)
        self.ntargets = len(targets)
        self.log('instruction:', instr, '-> targets', targets, 't', o.step_id)
        cubes, buttons = initial_scene(o)
        from scipy import ndimage as ndi
        H0 = heightmap(o)
        self.static = ndi.binary_dilation(H0 > 0.045, iterations=4)
        self.log('static cells', int(self.static.sum()))
        self.log('cubes', [(c['color'], np.round(c['xy'], 3).tolist()) for c in cubes])
        self.log('buttons', [np.round(b['xy'], 3).tolist() for b in buttons])
        self.cubes, self.buttons = cubes, buttons
        r.on_obs = self.on_obs
        # nearest button first
        bs = sorted(buttons, key=lambda b: np.linalg.norm(b['xy'] - r.pos()[:2]))[:2]
        if len(bs) == 2 and abs(bs[0]['xy'][1] - bs[1]['xy'][1]) > 1e-3:
            bs = sorted(bs, key=lambda b: -b['xy'][1])
        r.move_to([bs[0]['xy'][0], bs[0]['xy'][1], P['TRANSIT_Z']], vmax=0.04, tol=0.01, max_steps=40)
        for k, b in enumerate(bs):
            self.press(b, P['TRANSIT_Z'], P['PRESS_DEADLINES'][k])
            r.move_to([b['xy'][0], b['xy'][1], P['TRANSIT_Z']], vmax=0.05, tol=0.02, max_steps=30)
        r.grip = -1.0
        r.move_to(list(P['OBS']), vmax=0.04, tol=0.01, max_steps=40)
        self.log('presses done t', r.t, 'lost', self.tr.nlost())
        if os.environ.get('BUS_FORCE_MOVING'):
            self.moving = True
            self.log('FORCE moving mode (dev)')
        else:
            self.moving = not self.wait_quiet()
        if os.environ.get('BUS_DEBUG_WRONG'):
            cand = [tr for tr in self.tr.tracks if tr['color'] not in targets and tr['miss'] == 0]
            if cand:
                tr = cand[0]
                self.log('DEBUG wrong pick', tr['color'])
                res, gxy = self.grasp_lift(tr)
                self.log('DEBUG revealed', self.revealed_color(gxy), 'ended', r.ended)
                if res == 'ok':
                    self.place_back(gxy)
        for i, c in enumerate(targets):
            ok = self.pick_target(c, i == len(targets) - 1)
            self.log('target', c, 'ok', ok, 't', r.t)
        r.hold(20)
        self.log('done t', r.t, 'ended', r.ended)


def main(ctx):
    c = Ctl(ctx)
    try:
        c.run()
    except Exception:
        c.log('FATAL', traceback.format_exc())
