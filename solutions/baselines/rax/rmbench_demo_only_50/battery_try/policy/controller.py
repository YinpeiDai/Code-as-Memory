"""battery_try controller (offline-developed from 49 expert demonstrations).

Strategy (mirrors the scripted expert):
  1. Observe head camera: locate both blue batteries (blob centroid -> grasp xy via a
     quadratic pixel->world fit on the demos), record the dashboard-needle baseline.
  2. Grasp both batteries at once (left gripper orientation QA, right QB), insert the
     left one into the left compartment, return left arm home, then the right one.
  3. With both arms home, read the needle. If it has not rotated, flip one battery in
     place (regrasp in the slot, lift, rotate pi about world z, lower, release) following
     the Gray code L, R, L (then continue cycling) until the needle rotates.

Transition table:
  START -> CALIBRATE -> PERCEIVE -> PICK_BOTH -> INSERT_L -> HOME_L -> INSERT_R -> HOME_R
  -> CHECK -> (rotated: DONE) | (base/unknown: FLIP(next arm) -> CHECK)
  INSERT_x miss (battery still on table) -> REGRASP_x (<=2) -> INSERT_x
  Any episode_ended -> stop.  Exceptions inside a phase are logged; the phase is
  re-attempted from a safe pose at most once, then the controller moves on.

All poses below are in the demonstration world frame (EE frame = the frame commanded by
ee actions); a translation / local-rotation offset measured at the home pose maps them to
the observation frame if the two differ.
"""
import json
import math
import os
import time
import traceback

import numpy as np

import geom
import perception as P

VERSION = 'battery-v1'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = '/workspace/output'

# ---------------------------------------------------------------- constants (demo frame)
QA = (0.70711, 0.0, 0.70711, 0.0)        # approach down, gripper y = +world y
QB = (0.0, -0.70711, 0.0, 0.70711)       # approach down, rotated pi about z
HOME = {'left': (np.array([-0.298, -0.314, 0.942]), geom.quat_to_mat((0.700, 0.0, 0.0, 0.714))),
        'right': (np.array([0.306, -0.313, 0.941]), geom.quat_to_mat((0.704, 0.0, 0.0, 0.711)))}
GRASP_R = {'left': geom.quat_to_mat(QA), 'right': geom.quat_to_mat(QB)}
TABLE_GRASP_Z = 0.9111          # demo mean, std 0.7 mm
SLOT_RELEASE = {'left': np.array([-0.0207, -0.1007, 0.9150]),   # demo mean (std <1 mm)
                'right': np.array([0.0222, -0.0972, 0.9150])}
SLOT_REGRASP = {'left': np.array([-0.0258, -0.0975, 0.9190]),
                'right': np.array([0.0274, -0.0921, 0.9190])}
FLIP_RELEASE = {'left': np.array([-0.0184, -0.0998, 0.9155]),
                'right': np.array([0.0181, -0.1022, 0.9157])}
# battery visible-centroid -> grasp offset (demo, std 0): used for the depth fallback
CENTROID_TO_GRASP = {'left': np.array([-0.002, 0.004]), 'right': np.array([0.008, 0.004])}
# demo ranges of the blob centroids used to fit the pixel->grasp model
FIT_RANGE = {'left': ((90.4, 96.3), (147.4, 181.9)), 'right': ((248.7, 270.4), (147.2, 182.2))}
GRASP_XY_RANGE = {'left': ((-0.215, -0.185), (-0.215, -0.085)),
                  'right': ((0.180, 0.260), (-0.215, -0.085))}

WALL_GUARD_S = 4800  # wall limit 5400 s incl. startup
CLOSE_MIN_STEPS = 12  # gripper close wait (0.6 s); demo commanded ramp ~12 frames
ABOVE_Z = 0.99       # approach height above table / slot
LIFT_Z = 1.01        # carry height
FLIP_LIFT_Z = 0.966  # height where the flip rotation starts (demo)
POS_SCALE, ROT_SCALE = 0.05, 0.5

V_FAST, V_MED, V_SLOW, V_FINE = 0.03, 0.02, 0.012, 0.006    # m per step (empty transit, carrying, near contact, last 2 cm)
W_FAST, W_FLIP, W_SLOW = 0.25, 0.15, 0.10                   # rad per step
TOL_FINE, TOL_ROT_FINE = 0.003, 0.03
TOL_WAY, TOL_ROT_WAY = 0.015, 0.12

ARMS = ('left', 'right')


class EpisodeEnded(Exception):
    pass


class TaskDone(Exception):
    pass


def _log_open():
    try:
        os.makedirs(OUT, exist_ok=True)
        return open(os.path.join(OUT, 'battery_log.txt'), 'a')
    except Exception:
        return None


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.logf = _log_open()
        self.t0 = time.time()
        self.steps = 0
        self.state = None
        self.layout = 'standard'
        self.off = {a: np.zeros(3) for a in ARMS}
        self.C = {a: np.eye(3) for a in ARMS}
        self.grip = {'left': -1.0, 'right': -1.0}
        self.pred = None            # dead-reckoned (pos, R) if the state cannot be parsed
        self.cam_order = None
        self.step_id = None
        self.last_json = {}
        self.limits = None
        self.ended = False
        self.complete = False
        self.state_path = None
        self.img_count = 0
        self.img_tf = 'none'       # head image transform so it matches the demo orientation
        self.raw_shape = (240, 320)
        self.rot_frame = 'world'   # toggled to 'local' if world-frame rotation deltas diverge
        self.rot_hist = {}

    # ------------------------------------------------------------ logging
    def log(self, *a):
        msg = '[%s t=%.1f s=%d] ' % (VERSION, time.time() - self.t0, self.steps) + ' '.join(str(x) for x in a)
        print(msg, flush=True)
        if self.logf:
            try:
                self.logf.write(msg + '\n'); self.logf.flush()
            except Exception:
                pass

    def save_img(self, img, name):
        if img is None or self.img_count >= 12:
            return
        try:
            from PIL import Image
            self.img_count += 1
            Image.fromarray(img).save(os.path.join(OUT, '%02d_%s.png' % (self.img_count, name)))
        except Exception:
            pass

    # ------------------------------------------------------------ reply handling
    def _handle(self, reply):
        j = P.reply_json(reply)
        self.last_json = j
        ended = P.find_flag(j, {'episode_ended', 'ended'})
        comp = P.find_flag(j, {'task_complete'})
        if comp:
            self.complete = True
        sid = P.find_value(j, {'step_id', 'observation_step_id'})
        if sid is not None:
            self.step_id = sid
        lim = j.get('episode_limits')
        if lim is not None:
            self.limits = lim
        if self.cam_order is None:
            for path, v in P._walk(j):
                if isinstance(v, list) and v and all(isinstance(x, str) for x in v) and any('head' in x for x in v):
                    self.cam_order = [x.lower() for x in v]
                    break
        st, path = P.find_state(j)
        if st is not None:
            st = self._reorder(st)
            self.state = st
            self.state_path = path
        if ended:
            self.ended = True
        return j

    def _reorder(self, st):
        if self.layout == 'alt':   # [l_pos, l_rot, r_pos, r_rot, l_g, r_g]
            return np.concatenate([st[0:6], st[12:13], st[6:12], st[13:14]])
        return st

    def remaining_steps(self):
        lim = self.limits
        if isinstance(lim, dict):
            for k in ('remaining_steps', 'steps_remaining', 'remaining'):
                v = lim.get(k)
                if isinstance(v, (int, float)):
                    return v
            ms = lim.get('max_steps') or lim.get('step_limit')
            used = lim.get('steps') or lim.get('step') or lim.get('steps_used')
            if isinstance(ms, (int, float)) and isinstance(used, (int, float)):
                return ms - used
        return None

    def check_end(self):
        if self.complete:
            raise TaskDone()
        if self.ended:
            raise EpisodeEnded()

    # ------------------------------------------------------------ tools
    def observe(self):
        reply = self._call('rmbench_observe')
        self._handle(reply)
        imgs = P.reply_images(reply)
        head = P.pick_head(imgs, self.cam_order, self.img_tf)
        return head, imgs

    def status(self):
        try:
            reply = self._call('rmbench_status')
            j = self._handle(reply)
            return j
        except EpisodeEnded:
            raise
        except Exception as e:
            self.log('rmbench_status failed', e)
            return {}

    def _call(self, tool, **kw):
        if time.time() - self.t0 > WALL_GUARD_S:
            self.log('wall-clock guard reached')
            raise EpisodeEnded()
        try:
            out = self.ctx.call(tool, **kw)
            self.fails = 0
            return out
        except RuntimeError as e:
            msg = str(e).lower()
            self.fails = getattr(self, 'fails', 0) + 1
            self.log('tool error', tool, str(e)[:400])
            if ('ended' in msg or 'no interactive episode' in msg or 'closed' in msg
                    or 'not active' in msg or self.fails >= 5):
                self.ended = True
                raise EpisodeEnded()
            raise

    def step_rows(self, rows):
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        reply = self._call('rmbench_step', actions=rows)
        self.steps += len(rows)
        old_state = self.state
        self._handle(reply)
        if self.state is None or self.state is old_state:
            # no state in the step reply: observe (no physics)
            if self.state is None or True:
                try:
                    r2 = self._call('rmbench_observe')
                    self._handle(r2)
                except EpisodeEnded:
                    raise
                except Exception as e:
                    self.log('observe after step failed', e)
        if self.pred is not None and (self.state is None):
            # dead reckoning
            for a, row in zip(ARMS, (rows[0][0:7], rows[0][7:14])):
                p, R = self.pred[a]
                for r in rows:
                    rr = r[0:7] if a == 'left' else r[7:14]
                    p = p + np.array(rr[0:3]) * POS_SCALE
                    R = geom.rotvec_to_mat(np.array(rr[3:6]) * ROT_SCALE) @ R
                self.pred[a] = (p, R)
        self.check_end()

    # ------------------------------------------------------------ poses
    def raw_pose(self, arm):
        if self.state is None:
            return None
        i = 0 if arm == 'left' else 7
        p = np.array(self.state[i:i + 3], dtype=float)
        R = geom.rotvec_to_mat(self.state[i + 3:i + 6])
        return p, R

    def pose(self, arm):
        """Pose in the demo frame."""
        if self.state is None:
            if self.pred is None:
                self.pred = {a: (HOME[a][0].copy(), HOME[a][1].copy()) for a in ARMS}
            return self.pred[arm]
        p, R = self.raw_pose(arm)
        return p - self.off[arm], R @ self.C[arm].T

    def gripper(self, arm):
        if self.state is None:
            return None
        return float(self.state[6 if arm == 'left' else 13])

    # ------------------------------------------------------------ calibration
    def calibrate(self):
        st = self.status()
        # layout from rmbench_status (state layout names)
        for path, v in P._walk(st):
            if isinstance(v, list) and len(v) == 14 and all(isinstance(x, str) for x in v):
                key = '/'.join(path).lower()
                names = [x.lower() for x in v]
                self.log('layout', key, names)
                if 'state' in key or 'proprio' in key:
                    if 'grip' in names[12] and 'grip' in names[13] and 'grip' not in names[6]:
                        self.layout = 'alt'
        self.log('status json keys', list(st.keys())[:30])
        head, imgs = self.observe()
        raw = P._pick_head(imgs, self.cam_order)
        if raw is not None:
            self.raw_shape = raw.shape[:2]
            tf, cnt = P.best_transform(raw)
            if tf != 'none':
                self.img_tf = tf
                head = P.pick_head(imgs, self.cam_order, tf)
            self.log('head raw shape', raw.shape, 'transform', self.img_tf, 'needle counts', cnt)
        self.log('observe json keys', list(self.last_json.keys())[:40], 'state_path', self.state_path,
                 'n_images', len(imgs), 'labels', [l[:40] for l, _ in imgs], 'cam_order', self.cam_order)
        if self.state is not None:
            st14 = self.state
            # plausibility of ordering
            if not (st14[0] < 0 < st14[7]) and (st14[0] < 0 < st14[6]):
                self.layout = 'alt'
                self.state = self._reorder(st14)
            self.log('state', np.round(self.state, 4).tolist(), 'layout', self.layout)
            for a in ARMS:
                p, R = self.raw_pose(a)
                d = p - HOME[a][0]
                if np.linalg.norm(d) > 0.015:     # demo home is identical in all 49 demos; >1.5 cm = frame offset
                    self.off[a] = d
                C = HOME[a][1].T @ R
                if geom.rot_angle(C) > 0.15:
                    self.C[a] = C
                self.log('calib', a, 'pos', np.round(p, 4).tolist(), 'dpos', np.round(d, 4).tolist(),
                         'rot_err_deg', round(math.degrees(geom.rot_angle(C)), 2),
                         'applied_off', np.round(self.off[a], 4).tolist(),
                         'applied_C', not np.allclose(self.C[a], np.eye(3)))
        else:
            self.log('WARNING: no state parsed; dead reckoning from demo home.',
                     'json', json.dumps(self.last_json, default=str)[:1500])
            self.pred = {a: (HOME[a][0].copy(), HOME[a][1].copy()) for a in ARMS}
        return head, imgs

    # ------------------------------------------------------------ motion
    def servo(self, targets, grips=None, vmax=V_MED, wmax=W_FAST, tol=TOL_FINE, tol_rot=TOL_ROT_FINE,
              max_iter=60, chunk=3, name=''):
        """Closed-loop move of the arms in `targets` {arm: (pos, R)}; other arms hold."""
        if grips:
            self.grip.update(grips)
        tg = {}
        self.rot_hist = {}
        for a in ARMS:
            if a in targets:
                tg[a] = (np.asarray(targets[a][0], dtype=float), targets[a][1])
            else:
                tg[a] = self.pose(a)
        hist = []
        for it in range(max_iter):
            row = []
            worst = 0.0
            done = True
            errs = {}
            for a in ARMS:
                p, R = self.pose(a)
                tp, tR = tg[a]
                dp = tp - p
                dr = geom.mat_to_rotvec(tR @ R.T)
                el, er = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
                errs[a] = (round(el, 4), round(er, 3))
                tl = tol if a in targets else max(tol, 0.006)
                trr = tol_rot if a in targets else max(tol_rot, 0.05)
                if el > tl or er > trr:
                    done = False
                s = max(el / vmax, er / wmax, 1.0)
                worst = max(worst, s)
                drc = dr / s
                if self.rot_frame == 'local':
                    drc = R.T @ drc
                row += list(dp / s / POS_SCALE) + list(drc / ROT_SCALE) + [self.grip[a]]
                self._rot_guard(a, er)
            if done:
                return True
            hist.append(sum(e[0] + 0.05 * e[1] for e in errs.values()))
            if len(hist) > 6 and hist[-1] > 0.9 * hist[-6]:
                self.log('servo stall', name, errs)
                return False
            n = 1 if worst <= 1.5 else int(min(chunk, max(1, math.floor(worst - 0.5))))
            self.step_rows([row] * n)
        self.log('servo max_iter', name, errs)
        return False

    def _rot_guard(self, a, er):
        h = self.rot_hist.setdefault(a, [])
        h.append(er)
        if len(h) >= 3 and h[-3] > 0.3 and h[-1] > h[-2] + 0.05 and h[-2] > h[-3] + 0.05:
            self.rot_frame = 'local' if self.rot_frame == 'world' else 'world'
            self.log('ROT GUARD: rotation error diverging', [round(x, 3) for x in h[-3:]], '-> rot_frame', self.rot_frame)
            for k in self.rot_hist:
                self.rot_hist[k] = []

    def move(self, arm_targets, **kw):
        ok = self.servo(arm_targets, **kw)
        return ok

    def path(self, arm, waypoints, final_tol=TOL_FINE, final_rot=TOL_ROT_FINE, vmax=V_FAST, name=''):
        """Waypoints [(pos, R)], loose tolerance except the last."""
        ok = True
        for k, (p, R) in enumerate(waypoints):
            last = k == len(waypoints) - 1
            ok = self.servo({arm: (p, R)}, vmax=vmax, tol=final_tol if last else TOL_WAY,
                            tol_rot=final_rot if last else TOL_ROT_WAY, name='%s[%d]' % (name, k))
        return ok

    def actuate(self, grips, min_steps=8, max_steps=24, name=''):
        """Command gripper values and hold pose until the gripper state settles."""
        self.grip.update(grips)
        hold = {a: self.pose(a) for a in ARMS}
        n = 0
        prev = None
        while n < max_steps:
            row = []
            for a in ARMS:
                p, R = self.pose(a)
                tp, tR = hold[a]
                dp = tp - p
                dr = geom.mat_to_rotvec(tR @ R.T)
                row += list(dp / POS_SCALE) + list(dr / ROT_SCALE) + [self.grip[a]]
            k = 2
            self.step_rows([row] * k)
            n += k
            g = tuple(self.gripper(a) for a in grips)
            if n >= min_steps and None in g and n >= min_steps + 4:
                break
            if n >= min_steps and prev is not None and None not in g and all(abs(x - y) < 0.01 for x, y in zip(g, prev)):
                break
            prev = g
        self.log('actuate', name, grips, 'steps', n, 'gripper', {a: self.gripper(a) for a in ARMS})


# ======================================================================== task logic

class Battery:
    def __init__(self, robot):
        self.r = robot
        self.model = json.load(open(os.path.join(HERE, 'pix2grasp.json')))
        self.judge = None
        self.blob = {'left': None, 'right': None}
        self.grasp_xy = {}
        self.flip_dir = {'left': -1.0, 'right': -1.0}

    # ------------------------------------------------------------ perception
    def locate(self, head, arm, blob):
        """Grasp xy for the battery blob (demo frame)."""
        r = self.r
        if blob is None:
            return None
        u, v = blob['u'], blob['v']
        xy_fit = P.pix2grasp(self.model, arm, u, v)
        (u0, u1), (v0, v1) = FIT_RANGE[arm]
        in_range = (u0 - 8 <= u <= u1 + 8) and (v0 - 10 <= v <= v1 + 10)
        xy_depth = None
        try:
            if r.step_id is not None or True:
                n = blob['n']
                idx = np.linspace(0, n - 1, min(32, n)).astype(int)
                Hh, Ww = r.raw_shape
                sels = []
                for i in idx:
                    uu, vv = P.raw_uv(float(blob['xs'][i]), float(blob['ys'][i]), r.img_tf)
                    sels.append({'camera': 'head', 'u': uu * Ww / 320.0, 'v': vv * Hh / 240.0})
                args = {'selections': sels, 'depth_window_radius': 0}
                if r.step_id is not None:
                    args['observation_step_id'] = r.step_id
                rep = r._call('rmbench_pixel_to_position', **args)
                j = P.reply_json(rep)
                pts = []
                for path, val in P._walk(j):
                    if P._is_num_list(val, 3) and not any('pixel' in s or 'cam' in s or s in ('u', 'v') for s in path[-1:]):
                        pts.append(val)
                    elif isinstance(val, dict) and all(isinstance(val.get(k), (int, float)) for k in ('x', 'y', 'z')):
                        pts.append([val['x'], val['y'], val['z']])
                pts = np.array(pts, dtype=float)
                if len(pts) >= 5:
                    # keep table-top points (battery top surface ~0.77-0.78 m in demo)
                    med = np.median(pts, axis=0)
                    keep = np.linalg.norm(pts - med, axis=1) < 0.04
                    c = pts[keep].mean(axis=0)
                    # world -> demo frame: points share the sim world; EE offset maps obs frame
                    xy_depth = c[:2] + CENTROID_TO_GRASP[arm]
                    r.log('depth centroid', arm, np.round(c, 4).tolist(), 'n', int(keep.sum()))
        except EpisodeEnded:
            raise
        except Exception as e:
            r.log('pixel_to_position failed', arm, repr(e)[:300])
        r.log('locate', arm, 'uv', round(u, 1), round(v, 1), 'n', blob['n'], 'fit', np.round(xy_fit, 4).tolist(),
              'in_range', in_range, 'depth', None if xy_depth is None else np.round(xy_depth, 4).tolist())
        xy = xy_fit
        if not in_range and xy_depth is not None:
            xy = xy_depth
        elif xy_depth is not None and np.linalg.norm(xy_depth - xy_fit) > 0.03:
            r.log('WARNING fit/depth disagree; using fit')
        # clamp to a plausible workspace
        (x0, x1), (y0, y1) = GRASP_XY_RANGE[arm]
        xy = np.array([min(max(xy[0], x0 - 0.03), x1 + 0.03), min(max(xy[1], y0 - 0.03), y1 + 0.03)])
        return xy

    def needle(self, tries=3, name=''):
        r = self.r
        res = 'unknown'
        for t in range(tries):
            head, _ = r.observe()
            r.check_end()
            res, info = self.judge.judge(head)
            r.log('needle', name, 'try', t, res, info)
            if t == 0:
                r.save_img(head, 'needle_' + name)
            if res != 'unknown':
                return res
            # hold a few steps (needle may be moving / transient occlusion)
            r.step_rows([self._hold_row()] * 3)
        return res

    def _hold_row(self):
        r = self.r
        row = []
        for a in ARMS:
            row += [0, 0, 0, 0, 0, 0, r.grip[a]]
        return row

    # ------------------------------------------------------------ motions
    def go_home(self, arm, name=''):
        r = self.r
        p, R = r.pose(arm)
        hp, hR = HOME[arm]
        mid = (p + hp) / 2.0
        mid[2] = max(p[2], hp[2]) + 0.03
        wps = [(np.array([p[0], p[1], max(p[2], ABOVE_Z)]), R),
               (mid, geom.slerp_mat(R, hR, 0.5)),
               (hp, hR)]
        r.path(arm, wps, final_tol=0.012, final_rot=0.08, name='home_' + arm)

    def to_above(self, arm, xy, z=ABOVE_Z, name=''):
        """From anywhere (home or lifted) to above xy with the grasp orientation."""
        r = self.r
        p, R = r.pose(arm)
        gR = GRASP_R[arm]
        tgt = np.array([xy[0], xy[1], z])
        wps = []
        if geom.rot_angle(gR @ R.T) > 0.6:     # coming from home: arc via a high midpoint
            mid = (p + tgt) / 2.0
            mid[2] = max(p[2], z) + 0.03
            wps.append((mid, geom.slerp_mat(R, gR, 0.6)))
        wps.append((tgt, gR))
        return r.path(arm, wps, name='above_' + name)

    def descend(self, targets, name=''):
        """Vertical descent of several arms to {arm: pos} with their grasp/current orientation."""
        r = self.r
        tg1, tg2 = {}, {}
        for a, (p, R) in targets.items():
            q = np.array(p, dtype=float)
            hi = q.copy(); hi[2] = q[2] + 0.02
            tg1[a] = (hi, R)
            tg2[a] = (q, R)
        r.servo(tg1, vmax=V_SLOW, tol=0.006, tol_rot=0.05, name='desc1_' + name)
        ok = r.servo(tg2, vmax=V_FINE, tol=TOL_FINE, tol_rot=TOL_ROT_FINE, name='desc2_' + name)
        return ok

    def lift(self, arms, z, vmax=V_SLOW, name=''):
        r = self.r
        tg = {}
        for a in arms:
            p, R = r.pose(a)
            tp = p.copy(); tp[2] = z
            tg[a] = (tp, GRASP_R[a] if geom.rot_angle(GRASP_R[a] @ R.T) < 0.3 else R)
        r.servo(tg, vmax=vmax, tol=0.006, tol_rot=0.05, name='lift_' + name)

    # ------------------------------------------------------------ phases
    def pick_both(self):
        r = self.r
        xy = self.grasp_xy
        arms = [a for a in ARMS if xy.get(a) is not None]
        # approach both arms (simultaneously) via a high midpoint
        wp = {}
        for a in arms:
            p, R = r.pose(a)
            tgt = np.array([xy[a][0], xy[a][1], ABOVE_Z])
            mid = (p + tgt) / 2.0
            mid[2] = max(p[2], ABOVE_Z) + 0.03
            wp[a] = [(mid, geom.slerp_mat(R, GRASP_R[a], 0.6)), (tgt, GRASP_R[a])]
        r.servo({a: wp[a][0] for a in arms}, grips={a: -1.0 for a in arms}, vmax=V_FAST,
                tol=TOL_WAY, tol_rot=TOL_ROT_WAY, name='pick_mid')
        r.servo({a: wp[a][1] for a in arms}, vmax=V_MED, name='pick_above')
        self.descend({a: (np.array([xy[a][0], xy[a][1], TABLE_GRASP_Z]), GRASP_R[a]) for a in arms}, name='pick')
        r.actuate({a: 1.0 for a in arms}, min_steps=CLOSE_MIN_STEPS, name='close_both')
        self.lift(arms, LIFT_Z, name='pick')

    def regrasp_table(self, arm, head):
        """Battery still on the table: open, relocate from `head`, grasp again."""
        r = self.r
        L, R_, _ = P.find_batteries(head)
        blob = L if arm == 'left' else R_
        if blob is None:
            r.log('regrasp: no blob found')
            return False
        xy = self.locate(head, arm, blob)
        self.blob[arm] = blob
        r.actuate({arm: -1.0}, min_steps=6, name='open_for_regrasp')
        self.lift([arm], LIFT_Z, vmax=V_MED, name='regrasp_up')
        self.to_above(arm, xy, name='regrasp')
        self.descend({arm: (np.array([xy[0], xy[1], TABLE_GRASP_Z - 0.002]), GRASP_R[arm])}, name='regrasp')
        r.actuate({arm: 1.0}, min_steps=CLOSE_MIN_STEPS, name='close_regrasp')
        self.lift([arm], LIFT_Z, name='regrasp')
        return True

    def insert(self, arm):
        r = self.r
        tgt = SLOT_RELEASE[arm]
        for attempt in range(3):
            above = np.array([tgt[0], tgt[1], ABOVE_Z + 0.01])
            r.servo({arm: (above, GRASP_R[arm])}, vmax=V_MED, tol=0.005, tol_rot=0.04, name='to_slot_' + arm)
            # verify the battery left the table
            head, _ = r.observe()
            present, n = P.blob_present(head, self.blob.get(arm))
            r.log('miss check', arm, 'attempt', attempt, 'blue_at_origin', n, 'ref',
                  self.blob[arm]['n'] if self.blob.get(arm) else None, 'present', present)
            if not present:
                break
            r.save_img(head, 'miss_' + arm)
            if attempt == 2:
                r.log('giving up regrasp; inserting anyway')
                break
            self.regrasp_table(arm, head)
        self.descend({arm: (tgt, GRASP_R[arm])}, name='insert_' + arm)
        r.actuate({arm: -1.0}, min_steps=8, name='release_' + arm)
        self.lift([arm], ABOVE_Z, vmax=V_SLOW, name='post_insert_' + arm)
        self.go_home(arm)

    def flip(self, arm, direction=-1.0):
        r = self.r
        gR = GRASP_R[arm]
        rg = SLOT_REGRASP[arm]
        fr = FLIP_RELEASE[arm]
        self.to_above(arm, rg[:2], name='flip_' + arm)
        self.descend({arm: (rg, gR)}, name='flip_grasp_' + arm)
        r.actuate({arm: 1.0}, min_steps=CLOSE_MIN_STEPS, name='flip_close_' + arm)
        start = np.array([rg[0], rg[1], FLIP_LIFT_Z])
        r.servo({arm: (start, gR)}, vmax=V_SLOW, tol=0.006, tol_rot=0.05, name='flip_lift_' + arm)
        end = np.array([fr[0], fr[1], ABOVE_Z])
        finalR = geom.rot_z(math.pi) @ gR
        ok = self._rotate(arm, start, end, gR, direction)
        if not ok:
            r.log('flip rotation stalled; trying the other direction')
            # rotate back to the start then the other way
            self._rotate_back(arm, start, gR)
            direction = -direction
            ok = self._rotate(arm, start, end, gR, direction)
        self.flip_dir[arm] = direction
        r.servo({arm: (end, finalR)}, vmax=V_SLOW, wmax=W_SLOW, name='flip_final_' + arm)
        self.descend({arm: (fr, finalR)}, name='flip_release_' + arm)
        r.actuate({arm: -1.0}, min_steps=8, name='flip_open_' + arm)
        p, R = r.pose(arm)
        r.servo({arm: (np.array([p[0], p[1], ABOVE_Z]), R)}, vmax=V_SLOW, tol=0.006, tol_rot=0.06,
                name='flip_up_' + arm)
        self.go_home(arm)

    def _rotate(self, arm, start, end, gR, direction, n=12):
        r = self.r
        for k in range(1, n + 1):
            t = k / float(n)
            p = start + (end - start) * t
            Rk = geom.rot_z(direction * math.pi * t) @ gR
            last = k == n
            ok = r.servo({arm: (p, Rk)}, vmax=V_SLOW, wmax=W_FLIP, tol=0.008 if not last else 0.005,
                         tol_rot=0.12 if not last else 0.05, max_iter=12, name='rot_%s_%d' % (arm, k))
            if not ok:
                # check progress: angle remaining to target
                _, R = r.pose(arm)
                rem = geom.rot_angle(Rk @ R.T)
                if rem > 0.35:
                    return False
        return True

    def _rotate_back(self, arm, start, gR):
        r = self.r
        _, R = r.pose(arm)
        # undo current rotation incrementally
        d = geom.mat_to_rotvec(gR @ R.T)
        ang = float(np.linalg.norm(d))
        n = max(1, int(math.ceil(ang / 0.3)))
        R0 = R
        for k in range(1, n + 1):
            Rk = geom.rotvec_to_mat(d * k / n) @ R0
            r.servo({arm: (start, Rk)}, vmax=V_MED, tol=0.01, tol_rot=0.1, max_iter=10, name='rotback_%d' % k)


def _phase(r, name, fn, *args, retry=None):
    """Run a phase; log and swallow ordinary exceptions (episode end / done propagate)."""
    try:
        r.log('PHASE', name)
        return fn(*args)
    except (EpisodeEnded, TaskDone):
        raise
    except Exception:
        r.log('phase exception', name, traceback.format_exc()[-1500:])
        if retry is not None:
            try:
                return retry()
            except (EpisodeEnded, TaskDone):
                raise
            except Exception:
                r.log('phase recovery exception', name, traceback.format_exc()[-800:])
    return None


def main(ctx):
    r = Robot(ctx)
    r.log('start', VERSION)
    task = Battery(r)
    try:
        head, imgs = r.calibrate()
        r.save_img(head, 'start_head')
        task.judge = P.NeedleJudge(head)
        r.log('needle baseline', getattr(task.judge, 'base_counts', None), 'fixed_ok', task.judge.fixed_ok,
              'generic_region', task.judge.region)
        L, Rb, comps = P.find_batteries(head) if head is not None else (None, None, [])
        r.log('blobs', [(round(c['u'], 1), round(c['v'], 1), c['n']) for c in comps])
        task.blob = {'left': L, 'right': Rb}
        for a, b in (('left', L), ('right', Rb)):
            task.grasp_xy[a] = task.locate(head, a, b)
        for a in ARMS:
            if task.grasp_xy.get(a) is None:
                # fallback: demo mean battery position
                task.grasp_xy[a] = np.array([-0.200, -0.149]) if a == 'left' else np.array([0.222, -0.144])
                r.log('WARNING no blob for', a, 'using demo mean')
        r.log('grasp_xy', {a: np.round(v, 4).tolist() for a, v in task.grasp_xy.items()})

        def home_both():
            for a in ARMS:
                task.go_home(a)

        _phase(r, 'pick_both', task.pick_both)
        _phase(r, 'insert_left', task.insert, 'left',
               retry=lambda: (r.actuate({'left': -1.0}, min_steps=4, name='recover'), task.go_home('left')))
        _phase(r, 'insert_right', task.insert, 'right',
               retry=lambda: (r.actuate({'right': -1.0}, min_steps=4, name='recover'), task.go_home('right')))
        _phase(r, 'home_both', home_both)

        order = ['left', 'right'] * 4
        flips = 0
        while True:
            res = _phase(r, 'needle', task.needle, 3, 'cfg%d' % flips) or 'unknown'
            if res == 'rotated':
                head, _ = r.observe()
                res2, info = task.judge.judge(head)
                r.log('needle confirm', res2, info)
                if res2 != 'base':
                    r.log('SUCCESS: needle rotated after %d flips' % flips)
                    break
            if flips >= 7:
                r.log('all flips used without success')
                break
            rem = r.remaining_steps()
            if rem is not None and rem < 60:
                r.log('few steps remain', rem)
                break
            arm = order[flips]
            r.log('flip', flips + 1, arm)
            _phase(r, 'flip_' + arm, task.flip, arm, task.flip_dir[arm],
                   retry=lambda: (r.actuate({arm: -1.0}, min_steps=4, name='recover_open'), task.go_home(arm)))
            flips += 1
    except TaskDone:
        r.log('task_complete reported by environment')
    except EpisodeEnded:
        r.log('episode ended')
    except Exception:
        r.log('FATAL', traceback.format_exc()[-3000:])
    r.log('end; steps', r.steps, 'limits', r.limits, 'complete', r.complete)
