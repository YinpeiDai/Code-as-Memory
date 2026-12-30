"""PickXtimes controller: pick the named cube, place it on the target N times, press the button.

Perception: colour segmentation + plane back-projection with known camera calibration
(front fixed; wrist derived from the TCP pose). Motion: closed-loop delta-pose servoing.
"""
import json
import os
import re
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P  # noqa: E402
import mcpio  # noqa: E402

OUT = '/workspace/output'
POS_SCALE = 0.05
ROT_SCALE = 0.5
Z_TRAVEL = 0.15
Z_GRASP = 0.02
WALL_LIMIT = 4000.0
NUMS = {'one': 1, 'once': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
        'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}


class EpisodeOver(Exception):
    pass


def parse_instruction(text):
    t = (text or '').lower()
    color = None
    m = re.search(r'(red|green|blue)\s+cube', t)
    if m:
        color = m.group(1)
    else:
        for c in ('red', 'green', 'blue'):
            if c in t:
                color = c
                break
    n = 1
    m = re.search(r'repeat\w*\s+(?:this\s+|the\s+)?(?:action\s+)?(\w+)\s+times?', t)
    if m:
        w = m.group(1)
        n = int(w) if w.isdigit() else NUMS.get(w, 1)
    else:
        m = re.search(r'\b(\d+|two|three|four|five|six|seven|eight|nine|ten)\s+times', t)
        if m:
            w = m.group(1)
            n = int(w) if w.isdigit() else NUMS.get(w, 1)
        elif 'twice' in t:
            n = 2
    return color, max(1, min(n, 10))


# ---------------------------------------------------------------- rotations
def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def logmap(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: axis from the diagonal
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def euler_xyz(e):
    cx, sx = np.cos(e[0]), np.sin(e[0]); cy, sy = np.cos(e[1]), np.sin(e[1]); cz, sz = np.cos(e[2]), np.sin(e[2])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def down_R(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1., -1., -1.])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- robot
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.t0 = time.time()
        self.rot_mode = 'axisangle'
        self.close_cmd = 1.0   # documented: +1 closes, -1 opens
        self.open_sum = 0.08
        self.steps = 0
        self.ended = False
        self.success = False
        self.instruction = None
        self.cam_order = None
        self.offset = np.zeros(3)
        self.rot_frame = 'world'
        self.rot_bad = 0
        os.makedirs(OUT, exist_ok=True)
        self.logf = open(os.path.join(OUT, 'controller_log.jsonl'), 'a')
        self.n_logged_meta = 0

    # ------------------------------------------------------------ logging
    def log(self, kind, **kw):
        rec = dict(t=round(time.time() - self.t0, 2), steps=self.steps, kind=kind)
        rec.update(kw)
        try:
            self.logf.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
            self.logf.flush()
        except Exception:
            pass
        if kind in ('phase', 'error', 'info', 'result'):
            print(json.dumps(rec, default=str)[:600])

    # ------------------------------------------------------------ parsing
    def _ingest(self, reply, source):
        m = mcpio.meta(reply)
        if self.n_logged_meta < 4:
            self.log('meta_' + source, meta=mcpio.compact(m),
                     blocks=[(b.get('type'), {k: (v if k != 'data' else len(v)) for k, v in b.items() if k != 'text'})
                             for b in mcpio.blocks(reply) if isinstance(b, dict)])
            self.n_logged_meta += 1
        if mcpio.ended(m):
            self.ended = True
        if mcpio.succeeded(m):
            self.success = True
        st = mcpio.find_state(m)
        if st is not None:
            self.pos_raw, self.rot, self.fing = st
            self.pos = self.pos_raw + self.offset
            self._update_R()
        ins = mcpio.find_instruction(m)
        if ins and not self.instruction:
            self.instruction = ins
        return m

    def _update_R(self):
        """State orientation is documented as axis-angle; demos stored euler xyz. Interpret
        both ways and keep the one with the tool pointing down (we never tilt the tool)."""
        r = np.asarray(self.rot, float)
        Ra, Re = rodrigues(r), euler_xyz(r)
        if np.linalg.norm(r) > np.pi + 0.02:
            mode = 'euler'  # impossible as an axis-angle vector
        else:
            cur = Ra if self.rot_mode == 'axisangle' else Re
            oth = Re if self.rot_mode == 'axisangle' else Ra
            mode = self.rot_mode
            if oth[2, 2] < cur[2, 2] - 0.02:
                mode = 'euler' if self.rot_mode == 'axisangle' else 'axisangle'
        if mode != self.rot_mode:
            self.log('info', msg='orientation interpretation -> ' + mode, rot=r)
            self.rot_mode = mode
        self.R = Ra if self.rot_mode == 'axisangle' else Re

    @property
    def yaw(self):
        return float(np.arctan2(self.R[1, 0], self.R[0, 0]))

    def fsum(self):
        return float(np.sum(self.fing))

    def call_retry(self, tool, tries=3, **kw):
        last = None
        for i in range(tries):
            try:
                return self.ctx.call(tool, **kw)
            except Exception as e:
                last = e
                self.log('error', msg='call failed', tool=tool, err=repr(e)[:400], attempt=i)
                if 'ended' in repr(e).lower() or 'no interactive episode' in repr(e).lower():
                    self.ended = True
                    raise EpisodeOver('ended')
                time.sleep(0.5 * (i + 1))
        raise last

    def observe(self):
        reply = self.call_retry('robomme_observe')
        m = self._ingest(reply, 'observe')
        imgs = [im for im in mcpio.rgb_images(reply) if not im.get('grayish')]
        scene = [im for im in imgs if im.get('wood', 0) > 0.08]
        if len(scene) >= 2 or (len(scene) == 1 and len(imgs) > 2):
            imgs = scene
        self.step_id = mcpio.find_int(m, {'step_id', 'observation_step_id', 'obs_step_id'})
        self.front = self.wrist = None
        lab_f = [im for im in imgs if 'front' in im['label']]
        lab_w = [im for im in imgs if 'wrist' in im['label'] or 'hand' in im['label']]
        if lab_f and lab_w and lab_f[0] is not lab_w[0]:
            self.front, self.wrist = lab_f[0]['arr'], lab_w[0]['arr']
        elif len(imgs) >= 2:
            a, b = imgs[0]['arr'], imgs[1]['arr']
            if self.cam_order == 'swapped':
                a, b = b, a
            self.front, self.wrist = a, b
        elif len(imgs) == 1:
            self.front = imgs[0]['arr']
        return m

    def wrist_E(self):
        return P.wrist_extrinsic(self.pos, self.R)

    def check(self):
        if self.ended:
            raise EpisodeOver()
        if time.time() - self.t0 > WALL_LIMIT:
            raise EpisodeOver('wall')

    def step(self, rows):
        self.check()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        for i in range(0, len(rows), 100):
            try:
                reply = self.ctx.call('robomme_step', actions=rows[i:i + 100])
            except Exception as e:
                # do not resend motion blindly: refresh state and let the closed loop continue
                self.log('error', msg='step failed', err=repr(e)[:400])
                if 'ended' in repr(e).lower() or 'no interactive episode' in repr(e).lower():
                    self.ended = True
                    raise EpisodeOver('ended')
                self.observe()
                return
            self.steps += len(rows[i:i + 100])
            m = self._ingest(reply, 'step')
            self.last_step_meta = m
            if self.ended:
                break
        st_before = getattr(self, 'pos', None)
        # Always refresh with an observation for an up-to-date state & images
        self.observe()
        if self.ended:
            raise EpisodeOver()

    # ------------------------------------------------------------ motions
    def g(self, closed):
        return self.close_cmd if closed else -self.close_cmd

    def hold(self, n, closed):
        self.step([[0, 0, 0, 0, 0, 0, self.g(closed)]] * n)

    def move_to(self, target, yaw=None, closed=False, vmax=0.4, tol=0.004, max_steps=120, chunk=8,
                stop_z_below=None, stall_ok=False):
        target = np.asarray(target, float)
        used = 0
        stalls = 0
        while used < max_steps:
            err = target - self.pos
            Rt = down_R(yaw if yaw is not None else self.yaw)
            rerr = logmap(Rt @ self.R.T)
            if np.linalg.norm(err) < tol and np.linalg.norm(rerr) < 0.04:
                return True
            if stop_z_below is not None and self.pos[2] < stop_z_below:
                return True
            rows = []
            e = err.copy(); re_ = rerr.copy()
            for _ in range(chunk):
                a = e / POS_SCALE
                mx = np.abs(a).max()
                if mx > vmax:
                    a = a * (vmax / mx)
                r = re_ / ROT_SCALE
                if self.rot_frame == 'tool':
                    r = self.R.T @ r
                rm = np.abs(r).max()
                if rm > 0.5:
                    r = r * (0.5 / rm)
                rows.append(list(a) + list(r) + [self.g(closed)])
                e = e - a * POS_SCALE
                re_ = re_ - (self.R @ r if self.rot_frame == 'tool' else r) * ROT_SCALE
                if np.linalg.norm(e) < tol * 0.3 and np.linalg.norm(re_) < 0.01:
                    break
            p0 = self.pos.copy()
            r0 = np.linalg.norm(rerr)
            self.step(rows)
            used += len(rows)
            r1 = np.linalg.norm(logmap(down_R(yaw if yaw is not None else self.yaw) @ self.R.T))
            if r0 > 0.1 and r1 > r0 + 0.02:
                self.rot_bad += 1
                if self.rot_bad >= 2:
                    self.rot_frame = 'tool' if self.rot_frame == 'world' else 'world'
                    self.rot_bad = 0
                    self.log('error', msg='rotation error grew; switching rotation delta frame', frame=self.rot_frame)
            elif r0 > 0.1 and r1 < r0 - 0.02:
                self.rot_bad = 0
            prog = np.linalg.norm(p0 - target) - np.linalg.norm(self.pos - target)
            if prog < 0.0015 and np.linalg.norm(err) > tol:
                stalls += 1
                if stalls >= (2 if stall_ok else 4):
                    self.log('info', msg='move stalled', target=target, pos=self.pos)
                    return False
            else:
                stalls = 0
        self.log('info', msg='move max steps', target=target, pos=self.pos)
        return False

    def set_gripper(self, closed, n=None):
        n = n or (6 if closed else 10)
        self.hold(n, closed)
        prev = self.fsum()
        for _ in range(3):
            self.hold(3, closed)
            if abs(self.fsum() - prev) < 0.001:
                break
            prev = self.fsum()


# ---------------------------------------------------------------- task logic
class Task:
    def __init__(self, robot):
        self.r = robot
        self.placed = 0
        self.use_tool = False
        self.cam_ok = {}
        self.wrist_mode = 'own'

    # --- calibration cross-check with the host's back-projection tool
    def p2p(self, sels):
        r = self.r
        if r.step_id is None:
            return None
        try:
            rep = r.ctx.call('robomme_pixel_to_position', observation_step_id=int(r.step_id), selections=sels,
                             depth_window_radius=1)
        except Exception as e:
            r.log('info', msg='pixel_to_position failed', err=repr(e)[:300])
            return None
        m = mcpio.meta(rep)
        pts = mcpio.find_points3(m)
        r.log('info', msg='pixel_to_position', sels=sels, pts=[(p, v) for p, v in pts][:12], meta=mcpio.compact(m, 1500))
        if len(pts) < len(sels):
            return None
        # prefer entries whose path mentions world/position
        pref = [v for p, v in pts if ('world' in p or 'position' in p or 'point' in p or 'xyz' in p)]
        vals = pref if len(pref) >= len(sels) else [v for p, v in pts]
        return vals[:len(sels)]

    def check_calibration(self, res):
        sels, keys = [], []
        for cam in ('front', 'wrist'):
            if cam not in res:
                continue
            for key in ('target', 'cube'):
                o = res[cam][key]
                if o is not None:
                    u, v = o['uv'] if key == 'target' else o.get('uv_top', o['uv'])
                    sels.append(dict(camera=cam, u=float(u), v=float(v)))
                    keys.append((cam, key))
        if not sels:
            return
        pts = self.p2p(sels)
        if pts is None:
            return
        errs = {}
        for (cam, key), pt in zip(keys, pts):
            errs.setdefault(cam, []).append(float(np.linalg.norm(pt[:2] - res[cam][key]['xy'])))
        self.r.log('info', msg='calibration check (tool vs own xy)', keys=keys, errs=errs)
        tool = {k: p for k, p in zip(keys, pts)}
        cons = [float(np.linalg.norm(tool[('front', k)][:2] - tool[('wrist', k)][:2])) for k in ('target', 'cube')
                if ('front', k) in tool and ('wrist', k) in tool]
        tool_ok = bool(cons) and max(cons) < 0.015
        if tool_ok:
            for cam, e in errs.items():
                self.cam_ok[cam] = max(e) < 0.012
            if self.cam_ok.get('wrist') is False:
                self.wrist_mode = 'tool'
            if not any(self.cam_ok.get(c) for c in errs):
                self.use_tool = True
        else:
            if self.cam_ok.get('wrist') is False and self.cam_ok.get('front') is not False:
                # tool unreliable or unparsable; keep own front, still try own wrist only if it agrees with front
                pass
        self.r.log('info', msg='calibration verdict', cam_ok=self.cam_ok, tool_consistency=cons, tool_ok=tool_ok,
                   use_tool=self.use_tool, wrist_mode=self.wrist_mode)

    def tool_localize(self, res):
        sels, keys = [], []
        for cam in res:
            for key in ('cube', 'target', 'button'):
                o = res[cam][key]
                if o is not None:
                    u, v = o.get('uv_top', o['uv'])
                    sels.append(dict(camera=cam, u=float(u), v=float(v))); keys.append((cam, key))
        pts = self.p2p(sels)
        if pts is None:
            return res
        for (cam, key), pt in zip(keys, pts):
            res[cam][key]['xy'] = np.array(pt[:2])
        return res

    def save_img(self, name, arr):
        try:
            from PIL import Image
            if arr is not None:
                Image.fromarray(arr).save(os.path.join(OUT, name + '.png'))
        except Exception:
            pass

    # --- perception helpers
    def locate_all_home(self):
        r = self.r
        res = {}
        views = []
        if r.front is not None:
            views.append(('front', r.front, P.FRONT_E))
        if r.wrist is not None:
            views.append(('wrist', r.wrist, r.wrist_E()))
        for name, img, E in views:
            res[name] = dict(cube=P.locate_cube(img, self.color, E), target=P.locate_target(img, E),
                             button=P.locate_button(img, E))
        return res

    def fuse(self, res, key, maxdiff=0.03):
        avail = {v: res[v][key]['xy'] for v in ('wrist', 'front') if v in res and res[v][key] is not None}
        good = {v: p for v, p in avail.items() if self.cam_ok.get(v) is not False}
        if good:
            avail = good
        if not avail:
            return None
        if len(avail) == 2 and np.linalg.norm(avail['wrist'] - avail['front']) > maxdiff:
            self.r.log('info', msg='views disagree', key=key, pts=avail)
            if self.cam_ok.get('wrist') and not self.cam_ok.get('front'):
                return avail['wrist']
            return avail['front']  # fixed calibration from the demos
        return np.mean(list(avail.values()), 0)

    def check_frame_offset(self, res):
        """If the state is in a translated frame (e.g. robot base), wrist estimates are shifted by a
        constant relative to the fixed front camera. Estimate and correct it."""
        r = self.r
        if 'front' not in res or 'wrist' not in res:
            return res
        d = []
        for key in ('target', 'cube', 'button'):
            a, b = res['front'][key], res['wrist'][key]
            if a is not None and b is not None:
                d.append(a['xy'] - b['xy'])
        if len(d) < 2:
            return res
        d = np.array(d); off = d.mean(0)
        r.log('info', msg='front-wrist offset check', diffs=d, mean=off)
        if np.linalg.norm(off) > 0.015 and d.std(0).max() < 0.01:
            r.offset = np.array([off[0], off[1], 0.0])
            r.pos = r.pos_raw + r.offset
            r.log('error', msg='state frame offset detected; correcting', offset=r.offset)
            res = self.locate_all_home()
        return res

    def resolve_cameras(self):
        """If cameras could be mislabeled, choose the assignment where front and wrist agree."""
        r = self.r
        if r.front is None or r.wrist is None:
            return
        def agree(fimg, wimg):
            Ew = r.wrist_E()
            d = []
            for fn in (lambda im, E: P.locate_target(im, E), lambda im, E: P.locate_cube(im, self.color, E)):
                a = fn(fimg, P.FRONT_E); b = fn(wimg, Ew)
                if a is not None and b is not None:
                    d.append(np.linalg.norm(a['xy'] - b['xy']))
            return np.mean(d) if d else 9.0
        d1 = agree(r.front, r.wrist)
        d2 = agree(r.wrist, r.front)
        r.log('info', msg='camera assignment check', normal=d1, swapped=d2)
        if d2 + 0.01 < d1 and d2 < 0.03:
            r.cam_order = 'swapped'
            r.front, r.wrist = r.wrist, r.front

    def wrist_cube(self, hint, maxd=0.05):
        r = self.r
        if r.wrist is None:
            return None
        if self.wrist_mode == 'off':
            return None
        if self.use_tool or self.wrist_mode == 'tool':
            c = P.locate_cube(r.wrist, self.color, r.wrist_E())
            if c is None:
                return None
            pts = self.p2p([dict(camera='wrist', u=float(c['uv_top'][0]), v=float(c['uv_top'][1]))])
            if pts is None:
                return None
            c['xy'] = np.array(pts[0][:2])
            if hint is not None and maxd is not None and np.linalg.norm(c['xy'] - hint) > maxd:
                return None
            return c
        c = P.locate_cube(r.wrist, self.color, r.wrist_E(), hint=hint, max_dist=maxd)
        return c

    def detect_polarity(self):
        """Command the documented 'close' briefly; if fingers do not close, flip the convention."""
        r = self.r
        f0 = r.fsum()
        r.open_sum = max(f0, 0.02)
        r.hold(4, True)
        f1 = r.fsum()
        if f1 < f0 - 0.004:
            r.log('info', msg='gripper polarity as documented (+1 closes)', f0=f0, f1=f1)
        else:
            r.hold(4, False)  # -1 under documented convention
            f2 = r.fsum()
            if f2 < f1 - 0.004:
                r.close_cmd = -1.0
                r.log('info', msg='gripper polarity flipped (-1 closes)', f0=f0, f1=f1, f2=f2)
            else:
                r.log('info', msg='gripper polarity unclear; keeping documented', f0=f0, f1=f1, f2=f2)
        r.hold(8, False)
        r.open_sum = max(r.fsum(), 0.02)

    # --- sub-tasks
    def choose_grasp(self, cube_yaw, xy=None):
        """Gripper yaw aligned with the cube faces plus a small offset along the finger axis.
        Among the 90-degree-symmetric yaws prefer the smallest rotation and zero offset unless a
        finger would land near another object. Returns (yaw, offset_xy)."""
        cur = self.r.yaw
        if cube_yaw is None:
            cube_yaw = cur
        cands = [cube_yaw + k * np.pi / 2 for k in range(-4, 5)]
        cands = [c for c in cands if abs(c) <= np.pi / 2 + 0.06]
        if not cands:
            return wrap(cube_yaw), np.zeros(2)
        cands.sort(key=lambda c: abs(c))
        obst = getattr(self, 'obstacles', [])
        if xy is None or not obst:
            return cands[0], np.zeros(2)
        xy = np.asarray(xy, float)

        def clearance(c, sh):
            ax = np.array([-np.sin(c), np.cos(c)])
            worst = 9.0
            for sgn in (-1, 1):
                fp = xy + sh * ax + sgn * 0.046 * ax
                for o, rad in obst:
                    worst = min(worst, np.linalg.norm(fp - o) - rad)
            return worst
        if clearance(cands[0], 0.0) >= 0.01:
            return cands[0], np.zeros(2)
        best = None
        for i, c in enumerate(cands):
            for sh in np.arange(-0.012, 0.0121, 0.003):
                cl = clearance(c, sh)
                score = min(cl, 0.01) - 0.05 * abs(sh) - 0.002 * i
                if best is None or score > best[0]:
                    best = (score, c, sh, cl)
        ax = np.array([-np.sin(best[1]), np.cos(best[1])])
        self.r.log('info', msg='grasp chosen for finger clearance', yaw=best[1], shift=best[2], clearance=best[3])
        return best[1], best[2] * ax

    def choose_yaw(self, cube_yaw, xy=None):
        return self.choose_grasp(cube_yaw, xy)[0]

    def grasp_at(self, xy, yaw_hint=None):
        """Approach from above xy, refine with wrist view, grasp, lift. Returns True if holding."""
        r = self.r
        xy = np.array(xy, float)
        yaw, off = self.choose_grasp(yaw_hint, xy)
        r.move_to([xy[0], xy[1], Z_TRAVEL], yaw=yaw, closed=False, vmax=0.45, tol=0.006)
        for it in range(2):
            c = self.wrist_cube(xy)
            if c is not None:
                r.log('info', msg='wrist refine', it=it, old=xy, new=c['xy'], yaw=c['yaw'], ntop=c['n_top'])
                xy = c['xy']
                if c['yaw'] is not None and c['n_top'] > 30:
                    yaw, off = self.choose_grasp(c['yaw'], xy)
            r.move_to([xy[0], xy[1], Z_TRAVEL], yaw=yaw, closed=False, vmax=0.2, tol=0.003)
        self.last_cube_xy = xy
        g = xy + off
        r.move_to([g[0], g[1], 0.06], yaw=yaw, closed=False, vmax=0.35, tol=0.005)
        r.move_to([g[0], g[1], Z_GRASP], yaw=yaw, closed=False, vmax=0.15, tol=0.003, stall_ok=True)
        r.set_gripper(True)
        fs = r.fsum()
        r.log('info', msg='closed', fingers=r.fing.tolist(), open_sum=r.open_sum, z=r.pos[2])
        if fs < 0.2 * r.open_sum:
            r.log('info', msg='grasp missed (fingers closed fully)')
            r.set_gripper(False)
            r.move_to([r.pos[0], r.pos[1], Z_TRAVEL], closed=False, vmax=0.4, tol=0.01)
            return False
        r.move_to([r.pos[0], r.pos[1], Z_TRAVEL], yaw=yaw, closed=True, vmax=0.35, tol=0.008)
        fs = r.fsum()
        if fs < 0.2 * r.open_sum:
            r.log('info', msg='cube dropped during lift')
            r.set_gripper(False)
            return False
        return True

    def place_on_target(self):
        r = self.r
        t = self.target
        r.move_to([t[0], t[1], Z_TRAVEL], closed=True, vmax=0.45, tol=0.004)
        r.move_to([t[0], t[1], 0.06], closed=True, vmax=0.35, tol=0.004)
        r.move_to([t[0], t[1], 0.012], closed=True, vmax=0.1, tol=0.003, stall_ok=True, stop_z_below=0.016)
        r.log('info', msg='release height', z=r.pos[2], xy=r.pos[:2])
        r.set_gripper(False)
        r.move_to([t[0], t[1], Z_TRAVEL], closed=False, vmax=0.35, tol=0.008)

    def find_cube_anywhere(self):
        """Go to a high viewpoint and search both cameras."""
        r = self.r
        r.move_to([-0.06, 0.0, 0.45], yaw=0.0, closed=False, vmax=0.5, tol=0.02)
        res = self.locate_all_home()
        return self.fuse(res, 'cube'), (res.get('wrist', {}).get('cube') or res.get('front', {}).get('cube') or {}).get('yaw')

    def cube_on_target(self):
        """After lifting above the target: is the cube on the target (wrist view)?"""
        c = self.wrist_cube(self.target, maxd=0.08)
        if c is None:
            return None, None
        return c['xy'], c['yaw']

    def press_button(self):
        r = self.r
        b = self.button
        r.move_to([b[0], b[1], Z_TRAVEL], yaw=0.0, closed=True, vmax=0.45, tol=0.005)
        if r.wrist is not None:
            nb = P.locate_button(r.wrist, r.wrist_E())
            if nb is not None and np.linalg.norm(nb['xy'] - b) < 0.03:
                r.log('info', msg='button wrist refine', old=b, new=nb['xy'])
                b = 0.5 * (b + nb['xy'])
                r.move_to([b[0], b[1], Z_TRAVEL], yaw=0.0, closed=True, vmax=0.2, tol=0.003)
        r.move_to([b[0], b[1], 0.06], yaw=0.0, closed=True, vmax=0.35, tol=0.004)
        r.move_to([b[0], b[1], 0.0], yaw=0.0, closed=True, vmax=0.15, tol=0.003, stall_ok=True)
        r.log('info', msg='button press bottom', z=r.pos[2])
        # keep pushing a little
        r.step([[0, 0, -0.3, 0, 0, 0, r.g(True)]] * 5)
        r.log('info', msg='button after push', z=r.pos[2], success=r.success)
        r.move_to([b[0], b[1], Z_TRAVEL], yaw=0.0, closed=True, vmax=0.35, tol=0.01, max_steps=30)

    def run(self):
        r = self.r
        try:
            st = r.ctx.call('robomme_status')
            sm = mcpio.meta(st)
            r.log('info', msg='robomme_status', meta=mcpio.compact(sm, 2000))
            if not r.instruction:
                r.instruction = mcpio.find_instruction(sm)
        except Exception as e:
            r.log('info', msg='robomme_status failed', err=repr(e))
        r.observe()
        r.log('phase', name='start', instruction=r.instruction, pos=r.pos, rot=r.rot, fing=r.fing,
              have_front=r.front is not None, have_wrist=r.wrist is not None)
        self.color, self.n = parse_instruction(r.instruction)
        if self.color is None:
            self.color = 'red'
            r.log('error', msg='could not parse colour; defaulting to red')
        r.log('phase', name='plan', color=self.color, n=self.n)
        self.save_img('start_front', r.front)
        self.save_img('start_wrist', r.wrist)
        self.resolve_cameras()
        res = self.locate_all_home()
        res = self.check_frame_offset(res)
        r.log('info', msg='home perception', res={k: {kk: (vv['xy'] if vv else None) for kk, vv in v.items()} for k, v in res.items()})
        self.check_calibration(res)
        if not self.cam_ok and 'front' in res and 'wrist' in res:
            ft, wt = res['front']['target'], res['wrist']['target']
            if ft is not None and wt is not None and np.linalg.norm(ft['xy'] - wt['xy']) > 0.015:
                self.wrist_mode = 'off'
                self.cam_ok['wrist'] = False
                r.log('error', msg='wrist view disagrees with front at home and no tool check; wrist refinement off')
        if self.use_tool:
            res = self.tool_localize(res)
        cube = self.fuse(res, 'cube')
        self.target = self.fuse(res, 'target', 0.02)
        self.button = self.fuse(res, 'button', 0.02)
        cyaw = None
        for v in ('wrist', 'front'):
            if v in res and res[v]['cube'] is not None and res[v]['cube']['yaw'] is not None:
                cyaw = res[v]['cube']['yaw']
                break
        self.obstacles = []
        for oc in ('red', 'green', 'blue'):
            if oc == self.color:
                continue
            pts = []
            for v, img, E in (('wrist', r.wrist, r.wrist_E() if r.wrist is not None else None), ('front', r.front, P.FRONT_E)):
                if img is None:
                    continue
                o = P.locate_cube(img, oc, E)
                if o is not None:
                    pts.append(o['xy'])
            if pts:
                self.obstacles.append((pts[0], 0.03))
        if self.button is not None:
            self.obstacles.append((self.button, 0.032))
        r.log('phase', name='localized', cube=cube, cube_yaw=cyaw, target=self.target, button=self.button)
        if self.target is None:
            raise RuntimeError('target not found')

        self.detect_polarity()

        attempts = 0
        cur_xy, cur_yaw = cube, cyaw
        while self.placed < self.n and attempts < self.n + 6:
            attempts += 1
            if cur_xy is None:
                cur_xy, cur_yaw = self.find_cube_anywhere()
                if cur_xy is None:
                    r.log('error', msg='cube not found')
                    break
            r.log('phase', name='grasp', k=self.placed + 1, xy=cur_xy, yaw=cur_yaw)
            ok = self.grasp_at(cur_xy, cur_yaw)
            if not ok:
                # look again near the last position (wrist at travel height)
                c = self.wrist_cube(self.last_cube_xy, maxd=0.1)
                if c is None:
                    cur_xy, cur_yaw = self.find_cube_anywhere()
                else:
                    cur_xy, cur_yaw = c['xy'], c['yaw']
                continue
            r.log('phase', name='place', k=self.placed + 1)
            self.place_on_target()
            xy, yaw = self.cube_on_target()
            if xy is not None and np.linalg.norm(xy - self.target) < 0.03:
                self.placed += 1
                r.log('phase', name='placed', count=self.placed, cube_xy=xy, err=np.linalg.norm(xy - self.target))
                cur_xy, cur_yaw = xy, yaw
            elif xy is None:
                # cube not visible from above the target: assume placed if the arm view is occluded
                self.placed += 1
                r.log('info', msg='cube not seen after place; assuming placed', count=self.placed)
                cur_xy, cur_yaw = self.target.copy(), None
            else:
                r.log('info', msg='cube off target after place', cube_xy=xy)
                cur_xy, cur_yaw = xy, yaw
        if self.button is None:
            r.move_to([-0.06, 0.0, 0.45], yaw=0.0, closed=False, vmax=0.5, tol=0.02)
            res = self.locate_all_home()
            self.button = self.fuse(res, 'button', 0.02)
        if self.button is not None:
            r.log('phase', name='button', xy=self.button)
            self.press_button()
        else:
            r.log('error', msg='button not found')
        r.log('result', placed=self.placed, n=self.n, success_flag=r.success, ended=r.ended, steps=r.steps)


def main(ctx):
    robot = Robot(ctx)
    try:
        Task(robot).run()
    except EpisodeOver as e:
        robot.log('result', msg='episode over', detail=str(e), success_flag=robot.success, steps=robot.steps)
    except Exception as e:
        robot.log('error', msg='exception', err=repr(e), tb=traceback.format_exc())
    finally:
        try:
            robot.logf.close()
        except Exception:
            pass
