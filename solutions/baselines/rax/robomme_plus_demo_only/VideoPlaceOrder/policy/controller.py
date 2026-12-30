"""VideoPlaceOrder controller (offline-developed; never run live).

Pipeline: parse instruction -> find conditioning video -> placement order + target swaps ->
pick instructed cube (wrist-refined position/yaw) -> place on answer target (wrist-refined) ->
verify, retry.
"""
import json
import os
import re
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mcpparse as mp  # noqa: E402
import perception as pc  # noqa: E402
import video2 as vid  # noqa: E402
import videosrc  # noqa: E402
from geometry import rz, rx, yaw_of, wrap  # noqa: E402

VERSION = 'vpo-v2'
OUT_DIR = '/workspace/output'

# ---- tunables (validated offline on 25 demos unless noted) ----
HOVER_Z = 0.15            # expert hover height
GRASP_Z = 0.020           # expert grasp TCP z 0.017-0.021
PLACE_Z = 0.028           # release height (cube bottom ~8 mm above target) - untested live
LIFT_Z = 0.15
CUBE_TOP_Z = 0.04
TARGET_Z = 0.005          # target surface plane for back-projection
FRONT_CUBE_PLANE = 0.03   # front-camera cube centroid plane; bias corrected below
FRONT_CUBE_DX = -0.0117   # measured bias (25 demos, max dev 2 mm)
FRONT_TARGET_PLANE = 0.006  # target plane for front camera (25 demos, max err 7 mm)
VMAX = 0.30               # max |action| for xyz per step (0.3*0.05 = 1.5 cm/step) - untested live
WMAX = 0.30               # max |action| for rotation per step (0.15 rad/step)
POS_SCALE = 0.05
ROT_SCALE = 0.5
GRIP_OPEN, GRIP_CLOSE = -1.0, 1.0


class Log:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, 'vpo_log.txt'), 'a')
        except Exception:
            self.f = None

    def __call__(self, *a):
        s = '[%s %7.1fs] ' % (VERSION, time.time() - self.t0) + ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(s + '\n')
                self.f.flush()
            except Exception:
                pass


def _short(obj, n=1500):
    try:
        s = json.dumps(obj, default=str)
    except Exception:
        s = repr(obj)
    return s[:n]


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.state = None
        self.cams = {}
        self.meta = {}
        self.step_id = None
        self.ended = False
        self.complete = False
        self.steps_sent = 0
        self.extra_images = []
        self.instruction = None
        self.dr_pos = np.array([-0.0605, 0.0, 0.5211])  # dead-reckoning fallback (demo reset pose)
        self.dr_R = rz(0.0) @ rx(np.pi)
        self.state_ok = None
        self.last_had_state = False
        self.pos_off = np.zeros(3)   # added to parsed TCP position (frame / flange fixes)

    # -- replies --
    def _absorb(self, reply, first=False):
        meta, images = mp.split_reply(reply)
        self.meta = meta
        ended = mp.find_bool(meta, ('episode_ended', 'ended', 'done', 'terminated', 'truncated'))
        comp = mp.find_bool(meta, ('task_complete', 'success', 'is_success'))
        if ended:
            self.ended = True
        if comp:
            self.complete = True
        sid = mp.find_step_id(meta)
        if sid is not None:
            self.step_id = sid
        ins = mp.find_instruction(meta)
        if ins:
            self.instruction = ins
        cams = mp.classify_images(meta, images)
        if cams:
            self.cams.update(cams)
        if first and len(images) > 4:
            self.extra_images = [np.asarray(im.convert('RGB')) for im, _, _ in images
                                 if im.mode in ('RGB', 'RGBA', 'P')]
        st = mp.parse_state(meta)
        self.last_had_state = st is not None
        if st is not None:
            self.state = st
            self.state_ok = True
        try:
            cal = None
            for p, v in mp.walk(meta):
                if p and 'front' in '.'.join(p).lower() and p[-1].lower() in ('extrinsic', 'extrinsics', 'world_to_camera', 'extrinsic_cv'):
                    arr = np.array(v, float)
                    if arr.size in (12, 16):
                        cal = arr.reshape(-1, 4)[:3]
                        break
            if cal is not None and np.abs(cal - pc.FRONT_E).max() > 0.02:
                self.log('WARNING front extrinsic differs from demos:', cal.round(4).tolist())
                pc.set_front_calibration(E=cal)
        except Exception:
            pass
        return meta, images

    PREFIXES = ('plus_', 'robomme_')

    def call(self, name, **kw):
        last = None
        for i, pre in enumerate(self.PREFIXES):
            try:
                r = self.ctx.call(pre + name, **kw)
                if i:
                    self.PREFIXES = (pre,) + tuple(p for p in self.PREFIXES if p != pre)
                    self.log('tool prefix switched to', pre)
                return r
            except RuntimeError as e:
                msg = str(e).lower()
                last = e
                if not re.search(r'(unknown|not found|no such|unsupported|invalid tool|not available|not allowed)', msg):
                    raise
        raise last

    def observe(self, first=False):
        r = self.call('observe')
        meta, images = self._absorb(r, first=first)
        return meta, images

    def status(self):
        try:
            r = self.call('status')
            meta, _ = mp.split_reply(r)
            ended = mp.find_bool(meta, ('episode_ended',))
            if ended:
                self.ended = True
            return meta
        except Exception as e:
            self.log('status failed', repr(e))
            return {}

    def pose(self):
        if self.state is not None:
            return self.state['pos'] + self.pos_off, self.state['R']
        return self.dr_pos.copy(), self.dr_R.copy()

    def fingers(self):
        if self.state is not None and self.state.get('fingers'):
            return self.state['fingers']
        return None

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        before = self.state['pos'].copy() if self.state is not None else None
        r = self.call('step', actions=rows)
        self.steps_sent += len(rows)
        self._absorb(r)
        if self.ended:
            raise EpisodeEnded()
        # dead reckoning (only used when no state can be parsed at all)
        for row in rows:
            self.dr_pos = self.dr_pos + np.array(row[:3]) * POS_SCALE * 0.8
            w = np.array(row[3:6]) * ROT_SCALE * 0.8
            ang = float(np.linalg.norm(w))
            if ang > 1e-9:
                k = w / ang
                Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                self.dr_R = (np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx) @ self.dr_R
        if not self.last_had_state or 'front' not in self.cams:
            # step reply without (parseable) state: fetch the cached observation
            self.observe()
            if self.ended:
                raise EpisodeEnded()

    def refresh(self):
        """Fresh observation (images + state)."""
        self.observe()


def rot_error_vec(R_des, R):
    """axis-angle vector of R_des R^T (world frame)."""
    E = R_des @ R.T
    c = np.clip((np.trace(E) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    if np.pi - ang < 1e-3:
        # 180deg: axis from symmetric part
        w, v = np.linalg.eigh((E + np.eye(3)) / 2)
        ax = v[:, np.argmax(w)]
        return ax * ang
    ax = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / (2 * np.sin(ang))
    return ax * ang


class Controller:
    def __init__(self, ctx):
        self.log = Log()
        self.rb = Robot(ctx, self.log)
        self.color = None
        self.nth = None
        self.answer_px = None
        self.answer_world = None
        self.slots = None
        self.grip = GRIP_OPEN
        self.height_fixed = False
        self.stale_state = False

    # ------------------------------------------------------------------ motion
    def move_to(self, pos, yaw=None, grip=None, tol=0.004, yaw_tol=0.04, max_steps=120, chunk=6, vmax=VMAX):
        rb = self.rb
        grip = self.grip if grip is None else grip
        pos = np.asarray(pos, float)
        used = 0
        last_err = None
        stall = 0
        while used < max_steps:
            p, R = rb.pose()
            e = pos - p
            cur_yaw = yaw_of(R)
            ty = cur_yaw if yaw is None else yaw
            R_des = rz(ty) @ rx(np.pi)
            w = rot_error_vec(R_des, R)
            if R[2, 2] > -0.8:   # parsed rotation not top-down: do not trust roll/pitch
                w = np.array([0.0, 0.0, wrap(ty - cur_yaw)])
            dist = float(np.linalg.norm(e))
            if dist < tol and abs(wrap(ty - cur_yaw)) < yaw_tol and np.linalg.norm(w[:2]) < 0.08:
                return True, dist
            k_pos = int(np.ceil(dist / (vmax * POS_SCALE))) if dist > 0 else 1
            k_rot = int(np.ceil(np.linalg.norm(w) / (WMAX * ROT_SCALE))) if np.linalg.norm(w) > 0 else 1
            k = max(1, k_pos, k_rot)
            n = int(min(chunk, k, max_steps - used))
            a_pos = e / (k * POS_SCALE)
            a_rot = w / (k * ROT_SCALE)
            row = list(np.clip(a_pos, -1, 1)) + list(np.clip(a_rot, -1, 1)) + [grip]
            rb.step([row] * n)
            used += n
            if rb.state is None:
                continue
            if last_err is not None and dist > last_err - 0.0005 and dist > tol:
                stall += 1
            else:
                stall = 0
            last_err = dist
            if stall >= 6:
                self.log('move_to stall at dist %.4f' % dist)
                return False, dist
        p, R = rb.pose()
        return float(np.linalg.norm(pos - p)) < 3 * tol, float(np.linalg.norm(pos - p))

    def gripper(self, value, n=10):
        self.grip = value
        self.rb.step([[0, 0, 0, 0, 0, 0, value]] * n)

    # ------------------------------------------------------------------ perception helpers
    def front(self):
        return self.rb.cams.get('front')

    def wrist(self):
        return self.rb.cams.get('wrist')

    def cube_from_front(self):
        img = self.front()
        if img is None:
            return None
        bl = pc.blobs(pc.color_masks(img)[self.color], 12, dilate=1)
        if not bl:
            return None
        b = max(bl, key=lambda x: x['area'])
        w = pc.pixel_to_plane(b['u'], b['v'], FRONT_CUBE_PLANE)
        return np.array([w[0] + FRONT_CUBE_DX, w[1], CUBE_TOP_Z - 0.02]), b

    def other_cubes_front(self):
        img = self.front()
        out = []
        if img is None:
            return out
        m = pc.color_masks(img)
        for c in ('red', 'green', 'blue'):
            if c == self.color:
                continue
            for b in pc.blobs(m[c], 12, dilate=1):
                w = pc.pixel_to_plane(b['u'], b['v'], FRONT_CUBE_PLANE)
                out.append(np.array([w[0] + FRONT_CUBE_DX, w[1]]))
        return out

    def targets_front(self):
        img = self.front()
        if img is None:
            return []
        t = [b for b in pc.detect_targets(img) if b['area'] >= 25]
        for b in t:
            b['w'] = pc.pixel_to_plane(b['u'], b['v'], FRONT_TARGET_PLANE)
        return t

    # ------------------------------------------------------------------ phases
    def setup(self):
        rb = self.rb
        st = rb.status()
        self.log('status meta:', _short(st, 3000))
        meta, images = rb.observe(first=True)
        self.log('observe meta keys:', list(meta.keys()), 'n_images', len(images),
                 'modes', [(im.mode, im.size, _short(info, 200)) for im, _, info in images][:8])
        self.log('observe meta:', _short({k: v for k, v in meta.items() if k != '_texts'}, 4000))
        self.log('texts:', _short(meta.get('_texts'), 1500))
        self.log('state parsed:', None if rb.state is None else
                 dict(pos=np.round(rb.state['pos'], 4).tolist(), yaw=round(yaw_of(rb.state['R']), 3),
                      fingers=rb.state.get('fingers'), src=rb.state.get('source'),
                      fk_dis=rb.state.get('fk_disagree_m')))
        self.log('cams:', list(rb.cams.keys()), 'front score',
                 None if 'front' not in rb.cams else round(mp.front_score(rb.cams['front']), 1))
        try:
            self.calibrate_state()
        except EpisodeEnded:
            raise
        except Exception:
            self.log('calibrate_state crashed', traceback.format_exc())
        ins = rb.instruction or mp.find_instruction(st)
        self.log('instruction:', ins)
        self.color, self.nth = mp.parse_instruction(ins)
        if self.color is None:
            self.color = self.guess_color()
        if self.nth is None:
            self.nth = 1
        self.log('color', self.color, 'nth', self.nth)

    START_POS = np.array([-0.0605, 0.0, 0.5211])   # identical in all 25 demos

    def calibrate_state(self):
        rb = self.rb
        if rb.state is None:
            self.log('NO STATE PARSED - dead reckoning fallback')
            return
        p0, R0 = rb.pose()
        d = self.START_POS - p0
        self.log('start pose', np.round(p0, 4).tolist(), 'yaw %.3f' % yaw_of(R0), 'R22 %.3f' % R0[2, 2],
                 'offset to demo start', np.round(d, 4).tolist())
        known = []
        for ox in (0.0, 0.615, -0.615):
            for oz in (0.0, 0.1034, -0.1034, 0.107, -0.107):
                known.append(np.array([ox, 0.0, oz]))
        if np.linalg.norm(d) > 0.015:
            best = min(known, key=lambda k: np.linalg.norm(k - d))
            if np.linalg.norm(best - d) < 0.015 and np.linalg.norm(best) > 0:
                rb.pos_off = best
                self.log('WARNING applying known pose offset', best.tolist())
            else:
                self.log('WARNING start pose differs from demos; trusting parsed state')
        # motion probe: down + positive world-z rotation (+0.6 rad commanded)
        meta0 = rb.meta
        p0, R0 = rb.pose()
        rb.step([[0, 0, -0.3, 0, 0, 0.3, GRIP_OPEN]] * 4)
        if not rb.last_had_state:
            rb.observe()
        meta1 = rb.meta
        p1, R1 = rb.pose()
        dp = p1 - p0
        dy = wrap(yaw_of(R1) - yaw_of(R0))
        self.log('probe: dp', np.round(dp, 4).tolist(), 'dyaw %.3f' % dy, 'conv', dict(mp.CONV))
        if dy < 0.2 or R1[2, 2] > -0.8:
            best = None
            for rot, intr in (('axisangle', False), ('euler', False), ('euler', True)):
                mp.CONV['rot'], mp.CONV['euler_intrinsic'] = rot, intr
                try:
                    s0, s1 = mp.parse_state(meta0), mp.parse_state(meta1)
                    if s0 is None or s1 is None:
                        continue
                    d = wrap(yaw_of(s1['R']) - yaw_of(s0['R']))
                    bad = abs(d - 0.5) + (1.0 if s1['R'][2, 2] > -0.8 else 0.0)
                    self.log('  conv', rot, intr, 'dyaw %.3f R22 %.3f' % (d, s1['R'][2, 2]))
                    if best is None or bad < best[0]:
                        best = (bad, rot, intr)
                except Exception as e:
                    self.log('  conv test failed', repr(e))
            if best is not None:
                mp.CONV['rot'], mp.CONV['euler_intrinsic'] = best[1], best[2]
                self.log('WARNING rotation convention set to', best[1:], 'badness %.3f' % best[0])
                rb.observe()
        if np.linalg.norm(dp) < 0.005:
            self.log('WARNING probe: state did not change after motion (stale state?)')
            self.stale_state = True
        if dp[2] > 0.01:
            self.log('WARNING probe: commanded down but z increased')

    def check_height_with_cube(self, wc):
        """Top-face pixel count gives camera depth (demo ratio 0.98-1.03)."""
        rb = self.rb
        if wc is None or wc.get('npts', 0) < 30 or rb.state is None:
            return
        p, R = rb.pose()
        pred = p[2] + 0.0674 - CUBE_TOP_Z
        est = 128 * 0.04 / np.sqrt(wc['npts'])
        self.log('height check: depth pred %.4f est %.4f' % (pred, est))
        if abs(est - pred) > 0.025 and not self.height_fixed:
            dz = est - pred
            rb.pos_off = rb.pos_off + np.array([0, 0, dz])
            self.height_fixed = True
            self.log('WARNING height mismatch; z offset += %.4f' % dz)

    def guess_color(self):
        img = self.front()
        if img is None:
            return 'blue'
        # the instructed cube is parked at (-0.1, 0) at the end of the video
        px = pc.project([-0.1, 0.0, 0.03])
        best, bd = 'blue', 1e9
        m = pc.color_masks(img)
        for c in ('red', 'green', 'blue'):
            for b in pc.blobs(m[c], 12, dilate=1):
                d = np.hypot(b['u'] - px[0], b['v'] - px[1])
                if d < bd:
                    best, bd = c, d
        return best

    def analyse_video(self):
        rb = self.rb
        frames, steps, src = videosrc.find_video([rb.meta], rb.extra_images, self.log, wait_s=15.0)
        self.log('video source:', src, 'frames:', 0 if frames is None else len(frames))
        if not frames:
            return None
        if steps is None:
            steps, stride = videosrc.estimate_steps(len(frames))
            self.log('no step info; assumed stride', stride)
        nth = self.nth if self.nth > 0 else 99
        res = vid.analyse(frames, self.color, nth, steps=steps)
        if self.nth == -1 and res['visits']:
            res = vid.analyse(frames, self.color, len(res['visits']), steps=steps)
        self.log('video analysis: seq', res['seq'], 'visits', res['visits'], 'swaps', res['swaps'],
                 'answer', res['answer'], 'med_dt', res['med_dt'], 'slots',
                 [(round(s['u'], 1), round(s['v'], 1)) for s in res['slots']])
        return res

    def choose_target(self, res):
        """Map the answer slot onto a target detected now; fallback heuristics."""
        tnow = self.targets_front()
        self.log('targets now:', [(round(b['u'], 1), round(b['v'], 1), b['area']) for b in tnow])
        if res is not None and res['answer'] is not None:
            s = res['slots'][res['answer']]
            if tnow:
                b = min(tnow, key=lambda b: np.hypot(b['u'] - s['u'], b['v'] - s['v']))
                if np.hypot(b['u'] - s['u'], b['v'] - s['v']) < 8:
                    return b['w'], 'video'
            w = pc.pixel_to_plane(s['u'], s['v'], FRONT_TARGET_PLANE)
            return w, 'video-slot'
        # fallback: no usable video -> pick a target the cube is not on; prefer by visit list
        cands = tnow
        if res is not None and res.get('answer_partial') is not None:
            s = res['slots'][res['answer_partial']]
            return pc.pixel_to_plane(s['u'], s['v'], FRONT_TARGET_PLANE), 'video-partial'
        if not cands:
            return None, 'none'
        cube = self.cube_from_front()
        if cube is not None:
            cands = [b for b in cands if np.hypot(b['w'][0] - cube[0][0], b['w'][1] - cube[0][1]) > 0.03] or cands
        b = max(cands, key=lambda b: b['area'])
        return b['w'], 'guess'

    def wrist_cube(self):
        img = self.wrist()
        if img is None:
            return None
        p, R = self.rb.pose()
        return pc.cube_top_from_wrist(img, self.color, p, R, top_z=CUBE_TOP_Z)

    def choose_yaw(self, cube_xy, cube_yaw):
        others = self.other_cubes_front()
        p, R = self.rb.pose()
        cur = yaw_of(R)
        cands = []
        for k in (-2, -1, 0, 1, 2):
            y = cube_yaw + k * np.pi / 2
            if abs(y) > np.pi / 2 + 0.15:
                continue
            ax = np.array([np.sin(y), -np.cos(y)])  # finger closing axis
            clear = 1.0
            for o in others:
                for sgn in (1, -1):
                    tip = np.asarray(cube_xy[:2]) + sgn * 0.045 * ax
                    clear = min(clear, float(np.hypot(*(tip - o))))
            cands.append((clear < 0.035, abs(wrap(y - cur)) + 0.2 * abs(y), y, clear))
        cands.sort()
        self.log('yaw candidates', [(round(c[2], 3), round(c[3], 3)) for c in cands])
        return cands[0][2] if cands else cube_yaw

    def holding(self):
        """Vision first (wrist lower-half cube area: holding >= 9000 px, empty <= 1760 px in demos)."""
        img = self.wrist()
        vis = None
        if img is not None:
            m = pc.color_masks(img)[self.color]
            a = int(m[128:, :].sum())
            if a >= 4500:
                vis = True
            elif a <= 2500:
                vis = False
        f = self.rb.fingers()
        fing = None
        if f:
            v = float(np.mean(f))
            if 0.0 <= v <= 0.045:        # metres per finger, as in the demos
                fing = 0.006 < v < 0.03
        if vis is not None:
            return vis, 'vision area %s fingers %s' % (vis, f)
        if fing is not None:
            return fing, 'fingers %s' % f
        return None, 'no-info'

    def pick(self, attempt):
        rb = self.rb
        rb.refresh()
        est = self.cube_from_front()
        if est is None:
            self.log('pick: cube not seen in front view')
            p, R = rb.pose()
            est = (np.array([-0.1, 0.0, 0.02]), None)
        cpos = est[0]
        self.log('pick %d: front estimate' % attempt, np.round(cpos, 4).tolist())
        self.grip = GRIP_OPEN
        ok, d = self.move_to([cpos[0], cpos[1], HOVER_Z], yaw=None, grip=GRIP_OPEN, tol=0.006, max_steps=90, vmax=0.4)
        self.log('hover reached', ok, round(d, 4), 'pose', np.round(rb.pose()[0], 4).tolist())
        yaw_goal = None
        # wrist refinement (twice)
        for it in range(3):
            rb.refresh()
            wc = self.wrist_cube()
            if wc is None:
                self.log('wrist: cube not found (it %d)' % it)
                break
            if it == 0:
                self.check_height_with_cube(wc)
                wc2 = self.wrist_cube() if self.height_fixed else wc
                wc = wc2 or wc
            c = np.array(wc['center'])
            self.log('wrist cube it%d' % it, np.round(c, 4).tolist(), 'yaw %.3f' % wc['yaw'], 'area', wc['area'])
            if np.hypot(c[0] - cpos[0], c[1] - cpos[1]) > 0.08:
                self.log('wrist estimate far from front estimate; ignoring')
                break
            cpos = np.array([c[0], c[1], 0.02])
            yaw_goal = self.choose_yaw(cpos, wc['yaw'])
            z = HOVER_Z if it == 0 else 0.10
            ok, d = self.move_to([cpos[0], cpos[1], z], yaw=yaw_goal, tol=0.003, max_steps=50)
        if yaw_goal is None:
            yaw_goal = yaw_of(rb.pose()[1])
        # descend
        self.move_to([cpos[0], cpos[1], 0.06], yaw=yaw_goal, tol=0.004, max_steps=40)
        ok, d = self.move_to([cpos[0], cpos[1], GRASP_Z], yaw=yaw_goal, tol=0.003, max_steps=40, vmax=0.2)
        self.log('at grasp', ok, round(d, 4), np.round(rb.pose()[0], 4).tolist())
        self.gripper(GRIP_CLOSE, 12)
        self.move_to([cpos[0], cpos[1], LIFT_Z], yaw=yaw_goal, grip=GRIP_CLOSE, tol=0.01, max_steps=40, vmax=0.3)
        rb.refresh()
        h, why = self.holding()
        self.log('holding?', h, why)
        return h is not False

    def view_pose_for(self, xy):
        """TCP xy that puts the wrist camera directly above world point xy (current yaw)."""
        from geometry import WRIST_POS_IN_TCP
        p, R = self.rb.pose()
        off = (R @ WRIST_POS_IN_TCP)[:2]
        return np.asarray(xy[:2], float) - off

    def measure_target_wrist(self, tw):
        rb = self.rb
        rb.refresh()
        img = self.wrist()
        if img is None:
            return None
        p, R = rb.pose()
        ts = pc.targets_from_wrist(img, p, R, plane_z=TARGET_Z)
        ts = [b for b in ts if not b['cut'] and b['area'] >= 40]
        if not ts:
            self.log('wrist: no targets')
            return None
        b = min(ts, key=lambda b: np.hypot(b['world'][0] - tw[0], b['world'][1] - tw[1]))
        d = np.hypot(b['world'][0] - tw[0], b['world'][1] - tw[1])
        self.log('wrist target', np.round(b['world'][:2], 4).tolist(), 'd %.4f' % d, 'area', b['area'],
                 'px', (round(b['u'], 1), round(b['v'], 1)))
        if d < 0.03:
            return np.array([b['world'][0], b['world'][1]])
        return None

    def place(self, tw):
        rb = self.rb
        tw = np.array([tw[0], tw[1], 0.0])
        # 1. look at the target with the wrist camera centred above it (held cube out of view)
        vp = self.view_pose_for(tw)
        ok, d = self.move_to([vp[0], vp[1], LIFT_Z], grip=GRIP_CLOSE, tol=0.005, max_steps=100, vmax=0.4)
        self.log('at view pose', ok, round(d, 4))
        m1 = self.measure_target_wrist(tw)
        if m1 is not None:
            vp = self.view_pose_for(m1)
            if np.hypot(*(vp - rb.pose()[0][:2])) > 0.004:
                self.move_to([vp[0], vp[1], LIFT_Z], grip=GRIP_CLOSE, tol=0.003, max_steps=30)
            m2 = self.measure_target_wrist(m1)
            meas = [m for m in (m1, m2) if m is not None]
            if m2 is not None:
                meas = [m2]   # centred view is the most accurate
            new = np.mean(meas, axis=0)
            self.log('target refined', np.round(tw[:2], 4).tolist(), '->', np.round(new, 4).tolist())
            tw = np.array([new[0], new[1], 0.0])
        # 2. go above and descend
        self.move_to([tw[0], tw[1], LIFT_Z], grip=GRIP_CLOSE, tol=0.004, max_steps=40)
        self.move_to([tw[0], tw[1], 0.07], grip=GRIP_CLOSE, tol=0.004, max_steps=40)
        ok, d = self.move_to([tw[0], tw[1], PLACE_Z], grip=GRIP_CLOSE, tol=0.003, max_steps=40, vmax=0.15)
        self.log('at release', ok, round(d, 4), np.round(rb.pose()[0], 4).tolist())
        self.gripper(GRIP_OPEN, 10)
        self.move_to([tw[0], tw[1], 0.12], grip=GRIP_OPEN, tol=0.01, max_steps=30)
        rb.refresh()
        est = self.cube_from_front()
        if est is None:
            self.log('verify: cube not visible')
            return None
        e = np.hypot(est[0][0] - tw[0], est[0][1] - tw[1])
        self.log('verify: cube at', np.round(est[0][:2], 4).tolist(), 'target', np.round(tw[:2], 4).tolist(),
                 'err %.4f' % e)
        return e

    def run(self):
        self.setup()
        try:
            res = self.analyse_video()
        except Exception:
            self.log('video analysis crashed', traceback.format_exc())
            res = None
        tw, how = self.choose_target(res)
        self.log('target world', None if tw is None else np.round(tw, 4).tolist(), 'via', how)
        if tw is None:
            tw = np.array([0.0, 0.15, 0.0])
        for attempt in range(3):
            if self.rb.ended or self.rb.complete:
                break
            try:
                ok = self.pick(attempt)
                if not ok:
                    self.log('grasp failed, retry')
                    self.move_to(self.rb.pose()[0] + np.array([0, 0, 0.0]), grip=GRIP_OPEN, max_steps=6)
                    self.gripper(GRIP_OPEN, 6)
                    continue
                err = self.place(tw)
                if self.rb.complete:
                    self.log('task_complete reported')
                    break
                if err is not None and err > 0.045:   # front verify estimate has ~2.5 cm bias with arm overhead
                    self.log('placement off by %.3f; retry' % err)
                    continue
                break
            except EpisodeEnded:
                raise
            except Exception:
                self.log('attempt crashed', traceback.format_exc())
                try:
                    self.rb.refresh()
                except Exception:
                    pass
        # park: move up a little, gripper open, then idle without wasting the episode
        try:
            p, _ = self.rb.pose()
            self.move_to([p[0], p[1], max(p[2], 0.15)], grip=GRIP_OPEN, tol=0.01, max_steps=15)
        except EpisodeEnded:
            pass
        self.log('done. steps sent', self.rb.steps_sent, 'complete', self.rb.complete, 'ended', self.rb.ended)


def main(ctx):
    c = None
    try:
        c = Controller(ctx)
        c.run()
    except EpisodeEnded:
        if c:
            c.log('episode ended')
    except Exception:
        msg = traceback.format_exc()
        try:
            c.log('FATAL', msg)
        except Exception:
            print(msg)
