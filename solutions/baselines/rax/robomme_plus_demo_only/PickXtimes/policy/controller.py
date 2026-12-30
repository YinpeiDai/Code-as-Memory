"""PickXtimes controller: pick the named cube, place it on the target N times, press the button.

Entry point: main(ctx). Uses only ctx.call(...) MCP tools: plus_observe, plus_step,
plus_pixel_to_position, plus_status (falls back to robomme_* names).
"""
import json
import math
import os
import re
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mcpio  # noqa: E402
from perception import (masks, components, detect_front, sample_pixels, top_face_xy,  # noqa: E402
                        square_yaw, ray_plane_front, WRIST_IN_TCP_P, WRIST_IN_TCP_R, dilate)
from state import PoseEstimator, rotz, rotx, yaw_of, HOME_POS  # noqa: E402
from target_track import TargetTracker, detect_target_front  # noqa: E402

OPEN, CLOSE = -1.0, 1.0
POS_SCALE, ROT_SCALE = 0.05, 0.5
SAFE_Z = 0.15
WORDS = {'one': 1, 'once': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
         'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
REF64 = None
try:
    REF64 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'front_ref64.npy')).astype(float)
except Exception:
    REF64 = None

LOG_PATH = None


def log(*a):
    msg = ' '.join(str(x) for x in a)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if LOG_PATH:
            with open(LOG_PATH, 'a') as fh:
                fh.write(time.strftime('%H:%M:%S ') + msg + '\n')
    except Exception:
        pass


class EpisodeOver(Exception):
    pass


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rotvec_from_R(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: axis from the largest diagonal
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        ax = A[:, i] / math.sqrt(max(A[i, i], 1e-9))
        return ax * th
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return ax * th


def small64(img):
    H, W = img.shape[:2]
    if H % 64 == 0 and W % 64 == 0:
        return img[:, :, :3].reshape(64, H // 64, 64, W // 64, 3).mean((1, 3))
    ys = (np.arange(64) * H / 64).astype(int); xs = (np.arange(64) * W / 64).astype(int)
    return img[ys][:, xs, :3].astype(float)


def parse_instruction(text):
    text = (text or '').lower()
    color = None
    m = re.search(r'pick up the (\w+) cube', text)
    if m:
        color = m.group(1)
    if color not in ('red', 'green', 'blue'):
        for c in ('red', 'green', 'blue'):
            if c in text:
                color = c
                break
    n = 1
    m = re.search(r'repeat\w*\s+(?:this\s+)?(?:action\s+)?(\w+)\s+times?', text)
    if m:
        w = m.group(1)
        n = int(w) if w.isdigit() else WORDS.get(w, 1)
    else:
        m = re.search(r'(\d+|' + '|'.join(WORDS) + r')\s+times', text)
        if m:
            w = m.group(1)
            n = int(w) if w.isdigit() else WORDS.get(w, 1)
        elif 'twice' in text:
            n = 2
    return color, max(1, min(10, n))


# ======================================================================= robot I/O
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.pe = PoseEstimator(log)
        self.status_meta = {}
        self.meta = {}
        self.front = None
        self.wrist = None
        self.step_id = None
        self.st = None
        self.st_fresh = False
        self.ended = False
        self.complete = False
        self.grip = OPEN
        self.n_steps = 0
        self.dr_pos = HOME_POS.copy()  # dead-reckoning fallback
        self.dr_yaw = 0.0
        self.axis_sign = np.ones(3)
        self.image_order_logged = False
        self.max_steps = None
        self.t0 = time.time()
        self.f_open = None
        self.track = 0.8
        self.axis_bad = [0, 0, 0]
        self.live_ref = None
        self.cmd_since_ref = 0.0
        self.frozen_count = 0
        self.pnp_failures = 0
        self.sid_warned = False
        self.sid_mode = None
        self.pnp_logged = False
        self.rot_bad = 0
        self.rot_mode = 'world'
        self.rot_sign = 1.0
        self.flip_checked = False
        self.vis_open_valid = False
        self.tool_names = {}
        self.img_order = None
        self.tracker = None
        self.track_every_step = False

    # ---------------------------------------------------------------- tool names
    def call(self, kind, **args):
        names = self.tool_names.get(kind)
        if names is None:
            names = ['plus_' + kind, 'robomme_' + kind]
        last = None
        for i, nm in enumerate(names):
            try:
                r = self.ctx.call(nm, **args)
                if i > 0 or kind not in self.tool_names:
                    self.tool_names[kind] = [nm]
                return r
            except Exception as e:
                msg = str(e)
                if last is None:
                    last = e
                if i + 1 < len(names) and re.search(r'unknown tool|tool not found|no such tool|not a valid tool|unknown_tool|'
                                                     r'tool .{0,40} (?:not|does not) exist|method not found|-32601|not available|unrecognized', msg, re.I):
                    log(f'[call] {nm} unavailable ({msg[:120]}); trying {names[i + 1]}')
                    continue
                raise
        raise last

    # ---------------------------------------------------------------- status
    def status(self):
        try:
            r = self.call('status')
            m = mcpio.json_meta(r)
            if m:
                self.status_meta = m
            return m
        except Exception as e:
            log('[status] failed', e)
            return {}

    def remaining_steps(self):
        m = self.status_meta
        for path, v in mcpio.find_key(m, r'remaining'):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 'step' in '/'.join(path).lower():
                return int(v)
        return None

    # ---------------------------------------------------------------- parsing
    def _ingest(self, reply, from_observe):
        meta = mcpio.json_meta(reply)
        if meta:
            self.meta = meta
        if mcpio.episode_ended(meta):
            self.ended = True
        if mcpio.task_complete(meta):
            self.complete = True
        if from_observe:
            try:
                self._assign_images(reply, meta)
            except Exception as e:
                log('[images] assign error', e)
            sid = mcpio.find_step_id(meta)
            self.step_id = sid
            if sid is None and not self.sid_warned:
                self.sid_warned = True
                log('[obs] no step id found in observation metadata')
        try:
            st = self.pe.estimate(meta, self.status_meta)
        except Exception as e:
            log('[state] estimate error', e)
            st = None
        if st is not None:
            if self.f_open is None and st.get('fingers') is not None:
                fo = st['fingers']
                if 0.005 < fo < 0.2:
                    self.f_open = fo
                else:
                    self.f_open = -1.0
                    log(f'[state] finger reading {fo} not usable')
            if self.f_open is not None and self.f_open < 0:
                st['fingers'] = None
            self.st = st
            self.st_fresh = True
            self.dr_pos = st['pos'].copy()
            if st.get('yaw') is not None:
                self.dr_yaw = st['yaw']
        return meta, st

    def _assign_images(self, reply, meta):
        blocks = mcpio.image_blocks(reply, with_labels=True)
        allimgs = [(lab, im) for lab, im in blocks]
        rgb = [(i, lab, im) for i, (lab, im) in enumerate(allimgs)
               if im is not None and im.ndim == 3 and im.shape[2] >= 3 and im.dtype == np.uint8]
        if not rgb:
            return
        front = wrist = None
        how = ''
        # 1) labels attached to the blocks
        fl = [x for x in rgb if 'front' in x[1] and 'depth' not in x[1]]
        wl = [x for x in rgb if ('wrist' in x[1] or 'hand' in x[1]) and 'depth' not in x[1]]
        if fl and wl:
            front, wrist, how = fl[0][2], wl[0][2], 'labels'
        # 2) ordered name list in the metadata
        if front is None:
            for path, v in mcpio.walk(meta):
                if isinstance(v, list) and len(v) == len(allimgs) and all(isinstance(x, str) for x in v):
                    low = [x.lower() for x in v]
                    fi = [i for i, n in enumerate(low) if 'front' in n and 'depth' not in n]
                    wi = [i for i, n in enumerate(low) if 'wrist' in n and 'depth' not in n]
                    if fi and wi and allimgs[fi[0]][1] is not None and allimgs[wi[0]][1] is not None:
                        front, wrist, how = allimgs[fi[0]][1], allimgs[wi[0]][1], 'meta-names'
                        break
        scores = None
        # 3) structural cue decided once at home: the front view shows the grey robot base at the
        #    top centre, the wrist view shows dark finger pads at the bottom corners
        if front is None and len(rgb) >= 2:
            if self.img_order is not None and self.img_order[1] == len(rgb):
                fi, wi = self.img_order[0]
                front, wrist, how = rgb[fi][2], rgb[wi][2], 'locked-order'
            else:
                sc = [struct_front_score(im) for _, _, im in rgb]
                i = int(np.argmax(sc))
                rest = [k for k in range(len(rgb)) if k != i]
                if sc[i] > 0.35 and all(sc[k] < sc[i] - 0.3 for k in rest):
                    j = max(rest, key=lambda k: -sc[k])
                    self.img_order = ((i, j), len(rgb))
                    front, wrist, how = rgb[i][2], rgb[j][2], f'structural {np.round(sc, 2).tolist()}'
                    log(f'[images] front/wrist order locked by structure: front=#{i} wrist=#{j} scores={np.round(sc, 2).tolist()}')
        if front is not None and REF64 is not None and not how.startswith(('structural', 'locked')):
            # sanity check against the static front background
            sf = float(np.abs(small64(front) - REF64).mean())
            sw = float(np.abs(small64(wrist) - REF64).mean())
            if sw < sf and sf > 16:
                front, wrist, how = wrist, front, how + '-swapped'
        if front is None:
            how = 'heuristic'
            cands = [im for _, _, im in rgb]
            if REF64 is not None:
                scores = [float(np.abs(small64(im) - REF64).mean()) for im in cands]
                i = int(np.argmin(scores))
                front = cands[i] if scores[i] < 16 else cands[0]
            else:
                front = cands[0]
            others = [im for im in cands if im is not front]
            if others:
                def natural(im):
                    x = im[::4, ::4, :3].astype(np.int32)
                    r, g, b = x[..., 0], x[..., 1], x[..., 2]
                    wood = (r > g) & (g > b) & (r - b > 50)
                    M = masks(im[::4, ::4, :3])
                    cube = M['red'] | M['green'] | M['blue'] | M['purple']
                    grey = (np.abs(r - g) < 6) & (np.abs(g - b) < 6)
                    return float(wood.mean() + cube.mean() - 0.5 * grey.mean())
                ns = [natural(im) for im in others]
                wrist = others[int(np.argmax(ns))]
        self.front = front
        if wrist is not None:
            self.wrist = wrist
        if not self.image_order_logged:
            self.image_order_logged = True
            log(f'[images] blocks={len(allimgs)} rgb={len(rgb)} labels={[x[1][:40] for x in rgb]} how={how} scores={scores}')

    # ---------------------------------------------------------------- calls
    def observe(self):
        if self.ended:
            raise EpisodeOver()
        r = self.call('observe')
        self._ingest(r, True)
        if self.tracker is not None and self.front is not None:
            try:
                det = detect_target_front(self.front)
                near = False
                if det is not None and self.st is not None:
                    p = self.st['pos']
                    near = bool(p[2] < 0.12 and np.linalg.norm(p[:2] - det[0]) < 0.05)
                self.tracker.add(self.n_steps, det, robot_near=near)
                self.last_det = (self.n_steps, det)
            except Exception as e:
                log('[track] error', e)
        return self.meta

    def pose(self):
        if not self.st_fresh:
            try:
                self.observe()
            except EpisodeOver:
                raise
            except Exception as e:
                log('[pose] observe failed', e)
        if self.st is not None and self.st_fresh:
            p = self.st['pos'].copy()
            # liveness: a source that never changes although we command motion is dead
            if self.live_ref is not None and self.cmd_since_ref > 0.08 and np.abs(p - self.live_ref).max() < 1e-9:
                self.frozen_count += 1
                if self.frozen_count >= 4:
                    self.pe.kill_source(self.st.get('source', ''))
                    self.st = None
                    self.st_fresh = False
                    self.frozen_count = 0
                    self.live_ref = None
                    self.cmd_since_ref = 0.0
                    return self.pose()
            elif self.live_ref is None or np.abs(p - self.live_ref).max() >= 1e-9:
                self.frozen_count = 0
                self.live_ref = p.copy()
                self.cmd_since_ref = 0.0
            return p, self.st.get('R'), self.st.get('yaw'), self.st.get('fingers')
        vp = self.visual_pose()
        if vp is not None:
            self.dr_pos, R = vp
            self.dr_yaw = yaw_of(R)
            return self.dr_pos.copy(), R, self.dr_yaw, None
        return self.dr_pos.copy(), None, self.dr_yaw, None

    def visual_pose(self):
        """Wrist-camera PnP from pixel_to_position world points (no proprioception needed)."""
        if self.wrist is None or self.pnp_failures > 5:
            return None
        try:
            us = np.linspace(16, 240, 6).astype(int)
            vs = np.linspace(16, 200, 5).astype(int)
            pix = np.array([(v, u) for v in vs for u in us])
            P = self.pix2world('wrist', pix)
            ok = np.isfinite(P).all(1)
            if ok.sum() < 8:
                self.pnp_failures += 1
                return None
            pix, P = pix[ok], P[ok]
            obs = np.stack([pix[:, 1] + 0.5, pix[:, 0] + 0.5], 1)
            Rt0 = rotz(self.dr_yaw) @ rotx(np.pi)
            Rc = Rt0 @ WRIST_IN_TCP_R
            C = self.dr_pos + Rt0 @ WRIST_IN_TCP_P

            def resid(Rc, C):
                pc = (P - C) @ Rc
                z = np.maximum(pc[:, 2], 1e-4)
                return (np.stack([128 * pc[:, 0] / z + 128, 128 * pc[:, 1] / z + 128], 1) - obs).ravel()

            def expm(w):
                th = np.linalg.norm(w)
                if th < 1e-12:
                    return np.eye(3)
                k = w / th
                Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
            for _ in range(15):
                r0 = resid(Rc, C)
                J = np.zeros((len(r0), 6))
                for j in range(6):
                    dlt = np.zeros(6); dlt[j] = 1e-5
                    J[:, j] = (resid(Rc @ expm(dlt[:3]), C + dlt[3:]) - r0) / 1e-5
                step = np.linalg.lstsq(J, -r0, rcond=None)[0]
                Rc = Rc @ expm(step[:3]); C = C + step[3:]
                if np.abs(step).max() < 1e-7:
                    break
            rms = float(np.sqrt(np.mean(resid(Rc, C) ** 2)))
            if rms > 2.0:
                self.pnp_failures += 1
                log(f'[pnp] poor fit rms={rms:.2f}px')
                return None
            Rt = Rc @ WRIST_IN_TCP_R.T
            p = C - Rt @ WRIST_IN_TCP_P
            if not self.pnp_logged:
                self.pnp_logged = True
                log(f'[pnp] visual TCP pose {np.round(p, 4)} yaw {yaw_of(Rt):.3f} rms {rms:.2f}px')
            return p, Rt
        except EpisodeOver:
            raise
        except Exception as e:
            self.pnp_failures += 1
            log('[pnp] error', e)
            return None

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        self.st_fresh = False
        try:
            r = self.call('step', actions=rows)
        except Exception as e:
            log('[step] error', str(e)[:300])
            if re.search(r'ended|terminated|done|no interactive|not active|closed', str(e), re.I):
                self.ended = True
                raise EpisodeOver()
            # ambiguous: refresh
            try:
                self.status()
                self.observe()
            except EpisodeOver:
                raise
            except Exception:
                pass
            return
        self.n_steps += len(rows)
        self.cmd_since_ref += sum(float(np.linalg.norm(rw[:3])) * POS_SCALE for rw in rows)
        for row in rows:  # dead reckoning (only used when no state is available)
            self.dr_pos = self.dr_pos + 0.6 * POS_SCALE * np.array(row[:3])
            self.dr_yaw += ROT_SCALE * row[5]
        self._ingest(r, False)
        if self.ended:
            raise EpisodeOver()
        if self.track_every_step:
            try:
                self.observe()
            except EpisodeOver:
                raise
            except Exception as e:
                log('[step] tracking observe failed', e)

    def hold(self, n, grip=None):
        g = self.grip if grip is None else grip
        self.grip = g
        self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    # ---------------------------------------------------------------- motion
    def move_to(self, target, yaw=None, vmax=0.03, tol=0.004, max_calls=40, stall_ok=False,
                rows_per_call=4, yaw_tol=0.03, label=''):
        target = np.array(target, float)
        last = None
        last_R = None
        last_yaw = None
        last_cmd = None
        last_rcmd = None
        stalls = 0
        for it in range(max_calls):
            p, R, cy, _ = self.pose()
            err = target - p
            dist = float(np.linalg.norm(err))
            # rotation error (world frame)
            rv = np.zeros(3)
            if yaw is not None:
                if R is not None:
                    Rd = rotz(yaw) @ rotx(np.pi)
                    rv = rotvec_from_R(Rd @ R.T)
                elif cy is not None:
                    rv = np.array([0, 0, wrap(yaw - cy)])
            rerr = float(np.linalg.norm(rv))
            if last is not None:
                moved = p - last
                prog = float(np.linalg.norm(moved))
                cmdn = float(np.linalg.norm(last_cmd))
                # --- convention checks
                for ax in range(3):
                    c = last_cmd[ax]
                    if abs(c) > 0.008 and moved[ax] * c < 0 and abs(moved[ax]) > 0.5 * abs(c):
                        self.axis_bad[ax] += 1
                        if self.axis_bad[ax] >= 2:
                            self.axis_sign[ax] *= -1
                            self.axis_bad[ax] = 0
                            log(f'[conv] position axis {ax} moves opposite to command -> flipping sign')
                    elif abs(c) > 0.008 and moved[ax] * c > 0:
                        self.axis_bad[ax] = 0
                if last_rcmd is not None and np.linalg.norm(last_rcmd) > 0.06:
                    if R is not None and last_R is not None:
                        act = rotvec_from_R(R @ last_R.T)
                    elif cy is not None and last_yaw is not None:
                        act = np.array([0, 0, wrap(cy - last_yaw)])
                    else:
                        act = None
                    if act is not None:
                        dp = float(np.dot(act, last_rcmd)) / float(np.dot(last_rcmd, last_rcmd))
                        if dp < -0.3:
                            self.rot_bad += 1
                            if self.rot_bad >= 2:
                                self.rot_bad = 0
                                if R is not None and self.rot_mode == 'world':
                                    self.rot_mode = 'tool'
                                elif R is not None and self.rot_mode == 'tool':
                                    self.rot_mode = 'world'
                                else:
                                    self.rot_sign *= -1
                                log(f'[conv] rotation opposite to command -> rot_mode={self.rot_mode} rot_sign={self.rot_sign}')
                        elif dp > 0.2:
                            self.rot_bad = 0
                if prog < 0.0008 and dist > tol and rerr < 0.1:
                    stalls += 1
                    if stalls >= (2 if stall_ok else 4):
                        log(f'[move{label}] stalled at {np.round(p, 4)} err {dist:.4f}')
                        return stall_ok
                else:
                    stalls = 0
                    if cmdn > 0.006 and not stall_ok:
                        ratio = float(np.dot(moved, last_cmd) / (cmdn * cmdn))
                        ratio = min(1.3, max(0.2, ratio))
                        self.track = 0.7 * self.track + 0.3 * ratio
            if dist < tol and rerr < yaw_tol:
                return True
            last, last_R, last_yaw = p, R, cy
            k = 1 if dist < 0.015 else min(rows_per_call, max(1, int(dist / vmax)))
            tr = min(1.0, max(0.3, self.track))
            per_real = min(vmax, 0.85 * dist / k) if dist > 1e-6 else 0.0
            per = min(POS_SCALE, per_real / tr)
            d = err / (dist + 1e-9) * per
            rper = rv / k
            rn = np.linalg.norm(rper)
            if rn > 0.15:
                rper = rper * 0.15 / rn
            last_rcmd = rper * k if rn > 1e-9 else None
            rcmd = rper * self.rot_sign
            if self.rot_mode == 'tool' and R is not None:
                rcmd = R.T @ rcmd
            row = list(d * self.axis_sign / POS_SCALE) + list(rcmd / ROT_SCALE) + [self.grip]
            last_cmd = d * k
            self.step([row] * k)
        p, _, _, _ = self.pose()
        log(f'[move{label}] max_calls reached at {np.round(p, 4)} target {np.round(target, 4)}')
        return float(np.linalg.norm(target - p)) < 3 * tol or stall_ok

    def settle(self, max_steps=4, thresh=0.0008):
        p0, _, _, _ = self.pose()
        for _ in range(max_steps):
            self.hold(1)
            p1, _, _, _ = self.pose()
            if np.linalg.norm(p1 - p0) < thresh:
                return True
            p0 = p1
        return False

    def set_gripper(self, g, n=8):
        global OPEN, CLOSE
        was = self.grip
        self.grip = g
        self.hold(n, g)
        if g == CLOSE and was == OPEN and not self.flip_checked:
            self.flip_checked = True
            try:
                self.observe()
                _, _, _, fing = self.pose()
                ratio = self.finger_ratio(fing)
                vis_open = wrist_gripper_open(self.wrist) if (self.wrist is not None and self.vis_open_valid) else None
                log(f'[gripper] after first close: finger_ratio={ratio} wrist_open={vis_open}')
                f_says_open = None if ratio is None else ratio > 0.95
                if (f_says_open is True and vis_open is not False) or (f_says_open is None and vis_open is True):
                    log('[gripper] gripper did not close -> flipping gripper sign convention')
                    OPEN, CLOSE = -OPEN, -CLOSE
                    self.grip = CLOSE
                    self.hold(n, CLOSE)
            except EpisodeOver:
                raise
            except Exception as e:
                log('[gripper] flip check error', e)

    def calibrate_gripper(self):
        """At home: command CLOSE briefly, check that the gripper actually closed, then reopen."""
        global OPEN, CLOSE
        try:
            self.observe()
            _, _, _, f0 = self.pose()
            vis0 = wrist_gripper_open(self.wrist) if self.wrist is not None else None
            self.grip = CLOSE
            self.hold(5, CLOSE)
            self.observe()
            _, _, _, f1 = self.pose()
            vis1 = wrist_gripper_open(self.wrist) if self.wrist is not None else None
            r1 = self.finger_ratio(f1)
            log(f'[gripper-cal] before: fingers={f0} wrist_open={vis0}; after CLOSE: fingers={f1} ratio={r1} wrist_open={vis1}')
            flip = None
            if r1 is not None:
                flip = r1 > 0.9
                if vis0 is True and vis1 is not None and (vis1 is True) != flip:
                    log('[gripper-cal] finger reading and wrist view disagree; trusting finger reading')
            elif vis0 is True and vis1 is not None:
                flip = bool(vis1)
            if flip:
                log('[gripper-cal] gripper did not close -> flipping sign convention')
                OPEN, CLOSE = -OPEN, -CLOSE
            if flip is not None:
                self.flip_checked = True
            self.grip = OPEN
            self.hold(6, OPEN)
        except EpisodeOver:
            raise
        except Exception as e:
            log('[gripper-cal] error', e)
            self.grip = OPEN

    def finger_ratio(self, fing):
        if fing is None or self.f_open is None:
            return None
        return float(fing / self.f_open)

    # ---------------------------------------------------------------- perception
    def pix2world(self, camera, pix):
        """pix: array of (v,u). Returns Nx3 world points (nan where unknown)."""
        out = np.full((len(pix), 3), np.nan)
        for s in range(0, len(pix), 32):
            chunk = pix[s:s + 32]
            sel = [{'camera': camera, 'u': float(u), 'v': float(v)} for v, u in chunk]
            pts = None
            for sid in self._sid_candidates():
                try:
                    args = dict(selections=sel, depth_window_radius=0)
                    if sid is not None:
                        args['observation_step_id'] = int(sid)
                    r = self.call('pixel_to_position', **args)
                    pts = parse_points(r, len(chunk))
                    if pts is None:
                        log('[pix2world] could not parse reply', json.dumps(mcpio.json_meta(r))[:300])
                    self.sid_ok = True
                    break
                except Exception as e:
                    msg = str(e)
                    log('[pix2world] error', msg[:300])
                    m = re.search(r'(?:latest|current|expected)[^0-9]{0,40}(\d+)', msg)
                    if m:
                        self.step_id = int(m.group(1))
                        self.sid_hint = int(m.group(1))
            if pts is None:
                break
            out[s:s + len(chunk)] = pts
        return out

    def _sid_candidates(self):
        c = []
        if self.step_id is not None:
            c.append(self.step_id)
        if getattr(self, 'sid_hint', None) is not None and self.sid_hint not in c:
            c.append(self.sid_hint)
        if not c:
            c = [self.n_steps, None]
        return c[:3]


def parse_points(reply, n):
    meta = mcpio.json_meta(reply)
    keys = ('world_xyz', 'world_position', 'world_point', 'position', 'point', 'xyz', 'world', 'position_m', 'p')
    best = None
    for path, v in mcpio.walk(meta):
        if isinstance(v, list) and len(v) == n and all(isinstance(x, dict) for x in v):
            pts = []
            for d in v:
                pt = None
                for k in keys:
                    if k in d:
                        a = mcpio.numlist(d[k])
                        if a is not None and len(a) == 3:
                            pt = a
                            break
                        if isinstance(d[k], dict) and all(c in d[k] for c in 'xyz'):
                            pt = [d[k]['x'], d[k]['y'], d[k]['z']]
                            break
                if pt is None and all(c in d for c in 'xyz'):
                    pt = [d['x'], d['y'], d['z']]
                if pt is None:
                    for kk, vv in d.items():
                        a = mcpio.numlist(vv)
                        if a is not None and len(a) == 3 and not re.search(r'pixel|uv|cam|ray|normal', kk, re.I):
                            pt = a
                            break
                if d.get('valid') is False or d.get('ok') is False:
                    pt = None
                pts.append(pt if pt is not None else [np.nan] * 3)
            arr = np.array(pts, float)
            if np.isfinite(arr).any():
                return arr
        if isinstance(v, list) and len(v) == n:
            a = mcpio.nested_num(v)
            if a is not None and a.shape == (n, 3):
                best = a
    return best


# ======================================================================= task logic
class Task:
    def __init__(self, robot):
        self.r = robot
        self.color = None
        self.N = 1
        self.cube = None  # dict xy, z_top, yaw
        self.target = None
        self.button = None
        self.others = []
        self.target_moving = False
        self.cube_on_target = False
        self.release_lead = 2

    # ------------------------------------------------------------ perception helpers
    def front_objects(self, robot_exclude=True):
        img = self.r.front
        if img is None:
            return None
        res, M = detect_front(img[:, :, :3], robot_exclude=robot_exclude)
        return res

    def locate_front_cube(self, color, expect=None):
        res = self.front_objects(robot_exclude=False)
        if not res or not res.get(color):
            return None
        best = None
        for comp in res[color][:3]:
            if len(comp) < 12:
                continue
            pts = self.r.pix2world('front', sample_pixels(comp, 96))
            tf = top_face_xy(pts, 0.006)
            if tf is None or not (-0.02 < tf[2] < 0.3):
                # fallback: ray-plane intersection of the mask centroid
                v, u = comp.mean(0)
                p = ray_plane_front(u + 0.5, v + 0.5, 0.03)
                tf = np.array([p[0] - 0.006, p[1], 0.04])
                yaw = None
                src = 'ray'
            else:
                P = pts[np.isfinite(pts).all(1)]
                sel = P[P[:, 2] > tf[2] - 0.006]
                yaw = square_yaw(sel[:, :2]) if len(sel) >= 8 else None
                src = 'depth'
            cand = dict(xy=tf[:2], z_top=float(tf[2]), yaw=yaw, n=len(comp), src=src)
            if expect is not None:
                cand['d'] = float(np.linalg.norm(cand['xy'] - expect))
            if best is None or (expect is not None and cand['d'] < best['d']):
                best = cand
            if expect is None:
                break
        return best

    def locate_front_flat(self, name):
        res = self.front_objects(robot_exclude=True)
        if not res or not res.get(name):
            return None
        comp = res[name][0]
        pts = self.r.pix2world('front', sample_pixels(comp, 64))
        P = pts[np.isfinite(pts).all(1)]
        if name == 'button':
            return self.locate_button_front(res)
        if len(P) >= 5 and np.all(np.abs(np.median(P, 0)[:2]) < 1.0):
            Pm = P[np.abs(P[:, 2] - np.median(P[:, 2])) < 0.01]
            return Pm[:, :2].mean(0), 'depth'
        v, u = comp.mean(0)
        p = ray_plane_front(u + 0.5, v + 0.5, 0.008)
        return p[:2], 'ray'

    def locate_button_front(self, res=None):
        """Button: bright exactly-neutral base (+ grey cap) whose depth top is 1.2-5 cm above the table."""
        img = self.r.front[:, :, :3]
        M = masks(img)
        H, W = M['white'].shape
        excl = dilate(M['purple'], 4)
        excl[:26, 100:156] = True
        white = M['white'] & ~excl
        neutral = (M['white'] | M['grey']) & ~excl
        fallback = None
        for comp in components(white, 8)[:8]:
            v0, u0 = comp.min(0); v1, u1 = comp.max(0)
            if (v1 - v0) > 60 or (u1 - u0) > 60:
                continue
            v0 = max(0, v0 - 6); u0 = max(0, u0 - 6); v1 = min(H - 1, v1 + 6); u1 = min(W - 1, u1 + 6)
            reg = np.argwhere(neutral[v0:v1 + 1, u0:u1 + 1]) + np.array([v0, u0])
            if len(reg) < 10:
                continue
            pts = self.r.pix2world('front', sample_pixels(reg, 96))
            P = pts[np.isfinite(pts).all(1)]
            tf = top_face_xy(P, 0.004) if len(P) >= 5 else None
            if tf is not None and 0.012 < tf[2] < 0.05:
                return tf[:2], 'depth'
            if fallback is None and (tf is None) and 30 <= len(comp) <= 800:
                v, u = reg.mean(0)
                p = ray_plane_front(u + 0.5, v + 0.5, 0.02)
                fallback = (np.array([p[0] - 0.012, p[1]]), 'ray')
        return fallback

    def locate_wrist_cube(self, color, expect):
        img = self.r.wrist
        if img is None:
            return None
        M = masks(img[:, :, :3])[color]
        comps = components(M, 30)
        best = None
        p, R, cy, _ = self.r.pose()
        for comp in comps[:3]:
            # erode one pixel to avoid edge depth mixing
            inner = comp
            pts = self.r.pix2world('wrist', sample_pixels(inner, 96))
            P = pts[np.isfinite(pts).all(1)]
            src = 'depth'
            if len(P) < 8 or np.abs(np.median(P, 0)[:2]).max() > 1.0:
                if R is None:
                    continue
                P = wrist_ray_plane(inner, p, R, 0.04)
                src = 'ray'
            tf = top_face_xy(P, 0.006)
            if tf is None:
                continue
            sel = P[P[:, 2] > tf[2] - 0.006]
            yaw = square_yaw(sel[:, :2]) if len(sel) >= 8 else None
            d = float(np.linalg.norm(tf[:2] - expect))
            cand = dict(xy=tf[:2], z_top=float(tf[2]), yaw=yaw, d=d, n=len(comp), src=src)
            if best is None or d < best['d']:
                best = cand
        return best

    def held_by_vision(self):
        img = self.r.wrist
        if img is None:
            return None
        M = masks(img[:, :, :3])[self.color]
        H, W = M.shape
        frac = float(M[int(H * 0.59):, int(W * 0.23):int(W * 0.78)].mean())
        return frac

    # ------------------------------------------------------------ decisions
    def choose_yaw(self, xy, cube_yaw, cur_yaw):
        if cube_yaw is None:
            cube_yaw = cur_yaw if cur_yaw is not None else 0.0
        cands = []
        for k in (-2, -1, 0, 1, 2):
            psi = cube_yaw + k * np.pi / 2
            if abs(psi) > 2.2:
                continue
            ax = np.array([np.sin(psi), -np.cos(psi)])  # finger closing axis
            clear = 1.0
            for o in self.others:
                for s in (-1, 1):
                    fp = xy + s * 0.05 * ax
                    clear = min(clear, float(np.linalg.norm(fp - o)) - 0.03)
            cands.append((psi, clear))
        # prefer clearance >= 1 cm, then smallest rotation from current
        cy = cur_yaw if cur_yaw is not None else 0.0
        ok = [c for c in cands if c[1] > 0.012]
        pool = ok if ok else sorted(cands, key=lambda c: -c[1])[:1]
        psi = min(pool, key=lambda c: abs(wrap(c[0] - cy)) + 0.3 * abs(c[0]))[0]
        return float(psi)

    # ------------------------------------------------------------ phases
    def init_scene(self):
        r = self.r
        r.tracker = TargetTracker(log)
        r.track_every_step = True
        r.observe()
        instr = mcpio.find_instruction(r.meta)
        if instr is None:
            st = r.status()
            instr = mcpio.find_instruction(st)
        self.color, self.N = parse_instruction(instr)
        log(f'[init] instruction={instr!r} color={self.color} N={self.N}')
        try:
            vo = wrist_gripper_open(r.wrist) if r.wrist is not None else None
            r.vis_open_valid = bool(vo)
            log(f'[init] wrist finger detector at home: open={vo}')
        except Exception:
            pass
        if self.color is None:
            self.color = 'red'
        for attempt in range(3):
            self.cube = self.locate_front_cube(self.color)
            t = self.locate_front_flat('purple')
            b = self.locate_front_flat('button')
            if t is not None:
                self.target = t[0]
            if b is not None:
                self.button = b[0]
            if self.cube is not None and self.target is not None and self.button is not None:
                break
            r.hold(2)
            r.observe()
        self.others = []
        res = self.front_objects(robot_exclude=False) or {}
        for c in ('red', 'green', 'blue', 'yellow'):
            if c == self.color:
                continue
            for comp in res.get(c, [])[:3]:
                if len(comp) < 15:
                    continue
                pts = r.pix2world('front', sample_pixels(comp, 48))
                tf = top_face_xy(pts, 0.006)
                if tf is not None and -0.02 < tf[2] < 0.3:
                    self.others.append(tf[:2])
                else:
                    v, u = comp.mean(0)
                    self.others.append(ray_plane_front(u + 0.5, v + 0.5, 0.03)[:2])
        if b is not None:
            self.others.append(self.button)
        log(f'[init] cube={self.cube} target={self.target} button={self.button} others={self.others}')
        r.calibrate_gripper()

    def lift(self, z=SAFE_Z):
        p, _, _, _ = self.r.pose()
        if p[2] < z - 0.01:
            self.r.move_to([p[0], p[1], z], yaw=None, vmax=0.03, tol=0.01, max_calls=20, label=':lift')

    def pick(self):
        r = self.r
        est = self.cube
        if est is None:
            return False
        self.lift()
        p, R, cy, _ = r.pose()
        yaw = self.choose_yaw(est['xy'], est.get('yaw'), cy)
        r.grip = OPEN
        r.move_to([est['xy'][0], est['xy'][1], SAFE_Z], yaw=yaw, vmax=0.04, tol=0.006, label=':hover')
        r.hold(2, OPEN)
        # wrist refinement
        try:
            r.observe()
            w = self.locate_wrist_cube(self.color, est['xy'])
        except EpisodeOver:
            raise
        except Exception as e:
            log('[pick] wrist refine error', e)
            w = None
        if w is not None and w['d'] < 0.05:
            log(f"[pick] wrist refine xy {np.round(w['xy'], 4)} (front {np.round(est['xy'], 4)}) yaw {w['yaw']} ztop {w['z_top']:.3f} src {w['src']}")
            est = dict(est, xy=w['xy'], z_top=w['z_top'] if 0.0 < w['z_top'] < 0.1 else est['z_top'],
                       yaw=w['yaw'] if w['yaw'] is not None else est.get('yaw'))
        else:
            log(f'[pick] no wrist refinement ({w})')
        p, R, cy, _ = r.pose()
        yaw = self.choose_yaw(est['xy'], est.get('yaw'), cy)
        r.move_to([est['xy'][0], est['xy'][1], SAFE_Z - 0.03], yaw=yaw, vmax=0.03, tol=0.003, label=':align')
        zg = float(np.clip(est.get('z_top', 0.04) - 0.021, 0.012, 0.045))
        r.move_to([est['xy'][0], est['xy'][1], zg + 0.04], yaw=yaw, vmax=0.03, tol=0.004, label=':pre')
        r.move_to([est['xy'][0], est['xy'][1], zg], yaw=yaw, vmax=0.012, tol=0.003, stall_ok=True, label=':descend')
        r.settle()
        p, _, _, _ = r.pose()
        if np.linalg.norm(p[:2] - est['xy']) > 0.004 or abs(p[2] - zg) > 0.008:
            r.move_to([est['xy'][0], est['xy'][1], zg], yaw=yaw, vmax=0.008, tol=0.003, stall_ok=True, max_calls=10, label=':descend2')
            r.settle()
        r.set_gripper(CLOSE, 7)
        p, R, cy, fing = r.pose()
        grasp_pose = p.copy()
        if self.cube_on_target and r.tracker is not None:
            r.tracker.mark_break(r.n_steps + 1)  # the target resumes moving once the cube leaves it
            try:
                sxy = self.target if self.target is not None else grasp_pose[:2]
                r.tracker.set_pause(r.n_steps + 1, sxy)
            except Exception:
                pass
        self.cube_on_target = False
        r.move_to([p[0], p[1], SAFE_Z], yaw=None, vmax=0.03, tol=0.01, max_calls=20, label=':lift')
        r.hold(1)
        r.observe()
        p, R, cy, fing = r.pose()
        frac = self.held_by_vision()
        ratio = r.finger_ratio(fing)
        held_f = None if ratio is None else (0.18 < ratio < 0.88)
        held_v = None if frac is None else frac > 0.22
        log(f'[pick] verify fingers={fing} held_f={held_f} wrist_frac={frac} held_v={held_v}')
        if held_f is None and held_v is None:
            held = True
        elif held_f is None:
            held = held_v
        elif held_v is None:
            held = held_f
        else:
            held = held_f or held_v
            if held_f != held_v:
                # disagree: check the front camera for an elevated cube
                c = self.locate_front_cube(self.color, expect=p[:2])
                if c is not None and c.get('src') == 'depth':
                    held = c['z_top'] > 0.08
                    log(f'[pick] front tie-break ztop={c["z_top"]:.3f} -> held={held}')
        if not held:
            r.set_gripper(OPEN, 6)
            c = self.locate_front_cube(self.color, expect=est['xy'])
            if c is not None:
                self.cube = c
        self.grasp_pose = grasp_pose
        self.grasp_yaw = cy if cy is not None else yaw
        return bool(held)

    # ------------------------------------------------------------ placing
    def obstacles(self):
        out = [np.asarray(o, float) for o in self.others]
        return out

    @staticmethod
    def reachable(q):
        return -0.36 < q[0] < 0.2 and -0.36 < q[1] < 0.36

    def place(self):
        tr = self.r.tracker
        moving = tr is not None and tr.ever_moved()
        if moving:
            self.target_moving = True
        if getattr(self, 'target_moving', False):
            try:
                return self.place_moving()
            except EpisodeOver:
                raise
            except Exception as e:
                log('[place-mv] error', repr(e), traceback.format_exc()[-800:])
                return False
        return self.place_static()

    def place_static(self):
        r = self.r
        tr = r.tracker
        if tr is not None and tr.last() is not None:
            self.target = tr.last()
        if self.target is None:
            r.observe()
            tt = self.locate_front_flat('purple')
            if tt is not None:
                self.target = tt[0]
        t = self.target
        if t is None:
            log('[place] target unknown; placing near the start area')
            t = np.array([-0.05, 0.0])
        r.move_to([t[0], t[1], SAFE_Z], yaw=None, vmax=0.04, tol=0.005, label=':to_target')
        # refresh the target estimate (it may have been occluded before)
        try:
            r.observe()
            if tr is not None and tr.ever_moved():
                log('[place] target started moving; switching to moving placement')
                self.target_moving = True
                return self.place_moving()
            tt = self.locate_front_flat('purple')
            if tt is not None and np.linalg.norm(tt[0] - t) < 0.05:
                t = tt[0]
                self.target = t
        except EpisodeOver:
            raise
        except Exception as e:
            log('[place] re-detect error', e)
        r.move_to([t[0], t[1], 0.06], yaw=None, vmax=0.03, tol=0.004, label=':place_pre')
        r.move_to([t[0], t[1], 0.023], yaw=None, vmax=0.01, tol=0.003, stall_ok=True, label=':place_down')
        r.settle()
        r.set_gripper(OPEN, 7)
        p, R, cy, _ = r.pose()
        release = p.copy()
        r.move_to([p[0], p[1], SAFE_Z], yaw=None, vmax=0.03, tol=0.01, max_calls=20, label=':lift')
        r.hold(1)
        r.observe()
        c = self.locate_front_cube(self.color, expect=t)
        if c is None:
            log('[place] cube not visible after release; assuming on target')
            self.cube = dict(xy=release[:2], z_top=0.048, yaw=cy)
            self.cube_on_target = True
            return True
        d = float(np.linalg.norm(c['xy'] - t))
        log(f"[place] cube at {np.round(c['xy'], 4)} ztop {c['z_top']:.3f} dist to target {d:.4f}")
        if c.get('yaw') is None:
            c['yaw'] = cy
        self.cube = c
        if c.get('src') == 'depth' and c['z_top'] > 0.08:
            return False  # still held / stuck on gripper
        ok = d < 0.03
        self.cube_on_target = ok
        return ok

    def _ensure_phase(self, max_wait=60):
        r, tr = self.r, self.r.tracker
        phi = None
        moved_aside = False
        t_start = r.n_steps
        while r.n_steps - t_start < max_wait:
            m = tr.fit()
            if m is not None and m.get('ok'):
                phi = tr.current_phase(r.n_steps)
                if phi is not None:
                    return phi
                if r.n_steps - t_start >= 4:
                    phi = tr.resume_phase(r.n_steps)
                    if phi is not None:
                        log(f'[phase] from resume point: {getattr(tr, "resume_info", None)}')
                        return phi
            if not moved_aside and r.n_steps - t_start >= 6:
                moved_aside = True
                self._move_aside()
                continue
            r.hold(1)
        try:
            m = tr.fit()
            G = tr.good()
            log(f'[phase] failed: fit={None if m is None else {k: m.get(k) for k in ("ok", "rms", "arc", "amp", "T")}} '
                f'good={len(G)} last_good_t={G[-1][0] if G else None} now={r.n_steps} breaks={getattr(tr, "breaks", None)}')
        except Exception as e:
            log(f'[phase] failed (diag error {e!r})')
        return None

    def _move_aside(self):
        """Move the (lifted) arm where it hides as little of the target's path as possible from the front camera."""
        r, tr = self.r, self.r.tracker
        try:
            if tr.model is not None and tr.model.get('amp', 0) > 0.02:
                path = tr.path_points(72)
            else:
                G = tr.good()[-200:]
                if len(G) < 3:
                    return
                path = np.array([g[1:3] for g in G])
            p, _, _, _ = r.pose()
            base = np.array([-0.615, 0.0])
            obst = self.obstacles()
            best = None
            for gx in np.arange(-0.30, 0.13, 0.03):
                for gy in np.arange(-0.30, 0.31, 0.03):
                    g = np.array([gx, gy])
                    if not self.reachable(g) or any(np.linalg.norm(g - o) < 0.06 for o in obst):
                        continue
                    # occluded corridor ~ segment base->gripper (shifted away from the camera) plus the hand
                    a, b = base, g - np.array([0.06, 0.0])
                    ab = b - a
                    u = np.clip(((path - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
                    dseg = np.linalg.norm(path - (a + u[:, None] * ab[None]), axis=1)
                    hidden = float(np.mean(dseg < 0.08))
                    cost = hidden + 0.4 * float(np.linalg.norm(g - p[:2]))
                    if best is None or cost < best[0]:
                        best = (cost, g, hidden)
            if best is None:
                return
            log(f'[phase] moving aside to {np.round(best[1], 3)} (hidden frac {best[2]:.2f})')
            r.move_to([best[1][0], best[1][1], SAFE_Z], yaw=None, vmax=0.04, tol=0.01, max_calls=12, label=':aside')
        except EpisodeOver:
            raise
        except Exception as e:
            log(f'[phase] move aside failed {e!r}')

    def _arrival(self, xy, t_from, horizon):
        """First time >= t_from at which the predicted target passes closest to xy (and that distance)."""
        tr = self.r.tracker
        ts = np.arange(t_from, t_from + horizon + 1)
        P = np.array([tr.predict(t) for t in ts])
        d = np.linalg.norm(P - xy[None], axis=1)
        # first local minimum below 2 cm
        for i in range(1, len(d) - 1):
            if d[i] <= d[i - 1] and d[i] <= d[i + 1] and d[i] < 0.02:
                # sub-step refine by parabola
                return float(ts[i]), float(d[i])
        if d[0] < 0.02 and d[1] > d[0]:
            return float(ts[0]), float(d[0])
        i = int(np.argmin(d))
        return float(ts[i]), float(d[i])

    def place_moving(self):
        r, tr = self.r, self.r.tracker
        LREL = self.release_lead
        ZREL = 0.042
        phi = self._ensure_phase()
        if phi is None:
            # keep observing (arm aside) for up to ~1.5 periods before trusting the visual fallback
            rem = None
            try:
                rem = r.remaining_steps()
            except Exception:
                pass
            if rem is None or rem > 450:
                log('[place-mv] no usable motion model yet -> keep observing')
                phi = self._ensure_phase(max_wait=250)
        if phi is None:
            log('[place-mv] no usable motion model -> visual fallback')
            return self.place_visual()
        T = tr.period()
        p, _, _, _ = r.pose()
        obst = self.obstacles()
        choice = None
        for tau in range(8, int(T) + 60):
            q = tr.predict(r.n_steps + tau)
            if not self.reachable(q):
                continue
            if any(np.linalg.norm(q - o) < 0.075 for o in obst):
                continue
            dxy = float(np.linalg.norm(q - p[:2]))
            need = dxy / 0.014 + max(0.0, p[2] - ZREL) / 0.011 + 10
            if tau >= need:
                choice = (tau, q)
                break
        if choice is None:
            log('[place-mv] no feasible intercept; visual fallback')
            return self.place_visual()
        tau, q = choice
        log(f'[place-mv] intercept at {np.round(q, 3)} in {tau} steps (period {T:.0f}, now {r.n_steps})')
        if p[2] < 0.09:
            self.lift(0.10)
        r.move_to([q[0], q[1], 0.10], yaw=None, vmax=0.04, tol=0.006, max_calls=30, label=':mv_hover')
        r.move_to([q[0], q[1], ZREL], yaw=None, vmax=0.015, tol=0.004, stall_ok=True, max_calls=25, label=':mv_down')
        waited = 0
        released = False
        while waited < int(1.6 * T) + 20:
            p, _, _, _ = r.pose()
            ph = tr.current_phase(r.n_steps)
            if ph is None and tr.phi is None:
                break
            t_arr, dmin = self._arrival(p[:2], r.n_steps, int(T) + 5)
            left = t_arr - r.n_steps
            if waited % 10 == 0 or left <= LREL + 2:
                log(f'[place-mv] wait: now {r.n_steps} arrival {t_arr:.0f} (in {left:.0f}) dmin {dmin:.4f} pos {np.round(p, 3)}')
            if dmin > 0.02:
                log('[place-mv] hover point not on predicted path; re-plan')
                break
            if left <= LREL:
                if abs(p[2] - ZREL) > 0.02:
                    log('[place-mv] not at release height; skipping this pass')
                else:
                    released = True
                    break
            # stay put (hold the hover pose precisely)
            if np.linalg.norm(p[:2] - q) > 0.006 or abs(p[2] - ZREL) > 0.006:
                r.move_to([q[0], q[1], ZREL], yaw=None, vmax=0.01, tol=0.003, stall_ok=True, max_calls=1, rows_per_call=1, label=':mv_keep')
            else:
                r.hold(1)
            waited += 1
        if not released:
            log('[place-mv] no release (timeout/re-plan)')
            return False
        t_rel = r.n_steps
        r.set_gripper(OPEN, 3)
        tr.mark_break(t_rel + 1)
        p, _, cy, _ = r.pose()
        release = p.copy()
        return self.verify_moving_place(release, cy)

    def verify_moving_place(self, release, cy):
        r, tr = self.r, self.r.tracker
        r.move_to([release[0], release[1], 0.10], yaw=None, vmax=0.03, tol=0.01, max_calls=12, label=':mv_lift')
        dets = []
        for _ in range(7):
            r.hold(1)
            if getattr(r, 'last_det', None) is not None and r.last_det[1] is not None and r.last_det[0] == r.n_steps:
                dets.append((r.n_steps, r.last_det[1][0]))
        c = self.locate_front_cube(self.color, expect=release[:2])
        moved = None
        if len(dets) >= 3:
            P = np.array([d[1] for d in dets])
            moved = float(np.linalg.norm(P[-1] - P[0]))
            span = dets[-1][0] - dets[0][0]
            tgt = P[-1]
        else:
            tgt = None
        exp_move = None
        try:
            if tr.model is not None and len(dets) >= 3:
                exp_move = float(np.linalg.norm(tr.predict(dets[-1][0]) - tr.predict(dets[0][0])))
        except Exception:
            pass
        dcube = float(np.linalg.norm(c['xy'] - tgt)) if (c is not None and tgt is not None) else None
        log(f'[place-mv] verify: target moved {moved} over {len(dets)} obs (model would move {exp_move}); '
            f'cube {None if c is None else np.round(c["xy"], 3)} ztop {None if c is None else round(c["z_top"], 3)} dist {dcube}')
        if c is not None:
            if c.get('yaw') is None:
                c['yaw'] = cy
            self.cube = c
            if c.get('src') == 'depth' and c['z_top'] > 0.08:
                self.cube_on_target = False
                return False
        else:
            self.cube = dict(xy=release[:2], z_top=0.048, yaw=cy)
        stopped = moved is not None and moved < 0.006
        ok = bool(stopped and (dcube is None or dcube < 0.06))
        if not ok and moved is None:
            # could not see the target: judge by the cube landing spot vs. predicted target position
            try:
                d_pred = float(np.linalg.norm(tr.predict(r.n_steps) - (c['xy'] if c is not None else release[:2])))
                ok = d_pred < 0.02
            except Exception:
                ok = False
        self.cube_on_target = ok
        if ok:
            self.target = tgt if tgt is not None else release[:2]
        return ok

    def place_visual(self):
        """Fallback when the motion is not modelled: wait over a point the target has crossed."""
        r, tr = self.r, self.r.tracker
        LREL = self.release_lead
        ZREL = 0.042
        p, _, _, _ = r.pose()
        G = tr.good()
        obst = self.obstacles()
        cands = [np.array(g[1:3]) for g in G[-200:]]
        cands = [q for q in cands if self.reachable(q) and all(np.linalg.norm(q - o) >= 0.075 for o in obst)]
        if not cands:
            log('[place-vis] no candidate point')
            return False
        q = min(cands, key=lambda c: float(np.linalg.norm(c - p[:2])) + 0.5 * abs(c[0] - 0.0))
        log(f'[place-vis] waiting over {np.round(q, 3)}')
        r.move_to([q[0], q[1], 0.10], yaw=None, vmax=0.04, tol=0.006, max_calls=30, label=':vis_hover')
        r.move_to([q[0], q[1], ZREL], yaw=None, vmax=0.015, tol=0.004, stall_ok=True, max_calls=25, label=':vis_down')
        prev = None
        for k in range(320):
            r.hold(1)
            ld = getattr(r, 'last_det', None)
            if ld is None or ld[1] is None or ld[0] != r.n_steps:
                prev = None
                continue
            cur = (ld[0], np.asarray(ld[1][0]))
            if prev is not None and cur[0] > prev[0]:
                v = (cur[1] - prev[1]) / (cur[0] - prev[0])
                if np.linalg.norm(v) > 0.001:
                    p, _, _, _ = r.pose()
                    pred = cur[1] + v * LREL
                    rel = p[:2] - cur[1]
                    if np.linalg.norm(pred - p[:2]) < 0.012 and np.dot(rel, v) > 0:
                        log(f'[place-vis] releasing: target {np.round(cur[1], 3)} v {np.round(v, 4)} pos {np.round(p, 3)}')
                        r.set_gripper(OPEN, 3)
                        tr.mark_break(r.n_steps)
                        p, _, cy, _ = r.pose()
                        return self.verify_moving_place(p.copy(), cy)
            prev = cur
        return False

    def locate_wrist_button(self, expect):
        img = self.r.wrist
        if img is None:
            return None
        M = masks(img[:, :, :3])
        bt = (M['white'] | M['grey']) & ~dilate(M['purple'], 3)
        H, W = bt.shape
        bt[int(H * 0.8):] = False  # finger area
        best = None
        for comp in components(bt, 30)[:4]:
            pts = self.r.pix2world('wrist', sample_pixels(comp, 64))
            P = pts[np.isfinite(pts).all(1)]
            if len(P) < 8:
                continue
            tf = top_face_xy(P, 0.004)
            if tf is None or not (0.015 < tf[2] < 0.07):
                continue
            d = float(np.linalg.norm(tf[:2] - expect))
            if best is None or d < best[1]:
                best = (tf, d)
        return best

    def press_button(self):
        r = self.r
        b = self.button
        if b is None:
            r.observe()
            bb = self.locate_front_flat('button')
            b = bb[0] if bb is not None else None
        if b is None:
            log('[button] unknown position')
            return
        self.lift()
        r.move_to([b[0], b[1], SAFE_Z], yaw=None, vmax=0.04, tol=0.005, label=':to_button')
        try:
            r.hold(1)
            r.observe()
            wb = self.locate_wrist_button(b)
            if wb is not None and wb[1] < 0.03:
                log(f'[button] wrist refine {np.round(wb[0], 4)} (front {np.round(b, 4)})')
                b = wb[0][:2]
                r.move_to([b[0], b[1], SAFE_Z], yaw=None, vmax=0.02, tol=0.004, label=':to_button2')
            else:
                log(f'[button] no wrist refinement ({wb})')
        except EpisodeOver:
            raise
        except Exception as e:
            log('[button] wrist refine error', e)
        for attempt in range(2):
            r.set_gripper(CLOSE, 6)
            r.move_to([b[0], b[1], 0.06], yaw=None, vmax=0.03, tol=0.004, label=':btn_pre')
            r.move_to([b[0], b[1], 0.005], yaw=None, vmax=0.01, tol=0.003, stall_ok=True, max_calls=30, label=':press')
            r.hold(3, CLOSE)
            p, _, _, _ = r.pose()
            log(f'[button] pressed down to z={p[2]:.4f}')
            r.move_to([p[0], p[1], 0.1], yaw=None, vmax=0.03, tol=0.01, max_calls=20, label=':btn_up')
            for _ in range(5):
                r.hold(8, CLOSE)
            log('[button] episode still running after press; pressing again')
    def run(self):
        self.init_scene()
        placed = 0
        fails = 0
        cycles = 0
        while placed < self.N and fails < 6 and cycles < self.N + 8:
            cycles += 1
            rem = None
            try:
                self.r.status()
                rem = self.r.remaining_steps()
            except Exception:
                pass
            log(f'[run] cycle {cycles} placed={placed}/{self.N} fails={fails} steps_used={self.r.n_steps} remaining={rem}')
            if rem is not None and rem < 70:
                log('[run] step budget low; going to the button')
                break
            if time.time() - self.r.t0 > 3600:
                log('[run] wall time low; going to the button')
                break
            if self.cube is None:
                self.r.observe()
                self.cube = self.locate_front_cube(self.color)
                if self.cube is None:
                    fails += 1
                    continue
            if not self.pick():
                fails += 1
                log('[run] grasp failed')
                continue
            if self.place():
                placed += 1
                log(f'[run] placement verified ({placed}/{self.N})')
            else:
                fails += 1
                log('[run] placement not verified')
        log(f'[run] pressing button after placed={placed}/{self.N}')
        self.press_button()


def struct_front_score(im):
    x = im[:, :, :3].astype(np.int32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    neu = (np.abs(r - g) <= 6) & (np.abs(g - b) <= 6)
    top = float(neu[0:22, 108:148].mean())
    dark = x.max(-1) < 90
    pads = float(dark[215:256, 20:80].mean() + dark[215:256, 225:256].mean())
    return top - 0.5 * pads


def wrist_gripper_open(img):
    """True when both dark finger pads are visible far apart at the bottom of the wrist image."""
    im = img[:, :, :3].astype(np.int32)
    H, W = im.shape[:2]
    band = im[int(H * 0.88):int(H * 0.977)]
    dark = (band.max(-1) < 75) & (np.abs(band[..., 0] - band[..., 2]) < 20)
    col = dark.mean(0) > 0.3
    L = np.where(col[:W // 2])[0]
    R = np.where(col[W // 2:])[0] + W // 2
    if len(L) and len(R):
        return bool((R.min() - L.max()) > 0.5 * W)
    return False


def wrist_ray_plane(pix, tcp, Rt, z):
    Rc = Rt @ WRIST_IN_TCP_R
    C = tcp + Rt @ WRIST_IN_TCP_P
    out = []
    for v, u in pix:
        d = Rc @ np.array([(u + 0.5 - 128.0) / 128.0, (v + 0.5 - 128.0) / 128.0, 1.0])
        if abs(d[2]) < 1e-6:
            continue
        s = (z - C[2]) / d[2]
        if s > 0:
            out.append(C + s * d)
    return np.array(out) if out else np.zeros((0, 3))


def main(ctx):
    global LOG_PATH
    try:
        os.makedirs('/workspace/output', exist_ok=True)
        LOG_PATH = '/workspace/output/controller_log.txt'
    except Exception:
        LOG_PATH = None
    robot = Robot(ctx)
    try:
        robot.status()
        try:
            log('[status]', json.dumps(robot.status_meta)[:3000])
        except Exception:
            pass
        task = Task(robot)
        try:
            robot.observe()
            try:
                log('[observe meta]', json.dumps(robot.meta)[:3000])
            except Exception:
                pass
        except EpisodeOver:
            raise
        except Exception as e:
            log('[main] first observe failed', e)
        task.run()
    except EpisodeOver:
        log('[main] episode ended')
    except Exception as e:
        log('[main] fatal error', repr(e), traceback.format_exc()[-2000:])
        # last resort: try to press the button if we know where it is
    log(f'[main] done steps={robot.n_steps} ended={robot.ended} complete={robot.complete} t={time.time() - robot.t0:.1f}s')
