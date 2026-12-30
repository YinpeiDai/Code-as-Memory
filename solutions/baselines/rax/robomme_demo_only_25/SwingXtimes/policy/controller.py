"""SwingXtimes controller: pick cube, swing right<->left target N times, place on left, press button.

Built offline from 25 demos (no live episode was available). Every live format assumption is
checked at run time and has a fallback.
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcpio  # noqa: E402
import perception as P  # noqa: E402

VERSION = 'swing-v2'

# ---- tunables (offline-derived from demos; see memory/PROGRESS.md) ----
POS_SCALE = 0.05          # m per unit action
ROT_SCALE = 0.5           # rad per unit action
CARRY_Z = 0.10            # expert hover height over targets (all 25 demos)
APPROACH_Z = 0.20         # wrist look-down height above cube (tcp)
LOOK_Z = 0.13             # second wrist look (expert hover 0.12-0.16 gave 1 deg yaw error)
GRASP_Z = 0.020           # tcp z at grasp (expert 0.016-0.020; cube edge 0.04)
PLACE_Z = 0.050           # tcp z when releasing on left target (expert ~0.07)
PRESS_Z = -0.010          # commanded press depth (button top 0.034; expert target 0.007, blocked at ~0.024)
V_PRESS = 0.018           # per-step delta while pressing (expert error ~0.017 when blocked)
BTN_HOVER_Z = 0.10
V_FREE = 0.025            # m/step free motion
V_CARRY = 0.018           # m/step carrying (expert ~0.01)
V_FINE = 0.012
CHUNK_MAX = 4
CUBE_X_BIAS = 0.005       # ray-plane(z=.02) centroid -> top-face centre (+x of image centroid)
BTN_X_BIAS = -0.013       # ray-plane(z=.02) centroid -> button top centre
FINGER_HOLD_MIN = 0.006   # fingers each >= this when holding 4cm cube (demo: 0.018); empty ~0.0
RED_FRAC = 0.25           # target pixel red fraction meaning "cube registered over target"
WALL_LIMIT_S = 4200.0
R_DOWN = np.diag([1.0, -1.0, -1.0])

LOG_PATH = '/workspace/output/swing_log.txt'


class EpisodeEnded(Exception):
    pass


def log(*a):
    s = ' '.join(str(x) for x in a)
    try:
        print(s, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.t0 = time.time()
        self.pos = mcpio.HOME_POS.copy()
        self.R = R_DOWN.copy()
        self.fingers = None
        self.state_key = None
        self.state_path = None
        self.state_ok = False
        self.rot_ok = False
        self.step_id = None
        self.front = None
        self.wrist = None
        self.cam_order = None     # indices into rgb image list: (front_idx, wrist_idx)
        self.ended = False
        self.complete = False
        self.instruction = None
        self.steps = 0
        self.remaining = None
        self.gsign = 1.0          # +1: action +1 closes (tool doc)
        self.rsign = 1.0
        self.last_objs = None
        self.rot_raw = None
        self.errors = 0
        self.offset = np.zeros(3)     # subtract from reported position
        self.pos_raw = None
        self.R_ref = R_DOWN.copy()    # measured home orientation
        self.rot_frame = 'world'
        self.highlight_ok = True
        self.rgbs = []
        self.rot_mode = 'aa'      # tool doc says axis-angle; demo h5 used rpy -> probed at start

    @staticmethod
    def R_from_raw(v, mode):
        return P.axang_to_R(v) if mode == 'aa' else P.rpy_to_R(v)

    # ---------- reply handling ----------
    def _absorb(self, result, expect=None, tool=''):
        objs = mcpio.text_json(result)
        self.last_objs = objs
        ended = mcpio.find_bool(objs, ['episode_ended'])
        comp = mcpio.find_bool(objs, ['task_complete'])
        if comp:
            self.complete = True
        if ended:
            self.ended = True
        rem = mcpio.find_key(objs, ['remaining_steps', 'steps_remaining', 'remaining_native_steps',
                                    'remaining_step_budget'])
        if mcpio.is_num(rem):
            self.remaining = int(rem)
        sid = mcpio.find_step_id(objs)
        if sid is not None:
            self.step_id = sid
        ins = mcpio.find_instruction(objs)
        if ins and not self.instruction:
            self.instruction = ins
        ref = (expect if expect is not None else self.pos) + self.offset
        st = mcpio.find_state(objs, ref_pos=ref, tol=0.15 if self.state_ok else 0.03, key_hint=self.state_key,
                              path_hint=self.state_path)
        if st is None and not self.state_ok:
            st = mcpio.find_state(objs, ref_pos=None, key_hint=None)
            if st is not None and np.linalg.norm(st['pos'] - ref) > 0.15:
                ps = '/'.join(str(x) for x in st['path']).lower()
                if st['len'] in (6, 7, 8) and any(g in ps for g in mcpio.STATE_GOOD):
                    log('state far from demo home but key looks right; accepting', st['path'], st['pos'])
                else:
                    log('state candidate rejected', st['key'], st['pos'])
                    st = None
        got = False
        if st is not None:
            got = True
            self.pos_raw = np.array(st['pos'], float)
            self.pos = self.pos_raw - self.offset
            if st['rot'] is not None and len(st['rot']) == 3:
                self.rot_raw = np.array(st['rot'], float)
                if self.rot_mode is not None:
                    self.R = self.R_from_raw(self.rot_raw, self.rot_mode)
                    self.rot_ok = True
            if st['fingers'] is not None:
                self.fingers = np.array(st['fingers'], float)
            if not self.state_ok:
                log('state found key=%s len=%s path=%s pos=%s rot=%s fingers=%s' % (
                    st['key'], st['len'], st['path'], np.round(st['pos'], 4),
                    None if st['rot'] is None else np.round(st['rot'], 3), self.fingers))
            self.state_ok = True
            self.state_key = st['key']
            if self.state_path is None:
                self.state_path = tuple(st['path'])
        ims = [x for x in mcpio.decode_images(result) if x[1] is not None and x[1].ndim == 3 and x[1].shape[0] >= 64]
        if ims:
            self.rgbs = [x[1] for x in ims]
            self._assign_images(self.rgbs)
        return got, objs

    def _assign_images(self, rgbs):
        if self.cam_order is None:
            feats = [img_feats(im) for im in rgbs]
            cand = [i for i, f in enumerate(feats) if f[0] > 0.2] or list(range(len(rgbs)))
            if len(cand) == 1:
                self.cam_order = (cand[0], None)
            else:
                # front: no dark gripper fingers at the bottom; wrist: dark fingers (demo 0.093 vs 0.0)
                fi = min(cand, key=lambda i: (feats[i][1], i))
                rest = [i for i in cand if i != fi]
                wi = max(rest, key=lambda i: (feats[i][1], -i))
                if abs(feats[fi][1] - feats[wi][1]) < 0.02:
                    fi, wi = cand[0], cand[1]   # ambiguous: trust block order (front, wrist)
                self.cam_order = (fi, wi)
            log('camera order', self.cam_order, 'feats(orange,dark)', [tuple(round(x, 3) for x in f) for f in feats],
                'n_rgb', len(rgbs))
        fi, wi = self.cam_order
        if fi is not None and fi < len(rgbs):
            self.front = rgbs[fi]
        if wi is not None and wi < len(rgbs):
            self.wrist = rgbs[wi]

    def observe(self):
        r = self.ctx.call('robomme_observe')
        self._absorb(r, tool='observe')
        return r

    def check_time(self):
        return time.time() - self.t0

    def send(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        # expected position for state matching
        exp = self.pos + sum(np.array(r[:3]) for r in rows) * POS_SCALE * 0.7
        try:
            r = self.ctx.call('robomme_step', actions=rows)
        except Exception as ex:
            self.errors += 1
            log('step error', self.errors, repr(ex)[:300])
            if self.errors >= 3:
                raise
            try:
                self.observe()
            except Exception as ex2:
                log('observe error', repr(ex2)[:200])
                raise
            if self.ended:
                raise EpisodeEnded()
            return None
        self.steps += len(rows)
        if self.remaining is not None:
            self.remaining -= len(rows)
        got, objs = self._absorb(r, expect=exp, tool='step')
        if not got:
            try:
                self.observe()
            except Exception as ex:
                log('observe after step failed', repr(ex))
            if not self.state_ok:
                # dead reckoning
                self.pos = self.pos + sum(np.array(r_[:3]) for r_ in rows) * POS_SCALE
        if not self.rot_ok:
            for r_ in rows:
                rv = np.array(r_[3:6]) * ROT_SCALE
                self.R = P.axang_to_R(rv) @ self.R
        if self.ended:
            raise EpisodeEnded()
        return r

    # ---------- motion primitives ----------
    def grip_val(self, close):
        return (1.0 if close else -1.0) * self.gsign

    def rot_err(self, yaw):
        Rt = Rz(yaw) @ self.R_ref
        return P.R_to_axang(Rt @ self.R.T)

    def rot_cmd(self, rv):
        """world-frame rotation vector -> action rotation (frame/sign from the probe)."""
        if self.rot_frame == 'tool':
            return self.R.T @ rv
        return rv * self.rsign

    def R_eff(self):
        """Orientation in the demo (h5) tcp convention, assuming the gripper points down."""
        return Rz(self.yaw()) @ R_DOWN

    def goto(self, target, yaw=None, close=False, vmax=V_FREE, tol=0.004, max_iters=60, rot_tol=0.05,
             chunk=True, label=''):
        target = np.asarray(target, float)
        best = 1e9
        stall = 0
        it = 0
        for it in range(max_iters):
            err = target - self.pos
            dist = float(np.linalg.norm(err))
            rv = self.rot_err(yaw) if yaw is not None else np.zeros(3)
            rerr = float(np.linalg.norm(rv))
            if dist < tol and rerr < rot_tol:
                return True, dist
            if dist < best - 0.002:
                best = dist
                stall = 0
            else:
                stall += 1
                if stall >= 8:
                    log('goto stall', label, 'dist %.4f' % dist)
                    return False, dist
            g = self.grip_val(close)
            if chunk and dist > 3 * vmax:
                k = int(min(CHUNK_MAX, dist / vmax - 1))
                d = err / dist * vmax
                rr = np.clip(self.rot_cmd(rv) / max(k, 1) / ROT_SCALE, -0.3, 0.3)
                rows = [[d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE, rr[0], rr[1], rr[2], g]] * k
            else:
                d = err if dist <= vmax else err / dist * vmax
                rr = np.clip(self.rot_cmd(rv) / ROT_SCALE, -0.3, 0.3)
                rows = [[d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE, rr[0], rr[1], rr[2], g]]
            self.send(rows)
        dist = float(np.linalg.norm(target - self.pos))
        return dist < max(tol * 2, 0.01), dist

    def hold(self, n, close, yaw=None):
        """Hold pose n steps with gripper command (one call)."""
        rows = []
        for _ in range(n):
            rows.append([0, 0, 0, 0, 0, 0, self.grip_val(close)])
        self.send(rows)

    def yaw(self):
        return P.tcp_yaw(self.R @ self.R_ref.T)


def img_feats(im):
    """(orange-table fraction in middle rows, dark fraction in bottom rows)."""
    h = P.hsv(im).astype(int)
    mid = h[60:200]
    orange = float(((mid[..., 0] >= 3) & (mid[..., 0] <= 22) & (mid[..., 1] > 80)).mean())
    b = h[226:]
    dark = float((b[..., 2] < 90).mean())
    return orange, dark


# ---------------- perception wrappers ----------------

def pix_to_world(rb, pixels, camera='front'):
    """pixel_to_position for up to 32 pixels; returns list of np.array/None or None on failure."""
    if rb.step_id is None or not pixels:
        return None
    pixels = pixels[:32]
    try:
        r = rb.ctx.call('robomme_pixel_to_position', observation_step_id=int(rb.step_id),
                        selections=[{'camera': camera, 'u': float(u), 'v': float(v)} for u, v in pixels],
                        depth_window_radius=1)
    except Exception as ex:
        log('pixel_to_position failed', repr(ex)[:300])
        return None
    pts = mcpio.parse_points(r, len(pixels))
    if pts is None:
        try:
            log('pixel_to_position unparsed:', json.dumps(mcpio.text_json(r))[:600])
        except Exception:
            pass
    return pts


def sample_pixels(c, n=32, seed=0):
    rng = np.random.default_rng(seed)
    m = len(c['xs'])
    idx = rng.choice(m, min(n, m), replace=False)
    return [(int(c['xs'][i]), int(c['ys'][i])) for i in idx]


def plausible(p):
    return p is not None and np.all(np.isfinite(p)) and -0.5 < p[0] < 0.35 and abs(p[1]) < 0.45 and -0.03 < p[2] < 0.12


def detect_scene(rb, color):
    """From the current front image: cube (xy), targets R/L (xy + pixel sets), button (xy)."""
    im = rb.front
    ms = P.color_masks(im)
    whites = []
    for w in P.components(ms['white'], min_area=40, row_min=30):
        rp = P.ray_plane(w['u'], w['v'], 0.009, P.FRONT_K, P.FRONT_E)
        if rp[0] < -0.45 or w['area'] > 900:
            continue
        H = P.hsv(im)[w['ys'], w['xs'], 2].astype(float)
        w['vstd'] = float(H.std())
        w['rp'] = rp
        whites.append(w)
    whites = sorted(whites, key=lambda w: -w['area'])[:3]
    # 3D via pixel_to_position (optional)
    use3d = False
    for w in whites:
        pts = pix_to_world(rb, sample_pixels(w, 32, 1))
        ok = [p for p in (pts or []) if plausible(p)]
        if len(ok) >= 8:
            Z = np.array(ok)
            w['zmax'] = float(np.percentile(Z[:, 2], 95))
            w['p3'] = Z
            use3d = True
        else:
            w['zmax'] = None
    btn = None
    if len(whites) >= 3:
        if use3d and all(w.get('zmax') is not None for w in whites):
            btn = max(whites, key=lambda w: w['zmax'])
            # sanity: button should also have the highest vstd; log disagreement
            if btn is not max(whites, key=lambda w: w['vstd']):
                log('button 3D/vstd disagreement; zmax', [round(w['zmax'], 3) for w in whites],
                    'vstd', [round(w['vstd'], 1) for w in whites])
        else:
            btn = max(whites, key=lambda w: w['vstd'])
    tg = [w for w in whites if w is not btn]
    scene = {'ok': False}
    if btn is None or len(tg) < 2:
        log('scene: white comps', len(whites), [(round(w['u']), round(w['v']), w['area']) for w in whites])
        # degrade: if exactly 2 found assume both targets? need button. Fail.
        return scene
    for t in tg:
        t['xy'] = P.ray_plane(t['u'], t['v'], 0.009, P.FRONT_K, P.FRONT_E)[:2]
        if t.get('p3') is not None:
            Z = t['p3']
            top = Z[Z[:, 2] > 0.006]
            if len(top) >= 5:
                q = top.mean(0)[:2]
                if np.linalg.norm(q - t['xy']) > 0.025:
                    log('target rp vs 3D mismatch', np.round(t['xy'], 3), np.round(q, 3))
                    t['xy_3d'] = q
    tg.sort(key=lambda t: t['xy'][1])
    bxy = P.ray_plane(btn['u'], btn['v'], 0.02, P.FRONT_K, P.FRONT_E)[:2] + np.array([BTN_X_BIAS, 0])
    if btn.get('p3') is not None:
        Z = btn['p3']
        top = Z[Z[:, 2] > 0.025]
        if len(top) >= 3:
            q = top.mean(0)[:2]
            if np.linalg.norm(q - bxy) > 0.025:
                log('button rp vs 3D mismatch', np.round(bxy, 3), np.round(q, 3))
                btn['xy_3d'] = q
    scene.update(ok=True, right=tg[0], left=tg[1], button=btn, bxy=bxy)
    # if the static calibration disagrees with the live 3D for all objects, trust 3D
    mism = [o for o in (tg[0], tg[1], btn) if 'xy_3d' in o]
    if len(mism) >= 2:
        log('front calibration seems different; using pixel_to_position positions')
        for t in tg:
            if 'xy_3d' in t:
                t['xy'] = t['xy_3d']
        if 'xy_3d' in btn:
            scene['bxy'] = btn['xy_3d']
        scene['use3d_pos'] = True
        tg.sort(key=lambda t: t['xy'][1])
        scene['right'], scene['left'] = tg[0], tg[1]
    scene['cube'] = detect_cube_front(rb, color, scene)
    log('scene: R', np.round(scene['right']['xy'], 3), 'L', np.round(scene['left']['xy'], 3),
        'button', np.round(scene['bxy'], 3), 'cube', None if scene['cube'] is None else np.round(scene['cube'], 3),
        'use3d', use3d)
    return scene


def detect_cube_front(rb, color, scene=None):
    im = rb.front
    if im is None or color is None:
        return None
    ms = P.color_masks(im)
    mask = ms.get(color)
    if mask is None:
        return None
    mask = mask.copy()
    if scene is not None and scene.get('ok'):
        for t in (scene['right'], scene['left']):   # targets can turn red
            mask[t['ys'], t['xs']] = False
    comps = [c for c in P.components(mask, min_area=25, row_min=30)]
    if not comps:
        return None
    c = comps[0]
    xy = P.ray_plane(c['u'], c['v'], 0.02, P.FRONT_K, P.FRONT_E)[:2] + np.array([CUBE_X_BIAS, 0])
    if scene is not None and scene.get('use3d_pos'):
        pts = pix_to_world(rb, sample_pixels(c, 32, 2))
        ok = [p for p in (pts or []) if plausible(p)]
        if len(ok) >= 6:
            Z = np.array(ok)
            top = Z[Z[:, 2] > Z[:, 2].max() - 0.006]
            xy = top.mean(0)[:2]
    return xy


def target_red_fraction(rb, t):
    im = rb.front
    if im is None:
        return None
    h = P.hsv(im).astype(int)[t['ys'], t['xs']]
    red = ((h[:, 0] <= 5) | (h[:, 0] >= 170)) & (h[:, 1] > 140) & (h[:, 2] > 60)
    return float(red.mean())


def wrist_cube(rb, color, ref_xy, z_top=0.04, pos=None):
    if rb.wrist is None:
        return None
    E = P.wrist_extrinsic(rb.pos if pos is None else pos, rb.R_eff())
    ms = P.color_masks(rb.wrist)
    comps = P.components(ms[color], min_area=40)
    best = None
    for c in comps[:4]:
        pts = np.array([P.ray_plane(x, y, z_top, P.WRIST_K, E)[:2] for x, y in zip(c['xs'], c['ys'])], np.float32)
        import cv2
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        xy = np.array([cx, cy])
        d = np.linalg.norm(xy - ref_xy)
        side = math.sqrt(max(w * h, 1e-12))
        if best is None or d < best['d']:
            best = dict(xy=xy, yaw=float(P.wrap90(np.deg2rad(ang))), side=side, d=d, area=c['area'])
    return best


# ---------------- task phases ----------------

def avoid_waypoints(a, b, avoid, clear=0.07):
    """Waypoints (xy) from a to b keeping >= clear from points in avoid."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    wps = []
    for p in avoid:
        p = np.asarray(p, float)
        ab = b - a
        L = np.linalg.norm(ab)
        if L < 1e-6:
            continue
        s = np.clip(np.dot(p - a, ab) / L ** 2, 0, 1)
        q = a + s * ab
        if np.linalg.norm(p - q) < clear and 0.05 < s < 0.95:
            n = np.array([-ab[1], ab[0]]) / L
            side = np.sign(np.dot(q - p, n)) or 1.0
            wps.append(p + n * side * (clear + 0.02))
    return wps


def move_xy(rb, xy, z, yaw, close, vmax, avoid=(), tol=0.006, label=''):
    for wp in avoid_waypoints(rb.pos[:2], xy, avoid):
        log('waypoint', label, np.round(wp, 3))
        rb.goto([wp[0], wp[1], z], yaw, close, vmax, tol=0.02, max_iters=30, label=label + '-wp')
    return rb.goto([xy[0], xy[1], z], yaw, close, vmax, tol=tol, max_iters=60, label=label)


def holding(rb):
    if rb.fingers is None:
        return None
    return float(np.mean(rb.fingers)) >= FINGER_HOLD_MIN


def check_gripper_sign(rb):
    """At home: command 'open' a few steps; if the fingers close, the sign is flipped."""
    f0 = None if rb.fingers is None else float(np.mean(rb.fingers))
    rb.hold(4, close=False)
    f1 = None if rb.fingers is None else float(np.mean(rb.fingers))
    log('gripper check fingers', f0, '->', f1)
    if f0 is not None and f1 is not None and f1 < f0 - 0.004:
        rb.gsign = -1.0
        log('gripper sign flipped')
        rb.hold(6, close=False)


def calibrate_offset(rb, scene, color):
    """If the reported home position differs from the demo tcp home, decide (via wrist-vs-front cube
    agreement) whether it is a constant frame offset (e.g. hand link instead of tcp) or a real different home."""
    if rb.pos_raw is None or scene.get('cube') is None:
        return
    diff = rb.pos_raw - mcpio.HOME_POS
    if np.linalg.norm(diff) < 0.01:
        return
    res = {}
    for name, off in (('reported', np.zeros(3)), ('offset', diff)):
        wc = wrist_cube(rb, color, scene['cube'], pos=rb.pos_raw - off)
        res[name] = (wc['d'] if wc is not None else 9.0)
    best = min(res, key=res.get)
    log('home differs from demo by', np.round(diff, 4), 'wrist-vs-front cube err', {k: round(v, 3) for k, v in res.items()},
        '-> using', best)
    if best == 'offset' and res['offset'] < 0.05:
        rb.offset = diff.copy()
        rb.pos = rb.pos_raw - rb.offset


def probe_rotation(rb):
    """Command a small +yaw; decide orientation encoding (axis-angle vs rpy) and rotation sign."""
    if rb.rot_raw is None:
        log('rot probe: no orientation in state; dead-reckoning rotation')
        rb.rot_ok = False
        return
    v0 = rb.rot_raw.copy()
    rb.send([[0, 0, 0, 0, 0, 0.4, rb.grip_val(False)]] * 2 + [[0, 0, 0, 0, 0, 0, rb.grip_val(False)]])
    v1 = rb.rot_raw.copy()
    d = {}
    for mode in ('aa', 'rpy'):
        d[mode] = float(P.wrap_pi(P.tcp_yaw(rb.R_from_raw(v1, mode)) - P.tcp_yaw(rb.R_from_raw(v0, mode))))
    log('rot probe raw', np.round(v0, 3), '->', np.round(v1, 3), 'dyaw', {k: round(x, 3) for k, x in d.items()})
    mode = max(d, key=lambda m: abs(d[m]))
    if abs(d[mode]) < 0.05:
        log('rot probe: orientation did not change; dead-reckon rotation')
        rb.rot_mode = None
        rb.rot_ok = False
        rb.R = P.axang_to_R(np.array([0, 0, 0.4 * ROT_SCALE * 2 * 0.8])) @ R_DOWN
        return
    rb.rot_mode = mode
    rb.R_ref = rb.R_from_raw(v0, mode)
    rb.R = rb.R_from_raw(v1, mode)
    rb.rot_ok = True
    ang_ref = float(np.linalg.norm(P.R_to_axang(rb.R_ref @ R_DOWN.T)))
    if ang_ref > 0.1:
        log('WARNING home orientation differs from demo R_DOWN by %.2f rad; yaw is relative to it' % ang_ref)
    if d[mode] < 0:
        rb.rot_frame = 'tool'
        rb.rsign = -1.0
    log('rot probe: mode', mode, 'frame', rb.rot_frame, 'yaw now %.3f' % rb.yaw())
    rb.goto(rb.pos.copy(), 0.0, False, V_FREE, tol=0.01, rot_tol=0.04, max_iters=10, label='unrotate')
    log('after unrotate yaw %.3f' % rb.yaw())


def grasp_cube(rb, color, scene, attempt):
    cube = scene.get('cube')
    if cube is None:
        rb.observe()
        cube = detect_cube_front(rb, color, scene)
    if cube is None:
        log('grasp: cube not found')
        return False
    log('grasp attempt', attempt, 'front cube', np.round(cube, 3))
    avoid = [scene['left']['xy'], scene['right']['xy']]
    move_xy(rb, cube, APPROACH_Z, 0.0, False, V_FREE, tol=0.008, label='approach')
    rb.observe()
    yaw = 0.0
    xy = cube.copy()
    wc = wrist_cube(rb, color, cube)
    if wc is not None and wc['d'] < 0.05:
        xy = wc['xy']
        yaw = wc['yaw']
        log('wrist1 cube', np.round(xy, 3), 'yaw %.1f side %.3f d %.3f' % (math.degrees(yaw), wc['side'], wc['d']))
    else:
        log('wrist1 failed', None if wc is None else (np.round(wc['xy'], 3), wc['d']))
    # rotation sign self-check happens inside goto via measured R; verify after rotate
    rb.goto([xy[0], xy[1], LOOK_Z], yaw, False, V_FREE, tol=0.005, label='look2')
    rb.observe()
    wc2 = wrist_cube(rb, color, xy)
    if wc2 is not None and wc2['d'] < 0.03:
        xy = wc2['xy']
        dyaw = P.wrap90(wc2['yaw'] - rb.yaw()) if rb.rot_ok else 0.0
        yaw = rb.yaw() + dyaw
        log('wrist2 cube', np.round(xy, 3), 'yaw %.1f side %.3f d %.3f' % (math.degrees(yaw), wc2['side'], wc2['d']))
        if abs(dyaw) > 0.03 or np.linalg.norm(rb.pos[:2] - xy) > 0.004:
            rb.goto([xy[0], xy[1], LOOK_Z], yaw, False, V_FINE, tol=0.004, label='align')
    else:
        log('wrist2 failed', None if wc2 is None else (np.round(wc2['xy'], 3), wc2['d']))
    rb.goto([xy[0], xy[1], GRASP_Z + 0.04], yaw, False, V_FREE, tol=0.005, label='pre')
    rb.goto([xy[0], xy[1], GRASP_Z], yaw, False, V_FINE, tol=0.004, max_iters=30, label='descend')
    rb.hold(10, close=True)
    rb.goto([xy[0], xy[1], CARRY_Z], yaw, True, V_FINE, tol=0.008, max_iters=30, label='lift')
    h = holding(rb)
    log('after lift fingers', rb.fingers, 'holding', h)
    if h is False:
        rb.hold(5, close=False)
        rb.goto([xy[0], xy[1], APPROACH_Z], yaw, False, V_FREE, tol=0.01, max_iters=20, label='retreat')
        rb.observe()
        scene['cube'] = detect_cube_front(rb, color, scene)
        return False
    scene['grasp_yaw'] = yaw
    return True


def visit(rb, scene, side, color, label):
    t = scene[side]
    other = scene['left' if side == 'right' else 'right']
    yaw = scene.get('grasp_yaw', rb.yaw())
    ok, d = move_xy(rb, t['xy'], CARRY_Z, yaw, True, V_CARRY, avoid=[other['xy']], tol=0.006, label=label)
    rb.hold(2, close=True)
    rb.observe()
    fr = target_red_fraction(rb, t)
    log('visit', label, 'pos', np.round(rb.pos, 3), 'dist %.4f' % d, 'red %.2f' % (fr or -1), 'fingers', rb.fingers)
    if fr is not None and fr < RED_FRAC and rb.highlight_ok:
        offs = [(0.008, 0), (-0.008, 0), (0, 0.008), (0, -0.008), (0.015, 0.0), (-0.015, 0), (0, 0.015), (0, -0.015)]
        for k, (ox, oy) in enumerate(offs):
            p = t['xy'] + np.array([ox, oy])
            rb.goto([p[0], p[1], CARRY_Z], yaw, True, V_FINE, tol=0.004, max_iters=15, label=label + '-search')
            rb.hold(1, close=True)
            rb.observe()
            fr = target_red_fraction(rb, t)
            log('  search', k, 'red %.2f' % fr)
            if fr >= RED_FRAC:
                t['xy'] = p   # remember the working offset
                break
        if fr < RED_FRAC:
            rb.highlight_ok = False
            log('highlight never seen; disabling search for later visits')
            p = t['xy']
            rb.goto([p[0], p[1], CARRY_Z], yaw, True, V_FINE, tol=0.004, max_iters=15, label=label + '-back')
    return fr


def press_button(rb, scene):
    b = scene['bxy']
    rb.goto([rb.pos[0], rb.pos[1], max(rb.pos[2], 0.12)], None, True, V_FREE, tol=0.01, max_iters=10, label='up')
    move_xy(rb, b, BTN_HOVER_Z, 0.0, True, V_FREE, tol=0.005, label='btn-hover')
    rb.goto([b[0], b[1], 0.05], 0.0, True, V_FINE, tol=0.004, max_iters=20, label='btn-pre')
    for k in range(2):
        rb.goto([b[0], b[1], PRESS_Z], 0.0, True, V_PRESS, tol=0.003, max_iters=14, label='press')
        log('press bottom z %.4f' % rb.pos[2], 'complete', rb.complete)
        rb.hold(2, close=True)
        rb.goto([b[0], b[1], BTN_HOVER_Z], 0.0, True, V_FREE, tol=0.01, max_iters=15, label='btn-up')
        if rb.complete or rb.ended:
            return True
        if k == 0:
            log('button press did not end episode; pressing again')
    return rb.complete


def run(rb):
    rb.observe()
    log(VERSION, 'instruction:', rb.instruction, 'step_id', rb.step_id, 'state_ok', rb.state_ok,
        'pos', np.round(rb.pos, 4), 'fingers', rb.fingers, 'remaining', rb.remaining)
    color, n_swings, _ = mcpio.parse_instruction(rb.instruction)
    if color not in ('red', 'green', 'blue'):
        log('unknown colour', color, '-> defaulting to red')
        color = 'red'
    log('parsed colour', color, 'swings', n_swings)
    if rb.front is None:
        log('no front image!')
    scene = detect_scene(rb, color)
    if not scene.get('ok') and len(rb.rgbs) > 1:
        for i in range(len(rb.rgbs)):
            if rb.cam_order and i == rb.cam_order[0]:
                continue
            rb.front = rb.rgbs[i]
            scene = detect_scene(rb, color)
            if scene.get('ok'):
                others = [j for j in range(len(rb.rgbs)) if j != i]
                rb.cam_order = (i, others[0] if others else None)
                log('front camera re-assigned to image', i, 'order', rb.cam_order)
                rb.wrist = rb.rgbs[rb.cam_order[1]] if rb.cam_order[1] is not None else None
                break
    if not scene.get('ok'):
        rb.observe()
        scene = detect_scene(rb, color)
        if not scene.get('ok'):
            log('scene detection failed; abort')
            return
    try:
        os.makedirs('/workspace/output', exist_ok=True)
        from PIL import Image
        Image.fromarray(rb.front).save('/workspace/output/front0.png')
        if rb.wrist is not None:
            Image.fromarray(rb.wrist).save('/workspace/output/wrist0.png')
    except Exception:
        pass
    calibrate_offset(rb, scene, color)
    check_gripper_sign(rb)
    probe_rotation(rb)
    ok = False
    for attempt in range(4):
        ok = grasp_cube(rb, color, scene, attempt)
        if ok:
            break
    if not ok:
        log('grasp failed after attempts; pressing button anyway')
        press_button(rb, scene)
        return
    seq = []
    for i in range(n_swings):
        seq += [('right', 'R%d' % (i + 1)), ('left', 'L%d' % (i + 1))]
    i = 0
    regrasps = 0
    while i < len(seq):
        side, label = seq[i]
        if rb.check_time() > WALL_LIMIT_S:
            log('wall time low; skipping to button')
            break
        if rb.remaining is not None and rb.remaining < 60:
            log('steps low; skipping to button')
            break
        visit(rb, scene, side, color, label)
        if holding(rb) is False:
            log('cube lost during', label)
            regrasps += 1
            if regrasps > 2:
                break
            rb.hold(4, close=False)
            rb.goto([rb.pos[0], rb.pos[1], APPROACH_Z], None, False, V_FREE, tol=0.01, max_iters=15, label='up')
            rb.observe()
            scene['cube'] = detect_cube_front(rb, color, scene)
            got = False
            for attempt in range(3):
                got = grasp_cube(rb, color, scene, attempt)
                if got:
                    break
            if not got:
                break
            continue   # redo this visit
        i += 1
    # place on the left target
    L = scene['left']['xy']
    yaw = scene.get('grasp_yaw', rb.yaw())
    rb.goto([L[0], L[1], PLACE_Z], yaw, True, V_FINE, tol=0.005, max_iters=30, label='place-down')
    rb.hold(6, close=False)
    rb.goto([L[0], L[1], 0.12], yaw, False, V_FREE, tol=0.01, max_iters=20, label='place-up')
    rb.observe()
    log('after place red(L) %.2f' % (target_red_fraction(rb, scene['left']) or -1))
    press_button(rb, scene)
    log('done; complete', rb.complete, 'ended', rb.ended, 'steps', rb.steps, 'time %.0f' % rb.check_time())


def main(ctx):
    rb = Robot(ctx)
    log('==== start', VERSION)
    try:
        run(rb)
    except EpisodeEnded:
        log('episode ended; complete', rb.complete, 'steps', rb.steps)
    except Exception:
        log('EXCEPTION', traceback.format_exc())
        # last resort: try to press the button if we know where it is
    log('==== end', VERSION, 'complete', rb.complete, 'ended', rb.ended, 'steps', rb.steps,
        'time %.0f' % rb.check_time())
