"""ButtonUnmaskSwap controller (RoboMME-Plus, plus_* tools).

Plan: identify the cubes before the containers drop, track every container on its
top-face points (front + wrist depth), wait at a high vantage pose until the shuffle
stops, press both buttons once, then pick up the containers hiding the instructed cubes
in order (put each back except the last, which is held up)."""
import math
import os
import re
import time
import traceback

import numpy as np

import geom
import scene
import track
from robo import Robot, Logger, INIT_POS, wrap

VANTAGE = np.array([-0.0605, 0.0, 0.5211])
PRESS_HOVER_Z = 0.15
PRESS_Z = 0.009
HOVER_Z = 0.20
GRASP_Z = 0.062
PLACE_Z = 0.070
LIFT_Z = 0.20
XY_BIAS = np.array([0.003, 0.001])
WATCH_MIN_T = 40
WATCH_MAX_T = 330
STILL_STEPS = 30
MOVE_THRESH = 0.0015
WALL_LIMIT = 4150.0
DEFAULT_BUTTONS = [np.array([-0.185, 0.068]), np.array([-0.172, -0.105])]
OPEN, CLOSE = -1.0, 1.0


class Abort(Exception):
    pass


class Controller:
    def __init__(self, ctx):
        self.log = Logger()
        self.r = Robot(ctx, self.log)
        self.T = track.ContainerTracker(log=self.log)
        self.xymask = track.XYMask()
        self.static_px = None
        self.finger_mask = track.wrist_finger_mask()
        self.t_start = time.time()
        self.grip = OPEN
        self.held = None
        self.targets = []
        self.continuous = False
        self.last_log_t = -100
        self.press_done = 0
        self.gsign = 1.0
        self.sign_checked = False

    # ----------------------------------------------------------- perception
    def clouds(self, ob):
        cf = cw = None
        if ob.front is not None:
            if ob.front_depth is not None:
                cf = geom.cloud_from_depth(ob.front_depth, geom.FRONT_E, ob.front_K if ob.front_K is not None else geom.K_DEFAULT)
            else:
                cf = geom.cloud_from_plane(0.074, geom.FRONT_E)
        if ob.wrist is not None:
            E = self.r.wrist_extrinsic(ob)
            K = ob.wrist_K if ob.wrist_K is not None else geom.K_DEFAULT
            if ob.wrist_depth is not None:
                cw = geom.cloud_from_depth(ob.wrist_depth, E, K)
            else:
                cw = geom.cloud_from_plane(0.074, E, K)
        return cf, cw

    def points(self, ob):
        cf, cw = self.clouds(ob)
        pos = self.r.pos
        P = []
        if cf is not None:
            arm = pos if pos[2] < 0.13 else None
            Pf = track.top_points(cf, ob.front, self.static_px, arm, arm_r=0.11)
            if ob.front_depth is None:
                Pf = Pf + np.array([-0.008, 0.0])
            P.append(Pf)
        if cw is not None:
            P.append(track.top_points(cw, ob.wrist, self.finger_mask))
        P = np.concatenate(P) if P else np.zeros((0, 2))
        if len(P):
            P = P[~self.xymask.contains(P)]
            if self.held is not None:
                P = P[np.hypot(P[:, 0] - pos[0], P[:, 1] - pos[1]) > 0.05]
        return P

    def wrist_points(self, ob):
        _, cw = self.clouds(ob)
        if cw is None:
            return np.zeros((0, 2))
        P = track.top_points(cw, ob.wrist, self.finger_mask)
        if len(P):
            P = P[~self.xymask.contains(P)]
        return P

    # ----------------------------------------------------------- stepping
    def wall(self):
        return time.time() - self.t_start

    def tick(self, row):
        if self.r.ended:
            raise Abort('episode ended')
        if self.wall() > WALL_LIMIT:
            raise Abort('wall limit')
        row = list(row)
        row[6] = row[6] * self.gsign
        ob = self.r.step_row(row)
        try:
            P = self.points(ob)
            hold_xy = self.r.pos[:2] if self.held is not None else None
            self.T.update(self.r.t, P, hold_xy=hold_xy)
        except Exception as e:
            self.log('tracking error', repr(e))
        if self.r.t - self.last_log_t >= 25:
            self.last_log_t = self.r.t
            dt = np.mean(self.r.call_time[-25:]) if self.r.call_time else 0
            self.log(f't={self.r.t} wall={self.wall():.0f}s call={dt:.2f}s pos={np.round(self.r.pos, 3).tolist()} '
                     f'yaw={math.degrees(self.r.yaw()):.0f} fing={np.round(self.r.fingers, 3).tolist()} '
                     f'targets={[str(self.T.by_label(c)) for c in self.targets]}')
        if self.r.ended:
            self.log(f'episode ended at t={self.r.t} success={self.r.success}')
            raise Abort('episode ended')
        return ob

    def move(self, target, yaw=None, grip=None, vmax=0.015, tol=0.004, max_steps=80, follow=None, ytol=0.05):
        """Closed-loop move; follow() may return an updated target each step."""
        grip = self.grip if grip is None else grip
        self.grip = grip
        target = np.asarray(follow() if follow is not None else target, float)
        stall = 0
        for k in range(max_steps):
            if follow is not None:
                target = np.asarray(follow(), float)
            err = np.linalg.norm(target - self.r.pos)
            yerr = abs(wrap(yaw - self.r.yaw())) if yaw is not None else 0.0
            if err < tol and yerr < ytol:
                return True
            p0 = self.r.pos.copy()
            self.tick(self.r.row_toward(target, yaw, grip, vmax=vmax))
            if np.linalg.norm(self.r.pos - p0) < 0.0005 and yerr < ytol:
                stall += 1
                if stall >= 6 and err < 0.03:
                    self.log(f'move stalled at {np.round(self.r.pos, 3).tolist()} target {np.round(target, 3).tolist()}')
                    return False
            else:
                stall = 0
        self.log(f'move timeout at {np.round(self.r.pos, 3).tolist()} target {np.round(target, 3).tolist()}')
        return False

    def hold(self, n, grip=None, yaw=None):
        grip = self.grip if grip is None else grip
        self.grip = grip
        p = self.r.pos.copy()
        for _ in range(n):
            self.tick(self.r.row_toward(p, yaw, grip, vmax=0.01))

    # ----------------------------------------------------------- phases
    def init_scene(self):
        r = self.r
        ob = r.observe(first=True)
        self.log('instruction:', r.instruction)
        self.log('limits:', r.limits)
        self.log(f'pos={np.round(r.pos, 4).tolist()} yaw={math.degrees(r.yaw()):.1f} fingers={r.fingers} '
                 f'front={None if ob.front is None else ob.front.shape} wrist={None if ob.wrist is None else ob.wrist.shape} '
                 f'fdepth={ob.front_depth is not None} wdepth={ob.wrist_depth is not None} wristE={ob.wrist_E is not None}')
        self.verify_depth(ob)
        r.save('init')
        ins = r.instruction or ''
        self.targets = [c.lower() for c in re.findall(r'hiding the (\w+) cube', ins)]
        self.targets = [scene.COLOUR_ALIASES.get(c, c) for c in self.targets]
        self.log('targets:', self.targets)
        cf, cw = self.clouds(ob)
        btns = []
        if cf is not None and ob.front_depth is not None:
            z = cf[..., 2]
            pil = (z > 0.1) & (z < 0.45) & (cf[..., 0] > -0.3) & (cf[..., 0] < 0.3) & (np.abs(cf[..., 1]) < 0.4)
            self.static_px = pil
            if pil.sum() > 30:
                self.xymask.add_points(cf[pil][:, :2], 0.02)
                self.log(f'pillar/static occluder: {int(pil.sum())} px, xy mean {np.round(cf[pil][:, :2].mean(0), 3).tolist()}')
            btns = scene.detect_buttons(cf, ob.front)
        if len(btns) < 2 and cw is not None and ob.wrist_depth is not None:
            btns = scene.detect_buttons(cw, ob.wrist)
            self.log('buttons from wrist view')
        bxy = [b['xy'] for b in btns]
        if len(bxy) < 2:
            self.log('WARNING buttons not found; defaults')
            bxy = [b.copy() for b in DEFAULT_BUTTONS]
        bxy.sort(key=lambda p: -p[1])
        self.buttons = bxy
        self.log('buttons:', [np.round(b, 3).tolist() for b in bxy])
        cubes = []
        if cw is not None and ob.wrist_depth is not None:
            cubes = [c for c in scene.detect_cubes(cw, ob.wrist, bxy) if c['n'] >= 10]
        if cf is not None and ob.front_depth is not None:
            for c in scene.detect_cubes(cf, ob.front, bxy):
                if c['n'] < 10:
                    continue
                if all(np.hypot(*(c['xy'] - d['xy'])) > 0.03 for d in cubes):
                    cubes.append(c)
        cubes = [c for c in cubes if not self.xymask.contains(np.array([c['xy']]))[0] and c['colour'] != 'gray']
        if not cubes or not any(c['colour'] in self.targets for c in cubes):
            self.log('no target cubes visible in the first observation; trying saved frames')
            cubes = self.cubes_from_disk() or cubes or self.cubes_from_rgb(ob)
        self.log('cubes:', [(c['colour'], np.round(c['xy'], 3).tolist(), c['n']) for c in cubes])
        for c in cubes:
            self.T.add(c['xy'], c['colour'])
        # duplicate labels for a target colour: keep the largest blob's label
        for col in set(self.targets):
            same = [tr for tr in self.T.tracks if tr.label == col]
            if len(same) > 1:
                self.log(f'WARNING {len(same)} cubes classified {col}')
        missing = [c for c in self.targets if self.T.by_label(c) is None]
        if missing:
            self.log('WARNING target cubes not found at start:', missing)
        P = self.points(ob)
        self.T.update(r.t, P)

    def cubes_from_disk(self):
        try:
            import glob
            from PIL import Image
            files = glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames/**/*.png', recursive=True)
            files = [f for f in files if 'front' in os.path.basename(f).lower() and 'depth' not in os.path.basename(f).lower()]
            files.sort(key=lambda f: (os.path.getmtime(f), f))
            self.log(f'saved front frames: {len(files)}', files[:3])
            for fn in sorted(files)[:5]:
                im = np.asarray(Image.open(fn).convert('RGB'))
                if im.shape[:2] != (256, 256):
                    continue
                o = type('O', (), {})()
                o.front = im
                cubes = self.cubes_from_rgb(o)
                if any(c['colour'] in self.targets for c in cubes):
                    self.log('cubes from saved frame', fn)
                    return cubes
        except Exception as e:
            self.log('cubes_from_disk failed', repr(e))
        return []

    def cubes_from_rgb(self, ob):
        """Depth-free fallback: saturated blobs in the front image on plane z=0.03."""
        out = []
        if ob.front is None:
            return out
        im = ob.front.astype(np.float32)
        mx = im.max(-1)
        s = (mx - im.min(-1)) / np.maximum(mx, 1)
        m = ((s > 0.85) & (mx > 90)) | ((mx < 70) & (s < 0.3))
        m[:30] = False
        lab, n = scene.label_components(m)
        cl = geom.cloud_from_plane(0.03, geom.FRONT_E)
        for i in range(1, n + 1):
            sel = lab == i
            if sel.sum() < 10:
                continue
            c = ob.front[sel].mean(0)
            out.append(dict(colour=scene.colour_name(c), xy=cl[sel][:, :2].mean(0), n=int(sel.sum()), rgb=c))
        self.log('cubes from rgb fallback')
        return out

    def verify_depth(self, ob):
        """Cross-check our depth back-projection against plus_pixel_to_position on a few pixels."""
        try:
            sid = getattr(self.r, 'obs_step_id', None)
            sel = [{'camera': 'front', 'u': 128, 'v': 230}, {'camera': 'front', 'u': 60, 'v': 200},
                   {'camera': 'wrist', 'u': 128, 'v': 100}, {'camera': 'wrist', 'u': 200, 'v': 60}]
            args = {'selections': sel}
            args['observation_step_id'] = sid if sid is not None else 0
            res = self.r.call('plus_pixel_to_position', **args)
            txt = next((b.get('text', '') for b in res.get('content', []) if b.get('type') == 'text'), '')
            self.log('pixel_to_position:', txt[:1500])
            cf, cw = self.clouds(ob)
            mine = []
            for s in sel:
                c = cf if s['camera'] == 'front' else cw
                if c is not None:
                    mine.append(np.round(c[s['v'], s['u']], 3).tolist())
            self.log('my back-projection:', mine)
        except Exception as e:
            self.log('pixel_to_position check failed', repr(e))

    def still_update(self, still):
        """Count consecutive well-observed frames without container motion."""
        if not self.T.motion or not self.T.started:
            return 0
        t, m, nfull, nact = self.T.motion[-1]
        if m >= MOVE_THRESH:
            return 0
        if nfull >= max(2, int(0.7 * nact)):
            return still + 1
        return still

    def watch(self):
        """Hold at the vantage pose and track until the shuffle stops (or a time cap)."""
        still = 0
        while True:
            self.tick(self.r.row_toward(VANTAGE, 0.0, OPEN, vmax=0.01))
            still = self.still_update(still)
            if self.r.t >= WATCH_MIN_T and self.T.started and still >= STILL_STEPS:
                self.log(f'shuffle stopped (still {still} steps) at t={self.r.t}')
                return True
            if self.r.t >= WATCH_MAX_T:
                self.log(f'shuffle still running at t={self.r.t}; pressing anyway')
                return False

    def press(self, bxy, name):
        self.log(f'press {name} at {np.round(bxy, 3).tolist()}')
        self.move([bxy[0], bxy[1], PRESS_HOVER_Z], 0.0, CLOSE, vmax=0.03, tol=0.004, max_steps=80)
        self.move([bxy[0], bxy[1], PRESS_HOVER_Z], 0.0, CLOSE, vmax=0.006, tol=0.002, max_steps=10)
        self.check_grip_sign()
        zmin = self.r.pos[2]
        # fast descent to just above the button, then push toward an absolute target well
        # below the cap (as the demonstrations do) until the cap stops the fingers
        self.move([bxy[0], bxy[1], 0.06], 0.0, CLOSE, vmax=0.012, tol=0.004, max_steps=20)
        stall = 0
        for k in range(14):
            z0 = self.r.pos[2]
            self.tick(self.r.row_toward([bxy[0], bxy[1], PRESS_Z], 0.0, CLOSE, vmax=0.03))
            zmin = min(zmin, self.r.pos[2])
            stall = stall + 1 if z0 - self.r.pos[2] < 0.0015 else 0
            if k >= 3 and (self.r.pos[2] < 0.027 or stall >= 3):
                break
        self.log(f'press {name}: zmin={zmin:.3f} at t={self.r.t}')
        self.r.save(f'press_{name}')
        self.hold(2, CLOSE, 0.0)
        self.move([bxy[0], bxy[1], PRESS_HOVER_Z], 0.0, CLOSE, vmax=0.015, tol=0.01, max_steps=40)
        self.press_done += 1

    def check_grip_sign(self):
        """The gripper was commanded closed for the whole approach: the fingers must have closed."""
        if self.sign_checked or not self.r.state_ok:
            return
        w = self.r.finger_width()
        if w is None:
            return
        if w > 0.035:
            self.hold(6, CLOSE, 0.0)
            w = self.r.finger_width()
        if w > 0.035:
            self.log(f'gripper did not close (fingers {w:.3f}); flipping gripper sign')
            self.gsign = -self.gsign
            self.hold(10, CLOSE, 0.0)
            w2 = self.r.finger_width()
            self.log(f'after flip fingers {w2:.3f}')
            if w2 > 0.035:
                self.log('flip did not help; restoring documented sign')
                self.gsign = -self.gsign
        else:
            self.log(f'gripper sign ok (fingers {w:.3f})')
        self.sign_checked = True

    def wait_still(self, max_steps):
        still = 0
        for k in range(max_steps):
            self.tick(self.r.row_toward(self.r.pos.copy(), None, self.grip, vmax=0.01))
            still = self.still_update(still)
            if still >= STILL_STEPS:
                return True
        return False

    def target_xy(self, tr):
        return tr.pos + XY_BIAS

    def container_yaw(self, tr):
        P = self.wrist_points(self.r.obs)
        if len(P):
            Q = P[np.hypot(P[:, 0] - tr.pos[0], P[:, 1] - tr.pos[1]) < 0.028]
            if len(Q) >= 20:
                a, c, ext = track.rect_fit(Q)
                if min(ext) > 0.03 and max(ext) < 0.055:
                    return a, c, ext
        return None

    def revealed_colour(self, xy):
        ob = self.r.obs
        if ob.front is None:
            return None
        try:
            uv, _ = geom.project([xy[0], xy[1], 0.035], geom.FRONT_E)
            u, v = int(round(uv[0])), int(round(uv[1]))
            patch = ob.front[max(0, v - 4):v + 5, max(0, u - 4):u + 5].reshape(-1, 3).astype(int)
            sat = patch.max(1) - patch.min(1)
            good = patch[(sat > 80) | (patch.max(1) < 70)]
            if len(good) < 6:
                return 'none'
            return scene.colour_name(good.mean(0))
        except Exception:
            return None

    def pick(self, col, last):
        tr = self.T.by_label(col)
        if tr is None:
            self.log(f'no track for {col}; skipping')
            return False
        self.log(f'pick {col}: {tr} last={last}')
        for attempt in range(3):
            # hover above the container, following it
            ok = self.move(None, None, OPEN, vmax=0.03, tol=0.006, max_steps=90,
                           follow=lambda: [*self.target_xy(tr), HOVER_Z])
            # settle and estimate yaw from the wrist view
            yaw_t = self.r.yaw()
            est = None
            for k in range(6):
                self.tick(self.r.row_toward([*self.target_xy(tr), HOVER_Z], yaw_t, OPEN, vmax=0.01))
                est = self.container_yaw(tr) or est
            if est is not None:
                a = est[0]
                cur = self.r.yaw()
                k = round((cur - a) / (math.pi / 2))
                yaw_t = a + k * math.pi / 2
                if abs(wrap(yaw_t - cur)) > math.pi / 4 + 0.05:
                    yaw_t = cur + wrap(yaw_t - cur)
                self.log(f'container yaw {math.degrees(a):.1f} ext={np.round(est[2], 3).tolist()} -> gripper yaw {math.degrees(yaw_t):.1f}')
            else:
                self.log('container yaw not measured; keeping current yaw')
            self.move(None, yaw_t, OPEN, vmax=0.01, tol=0.004, ytol=0.04, max_steps=40,
                      follow=lambda: [*self.target_xy(tr), HOVER_Z])
            # descend, following in xy until close
            gz = GRASP_Z - 0.003 * attempt
            frozen = [None]

            def follow_down():
                if self.r.pos[2] > 0.085 or frozen[0] is None:
                    frozen[0] = self.target_xy(tr).copy()
                return [frozen[0][0], frozen[0][1], gz]
            self.move(None, yaw_t, OPEN, vmax=0.012, tol=0.003, max_steps=60, follow=follow_down)
            self.r.save(f'grasp_{col}')
            self.hold(8, CLOSE, yaw_t)
            w = self.r.finger_width()
            self.log(f'closed on {col}: fingers={np.round(self.r.fingers, 4).tolist()} pos={np.round(self.r.pos, 3).tolist()}')
            if w is not None and w < 0.006:
                self.log('grasp missed (fingers closed); retry')
                self.hold(5, OPEN, yaw_t)
                self.move([self.r.pos[0], self.r.pos[1], 0.14], yaw_t, OPEN, vmax=0.015, tol=0.01, max_steps=30)
                continue
            self.held = tr
            tr.held = True
            self.move([self.r.pos[0], self.r.pos[1], LIFT_Z], yaw_t, CLOSE, vmax=0.012, tol=0.006, max_steps=50)
            w = self.r.finger_width()
            seen = self.revealed_colour(tr.pos)
            self.log(f'lifted {col}: fingers={np.round(self.r.fingers, 4).tolist()} revealed={seen} pos={np.round(self.r.pos, 3).tolist()}')
            self.r.save(f'lift_{col}')
            if w is not None and w < 0.006:
                self.log('container dropped during lift; retry')
                tr.held = False
                self.held = None
                self.grip = OPEN
                continue
            if last:
                for k in range(40):
                    self.tick(self.r.row_toward([self.r.pos[0], self.r.pos[1], LIFT_Z], yaw_t, CLOSE, vmax=0.005))
                return True
            # put it back where it was lifted
            xy = self.r.pos[:2].copy()
            self.move([xy[0], xy[1], PLACE_Z], yaw_t, CLOSE, vmax=0.012, tol=0.003, max_steps=50)
            self.hold(6, OPEN, yaw_t)
            tr.held = False
            self.held = None
            tr.pos = xy.copy()
            tr.vel[:] = 0
            tr.miss = 0
            self.move([xy[0], xy[1], HOVER_Z], yaw_t, OPEN, vmax=0.015, tol=0.01, max_steps=40)
            return True
        return False

    def run(self):
        self.init_scene()
        stopped = self.watch()
        for i, b in enumerate(self.buttons):
            self.press(b, f'b{i + 1}')
        self.move([-0.08, 0.0, 0.40], 0.0, OPEN, vmax=0.03, tol=0.02, max_steps=25)
        st = self.wait_still(120 if not stopped else 60)
        self.continuous = not st
        self.log(f'after presses: still={st} continuous={self.continuous} t={self.r.t}')
        self.log('tracks:', self.T.tracks)
        for i, col in enumerate(self.targets):
            last = (i == len(self.targets) - 1)
            ok = self.pick(col, last)
            self.log(f'pick {col} -> {ok}')
        self.log(f'done at t={self.r.t}, ended={self.r.ended} success={self.r.success}')


def main(ctx):
    c = Controller(ctx)
    try:
        c.run()
    except Abort as e:
        c.log('stop:', e)
    except Exception as e:
        c.log('FATAL', repr(e), traceback.format_exc())
        # keep the episode alive harmlessly: hold the current pose a few steps
        try:
            for _ in range(5):
                if c.r.ended:
                    break
                c.r.step_row(c.r.row_toward(c.r.pos.copy(), None, c.grip, vmax=0.0))
        except Exception:
            pass
    c.log(f'final t={c.r.t} calls={c.r.n_calls} wall={c.wall():.0f}s success_flag={c.r.success}')
