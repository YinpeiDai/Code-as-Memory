"""swap_blocks controller: swap the two red blocks via the empty mat, then press the button.

Strategy copied from 50 expert demonstrations (see /workspace/memory/PROGRESS.md):
cycle of moves R->C (right arm), L->R (right arm), C->L (left arm) starting with the move
whose destination is empty; then the left arm presses the button.
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom  # noqa: E402
import perception as P  # noqa: E402
import rio  # noqa: E402

POS_SCALE = 0.05
ROT_SCALE = 0.5
MATS = {'L': np.array([-0.139, -0.152]), 'C': np.array([-0.001, -0.151]), 'R': np.array([0.140, -0.152])}
CYCLE = [('R', 'C'), ('L', 'R'), ('C', 'L')]
EE_OFF = 0.1255           # EE origin -> block top centre along approach axis
PLACE_LIFT = 0.02         # release height above the grasp height
PRE_Z = 0.065             # pregrasp height above grasp
CARRY_Z = 0.10            # carry height above grasp height
FAR_TILT = -0.1028        # rotation about EE y when reaching to the far side mat
BUTTON_XY = np.array([-0.001, -0.279])
BUTTON_Z_PRE = 0.964
BUTTON_Z_PRESS = 0.9257
DEMO_HOME = {'left': (np.array([-0.298, -0.314, 0.942]), geom.quat_wxyz_to_mat([0.7, 0.0, 0.0, 0.714])),
             'right': (np.array([0.306, -0.313, 0.941]), geom.quat_wxyz_to_mat([0.704, 0.0, 0.0, 0.711]))}
OUT_DIR = '/workspace/output'


class EpisodeEnded(Exception):
    pass


class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, 'swap_log.txt'), 'a')
        except Exception:
            self.f = None

    def __call__(self, msg):
        line = f'[{time.time() - self.t0:7.1f}s] {msg}'
        print(line, flush=True)
        if self.f:
            try:
                self.f.write(line + '\n')
                self.f.flush()
            except Exception:
                pass


def _trunc(obj, n=1500):
    try:
        s = json.dumps(obj, default=str)
    except Exception:
        s = str(obj)
    return s[:n]


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.parser = rio.StateParser(log)
        self.state = None
        self.step_id = None
        self.images = []
        self.meta = {}
        self.grip_cmd = {'left': -1.0, 'right': -1.0}
        self.steps_used = 0
        self.step_limit = None
        self.ended = False
        self.success_flag = None
        self.pos_off = {'left': np.zeros(3), 'right': np.zeros(3)}
        self.rot_off = {'left': np.eye(3), 'right': np.eye(3)}
        self.home = {}

    # ---------------------------------------------------------------- I/O
    def _absorb(self, reply, source):
        meta = rio.meta_of(reply)
        self.meta = meta
        ims = rio.images_of(reply)
        if ims:
            self.images = ims
        sid = rio.find_key(meta, ['step_id', 'observation_step_id', 'obs_step_id'])
        if sid is None:
            sid = rio.find_key(meta, ['step'])
        if isinstance(sid, (int, float)) and not isinstance(sid, bool):
            self.step_id = int(sid)
        st = self.parser.parse(meta)
        if st is not None:
            self.state = {a: (np.asarray(p, float), geom.rotvec_to_mat(r), g) for a, (p, r, g) in st.items()}
        ended = rio.find_bool(meta, ['episode_ended'])
        if ended is None:
            ended = rio.find_bool(meta, ['episode_done', 'terminated'])
        tc = rio.find_bool(meta, ['task_complete', 'task_success'])
        if tc is not None:
            self.success_flag = tc
        if ended:
            self.ended = True
        return st is not None

    def call_ro(self, tool, **kw):
        """Read-only tool call with retries (no physics, safe to repeat)."""
        err = None
        for i in range(3):
            try:
                return self.ctx.call(tool, **kw)
            except Exception as e:
                err = e
                self.log(f'{tool} failed (try {i + 1}): {e}')
                if 'ended' in str(e).lower():
                    break
                time.sleep(1.0)
        raise err

    def observe(self):
        reply = self.call_ro('rmbench_observe')
        ok = self._absorb(reply, 'observe')
        if not ok:
            self.log('WARN: no state parsed from observe: ' + _trunc(self.meta, 3000))
        return reply

    def status(self):
        try:
            reply = self.ctx.call('rmbench_status')
            meta = rio.meta_of(reply)
            self.log('rmbench_status: ' + _trunc(meta, 4000))
            for names in (['remaining_steps', 'steps_remaining', 'remaining_native_steps', 'native_steps_remaining'],):
                v = rio.find_key(meta, names)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.step_limit = self.steps_used + int(v)
            if self.step_limit is None:
                v = rio.find_key(meta, ['step_limit', 'max_steps', 'max_episode_steps', 'episode_steps'])
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.step_limit = int(v)
            if rio.find_bool(meta, ['episode_ended']):
                self.ended = True
            return meta
        except Exception as e:
            self.log(f'rmbench_status failed: {e}')
            return {}

    def _dead_reckon(self, rows):
        if not getattr(self, '_dr_warned', False):
            self.log('WARN: dead-reckoning state from commanded deltas')
            self._dr_warned = True
        for row in rows:
            for k, arm in enumerate(('left', 'right')):
                p, R, g = self.state[arm]
                a = np.asarray(row[7 * k:7 * k + 7], float)
                self.state[arm] = (p + a[:3] * POS_SCALE, geom.rotvec_to_mat(a[3:6] * ROT_SCALE) @ R,
                                   0.0 if a[6] > 0 else 1.0)

    def remaining(self):
        if self.step_limit is None:
            return 10 ** 6
        return self.step_limit - self.steps_used

    def send(self, rows):
        if self.ended:
            raise EpisodeEnded()
        for i in range(0, len(rows), 20):
            chunk = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows[i:i + 20]]
            reply = self.ctx.call('rmbench_step', actions=chunk)
            self.steps_used += len(chunk)
            ok = self._absorb(reply, 'step')
            if not ok:
                self.observe()
                if self.parser.layout is None:
                    self._dead_reckon(chunk)
            if self.ended:
                self.log(f'episode ended after {self.steps_used} steps (task_complete={self.success_flag})')
                raise EpisodeEnded()

    # ---------------------------------------------------------- kinematics
    def calibrate_home(self):
        for arm in ('left', 'right'):
            p, R, g = self.state[arm]
            self.home[arm] = (p.copy(), R.copy())
            dp, dR = DEMO_HOME[arm]
            off = p - dp
            if np.linalg.norm(off) > 0.01:
                self.pos_off[arm] = off
            ang = np.linalg.norm(geom.mat_to_rotvec(dR.T @ R))
            if ang > 0.15:
                self.rot_off[arm] = dR.T @ R
            self.log(f'{arm} home pos={np.round(p, 4).tolist()} rotvec={np.round(geom.mat_to_rotvec(R), 3).tolist()} '
                     f'grip={g:.3f} pos_off={np.round(off, 4).tolist()} rot_off_ang={ang:.3f}')

    def to_live(self, arm, pos, R):
        return pos + self.pos_off[arm], R @ self.rot_off[arm]

    def row(self, arm, dp, dr):
        l = [0.0] * 6 + [self.grip_cmd['left']]
        r = [0.0] * 6 + [self.grip_cmd['right']]
        tgt = l if arm == 'left' else r
        for i in range(3):
            tgt[i] = dp[i] / POS_SCALE
            tgt[3 + i] = dr[i] / ROT_SCALE
        return l + r

    def hold(self, n):
        self.send([self.row('left', np.zeros(3), np.zeros(3)) for _ in range(n)])

    def move(self, arm, pos, R, vmax=0.02, wmax=0.12, tol=0.004, rtol=0.035, max_iter=40, chunk=6,
             live=False, label=''):
        if not live:
            pos, R = self.to_live(arm, np.asarray(pos, float), R)
        best = 1e9
        stall = 0
        for it in range(max_iter):
            p, Rc, _ = self.state[arm]
            e = pos - p
            er = geom.rot_error(R, Rc)
            d = float(np.linalg.norm(e))
            a = float(np.linalg.norm(er))
            if d < tol and a < rtol:
                return True
            n_need = max(int(math.ceil(d / vmax)), int(math.ceil(a / wmax)), 1)
            n = min(n_need, chunk)
            dp = e / n_need
            dr = er / n_need
            self.send([self.row(arm, dp, dr) for _ in range(n)])
            prog = d + 0.1 * a
            if prog < best - 0.002:
                best = prog
                stall = 0
            else:
                stall += 1
                if stall >= 5:
                    break
        p, Rc, _ = self.state[arm]
        d = float(np.linalg.norm(pos - p))
        a = float(np.linalg.norm(geom.rot_error(R, Rc)))
        self.log(f'move {label} {arm}: not converged d={d:.4f} a={a:.3f}')
        return d < 0.015 and a < 0.1

    def set_grip(self, arm, close, n=14):
        self.grip_cmd[arm] = 1.0 if close else -1.0
        self.hold(n)

    def go_home(self, arm):
        hp, hR = self.home[arm]
        p, Rc, _ = self.state[arm]
        if p[2] < hp[2] + 0.03:
            up = p.copy()
            up[2] = max(p[2], hp[2] + 0.04)
            self.move(arm, up, Rc, live=True, tol=0.01, rtol=0.2, label='home-lift')
        return self.move(arm, hp, hR, live=True, vmax=0.025, tol=0.01, rtol=0.06, label='home')


# ------------------------------------------------------------------ perception
class Perceiver:
    def __init__(self, robot, log):
        self.robot = robot
        self.log = log
        self.head_index = None
        self.variant = None
        self.use_depth = True

    def head_rgb(self):
        ims = self.robot.images
        meta = self.robot.meta
        decoded = []
        for i, b in enumerate(ims):
            try:
                img = P.decode_image(b['data'])
            except Exception as e:
                self.log(f'decode image {i} failed: {e}')
                img = None
            decoded.append(img)
        if self.head_index is None:
            # Prefer camera order from metadata.
            cams = rio.find_key(meta, ['cameras', 'camera_names', 'images'])
            idx = None
            if isinstance(cams, list):
                names = [c if isinstance(c, str) else (c.get('camera') or c.get('name') or '') if isinstance(c, dict) else ''
                         for c in cams]
                rgb_names = [n for n in names]
                for j, n in enumerate(rgb_names):
                    if 'head' in str(n).lower():
                        idx = j
                        break
            # Validate: head view has blobs near mats when plane-projected.
            cand = [j for j, im in enumerate(decoded) if im is not None and im.ndim == 3 and im.shape[2] == 3]
            order = ([idx] if idx in cand else []) + [j for j in cand if j != idx]
            for j in order:
                if self._looks_like_head(decoded[j]):
                    self.head_index = j
                    break
            if self.head_index is None and order:
                self.head_index = order[0]
            self.log(f'images={len(ims)} rgb_candidates={cand} meta_idx={idx} head_index={self.head_index} '
                     f'shapes={[None if d is None else d.shape for d in decoded]}')
        if self.head_index is None or self.head_index >= len(decoded) or decoded[self.head_index] is None:
            return None
        img = decoded[self.head_index]
        if self.variant is None:
            scores = {v: self._head_score(P.apply_variant(img, v)) for v in P.VARIANTS}
            self.variant = max(P.VARIANTS, key=lambda v: (scores[v], v == 'id'))
            if scores['id'] >= scores[self.variant]:
                self.variant = 'id'
            self.log(f'image variant scores={scores} chosen={self.variant}')
        return P.apply_variant(img, self.variant)

    def _head_score(self, rgb):
        if rgb.shape[0] != 240 or rgb.shape[1] != 320:
            return 0
        bl = P.blobs(P.red_mask(rgb))
        good = 0
        for us, vs in bl[:4]:
            c = P.plane_project(us, vs).mean(0)
            if mat_of(c, 0.05) is not None and len(us) >= 40:
                good += 1
        return min(good, 2)

    def _looks_like_head(self, rgb):
        return max(self._head_score(P.apply_variant(rgb, v)) for v in P.VARIANTS) >= 1

    def _deproject(self, us, vs):
        sid = self.robot.step_id
        pts = []
        uv = [P.variant_to_raw(self.variant or 'id', u, v) for u, v in zip(us, vs)]
        sel_all = [{'camera': 'head', 'u': float(u), 'v': float(v)} for u, v in uv]
        for i in range(0, len(sel_all), 32):
            sel = sel_all[i:i + 32]
            args = {'selections': sel, 'depth_window_radius': 0}
            if sid is not None:
                args['observation_step_id'] = sid
            reply = self.robot.call_ro('rmbench_pixel_to_position', **args)
            got = parse_points(rio.meta_of(reply), len(sel))
            if got is None:
                if not getattr(self, '_warned', False):
                    self.log('pixel_to_position unparsed: ' + _trunc(rio.meta_of(reply), 2000))
                    self._warned = True
                return None
            pts.extend(got)
        return pts

    def blocks(self):
        rgb = self.head_rgb()
        if rgb is None:
            self.log('no head image')
            return []
        bl = P.blobs(P.red_mask(rgb), min_pix=15)
        out = []
        for us, vs in bl[:6]:
            pl = P.analyse_blob_plane(us, vs)
            c = pl['center']
            if not (-0.45 < c[0] < 0.45 and -0.40 < c[1] < 0.10):
                continue
            res = pl
            if self.use_depth and self.robot.step_id is not None:
                try:
                    step = max(1, len(us) // 96)
                    pts = self._deproject(us[::step], vs[::step])
                    dep = P.analyse_blob(pts) if pts is not None else None
                    if dep is not None and np.linalg.norm(dep['center'][:2] - c[:2]) < 0.03 \
                            and abs(dep['zmax'] - P.TOP_Z) < 0.05:
                        res = dep
                    elif dep is not None:
                        self.log(f'depth/plane disagree: depth={np.round(dep["center"], 3).tolist()} '
                                 f'plane={np.round(c, 3).tolist()}')
                    if pts is None:
                        self.use_depth = False
                except Exception as e:
                    self.log(f'pixel_to_position error: {e}; using plane projection')
                    self.use_depth = False
            res['npix'] = int(len(us))
            out.append(res)
        self.log('blocks: ' + '; '.join(f'c={np.round(b["center"], 3).tolist()} yaw={b["yaw"]:.1f} n={b["npix"]}'
                                       f'{" plane" if b.get("plane") else ""}' for b in out))
        return out


def parse_points(meta, n):
    """Extract n world points from a pixel_to_position reply."""
    def as_pt(x):
        if isinstance(x, list) and len(x) == 3 and all(isinstance(t, (int, float)) for t in x):
            return np.array(x, float)
        if isinstance(x, dict):
            for k in ('world', 'position', 'point', 'xyz', 'world_position', 'position_world', 'world_point', 'p'):
                if k in x:
                    v = as_pt(x[k])
                    if v is not None:
                        return v
            if all(k in x for k in ('x', 'y', 'z')):
                try:
                    return np.array([float(x['x']), float(x['y']), float(x['z'])])
                except Exception:
                    return None
            for k, v in x.items():
                if 'pix' in k.lower() or k.lower() in ('u', 'v', 'camera'):
                    continue
                pv = as_pt(v)
                if pv is not None:
                    return pv
        return None

    for path, v in rio.walk(meta):
        if isinstance(v, list) and len(v) == n and n > 0:
            if all(isinstance(t, (dict, list)) or t is None for t in v):
                pts = [as_pt(t) if t is not None else None for t in v]
                if sum(p is not None for p in pts) >= max(1, n // 3):
                    return pts
    if n == 1:
        for path, v in rio.walk(meta):
            p = as_pt(v)
            if p is not None:
                return [p]
    return None


# ------------------------------------------------------------------ task logic
def mat_of(xy, tol=0.055):
    best, bd = None, 1e9
    for k, c in MATS.items():
        d = float(np.linalg.norm(np.asarray(xy[:2]) - c))
        if d < bd:
            best, bd = k, d
    return best if bd < tol else None


def grasp_yaw(arm, block_yaw):
    lo = 105.0 if arm == 'left' else 167.0
    return lo + ((block_yaw - lo) % 90.0)


def grasp_rot(arm, x, yaw_deg):
    R = geom.down_grasp(yaw_deg)
    far = (arm == 'right' and x < -0.07) or (arm == 'left' and x > 0.07)
    if far:
        R = R @ geom.rot_y(FAR_TILT)
    return R


class Task:
    def __init__(self, robot, perc, log):
        self.r = robot
        self.p = perc
        self.log = log

    def look(self, tries=2):
        best = []
        for t in range(tries):
            self.r.observe()
            bl = self.p.blocks()
            on = [b for b in bl if b['npix'] >= 40]
            if len(on) >= 2 or t == tries - 1:
                return bl
            best = bl
        return best

    def pick_place(self, arm, block, dst):
        c = np.asarray(block['center'], float)
        yaw0 = grasp_yaw(arm, block['yaw'])
        mid = 150.0 if arm == 'left' else 212.0
        alts = sorted([yaw0, yaw0 + 90.0, yaw0 - 90.0], key=lambda y: abs(y - mid))
        self.r.grip_cmd[arm] = -1.0
        for ai, yaw in enumerate(alts[:2]):
            R = grasp_rot(arm, c[0], yaw)
            x_ax = R[:, 0]
            g = c - EE_OFF * x_ax                      # grasp EE position
            self.log(f'pick {arm}: block={np.round(c, 3).tolist()} yaw={block["yaw"]:.1f} -> a={yaw:.1f} '
                     f'grasp={np.round(g, 3).tolist()} dst={dst}')
            hi = g + np.array([0, 0, CARRY_Z])
            ok1 = self.r.move(arm, hi, R, vmax=0.025, tol=0.01, rtol=0.05, label='above-src')
            ok2 = self.r.move(arm, g + np.array([0, 0, PRE_Z]), R, vmax=0.02, tol=0.004, rtol=0.03,
                              label='pregrasp')
            if ok1 and ok2:
                break
            self.log(f'pregrasp not reached with a={yaw:.1f}')
        ok = self.r.move(arm, g, R, vmax=0.01, tol=0.003, rtol=0.03, label='grasp')
        self.r.set_grip(arm, True, n=18)
        self.r.move(arm, g + np.array([0, 0, CARRY_Z]), R, vmax=0.015, tol=0.008, rtol=0.05, label='lift')
        tgt = np.array([MATS[dst][0], MATS[dst][1], P.TOP_Z])
        pe = tgt - EE_OFF * x_ax + np.array([0, 0, PLACE_LIFT])
        self.r.move(arm, pe + np.array([0, 0, CARRY_Z - PLACE_LIFT]), R, vmax=0.02, tol=0.006, rtol=0.04,
                    label='above-dst')
        self.r.move(arm, pe, R, vmax=0.012, tol=0.004, rtol=0.03, label='place')
        self.r.set_grip(arm, False, n=12)
        p, Rc, _ = self.r.state[arm]
        self.r.move(arm, p + np.array([0, 0, 0.06]), Rc, live=True, vmax=0.015, tol=0.01, rtol=0.1, label='retreat')
        self.r.go_home(arm)
        return ok

    def run(self):
        self.r.observe()
        if self.r.state is None:
            self.log('WARN: cannot parse robot state; assuming demonstration home poses')
            self.r.state = {a: (DEMO_HOME[a][0].copy(), DEMO_HOME[a][1].copy(), 1.0) for a in ('left', 'right')}
        self.r.calibrate_home()
        blocks = self.look(3)
        occ = {}
        for b in blocks:
            m = mat_of(b['center'])
            if m and m not in occ and b['npix'] >= 30:
                occ[m] = b
        self.log(f'initial occupancy: {sorted(occ)}')
        if len(occ) != 2:
            # fall back: two largest blobs assigned to their nearest mats
            occ = {}
            for b in sorted(blocks, key=lambda b: -b['npix']):
                m = mat_of(b['center'], tol=0.09)
                if m and m not in occ:
                    occ[m] = b
                if len(occ) == 2:
                    break
            self.log(f'fallback occupancy: {sorted(occ)}')
        if len(occ) != 2:
            raise RuntimeError('could not determine block layout')
        empty = [m for m in MATS if m not in occ][0]
        k = [i for i, mv in enumerate(CYCLE) if mv[1] == empty][0]
        moves = CYCLE[k:] + CYCLE[:k]
        # logical identities: location of each block after the cycle
        self.log(f'empty={empty} plan={moves}')
        current = dict(occ)          # mat -> block observation
        for mi, (src, dst) in enumerate(moves):
            other_mats = [m for m in current if m != src]
            done = False
            for attempt in range(3):
                if self.r.remaining() < 120 + 0 * mi:
                    self.log('low step budget; skipping retries')
                    if attempt > 0:
                        break
                blk = current.get(src)
                if blk is None:
                    break
                arm = 'left' if dst == 'L' else 'right'
                self.pick_place(arm, blk, dst)
                bl = self.look(2)
                at_dst = [b for b in bl if mat_of(b['center'], 0.05) == dst]
                at_src = [b for b in bl if mat_of(b['center'], 0.05) == src]
                if at_dst and not at_src:
                    current.pop(src, None)
                    current[dst] = at_dst[0]
                    for om in other_mats:
                        ob = [b for b in bl if mat_of(b['center'], 0.05) == om]
                        if ob:
                            current[om] = ob[0]
                    done = True
                    self.log(f'move {src}->{dst} verified')
                    break
                if at_src and not at_dst:
                    self.log(f'move {src}->{dst}: block still at source; retry')
                    current[src] = at_src[0]
                    continue
                # stray block: anything not on the other block's mat
                stray = [b for b in bl if mat_of(b['center'], 0.05) not in other_mats + [dst]]
                if at_dst and at_src:
                    self.log(f'move {src}->{dst}: blocks at both src and dst?; continuing')
                    current.pop(src, None)
                    current[dst] = at_dst[0]
                    done = True
                    break
                if stray:
                    s = max(stray, key=lambda b: b['npix'])
                    self.log(f'move {src}->{dst}: stray block at {np.round(s["center"], 3).tolist()}; retry from there')
                    current[src] = s
                    continue
                self.log(f'move {src}->{dst}: block lost')
                break
            if not done:
                self.log(f'move {src}->{dst} not verified')
        self.press_button()

    def press_button(self):
        arm = 'left'
        R = geom.down_grasp(90.0)
        self.r.grip_cmd[arm] = 1.0
        self.r.move(arm, np.array([BUTTON_XY[0], BUTTON_XY[1], BUTTON_Z_PRE + 0.03]), R, vmax=0.025, tol=0.008,
                    rtol=0.05, label='above-button')
        self.r.move(arm, np.array([BUTTON_XY[0], BUTTON_XY[1], BUTTON_Z_PRE]), R, vmax=0.01, tol=0.003,
                    rtol=0.03, label='pre-press')
        self.r.hold(4)
        self.r.move(arm, np.array([BUTTON_XY[0], BUTTON_XY[1], BUTTON_Z_PRESS]), R, vmax=0.007, tol=0.003,
                    rtol=0.04, max_iter=20, label='press')
        self.r.hold(4)
        self.log(f'pressed; state z={self.r.state[arm][0][2]:.4f} steps={self.r.steps_used}')
        self.r.move(arm, np.array([BUTTON_XY[0], BUTTON_XY[1], BUTTON_Z_PRE]), R, vmax=0.01, tol=0.005,
                    rtol=0.05, max_iter=10, label='release')
        self.r.hold(2)


def main(ctx):
    log = Logger()
    robot = Robot(ctx, log)
    try:
        robot.status()
        task = Task(robot, Perceiver(robot, log), log)
        task.run()
        log(f'controller finished: steps={robot.steps_used} task_complete={robot.success_flag}')
    except EpisodeEnded:
        log(f'episode ended: steps={robot.steps_used} task_complete={robot.success_flag}')
    except Exception as e:
        log('controller error: ' + repr(e) + '\n' + traceback.format_exc())
        # Last resort: if the episode is still running, try to press the button.
        try:
            if not robot.ended and robot.state is not None and robot.home:
                Task(robot, Perceiver(robot, log), log).press_button()
        except Exception as e2:
            log('press fallback failed: ' + repr(e2))
