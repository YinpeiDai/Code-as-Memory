"""observe_and_pickup controller (offline-developed from 48 expert demonstrations).

Pipeline / transition table
---------------------------
  INIT      observe; parse head RGB + depth (or pixel_to_position fallback)  -> TARGET
  TARGET    shelf visible? segment shelf object, store features            -> ASIDE
            (not visible and no screen: wait <=10 steps and retry; else no target)
  ASIDE     move both arms up/outwards out of the head view (servo, <=20 steps) -> WAIT
  WAIT      zero-motion steps until the screen covers the shelf, capped by budget -> PERCEIVE
  PERCEIVE  segment table objects, match to shelf features, choose arm by x sign -> GRASP
  GRASP     pre-grasp above (rotate to top-down, jaw axis on major axis), descend,
            close, lift 0.12 m                                               -> VERIFY
  VERIFY    head depth at the target's old pixels: still on table? -> RETRY (<=2) else HOLD
  RETRY     open, raise, re-perceive, re-match, grasp lower by 8 mm          -> GRASP
  HOLD      keep gripper closed with zero motion until episode end / task_complete / caps

main() never raises: every phase is wrapped; on errors it re-observes and continues.
"""
import json
import os
import time
import traceback

import numpy as np

import obsparse as op
import perception as pc

VERSION = 'pickup-v1'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = '/workspace/output'

# ---- tunables (from demonstrations; no live tests were possible) ----
POS_SCALE = 0.05         # m per unit action (tool doc)
ROT_SCALE = 0.5          # rad per unit action (tool doc)
HOME = {  # demo ee poses at reset, identical in all 48 demos
    'left': (np.array([-0.2979, -0.3138, 0.9420]), np.array([0.70000, 0.0, 0.0, 0.71414])),
    'right': (np.array([0.3064, -0.3128, 0.9410]), np.array([0.70356, 0.0, 0.0, 0.71063])),
}
ASIDE_OFFSET = {'left': np.array([-0.12, -0.03, 0.08]), 'right': np.array([0.12, -0.03, 0.08])}
GRASP_DY = 0.008         # demos: grasp y - visible centroid y = +0.010 +- 0.012
PREGRASP_DZ = 0.10
LIFT_DZ = 0.12           # demos lift ~0.10
V_FAST = 0.03            # m per step
V_SLOW = 0.012
W_MAX = 0.15             # rad per step
CLOSE_STEPS = 20         # demo close took ~15 recorded frames
WAIT_CAP_UNKNOWN = 120   # steps to wait for the screen if the step budget is unknown
PICK_RESERVE = 260       # steps kept for picking when waiting for the screen
WALL_LIMIT = 4800.0      # s, own guard below the 5400 s episode limit
HOLD_MAX_STEPS = 400


def grasp_zrel(h):
    """ee z above the table for an object of height h (demos: 0.155..0.18)."""
    return float(np.clip(0.150 + 0.55 * h, 0.155, 0.178))


# ---------------- rotation helpers (numpy only) ----------------
def quat_wxyz_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(Rm):
    c = np.clip((np.trace(Rm) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # axis from the symmetric part
        M = (Rm + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        ax = M[:, i] / np.sqrt(max(M[i, i], 1e-12))
        return ax / np.linalg.norm(ax) * th
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])
    return w / (2 * np.sin(th)) * th


def grasp_rotation(psi):
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


# ---------------- logging ----------------
class Log:
    def __init__(self):
        self.t0 = time.time()
        self.fh = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.fh = open(os.path.join(OUT_DIR, 'pickup_log.txt'), 'a')
        except Exception:
            self.fh = None

    def __call__(self, *a):
        msg = '[%s %7.1fs] ' % (VERSION, time.time() - self.t0) + ' '.join(str(x) for x in a)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        if self.fh:
            try:
                self.fh.write(msg + '\n')
                self.fh.flush()
            except Exception:
                pass

    def elapsed(self):
        return time.time() - self.t0


LOG = None


def _thumb(a):
    from PIL import Image
    return np.asarray(Image.fromarray(a).resize((32, 24), Image.BILINEAR), float)


try:
    THUMBS = dict(np.load(os.path.join(HERE, 'thumbs.npz')))
except Exception:
    THUMBS = {}


class EpisodeOver(Exception):
    pass


# ---------------- robot interface ----------------
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None          # 14-D measured state (np) or None
        self.dead = None           # dead-reckoned 14-D state when no measurement
        self.ended = False
        self.complete = False
        self.remaining = None
        self.steps = 0
        self.last_meta = {}
        self.grip_cmd = {'left': -1.0, 'right': -1.0}
        self.state_ok = False
        self.frame_offset = {'left': np.zeros(3), 'right': np.zeros(3)}
        self.rot_offset = {'left': np.eye(3), 'right': np.eye(3)}
        self.swap = False

    # -- raw calls
    def call(self, tool, **kw):
        return self.ctx.call(tool, **kw)

    def status(self):
        try:
            r = self.call('rmbench_status')
            meta = op.text_json(r)
            LOG('rmbench_status:', json.dumps(meta)[:1500])
            self._flags(meta)
            return meta
        except Exception as e:
            LOG('status failed', repr(e)[:300])
            return {}

    def _flags(self, meta):
        ended, complete, remaining = op.episode_flags(meta)
        self.ended = self.ended or ended
        self.complete = self.complete or complete
        if remaining is not None:
            self.remaining = remaining

    def _ingest_state(self, meta):
        s = op.find_state14(meta)
        if s is not None:
            if self.swap:
                s = np.concatenate([s[7:], s[:7]])
            self.state = s
            self.dead = s.copy()
            return True
        return False

    def observe(self):
        try:
            r = self.call('rmbench_observe')
        except Exception as e:
            LOG('observe error', repr(e)[:300])
            time.sleep(1.0)
            r = self.call('rmbench_observe')
        meta = op.text_json(r)
        self.last_meta = meta
        self._flags(meta)
        self._ingest_state(meta)
        return Obs(r, meta)

    def step(self, rows):
        """rows: list of 14-vectors. Returns parsed meta of the reply."""
        if self.ended:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        if self.remaining is not None:
            rows = rows[:max(1, self.remaining)]
        try:
            r = self.call('rmbench_step', actions=rows)
        except Exception as e:
            LOG('step error', repr(e)[:300])
            self.status()
            if self.ended:
                raise EpisodeOver()
            time.sleep(1.0)
            r = self.call('rmbench_step', actions=rows)
        self.steps += len(rows)
        meta = op.text_json(r)
        self.last_meta = meta
        self._flags(meta)
        if self.remaining is not None and op.episode_flags(meta)[2] is None:
            self.remaining = max(0, self.remaining - len(rows))
        got = self._ingest_state(meta)
        if not got:
            # dead reckoning from the commands
            if self.dead is not None:
                for row in rows:
                    for k, a in enumerate(('left', 'right')):
                        b = 7 * k
                        self.dead[b:b + 3] += np.asarray(row[b:b + 3]) * POS_SCALE
                        Rc = rotvec_to_mat(self.dead[b + 3:b + 6])
                        self.dead[b + 3:b + 6] = mat_to_rotvec(rotvec_to_mat(np.asarray(row[b + 3:b + 6]) * ROT_SCALE) @ Rc)
            # try observing for a measured state
            try:
                r2 = self.call('rmbench_observe')
                m2 = op.text_json(r2)
                self._flags(m2)
                self._ingest_state(m2)
            except Exception:
                pass
        if self.ended:
            LOG('episode ended after step', self.steps, 'complete', self.complete)
        return meta

    # -- pose model
    def calibrate_frames(self):
        """Relate measured state to the demo ee frame at home."""
        if self.state is None:
            LOG('no measured state; dead reckoning from demo home pose')
            self.dead = np.zeros(14)
            for k, a in enumerate(('left', 'right')):
                p, q = HOME[a]
                self.dead[7 * k:7 * k + 3] = p
                self.dead[7 * k + 3:7 * k + 6] = mat_to_rotvec(quat_wxyz_to_mat(q))
                self.dead[7 * k + 6] = 1.0
            self.state_ok = False
            return
        s = self.state
        lp, rp = s[0:3], s[7:10]
        if lp[0] > rp[0] + 0.2:   # left arm should have smaller x
            LOG('state arms look swapped; swapping')
            self.swap = True
            self.state = np.concatenate([s[7:], s[:7]])
            s = self.state
        self.state_ok = True
        for k, a in enumerate(('left', 'right')):
            p0, q0 = HOME[a]
            pm = s[7 * k:7 * k + 3]
            Rm = rotvec_to_mat(s[7 * k + 3:7 * k + 6])
            R0 = quat_wxyz_to_mat(q0)
            off = pm - p0
            if np.linalg.norm(off) > 0.01:
                LOG('frame offset', a, np.round(off, 4).tolist())
            self.frame_offset[a] = off
            C = R0.T @ Rm
            ang = np.linalg.norm(mat_to_rotvec(C))
            if ang > 0.05:
                LOG('rotation offset', a, 'deg %.1f' % np.degrees(ang))
            self.rot_offset[a] = C

    def pose(self, arm):
        s = self.state if (self.state is not None and self.state_ok) else self.dead
        k = 0 if arm == 'left' else 1
        return s[7 * k:7 * k + 3].copy(), rotvec_to_mat(s[7 * k + 3:7 * k + 6]), float(s[7 * k + 6])

    def to_meas(self, arm, p_demo, R_demo):
        return p_demo + self.frame_offset[arm], R_demo @ self.rot_offset[arm]

    def row(self, arm=None, dp=None, dr=None, arm2=None, dp2=None, dr2=None):
        r = np.zeros(14)
        for k, a in enumerate(('left', 'right')):
            r[7 * k + 6] = self.grip_cmd[a]
        for a, p, w in ((arm, dp, dr), (arm2, dp2, dr2)):
            if a is None:
                continue
            k = 0 if a == 'left' else 1
            if p is not None:
                r[7 * k:7 * k + 3] = p / POS_SCALE
            if w is not None:
                r[7 * k + 3:7 * k + 6] = w / ROT_SCALE
        return r.tolist()

    def hold(self, n):
        n = max(1, int(n))
        while n > 0 and not self.ended:
            k = min(n, 20)
            self.step([self.row() for _ in range(k)])
            n -= k


def _limit(v, vmax):
    n = np.linalg.norm(v)
    if n > vmax:
        return v * (vmax / n)
    return v


def servo(robot, targets, vmax, wmax, max_steps, pos_tol=0.005, rot_tol=0.06, tag=''):
    """targets: {arm: (p_meas, R_meas)}. Closed loop on the measured pose."""
    hist = []
    best = None
    for it in range(max_steps):
        errs = {}
        rowargs = {}
        for arm, (pt, Rt) in targets.items():
            p, Rc, _ = robot.pose(arm)
            ep = pt - p
            er = mat_to_rotvec(Rt @ Rc.T)
            errs[arm] = (np.linalg.norm(ep), np.linalg.norm(er))
            dp = _limit(ep, vmax)
            dr = _limit(er, wmax)
            # componentwise limit of the normalised action
            dp = dp / max(1.0, np.abs(dp / POS_SCALE).max())
            dr = dr / max(1.0, np.abs(dr / ROT_SCALE).max())
            rowargs[arm] = (dp, dr)
        tot = sum(e[0] + 0.05 * e[1] for e in errs.values())
        if best is None or tot < best - 0.001:
            best = tot
            hist.append(it)
        if all(e[0] < pos_tol and e[1] < rot_tol for e in errs.values()):
            LOG('servo', tag, 'converged it', it, {a: (round(e[0], 4), round(e[1], 3)) for a, e in errs.items()})
            return True, errs
        if hist and it - hist[-1] > 6:
            LOG('servo', tag, 'stalled it', it, {a: (round(e[0], 4), round(e[1], 3)) for a, e in errs.items()})
            return False, errs
        arms = list(rowargs.keys())
        a1 = arms[0]
        a2 = arms[1] if len(arms) > 1 else None
        row = robot.row(a1, rowargs[a1][0], rowargs[a1][1],
                        a2, rowargs[a2][0] if a2 else None, rowargs[a2][1] if a2 else None)
        robot.step([row])
        if robot.ended:
            raise EpisodeOver()
    LOG('servo', tag, 'max steps', {a: (round(e[0], 4), round(e[1], 3)) for a, e in errs.items()})
    return False, errs


# ---------------- observation container ----------------
class Obs:
    def __init__(self, result, meta):
        self.result = result
        self.meta = meta
        self.step_id = op.find_step_id(meta)
        try:
            self.arrays = op.collect_arrays(result)
        except Exception as e:
            LOG('collect_arrays failed', repr(e)[:200])
            self.arrays = []
        self.head_rgb = self._pick_head_rgb()
        self.depth_cands = [d for d in self.arrays if d.get('kind') == 'depth'
                            and d['arr'].shape == (240, 320)]

    def _pick_head_rgb(self):
        rgbs = [d for d in self.arrays if d.get('kind') == 'rgb' and d['arr'].shape[:2] == (240, 320)]
        if not rgbs:
            return None
        scored = []
        for i, d in enumerate(rgbs):
            cam = op.camera_of(d['hint'])
            dist = 99.0
            if THUMBS:
                t = _thumb(d['arr'])
                dh = min(np.abs(t - THUMBS['head0']).mean(), np.abs(t - THUMBS['head1']).mean())
                dw = min(np.abs(t - THUMBS['lw']).mean(), np.abs(t - THUMBS['rw']).mean())
                dist = dh - 0.5 * dw
            prior = -5.0 if cam == 'head' else (5.0 if cam in ('left_wrist', 'right_wrist') else (0.0 if i == 0 else 2.0))
            scored.append((dist + prior, i))
        scored.sort()
        return rgbs[scored[0][1]]['arr']


# ---------------- head world points ----------------
def _table_peak_score(P):
    Z = P[120:, :, 2]
    Z = Z[np.isfinite(Z)]
    if len(Z) < 1000:
        return 0.0, None
    hh, bb = np.histogram(Z, bins=200, range=(0.5, 1.0))
    i = int(hh.argmax())
    peak = 0.5 + (i + 0.5) * 0.0025
    frac = hh[max(0, i - 2):i + 3].sum() / len(Z)
    return float(frac), peak


def depth_to_points(depth_raw):
    """Try scale / depth conventions against the fixed head calibration; the table
    plane (z ~ 0.741) must dominate the lower image."""
    best = (0.0, None, None)
    med = np.nanmedian(depth_raw[depth_raw > 0]) if np.any(depth_raw > 0) else 0
    for scale in (0.001, 1.0, 0.0001, 0.01):
        d = depth_raw * scale
        if not (0.2 < med * scale < 3.0):
            continue
        for conv in ('z', 'range'):
            dd = d
            if conv == 'range':
                H, W = d.shape
                u, v = np.meshgrid(np.arange(W), np.arange(H))
                ray = np.sqrt(((u - pc.HEAD_K[0, 2]) / pc.HEAD_K[0, 0]) ** 2 + ((v - pc.HEAD_K[1, 2]) / pc.HEAD_K[1, 1]) ** 2 + 1)
                dd = d / ray
            P = pc.backproject(dd)
            frac, peak = _table_peak_score(P)
            if peak is not None and abs(peak - pc.TABLE_Z) < 0.03 and frac > best[0]:
                best = (frac, P, (scale, conv, peak))
    return best


class HeadGeometry:
    """Provides world points for head pixels, from depth if decodable, else from
    rmbench_pixel_to_position queries."""

    def __init__(self, robot):
        self.robot = robot
        self.mode = None
        self.p2p_ok = None

    def update_table_z(self, P):
        frac, peak = _table_peak_score(P)
        if peak is not None and frac > 0.15 and abs(peak - 0.741) < 0.03:
            if abs(peak - pc.TABLE_Z) > 0.002:
                LOG('table z %.4f -> %.4f' % (pc.TABLE_Z, peak))
            pc.TABLE_Z = float(peak)

    def query(self, step_id, pixels, radius=0):
        out = [None] * len(pixels)
        for i in range(0, len(pixels), 32):
            chunk = pixels[i:i + 32]
            sels = [{'camera': 'head', 'u': float(u), 'v': float(v)} for (u, v) in chunk]
            kw = dict(selections=sels, depth_window_radius=radius)
            kw['observation_step_id'] = int(step_id) if step_id is not None else int(self.robot.steps)
            try:
                r = self.robot.call('rmbench_pixel_to_position', **kw)
            except Exception as e:
                if 'observation_step_id' in kw and i == 0:
                    LOG('p2p failed', repr(e)[:300])
                raise
            pts = op.parse_points(r, len(chunk))
            if pts is None:
                if i == 0:
                    LOG('p2p unparsable:', json.dumps(op.text_json(r))[:600])
                raise RuntimeError('p2p unparsable')
            out[i:i + len(chunk)] = pts
        return out

    def points(self, obs, region='all'):
        # 1) decoded depth images
        best = (0.0, None, None)
        for d in obs.depth_cands:
            cam = op.camera_of(d['hint'])
            if cam in ('left_wrist', 'right_wrist'):
                continue
            res = depth_to_points(d['arr'])
            if res[0] > best[0]:
                best = res
        if best[1] is not None and best[0] > 0.15:
            if self.mode != 'depth':
                LOG('head depth decoded', best[2], 'table frac %.2f' % best[0])
            self.mode = 'depth'
            self.update_table_z(best[1])
            return best[1]
        # 2) pixel_to_position fallback
        if self.mode != 'p2p':
            LOG('no usable depth image (%d candidates); using pixel_to_position' % len(obs.depth_cands))
        self.mode = 'p2p'
        return self.points_p2p(obs, region)

    def points_for_mask(self, obs, mask, max_px=320):
        """World points for the pixels of a mask (cheap in p2p mode)."""
        if self.mode != 'p2p':
            return self.points(obs, 'table')
        P = np.full((240, 320, 3), np.nan)
        vs, us = np.nonzero(mask)
        if len(vs) > max_px:
            sel = np.linspace(0, len(vs) - 1, max_px).astype(int)
            vs, us = vs[sel], us[sel]
        pts = self.query(obs.step_id, list(zip(us.tolist(), vs.tolist())))
        sub = np.zeros_like(mask)
        for u, v, p in zip(us, vs, pts):
            if p is not None and np.all(np.isfinite(p)):
                P[v, u] = p
            sub[v, u] = True
        mask &= sub  # evaluate only the queried pixels
        return P

    def points_p2p(self, obs, region):
        H, W = 240, 320
        P = np.full((H, W, 3), np.nan)
        valid = np.zeros((H, W), bool)
        pix = []
        if region in ('shelf', 'all'):
            rgb = obs.head_rgb
            box = None
            if rgb is not None:
                reg = rgb[10:90, 50:270]
                obj = ~pc.tan_mask(reg) & ~pc.wall_mask(reg)
                obj[50:, :] &= False  # below the board: legs / table
                ys, xs = np.nonzero(obj)
                if len(ys) > 10:
                    box = (max(10, ys.min() + 10 - 4), min(90, ys.max() + 10 + 5),
                           max(50, xs.min() + 50 - 4), min(270, xs.max() + 50 + 5))
            if box is None or (box[1] - box[0]) * (box[3] - box[2]) > 4000:
                box = (15, 75, 90, 240)
            # board around the object (for the plane) at stride 3
            for v in range(max(10, box[0] - 12), min(100, box[1] + 15), 3):
                for u in range(max(40, box[2] - 30), min(280, box[3] + 30), 3):
                    pix.append((u, v))
            for v in range(box[0], box[1]):
                for u in range(box[2], box[3]):
                    if (u % 3 or v % 3):
                        pix.append((u, v))
        if region in ('table', 'all'):
            for v in range(60, 240, 2):
                for u in range(0, 320, 2):
                    pix.append((u, v))
        t = time.time()
        pts = self.query(obs.step_id, pix)
        for (u, v), p in zip(pix, pts):
            if p is not None and np.all(np.isfinite(p)):
                P[v, u] = p
                valid[v, u] = True
        LOG('p2p: %d pixels, %d valid, %.1fs' % (len(pix), valid.sum(), time.time() - t))
        if valid.sum() == 0:
            raise RuntimeError('no valid p2p points')
        if region in ('table', 'all'):
            self.update_table_z(P)
        if region in ('table', 'all'):
            # fill the stride-2 table grid to full resolution (nearest)
            import nd
            filled = nd.nearest_fill_values(valid, P)
            rows = np.zeros((H, W), bool)
            rows[60:, :] = True
            P[rows & ~valid] = filled[rows & ~valid]
        return P


# ---------------- task logic ----------------
def target_from_shelf(geom, obs):
    if obs.head_rgb is None:
        return None, 'no head rgb'
    vis = pc.shelf_visible(obs.head_rgb)
    if vis < 200:
        return None, 'shelf not visible (%d)' % vis
    P = geom.points(obs, 'shelf')
    feats, why = pc.find_shelf_object(P, obs.head_rgb)
    return feats, why


def static_mask_for(P):
    """Home-pose robot pixels if the arms are still at home, else only non-robot rows."""
    sm = pc.STATIC_MASK.copy()
    robot_px = sm.copy()
    robot_px[:100] = False
    Z = P[..., 2]
    still = robot_px & np.isfinite(Z) & (Z > pc.TABLE_Z + 0.10)
    out = sm.copy()
    out[100:] = False
    for half in (slice(0, 160), slice(160, 320)):
        n = robot_px[:, half].sum()
        frac = still[:, half].sum() / max(n, 1)
        if frac > 0.5:
            out[100:, half] = sm[100:, half]
    return out


def perceive_table(geom, robot, P=None, obs=None):
    if obs is None:
        obs = robot.observe()
    if P is None:
        P = geom.points(obs, 'table')
    sm = static_mask_for(P)
    objs = pc.find_table_objects(P, obs.head_rgb, static_mask=sm)
    LOG('table objects:', [(i, round(o['cx'], 3), round(o['cy'], 3), 'h%.3f L%.3f W%.3f occ%.2f' % (o['h'], o['L'], o['W'], o['occl']))
                           for i, (o, _) in enumerate(objs)])
    return objs, P, obs


def choose_target(shelf, objs, exclude=()):
    if not objs:
        return None, []
    if shelf is None:
        # no memory of the target: nearest to table centre (blind guess)
        costs = [abs(o['cx']) + abs(o['cy'] + 0.17) for o, _ in objs]
    else:
        costs = [pc.match_cost(shelf, o) for o, _ in objs]
    for i in exclude:
        if 0 <= i < len(costs):
            costs[i] += 2.0
    order = list(np.argsort(costs))
    return int(order[0]), costs


def pick_yaw(obj, R_cur, arm, robot):
    theta = obj['yaw'] if obj['elong'] > 1.3 else 0.0  # round (bells): demos close the jaws along y
    best = None
    for psi in (theta, theta + np.pi):
        Rt = robot.to_meas(arm, np.zeros(3), grasp_rotation(psi))[1]
        ang = np.linalg.norm(mat_to_rotvec(Rt @ R_cur.T))
        if best is None or ang < best[0]:
            best = (ang, psi)
    return best[1]


def still_on_table(P, mask):
    Z = P[..., 2][mask]
    fin = np.isfinite(Z)
    n_obj = int(((Z > pc.TABLE_Z + 0.008) & (Z < pc.TABLE_Z + 0.10) & fin).sum())
    n_tab = int(((Z <= pc.TABLE_Z + 0.004) & fin).sum())
    n = int(mask.sum())
    vis = n_obj + n_tab
    LOG('verify: obj %d table %d of %d' % (n_obj, n_tab, n))
    if vis < 0.3 * n:
        return None   # unknown (occluded)
    return n_obj > 0.5 * vis


def grasp_once(robot, arm, obj, attempt):
    other = 'right' if arm == 'left' else 'left'
    zrel = grasp_zrel(obj['h']) - 0.006 * attempt
    zrel = max(zrel, 0.150)
    gx, gy = obj['cx'], obj['cy'] + GRASP_DY
    gz = pc.TABLE_Z + zrel
    p_cur, R_cur, _ = robot.pose(arm)
    psi = pick_yaw(obj, R_cur, arm, robot)
    if attempt == 2 and obj['elong'] < 1.6:
        psi += np.pi / 2  # third try on a roundish object: other jaw direction
    Rg_demo = grasp_rotation(psi)
    LOG('grasp attempt', attempt, arm, 'xyz %.3f %.3f %.3f psi %.0f' % (gx, gy, gz, np.degrees(psi)))
    robot.grip_cmd[arm] = -1.0
    # 1) pre-grasp: first rise/rotate in place-ish, then over the target
    p_pre, R_g = robot.to_meas(arm, np.array([gx, gy, gz + PREGRASP_DZ]), Rg_demo)
    mid = 0.5 * (p_cur + p_pre)
    mid[2] = max(p_cur[2], p_pre[2])
    servo(robot, {arm: (mid, R_g)}, V_FAST, W_MAX, 30, pos_tol=0.02, rot_tol=0.15, tag='mid')
    ok, errs = servo(robot, {arm: (p_pre, R_g)}, V_FAST, W_MAX, 50, pos_tol=0.004, rot_tol=0.05, tag='pre')
    # 2) descend
    p_g, _ = robot.to_meas(arm, np.array([gx, gy, gz]), Rg_demo)
    servo(robot, {arm: (p_g, R_g)}, V_SLOW, 0.1, 40, pos_tol=0.003, rot_tol=0.05, tag='descend')
    # 3) close
    robot.grip_cmd[arm] = 1.0
    robot.hold(CLOSE_STEPS)
    # 4) lift
    p_lift = p_g + np.array([0, 0, LIFT_DZ])
    servo(robot, {arm: (p_lift, R_g)}, 0.01, 0.08, 40, pos_tol=0.006, rot_tol=0.08, tag='lift')
    robot.hold(4)
    return p_lift, R_g


def release_and_raise(robot, arm):
    robot.grip_cmd[arm] = -1.0
    robot.hold(8)
    p, Rc, _ = robot.pose(arm)
    servo(robot, {arm: (p + np.array([0, 0, 0.06]), Rc)}, 0.02, 0.1, 15, pos_tol=0.01, rot_tol=0.2, tag='raise')
    # back out of the head camera's view before re-perceiving
    p_home, _ = robot.to_meas(arm, HOME[arm][0] + ASIDE_OFFSET[arm], np.eye(3))
    servo(robot, {arm: (p_home, Rc)}, V_FAST, 0.1, 25, pos_tol=0.015, rot_tol=0.3, tag='back-aside')


def move_aside(robot):
    targets = {}
    for a in ('left', 'right'):
        p, Rc, _ = robot.pose(a)
        targets[a] = (p + ASIDE_OFFSET[a], Rc)
    servo(robot, targets, 0.03, 0.1, 20, pos_tol=0.01, rot_tol=0.1, tag='aside')


def main(ctx):
    global LOG
    LOG = Log()
    LOG('start', VERSION)
    robot = Robot(ctx)
    try:
        _run(robot)
    except EpisodeOver:
        LOG('episode over')
    except Exception as e:
        LOG('FATAL', repr(e)[:500], traceback.format_exc()[-2000:])
        # keep holding whatever we have until the end, never crash
        try:
            for _ in range(HOLD_MAX_STEPS // 20):
                if robot.ended or robot.complete or LOG.elapsed() > WALL_LIMIT:
                    break
                robot.hold(20)
        except Exception as e2:
            LOG('hold after fatal failed', repr(e2)[:300])
    LOG('done steps', robot.steps, 'complete', robot.complete, 'ended', robot.ended)


def _run(robot):
    robot.status()
    obs = robot.observe()
    LOG('obs meta keys:', list(obs.meta.keys())[:40], 'arrays:',
        [(d['kind'], d['arr'].shape, d['hint'][:60]) for d in obs.arrays][:12])
    LOG('state', None if robot.state is None else np.round(robot.state, 4).tolist(), 'remaining', robot.remaining)
    robot.calibrate_frames()
    geom = HeadGeometry(robot)

    # ---- TARGET
    shelf = None
    for k in range(4):
        try:
            shelf, why = target_from_shelf(geom, obs)
        except EpisodeOver:
            raise
        except Exception as e:
            shelf, why = None, 'error ' + repr(e)[:200]
        LOG('shelf target:', why, None if shelf is None else
            'h%.3f L%.3f W%.3f rgb%s pix%d' % (shelf['h'], shelf['L'], shelf['W'], [int(x) for x in shelf['mean_rgb']], shelf['pix']))
        if shelf is not None or obs.head_rgb is None:
            break
        robot.hold(3)
        obs = robot.observe()

    # ---- ASIDE
    try:
        move_aside(robot)
    except EpisodeOver:
        raise
    except Exception as e:
        LOG('aside failed', repr(e)[:300])

    # ---- WAIT for the screen
    if robot.remaining is not None:
        cap = max(0, min(700, robot.remaining - PICK_RESERVE))
    else:
        cap = WAIT_CAP_UNKNOWN
    waited = 0
    obs = robot.observe()
    while obs.head_rgb is not None and not pc.screen_present(obs.head_rgb) and waited < cap:
        robot.hold(10)
        waited += 10
        obs = robot.observe()
    LOG('waited', waited, 'screen', None if obs.head_rgb is None else pc.screen_present(obs.head_rgb),
        'remaining', robot.remaining)

    # ---- PERCEIVE + GRASP with retries
    excluded = []
    attempt = 0
    success = False
    while attempt < 3 and not robot.ended and not robot.complete:
        if LOG.elapsed() > WALL_LIMIT:
            break
        try:
            objs, P, obs = perceive_table(geom, robot)
        except EpisodeOver:
            raise
        except Exception as e:
            LOG('perceive failed', repr(e)[:300])
            robot.hold(2)
            attempt += 1
            continue
        if not objs:
            LOG('no table objects found')
            robot.hold(5)
            attempt += 1
            continue
        ti, costs = choose_target(shelf, objs, excluded)
        obj, mask = objs[ti]
        LOG('target', ti, 'costs', [round(float(c), 2) for c in costs])
        arm = 'left' if obj['cx'] < 0 else 'right'
        try:
            grasp_once(robot, arm, obj, attempt)
        except EpisodeOver:
            raise
        except Exception as e:
            LOG('grasp error', repr(e)[:300], traceback.format_exc()[-800:])
            try:
                release_and_raise(robot, arm)
            except EpisodeOver:
                raise
            except Exception:
                pass
            attempt += 1
            continue
        if robot.complete:
            success = True
            break
        try:
            obs2 = robot.observe()
            P2 = geom.points_for_mask(obs2, mask)
            st = still_on_table(P2, mask)
        except EpisodeOver:
            raise
        except Exception as e:
            LOG('verify failed', repr(e)[:300])
            st = None
        if st is True:
            LOG('grasp failed: object still on table')
            release_and_raise(robot, arm)
            attempt += 1
            continue
        success = True
        LOG('grasp looks ok (verify=%s)' % st)
        break

    # ---- HOLD
    n = 0
    while not robot.ended and not robot.complete and n < HOLD_MAX_STEPS and LOG.elapsed() < WALL_LIMIT:
        robot.hold(20)
        n += 20
    LOG('final: success_guess', success, 'complete', robot.complete)
