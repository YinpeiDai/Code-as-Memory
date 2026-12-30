"""InsertPeg controller v4.

1. Read the conditioning video's expert states + wrist depth (manifest from plus_observe.frame_sequence).
2. Self-calibrate from the demo: in the expert's wrist frames just before insertion (tip 0.6-2.2 cm from the
   box face) measure hole-entrance centre minus peg-tip axis in the tool frame (= the "aligned" signature).
3. Track the expert to the grasp (same peg, same end), close, lift; measure the peg line in hand.
4. Track the expert's transport (orientation corrected for in-hand yaw) to a standoff 1.5 cm before the face,
   measure the same signature in the exec wrist view, correct lateral/vertical until it matches the demo.
5. Approach slowly along the face normal; on a face stall run a pressing spiral search; push in; hold.
"""
import base64
import io
import json
import os
import time
import traceback

import numpy as np

POS_SCALE = 0.05
ROT_SCALE = 0.5
OUT = '/workspace/output'
LOG = os.path.join(OUT, 'controller_log.txt')
CAM_IN_TOOL = np.array([0.0465, -0.02, -0.0674])
PEG_IN_TOOL_DEFAULT = (np.array([0.053, -0.0041, -0.0014]), np.array([0.998, -0.064, 0.0]))
T0 = time.time()
WALL_LIMIT = 4000.0


def log(*a):
    s = '%7.1f ' % (time.time() - T0) + ' '.join(str(x) for x in a)
    print(s)
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(LOG, 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass


def r4(x):
    return np.round(np.asarray(x, float), 4).tolist()


# ---------------------------------------------------------------- rotations
def rotvec_to_mat(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / np.sqrt(max(M[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def rot_err(R_t, R_c):
    return mat_to_rotvec(R_t @ R_c.T)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def slerp(R0, R1, a):
    return rotvec_to_mat(mat_to_rotvec(R1 @ R0.T) * a) @ R0


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------- reply parsing
def meta_of(reply):
    for b in reply.get('content', []):
        if b.get('type') == 'text':
            try:
                return json.loads(b['text'])
            except Exception:
                continue
    return {}


def decode_images(reply, meta):
    from PIL import Image
    arr = {}
    content = reply.get('content', [])
    for a in meta.get('attachments', []) or []:
        try:
            b = content[a['content_index']]
            im = Image.open(io.BytesIO(base64.b64decode(b['data'])))
            arr[(a['camera'], a['kind'])] = np.array(im)
        except Exception as e:
            log('decode fail', a, repr(e)[:100])
    return arr


def backproject(meta, arr, cam):
    d = arr[(cam, 'depth')].astype(float) * 0.001
    K = np.array(meta['camera_intrinsics'][cam]['matrix'])
    P = meta['camera_poses'][cam]
    R = quat_to_mat(P['quaternion_wxyz'])
    t = np.array(P['position_m'])
    H, W = d.shape
    vs, us = np.mgrid[0:H, 0:W]
    xc = (us - K[0, 2]) / K[0, 0] * d
    yc = -(vs - K[1, 2]) / K[1, 1] * d
    pc = np.stack([xc, yc, -d], -1)
    return pc @ R.T + t, d


def save_img(arr, name):
    """Disabled: sub-directories under the output dir break sandbox cleanup; frames are recorded anyway."""
    return


# ---------------------------------------------------------------- robot
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = {}
        self.ended = False
        self.steps = 0
        self.remaining = None
        self.errors = 0
        self.stuck = False
        self.stuck_events = 0

    def _update(self, meta):
        if meta and 'state' in meta:
            self.meta = meta
        tr = meta.get('transition') or {}
        if meta.get('task_complete') or tr.get('task_complete'):
            if not getattr(self, 'success', False):
                log('TASK COMPLETE reported at step', meta.get('step_id'))
            self.success = True
        if meta.get('episode_ended'):
            self.ended = True
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
            if self.remaining <= 0:
                self.ended = True

    def observe(self, images=False):
        r = self.ctx.call('plus_observe')
        m = meta_of(r)
        self._update(m)
        if images:
            return m, decode_images(r, m)
        return m

    @property
    def state(self):
        return np.asarray(self.meta.get('state'), float)

    @property
    def p(self):
        return self.state[:3]

    @property
    def R(self):
        return rotvec_to_mat(self.state[3:6])

    def budget_ok(self, need=0):
        if self.ended:
            return False
        if time.time() - T0 > WALL_LIMIT:
            log('wall limit reached')
            self.ended = True
            return False
        if self.remaining is not None and self.remaining <= need:
            return False
        return True

    def step(self, rows):
        if not self.budget_ok():
            return
        try:
            sid0 = self.meta.get('step_id')
            r = self.ctx.call('plus_step', actions=[[float(x) for x in row] for row in rows])
            m = meta_of(r)
            self._update(m)
            self.steps += len(rows)
            sid1 = m.get('step_id')
            if isinstance(sid0, int) and isinstance(sid1, int) and sid1 - sid0 > len(rows) + 2:
                self.stuck_events += 1
                self.stuck = True
                log('STUCK: step_id jumped', sid0, '->', sid1, 'state', r4(self.state), 'events', self.stuck_events)
                if self.stuck_events >= 3:
                    log('too many stuck events; stopping')
                    self.ended = True
            else:
                self.stuck = False
        except Exception as e:
            self.errors += 1
            log('step error', repr(e)[:300])
            if self.errors > 5:
                self.ended = True
                return
            try:
                self.observe()
            except Exception as e2:
                log('observe error', repr(e2)[:300])

    def row(self, p_t, R_t, g):
        s = self.state
        dp = (np.asarray(p_t) - s[:3]) / POS_SCALE
        dr = rot_err(R_t, rotvec_to_mat(s[3:6])) / ROT_SCALE
        n = np.max(np.abs(dp))
        if n > 1:
            dp = dp / n
        m = np.max(np.abs(dr))
        if m > 1:
            dr = dr / m
        return list(dp) + list(dr) + [g]

    def goto(self, p_t, R_t, g):
        self.step([self.row(p_t, R_t, g)])

    def servo(self, p_t, R_t, g, tol_p=0.0015, tol_r=0.02, max_steps=40):
        for _ in range(max_steps):
            if not self.budget_ok() or self.stuck:
                return False
            ep = np.linalg.norm(np.asarray(p_t) - self.p)
            er = np.linalg.norm(rot_err(R_t, self.R))
            if ep < tol_p and er < tol_r:
                return True
            self.goto(p_t, R_t, g)
        return False

    def line(self, p_t, R_t, g, step_m=0.006, step_r=0.08, tol_p=0.0015, max_extra=20):
        """Straight-line interpolated move (position and orientation), then servo."""
        p0 = self.p.copy()
        R0 = self.R
        ang = np.linalg.norm(rot_err(R_t, R0))
        n = max(1, int(np.ceil(max(np.linalg.norm(p_t - p0) / step_m, ang / step_r))))
        for i in range(1, n + 1):
            if not self.budget_ok() or self.stuck:
                return False
            a = i / n
            self.goto(p0 + (p_t - p0) * a, slerp(R0, R_t, a), g)
        return self.servo(p_t, R_t, g, tol_p=tol_p, max_steps=max_extra)


# ---------------------------------------------------------------- demo extraction
def load_demo(meta):
    fs = meta.get('frame_sequence') or {}
    mp = fs.get('manifest_path')
    cands = []
    if mp:
        cands += [os.path.join('/workspace', mp), mp]
    for p in cands:
        if os.path.exists(p):
            m = json.load(open(p))
            fr = [f for f in m.get('frames', []) if f.get('phase') == 'demo']
            if len(fr) > 10:
                log('demo frames', len(fr), 'from', p)
                return np.array([f['state'] for f in fr], float), fr, os.path.dirname(p)
    root = '/workspace/runtime/autonomous_controller/runs'
    best = None
    for dp, dn, fn in os.walk(root):
        if 'manifest.json' in fn:
            p = os.path.join(dp, 'manifest.json')
            try:
                m = json.load(open(p))
                fr = [f for f in m.get('frames', []) if f.get('phase') == 'demo']
            except Exception:
                continue
            key = (len(fr), os.path.getmtime(p))
            if len(fr) > 10 and (best is None or key > best[0]):
                best = (key, p, fr)
    if best:
        log('demo frames (fallback)', len(best[2]), 'from', best[1])
        return np.array([f['state'] for f in best[2]], float), best[2], os.path.dirname(best[1])
    return None, None, None


def analyse_demo(S):
    fing = S[:, 6] + S[:, 7]
    i_close = None
    for i in range(1, len(S)):
        if fing[i] < fing[0] - 0.004:
            i_close = i
            break
    D = {'i_close': i_close, 'n': len(S)}
    if i_close is None:
        return D
    i_g = i_close - 1
    D['i_grasp'] = i_g
    # descent start: last frame before grasp with z >= grasp_z + 0.12
    zg = S[i_g, 2]
    k_desc = 0
    for i in range(i_g, -1, -1):
        if S[i, 2] >= zg + 0.12:
            k_desc = i
            break
    D['k_desc'] = k_desc
    # first frame after grasp where the gripper left the grasp spot (lift start)
    k_lift = i_close
    while k_lift < len(S) - 1 and np.linalg.norm(S[k_lift, :3] - S[i_g, :3]) < 0.002:
        k_lift += 1
    D['k_lift'] = k_lift
    # final pose and the insertion push start: walk back from the end while z stays near the final z
    zf = S[-1, 2]
    k_pre = len(S) - 1
    for i in range(len(S) - 1, k_lift, -1):
        if abs(S[i, 2] - zf) > 0.004:
            break
        k_pre = i
    D['k_pre'] = k_pre
    # first frame of the transport where the arm is at least 0.1 m above the grasp (ramp start)
    k_high = k_lift
    while k_high < k_pre and S[k_high, 2] < zg + 0.10:
        k_high += 1
    D['k_high'] = k_high
    # last frame before k_pre whose z is still >= final z + 0.06 (descent to insertion height start)
    k_down = k_pre
    for i in range(k_pre, k_high, -1):
        if S[i, 2] >= zf + 0.06:
            k_down = i
            break
    D['k_down'] = k_down
    v = S[-1, :2] - S[k_pre, :2]
    D['u_demo'] = np.array([v[0], v[1], 0]) / (np.linalg.norm(v) + 1e-9)
    return D


def peg_axis_world(p_tcp, R, peg):
    pt, d = peg
    return p_tcp + R @ pt, R @ d


# ---------------------------------------------------------------- perception
def wrist_points(meta, depth):
    P, d = backproject(meta, {('wrist', 'depth'): depth}, 'wrist')
    s = np.asarray(meta['state'], float)
    Rt = rotvec_to_mat(s[3:6])
    return P, d, (P - s[:3]) @ Rt, s, Rt


def peg_line(meta, depth):
    """Peg top-face line in the tool frame: z(x) (tool z, down) and lateral centre y(x). None on failure."""
    P, d, Pt, s, Rt = wrist_points(meta, depth)
    pk = (np.abs(Pt[..., 1]) < 0.007) & (Pt[..., 2] > -0.016) & (Pt[..., 2] < -0.004) & \
         (Pt[..., 0] > 0.01) & (Pt[..., 0] < 0.2) & (d > 0.01)
    if pk.sum() < 300:
        return None
    x = Pt[pk][:, 0]
    z = Pt[pk][:, 2]
    A = np.polyfit(x, z, 1)
    band = (np.abs(Pt[..., 2] - np.polyval(A, Pt[..., 0])) < 0.0015) & (np.abs(Pt[..., 1]) < 0.016) & \
           (Pt[..., 0] > 0.02) & (Pt[..., 0] < 0.2) & (d > 0.01)
    xb = Pt[band][:, 0]
    yb = Pt[band][:, 1]
    xs, yc, ww = [], [], []
    for x0 in np.arange(0.02, 0.10, 0.005):
        q = (xb > x0) & (xb < x0 + 0.005)
        if q.sum() > 20:
            lo, hi = np.percentile(yb[q], 1), np.percentile(yb[q], 99)
            xs.append(x0 + 0.0025)
            yc.append(0.5 * (lo + hi))
            ww.append(hi - lo)
    if len(xs) < 3:
        return None
    B = np.polyfit(np.array(xs), np.array(yc), 1)
    return dict(A=A, B=B, width=float(np.median(ww)), xmax=float(np.percentile(x, 99.5)), n=int(pk.sum()))


def peg_rp(meta, depth):
    """In-hand peg pitch (dz/dx) and roll (dz/dy) of the top face in the tool frame, x in (0.02, 0.072)."""
    P, d, Pt, s, Rt = wrist_points(meta, depth)
    q = (np.abs(Pt[..., 1]) < 0.0075) & (Pt[..., 2] > -0.016) & (Pt[..., 2] < -0.004) & \
        (Pt[..., 0] > 0.02) & (Pt[..., 0] < 0.072) & (d > 0.01)
    if q.sum() < 300:
        return None
    X = np.c_[np.ones(q.sum()), Pt[q][:, 0], Pt[q][:, 1]]
    zq = Pt[q][:, 2]
    cf, *_ = np.linalg.lstsq(X, zq, rcond=None)
    for _ in range(2):
        r = zq - X @ cf
        k = np.abs(r) < 2.5 * r.std() + 2e-4
        cf, *_ = np.linalg.lstsq(X[k], zq[k], rcond=None)
    return float(cf[1]), float(cf[2])


def rp_rot(rp):
    """Peg frame (columns: axis, lateral, down) in the tool frame from (pitch, roll) slopes; identity if None."""
    if rp is None:
        return np.eye(3)
    b, c = rp
    x = np.array([1.0, 0.0, b])
    x /= np.linalg.norm(x)
    z = np.array([-b, -c, 1.0])
    z -= (z @ x) * x
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def hole_rel(meta, depth, u, Rp=None):
    """Hole entrance on the box face seen past the peg tip (tip a few cm before the face), in the TOOL frame.
    Returns dict(face_al, tip, gap, n, lat_lo, lat_hi, top) or a partial dict / None."""
    P, d, Pt, s, Rt = wrist_points(meta, depth)
    tcp = s[:3]
    cam = np.array(meta['camera_poses']['wrist']['position_m'])
    u = np.array([u[0], u[1], 0.0])
    u /= np.linalg.norm(u)
    al = P @ u
    valid = (d > 0.01) & (P[..., 2] > 0.012) & (P[..., 2] < 0.078)
    pegbox = (np.abs(Pt[..., 1]) < 0.0125) & (np.abs(Pt[..., 2]) < 0.0125) & (Pt[..., 0] > -0.02)
    cand = valid & ~pegbox
    if cand.sum() < 50:
        return None
    a = al[cand]
    lo = np.percentile(a, 1)
    hist, edges = np.histogram(a, bins=200, range=(lo, lo + 0.2))
    k = int(np.argmax(hist))
    fa = 0.5 * (edges[k] + edges[k + 1])
    sel = cand & (np.abs(al - fa) < 0.003)
    fa = float(np.median(al[sel]))
    pegpts = valid & pegbox & (al < fa - 0.0015)
    tip = float(np.percentile(al[pegpts], 99.5)) if pegpts.sum() > 30 else float('nan')
    hole = valid & (al > fa + 0.005) & ~(pegbox & (al < fa))
    hp = P[hole]
    out = dict(face_al=fa, tip=tip, gap=fa - tip, n=int(len(hp)), n_face=int(sel.sum()))
    if len(hp) < 8:
        return out
    r = hp - cam
    den = r @ u
    t = (fa - cam @ u) / np.where(np.abs(den) < 1e-9, 1e-9, den)
    e = cam + r * t[:, None]
    et = (e - tcp) @ Rt
    near = (np.abs(et[:, 1]) < 0.03) & (np.abs(et[:, 2]) < 0.03)
    et = et[near]
    if Rp is not None:
        et = et @ Rp
    out['n'] = int(len(et))
    if len(et) < 8:
        return out
    out.update(lat_lo=float(np.percentile(et[:, 1], 2)), lat_hi=float(np.percentile(et[:, 1], 98)),
               top=float(np.percentile(et[:, 2], 2)))
    return out


def signature(meta, depth, u, pl, xtip=None, Rp=None):
    """Hole centre minus peg axis at the tip, tool frame (y lateral, z down). Returns (ey, ez, info) or None."""
    Rp = np.eye(3) if Rp is None else Rp
    h = hole_rel(meta, depth, u, Rp)
    if h is None or 'top' not in h or pl is None:
        return None, h
    w = h['lat_hi'] - h['lat_lo']
    if not (0.008 < w < 0.026) or h['n'] < 60 or not (0.003 < h['gap'] < 0.035):
        return None, h
    s = np.asarray(meta['state'], float)
    Rt = rotvec_to_mat(s[3:6])
    uu = np.array([u[0], u[1], 0.0]) / np.linalg.norm(u[:2])
    if xtip is None:
        xtip = (h['tip'] - s[:3] @ uu) / max(0.5, Rt[:, 0] @ uu)
    hy = 0.5 * (h['lat_lo'] + h['lat_hi'])
    hz = h['top'] + 0.0105
    q_tip = Rp.T @ np.array([xtip, float(np.polyval(pl['B'], xtip)), float(np.polyval(pl['A'], xtip))])
    py = float(q_tip[1])
    pz = float(q_tip[2]) + 0.010
    h['xtip'] = float(xtip)
    return (hy - py, hz - pz), h


def frame_depth(frames, mdir, k):
    from PIL import Image
    f = frames[k]
    for x in f.get('files', []):
        if x.get('camera') == 'wrist' and x.get('kind') == 'depth':
            p = x['path']
            for c in (os.path.join('/workspace', p), p, os.path.join(mdir, os.path.basename(p))):
                if os.path.exists(c):
                    return np.array(Image.open(c))
    p = os.path.join(mdir, 'frame_%06d_wrist_depth.png' % f.get('frame_index', k))
    if os.path.exists(p):
        return np.array(Image.open(p))
    return None


def calibrate_from_demo(S, frames, mdir, D, use_rp=True):
    """Expert's aligned signature just before insertion + standoff geometry."""
    u = D['u_demo']
    T_f = S[-1, :3]
    kh = min(D['k_high'] + 10, D['k_pre'])
    pl = None
    for k in (kh, kh + 10, kh + 20, D['k_pre'] - 5):
        try:
            dep = frame_depth(frames, mdir, k)
            if dep is not None:
                pl = peg_line(frames[k], dep)
        except Exception:
            pl = None
        if pl is not None:
            break
    log('demo peg line', None if pl is None else {k: r4(v) for k, v in pl.items()})
    rps = []
    for k in np.unique(np.linspace(kh, max(kh, D['k_pre'] - 2), 9).astype(int)):
        try:
            dep = frame_depth(frames, mdir, int(k))
            q = peg_rp(frames[int(k)], dep) if dep is not None else None
        except Exception:
            q = None
        if q is not None:
            rps.append(q)
    rp_d = (float(np.median([q[0] for q in rps])), float(np.median([q[1] for q in rps]))) if len(rps) >= 3 else None
    if not use_rp:
        rp_d = None
    Rp_d = rp_rot(rp_d)
    log('demo peg pitch/roll', None if rp_d is None else r4(rp_d), 'from', len(rps), 'frames')
    rows = []
    for k in range(D['k_pre'], len(S)):
        al = float((S[k, :3] - T_f) @ u)
        if al > -0.02:
            break
        try:
            dep = frame_depth(frames, mdir, k)
            if dep is None:
                continue
            sig, h = signature(frames[k], dep, u, pl, Rp=Rp_d)
        except Exception:
            continue
        if sig is None or not (0.006 < h['gap'] < 0.022):
            continue
        rows.append((k, al, h['gap'], sig[0], sig[1], h['xtip']))
    C = dict(peg_line=pl, n=len(rows), rp=rp_d, Rp=Rp_d)
    if rows:
        R = np.array(rows)
        C['bias'] = (float(np.median(R[:, 3])), float(np.median(R[:, 4])))
        C['al_contact'] = float(np.median(R[:, 1] + R[:, 2]))      # hand along (rel. final) when tip meets face
        C['xtip'] = float(np.median(R[:, 5]))
        C['spread'] = (float(np.ptp(R[:, 3])), float(np.ptp(R[:, 4])))
        C['rows'] = R
    else:
        C['bias'] = (-0.002, 0.0)
        C['al_contact'] = -0.038
        C['xtip'] = None
    log('demo calibration', {k: (r4(v) if not isinstance(v, dict) else '...') for k, v in C.items() if k != 'rows'},
        'rows', [tuple(r4(np.array(r))) for r in rows[:12]])
    return C


def peg_in_tool(meta, arr):
    P, z = backproject(meta, arr, 'wrist')
    s = np.asarray(meta['state'], float)
    Rt = rotvec_to_mat(s[3:6])
    Pt = (P - s[:3]) @ Rt
    H, W = z.shape
    vs, us = np.mgrid[0:H, 0:W]
    m = (z > 0.03) & (z < 0.08) & (vs < 185)
    pts = Pt[m]
    if len(pts) < 200:
        return None
    zz = pts[:, 2]
    hist, edges = np.histogram(zz, bins=40, range=(-0.06, 0.02))
    k = int(np.argmax(hist))
    zt = 0.5 * (edges[k] + edges[k + 1])
    top = pts[np.abs(zz - zt) < 0.003]
    if len(top) < 200:
        return None
    c = top.mean(0)
    w, V = np.linalg.eigh(np.cov((top[:, :2] - c[:2]).T))
    d = V[:, 1]
    if d[0] < 0:
        d = -d
    nrm = np.array([-d[1], d[0]])
    lat = (top[:, :2] - c[:2]) @ nrm
    l_mid = 0.5 * (np.percentile(lat, 3) + np.percentile(lat, 97))
    width = np.percentile(lat, 97) - np.percentile(lat, 3)
    cen = c[:2] + l_mid * nrm
    axis_pt = np.array([cen[0], cen[1], np.median(top[:, 2]) + 0.010])
    return axis_pt, np.array([d[0], d[1], 0.0]), dict(n=len(top), width=float(width), z_top=float(np.median(top[:, 2])))


def grasp(rb, S, D):
    i_g = D['i_grasp']
    kd = D['k_desc']
    Rg = rotvec_to_mat(S[kd, 3:6])
    # move high above the descent start
    p = rb.p.copy()
    hi = max(0.20, S[kd, 2])
    if p[2] < hi - 0.01:
        rb.line(np.array([p[0], p[1], hi]), rb.R, -1.0, step_m=0.01)
    rb.line(np.array([S[kd, 0], S[kd, 1], hi]), Rg, -1.0, step_m=0.01, step_r=0.1)
    rb.line(S[kd, :3], Rg, -1.0, step_m=0.008)
    # track the expert's descent
    for k in range(kd + 1, i_g + 1):
        if not rb.budget_ok(200):
            return False
        rb.goto(S[k, :3], rotvec_to_mat(S[k, 3:6]), -1.0)
    Rg = rotvec_to_mat(S[i_g, 3:6])
    ok = rb.servo(S[i_g, :3], Rg, -1.0, tol_p=0.001, tol_r=0.01, max_steps=30)
    log('at grasp pose', ok, 'err', r4(rb.p - S[i_g, :3]))
    prev = None
    for j in range(25):
        rb.goto(S[i_g, :3], Rg, 1.0)
        f = rb.state[6] + rb.state[7]
        if prev is not None and abs(f - prev) < 2e-4 and j > 6:
            break
        prev = f
    demo_f = S[min(D['i_close'] + 15, len(S) - 1), 6:8]
    log('closed fingers', r4(rb.state[6:8]), 'demo', r4(demo_f))
    return bool(rb.state[6] + rb.state[7] > 0.004)


def transport(rb, S, D, dyaw, Rc=None):
    """Track the expert from the lift to the insertion-height push start, yaw-corrected; faster in free air."""
    k_high, k_down, k_pre = D['k_high'], D['k_down'], D['k_pre']
    n_ramp = max(1, k_down - k_high)
    k = D['k_lift']
    while k <= k_pre:
        if not rb.budget_ok(150):
            return False
        a = 0.0 if k <= k_high else min(1.0, (k - k_high) / n_ramp)
        Rk = rz(dyaw * a) @ rotvec_to_mat(S[k, 3:6])
        if Rc is not None:
            Rk = Rk @ slerp(np.eye(3), Rc, a)
        rb.goto(S[k, :3], Rk, 1.0)
        k += 2 if (k_high < k < k_down - 10) else 1
    return True


def standoff_pose(S, u, al, corr):
    return S[-1, :3] + u * al + corr


def bias_at(C, gap):
    """Demo signature at the same face gap (linear fit over the demo rows), else the median."""
    R = C.get('rows')
    if R is None or len(R) < 4 or np.ptp(R[:, 2]) < 0.005:
        return np.array(C['bias'])
    g = float(np.clip(gap, R[:, 2].min(), R[:, 2].max()))
    out = []
    for j in (3, 4):
        a = np.polyfit(R[:, 2], R[:, j], 1)
        out.append(float(np.polyval(a, g)))
    return np.array(out)


def align_at_standoff(rb, S, u, R_f, C, pl, al_s, corr0=None):
    """Measure the hole-vs-peg signature, correct lateral/vertical until it matches the demo's."""
    corr = np.zeros(3) if corr0 is None else np.array(corr0, float)
    bias = np.array(C['bias'])
    last_gap = None
    for it in range(5):
        tgt = standoff_pose(S, u, al_s, corr)
        rb.servo(tgt, R_f, 1.0, tol_p=0.0005, tol_r=0.006, max_steps=25)
        if rb.ended:
            return corr, last_gap
        meta, arr = rb.observe(images=True)
        if it < 2:
            save_img(arr, 'standoff_%d' % it)
        try:
            sig, h = signature(meta, arr[('wrist', 'depth')], u, pl, Rp=C.get('Rp_exec'))
        except Exception:
            log('signature error', traceback.format_exc()[-300:])
            sig, h = None, None
        if sig is None:
            log('align it', it, 'no signature', None if h is None else {k: r4(v) for k, v in h.items()})
            if it == 0:
                # try a bit closer / further once
                al_s += 0.006
                continue
            break
        bias = bias_at(C, h['gap'])
        e = np.array(sig) - bias
        last_gap = h['gap']
        Rt = rotvec_to_mat(np.asarray(meta['state'][3:6]))
        Rp_e = C.get('Rp_exec')
        dw = Rt @ (np.eye(3) if Rp_e is None else Rp_e) @ np.array([0.0, e[0], e[1]])
        dw -= (dw @ u) * u
        log('align it', it, 'sig', r4(sig), 'bias', r4(bias), 'err tool', r4(e), 'world', r4(dw), 'gap %.4f' % h['gap'],
            'n', h['n'], 'pos err', r4(rb.p - tgt))
        if np.linalg.norm(dw) > 0.02:
            log('alignment step too large; clipped')
            dw *= 0.02 / np.linalg.norm(dw)
        # account for where the arm actually is (servo residual)
        resid = rb.p - tgt
        resid -= (resid @ u) * u
        corr = corr + dw + resid
        if np.linalg.norm(dw) < 0.0004:
            break
    if np.linalg.norm(corr) > 0.03:
        corr *= 0.03 / np.linalg.norm(corr)
    return corr, last_gap


def along(rb, S, u):
    return float((rb.p - S[-1, :3]) @ u)


def push_in(rb, S, u, R_f, base, al_end, max_steps=80):
    """Push along u from the current along to al_end with lateral base offset; small wiggle on stalls."""
    lat = np.array([-u[1], u[0], 0.0])
    vert = np.array([0, 0, 1.0])
    stall = 0
    wig = [(0, 0), (0.0003, 0), (0, 0.0003), (-0.0003, 0), (0, -0.0003)]
    wi = 0
    best = along(rb, S, u)
    for i in range(max_steps):
        if not rb.budget_ok(3) or getattr(rb, 'success', False):
            break
        cur = along(rb, S, u)
        if cur >= al_end - 0.0015:
            return True
        w = wig[wi % len(wig)] if stall >= 3 else (0, 0)
        tgt = S[-1, :3] + base + u * min(al_end, cur + 0.0012) + w[0] * lat + w[1] * vert
        rb.goto(tgt, R_f, 1.0)
        new = along(rb, S, u)
        if new > best + 0.0003:
            best = new
            stall = 0
        else:
            stall += 1
            if stall >= 3:
                wi += 1
        if stall > 20:
            log('push stalled at along %.4f' % new)
            return False
    return along(rb, S, u) >= al_end - 0.0015


def insert_v5(rb, S, u, R_f, corr, C, attempt=0):
    """Gentle approach to the face; detect entry; low-force spiral search on a face stall; push in.
    Returns 'ok', 'fail' (retryable, peg still at the face) or 'end'."""
    lat = np.array([-u[1], u[0], 0.0])
    vert = np.array([0, 0, 1.0])
    al_c = C.get('al_contact_exec', C['al_contact'])
    base = corr.copy()
    a0 = along(rb, S, u)
    tgt_al = max(a0, al_c - 0.004)
    rb.line(S[-1, :3] + base + u * tgt_al, R_f, 1.0, step_m=0.003, tol_p=0.0006, max_extra=10)
    stall = 0
    contact = None
    entered = False
    for i in range(60):
        if not rb.budget_ok(5) or getattr(rb, 'success', False):
            return 'end'
        cur = along(rb, S, u)
        rb.goto(S[-1, :3] + base + u * (cur + 0.0008), R_f, 1.0)
        new = along(rb, S, u)
        if new > al_c + 0.004:
            log('entered without contact at along %.4f (al_c %.4f)' % (new, al_c))
            entered = True
            break
        if new - cur < 0.0001:
            stall += 1
            if stall >= 2:
                contact = new
                break
        else:
            stall = 0
    if contact is None and not entered:
        contact = along(rb, S, u)
    if contact is not None:
        log('face contact at along %.4f (expected %.4f); spiral search (attempt %d)' % (contact, al_c, attempt))
        # relieve the contact force first
        for _ in range(2):
            rb.goto(S[-1, :3] + base + u * (contact - 0.001), R_f, 1.0)
        found = False
        b = 0.0006 / (2 * np.pi)
        th = (np.pi / 2) * attempt
        th0 = th
        r_max = 0.003
        n_sp = 0
        hits = 0
        while rb.budget_ok(40) and n_sp < 240 and not getattr(rb, 'success', False):
            r = b * (th - th0)
            if r > r_max:
                break
            off = r * np.cos(th) * lat + 1.3 * r * np.sin(th) * vert
            rb.goto(S[-1, :3] + base + off + u * (max(contact, along(rb, S, u)) + 0.0008), R_f, 1.0)
            n_sp += 1
            cur = along(rb, S, u)
            if cur > contact + 0.0015:
                hits += 1
                if hits >= 2:
                    log('spiral capture at step %d r %.4f off %s along %.4f' % (n_sp, r, r4(off), cur))
                    base = base + off
                    found = True
                    break
                continue  # hold the offset one more step to confirm
            hits = 0
            th += 0.00035 / max(r, 0.0006)
        if not found:
            log('spiral search failed after %d steps' % n_sp)
            return 'end' if not rb.budget_ok(40) else 'fail'
    ok = push_in(rb, S, u, R_f, base, 0.0)
    log('push result', ok, 'along %.4f' % along(rb, S, u), 'pos', r4(rb.p), 'fingers', r4(rb.state[6:8]))
    if ok or getattr(rb, 'success', False):
        for _ in range(12):
            if not rb.budget_ok(1) or getattr(rb, 'success', False):
                break
            rb.goto(S[-1, :3] + base + u * min(0.0, along(rb, S, u) + 0.001), R_f, 1.0)
        return 'ok'
    return 'fail'


# ---------------------------------------------------------------- main flow
def run(ctx):
    rb = Robot(ctx)
    meta = rb.observe()
    log('instruction:', meta.get('instruction'), 'limits', meta.get('episode_limits'), 'state', r4(meta.get('state')))
    S, frames, mdir = load_demo(meta)
    if S is None:
        log('FATAL no demo trajectory')
        return
    D = analyse_demo(S)
    log('demo analysis', {k: (r4(v) if isinstance(v, np.ndarray) else v) for k, v in D.items()})
    if D.get('i_close') is None:
        log('no grasp in demo; nothing to do')
        return
    log('grasp pose', r4(S[D['i_grasp']]), 'final pose', r4(S[-1]))
    u = D['u_demo']
    # demo: in-hand peg (yaw) and the aligned hole signature
    peg_demo = None
    try:
        kk = min(D['k_high'] + 10, D['k_pre'])
        dep = frame_depth(frames, mdir, kk)
        pd = peg_in_tool(frames[kk], {('wrist', 'depth'): dep}) if dep is not None else None
        if pd is not None:
            peg_demo = (pd[0], pd[1])
            log('demo peg in tool', r4(pd[0]), r4(pd[1]), pd[2])
    except Exception:
        log('demo peg measure failed', traceback.format_exc()[-300:])
    try:
        C = calibrate_from_demo(S, frames, mdir, D)
    except Exception:
        log('calibration failed', traceback.format_exc()[-400:])
        C = dict(bias=(-0.002, 0.0), al_contact=-0.038, xtip=None, peg_line=None)
    if not grasp(rb, S, D):
        log('grasp may have failed; continuing')
    for k in range(D['k_lift'], D['k_high'] + 1):
        if not rb.budget_ok(150):
            break
        rb.goto(S[k, :3], rotvec_to_mat(S[k, 3:6]), 1.0)
    # exec peg in hand
    dyaw = 0.0
    pl = C.get('peg_line')
    try:
        m2, arr2 = rb.observe(images=True)
        save_img(arr2, 'inhand')
        pm = peg_in_tool(m2, arr2)
        pl2 = peg_line(m2, arr2[('wrist', 'depth')])
        log('exec peg in tool', None if pm is None else (r4(pm[0]), r4(pm[1]), pm[2]),
            'peg line', None if pl2 is None else {k: r4(v) for k, v in pl2.items()})
        if pl2 is not None and 0.016 < pl2['width'] < 0.024:
            pl = pl2
        if pm is not None and peg_demo is not None:
            R_f0 = rotvec_to_mat(S[-1, 3:6])
            _, ud = peg_axis_world(S[-1, :3], R_f0, peg_demo)
            _, ue = peg_axis_world(S[-1, :3], R_f0, (pm[0], pm[1]))
            dyaw = float((np.arctan2(ud[1], ud[0]) - np.arctan2(ue[1], ue[0]) + np.pi) % (2 * np.pi) - np.pi)
            dyaw = float(np.clip(dyaw, -0.06, 0.06))
    except Exception:
        log('peg measure failed', traceback.format_exc()[-300:])
    log('dyaw %.4f' % dyaw)
    # match the in-hand peg roll/pitch to the expert's (rotate the tool about its own axes)
    Rc = None
    try:
        rp_e = peg_rp(m2, arr2[('wrist', 'depth')])
    except Exception:
        rp_e = None
    if rp_e is not None and C.get('rp') is not None:
        Rc = C['Rp'] @ rp_rot(rp_e).T
        rv = mat_to_rotvec(Rc)
        ang = float(np.linalg.norm(rv))
        if ang > 0.1:
            log('roll/pitch correction %.3f rad too large; clipped' % ang)
            Rc = rotvec_to_mat(rv * 0.1 / ang)
        C['Rp_exec'] = rp_rot(rp_e)
        log('in-hand roll/pitch: demo', r4(C['rp']), 'exec', r4(rp_e), 'tool-frame correction deg', r4(np.degrees(mat_to_rotvec(Rc))))
    else:
        C['Rp'] = np.eye(3)
        C['Rp_exec'] = None
        log('no roll/pitch correction (exec', rp_e, ')')
        if C.get('rp') is not None:
            try:
                C = calibrate_from_demo(S, frames, mdir, D, use_rp=False)
                C['Rp'] = np.eye(3)
                C['Rp_exec'] = None
            except Exception:
                log('recalibration failed', traceback.format_exc()[-300:])
    if not transport(rb, S, D, dyaw, Rc):
        log('transport aborted')
        return
    R_f = rz(dyaw) @ rotvec_to_mat(S[-1, 3:6])
    if Rc is not None:
        R_f = R_f @ Rc
    al_s = C['al_contact'] - 0.012
    corr, gap = align_at_standoff(rb, S, u, R_f, C, pl, al_s)
    if gap is not None:
        C['al_contact_exec'] = along(rb, S, u) + gap
    log('alignment corr', r4(corr), 'al_contact_exec', C.get('al_contact_exec'), 'step', rb.meta.get('step_id'))
    res = 'fail'
    for attempt in range(4):
        res = insert_v5(rb, S, u, R_f, corr, C, attempt)
        log('attempt', attempt, 'result', res, 'step', rb.meta.get('step_id'), 'success', getattr(rb, 'success', False))
        if res != 'fail' or getattr(rb, 'success', False) or not rb.budget_ok(120):
            break
        # back off to the standoff gently, re-measure the peg in hand, realign and retry
        a_now = along(rb, S, u)
        for k in range(1, 6):
            rb.goto(S[-1, :3] + corr + u * (a_now - 0.0015 * k), R_f, 1.0)
        rb.line(standoff_pose(S, u, al_s, corr), R_f, 1.0, step_m=0.003, tol_p=0.0008, max_extra=10)
        try:
            m3, arr3 = rb.observe(images=True)
            pl3 = peg_line(m3, arr3[('wrist', 'depth')])
            log('retry peg line', None if pl3 is None else {k: r4(v) for k, v in pl3.items()})
            if pl3 is not None and 0.016 < pl3['width'] < 0.024 and pl3['xmax'] > 0.06:
                pl = pl3
        except Exception:
            log('retry peg measure failed', traceback.format_exc()[-300:])
        corr2, gap2 = align_at_standoff(rb, S, u, R_f, C, pl, al_s, corr0=corr)
        if gap2 is not None:
            corr = corr2
            C['al_contact_exec'] = along(rb, S, u) + gap2
        log('realign corr', r4(corr), 'al_contact_exec', C.get('al_contact_exec'), 'step', rb.meta.get('step_id'))
    log('done res', res, 'success', getattr(rb, 'success', False), 'ended', rb.ended, 'steps', rb.steps,
        'remaining', rb.remaining, 'state', r4(rb.state))


def main(ctx):
    global T0
    T0 = time.time()
    try:
        run(ctx)
    except Exception:
        log('FATAL', traceback.format_exc())
