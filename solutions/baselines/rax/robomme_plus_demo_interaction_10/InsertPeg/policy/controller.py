"""InsertPeg controller v1: video-plan -> wrist inspection of hole -> video grasp -> in-hand measure -> insert."""
import os, sys, time, json, traceback
sys.dont_write_bytecode = True
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from track import Robot, log, meta
from demo import load_manifest
from rot import aa2R, R2aa, rot_err, yaw_of
from cam import backproject, cam_model
from imgs import decode
from hole import find_hole, inspect_pose, front_scene, CAM_OFF
from inhand import peg_in_hand
import kin
OUT = '/workspace/output'
PEG_HALF_H = 0.01

DEV = os.environ.get('PEGTRACK_DEV') == '1'
def save_img(name, img):
    if not DEV: return
    try:
        os.makedirs(OUT + '/img', exist_ok=True); cv2.imwrite(f'{OUT}/img/{name}.png', img)
    except Exception: pass

class QTrack:
    """joint-space estimate for reachability checks"""
    def __init__(self): self.q = kin.Q_REST.copy()
    def update(self, s):
        q, ok, m = kin.ik(s[:3], aa2R(s[3:6]), self.q, iters=80)
        if ok: self.q = q
        return ok
    def check(self, s, p1, aa1, n=12, margin=0.05):
        p0, R0 = kin.fk(self.q)
        ok, q, mm = kin.path_ok(self.q, p0, R0, np.asarray(p1), aa2R(aa1), n=n, margin=margin)
        return ok, mm

def observe_imgs(rb):
    rb.observe(); return decode(rb.raw, rb.m)

def plan(rb, im0):
    m0 = rb.m
    S, path, man = load_manifest(m0, log)
    if S is None: raise RuntimeError('no video manifest')
    S = np.array(S)
    f = S[:, 6] + S[:, 7]
    ic = int(np.argmax(f < f[0] - 0.006))
    box, pegs, pw = front_scene(m0, im0[('front', 'depth')])
    if box is None: raise RuntimeError('no box')
    q = S[-1, :2] - box['c']; a_end = float(q @ box['L']); s = 1 if a_end > 0 else -1
    log('plan: box c', np.round(box['c'], 4), 'L', np.round(box['L'], 3), 'wh', np.round(box['wh'], 3), 'ztop', round(box['ztop'], 4))
    log('plan: side', s, 'video along_end', round(a_end, 4), 'grasp idx', ic, 'grasp', np.round(S[ic], 4))
    # did the grasped peg move between video frame 0 and now? compare with video frame-0 depth
    grasp = S[ic].copy()
    try:
        fs = (m0.get('frame_sequence') or {})
        pat = fs.get('frame_path_pattern')
        p0 = pat.format(frame_index=0, camera='front', kind='depth')
        if not os.path.isabs(p0): p0 = os.path.join('/workspace', p0)
        d0 = cv2.imread(p0, -1).astype(float) / 1000.0
        K, R, t = cam_model(man['frames'][0] if man and 'camera_poses' in man['frames'][0] else m0, 'front')
        pw0 = backproject(d0, K, R, t, off=0.0)
        import perception as P
        box0, pegs0 = P.parse_scene(pw0)
        # peg under grasp in frame0
        g0 = min(pegs0, key=lambda g: np.linalg.norm(g['c'] - grasp[:2])) if pegs0 else None
        if g0 is not None and pegs:
            g1 = min(pegs, key=lambda g: np.linalg.norm(g['c'] - g0['c']))
            dc = g1['c'] - g0['c']
            da = np.arctan2(g1['ax'][1], g1['ax'][0]) - np.arctan2(g0['ax'][1], g0['ax'][0])
            da = (da + np.pi / 2) % np.pi - np.pi / 2
            log('plan: grasp peg frame0', np.round(g0['c'], 4), 'now', np.round(g1['c'], 4), 'dc', np.round(dc, 4), 'da', round(da, 3))
            if np.linalg.norm(dc) > 0.004 or abs(da) > 0.05:
                if np.linalg.norm(dc) < 0.08:
                    c2, s2 = np.cos(da), np.sin(da)
                    r = grasp[:2] - g0['c']; r = np.array([c2 * r[0] - s2 * r[1], s2 * r[0] + c2 * r[1]])
                    grasp[:2] = g1['c'] + r
                    Rg = aa2R(grasp[3:6]); Rz = np.array([[c2, -s2, 0], [s2, c2, 0], [0, 0, 1]])
                    grasp[3:6] = R2aa(Rz @ Rg)
                    log('plan: peg moved -> adjusted grasp', np.round(grasp, 4))
        if box0 is not None:
            log('plan: box frame0', np.round(box0['c'], 4), 'now', np.round(box['c'], 4))
    except Exception as e:
        log('plan: frame0 check failed', repr(e)[:200])
    head = None
    try:
        gp = min(pegs, key=lambda g: np.linalg.norm(g['c'] - grasp[:2]))
        ax = np.array([gp['ax'][0], gp['ax'][1], 0.]); ax /= np.linalg.norm(ax)
        Rg = aa2R(grasp[3:6]); Rf = aa2R(S[-1][3:6])
        best = None
        for sg in (1, -1):
            e = np.array([gp['c'][0], gp['c'][1], PEG_HALF_H]) + sg * 0.05 * ax
            r = Rg.T @ (e - grasp[:3])
            wf = S[-1][:3] + Rf @ r
            alf = s * float((wf[:2] - box['c']) @ box['L'])
            if best is None or alf < best[0]: best = (alf, r)
        head = dict(r=best[1], h=float(abs(best[1] @ (Rg.T @ ax))), along_final=best[0])
        log('plan: head in tool frame', np.round(best[1], 4), 'h', round(head['h'], 4), 'head along at video end', round(best[0], 4))
    except Exception as e:
        log('plan: head calc failed', repr(e)[:200])
    return dict(S=S, ic=ic, box=box, s=s, a_end=a_end, grasp=grasp, final=S[-1].copy(), head=head)

HOME_P = np.array([-0.06, 0.0, 0.30]); HOME_AA = R2aa(np.diag([1., -1., -1.]))

def chain_ok(q, poses, margin=0.05):
    """simulate a chain of straight pose segments from joint state q"""
    p0, R0 = kin.fk(q); mm = 9.0
    for (p1, aa1, n) in poses:
        R1 = aa2R(aa1)
        ok, q, m = kin.path_ok(q, p0, R0, np.asarray(p1, float), R1, n=n, margin=margin)
        mm = min(mm, m)
        if not ok: return False, mm, q
        p0, R0 = np.asarray(p1, float), R1
    return True, mm, q

def inspect(rb, qt, P):
    box, s = P['box'], P['s']; g = P['grasp']
    ab = g[:3].copy(); ab[2] = 0.15
    cands = []
    for side in (s, -s):
        for th, D in ((45, 0.14), (50, 0.16), (40, 0.15), (55, 0.17)):
            p, aa, F = inspect_pose(box, side, theta=np.deg2rad(th), D=D, flip=True)
            hi = p.copy(); hi[2] = max(p[2] + 0.06, 0.2)
            ok, mm, _ = chain_ok(qt.q, [(hi, aa, 14), (p, aa, 6), (hi, aa, 6), (HOME_P, HOME_AA, 14), (ab, g[3:6], 16), (g[:3], g[3:6], 6)])
            log('inspect cand', side, th, D, ok, round(mm, 3))
            if ok: cands.append((side, th, D, p, aa, hi))
    tried = 0
    for side, th, D, p, aa, hi in cands:
        if tried >= 2: break
        tried += 1
        log('inspect: going', side, th, D, 'p', np.round(p, 3))
        rb.goto(hi, aa, -1, tol=0.01, rtol=0.04, maxn=45)
        if rb.last_motion_error or rb.ended: return None
        rb.goto(p, aa, -1, tol=0.003, rtol=0.02, maxn=30, vmax=0.6)
        if rb.last_motion_error or rb.ended: return None
        rb.hold(-1, 2)
        im = observe_imgs(rb); qt.update(rb.state)
        save_img(f'insp_{side}_{th}', im.get(('wrist', 'rgb')))
        if DEV:
          try:
            np.save(f'{OUT}/img/insp_{side}_{th}_depth.npy', im[('wrist', 'depth')])
            json.dump(rb.m, open(f'{OUT}/img/insp_{side}_{th}_meta.json', 'w'))
            json.dump({k: (np.asarray(v).tolist() if hasattr(v, '__len__') else v) for k, v in box.items()}, open(f'{OUT}/img/box.json', 'w'))
          except Exception as e: log('save fail', repr(e)[:100])
        h = find_hole(rb.m, im[('wrist', 'depth')], box, side, log=log)
        rb.goto(hi, aa, -1, tol=0.01, rtol=0.04, maxn=20)
        if h is not None:
            try:
                vis = im[('wrist', 'rgb')].copy(); vis[h['face']] = (vis[h['face']] * 0.5).astype(np.uint8); vis[h['mask']] = (0, 0, 255)
                save_img(f'insp_vis_{side}_{th}', vis)
            except Exception: pass
            ok = 0.015 < h['width_perp'] < 0.03 and 0.01 < h['width_z'] < 0.03
            if ok:
                h['side'] = side; return h
            log('inspect: implausible hole', round(h['width_perp'], 4), round(h['width_z'], 4))
    return None

def grasp(rb, qt, P):
    g = P['grasp']; aa = g[3:6]
    above = g[:3].copy(); above[2] = 0.15
    rb.goto(above, aa, -1, tol=0.006, rtol=0.03, maxn=70)
    if rb.ended: return False
    pre = g[:3].copy(); pre[2] = g[2] + 0.04
    rb.goto(pre, aa, -1, tol=0.003, rtol=0.02, maxn=30)
    rb.goto(g[:3], aa, -1, tol=0.0015, rtol=0.015, maxn=40, vmax=0.4)
    log('grasp: at', np.round(rb.state, 4), 'err', np.round(g[:3] - rb.state[:3], 4))
    prev = None
    for k in range(20):
        rb.step([rb.row_to(g[:3], aa, 1)])
        fw = rb.state[6] + rb.state[7]
        if k > 5 and prev is not None and abs(fw - prev) < 2e-4: break
        prev = fw
    fw = rb.state[6] + rb.state[7]
    log('grasp: fingers', np.round(rb.state[6:8], 4))
    return 0.006 < fw < 0.036

def run(ctx):
    t0 = time.time()
    rb = Robot(ctx); qt = QTrack()
    im0 = observe_imgs(rb)
    log('start', np.round(rb.state, 4), rb.m.get('episode_limits'))
    P = plan(rb, im0)
    box, s = P['box'], P['s']; L = np.array(box['L']); Pp = np.array([-L[1], L[0]])
    # 1. inspect the hole
    H = inspect(rb, qt, P)
    log('hole', None if H is None else {k: round(v, 4) for k, v in H.items() if isinstance(v, float)}, 'steps', rb.step_id)
    # back to home before grasping (keeps the joint path of the video grasp)
    rb.goto(HOME_P, HOME_AA, -1, tol=0.02, rtol=0.08, maxn=40)
    qt.update(rb.state)
    # 2. grasp
    ok = grasp(rb, qt, P)
    if not ok: log('grasp failed?')
    zg = rb.state[2]
    lift = rb.state[:3].copy(); lift[2] = 0.12
    rb.goto(lift, rb.state[3:6], 1, tol=0.005, maxn=30, vmax=0.5)
    im = observe_imgs(rb)
    ih = peg_in_hand(rb.m, im[('wrist', 'depth')], log=log)
    save_img('inhand', im.get(('wrist', 'rgb')))
    # 3. insertion geometry
    Rf_video = aa2R(P['final'][3:6])
    Rf = Rf_video
    if ih is not None and abs(ih['y']) < 0.008:
        # tool x axis direction in world for the video final orientation; peg dir = Rf @ (cos phi, sin phi, 0)
        phi = ih['yaw']
        pd = Rf_video @ np.array([np.cos(phi), np.sin(phi), 0.])
        # desired peg dir: +/- L (same sign as video's)
        want = np.array([L[0], L[1], 0.]) * np.sign(pd[:2] @ L)
        dyaw = np.arctan2(want[1], want[0]) - np.arctan2(pd[1], pd[0])
        dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
        log('insert: video final yaw misalignment after in-hand correction', round(dyaw, 4))
        if abs(dyaw) < 0.1:
            c, s_ = np.cos(dyaw), np.sin(dyaw)
            Rf = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ Rf_video
        off_t = np.array([0., ih['y'], -(PEG_HALF_H - zg)])
    else:
        off_t = np.array([0., 0., -(PEG_HALF_H - zg)])
    aaf = R2aa(Rf)
    off_w = Rf @ off_t   # peg axis point relative to tcp, world
    if H is not None:
        hole_perp, hole_z = H['perp'], H['z']
    else:
        # fallback: use the video's own final pose (hole unknown)
        v = P['final'][:3] + off_w
        hole_perp = float((v[:2] - box['c']) @ Pp); hole_z = float(v[2])
        log('insert: no hole measurement, using video pose')
    a_fin = abs(P['a_end'])
    def tcp_at(along):
        pt = np.array([box['c'][0], box['c'][1], 0.]) + s * along * np.array([L[0], L[1], 0.]) + hole_perp * np.array([Pp[0], Pp[1], 0.])
        pt[2] = hole_z
        return pt - off_w
    log('insert: hole perp', round(hole_perp, 4), 'z', round(hole_z, 4), 'off_w', np.round(off_w, 4), 'target end', np.round(tcp_at(a_fin), 4),
        'video end', np.round(P['final'][:3], 4))
    a_face = H['along_face'] if H is not None else box['wh'][0] / 2
    hh = P['head']['h'] if P.get('head') else None
    if ih is not None and ih.get('xr') and hh is not None:
        log('insert: head dist plan', round(hh, 4), 'inhand xr hi', round(ih['xr'][1], 4))
    a_con = a_face + hh if (hh is not None and a_face + hh > a_fin + 0.01) else a_fin + 0.035
    log('insert: predicted contact tcp along', round(a_con, 4), 'a_fin', round(a_fin, 4))
    pre = tcp_at(a_con + 0.07)
    # carry: replay the expert's own post-grasp path (same grasp -> same joint path), slow rotation
    S = P['S']; zf = S[-1][2]; ic = P['ic']
    j0 = ic + int(np.argmax(S[ic:, 2] > 0.12)) if np.any(S[ic:, 2] > 0.12) else ic
    jp = None
    for j in range(j0, len(S)):
        if abs(S[j][2] - zf) < 0.004 and s * float((S[j][:2] - box['c']) @ L) > a_fin + 0.03: jp = j; break
    if jp is None: jp = len(S) - 1
    log('carry: replay video frames', j0, '->', jp, 'pre-insert video', np.round(S[jp][:3], 4))
    last = rb.state[:3].copy(); lastaa = rb.state[3:6].copy()
    for j in list(range(j0, jp, 4)) + [jp]:
        w = S[j]
        if np.linalg.norm(w[:3] - last) < 0.008 and np.linalg.norm(rot_err(lastaa, w[3:6])) < 0.05 and j != jp: continue
        rb.goto(w[:3], w[3:6], 1, tol=0.01, rtol=0.04, maxn=10, vmax=0.5, rmax=0.25)
        last = w[:3].copy(); lastaa = w[3:6].copy()
        if rb.ended or rb.last_motion_error: break
        if rb.state[6] + rb.state[7] < 0.004: log('carry: PEG LOST', np.round(rb.state, 4)); break
    # rise above the pre-insert to avoid hitting the box when shifting laterally
    hov = pre.copy(); hov[2] = max(pre[2], rb.state[2])
    rb.goto(hov, aaf, 1, tol=0.003, rtol=0.015, maxn=40, vmax=0.4, rmax=0.25)
    rb.goto(pre, aaf, 1, tol=0.0015, rtol=0.01, maxn=50, vmax=0.4, rmax=0.25)
    near = tcp_at(a_con + 0.012)
    rb.goto(near, aaf, 1, tol=0.0006, rtol=0.006, maxn=40, vmax=0.5)
    log('insert: near face', np.round(rb.state, 4), 'err', np.round(near - rb.state[:3], 4), 'steps', rb.step_id)
    def cur_along(): return float(s * ((rb.state[:2] - box['c']) @ L))
    def lat_err(o=(0., 0.)):
        v = rb.state[:3] + off_w
        return float((v[:2] - box['c']) @ Pp - hole_perp - o[0]), float(v[2] - hole_z - o[1])
    def tcp_at_o(along, o):
        return tcp_at(along) + o[0] * np.array([Pp[0], Pp[1], 0.]) + np.array([0., 0., o[1]])
    def advance(o, lead, limit, nmax, stall_n):
        """advance along -s*L with lateral offset o until along<limit or stall; returns along reached"""
        best = cur_along(); st = 0
        for k in range(nmax):
            if rb.ended or rb.success: break
            al = cur_along()
            if al <= limit: break
            rb.step([rb.row_to(tcp_at_o(max(limit - 0.002, al - lead), o), aaf, 1, vmax=0.4, kp=2.0)])
            al2 = cur_along()
            if al2 < best - 0.0005: best = al2; st = 0
            else: st += 1
            if st >= stall_n: break
        return cur_along()
    # first approach: gentle lead
    al = advance((0., 0.), 0.0015, a_fin - 0.003, 40, 4)
    a_c = al
    log('insert: first contact/along', round(al, 4), 'lat err', np.round(lat_err(), 4), 'steps', rb.step_id)
    inside = al < a_con - 0.006 or al <= a_fin
    if not inside and al > a_con + 0.015:
        log('insert: contact far before predicted face (obstacle?)')
    if not inside:
        # probe search around the estimate: back off, move laterally, advance gently
        pts = []
        for r in np.arange(0.0007, 0.0036, 0.0007):
            nk = max(6, int(round(2 * np.pi * r / 0.0007)))
            for k in range(nk):
                a = 2 * np.pi * k / nk + r * 900
                pts.append((r * np.cos(a), r * np.sin(a)))
        for o in pts:
            if rb.ended or rb.success or rb.step_id > 700: break
            back = tcp_at_o(a_c + 0.002, o)
            rb.goto(back, aaf, 1, tol=0.0005, rtol=0.006, maxn=6, vmax=0.3)
            al = advance(o, 0.0015, a_fin - 0.003, 8, 2)
            if al < a_c - 0.003:
                log('insert: probe entered at offset', np.round(o, 4), 'along', round(al, 4), 'steps', rb.step_id)
                hole_perp += o[0]; hole_z += o[1]; inside = True; break
        if not inside:
            log('insert: probe search failed', 'steps', rb.step_id)
    if inside and not rb.success:
        al = advance((0., 0.), 0.003, a_fin - 0.003, 120, 15)
        log('insert: pushed to', round(al, 4), 'target', round(a_fin, 4), 'lat', np.round(lat_err(), 4), 'success', rb.success, 'steps', rb.step_id)
        if not rb.success and not rb.ended:
            for k in range(3):
                al = advance((0., 0.), 0.005, a_fin - 0.008, 30, 10)
                if rb.success: break
    log('insert: end along', round(cur_along(), 4), 'target', round(a_fin, 4), 'success', rb.success, 'ended', rb.ended, 'steps', rb.step_id)
    if not rb.ended and not rb.success:
        rb.hold(1, 5)
    log('done success', rb.success, 'ended', rb.ended, 'steps', rb.step_id, 'motion_errors', rb.motion_errors, 'wall', round(time.time() - t0, 1))

def main(ctx):
    try:
        run(ctx)
    except Exception:
        log('EXC', traceback.format_exc())
