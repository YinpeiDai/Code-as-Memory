"""Fast pure-pursuit path follower along a demo reference pose path."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from lib import log

FCFG = dict(chunk=3, kp=2.0, kr=1.5, L_transit=0.05, L_contact=0.02, L_fine=0.01,
            rot_w=0.05, win=60, conv_tol=0.005, conv_rtol=0.06, conv_max=40,
            wait_close_handle=12, wait_close_obj=18, wait_open=8,
            adaptive_grip=True, min_close_handle=6, min_close_obj=10, min_open=5, open_tol=0.012, max_steps=2300,
            grasp_retries=2, min_width=0.008,
            stall_win=8, stall_dist=0.003, back_dist=0.03, max_recov=4,
            track_pairs=((3, 4),), track_chunk=3, track_kp=0.6, track_kr=0.6,
            track_abort=0.045, track_speeds=(1.0, 0.5, 0.5, 0.35))


def seg_kind(t, ev):
    c1, o1, c2, o2, c3, o3, c4, o4, c5 = [int(x) for x in ev[:9]]
    fine = [(c1 - 25, c1), (c2 - 40, c2), (c3 - 25, c3), (c4 - 25, c4), (c5 - 40, c5),
            (c2, c2 + 50), (c5, c5 + 50), (o2 - 30, o2)]
    contact = [(c1, o1), (c3, o3), (c4, o4), (c4 - 75, c4 - 25), (o2 + 25, c3 - 25)]
    for a, b in fine:
        if a <= t < b:
            return 'fine'
    for a, b in contact:
        if a <= t < b:
            return 'contact'
    return 'transit'


def reorient_window(Rs, o, c, a_th=0.08, b_th=0.05):
    a, b = o, c
    for i in range(o, c):
        if (Rs[i] * Rs[o].inv()).magnitude() > a_th:
            a = i
            break
    for i in range(c, o, -1):
        if (Rs[i] * Rs[c].inv()).magnitude() > b_th:
            b = i
            break
    return max(o + 1, a - 8), min(c - 1, b + 5)


def track_seg(rb, P, Rs, act, a, b, cfg, speed=1.0):
    """Demo-timed tracking of P[a..b] with demo-action feedforward. Returns (t, ok); ok=False if the
    robot leaves the path by more than cfg['track_abort'] (arm-configuration trap)."""
    t = a
    u = float(a)
    maxe = 0.0
    maxdev = 0.0
    W = P[a:min(len(P), b + 25)]
    while t < b and not rb.ended:
        e = P[t] - rb.pos
        maxe = max(maxe, float(np.linalg.norm(e)))
        dev = float(np.linalg.norm(W - rb.pos, axis=1).min())
        maxdev = max(maxdev, dev)
        if cfg.get("track_debug"):
            log(f"  trk t={t} e={np.round(e,3)} dev={dev:.3f} pos={np.round(rb.pos,3)}")
        if dev > cfg['track_abort'] and t > a + 6:
            log(f'TRACK ABORT at t={t} dev={dev:.3f} pos={np.round(rb.pos,3)} robot_steps={rb.steps}')
            return t, False
        er = (Rs[t] * Rot.from_matrix(rb.rot).inv()).as_rotvec()
        rows = []
        for i in range(cfg['track_chunk']):
            ti = int(u)
            if ti >= b:
                break
            r = np.array(act[ti], dtype=float).copy() * speed
            r[:3] += cfg['track_kp'] * e / 0.05
            r[3:6] += cfg['track_kr'] * er / 0.5
            r[:6] = np.clip(r[:6], -1, 1)
            r[6] = rb.grip
            rows.append(r)
            u += speed
        if not rows:
            break
        rb.step(rows)
        t = min(b, int(u))
    log(f'track {a}->{b} speed {speed} max_err {maxe:.4f} max_dev {maxdev:.4f} end pos={np.round(rb.pos,3)} des={np.round(P[min(b, len(P)-1)],3)} robot_steps={rb.steps}')
    return t, True


def follow(rb, ref, off, cfg=None, t_start=0, progress=None):
    cfg = dict(FCFG, **(cfg or {}))
    pos, rv, act = ref['pos'], ref['rv'], ref['act']
    ev = [int(x) for x in ref['ev']]
    n = len(act)
    P = np.array([pos[i] + off(i) for i in range(n)])
    Rs = Rot.from_rotvec(rv)
    grip_ref = np.where(act[:, 6] > 0, 1.0, -1.0)
    close_events = set(ev[0::2])
    obj_closes = {ev[2], ev[8]}
    segs = []
    for (oi, ci) in cfg['track_pairs']:
        if ci < len(ev):
            segs.append(reorient_window(Rs, ev[oi], ev[ci]))
    segs = [sg for sg in segs if sg[0] > t_start]
    tau = int(t_start)
    rb.grip = grip_ref[min(tau, n - 1)]
    nsteps = 0
    ei = 0
    while ei < len(ev) and ev[ei] <= tau:
        ei += 1
    stall = 0
    hist = []
    recov = 0
    nudge = np.zeros(3)
    NUDGES = [np.array([0, 0, -0.004]), np.array([0, 0, -0.008]), np.array([0, 0, 0.004]), np.zeros(3)]
    last_ev = ev[ei - 1] if ei > 0 else 0
    while tau < n - 1 and not rb.ended and rb.steps < cfg['max_steps']:
        nxt = ev[ei:]
        g = nxt[0] if nxt else n - 1
        seg = segs[0] if segs else None
        if seg is not None and tau < seg[0] < g:
            g = seg[0]
        else:
            seg = None
        tau = min(tau, g)
        # project robot onto path window [tau, min(g, tau+win)]
        hi = min(g, tau + cfg['win'])
        Rcur = Rot.from_matrix(rb.rot)
        idx = np.arange(tau, hi + 1)
        dpos = np.linalg.norm(P[idx] - rb.pos, axis=1)
        drot = (Rs[idx] * Rcur.inv()).magnitude()
        d = dpos + cfg['rot_w'] * drot
        tau = int(idx[np.argmin(d)])
        kind = seg_kind(tau, ev)
        L = cfg['L_' + kind]
        # carrot: first index ahead whose combined distance from robot >= L (capped at g)
        ahead = np.arange(tau, min(g, tau + cfg['win']) + 1)
        da = np.linalg.norm(P[ahead] - rb.pos, axis=1) + cfg['rot_w'] * (Rs[ahead] * Rcur.inv()).magnitude()
        far = np.where(da >= L)[0]
        j = int(ahead[far[0]]) if len(far) else int(ahead[-1])
        e = P[j] + nudge - rb.pos
        er = (Rs[j] * Rcur.inv()).as_rotvec()
        a = np.zeros(7)
        a[:3] = np.clip(cfg['kp'] * e / 0.05, -1, 1)
        a[3:6] = np.clip(cfg['kr'] * er / 0.5, -1, 1)
        a[6] = rb.grip
        k = cfg['chunk']
        rb.step([a] * k)
        nsteps += k
        hist.append(rb.pos.copy())
        W = cfg['stall_win']
        stalled = (len(hist) >= W and np.linalg.norm(hist[-1] - hist[-W]) < cfg['stall_dist']
                   and np.linalg.norm(e) > 0.008 and not rb.ended)
        if stalled and recov >= cfg['max_recov']:
            log(f'ABORT follow: stalled after {recov} recoveries at tau {tau} pos={np.round(rb.pos,3)}')
            break
        if stalled:
            back = max(last_ev + 1, tau - (20 + 15 * recov))
            while back > last_ev + 1 and np.linalg.norm(P[back] - rb.pos) < cfg['back_dist']:
                back -= 1
            nudge = NUDGES[recov % len(NUDGES)]
            log(f'STALL at tau {tau} pos={np.round(rb.pos,3)} target={np.round(P[j],3)}; back to {back} nudge {nudge} (recov {recov+1})')
            recov += 1
            rb.move_to(P[back] + nudge, R=Rs[back].as_matrix(), tol=0.005, rtol=0.06, max_steps=50, vmax=0.5, chunk=2, gain=2.0)
            tau = back
            hist = []
            continue
        if progress:
            progress(tau, nsteps)
        stall = stall + 1 if (nxt and j >= g) else 0
        if seg is not None and j >= g and (np.linalg.norm(P[g] - rb.pos) < 0.02 or stall > 15):
            stall = 0
            ok = False
            for ps in (cfg.get('probe_speeds') or []):
                if rb.ended:
                    break
                okm = rb.move_to(P[g], R=Rs[g].as_matrix(), tol=0.006, rtol=0.05, max_steps=60, vmax=0.5, chunk=2, gain=2.0)
                if not okm:
                    rb.move_to(rb.pos + np.array([0, 0, 0.08]), R=Rs[g].as_matrix(), tol=0.01, rtol=0.1, max_steps=30, vmax=0.5, chunk=2, gain=2.0)
                    okm = rb.move_to(P[g], R=Rs[g].as_matrix(), tol=0.006, rtol=0.05, max_steps=60, vmax=0.5, chunk=2, gain=2.0)
                s0 = rb.steps
                _, pok = track_seg(rb, P, Rs, act, seg[0], seg[1], cfg, speed=ps)
                endd = float(np.linalg.norm(P[seg[1]] - rb.pos))
                log(f'PROBE speed {ps} start_ok {okm} ok {pok} end_err {endd:.3f} steps {rb.steps - s0} robot_steps={rb.steps}')
            for attempt, spd in enumerate(cfg['track_speeds']):
                rb.move_to(P[g], R=Rs[g].as_matrix(), tol=0.006, rtol=0.05, max_steps=40 if attempt else 30,
                           vmax=0.5, chunk=2, gain=2.0)
                tau, ok = track_seg(rb, P, Rs, act, seg[0], seg[1], cfg, speed=spd)
                if ok or rb.ended:
                    break
            if not ok:
                tau = seg[0]
            segs.pop(0)
            hist = []
            continue
        if nxt and j >= g and (np.linalg.norm(P[g] - rb.pos) < 0.02 or stall > 15):
            stall = 0
            Rdes = Rs[g].as_matrix()
            is_close = g in close_events
            rb.move_to(P[g], R=Rdes, tol=cfg['conv_tol'] if is_close else cfg['open_tol'], rtol=cfg['conv_rtol'], max_steps=cfg['conv_max'],
                       vmax=0.5, chunk=2, gain=2.0)
            newg = grip_ref[g]
            w = (cfg['wait_close_obj'] if g in obj_closes else cfg['wait_close_handle']) if g in close_events else cfg['wait_open']
            if cfg.get('adaptive_grip', False):
                wmin = (cfg['min_close_obj'] if g in obj_closes else cfg['min_close_handle']) if g in close_events else cfg['min_open']
                nsteps += rb.grip_adaptive(newg, wmin, w)
            else:
                rb.set_grip(newg, n=w)
                nsteps += w
            log(f'event@{g} grip={newg:+.0f} pos={np.round(rb.pos,3)} des={np.round(P[g],3)} fingers={np.round(rb.obs.fingers,4)} robot_steps={rb.steps}')
            if newg > 0:
                for attempt in range(cfg['grasp_retries']):
                    width = float(rb.obs.fingers[0] - rb.obs.fingers[1])
                    if width > cfg['min_width'] or rb.ended:
                        break
                    log(f'GRASP MISS at event {g} width {width:.4f}; retry {attempt+1}')
                    rb.set_grip(-1, n=cfg['wait_open'])
                    rb.move_to(P[g], R=Rdes, tol=0.003, rtol=0.04, max_steps=60, vmax=0.4, chunk=2, gain=2.0)
                    rb.set_grip(1, n=w)
                    log(f'retry close pos={np.round(rb.pos,3)} fingers={np.round(rb.obs.fingers,4)}')
            ei += 1
            last_ev = g
            recov = 0
            nudge = np.zeros(3)
            hist = []
            tau = g + 1
        elif not nxt and j >= n - 1 and np.linalg.norm(P[n - 1] - rb.pos) < 0.01:
            break
    return tau, nsteps
