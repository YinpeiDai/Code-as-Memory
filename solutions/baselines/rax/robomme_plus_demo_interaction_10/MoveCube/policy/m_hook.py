"""Hook method: grasp hook tool, drop its U-shaped head around the cube (cross-bar on the far side), pull to target."""
import math
import numpy as np
from skills import *
from m_poke import pick_tool, travel_height, TRAVEL_Z


def head_model(t):
    """Pocket geometry in the tool frame (a along shaft from handle centre, q perpendicular)."""
    mu, d = t['handle_xy'], t['dir']; n = np.array([-d[1], d[0]])
    H = t['head_pts'][:, :2] - mu
    a = H @ d; q = H @ n
    amax = np.percentile(a, 98)
    tine = a < amax - 0.022
    qs = np.sort(q[tine]) if tine.sum() > 5 else np.sort(q)
    gaps = np.diff(qs)
    i = int(np.argmax(gaps)) if len(gaps) else 0
    if len(gaps) and gaps[i] > 0.025:
        qlo, qhi = qs[i], qs[i + 1]
    else:
        qlo, qhi = q.min(), q.max()
    bar = (a > amax - 0.012) & (q > qlo) & (q < qhi)
    a_inner = float(np.percentile(a[bar], 10)) if bar.sum() > 3 else float(amax - 0.008)
    return dict(qlo=float(qlo), qhi=float(qhi), qc=float(0.5 * (qlo + qhi)), width=float(qhi - qlo), a_inner=a_inner,
                amax=float(amax), tine_depth=float(amax - a[tine].min()) if tine.sum() else 0.0)


def pocket_l(held, gap=0.010):
    """Desired cube-centre position in the EE yaw frame (cube against the cross-bar, centred between tines)."""
    hm = held['hm']; dl = held['dl']; nl = np.array([-dl[1], dl[0]])
    return held['g_l'] + dl * (hm['a_inner'] - 0.02 - gap) + nl * hm['qc']


def R2(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def remodel(sk, held, log, tag=''):
    """Re-measure the held hook head and re-express the pocket in the EE frame. Returns True if updated."""
    try:
        ee = sk.rb.obs.pos.copy(); yaw = sk.current_yaw()
        Rw = Rz(yaw)[:2, :2]
        pred = ee[:2] + Rw @ held['head_l']
        Hm = sk.measure_head(pred, 'hook')
        if Hm is None or len(Hm) < 15:
            log(f'remodel{tag}: head not seen'); return False
        c1 = Hm[:, :2].mean(0)
        hl1 = Rw.T @ (c1 - ee[:2])
        rot = wrap(ang(hl1) - ang(held['head_l']))
        if abs(rot) > 0.25:
            log(f'remodel{tag}: implausible rotation {rot:.3f}'); return False
        dl_new = R2(rot) @ held['dl']
        hm2 = head_model(dict(handle_xy=ee[:2], dir=Rw @ dl_new, head_pts=Hm))
        old = pocket_l(held)
        if not (0.045 < hm2['width'] < 0.09 and abs(hm2['width'] - held['hm']['width']) < 0.02):
            log(f'remodel{tag}: width {hm2["width"]:.3f} vs {held["hm"]["width"]:.3f} rejected; rotation only')
            held['g_l'] = R2(rot) @ held['g_l']; held['dl'] = dl_new; held['head_l'] = hl1
        else:
            held.update(g_l=np.zeros(2), dl=dl_new, hm=hm2, head_l=hl1)
        new = pocket_l(held)
        log(f'remodel{tag}: rot {rot:.3f} width {held["hm"]["width"]:.3f} pocket_l {old.round(3)} -> {new.round(3)} (shift {np.linalg.norm(new - old):.3f})')
        return True
    except Exception as e:
        log(f'remodel{tag} failed {e!r}'); return False


def plan_hook(sk, res, held, cube, tgt, gap=0.010, cur_yaw=None):
    """Return list of candidate (score, yaw, ee0, ee1)."""
    hm = held['hm']; dl = held['dl']; nl = np.array([-dl[1], dl[0]])
    u = unit(tgt - cube); D = np.linalg.norm(tgt - cube)
    # cube centre in the EE frame when placed
    pc_l = pocket_l(held, gap)
    cur_yaw = sk.yaw if cur_yaw is None else cur_yaw
    Q = obstacle_points(res, exclude_xy=[cube], excl_r=0.035, zmin=0.03)
    out = []
    for a in [0.0, 0.12, -0.12, 0.25, -0.25, 0.38, -0.38]:
        th = ang(-u) + a
        y0 = th - ang(dl)
        for k in (-1, 0, 1):
            yaw = best_yaw(y0, cur_yaw, 2 * math.pi) + 2 * math.pi * k
            ee0 = cube - Rz(yaw)[:2, :2] @ pc_l
            pull = D + gap
            ee1 = ee0 + u * pull
            zp = held['grasp_z'] + 0.004
            ok = (pose_ok([*ee0, zp], yaw, q4min=-3.0) and pose_ok([*ee1, zp], yaw, q4min=-3.04)
                  and pose_ok([*ee0, TRAVEL_Z], yaw, q4min=-3.0) and abs(q7_est(sk.rb.obs.pos, yaw)) < 2.7)
            if not ok:
                continue
            head_c = ee0 + Rz(yaw)[:2, :2] @ (held['g_l'] + dl * hm['amax'])
            clr = min(seg_clearance(Q, ee0, head_c), seg_clearance(Q, ee1, ee1 + (head_c - ee0)))
            score = min(clr, 0.03) - 0.02 * abs(a) - 0.002 * abs(yaw - cur_yaw) - (0.05 if clr < 0.008 else 0)
            out.append((score, yaw, ee0, ee1, clr, a))
    out.sort(key=lambda x: -x[0])
    return out


def grasp_hook(sk, res, log):
    t = pick_tool(res, 'hook')
    if t is None or 'head_pts' not in t:
        log('no hook tool'); return None
    hm = head_model(t)
    log(f'hook head model {hm}')
    for attempt in range(2):
        w, gpos, gyaw = sk.grasp_handle(t)
        if 0.006 < w < 0.022:
            break
        log('hook grasp failed; retry'); sk.gripper(OPEN, 10); sk.lift(0.15)
        res = sk.scene(); t = pick_tool(res, 'hook')
        if t is None:
            return None
        hm = head_model(t)
    else:
        return None
    # tool geometry in the EE yaw frame
    Rinv = Rz(-gyaw)[:2, :2]
    g_l = Rinv @ (t['handle_xy'] - gpos[:2])
    dl = Rinv @ t['dir']
    sk.lift(0.10, speed=0.008)
    held = dict(tool=t, hm=hm, g_l=g_l, dl=dl, grasp_z=gpos[2], gyaw=gyaw,
                head_l=Rinv @ (np.asarray(t['head_xy']) - gpos[:2]))
    sk.rb.hold(4)
    remodel(sk, held, log, ' lifted')
    return held


def do_hook(sk, res, log, iters=4, practice=False):
    held = grasp_hook(sk, res, log)
    if held is None:
        return False
    tgt = np.asarray(res['target']['xy']); cube = np.asarray(res['cube']['xy'])
    for it in range(iters):
        if sk.rb.ended:
            return True
        if float(sk.rb.obs.grip.mean()) < 0.004:
            log('tool lost (gripper closed on nothing); abort'); return False
        D = np.linalg.norm(tgt - cube)
        log(f'hook iter {it}: cube {cube.round(3)} target {tgt.round(3)} dist {D:.3f}')
        if D < 0.008:
            break
        plans = plan_hook(sk, res, held, cube, tgt)
        if not plans and practice and it == 0:
            for k in range(16):
                th = 2 * math.pi * k / 16
                t2 = cube + 0.12 * np.array([math.cos(th), math.sin(th)])
                p2 = plan_hook(sk, res, held, cube, t2)
                if p2 and (not plans or p2[0][0] > plans[0][0]):
                    plans = p2; tgt = t2
            log(f'PRACTICE target {tgt.round(3)}')
        if not plans:
            log('no feasible hook plan'); return False
        score, yaw, ee0, ee1, clr, a = plans[0]
        u = unit(tgt - cube)
        if it > 0 and clr < 0.008:
            log('re-plan has no clearance; stop'); return False
        log(f'hook plan yaw {yaw:.2f} a {a:.2f} clr {clr:.3f} ee0 {ee0.round(3)} ee1 {ee1.round(3)} score {score:.3f}')
        zp = held['grasp_z'] + 0.004
        ee = sk.rb.obs.pos[:2]
        tz = travel_height(res, [ee, ee0], 0.4, held_seg=(ee, ee + Rz(sk.current_yaw())[:2, :2] @ (held['g_l'] + held['dl'] * 0.3)))
        tz = min(tz, 0.16)
        sk.lift(tz, speed=0.008)
        sk.rotate_to(yaw)
        sk.goto([ee0[0], ee0[1], tz], speed=0.012, tol=0.006)
        zh = zp + 0.05
        sk.goto([ee0[0], ee0[1], zh], speed=0.008, tol=0.004)
        # closed-loop pocket alignment at hover from the observed head
        for k in range(3):
            sk.rb.hold(4)
            if not remodel(sk, held, log, f' hover{k}'):
                break
            ee = sk.rb.obs.pos.copy()
            pocket = ee[:2] + Rz(sk.current_yaw())[:2, :2] @ pocket_l(held)
            dlt = cube - pocket
            log(f'hover{k}: pocket {pocket.round(3)} cube {cube.round(3)} correction {dlt.round(4)}')
            if np.linalg.norm(dlt) > 0.05:
                log('correction too large; ignored'); break
            if np.linalg.norm(dlt) < 0.003:
                break
            sk.goto([ee[0] + dlt[0], ee[1] + dlt[1], zh], speed=0.004, tol=0.002, max_steps=40)
        e0 = sk.rb.obs.pos[:2].copy()
        ee1 = e0 + u * (D + 0.010)
        if not pose_ok([*ee1, zp], sk.yaw, q4min=-3.05):
            log('WARNING corrected pull end near limits')
        sk.goto([e0[0], e0[1], zp], speed=0.004, tol=0.003)
        if sk.rb.ended:
            return True
        sk.goto([ee1[0], ee1[1], zp], speed=0.005, tol=0.003, max_steps=int(np.linalg.norm(ee1 - e0) / 0.0013) + 50)
        if sk.rb.ended:
            return True
        sk.rb.hold(10)
        if sk.rb.ended:
            return True
        sk.lift(0.10, speed=0.006)
        res = sk.scene()
        if 'cube' in res:
            cube = np.asarray(res['cube']['xy'])
    return True
