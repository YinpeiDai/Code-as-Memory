"""Cue method: grasp the cue's upright butt post, swing the cue about its pivot to aim at the cube, strike."""
import math
import numpy as np
from skills import *
from percep import scene_masks
from robot import FrameObs, POS_SCALE

CUE_EXP = 0.75     # cube travel ~ v^(1/CUE_EXP) assumption: v_exec = v_demo * (D_exec/D_demo)^CUE_EXP
V_PER_LEAD = 6.3   # EE speed (m/s) per metre of command lead (live ep5: 0.437 m/s at 0.071)


def find_cue(obs, log):
    P, lab, above = scene_masks(obs)
    ok = above & (P[..., 0] > -0.56)
    S = P[(lab == 5) & ok & (P[..., 2] > 0.06)]
    T = P[(lab == 6) & ok]
    if len(S) < 15 or len(T) < 30:
        log(f'cue not found (slate {len(S)} tan {len(T)})'); return None
    post = np.median(S[:, :2], axis=0)
    near = np.linalg.norm(S[:, :2] - post, axis=1) < 0.03
    S = S[near]
    O = P[(lab == 9) & ok & (P[..., 2] > 0.06) & (P[..., 2] < 0.16)]
    O = O[np.linalg.norm(O[:, :2] - post, axis=1) < 0.03] if len(O) else O
    allp = np.r_[S, O] if len(O) else S
    post_c = allp[:, :2].mean(0) + np.array([-0.006, 0.0])
    ztop = float(np.percentile(S[:, 2], 97))
    # stick axis (PCA of tan points), oriented from the post toward the tip
    Tm = T[:, :2].mean(0)
    w, V = np.linalg.eigh(np.cov((T[:, :2] - Tm).T))
    ax = V[:, -1]
    if (Tm - post_c) @ ax < 0:
        ax = -ax
    # pivot: bracket (ramp-coloured or low slate) near the axis line just in front of the post
    B = P[((lab == 4) | (lab == 5)) & ok & (P[..., 2] < 0.065)]
    piv = None
    if len(B):
        rel = B[:, :2] - post_c
        al = rel @ ax; pe = np.abs(rel @ np.array([-ax[1], ax[0]]))
        m = (al > 0.03) & (al < 0.16) & (pe < 0.03)
        if m.sum() > 10:
            piv = B[m, :2].mean(0)
    if piv is None:
        piv = post_c + ax * 0.075
        log('pivot not seen; default 0.075 from post')
    rel = T[:, :2] - piv
    front = float(np.percentile(rel @ ax, 99.5)) + 0.008
    log(f'cue: post {post_c.round(3)} ztop {ztop:.3f} pivot {piv.round(3)} axis_deg {math.degrees(ang(ax)):.1f} front {front:.3f}')
    return dict(post=post_c, ztop=ztop, pivot=piv, ax=ax, front=front)


def demo_calibration(demo, log):
    """Peak stroke speed and cube travel in the demonstration."""
    try:
        from percep import find_objects
        m = demo['manifest']; path = demo['path']
        import os
        mdir = os.path.dirname(path)
        fr = [f for f in m['frames'] if f.get('phase') == 'demo']
        S = np.array([f['state'] for f in fr])
        v = np.r_[0, np.linalg.norm(np.diff(S[:, :2], axis=0), axis=1) * 20]
        closed = S[:, 6] < 0.03
        v[~closed] = 0
        i = int(np.argmax(v)); vd = float(v[i])
        c0 = find_objects(FrameObs(fr[0], mdir)).get('cube', {}).get('xy')
        c1 = find_objects(FrameObs(fr[-1], mdir)).get('cube', {}).get('xy')
        Dd = float(np.linalg.norm(np.asarray(c1) - np.asarray(c0))) if c0 is not None and c1 is not None else None
        log(f'demo cue calibration: peak v {vd:.3f} at frame {i}, cube travel {Dd}')
        return vd, Dd
    except Exception as e:
        log(f'demo calibration failed {e!r}')
        return None, None


def cue_line(obs, post_hint, log):
    """Observed cue shaft line (tan points beyond the gripper): (point, unit dir pointing away from post)."""
    P, lab, above = scene_masks(obs)
    ok = above & (P[..., 0] > -0.56)
    T = P[(lab == 6) & ok][:, :2]
    if len(T) < 30:
        return None
    T = T[np.linalg.norm(T - post_hint, axis=1) > 0.05]
    if len(T) < 20:
        return None
    m = T.mean(0)
    w, V = np.linalg.eigh(np.cov((T - m).T))
    ax = V[:, -1]
    if (m - post_hint) @ ax < 0:
        ax = -ax
    tip = float(np.percentile((T - m) @ ax, 99.5))
    return m, ax, m + ax * tip


def strike_rows(sk, start, h, stroke, lead_peak, log, z):
    """Straight strike along h from the current pose; leads scaled uniformly (no per-axis distortion)."""
    lmax = 0.05 / max(abs(h[0]), abs(h[1]), 1e-6) * 0.999
    Lp = min(lead_peak, lmax)
    prof = [0.6 * Lp, 0.9 * Lp] + [Lp] * 40
    vs = []
    for k, L in enumerate(prof):
        pos = sk.rb.obs.pos
        s = (pos[:2] - start[:2]) @ h
        rem = stroke - s
        if rem < 0.004:
            break
        dl = min(L, rem + 0.01)
        tgtp = np.r_[start[:2] + h * (s + dl), z]
        d = (tgtp - pos) / POS_SCALE
        m = np.max(np.abs(d))
        if m > 1:
            d = d / m
        p0 = pos.copy()
        sk.rb.step([list(d) + [0, 0, 0, CLOSE]])
        vs.append(float(np.linalg.norm(sk.rb.obs.pos[:2] - p0[:2]) * 20))
        if sk.rb.ended:
            break
    log(f'stroke: lead {Lp:.3f} (cap {lmax:.3f}) speeds {np.round(vs, 3).tolist()}')
    return vs


def do_cue(sk, res, log, demo=None, speed_scale=1.0):
    cue = find_cue(sk.rb.obs, log)
    if cue is None:
        return {}
    cube = np.asarray(res['cube']['xy']); tgt = np.asarray(res['target']['xy'])
    D = float(np.linalg.norm(tgt - cube))
    vd, Dd = demo_calibration(demo, log) if demo else (None, None)
    if vd and Dd and Dd > 0.03 and vd > 0.1:
        ve = vd * (D / Dd) ** CUE_EXP
    else:
        ve = 0.55
    ve = float(np.clip(ve * speed_scale, 0.15, 0.9))
    log(f'cue target speed {ve:.3f} (D {D:.3f}, scale {speed_scale:.2f})')
    # grasp the post
    C = cue['pivot']; post = cue['post']
    yaw0 = best_yaw(ang(post - C), sk.yaw, 2 * math.pi)
    if abs(q7_est([*post, 0.11], yaw0)) > 2.5:
        yaw0 += -math.pi if q7_est([*post, 0.11], yaw0) < 0 else math.pi
    zg = cue['ztop'] - 0.025
    log(f'grasp cue post at {post.round(3)} z {zg:.3f} yaw {yaw0:.2f}')
    sk.goto([post[0], post[1], zg + 0.08], yaw=yaw0, grip=OPEN, speed=0.012, tol=0.008)
    sk.goto([post[0], post[1], zg], speed=0.005, tol=0.003)
    sk.gripper(CLOSE, 15)
    w = float(sk.rb.obs.grip.mean()); log(f'cue grip width {w:.4f}')
    if w < 0.004:
        log('cue grasp failed'); return {}
    ee = sk.rb.obs.pos.copy(); R = float(np.linalg.norm(ee[:2] - C))
    zs = ee[2]

    def swing(dang, step=0.012):
        e0 = sk.rb.obs.pos.copy()
        b0 = ang(e0[:2] - C); r = float(np.linalg.norm(e0[:2] - C)); y0 = sk.yaw
        n = max(1, int(math.ceil(abs(dang) / step)))
        for i in range(1, n + 1):
            b = b0 + dang * i / n
            p = np.r_[C + r * np.array([math.cos(b), math.sin(b)]), zs]
            sk.yaw = y0 + dang * i / n
            sk.rb.step([sk.rb.delta_row(p, down_R(sk.yaw), CLOSE)])
            if sk.rb.ended:
                return
        sk.rb.hold(6, grip=CLOSE)

    # swing about the pivot so that the cue line passes through the cube centre
    b0 = ang(ee[:2] - C)
    d = wrap(ang(cube - C) + math.pi - b0)
    log(f'swing {math.degrees(d):.1f} deg (R {R:.3f})')
    swing(d)
    if sk.rb.ended:
        return {'ended': True}
    # closed-loop aim correction from the observed shaft line
    for it in range(3):
        L = cue_line(sk.rb.obs, sk.rb.obs.pos[:2], log)
        if L is None:
            log('cue line not seen'); break
        m, ax, tip = L
        e = float(np.cross(ax, cube - m))  # +: cube is to the left of the shaft
        dist = float(np.linalg.norm(cube - C))
        log(f'aim it{it}: lateral err {e:.4f} line dir {math.degrees(ang(ax)):.1f} cube dir {math.degrees(ang(cube - C)):.1f} tip {tip.round(3)}')
        if abs(e) < 0.004:
            break
        swing(float(np.clip(e / max(dist, 0.08), -0.15, 0.15)))  # line rotates with the EE about the pivot
        if sk.rb.ended:
            return {'ended': True}
    # strike direction: observed shaft axis if available
    L = cue_line(sk.rb.obs, sk.rb.obs.pos[:2], log)
    h = unit(cube - C)
    tipd = None
    if L is not None and abs(wrap(ang(L[1]) - ang(h))) < 0.12:
        h = unit(L[1])
        tipd = float((cube - L[2]) @ h) - 0.02
    gap_model = float(np.linalg.norm(cube - C) - 0.02 - cue['front'])
    gap = gap_model if tipd is None else float(np.clip(tipd, gap_model - 0.03, gap_model + 0.03))
    # run-up: retract along -h
    RUN = 0.06
    start = sk.rb.obs.pos.copy()
    back = start.copy(); back[:2] -= h * RUN
    sk.goto(back, speed=0.006, tol=0.003, max_steps=40)
    sk.rb.hold(6, grip=CLOSE)
    st = sk.rb.obs.pos.copy()
    stroke = min(max(gap, 0.0) + RUN + 0.06, R + RUN + 0.012)  # grasp point may pass the pivot by ~1.5cm (expert)
    lead_peak = ve / V_PER_LEAD
    log(f'strike: gap {gap:.3f} (model {gap_model:.3f}) stroke {stroke:.3f} lead_peak {lead_peak:.3f} heading {math.degrees(ang(h)):.1f}')
    c_before = cube.copy()
    vs = strike_rows(sk, st, h, stroke, lead_peak, log, zs)
    if sk.rb.ended:
        return {'ended': True}
    last, rs = watch_cube(sk, n_checks=30, hold=3, grip=CLOSE, log=log)
    out = dict(D=D, ve=ve, vs=vs, cube0=c_before, cube_end=last, reset=rs, ended=sk.rb.ended)
    if last is not None:
        log(f'cube after strike {np.round(last, 3)} moved {np.linalg.norm(last - c_before):.3f} target err {np.linalg.norm(last - tgt):.3f}')
    return out
