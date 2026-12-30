"""Ball method: grasp ball, place it on the ramp on an aim line, release so it rolls into the cube."""
import math
import numpy as np
from skills import *
from ramp import fit_ramp

K_GAIN_EXTRA = 0.020   # impact offset s = -(r_ball + 0.02) sin(phi)  (fit on expert data)
D_PER_H = 3.8          # cube travel per metre of ball drop (expert 3.2; live ep4 ~3.8 with our release)


def plan_release(res, log, dist_scale=1.0):
    rm = fit_ramp(res['ramp']['pts'])
    if rm is None:
        log('ramp fit failed'); return None
    cube = np.asarray(res['cube']['xy']); tgt = np.asarray(res['target']['xy'])
    rb = float(np.clip(res['ball']['r'], 0.015, 0.035)) if 'ball' in res else 0.022
    h, lat = rm['h'], rm['lat']
    u = unit(tgt - cube); D = np.linalg.norm(tgt - cube)
    phi = math.atan2(h[0] * u[1] - h[1] * u[0], h @ u)
    s = -(rb + K_GAIN_EXTRA) * math.sin(phi)
    H = D * dist_scale / D_PER_H
    Hmax = rm['length'] * math.sin(rm['grade'])
    frac = float(np.clip(H / max(Hmax, 1e-3), 0.3, 0.92))
    # aim line: through cube + lat*s along h. release point on that line where surface z = frac*Hmax
    p0 = cube + lat * s
    lat_rel = (p0 - rm['toe']) @ lat  # lateral offset of aim line from ramp centre
    zs = frac * Hmax
    d_back = zs / math.tan(rm['grade'])  # horizontal distance uphill from the toe line
    xy = rm['toe'] + lat * lat_rel - h * d_back
    zc = zs + rb / math.cos(rm['grade'])
    log(f'ramp heading {math.degrees(rm["heading"]):.1f} grade {math.degrees(rm["grade"]):.1f} len {rm["length"]:.3f} width {rm["width"]:.3f} toe {rm["toe"].round(3)}')
    log(f'ball plan: D {D:.3f} phi {math.degrees(phi):.1f} s {s:.4f} H {H:.4f} frac {frac:.2f} lat_rel {lat_rel:.4f} release {xy.round(3)} zc {zc:.3f} rb {rb:.4f}')
    if abs(lat_rel) > rm['width'] / 2 - rb - 0.005:
        log('WARNING aim line near ramp edge')
    return dict(xy=xy, zc=zc, yaw_axis=rm['heading'], rm=rm, rb=rb, frac=frac, phi=phi, s=s)


def grasp_ball(sk, res, yaw, log):
    b = res['ball']; c = np.asarray(b['xy']); r = b['r']
    zg = max(0.012, r - 0.002)
    log(f'grasp ball at {c.round(3)} r {r:.4f} yaw {yaw:.2f}')
    sk.goto([c[0], c[1], max(SAFE_Z, 2 * r + 0.06)], yaw=yaw, grip=OPEN, speed=0.012, tol=0.01)
    sk.goto([c[0], c[1], zg + 0.05], speed=0.01, tol=0.005)
    sk.goto([c[0], c[1], zg], speed=0.005, tol=0.003)
    sk.gripper(CLOSE, 15)
    w = float(sk.rb.obs.grip.mean())
    log(f'ball grip width {w:.4f}')
    return w


def do_ball(sk, res, log, demo=None, dist_scale=1.0):
    if 'ball' not in res or 'ramp' not in res:
        log('ball or ramp not found'); return {}
    plan = plan_release(res, log, dist_scale=dist_scale)
    if plan is None:
        return {}
    # release yaw: gripper x axis along downhill (fingers across the roll direction)
    rel_xyz = np.r_[plan['xy'], plan['zc']]
    yaw = None
    for y0 in (plan['yaw_axis'], plan['yaw_axis'] + math.pi):
        for k in (-1, 0, 1):
            y = y0 + 2 * math.pi * k
            ok = abs(q7_est(rel_xyz, y)) < 2.5 and abs(q7_est([*res['ball']['xy'], 0.02], y)) < 2.6
            if ok and (yaw is None or abs(y) < abs(yaw)):
                yaw = y
    if yaw is None:
        log('no feasible release yaw'); yaw = plan['yaw_axis']
    if not pose_ok(rel_xyz, yaw, q4min=-3.03):
        log(f'WARNING release pose near limits q4 {q4_est(rel_xyz):.2f}')
    w = grasp_ball(sk, res, yaw, log)
    if w < 0.012:
        log('ball grasp failed (width small)'); sk.gripper(OPEN, 10); sk.lift(0.15)
        res = sk.scene()
        if 'ball' not in res:
            return {}
        w = grasp_ball(sk, res, yaw, log)
        if w < 0.012:
            return {}
    rm = plan['rm']
    ztop = rm['length'] * math.sin(rm['grade'])
    tz = float(np.clip(max(ztop + 2 * plan['rb'] + 0.04, 0.15), 0.15, 0.30))
    sk.lift(tz, speed=0.01)
    sk.goto([plan['xy'][0], plan['xy'][1], tz], speed=0.008, tol=0.008)
    sk.goto([plan['xy'][0], plan['xy'][1], plan['zc'] + 0.03], speed=0.008, tol=0.004)
    sk.goto([plan['xy'][0], plan['xy'][1], plan['zc'] + 0.003], speed=0.003, tol=0.002, max_steps=120)
    sk.rb.hold(4)
    log(f'release at {sk.rb.obs.pos.round(3)}')
    sk.gripper(OPEN, 6)
    p = sk.rb.obs.pos.copy()
    sk.goto([p[0], p[1], p[2] + 0.08], speed=0.01, tol=0.01, max_steps=30)
    # watch
    cube0 = np.asarray(res['cube']['xy'])
    last, rs = watch_cube(sk, n_checks=40, hold=3, log=log)
    tgt = np.asarray(res['target']['xy'])
    if last is not None:
        log(f'cube after shot {np.round(last, 3)} moved {np.linalg.norm(last - cube0):.3f} target {tgt.round(3)} err {np.linalg.norm(last - tgt):.3f}')
    return dict(D=float(np.linalg.norm(tgt - cube0)), cube0=cube0, cube_end=last, reset=rs, ended=sk.rb.ended)
