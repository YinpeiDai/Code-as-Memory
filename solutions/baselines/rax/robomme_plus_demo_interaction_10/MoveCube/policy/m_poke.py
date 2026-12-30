"""Poke method: grasp poke stick, push cube to target with its ball tip."""
import math
import numpy as np
from skills import *

TRAVEL_Z = 0.14


def pick_tool(res, kind):
    c = [t for t in res['tools'] if t['kind'] == kind]
    if not c:
        return None
    return max(c, key=lambda t: t['n'])


def choose_grasp_yaw(sk, res, t, planner):
    """Pick grasp yaw (mod pi) so that the later tool-use plan is feasible. planner(held)->score|None"""
    base = ang(t['dir'])
    best = None
    for g0 in (base, base + math.pi):
        g = best_yaw(g0, sk.yaw, 2 * math.pi)
        hp = np.r_[t['handle_xy'], 0.02]
        if abs(q7_est(hp, g)) > 2.6:
            continue
        off = Rz(-g)[:2, :2] @ (np.asarray(t['head_xy']) - t['handle_xy'])
        held = dict(offset=off, grasp_z=0.015)
        sc = planner(held, hp, g, (t['handle_xy'], np.asarray(t['head_xy'])))
        sk.log(f'grasp yaw cand {g:.2f}: plan score {sc}')
        if sc is not None and (best is None or sc > best[0]):
            best = (sc, g)
    return None if best is None else best[1]


def grasp_and_measure(sk, res, kind, log, planner=None):
    t = pick_tool(res, kind)
    if t is None:
        log(f'no {kind} tool found; kinds={[x["kind"] for x in res["tools"]]}')
        return None
    gy = choose_grasp_yaw(sk, res, t, planner) if planner is not None else None
    for attempt in range(2):
        w, gpos, gyaw = sk.grasp_handle(t, yaw=gy)
        if 0.006 < w < 0.02:
            break
        log('grasp failed, retry'); sk.gripper(OPEN, 10); sk.lift(0.15)
        res = sk.scene(); t = pick_tool(res, kind)
        if t is None:
            return None
    else:
        return None
    head0 = np.asarray(t['head_xy'])
    # lift and measure the held head
    sk.lift(0.10, speed=0.008)
    pred = head0  # tool stays roughly where it was in xy
    H = sk.measure_head(pred, kind)
    if H is not None:
        hxy = H[:, :2].mean(0)
        log(f'head measured {hxy.round(3)} (pre-grasp {head0.round(3)})')
    else:
        hxy = head0; log('head not re-measured; using pre-grasp estimate')
    off = sk.held_offset(hxy)
    return dict(tool=t, offset=off, grasp_z=gpos[2], head_pts=H, head_xy=hxy, gyaw=gyaw)


def plan_line(sk, res, held, tip_start, u, push_len, extra_exclude=(), cur_pos=None, cur_yaw=None, held_now=None):
    """Choose a yaw so the tool lies behind tip_start pointing along u, reachable & clear."""
    off = held['offset']; L = np.linalg.norm(off)
    Q = obstacle_points(res, exclude_xy=[res['cube']['xy']] + list(extra_exclude), excl_r=0.035, zmin=0.034)
    # drop points belonging to the held tool (segment from EE to its head now)
    cur_pos = sk.rb.obs.pos if cur_pos is None else np.asarray(cur_pos)
    cur_yaw = sk.yaw if cur_yaw is None else cur_yaw
    ee = cur_pos[:2]; hd = ee + Rz(cur_yaw)[:2, :2] @ off
    if held_now is not None:
        ee, hd = held_now
    if len(Q):
        a, b = ee, hd; d = b - a; L2 = max(d @ d, 1e-9)
        tt = np.clip(((Q - a) @ d) / L2, -0.3, 1.15)
        Q = Q[np.linalg.norm(Q - (a + tt[:, None] * d), axis=1) > 0.04]
    # remove points of held tool (they are high above the table); keep only low/obstacle points under 0.2
    cur = sk.current_yaw()
    best = None
    for a in [0.15 * k * sg for k in range(0, 8) for sg in (1, -1)]:
        th = ang(u) + a
        y0 = best_yaw(th - ang(off), cur_yaw, 2 * math.pi)
        for yaw in (y0, y0 - 2 * math.pi, y0 + 2 * math.pi):
            ee0 = tip_start - Rz(yaw)[:2, :2] @ off
            ee1 = ee0 + u * push_len
            zp = held.get('grasp_z', 0.015) + 0.004
            if not (pose_ok([ee0[0], ee0[1], zp], yaw) and pose_ok([ee1[0], ee1[1], zp], yaw, q4min=-3.04)
                    and pose_ok([ee0[0], ee0[1], TRAVEL_Z], yaw) and abs(q7_est(cur_pos, yaw)) < 2.6):
                continue
            clr = min(seg_clearance(Q, ee0, tip_start - u * 0.02), seg_clearance(Q, ee1, ee1 + (tip_start - ee0) * 0.9))
            score = min(clr, 0.035) - 0.01 * abs(a) - 0.003 * abs(yaw - cur_yaw) - (0.05 if clr < 0.006 else 0.0)
            if best is None or score > best[0]:
                best = (score, yaw, ee0, ee1, clr, a)
    return best


def travel_height(res, centers, radius, held_seg=None):
    Q = obstacle_points(res, exclude_xy=[], zmin=0.0)
    P = res['_P']; m = res['_above'] & (P[..., 0] > -0.56) & (res['_lab'] != 9) & (P[..., 2] < 0.22)
    Z = P[m]
    if held_seg is not None and len(Z):
        a, b = held_seg; d = b - a; L2 = max(d @ d, 1e-9)
        tt = np.clip(((Z[:, :2] - a) @ d) / L2, -0.3, 1.15)
        Z = Z[np.linalg.norm(Z[:, :2] - (a + tt[:, None] * d), axis=1) > 0.04]
    h = 0.0
    for c in centers:
        if len(Z):
            near = np.linalg.norm(Z[:, :2] - np.asarray(c)[:2], axis=1) < radius
            if near.any():
                h = max(h, float(Z[near, 2].max()))
    return float(np.clip(h + 0.05, 0.10, 0.26))


def push_segment(sk, held, yaw, ee0, ee1, log, zpush=None, speed=0.004, res=None):
    zp = held['grasp_z'] + 0.004 if zpush is None else zpush
    tz = TRAVEL_Z
    if res is not None:
        L = np.linalg.norm(held['offset']) + 0.05
        ee = sk.rb.obs.pos[:2]; hd = ee + Rz(sk.current_yaw())[:2, :2] @ held['offset']
        tz = travel_height(res, [ee, ee0], L, held_seg=(ee, hd))
    log(f'travel z {tz:.3f}')
    sk.lift(tz, speed=0.008)
    sk.rotate_to(yaw)
    sk.goto([ee0[0], ee0[1], tz], speed=0.008, tol=0.01)
    sk.goto([ee0[0], ee0[1], zp + 0.04], speed=0.012, tol=0.005)
    sk.goto([ee0[0], ee0[1], zp], speed=0.005, tol=0.003)
    if sk.rb.ended:
        return
    sk.goto([ee1[0], ee1[1], zp], speed=speed, tol=0.003, max_steps=400)


def poke_planner(sk, res):
    cube = np.asarray(res['cube']['xy']); tgt = np.asarray(res['target']['xy'])
    u = unit(tgt - cube); dist = np.linalg.norm(tgt - cube)
    tip0 = cube - u * (0.02 + 0.017 + 0.015)

    def f(held, hp, g, seg):
        p = plan_line(sk, res, held, tip0, u, min(dist + 0.015, 0.08), cur_pos=hp, cur_yaw=g, held_now=seg)
        return None if p is None else p[0]
    return f


def do_poke(sk, res, log):
    held = grasp_and_measure(sk, res, 'poke', log, planner=poke_planner(sk, res))
    if held is None:
        return False
    return push_loop(sk, res, held, np.asarray(res['target']['xy']), log)


def push_loop(sk, res, held, tgt, log, iters=6):
    r_tip = 0.017
    if held.get('head_pts') is not None:
        H = held['head_pts']; r_tip = float(np.clip((H[:, 2].max() - H[:, 2].min()) / 2, 0.012, 0.024))
    held['r_tip'] = r_tip
    log(f'offset {held["offset"].round(3)} r_tip {r_tip:.3f}')
    cube = np.asarray(res['cube']['xy'])
    for it in range(iters):
        if sk.rb.ended:
            return True
        if float(sk.rb.obs.grip.mean()) < 0.004:
            log('tool lost (gripper closed on nothing); abort'); return False
        e = tgt - cube; dist = np.linalg.norm(e)
        log(f'iter {it}: cube {cube.round(3)} target {tgt.round(3)} dist {dist:.3f}')
        if dist < 0.008:
            break
        u = e / dist
        gap = 0.015
        tip0 = cube - u * (0.02 + r_tip + gap)
        push = dist + gap - 0.004
        plan = plan_line(sk, res, held, tip0, u, push) if push <= 0.22 else None
        if plan is None or plan[4] < 0.006:
            push = min(push, 0.08)
            plan = plan_line(sk, res, held, tip0, u, push)
        if plan is None:
            log('no feasible push plan'); return False
        _, yaw, ee0, ee1, clr, a = plan
        log(f'plan yaw {yaw:.2f} alpha {a} clr {clr:.3f} ee0 {ee0.round(3)} ee1 {ee1.round(3)}')
        push_segment(sk, held, yaw, ee0, ee1, log, res=res)
        if sk.rb.ended:
            return True
        # back off and look
        p = sk.rb.obs.pos.copy(); p[:2] -= u * 0.01
        sk.goto(p, speed=0.005, tol=0.004)
        sk.lift(0.12, speed=0.012)
        res = sk.scene()
        if 'cube' in res:
            cube = np.asarray(res['cube']['xy'])
    return True
