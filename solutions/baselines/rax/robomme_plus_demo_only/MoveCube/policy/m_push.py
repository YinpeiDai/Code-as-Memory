"""Poke (push with ball tip) and hook (pull with U-head) methods."""
import numpy as np
import robot as RB
import skills as K
import perception as P
import scene as S

TOL_DONE = 0.007


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def choose_tool(tools, kind, avoid_xy=None):
    cands = [t for t in tools if t['type'] == kind]
    if not cands:
        return None
    return max(cands, key=lambda t: t['head_area_px'])


# ---------------------------------------------------------------- poke
def plan_poke_heading(held, tip_pt, cube, target, cube_r=0.02, tip_r=0.016, max_dev=80):
    u = K.unit(target - cube)
    dist = np.linalg.norm(target - cube)
    tip0 = cube - u * (cube_r + tip_r + 0.03)
    tip1 = cube + u * dist - u * (cube_r + tip_r)
    best, bc = None, 1e9
    for dd in np.radians(np.arange(-max_dev, max_dev + 1, 5)):
        phi = K.ang(u) + dd
        yaw = held.yaw_for_heading(phi)
        e0 = held.tcp_for(tip_pt, tip0, phi)
        e1 = held.tcp_for(tip_pt, tip1, phi)
        cost = abs(dd) * 0.3
        cost += 20 * (K.reach_pen(e0) + K.reach_pen(e1))
        cost += 0.5 * max(0, abs(yaw) - 2.0)
        # arm on camera side of cube -> occlusion of the cube
        cost += 2.0 * max(0.0, e1[0] - (cube[0] + u[0] * dist) + 0.02)
        cost += 2.0 * max(0.0, e0[0] - cube[0] + 0.02)
        if cost < bc:
            best, bc = (phi, yaw, e0, e1), cost
    return best, bc


def poke(robot, scene, tools, log, vis=None, target=None):
    tool = choose_tool(tools, 'poke')
    if tool is None:
        log('poke: no poke tool detected')
        return False
    held = K.grasp_with_retry(robot, tool, log)
    if held is None:
        return False
    tool = held.tool
    tip_pt = held.head.copy()
    tip_r = float(np.clip(max(tool['ext_a'], tool['ext_b']) / 2, 0.012, 0.024))
    log(f'poke tip in tool frame {np.round(tip_pt,3)} r~{tip_r:.3f}')
    robot.move_to(robot.pos + np.array([0, 0, 0.12]), None, speed=0.008, tol=0.01)
    meas = K.measure_head_in_hand(robot, held, tip_pt, z_offset=0.002, log=log)
    if meas is not None:
        m, pred = meas
        yaw = RB.yaw_of(robot.R)
        new_pt = K.rot2(-held.heading(yaw)) @ (m - robot.pos[:2])
        if np.linalg.norm(new_pt - tip_pt) < 0.04:
            tip_pt = 0.5 * tip_pt + 0.5 * new_pt
            log(f'poke tip updated -> {np.round(tip_pt,3)}')
    vis = vis or S.Visibility(scene.cube, max(scene.cube_px, 20))
    target = scene.target if target is None else target
    return rounds(robot, log, lambda: push_loop(robot, held, tip_pt, tip_r, log, vis=vis, target=target), target)


def peek(robot, vis, fallback, log, dz=0.10):
    """Lift straight up, look at the cube, come back down to the same pose. Returns the cube estimate."""
    p = robot.pos.copy()
    R = robot.R.copy()
    robot.move_to([p[0], p[1], p[2] + dz], R, speed=0.008, tol=0.006)
    sc = K.look(robot)
    out = fallback
    if sc.cube is not None:
        fr = vis.frac(sc.cube, sc.cube_px)
        if fr > 0.5:
            out = sc.cube
        log(f'peek: cube={np.round(sc.cube,3)} frac={fr:.2f}')
    robot.move_to(p, R, speed=0.006, tol=0.003, max_iter=40)
    return out


def verify(robot, log, target):
    """Lift clear, look at the cube unoccluded; returns (dist or None, scene)."""
    p = robot.pos.copy()
    if p[2] < 0.19:
        robot.move_to([p[0], p[1], 0.20], None, speed=0.008, tol=0.01)
    sc = K.look(robot)
    if sc.cube is None or target is None:
        return None, sc
    return float(np.linalg.norm(target - sc.cube)), sc


DONE_DIST = 0.009


def rounds(robot, log, fn, target, n=3):
    res = None
    for rnd in range(n):
        res = fn()
        if res is False:
            break
        d, sc = verify(robot, log, target)
        log(f'round {rnd}: verified dist={None if d is None else round(d*1000,1)}mm vis={sc.cube_px}')
        if d is not None and d < DONE_DIST:
            break
        left = robot.steps_left()
        if (left is not None and left < 350) or robot.time_left() < 300:
            log(f'no budget for another round (steps_left={left})')
            break
    return res


def push_loop(robot, held, tip_pt, tip_r, log, max_iter=14, max_dev=80, flat=False, vis=None, target=None, z_work=None):
    zw = K.Z_WORK if z_work is None else z_work
    sc = K.look(robot)
    cube = sc.cube
    target = sc.target if target is None else target
    if cube is None or target is None:
        log('push: cube/target not visible')
        return False
    if vis is None:
        vis = S.Visibility(cube, max(sc.cube_px, 20))
    plan, cost = plan_poke_heading(held, tip_pt, cube, target, tip_r=tip_r, max_dev=max_dev)
    phi, yaw, e0, e1 = plan
    if flat and not (K.reach_ok(e0, -0.01) and K.reach_ok(e1, -0.01)):
        log(f'push: flat-face plan out of reach (e0={np.round(e0,3)} e1={np.round(e1,3)}); abort')
        return False
    log(f'poke plan heading={np.degrees(phi):.1f} yaw={np.degrees(yaw):.1f} e0={np.round(e0,3)} e1={np.round(e1,3)} cost={cost:.2f}')
    K.travel(robot, e0, K.Z_TRAVEL, yaw, log=log)
    robot.move_to([e0[0], e0[1], 0.06], RB.down_R(yaw), speed=0.008, tol=0.005)
    robot.move_to([e0[0], e0[1], zw], RB.down_R(yaw), speed=0.004, tol=0.003)
    R_work = RB.down_R(yaw)
    last_cube = cube
    stall = 0
    for it in range(max_iter):
        sc = K.look(robot)
        tip = held.to_world(tip_pt, robot.pos[:2], RB.yaw_of(robot.R))
        cube = sc.cube if sc.cube is not None else last_cube
        fr = 0.0 if sc.cube is None else vis.frac(sc.cube, sc.cube_px)
        if it > 0 and fr < 0.6:
            est = tip + K.unit(target - tip) * (0.02 + tip_r)
            pts = S.cube_top_points(sc.img, sc.ms)
            cons = S.consistent(pts, est, 0.0, margin=0.01) if len(pts) >= 6 else None
            if cons is not None and cons > 0.8 and np.linalg.norm(est - last_cube) < 0.06:
                cube = est
                log(f'push: cube occluded (frac {fr:.2f}), tip-contact estimate consistent ({cons:.2f})')
            else:
                cube = peek(robot, vis, cube, log)
        e = target - cube
        d = np.linalg.norm(e)
        log(f'push it{it}: cube={np.round(cube,3)} target={np.round(target,3)} dist={d*1000:.1f}mm tip={np.round(tip,3)} vis={sc.cube_px}')
        if d < TOL_DONE:
            break
        u = K.unit(e)
        standoff = 0.006
        s = cube - u * (0.02 + tip_r + standoff)
        # is the tip behind the cube w.r.t. u and roughly on the line?
        rel = tip - cube
        along = np.dot(rel, u)
        lat = np.dot(rel, np.array([-u[1], u[0]]))
        reorient = False
        if flat:
            pl, _ = plan_poke_heading(held, tip_pt, cube, target, tip_r=tip_r, max_dev=max_dev)
            herr = RB.wrap(held.heading(RB.yaw_of(R_work)) - pl[0])
            reorient = abs(herr) > np.radians(15) and d > 0.015
        if np.linalg.norm(tip - s) > 0.008 or reorient:
            # reposition tip to s
            behind = along <= -(0.02 + tip_r) + 0.004
            direct_ok = behind and (abs(lat) < 0.012 or _seg_dist(cube, tip, s) >= 0.02 + tip_r + 0.004)
            if not direct_ok or reorient:
                # need to go around: lift over the cube
                log('push: reposition over cube' + (' (reorient flat face)' if reorient else ''))
                p = robot.pos.copy()
                robot.move_to([p[0], p[1], 0.085], R_work, speed=0.006, tol=0.006)
                if reorient:
                    if not (K.reach_ok(pl[2], -0.01) and K.reach_ok(pl[3], -0.01)):
                        log('push: reoriented plan out of reach; stop')
                        break
                    R_work = RB.down_R(pl[1])
                s_land = cube - u * (0.02 + tip_r + 0.014)
                tgt = held.tcp_for(tip_pt, s_land, held.heading(RB.yaw_of(R_work)))
                robot.move_to([tgt[0], tgt[1], 0.085], R_work, speed=0.008, tol=0.004)
                robot.move_to([tgt[0], tgt[1], zw], R_work, speed=0.004, tol=0.003)
            else:
                tgt = robot.pos[:2] + (s - tip)
                robot.move_to([tgt[0], tgt[1], zw], R_work, speed=0.004, tol=0.003)
        # push: distance to contact (from the actual tip position) + desired cube travel
        tip = held.to_world(tip_pt, robot.pos[:2], RB.yaw_of(robot.R))
        gap = float(np.clip(np.dot(cube - tip, u) - (0.02 + tip_r), 0.0, 0.03))
        seg = gap + (min(d, 0.045) if d > 0.03 else d - 0.001)
        goal = robot.pos[:2] + u * seg
        speed = 0.004 if d > 0.03 else 0.0025
        p_before = robot.pos.copy()
        robot.move_to([goal[0], goal[1], zw], R_work, speed=speed, tol=0.002, max_iter=60, chunk=6)
        if np.linalg.norm(robot.pos[:2] - p_before[:2]) < 0.002 and seg > 0.004:
            log('push: arm cannot move further (reach/blocked); stop')
            break
        if np.linalg.norm(cube - last_cube) < 0.002 and it > 0:
            stall += 1
        else:
            stall = 0
        last_cube = cube
        if stall >= 3:
            log('push: stalled')
            break
        if robot.time_left() < 120:
            break
    # back off and lift
    sc = K.look(robot)
    if sc.cube is not None and target is not None:
        log(f'push final dist={np.linalg.norm(target-sc.cube)*1000:.1f}mm')
    # lift straight up (tip is never under the cube), then leave
    p = robot.pos.copy()
    robot.move_to([p[0], p[1], 0.12], R_work, speed=0.004, tol=0.01)
    return True


# ---------------------------------------------------------------- hook
def hook_pocket(held):
    a, b = held.a, held.b
    a_bar = float(np.percentile(a, 95))
    b_lo = float(np.percentile(b, 4))
    b_hi = float(np.percentile(b, 96))
    if np.mean(b) < 0:
        # mirrored hook: tip leg on negative side
        pass
    pocket = np.array([a_bar - 0.032, 0.5 * (b_lo + b_hi)])
    return pocket, a_bar, b_lo, b_hi


def hook(robot, scene, tools, log, vis=None, target=None):
    tool = choose_tool(tools, 'hook')
    if tool is None:
        log('hook: no hook tool detected')
        return False
    held = K.grasp_with_retry(robot, tool, log)
    if held is None:
        return False
    pocket, a_bar, b_lo, b_hi = hook_pocket(held)
    log(f'hook pocket={np.round(pocket,3)} bar={a_bar:.3f} b=[{b_lo:.3f},{b_hi:.3f}]')
    robot.move_to(robot.pos + np.array([0, 0, 0.12]), None, speed=0.008, tol=0.01)
    meas = K.measure_head_in_hand(robot, held, held.head, z_offset=0.0, log=log)
    if meas is not None:
        m, pred = meas
        yaw = RB.yaw_of(robot.R)
        new_head = K.rot2(-held.heading(yaw)) @ (m - robot.pos[:2])
        corr = new_head - held.head
        if np.linalg.norm(corr) < 0.03:
            pocket = pocket + 0.5 * corr
            log(f'hook pocket corrected by {np.round(0.5*corr*1000,1)}mm -> {np.round(pocket,3)}')
    vis = vis or S.Visibility(scene.cube, max(scene.cube_px, 20))
    target = scene.target if target is None else target

    def one():
        r = pull_loop(robot, held, pocket, log, vis=vis, target=target)
        if r == 'unreachable':
            return hook_push(robot, held, log, vis, target)
        return r
    return rounds(robot, log, one, target)


def plan_hook_heading(held, pocket, cube, target, cube_yaw=None):
    """Tool heading for pulling: the U pocket can drive the cube toward -axis and sideways (legs)."""
    u = K.unit(target - cube)
    base = K.ang(-u)
    best, bc = base, 1e9
    for dd in np.radians(np.arange(-55, 56, 5)):
        phi = base + dd
        if cube_yaw is not None:
            res = RB.wrap(cube_yaw - phi)
            res = (res + np.pi / 4) % (np.pi / 2) - np.pi / 4
            face = abs(res)
        else:
            face = 0.0
        yaw = held.yaw_for_heading(phi)
        pen = 0.0
        for t in np.linspace(0, 1, 5):
            c = cube + t * (target - cube)
            pen += K.reach_pen(held.tcp_for(pocket, c, phi), 0.025)
        cost = 20 * pen + 0.25 * abs(dd) + 0.15 * face + 0.5 * max(0, abs(yaw) - 2.2)
        if cost < bc:
            best, bc = phi, cost
    return best, bc


def hook_push(robot, held, log, vis=None, target=None):
    """Fallback when pulling is out of reach: push with the outer face of the hook crossbar."""
    a_bar = float(np.percentile(held.a, 95))
    b_mid = 0.5 * (float(np.percentile(held.b, 4)) + float(np.percentile(held.b, 96)))
    tip = np.array([a_bar - 0.004, b_mid])
    log(f'hook push fallback: contact pt {np.round(tip,3)}')
    return push_loop(robot, held, tip, 0.006, log, max_dev=20, flat=True, vis=vis, target=target)


def pocket_contact(held, pocket, move_dir, phi):
    """Expected cube centre in the tool frame while the U head drags it in world direction move_dir."""
    m = K.rot2(-phi) @ np.asarray(move_dir)
    b_lo = float(np.percentile(held.b, 4))
    b_hi = float(np.percentile(held.b, 96))
    b = pocket[1]
    if m[1] > 0.3:
        b = b_lo + 0.03
    elif m[1] < -0.3:
        b = b_hi - 0.03
    return np.array([pocket[0], b])


def pull_loop(robot, held, pocket, log, max_iter=12, vis=None, target=None):
    sc = K.look(robot)
    cube = sc.cube
    target = sc.target if target is None else target
    if cube is None or target is None:
        log('pull: cube/target not visible')
        return False
    if vis is None:
        vis = S.Visibility(cube, max(sc.cube_px, 20))
    u = K.unit(target - cube)
    phi, pcost = plan_hook_heading(held, pocket, cube, target, sc.cube_yaw)
    log(f'hook heading plan: dev from pull axis {np.degrees(RB.wrap(phi - K.ang(-u))):.1f} deg cost={pcost:.3f}')
    if pcost > 0.5:
        return 'unreachable'
    yaw = held.yaw_for_heading(phi)
    e0 = held.tcp_for(pocket, cube, phi)
    log(f'hook plan heading={np.degrees(phi):.1f} yaw={np.degrees(yaw):.1f} tcp0={np.round(e0,3)} reach={np.linalg.norm(e0-K.BASE_XY):.3f}')
    K.travel(robot, e0, K.Z_TRAVEL, yaw, log=log)
    R_work = RB.down_R(yaw)
    robot.move_to([e0[0], e0[1], 0.075], R_work, speed=0.008, tol=0.004)
    # visual check of pocket placement at hover height
    sc = K.look(robot)
    if sc.cube is not None:
        cube = sc.cube
        e0 = held.tcp_for(pocket, cube, phi)
        robot.move_to([e0[0], e0[1], 0.075], R_work, speed=0.004, tol=0.003)
    robot.move_to([e0[0], e0[1], K.Z_WORK], R_work, speed=0.003, tol=0.003, max_iter=40)
    if robot.pos[2] > K.Z_WORK + 0.012:
        log(f'hook: descent blocked at z={robot.pos[2]:.3f}; retry with lateral shift')
        robot.move_to([e0[0], e0[1], 0.075], R_work, speed=0.005, tol=0.005)
        shift = K.rot2(phi) @ np.array([0.012, 0.0])
        e0b = e0 - shift
        robot.move_to([e0b[0], e0b[1], 0.075], R_work, speed=0.004, tol=0.003)
        robot.move_to([e0b[0], e0b[1], K.Z_WORK], R_work, speed=0.003, tol=0.003, max_iter=40)
    last = cube
    stall = 0
    u_prev = K.unit(target - cube)
    for it in range(max_iter):
        sc = K.look(robot)
        cube = sc.cube if sc.cube is not None else last
        if it > 0:
            est = held.to_world(pocket_contact(held, pocket, u_prev, phi), robot.pos[:2], RB.yaw_of(robot.R))
            fr = 0.0 if sc.cube is None else vis.frac(sc.cube, sc.cube_px)
            pts = S.cube_top_points(sc.img, sc.ms)
            cons = S.consistent(pts, est, 0.0, margin=0.01) if len(pts) >= 6 else None
            log(f'pull: vis frac={fr:.2f} visual={None if sc.cube is None else np.round(sc.cube,3)} model={np.round(est,3)} cons={cons}')
            if fr < 0.8:
                if cons is not None and cons > 0.8 and np.linalg.norm(est - last) < 0.06:
                    cube = est
                else:
                    cube = peek(robot, vis, cube, log)
        e = target - cube
        d = np.linalg.norm(e)
        log(f'pull it{it}: cube={np.round(cube,3)} dist={d*1000:.1f}mm tcp={np.round(robot.pos,3)} vis={sc.cube_px}')
        if d < TOL_DONE:
            break
        u2 = K.unit(e)
        u_prev = u2
        # never pull against the hook bar direction: keep within 60 deg of the tool's -axis
        ax = -K.rot2(phi) @ np.array([1.0, 0.0])
        if np.dot(u2, ax) < 0.4:
            log('pull: direction diverged from hook axis; stop')
            break
        first = it == 0
        seg = min(d + (0.008 if first else 0.0), 0.04) if d > 0.025 else d - 0.001
        goal = robot.pos[:2] + u2 * seg
        speed = 0.004 if d > 0.03 else 0.0025
        p_before = robot.pos.copy()
        robot.move_to([goal[0], goal[1], K.Z_WORK], R_work, speed=speed, tol=0.002, max_iter=60, chunk=6)
        if np.linalg.norm(robot.pos[:2] - p_before[:2]) < 0.002:
            log('pull: arm cannot move further (reach/blocked); stop')
            break
        if np.linalg.norm(cube - last) < 0.002 and it > 0:
            stall += 1
        else:
            stall = 0
        last = cube
        if stall >= 3:
            log('pull: stalled')
            break
        if robot.time_left() < 120:
            break
    sc = K.look(robot)
    if sc.cube is not None:
        log(f'pull final dist={np.linalg.norm(target-sc.cube)*1000:.1f}mm')
    p = robot.pos.copy()
    robot.move_to([p[0], p[1], 0.12], R_work, speed=0.004, tol=0.01)
    return True
