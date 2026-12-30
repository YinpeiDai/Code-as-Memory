"""Cue-lever method: grasp the vertical post at the rod end, retract to the outer limit, rotate the rod about
its pivot until it points at the cube, then strike along the rod (prismatic) so the tip knocks the cube."""
import numpy as np
from motion import down_yaw
from perception import find_lever, cube_yaw

def ang(v): return float(np.arctan2(v[1], v[0]))
def wrap(a): return (a + np.pi) % (2*np.pi) - np.pi
def U(a): return np.array([np.cos(a), np.sin(a)])

STROKE_EXTRA = 0.016   # inner limit: post goes ~1.6 cm past the pivot (demo and ep5)

class Lever:
    def __init__(self, ctl, log):
        self.ctl = ctl; self.r = ctl.r; self.log = log

    def finger_yaw(self, a_rod):
        """Gripper yaw so fingers close perpendicular to the rod; pick the representation nearest 0."""
        y = wrap(a_rod)
        if abs(y) > np.pi/2: y = wrap(y + np.pi)
        return y

    def grasp_post(self, lv, z_safe=0.25):
        r = self.r
        a = ang(lv['u_tip']); yaw = self.finger_yaw(a)
        post = lv['post']; zg = lv['post_top'] - 0.026
        r.move([r.pos[0], r.pos[1], max(r.pos[2], z_safe)], r.R, grip=-1, max_steps=40, vmax=0.4)
        self.ctl.rotate_to(yaw, r.pos.copy(), grip=-1)
        r.move([post[0], post[1], z_safe], down_yaw(yaw), grip=-1, max_steps=80, vmax=0.6)
        meta, vw = self.ctl.look(); lv2 = find_lever(vw, log=self.log)
        if lv2 is not None and np.linalg.norm(lv2['post'] - post) < 0.03:
            post = lv2['post']; lv = dict(lv, post=post)
        r.move([post[0], post[1], zg + 0.04], down_yaw(yaw), grip=-1, max_steps=60, vmax=0.4)
        r.move([post[0], post[1], zg], down_yaw(yaw), grip=-1, max_steps=40, vmax=0.15, tol=0.002)
        r.hold(12, 1.0)
        w = r.grip_width
        self.log('post grasp width %.4f at %s' % (w, np.round(r.pos, 4)))
        if not (0.015 < w < 0.034):
            r.hold(6, -1.0); r.move([r.pos[0], r.pos[1], z_safe], r.R, grip=-1, max_steps=40, vmax=0.3)
            return None
        return yaw

    def slide(self, d_unit, dist, cmd=0.15, stall_eps=0.0008, max_rows=80):
        """Slide the grasped post along d_unit (xy) by up to dist, stopping at a joint limit. Returns moved distance."""
        r = self.r; p0 = r.pos.copy(); rows = 0; hist = [0.0]
        row = [d_unit[0]*cmd, d_unit[1]*cmd, 0, 0, 0, 0, 1.0]
        while rows < max_rows:
            s = float((r.pos - p0)[:2] @ d_unit)
            if s >= dist - 0.001: break
            r.step([row, row]); rows += 2
            s2 = float((r.pos - p0)[:2] @ d_unit); hist.append(s2)
            if rows >= 4 and s2 - hist[-2] < stall_eps:
                break
        r.hold(3, 1.0)
        moved = float((r.pos - p0)[:2] @ d_unit)
        self.log('slide: moved %.4f of %.4f in %d rows, width %.4f' % (moved, dist, rows, r.grip_width))
        return moved

    def rotate(self, pivot, a_from, a_to, step_deg=2.0):
        """Rotate the grasped post about the pivot from rod angle a_from to a_to (rod angle = pivot->tip)."""
        r = self.r
        rho = float(np.linalg.norm(r.pos[:2] - pivot))
        da = wrap(a_to - a_from); n = max(1, int(np.ceil(abs(np.degrees(da)) / step_deg)))
        yaw0 = self.finger_yaw(a_from)
        self.log('rotate rod %.1f -> %.1f deg (rho %.3f, %d waypoints)' % (np.degrees(a_from), np.degrees(a_to), rho, n))
        z = r.pos[2]
        for k in range(1, n + 1):
            a = a_from + da * k / n
            p = pivot - rho * U(a)          # post is on the opposite side of the tip
            yaw = yaw0 + da * k / n
            r.move([p[0], p[1], z], down_yaw(yaw), grip=1.0, tol=0.002, rtol=0.015, max_steps=8, vmax=0.3, chunk=2)
            if r.grip_width < 0.012:
                self.log('lost post during rotation'); return False
        r.hold(4, 1.0)
        rho2 = float(np.linalg.norm(r.pos[:2] - pivot))
        self.log('rotation done: rho %.4f (was %.4f), tcp %s, width %.4f' % (rho2, rho, np.round(r.pos, 4), r.grip_width))
        return True

    def strike(self, u_tip, n_full=4, mag=1.0, n_zero=8):
        r = self.r; p0 = r.pos.copy()
        k = mag / max(abs(u_tip[0]), abs(u_tip[1]))
        row = [u_tip[0]*k, u_tip[1]*k, 0, 0, 0, 0, 1.0]
        out = []
        for i in range(n_full):
            r.step([row]); out.append(round(float((r.pos - p0)[:2] @ u_tip), 4))
        r.step([[0, 0, 0, 0, 0, 0, 1.0]] * n_zero)
        out.append(round(float((r.pos - p0)[:2] @ u_tip), 4))
        self.log('strike profile', out, 'width %.4f' % r.grip_width)
        return out

def _yaw_of(R):
    from motion import DOWN
    M = R @ DOWN.T
    return float(np.arctan2(M[1, 0], M[0, 0]))

def rotate2(lev, pivot, a_from, a_to, step_deg=2.0, bias=0.004, settle=6):
    """Row-by-row rotation about the pivot with a small outward radial bias (keeps the rod at its outer limit)."""
    r = lev.r
    rho = float(np.linalg.norm(r.pos[:2] - pivot)) + bias
    da = wrap(a_to - a_from); n = max(1, int(np.ceil(abs(np.degrees(da)) / step_deg)))
    yaw0 = _yaw_of(r.R); z = float(r.pos[2])
    lev.log('rotate2 rod %.1f -> %.1f deg (rho %.3f, %d rows)' % (np.degrees(a_from), np.degrees(a_to), rho, n))
    for k in range(1, n + settle + 1):
        f = min(k, n) / n
        a = a_from + da * f
        p = pivot - rho * U(a); yaw = yaw0 + da * f
        dp = np.array([p[0] - r.pos[0], p[1] - r.pos[1], z - r.pos[2]]) / 0.05
        dp = np.clip(dp, -0.4, 0.4)
        dyaw = np.clip(wrap(yaw - _yaw_of(r.R)) / 0.5, -0.3, 0.3)
        r.step([[dp[0], dp[1], dp[2], 0, 0, dyaw, 1.0]])
        if r.grip_width < 0.012:
            lev.log('lost post during rotation'); return False
    a_act = ang(pivot - r.pos[:2]) 
    lev.log('rotate2 done: tcp angle -> rod angle %.1f (want %.1f), rho %.4f, yaw %.1f, width %.4f' % (
        np.degrees(a_act), np.degrees(a_to), np.linalg.norm(r.pos[:2] - pivot), np.degrees(_yaw_of(r.R)), r.grip_width))
    return True

def measure_rod(lev, pivot, a_guess):
    from perception import rod_line
    meta, vw = lev.ctl.look()
    L = rod_line(vw, pivot, a_guess)
    return L, vw

def aim_loop(lev, pivot, a_guess, aim_point, r_aim, tol=0.0015, max_iter=3):
    """Rotate the rod (about pivot) until its measured line passes through aim_point (xy). Returns final line."""
    L = None
    for it in range(max_iter + 1):
        L, vw = measure_rod(lev, pivot, a_guess)
        if L is None:
            lev.log('aim: rod line not found'); return None
        p_line, a_line, n, smax = L
        if abs(wrap(a_line - a_guess)) > np.radians(10) or n < 25:
            lev.log('aim: implausible rod line (%.1f vs %.1f, n %d); stop correcting' % (np.degrees(a_line), np.degrees(a_guess), n))
            return (lev.r.pos[:2] + 0.0, a_guess, 0, None) if L is None else (p_line, a_guess, 0, None)
        u = U(a_line); dv = aim_point - p_line
        e = float(u[0]*dv[1] - u[1]*dv[0])          # + if aim point is left of the rod direction
        lev.log('aim it %d: rod angle %.2f, lateral err %.4f (n %d)' % (it, np.degrees(a_line), e, n))
        if abs(e) < tol or it == max_iter: break
        dA = e / max(r_aim, 0.1)
        dA = float(np.clip(dA, -np.radians(12), np.radians(12)))
        rotate2(lev, pivot, a_line, a_line + dA, step_deg=1.0, bias=0.003, settle=4)
        a_guess = a_line + dA
    return L


V_PER_ROW = 0.40     # m/s of TCP speed per unit of row magnitude (0.4 x commanded delta per 50 ms step)
MU_G = 2.4           # cube sliding deceleration (m/s^2), fitted on demo + ep5
STROKE_EXTRA = 0.016

def strike_v(lev, u, row_mag, stroke, stop_at=None, n_zero=6):
    """Thrust along u with |row| = row_mag until the displacement reaches stop_at (or the inner limit stalls)."""
    r = lev.r; p0 = r.pos.copy()
    k = row_mag / max(abs(u[0]), abs(u[1]), 1e-6) * max(abs(u[0]), abs(u[1]))  # magnitude of the xy row vector
    row = [u[0]*row_mag, u[1]*row_mag, 0, 0, 0, 0, 1.0]
    lim = stroke if stop_at is None else min(stop_at, stroke)
    out = []; prev = 0.0
    for i in range(40):
        s = float((r.pos - p0)[:2] @ u)
        v_est = 0.02 * row_mag      # m per step at steady state
        if s >= lim - 0.6 * v_est: break
        r.step([row]); s2 = float((r.pos - p0)[:2] @ u); out.append(round(s2, 4))
        if i >= 2 and s2 - prev < 0.15 * v_est: break    # stalled at the inner limit
        prev = s2
    r.step([[0, 0, 0, 0, 0, 0, 1.0]] * n_zero)
    out.append(round(float((r.pos - p0)[:2] @ u), 4))
    lev.log('strike |row| %.2f lim %.3f profile %s width %.4f' % (row_mag, lim, out, r.grip_width))
    return out

def do_lever(ctl, views, cube, target, log, z_safe=0.25):
    from perception import rod_line, line_intersect
    lev = Lever(ctl, log); r = ctl.r
    lv = find_lever(views, log=log)
    if lv is None:
        log('lever: not found'); return dict(ok=False, why='no lever')
    pivot = lv['pivot']; a0 = ang(lv['u_tip'])
    L0 = rod_line(views, pivot, a0)
    if L0 is not None: a0 = L0[1]
    a_c = ang(cube[:2] - pivot); a_t = ang(target[:2] - pivot); r_c = float(np.linalg.norm(cube[:2] - pivot))
    D = float(np.linalg.norm(target[:2] - cube[:2]))
    log('lever plan: pivot %s rod %.1f cube-ang %.1f target-ang %.1f cube->target %.1f D %.3f r_cube %.3f r_tip %.3f r_post %.3f' % (
        np.round(pivot, 4), np.degrees(a0), np.degrees(a_c), np.degrees(a_t), np.degrees(ang(target[:2] - cube[:2])),
        D, r_c, lv['r_tip'], lv['r_post']))
    if abs(wrap(a_t - a_c)) > np.radians(20):
        log('lever: target not beyond cube from pivot; proceeding anyway')
    # aim point: cube centre shifted (<= 6 mm) toward the pivot->target line
    nrm = np.array([-np.sin(a_c), np.cos(a_c)])
    e_t = float(r_c * np.sin(wrap(a_t - a_c)))
    aim_point = cube[:2] + nrm * float(np.clip(e_t, -0.006, 0.006))
    yaw = lev.grasp_post(dict(lv, u_tip=U(a0)), z_safe=z_safe)
    if yaw is None:
        meta, vw = ctl.look(); lv2 = find_lever(vw, log=log)
        if lv2 is None: return dict(ok=False, why='grasp failed')
        yaw = lev.grasp_post(dict(lv2, u_tip=U(a0)), z_safe=z_safe)
        if yaw is None: return dict(ok=False, why='grasp failed twice')
    lev.slide(-U(a0), 0.10, cmd=0.12)          # ensure outer limit (normally already there)
    p_post0 = r.pos[:2].copy()
    if not rotate2(lev, pivot, a0, a_c): return dict(ok=False, why='lost post')
    # refine pivot from the two rod lines (initial and current)
    L1, vw = measure_rod(lev, pivot, a_c)
    if L0 is not None and L1 is not None and abs(wrap(L1[1] - a0)) > np.radians(12):
        pv = line_intersect(L0[0], L0[1], L1[0], L1[1])
        if pv is not None and np.linalg.norm(pv - pivot) < 0.015:
            log('pivot refined %s -> %s' % (np.round(pivot, 4), np.round(pv, 4))); pivot = 0.5 * (pivot + pv)
    L = aim_loop(lev, pivot, a_c, aim_point, r_c)
    if L is None: return dict(ok=False, why='no rod line')
    p_line, a_line, n_pts, s_max = L
    u = U(a_line)
    if s_max is None:                                  # no trusted rod line: use pivot geometry
        p_line = pivot; s_max = lv['r_tip'] - 0.008
    # distances along the rod
    tip = float(s_max + 0.008)                        # tip radius from p_line
    face = float((cube[:2] - p_line) @ u) - 0.02
    gap = max(0.0, face - tip)
    r_post_now = float((p_line - r.pos[:2]) @ u)      # post is behind p_line
    stroke = r_post_now + STROKE_EXTRA
    push = max(0.0, stroke - gap)
    D_along = float((target[:2] - cube[:2]) @ u)
    slide_need = D_along - push
    row_max = 1.0 / max(abs(u[0]), abs(u[1]))
    if slide_need > 0:
        v = np.sqrt(2 * MU_G * slide_need); row_mag = float(np.clip(v / V_PER_ROW, 0.3, row_max)); stop_at = None
        pred = push + (row_mag * V_PER_ROW) ** 2 / (2 * MU_G)
    else:
        row_mag = 0.3; v = row_mag * V_PER_ROW
        stop_at = gap + D_along - v * v / (2 * MU_G)
        pred = D_along
    log('strike plan: gap %.4f stroke %.4f push %.4f D_along %.4f slide_need %.4f -> |row| %.2f (max %.2f) stop_at %s pred travel %.3f' % (
        gap, stroke, push, D_along, slide_need, row_mag, row_max, None if stop_at is None else round(stop_at, 4), pred))
    prof = strike_v(lev, u, row_mag, stroke, stop_at=stop_at)
    return dict(ok=True, profile=prof, row_mag=row_mag, pred=pred, D=D_along, gap=gap, stroke=stroke)
