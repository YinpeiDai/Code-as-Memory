"""MoveCube controller: classify manner from the conditioning video, then hook-pull / pick-place / push."""
import sys, os, time, json, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from motion import Robot, down_yaw, rotvec2mat, mat2rotvec, DOWN, rotz, Unreachable, EpisodeEnded, SceneReset
from perception import (views_from_reply, cube_center, cube_yaw, target_center, obstacle_height,
                        find_tools, hook_in_hand, height_grid, red_mask, purple_mask, ball_center, ramp_fit, ramp_z)
from planner import ToolModel, plan, rot90, tool_discs, mstr, reach_ok
import demo as demo_mod
from lever import do_lever

T0 = time.time()
BASE = np.array([-0.615, 0.0])

def log(*a):
    print('[%7.1fs]' % (time.time()-T0), *a, flush=True)

def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def yaw_of(R):
    M = R @ DOWN.T
    return float(np.arctan2(M[1,0], M[0,0]))

def unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-9)

class Ctl:
    def __init__(self, ctx):
        self.r = Robot(ctx, log=log); self.r_grip = 1.0

    def look(self):
        meta, imgs = self.r.observe()
        return meta, views_from_reply(meta, imgs)

    def scene(self, views):
        out = {}
        for cam in ('wrist', 'front'):
            v = views.get(cam)
            if v is None: continue
            c, n = cube_center(v); t, nt = target_center(v)
            out[cam] = dict(cube=c, n_cube=n, target=t, n_target=nt)
        return out

    def best(self, sc, key, prefer=('wrist', 'front'), nmin=4):
        for cam in prefer:
            if cam in sc and sc[cam][key] is not None and sc[cam]['n_' + key] >= nmin:
                return np.array(sc[cam][key])
        return None

    def rotate_to(self, yaw_target, pos, grip, step=np.radians(60), max_steps=80):
        """Rotate about z through the given (unwrapped) direction in increments."""
        cur = yaw_of(self.r.R)
        # never rotate through +-180 deg (wrist limit): go the direct way between wrapped yaws
        delta = wrap(yaw_target) - cur
        n = int(np.ceil(abs(delta) / step))
        for k in range(1, n+1):
            y = cur + delta * k / n
            self.r.move(pos, down_yaw(y), grip=grip, max_steps=max_steps, vmax=0.35, rtol=0.03)
        return yaw_of(self.r.R)

    def lift_to(self, z, grip, vmax=0.4):
        p = self.r.pos.copy(); p[2] = z
        return self.r.move(p, self.r.R, grip=grip, max_steps=60, vmax=vmax)

    # ------------------------------------------------------------- tools (peg push / hook pull)
    def grid(self, views, cube, tools):
        V = [views[k] for k in ('wrist', 'front') if k in views]
        ex = [red_mask(v.rgb) | purple_mask(v.rgb) for v in V]
        discs = [(cube[:2], 0.035)] + [(t['grip'], 0.03) for t in tools]
        return height_grid(V, exclude_masks=ex, clear_discs=discs)

    def measure_cube(self, prefer=('front', 'wrist'), lift_z=None):
        meta, vw = self.look(); sc = self.scene(vw)
        c = self.best(sc, 'cube', prefer=prefer, nmin=12)
        if c is None and lift_z is not None:
            p = self.r.pos.copy(); p[2] = max(p[2], lift_z)
            self.r.move(p, self.r.R, grip=self.r_grip, max_steps=40, vmax=0.4)
            meta, vw = self.look(); sc = self.scene(vw)
            c = self.best(sc, 'cube', prefer=('wrist', 'front'), nmin=12)
            log('cube re-measured after lift:', None if c is None else np.round(c, 3))
        return c, vw

    def do_tool(self, views, cube, target, obst, kind):
        r = self.r
        tools = find_tools(views['wrist'])
        if not any(t['type'] == kind for t in tools) and 'front' in views:
            tools += find_tools(views['front'])
        log('tools', [(t['type'], np.round(t['grip'], 3).tolist(), round(t['s_max'], 3), round(t['width_far'], 3)) for t in tools])
        cand = [t for t in tools if t['type'] == kind] or tools
        if not cand:
            # never push the cube with the bare gripper (episode fails); tool may still be in hand
            log('no tool found; giving up this attempt (no bare-gripper push)'); return False
        tool = max(cand, key=lambda t: t['n'])
        kind = tool['type']
        V = [views[k] for k in ('wrist', 'front') if k in views]
        ex = [red_mask(v.rgb) | purple_mask(v.rgb) for v in V]
        discs = [(cube[:2], 0.035)] + sum([tool_discs(t) for t in tools], [])
        hg = height_grid(V, exclude_masks=ex, clear_discs=discs)
        self.hg = hg
        ax0, g = tool['axis'], tool['grip']
        if kind == 'hook':
            model = ToolModel('hook', s_c=tool['s_max'] - 0.032, t_c=0.035, side=tool['side'])
        else:
            model = ToolModel('peg', L=float(np.clip(tool['s_max'] - 0.02, 0.25, 0.40)))
        lat0_ = np.array([-tool['axis'][1], tool['axis'][0]])
        g_close_ = float(np.arctan2(-lat0_[0], lat0_[1])); ax_ang_ = float(np.arctan2(tool['axis'][1], tool['axis'][0]))
        phis = [wrap(ax_ang_ - gy_) for gy_ in (wrap(g_close_), wrap(g_close_ + np.pi)) if abs(gy_) <= np.radians(115)]
        legs = plan(hg, model, cube, target, log=log, phis=phis or None)
        if not legs:
            log('no feasible tool plan; trying direct leg anyway')
            legs = [(np.array(cube[:2]), np.array(target[:2]), (0.0, None))]
        log('legs', [(np.round(a_, 3).tolist(), np.round(b_, 3).tolist(), mstr(m_)) for a_, b_, m_ in legs])
        # grasp yaw: fingers close perpendicular to the shaft; two choices (pi apart)
        lat0 = np.array([-ax0[1], ax0[0]])
        g_close = float(np.arctan2(-lat0[0], lat0[1]))
        ax_ang = float(np.arctan2(ax0[1], ax0[0]))
        def leg_yaw_offsets():
            out = []
            for c0, q0, m0 in legs:
                u = unit(q0[:2] - c0[:2]); d = model.shaft(u, m0[0])
                out.append(wrap(np.arctan2(d[1], d[0]) - ax_ang))
            return out
        offs = leg_yaw_offsets()
        best = None
        for gy in (wrap(g_close), wrap(g_close + np.pi)):
            ys = [gy + o for o in offs]   # hand yaw = grasp yaw + rotation of shaft
            cost = max([abs(gy)] + [abs(wrap(y)) for y in ys])
            if best is None or cost < best[0]: best = (cost, gy)
        gy = best[1]
        self.phi = wrap(ax_ang - gy)      # shaft angle = hand yaw + phi
        log('grasp yaw %.1f phi %.1f (max |yaw| %.1f)' % (np.degrees(gy), np.degrees(self.phi), np.degrees(best[0])))
        z_safe = max(0.12, obst + 0.06)
        z_g = float(np.clip(tool['handle_z'] - 0.009, 0.010, 0.03))
        r.move([r.pos[0], r.pos[1], max(r.pos[2], z_safe)], r.R, grip=-1, max_steps=40)
        self.rotate_to(gy, r.pos.copy(), grip=-1)
        r.move([g[0], g[1], z_safe], down_yaw(gy), grip=-1, max_steps=80)
        r.move([g[0], g[1], 0.06], down_yaw(gy), grip=-1, max_steps=40, vmax=0.5)
        r.move([g[0], g[1], z_g], down_yaw(gy), grip=-1, max_steps=40, vmax=0.25, tol=0.003)
        r.hold(12, 1.0)
        log('grasp width %.4f' % r.grip_width, 'pos', np.round(r.pos, 3))
        if not (0.012 < r.grip_width < 0.05):
            log('grasp failed (width)'); return False
        z_tool = z_g + (0.006 if kind == 'hook' else 0.004)
        z_rot = max(0.22, obst + 0.07)
        r.move([g[0], g[1], 0.08], r.R, grip=1, max_steps=40, vmax=0.3)
        r.move([g[0], g[1], z_rot], r.R, grip=1, max_steps=60, vmax=0.4)
        c_now = np.array(cube[:2], float)
        leg_i = 0; n_legs = 0; mode_prev = None; fails = 0
        while n_legs < 6 and r.remaining is not None and r.remaining > 120:
            if leg_i >= len(legs):
                err_t = float(np.linalg.norm(c_now - target[:2]))
                if err_t < 0.005: break
                new = plan(hg, model, c_now, target, log=log, alpha_pref=mode_prev, phis=[self.phi])
                if not new: log('no plan left; stopping'); break
                legs = legs[:leg_i] + new
                log('replan', [(np.round(a_, 3).tolist(), np.round(b_, 3).tolist(), mstr(m_)) for a_, b_, m_ in legs[leg_i:]])
            c0, q_leg, mode = legs[leg_i]
            u = unit(q_leg[:2] - c_now); dist = float(np.linalg.norm(q_leg[:2] - c_now))
            leg_i += 1; n_legs += 1
            if dist < 0.004: continue
            try:
                c_new = self.exec_leg(model, kind, c_now, q_leg, mode, z_tool, z_rot)
            except Unreachable as e:
                log('leg aborted: unreachable', repr(e)); fails += 1
                self.recover(z_rot)
                c_new = None
                if fails >= 2: break
            mode_prev = mode
            if c_new is not None:
                moved = float(np.linalg.norm(c_new - c_now))
                if moved < 0.008 and dist > 0.015:
                    log('STALL: cube moved only %.4f in mode %s; excluding it' % (moved, mstr(mode)))
                    model.excluded = getattr(model, "excluded", set()) | {mstr(mode[:2])}
                    mode_prev = None; legs = legs[:leg_i]
                c_now = c_new
            err_t = float(np.linalg.norm(c_now - target[:2]))
            log('after leg %d: cube %s target-err %.4f remaining %s' % (n_legs, np.round(c_now, 3), err_t, r.remaining))
            if leg_i >= len(legs) and err_t < 0.005: break
        # finish like the demo: tool lifted a little above the table, held still
        p = r.pos.copy(); p[2] = max(p[2], 0.06)
        r.move(p, r.R, grip=1, max_steps=20, vmax=0.2)
        r.hold(10, 1.0)
        return True

    def recover(self, z_rot):
        """After an unreachable target: move toward a safe pose closer to the base region."""
        r = self.r
        try:
            p = r.pos.copy()
            v = p[:2] - BASE; dist = np.linalg.norm(v)
            if dist > 0.65: p[:2] = BASE + v / dist * 0.62
            if dist < 0.42: p[:2] = BASE + v / max(dist, 1e-6) * 0.45
            p[2] = max(p[2], 0.06)
            Rd = down_yaw(yaw_of(r.R))
            r.move(p, Rd, grip=1, max_steps=20, vmax=0.3)
            p[2] = z_rot; r.move(p, Rd, grip=1, max_steps=40, vmax=0.3)
        except Unreachable as e:
            log('recover failed', repr(e))

    def tool_yaw_for(self, d):
        """Hand yaw giving shaft direction d, unwrapped near the current yaw within +-170 deg."""
        y = wrap(np.arctan2(d[1], d[0]) - self.phi)
        cur = yaw_of(self.r.R)
        cands = [y + k*2*np.pi for k in (-1, 0, 1)]
        cands = [c for c in cands if abs(c) <= np.radians(170)] or [y]
        return min(cands, key=lambda c: abs(c - cur))

    def measure_tool(self, d, kind, model):
        """At the lowered pre-pose: find pink working end in the front view; return yaw error (rad) or None."""
        r = self.r
        meta, vw = self.look()
        v = vw.get('front')
        if v is None: return None
        tcp = r.pos.copy()
        if kind == 'peg':
            E = tcp[:2] + model.L * d
        else:
            E = tcp[:2] + (model.s_c + 0.01) * d + 0.03 * rot90(d) * model.side
        rgb, P = v.rgb, v.P
        pink = (rgb[..., 0] > 170) & (rgb[..., 1] > 100) & (rgb[..., 1] < 200) & (rgb[..., 2] > 85) & (rgb[..., 2] < 180) \
               & (P[..., 2] > 0.004) & (P[..., 2] < tcp[2] + 0.06)
        pink &= np.linalg.norm(P[..., :2] - E, axis=-1) < 0.07
        n = int(pink.sum())
        if n < 8:
            log('tool measure: pink n=%d (not visible)' % n); return None
        M = np.nanmedian(P[pink][:, :2], 0)
        a_m = np.arctan2(*(M - tcp[:2])[::-1]); a_e = np.arctan2(*(E - tcp[:2])[::-1])
        err = wrap(a_m - a_e)
        log('tool measure: n=%d expected %s measured %s yaw err %.1f deg, radial %.3f' % (
            n, np.round(E, 3), np.round(M, 3), np.degrees(err), np.linalg.norm(M - tcp[:2]) - np.linalg.norm(E - tcp[:2])))
        return err

    def exec_leg(self, model, kind, c_now, q_leg, mode, z_tool, z_rot):
        r = self.r
        u = unit(q_leg[:2] - c_now[:2])
        d = model.shaft(u, mode[0])
        yaw = self.tool_yaw_for(d)
        pre = model.tcp_for(c_now, u, mode, gap=(mode[2] if len(mode) > 2 else 0.065))
        end = model.tcp_for(q_leg[:2], u, mode) - 0.003 * u
        log('leg: cube %s -> %s mode %s yaw %.1f pre %s end %s z_tool %.3f base-dist pre %.3f end %.3f' % (
            np.round(c_now, 3), np.round(q_leg, 3), mstr(mode), np.degrees(yaw), np.round(pre, 3), np.round(end, 3), z_tool,
            np.linalg.norm(pre - BASE), np.linalg.norm(end - BASE)))
        p = r.pos.copy()
        if p[2] < z_rot - 0.02:
            p[2] = z_rot; r.move(p, r.R, grip=1, max_steps=40, vmax=0.4)
        if abs(wrap(yaw - yaw_of(r.R))) > np.radians(2) or abs(yaw - yaw_of(r.R)) > np.radians(2):
            self.rotate_to(yaw, r.pos.copy(), grip=1, step=np.radians(45))
        R = down_yaw(yaw)
        r.move([pre[0], pre[1], z_rot], R, grip=1, max_steps=80, vmax=0.5)
        r.move([pre[0], pre[1], 0.08], R, grip=1, max_steps=40, vmax=0.4)
        r.move([pre[0], pre[1], z_tool + 0.01], R, grip=1, max_steps=40, vmax=0.15, tol=0.003)
        err = self.measure_tool(d, kind, model)
        if err is not None and np.radians(3) < abs(err) < np.radians(30):
            self.phi = wrap(self.phi + err)
            yaw = self.tool_yaw_for(d); R = down_yaw(yaw)
            log('correcting yaw by %.1f -> %.1f' % (np.degrees(-err), np.degrees(yaw)))
            r.move([pre[0], pre[1], z_tool + 0.01], R, grip=1, max_steps=30, vmax=0.15, rtol=0.01)
        r.move([pre[0], pre[1], z_tool], R, grip=1, max_steps=30, vmax=0.1, tol=0.003)
        if r.pos[2] > z_tool + 0.01: log('WARNING: blocked while lowering', np.round(r.pos, 3))
        # slow continuous push like the demo (~1 mm/step)
        r.move([end[0], end[1], z_tool], R, grip=1, max_steps=230, vmax=0.07)
        c = None
        for it in range(2):
            c, vw = self.measure_cube()
            if c is None: log('cube not visible'); break
            e = float((q_leg[:2] - c[:2]) @ u); le = float((c[:2] - q_leg[:2]) @ rot90(u))
            log('  check %d: cube %s along-remaining %.4f lateral %.4f' % (it, np.round(c, 3), e, le))
            if e > 0.003 and e < 0.06:
                p = r.pos.copy(); p[:2] += (e - 0.001) * u; p[2] = z_tool
                r.move(p, R, grip=1, max_steps=30, vmax=0.06)
            else:
                break
        # release contact: back off, lift
        p = r.pos.copy(); p[:2] -= 0.03 * u
        r.move(p, R, grip=1, max_steps=20, vmax=0.08)
        p[2] = z_tool + 0.05
        r.move(p, R, grip=1, max_steps=30, vmax=0.1)
        c2, vw = self.measure_cube(lift_z=z_rot)
        return c2[:2] if c2 is not None else (c[:2] if c is not None else None)

    # ------------------------------------------------------------- ball rolled down the ramp
    # cube travel = K * drop_height * cos^2(slope). Data: ep3 off-centre hit (ball slipped past) K 8.2; rehearsal-4 centred
    # hit (ball kept pushing the cube) K 19.9; demo (37 deg ramp) 7.4. Start high (undershoot is recoverable, overshoot is not).
    K_BALL = 17.0
    R_BALL = 0.0205

    def ball_shot_plan(self, rp, cube, target, D_aim):
        """Release point (ball center xyz) on the ramp along the line through the cube center (uphill)."""
        down = rp['down']; a, b, c0 = rp['coef']; th = rp['slope']
        K = getattr(self, 'k_ball', self.K_BALL)
        h = max(0.008, D_aim / (K * np.cos(th) ** 2))
        zc = 0.0195 + h
        clear = self.R_BALL / np.cos(th) + 0.003
        zs = zc - clear
        # point p = cube - lam*down; ramp z(p) = a px + b py + c0 = zs
        g = np.array([a, b])
        denom = -(g @ down)          # dz/dlam (positive: uphill)
        lam = (zs - (g @ cube[:2] + c0)) / max(denom, 1e-6)
        p = cube[:2] - lam * down
        # keep the release on the ramp: s (along down) within the plane extent, away from edges
        s_lo, s_hi = rp['s_range']
        s_p = float(p @ down)
        s_min_ok = s_lo + 0.03; s_max_ok = s_hi - 0.01
        note = ''
        if s_p < s_min_ok:
            p = p + (s_min_ok - s_p) * down; note = 'clamped to top'
        if s_p > s_max_ok:
            p = p + (s_max_ok - s_p) * down; note = 'clamped to bottom'
        zs = float(a * p[0] + b * p[1] + c0); zc = zs + clear
        t_p = float(p @ rp['lat']); t_lo, t_hi = rp['t_range']
        lat_ok = (t_lo + 0.025) < t_p < (t_hi - 0.025)
        return dict(p=p, zc=zc, zs=zs, h=zc - 0.0195, lam=lam, note=note, lat_ok=lat_ok, K=K)

    def grasp_ball(self, ball, yaw, z_safe):
        r = self.r
        r.move([r.pos[0], r.pos[1], max(r.pos[2], z_safe)], r.R, grip=-1, max_steps=40)
        self.rotate_to(yaw, r.pos.copy(), grip=-1)
        r.move([ball[0], ball[1], 0.20], down_yaw(yaw), grip=-1, max_steps=80, vmax=0.6)
        # refine from close above
        meta, vw = self.look()
        ests = []
        for cam in ('wrist', 'front'):
            if cam in vw:
                b, n = ball_center(vw[cam], near=ball, radius=0.06)
                if b is not None and n >= 10: ests.append(b)
        if ests:
            b = np.mean(ests, 0)
            if np.linalg.norm(b[:2] - ball[:2]) < 0.04: ball = b
        log('ball refined', np.round(ball, 4), 'from', len(ests))
        r.move([ball[0], ball[1], 0.08], down_yaw(yaw), grip=-1, max_steps=40, vmax=0.5)
        r.move([ball[0], ball[1], 0.0215], down_yaw(yaw), grip=-1, max_steps=40, vmax=0.2, tol=0.002)
        r.hold(12, 1.0)
        w = r.grip_width
        log('ball grasp width %.4f' % w)
        if not (0.030 < w < 0.050):
            r.hold(6, -1.0)
            return False
        r.move([ball[0], ball[1], z_safe], r.R, grip=1, max_steps=60, vmax=0.3)
        return True

    def watch_cube(self, target, max_looks=10, hold=4):
        """Hold still and observe until the cube stops moving."""
        prev = None
        for k in range(max_looks):
            meta, vw = self.look(); sc = self.scene(vw); cpos = self.best(sc, 'cube', ('front', 'wrist'))
            if cpos is not None:
                log('watch cube %s err %.4f' % (np.round(cpos, 4), np.linalg.norm(cpos[:2] - target[:2])))
                if prev is not None and np.linalg.norm(cpos[:2] - prev[:2]) < 0.002: return cpos
                prev = cpos
            self.r.hold(hold, self.r_grip if hasattr(self, 'r_grip') else 1.0)
        return prev

    def do_ball(self, views, cube, target, obst):
        r = self.r
        rp = None
        for cam in ('wrist', 'front'):
            if cam in views:
                rp = ramp_fit(views[cam])
                if rp is not None: break
        if rp is None:
            log('ball: no ramp found'); return False
        log('ramp: down %s slope %.1f low_edge %s high_edge %s s %s t %s zmax %.3f' % (
            np.round(rp['down'], 3), np.degrees(rp['slope']), np.round(rp['low_edge'], 3), np.round(rp['high_edge'], 3),
            np.round(rp['s_range'], 3), np.round(rp['t_range'], 3), rp['zmax']))
        ball = None
        for cam in ('wrist', 'front'):
            if cam in views:
                b, n = ball_center(views[cam])
                if b is not None and n >= 10: ball = b; break
        if ball is None:
            log('ball: no ball found'); return False
        yaw_c = cube_yaw(views['wrist']) if 'wrist' in views else 0.0
        w_dir = unit(target[:2] - cube[:2]); D = float(np.linalg.norm(target[:2] - cube[:2]))
        normals = [np.array([np.cos(yaw_c + k*np.pi/2), np.sin(yaw_c + k*np.pi/2)]) for k in range(4)]
        n_hit = max(normals, key=lambda n: n @ rp['down'])
        log('ball %s cube %s yaw %.1f target %s D %.3f dir %.1f face-normal %.1f ramp-down %.1f' % (
            np.round(ball, 3), np.round(cube, 3), np.degrees(yaw_c), np.round(target, 3), D,
            np.degrees(np.arctan2(w_dir[1], w_dir[0])), np.degrees(np.arctan2(n_hit[1], n_hit[0])),
            np.degrees(np.arctan2(rp['down'][1], rp['down'][0]))))
        z_safe = max(0.15, rp['zmax'] + 0.09, obst + 0.06)
        yaw = float(np.arctan2(rp['down'][1], rp['down'][0]))     # gripper x along roll direction; fingers close across it
        yaw = wrap(yaw)
        if yaw > np.pi/2: yaw -= np.pi
        if yaw < -np.pi/2: yaw += np.pi
        c_now = np.array(cube[:2], float)
        for shot in range(3):
            D = float(np.linalg.norm(target[:2] - c_now))
            if D < 0.008: break
            D_aim = max(0.0, D - 0.008) * (0.85 if shot == 0 else 0.97)
            sp = self.ball_shot_plan(rp, np.r_[c_now, 0.02], target, D_aim)
            log('shot %d: D %.3f aim %.3f -> release %s zc %.4f (surface %.4f, h %.4f, K %.2f) %s lat_ok %s base-dist %.3f' % (
                shot, D, D_aim, np.round(sp['p'], 4), sp['zc'], sp['zs'], sp['h'], sp['K'], sp['note'], sp['lat_ok'],
                np.linalg.norm(sp['p'] - BASE)))
            if not sp['lat_ok']: log('WARNING: release line near ramp side edge')
            if not reach_ok(sp['p'], lo=0.30, hi=0.74):
                log('release point unreachable; abort'); return False
            if shot > 0:
                # re-find ball
                meta, vw = self.look()
                ball = None
                for cam in ('front', 'wrist'):
                    if cam in vw:
                        b, n = ball_center(vw[cam])
                        if b is not None and n >= 8 and b[2] < 0.04: ball = b; break
                if ball is None or not reach_ok(ball[:2], lo=0.28, hi=0.74):
                    log('ball not found/reachable for next shot', ball); return False
            if not self.grasp_ball(ball, yaw, z_safe):
                log('ball grasp failed'); return False
            p = sp['p']; zc = sp['zc']
            r.move([p[0], p[1], z_safe], r.R, grip=1, max_steps=80, vmax=0.4)
            r.move([p[0], p[1], zc + 0.015], r.R, grip=1, max_steps=40, vmax=0.2)
            r.move([p[0], p[1], zc], r.R, grip=1, max_steps=40, vmax=0.06, tol=0.0015)
            log('release at', np.round(r.pos, 4))
            r.hold(4, 1.0)
            r.hold(6, -1.0)
            q = r.pos.copy(); q[2] += 0.06
            r.move(q, r.R, grip=-1, max_steps=12, vmax=0.25)
            # watch the cube until it stops
            last = None; c_end = None
            for k in range(10):
                r.hold(8, -1.0)
                meta, vw = self.look(); sc = self.scene(vw)
                c = self.best(sc, 'cube', prefer=('front', 'wrist'), nmin=10)
                if c is None: continue
                if last is not None and np.linalg.norm(c[:2] - last[:2]) < 0.001 and k >= 3:
                    c_end = c; break
                last = c; c_end = c
            if c_end is None:
                log('cube lost after shot'); return False
            moved = float(np.linalg.norm(c_end[:2] - c_now))
            err = float(np.linalg.norm(c_end[:2] - target[:2]))
            log('after shot %d: cube %s moved %.3f (aimed %.3f) target-err %.4f' % (shot, np.round(c_end, 3), moved, D_aim, err))
            if moved > 0.02:
                k_new = sp['K'] * moved / max(D_aim, 1e-3)
                self.k_ball = float(np.clip(0.2 * sp['K'] + 0.8 * k_new, 3.0, 25.0))
                log('ball K update %.2f -> %.2f' % (sp['K'], self.k_ball))
            c_now = c_end[:2]
            if err < 0.012: break
            # overshoot past the target along the line cannot be fixed by the ball
            if float((target[:2] - c_now) @ rp['down']) < -0.01:
                log('overshoot; stop'); break
            # move away up the ramp, high
            r.move([r.pos[0], r.pos[1], z_safe], r.R, grip=-1, max_steps=30, vmax=0.4)
        r.move([r.pos[0], r.pos[1], z_safe], r.R, grip=-1, max_steps=30, vmax=0.4)
        r.hold(10, -1.0)
        return True

    # ------------------------------------------------------------- pick & place
    def do_pick(self, views, cube, target, obst):
        r = self.r
        a = cube_yaw(views['wrist'])
        log('pick: cube yaw %.1f' % np.degrees(a))
        z_safe = max(0.15, obst + 0.07)
        r.move([r.pos[0], r.pos[1], z_safe], r.R, grip=-1, max_steps=40)
        self.rotate_to(a, r.pos.copy(), grip=-1)
        r.move([cube[0], cube[1], z_safe], down_yaw(a), grip=-1, max_steps=80)
        r.move([cube[0], cube[1], 0.07], down_yaw(a), grip=-1, max_steps=40, vmax=0.5)
        r.move([cube[0], cube[1], 0.02], down_yaw(a), grip=-1, max_steps=40, vmax=0.2, tol=0.003)
        r.hold(12, 1.0)
        log('pick grasp width %.4f' % r.grip_width)
        r.move([cube[0], cube[1], z_safe], r.R, grip=1, max_steps=60, vmax=0.3)
        r.move([target[0], target[1], z_safe], r.R, grip=1, max_steps=80, vmax=0.5)
        r.move([target[0], target[1], 0.06], r.R, grip=1, max_steps=40, vmax=0.3)
        r.move([target[0], target[1], 0.024], r.R, grip=1, max_steps=40, vmax=0.12, tol=0.003)
        r.hold(10, -1.0)
        r.move([target[0], target[1], 0.12], r.R, grip=-1, max_steps=40, vmax=0.3)
        r.hold(10, -1.0)
        return True

    # ------------------------------------------------------------- push
    def do_push(self, views, cube, target, obst):
        r = self.r
        z_safe = max(0.12, obst + 0.06)
        r.move([r.pos[0], r.pos[1], z_safe], r.R, grip=1, max_steps=40)
        r.hold(8, 1.0)
        for it in range(3):
            d = unit(target[:2] - cube[:2]); dist = float(np.linalg.norm(target[:2] - cube[:2]))
            if dist < 0.008: break
            y = float(np.arctan2(d[1], d[0]))
            if y > np.pi/2: y -= np.pi
            if y < -np.pi/2: y += np.pi
            back = 0.02 + 0.012
            pre = cube[:2] - (back + 0.03) * d
            end = target[:2] - (back - 0.003) * d
            log('push %d: cube %s dist %.3f yaw %.1f' % (it, np.round(cube, 3), dist, np.degrees(y)))
            r.move([r.pos[0], r.pos[1], z_safe], r.R, grip=1, max_steps=30)
            self.rotate_to(y, r.pos.copy(), grip=1)
            r.move([pre[0], pre[1], z_safe], down_yaw(y), grip=1, max_steps=80)
            r.move([pre[0], pre[1], 0.02], down_yaw(y), grip=1, max_steps=40, vmax=0.25, tol=0.003)
            r.move([end[0], end[1], 0.02], down_yaw(y), grip=1, max_steps=80, vmax=0.1)
            p = r.pos.copy(); p[:2] -= 0.04 * d
            r.move(p, r.R, grip=1, max_steps=20, vmax=0.1)
            r.move([p[0], p[1], z_safe], r.R, grip=1, max_steps=30, vmax=0.3)
            meta, vw = self.look(); sc = self.scene(vw)
            c = self.best(sc, 'cube', prefer=('wrist', 'front'))
            if c is None: break
            cube = c
            log('after push %d: cube %s err %.3f' % (it, np.round(c, 3), np.linalg.norm(c[:2] - target[:2])))
            if np.linalg.norm(c[:2] - target[:2]) < 0.012: break
        r.hold(10, 1.0)
        return True

def main(ctx):
    log('controller start')
    c = Ctl(ctx)
    try:
        meta, views = c.look()
        log('state', np.round(c.r.state, 3).tolist(), 'remaining', c.r.remaining)
        manner = 'hook'
        try:
            mp = demo_mod.find_manifest(meta)
            log('manifest', mp)
            info = demo_mod.classify2(mp, log=log)
            log('demo', info); manner = info['manner']
        except Exception as e:
            log('demo classify failed', repr(e)); traceback.print_exc()
    except Exception as e:
        log('EXCEPTION at start', repr(e)); traceback.print_exc(); return
    for attempt in range(3):
        try:
            if attempt > 0:
                meta, views = c.look()
            run_attempt(c, views, manner)
            # stay still a little: a scene reset here means the attempt was judged a failure -> retry
            for _ in range(5):
                c.r.hold(8, c.r_grip)
            break
        except SceneReset as e:
            log('attempt %d: scene reset (%s); restarting from fresh observation' % (attempt, e))
            continue
        except EpisodeEnded as e:
            log('episode ended', repr(e)); break
        except Unreachable as e:
            log('attempt %d: unreachable/snap (%r); recovering and retrying' % (attempt, e))
            try:
                p = c.r.pos.copy(); p[2] = max(p[2], 0.25)
                v = p[:2] - BASE; dd = np.linalg.norm(v)
                if dd < 0.42: p[:2] = BASE + v / max(dd, 1e-6) * 0.45
                if dd > 0.70: p[:2] = BASE + v / dd * 0.62
                c.r.move(p, down_yaw(float(np.clip(yaw_of(c.r.R), -1.6, 1.6))), grip=c.r_grip, max_steps=60, vmax=0.3)
            except EpisodeEnded:
                break
            except Exception as e2:
                log('recovery failed', repr(e2))
            continue
        except Exception as e:
            log('EXCEPTION', repr(e)); traceback.print_exc(); break
    try:
        if not c.r.ended:
            meta, vw = c.look(); sc = c.scene(vw)
            log('final scene', {k: {kk: (np.round(vv, 3).tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in sc.items()})
    except Exception as e:
        log('final look failed', repr(e))
    log('done steps=%d remaining=%s ended=%s' % (c.r.steps, c.r.remaining, c.r.ended))

def run_attempt(c, views, manner):
    sc = c.scene(views)
    log('scene', {k: {kk: (np.round(vv, 3).tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in sc.items()})
    cube = c.best(sc, 'cube'); target = c.best(sc, 'target')
    obst = obstacle_height(views['wrist']) if 'wrist' in views else 0.2
    log('manner', manner, 'cube', cube, 'target', target, 'obst %.3f' % obst)
    if cube is None or target is None:
        log('missing cube/target; abort'); return False
    c.target0 = target
    if manner in ('hook', 'peg'):
        return c.do_tool(views, cube, target, obst, manner)
    if manner == 'ball':
        return c.do_ball(views, cube, target, obst)
    if manner == 'lever':
        res = do_lever(c, views, cube, target, log)
        log('lever result', res)
        c.watch_cube(target)
        return res
    if manner == 'pan':
        log('pan method not implemented; falling back to hook/peg tool'); return c.do_tool(views, cube, target, obst, 'hook')
    return dict(pick=c.do_pick, push=c.do_push)[manner](views, cube, target, obst)
