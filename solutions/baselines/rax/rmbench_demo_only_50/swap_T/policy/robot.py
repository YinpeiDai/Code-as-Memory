"""Robot I/O over the supplied ctx: observation parsing, state, stepping, perception."""
import json
import os
import time

import numpy as np

import parse
import percep
from geom import rotvec_to_R, R_to_rotvec, quat_wxyz_to_R, rot_angle

HERE = os.path.dirname(os.path.abspath(__file__))
POS_SCALE = 0.05
ROT_SCALE = 0.5


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        ref = np.load(os.path.join(HERE, 'ref.npz'))
        self.K = ref['head_K'].astype(float)
        self.E = ref['head_E'].astype(float)
        self.bg_depth = ref['bg_depth'].astype(float)
        self.bg_valid = ref['bg_valid'].astype(bool)
        self.bg_rgb = ref['bg_rgb'].astype(float)
        self.home = {}
        for arm in ('left', 'right'):
            h = ref[arm + '_home'].astype(float)
            self.home[arm] = (h[:3], quat_wxyz_to_R(h[3:]))
        self.layout = None          # chosen state candidate name
        self.pos_off = {'left': np.zeros(3), 'right': np.zeros(3)}
        self.rot_off = {'left': np.eye(3), 'right': np.eye(3)}
        self.g_scale = {'left': 1.0, 'right': 1.0}
        self.g_flip = False
        self.p = {}
        self.R = {}
        self.g = {}
        self.grip_cmd = {'left': -1.0, 'right': -1.0}
        self.ended = False
        self.success = None
        self.steps = 0
        self.step_limit = None
        self.steps_left = None
        self.head_rgb_hint = None
        self.depth_choice = None    # (hint, scale)
        self.last_obs = None
        self.step_id = None
        self.t0 = time.time()
        self.calls = 0
        self.rot_frame = 'world'     # frame of rotation deltas (documented: world)
        self.rot_checked = False

    # ------------------------------------------------------------ low-level
    def call(self, tool, **kw):
        self.calls += 1
        return self.ctx.call(tool, **kw)

    def _flags(self, objs):
        ended = parse.find_flag(objs, ('episode_ended', 'ended', 'done', 'terminated', 'truncated'))
        succ = parse.find_flag(objs, ('task_complete', 'success', 'task_success', 'succeeded'))
        if succ:
            self.success = True
        if ended:
            self.ended = True
        if succ and parse.find_flag(objs, ('episode_ended',)) is None and ended is None:
            # task complete usually ends the episode
            self.ended = True
        rem = parse.find_int(objs, ('remaining_steps', 'steps_remaining', 'remaining', 'step_budget_remaining'))
        if rem is not None:
            self.steps_left = rem
        lim = parse.find_int(objs, ('step_limit', 'max_steps', 'episode_step_limit', 'max_episode_steps'))
        if lim is not None:
            self.step_limit = lim
        sid = parse.find_int(objs, ('step_id', 'observation_step_id', 'obs_step_id'))
        if sid is not None:
            self.step_id = sid

    def _plausible(self, c, thr=0.2):
        if not self.p:
            return True
        try:
            for arm in ('left', 'right'):
                pos = np.array(c[2][arm][0], float) - self.pos_off[arm]
                if not np.all(np.isfinite(pos)) or np.linalg.norm(pos - self.p[arm]) > thr:
                    return False
            return True
        except Exception:
            return False

    def _state_from(self, objs, initial=False, force=False):
        cands = parse.state_candidates(objs)
        if not cands:
            return False
        if not initial:
            ok = [c for c in cands if self._plausible(c)]
            if not ok and not force:
                return False
            cands = ok or cands
        chosen = None
        if self.layout is not None:
            for c in cands:
                if c[1] == self.layout:
                    chosen = c
                    break
        if chosen is None:
            # pick the candidate closest to the known home (initially) or to last state
            best = None
            for c in cands:
                try:
                    d = 0.0
                    for arm in ('left', 'right'):
                        pos = np.array(c[2][arm][0])
                        ref = self.home[arm][0] if (initial or arm not in self.p) else self.p[arm] + self.pos_off[arm]
                        d += np.linalg.norm(pos - ref)
                    score = d - 0.05 * c[0]
                    if best is None or score < best[0]:
                        best = (score, c)
                except Exception:
                    continue
            if best is None:
                return False
            chosen = best[1]
            self.layout = chosen[1]
            self.log('state layout chosen: %s (key %s) score %.3f' % (chosen[1], chosen[3], best[0]))
        d = chosen[2]
        for arm in ('left', 'right'):
            pos, rot, g = d[arm]
            pos = np.array(pos, float)
            if rot[0] == 'rotvec':
                R = rotvec_to_R(rot[1])
            else:
                R = quat_wxyz_to_R(rot[1])
            if initial:
                hp, hR = self.home[arm]
                dp = pos - hp
                if np.linalg.norm(dp) > 0.03:
                    self.log('WARN %s home position mismatch %s -> using offset' % (arm, np.round(dp, 4)))
                    self.pos_off[arm] = dp
                ang = rot_angle(hR.T @ R)
                if ang > np.radians(8):
                    self.log('WARN %s home orientation mismatch %.1f deg -> tool offset' % (arm, np.degrees(ang)))
                    self.rot_off[arm] = hR.T @ R      # R_obs = R_true @ C
                if g is not None and abs(g) > 1e-6:
                    if g < 0.3:
                        self.log('WARN %s initial gripper value %.3f (expected open)' % (arm, g))
                    self.g_scale[arm] = abs(g) if abs(g) > 0.3 else 1.0
            self.p[arm] = pos - self.pos_off[arm]
            self.R[arm] = R @ self.rot_off[arm].T
            self.g[arm] = (g / self.g_scale[arm]) if g is not None else None
        return True

    def observe(self, initial=False):
        rep = self.call('rmbench_observe')
        self.last_obs = rep
        objs = parse.json_objs(rep)
        self._flags(objs)
        ok = self._state_from(objs, initial=initial, force=True)
        if initial:
            self.log('obs json: ' + parse.compact(objs))
            kinds = [(b.get('type'), b.get('mimeType')) for b in parse.blocks(rep) if isinstance(b, dict)]
            self.log('obs blocks: %s' % kinds)
        if not ok:
            self.log('WARN could not parse state from observation')
        return rep, objs, ok

    def status(self):
        try:
            rep = self.call('rmbench_status')
            objs = parse.json_objs(rep)
            self._flags(objs)
            return objs
        except Exception as e:
            self.log('status failed: %r' % e)
            return []

    def send(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        rep = self.call('rmbench_step', actions=rows)
        self.steps += len(rows)
        objs = parse.json_objs(rep)
        self._flags(objs)
        ok = self._state_from(objs)
        if not ok and not self.ended:
            self.observe()
        if self.ended:
            raise EpisodeEnded()
        return rep

    # ------------------------------------------------------------ motion
    def row_for(self, targets, vmax, wmax, gain=1.0):
        row = []
        for arm in ('left', 'right'):
            dp = np.zeros(3)
            dr = np.zeros(3)
            if arm in targets and targets[arm] is not None and arm in self.p:
                pt, Rt = targets[arm]
                if pt is not None:
                    e = (np.asarray(pt) - self.p[arm]) * gain
                    n = np.linalg.norm(e)
                    if n > vmax:
                        e = e * vmax / n
                    dp = e / POS_SCALE
                if Rt is not None:
                    w = R_to_rotvec(Rt @ self.R[arm].T) * gain
                    n = np.linalg.norm(w)
                    if n > wmax:
                        w = w * wmax / n
                    if self.rot_frame == 'local':
                        w = self.R[arm].T @ w
                    dr = w / ROT_SCALE
            row += list(np.clip(dp, -1, 1)) + list(np.clip(dr, -1, 1)) + [self.grip_cmd[arm]]
        return row

    def errors(self, targets):
        out = {}
        for arm, tg in targets.items():
            if tg is None or arm not in self.p:
                continue
            pt, Rt = tg
            ep = np.linalg.norm(np.asarray(pt) - self.p[arm]) if pt is not None else 0.0
            er = rot_angle(Rt @ self.R[arm].T) if Rt is not None else 0.0
            out[arm] = (ep, er)
        return out

    def goto(self, targets, vmax=0.03, wmax=0.2, tol_p=0.003, tol_r=0.03, max_steps=60, label=''):
        """Closed-loop move of one or both arms to (pos, R) targets."""
        best = None
        stall = 0
        gain = 1.0
        e_start = self.errors(targets)
        for k in range(max_steps):
            errs = self.errors(targets)
            if not self.rot_checked and k == 5:
                self._check_rot_frame(e_start, errs, wmax)
            if errs and all(e[0] < tol_p and e[1] < tol_r for e in errs.values()):
                self.log('goto %s ok in %d steps errs %s' % (label, k, fmt_err(errs)))
                return True
            tot = sum(e[0] + 0.05 * e[1] for e in errs.values()) if errs else 0
            if best is None or tot < best - 1e-4:
                best = tot
                stall = 0
            else:
                stall += 1
            near = all(e[0] < 0.015 and e[1] < 0.15 for e in errs.values())
            if near and stall >= 3:
                gain = min(gain + 0.25, 2.0)
            if stall >= 12:
                self.log('goto %s stalled at %s' % (label, fmt_err(errs)))
                return all(e[0] < 3 * tol_p and e[1] < 3 * tol_r for e in errs.values())
            self.send([self.row_for(targets, vmax, wmax, gain)])
        errs = self.errors(targets)
        self.log('goto %s max_steps errs %s' % (label, fmt_err(errs)))
        return all(e[0] < 3 * tol_p and e[1] < 3 * tol_r for e in errs.values())

    def _check_rot_frame(self, e0, e1, wmax):
        big = [a for a in e0 if a in e1 and e0[a][1] > 0.6]
        if not big:
            return
        self.rot_checked = True
        dec = [e0[a][1] - e1[a][1] for a in big]
        self.log('rot-frame check: decrease %s rad over 5 steps (frame %s)' % (np.round(dec, 3), self.rot_frame))
        self.rot_switches = getattr(self, 'rot_switches', 0)
        if max(dec) < 0.05 and self.rot_switches < 2:
            self.rot_switches += 1
            self.rot_frame = 'local' if self.rot_frame == 'world' else 'world'
            self.rot_checked = False   # re-check after switching
            self.log('WARN rotation not converging -> switching rotation-delta frame to %s' % self.rot_frame)

    def hold(self, n, targets=None):
        """Hold the current pose (or targets) for n steps with the current gripper commands."""
        for _ in range(n):
            tg = targets if targets is not None else {}
            self.send([self.row_for(tg, 0.01, 0.05)])

    def gripper(self, cmds, n=12, targets=None, n_max=None):
        """Command grippers; run at least n steps, and up to n_max until the opening settles."""
        for arm, c in cmds.items():
            self.grip_cmd[arm] = float(c)
        hist = []
        n_max = n_max or n
        for k in range(n_max):
            tg = targets if targets is not None else {}
            self.send([self.row_for(tg, 0.01, 0.05)])
            hist.append({a: self.g.get(a) for a in cmds})
            if k + 1 >= n and len(hist) >= 4:
                try:
                    settled = all(abs(hist[-1][a] - hist[-4][a]) < 0.01 for a in cmds)
                except TypeError:
                    settled = True
                if settled:
                    break
        self.log('gripper %s -> %s' % (cmds, {a: (None if self.g.get(a) is None else round(self.g[a], 3)) for a in cmds}))
        return hist

    # ------------------------------------------------------------ perception
    def head_images(self, rep=None):
        """Return (rgb, depth_mm or None) of the head camera from an observation reply."""
        if rep is None:
            rep, _, _ = self.observe()
        arrs = parse.collect_arrays(rep)
        rgbs = []
        deps = []
        for a, hint in arrs:
            a = np.asarray(a)
            if a.ndim == 3 and a.shape[2] in (3, 4) and a.dtype == np.uint8:
                rgbs.append((a[..., :3], hint))
            elif a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1):
                deps.append((a.reshape(a.shape[0], a.shape[1]).astype(float), hint))
            elif a.ndim == 3 and a.shape[2] in (3, 4) and a.dtype != np.uint8:
                deps.append((a[..., 0].astype(float), hint))
        rgb = None
        best = None
        for a, hint in rgbs:
            if a.shape[:2] != (240, 320):
                continue
            diff = np.abs(a.astype(float) - self.bg_rgb).mean()
            h = hint.lower()
            bonus = -15 if 'head' in h else (10 if 'wrist' in h else 0)
            sc = diff + bonus
            if best is None or sc < best[0]:
                best = (sc, a, hint, diff)
        if best is not None:
            rgb = best[1]
            if self.head_rgb_hint != best[2]:
                self.log('head rgb chosen: %s (diff %.1f) among %d rgb' % (best[2][:160], best[3], len(rgbs)))
                self.head_rgb_hint = best[2]
        depth = None
        bestd = None
        for a, hint in deps:
            if a.shape != (240, 320):
                continue
            a = np.where(np.isfinite(a), a, 0)
            pos = a > 0
            if pos.mean() < 0.3:
                continue
            for flip in ('none', 'rot180', 'ud', 'lr'):
                af = flipped(a, flip)
                posf = flipped(pos, flip)
                for scale in (1.0, 1000.0, 10.0, 0.1, 0.001):
                    d = af * scale
                    m = self.bg_valid & posf
                    if m.sum() < 1000:
                        continue
                    err = np.median(np.abs(d[m] - self.bg_depth[m]))
                    h = hint.lower()
                    sc = err + (-2 if 'head' in h else 0) + (0 if flip == 'none' else 1)
                    if bestd is None or sc < bestd[0]:
                        bestd = (sc, d, hint, scale, err, flip)
        if bestd is not None and bestd[4] < 25:
            depth = bestd[1]
            if bestd[5] != 'none' and rgb is not None:
                rgb = flipped(rgb, bestd[5])
                self.log('NOTE head images flipped (%s) relative to demo frames' % bestd[5])
            if self.depth_choice != (bestd[2], bestd[3]):
                self.log('head depth chosen: %s scale %g median bg err %.1f mm among %d depth' % (
                    bestd[2][:160], bestd[3], bestd[4], len(deps)))
                self.depth_choice = (bestd[2], bestd[3])
        elif deps:
            self.log('WARN no depth matched background (best %s)' % (None if bestd is None else round(bestd[4], 1)))
        return rgb, depth

    def perceive(self, rep=None, use_p2p=True):
        """Return {'red': pose, 'blue': pose} using depth, pixel_to_position or plane fallback."""
        if rep is None:
            rep, _, _ = self.observe()
        rgb, depth = self.head_images(rep)
        out = {}
        if rgb is None:
            self.log('WARN no head rgb')
            return out
        ms = percep.color_masks(rgb)
        for col in ('red', 'blue'):
            m = ms[col]
            res = None
            if depth is not None:
                res = percep.pose_from_points(percep.mask_points(m, depth, self.K, self.E))
                if res is not None:
                    res['method'] = 'depth'
            if depth is not None:
                if res is not None:
                    out[col] = res
                continue            # depth is authoritative: block not on the table
            p2p_ok = False
            if res is None and use_p2p and m.sum() > 30 and getattr(self, 'p2p_works', None) is not False:
                try:
                    res, p2p_ok = self.perceive_p2p(m)
                    if p2p_ok:
                        self.p2p_works = True
                    if res is not None:
                        res['method'] = 'p2p'
                except Exception as e:
                    self.log('p2p failed: %r' % e)
                    if not getattr(self, 'p2p_works', False):
                        self.p2p_works = False
            if p2p_ok:
                if res is not None:
                    out[col] = res
                continue
            if res is None and m.sum() > 30:
                P = percep.plane_points(percep.top_face_pixels(rgb, m), self.K, self.E)
                P = percep.roi_filter(P, zlo=0.7, zhi=0.9)
                if len(P) > 30:
                    P = percep.largest_cluster_xy(P)
                    res = percep.pose_from_xy(P[:, :2], percep.TOP_Z)
                    res['method'] = 'plane'
            if res is not None:
                out[col] = res
        return out

    def perceive_p2p(self, mask):
        if self.step_id is None:
            return None, False
        v, u = np.nonzero(mask)
        idx = np.arange(len(u))
        if len(idx) > 192:
            idx = np.linspace(0, len(u) - 1, 192).astype(int)
        pts = []
        for s in range(0, len(idx), 32):
            sel = idx[s:s + 32]
            selections = [{'camera': 'head', 'u': float(u[i]), 'v': float(v[i])} for i in sel]
            rep = self.call('rmbench_pixel_to_position', observation_step_id=int(self.step_id),
                            selections=selections, depth_window_radius=0)
            P = percep.parse_points_reply(rep, len(sel))
            if P is None:
                self.log('p2p reply unparsed: ' + parse.compact(parse.json_objs(rep), 600))
                return None, False
            pts.append(P)
        P = np.concatenate(pts)
        return percep.pose_from_points(P, min_pts=25), True


def flipped(a, how):
    if how == 'rot180':
        return a[::-1, ::-1]
    if how == 'ud':
        return a[::-1]
    if how == 'lr':
        return a[:, ::-1]
    return a


def fmt_err(errs):
    return {a: (round(e[0] * 1000, 1), round(np.degrees(e[1]), 1)) for a, e in errs.items()}
