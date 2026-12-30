"""Robot interface: observe / step / servo primitives over the MCP ctx."""
import json
import time

import numpy as np

import camgeo
import obsparse

GAIN = np.array([0.0095, 0.013, 0.012])  # m per step per unit action (fitted on demos)
TARGET_ROTVEC = np.array([np.pi, 0.0, 0.0])  # gripper pointing down, yaw 0


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.steps = 0
        self.step_limit = None
        self.ended = False
        self.success = False
        self.last = None
        self.depth_mode = None        # chosen interpretation name for wrist depth
        self.depth_mode_agent = None
        self.p2p_ok = None            # pixel_to_position works?
        self.dead_pos = None          # dead-reckoned position if the state is missing
        self.n_obs = 0
        self.t0 = time.time()

    # ------------------------------------------------------------------ raw calls
    def status(self):
        try:
            r = self.ctx.call('arena_status')
            objs = obsparse.json_blocks(r)
            self.log('arena_status: ' + json.dumps(objs)[:3000])
            for o in objs:
                for p, v in obsparse.walk(o):
                    if p and isinstance(v, int) and not isinstance(v, bool):
                        k = '/'.join(p).lower()
                        if 'remaining' in k and 'step' in k:
                            self.step_limit = self.steps + v
                        elif self.step_limit is None and ('step_limit' in k or 'max_steps' in k or 'horizon' in k):
                            self.step_limit = v
            if obsparse.find_bool_flag(objs, ['episode_ended', 'ended', 'done']):
                self.ended = True
            return objs
        except Exception as e:
            self.log('arena_status failed: %r' % (e,))
            return None

    def observe(self):
        r = self.ctx.call('arena_observe')
        ob = obsparse.parse_observation(r)
        self.n_obs += 1
        if self.n_obs <= 2:
            try:
                self._describe(r, ob)
            except Exception as e:
                self.log('describe failed %r' % (e,))
        if ob.pos is None:
            # derive from a live wrist extrinsic if present, else dead reckoning
            if self.dead_pos is not None:
                ob.pos = self.dead_pos.copy()
                ob.notes.append('dead-reckoned pos')
        else:
            self.dead_pos = np.array(ob.pos, float)
        if ob.aa is None:
            ob.aa = TARGET_ROTVEC.copy()
        if ob.ended:
            self.ended = True
        if ob.success:
            self.success = True
        self.last = ob
        return ob

    def _describe(self, r, ob):
        blocks = obsparse.content_blocks(r)
        desc = []
        for b in blocks:
            if isinstance(b, dict):
                d = {k: (v if not isinstance(v, str) or len(v) < 200 else '<%d chars>' % len(v)) for k, v in b.items()}
                if b.get('type') == 'text':
                    d['text'] = b.get('text', '')[:1500]
                desc.append(d)
        self.log('OBS blocks: ' + json.dumps(desc, default=str)[:6000])
        self.log('OBS parsed: step_id=%s pos=%s aa=%s fingers=%s rgb=%s depth=%s K=%s E=%s notes=%s' % (
            ob.step_id, ob.pos, ob.aa, ob.fingers,
            {k: v.shape for k, v in ob.rgb.items()}, {k: (v.shape, str(v.dtype)) for k, v in ob.depth_raw.items()},
            list(ob.K), {k: [x[0] for x in v] for k, v in ob.E.items()}, ob.notes))

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        if self.step_limit is not None:
            left = self.step_limit - self.steps
            if left <= 0:
                self.ended = True
                raise EpisodeEnded()
            rows = rows[:left]
        r = self.ctx.call('arena_step', actions=rows)
        self.steps += len(rows)
        if self.dead_pos is not None:
            self.dead_pos = self.dead_pos + GAIN * np.array([r_[0:3] for r_ in rows]).sum(0)
        objs = obsparse.json_blocks(r)
        if obsparse.find_bool_flag(objs, ['task_complete', 'success', 'task_success']):
            self.success = True
            self.log('task_complete reported at step %d' % self.steps)
        if obsparse.find_bool_flag(objs, ['episode_ended', 'ended', 'done', 'terminated', 'truncated']):
            self.ended = True
            self.log('episode ended at step %d' % self.steps)
        return r

    # ------------------------------------------------------------------ motion
    def rot_action(self, aa):
        try:
            Rc = camgeo.rotvec_to_matrix(aa)
            Rt = camgeo.rotvec_to_matrix(TARGET_ROTVEC)
            err = camgeo.matrix_to_rotvec(Rt @ Rc.T)
            if np.linalg.norm(err) < 0.02:
                return np.zeros(3)
            return np.clip(err * 2.0, -0.3, 0.3)
        except Exception:
            return np.zeros(3)

    def servo(self, target, grip, tol=0.004, max_steps=160, chunk=8, vmax=1.0, T=3.0, stall_steps=3,
              label=''):
        """Closed-loop move of the tcp to target (world xyz). Returns (reached, ob)."""
        target = np.asarray(target, float)
        used = 0
        stall = 0
        prev = None
        ob = self.observe()
        while True:
            if ob.pos is None:
                self.log('servo %s: no position' % label)
                return False, ob
            err = target - ob.pos
            if np.linalg.norm(err) < tol:
                return True, ob
            if used >= max_steps:
                self.log('servo %s: max steps, err=%s' % (label, np.round(err, 4)))
                return False, ob
            if prev is not None:
                if np.linalg.norm(ob.pos - prev) < 0.0015:
                    stall += 1
                    if stall >= stall_steps:
                        self.log('servo %s: stalled at %s err=%s' % (label, np.round(ob.pos, 4), np.round(err, 4)))
                        return False, ob
                else:
                    stall = 0
            prev = ob.pos.copy()
            ra = self.rot_action(ob.aa)
            p = ob.pos.copy()
            rows = []
            n = int(min(chunk, max_steps - used))
            for i in range(n):
                e = target - p
                a = np.clip(e / (GAIN * T), -vmax, vmax)
                p = p + GAIN * a
                rows.append([a[0], a[1], a[2], ra[0], ra[1], ra[2], grip])
                ra = ra * 0.93
                if np.linalg.norm(target - p) < tol * 0.4:
                    break
            self.step(rows)
            used += len(rows)
            ob = self.observe()

    def hold(self, n, grip):
        rows = [[0, 0, 0, 0, 0, 0, grip]] * int(n)
        self.step(rows)
        return self.observe()

    def gripper(self, grip, min_steps=6, max_steps=30):
        """Actuate the gripper until the fingers stop moving."""
        ob = self.hold(min_steps, grip)
        used = min_steps
        prev = ob.gap()
        while used < max_steps:
            ob = self.hold(4, grip)
            used += 4
            g = ob.gap()
            if g is None or prev is None or abs(g - prev) < 0.0008:
                break
            prev = g
        return ob

    # ------------------------------------------------------------------ perception helpers
    def wrist_geometry(self, ob):
        """Return (P world HxWx3, depth_m HxW, rgb) for the wrist camera, or None."""
        rgb = ob.rgb.get('wrist')
        K = ob.K.get('wrist')
        if K is None or K.shape != (3, 3) or not (50 < K[0, 0] < 1000):
            K = camgeo.WRIST_K
        E, src = camgeo.pick_wrist_E(ob.E.get('wrist'), ob.pos, ob.aa)
        if E is None:
            return None
        raw = ob.depth_raw.get('wrist')
        if raw is not None and rgb is not None and raw.shape[:2] == rgb.shape[:2]:
            cands = camgeo.depth_candidates(raw)
            chosen = None
            if self.depth_mode is not None:
                chosen = [c for c in cands if c[0] == self.depth_mode]
            if not chosen:
                chosen = self._choose_depth(ob, cands, K, E)
            if chosen:
                name, d = chosen[0]
                return camgeo.backproject(d, K, E), d, rgb
        if rgb is not None:
            return self._p2p_dense(ob, rgb, K, E)
        return None

    def _choose_depth(self, ob, cands, K, E):
        scored = []
        H = cands[0][1].shape[0] if cands else 0
        for name, d in cands:
            P = camgeo.backproject(d, K, E)
            s = camgeo.plane_score(P)
            # gripper mount close to camera at the bottom rows of the wrist image
            bot = np.nanmedian(d[-10:, :]); top = np.nanmedian(d[:10, :])
            if np.isfinite(bot) and np.isfinite(top) and bot < 0.2 and bot < top:
                s += 0.3
            scored.append((s, name, d))
        scored.sort(key=lambda x: -x[0])
        # optional validation with arena_pixel_to_position
        if self.p2p_ok is not False and ob.step_id is not None:
            try:
                sel = [(64, 64), (192, 64), (128, 128), (64, 160), (192, 160), (128, 40)]
                r = self.ctx.call('arena_pixel_to_position', observation_step_id=int(ob.step_id),
                                  selections=[{'camera': 'wrist', 'u': float(u), 'v': float(v)} for u, v in sel])
                pts = obsparse.parse_points(r, len(sel))
                good = [(uv, p) for uv, p in zip(sel, pts) if p is not None and np.all(np.isfinite(p))]
                self.log('p2p check: %s' % [(uv, np.round(p, 3).tolist()) for uv, p in good])
                if len(good) >= 3:
                    self.p2p_ok = True
                    best = None
                    for s, name, d in scored:
                        P = camgeo.backproject(d, K, E)
                        errs = [np.linalg.norm(P[v, u] - p) for (u, v), p in good if np.all(np.isfinite(P[v, u]))]
                        if errs:
                            e = float(np.median(errs))
                            if best is None or e < best[0]:
                                best = (e, name, d)
                    self.log('p2p depth-mode errors best=%s' % (best[:2] if best else None,))
                    if best is not None and best[0] < 0.02:
                        self.depth_mode = best[1]
                        return [(best[1], best[2])]
                else:
                    self.p2p_ok = False
            except Exception as e:
                self.log('p2p check failed %r' % (e,))
                self.p2p_ok = False
        if scored and scored[0][0] > 0.15:
            self.depth_mode = scored[0][1]
            self.log('depth mode by plane score: %s (%.2f) all=%s' % (scored[0][1], scored[0][0],
                                                                       [(round(s, 2), n) for s, n, _ in scored]))
            return [(scored[0][1], scored[0][2])]
        self.log('no plausible depth interpretation: %s' % [(round(s, 2), n) for s, n, _ in scored])
        return None

    def _p2p_dense(self, ob, rgb, K, E, stride=4):
        """Fallback: build a coarse point map via arena_pixel_to_position."""
        if self.p2p_ok is False or ob.step_id is None:
            return None
        H, W = rgb.shape[:2]
        us = np.arange(stride // 2, W, stride); vs = np.arange(stride // 2, int(H * 0.85), stride)
        grid = [(int(u), int(v)) for v in vs for u in us]
        P = np.full((H, W, 3), np.nan)
        try:
            for i in range(0, len(grid), 32):
                sel = grid[i:i + 32]
                r = self.ctx.call('arena_pixel_to_position', observation_step_id=int(ob.step_id),
                                  selections=[{'camera': 'wrist', 'u': float(u), 'v': float(v)} for u, v in sel])
                pts = obsparse.parse_points(r, len(sel))
                for (u, v), p in zip(sel, pts):
                    if p is not None:
                        P[v - stride // 2:v + stride // 2, u - stride // 2:u + stride // 2] = p
        except Exception as e:
            self.log('p2p dense failed %r' % (e,))
            self.p2p_ok = False
            return None
        C = camgeo.camera_centre(E)
        d = np.linalg.norm(P - C, axis=-1)  # approx (range not z-depth); only used for masking
        self.log('p2p dense map built (%d calls)' % ((len(grid) + 31) // 32))
        return P, d, rgb
