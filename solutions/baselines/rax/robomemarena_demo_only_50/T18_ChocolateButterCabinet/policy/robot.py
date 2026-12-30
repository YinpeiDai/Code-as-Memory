"""Robot interface: observation parsing, closed-loop motion, point queries."""
import json
import os
import time
import numpy as np

import mcpio
from geometry import (AGENT_K, AGENT_E, WRIST_K, wrist_extrinsic, backproject_depth, orientation_error)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = '/workspace/output'


class EpisodeEnded(Exception):
    pass


class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT, exist_ok=True)
            self.f = open(os.path.join(OUT, 'controller_log.txt'), 'a')
        except Exception:
            self.f = None

    def __call__(self, *a):
        msg = '[%7.1f] ' % (time.time() - self.t0) + ' '.join(str(x) for x in a)
        print(msg, flush=True)
        if self.f:
            try:
                self.f.write(msg + '\n'); self.f.flush()
            except Exception:
                pass


class Obs:
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.steps = 0
        self.ended = False
        self.success = None
        self.state = None
        self.prev_pos = None
        self.vel = np.zeros(3)
        self.p2p_ok = None        # pixel_to_position works?
        self.step_limit = None
        try:
            self.template = np.load(os.path.join(HERE, 'agent_template.npy'))
        except Exception:
            self.template = None
        self.grip_cmd = -1.0
        self.obs = None
        self.state_from_step = True

    # ------------------------------------------------------------------ calls
    def call(self, tool, **kw):
        return self.ctx.call(tool, **kw)

    def status(self):
        try:
            r = self.call('arena_status')
            metas = mcpio.text_json(r)
            self.log('arena_status:', json.dumps(metas)[:1500])
            for k in ('remaining_steps', 'steps_remaining', 'remaining', 'max_steps', 'step_limit', 'horizon'):
                v = mcpio.find_key(metas, [k])
                if v is not None:
                    self.log('step budget key', k, v)
                    if self.step_limit is None:
                        self.step_limit = int(v)
            e, s = mcpio.episode_flags(metas)
            if e:
                self.ended = True
            return metas
        except Exception as ex:
            self.log('arena_status failed', repr(ex)[:300])
            return None

    def observe(self, need_images=True):
        r = self.call('arena_observe')
        metas = mcpio.text_json(r)
        o = Obs()
        o.metas = metas
        o.step_id = None
        for k in ('step_id', 'observation_step_id', 'obs_step_id'):
            v = mcpio.find_key(metas, [k])
            if v is not None:
                o.step_id = int(v); break
        if o.step_id is None:
            v = mcpio.find_key(metas, ['step', 'steps', 'step_index'])
            if v is not None:
                o.step_id = int(v)
        st = mcpio.parse_state(metas, prefer_src=getattr(self, 'state_src', None), near_start=self.state is None)
        if st is not None and getattr(self, 'state_src', None) is None:
            self.state_src = st['src']
            self.log('state source locked:', st['src'], np.round(st['pos'], 3).tolist())
        o.state = st
        if st is not None:
            self._set_state(st)
        ended, succ = mcpio.episode_flags(metas)
        if ended:
            self.ended = True
        if succ:
            self.success = True
        o.agent_rgb = o.wrist_rgb = o.agent_depth = o.wrist_depth = None
        if need_images:
            self._assign_images(o, mcpio.images(r))
        self.obs = o
        return o

    def _assign_images(self, o, imgs):
        rgbs = [i for i in imgs if mcpio.is_rgb(i) and i['arr'].shape[0] >= 64]
        deps = [i for i in imgs if mcpio.is_depth(i)]
        cam_of = {}
        # hints
        for i in rgbs + deps:
            h = i['hint'][-80:]
            if 'wrist' in h and 'agentview' not in h:
                cam_of[i['idx']] = 'wrist'
            elif 'agentview' in h and 'wrist' not in h:
                cam_of[i['idx']] = 'agentview'
        if len(rgbs) >= 2:
            if self.template is not None:
                from PIL import Image
                d = []
                for i in rgbs:
                    a = i['arr'][..., :3]
                    small = np.array(Image.fromarray(a).resize((32, 32), Image.BILINEAR), float)
                    d.append(np.abs(small - self.template).mean())
                ia = int(np.argmin(d))
                agent = rgbs[ia]
                wrist = [r for j, r in enumerate(rgbs) if j != ia][0]
                if cam_of.get(agent['idx']) == 'wrist' and cam_of.get(wrist['idx']) == 'agentview' and d[ia] > 30:
                    agent, wrist = wrist, agent
            else:
                agent, wrist = rgbs[0], rgbs[1]
            o.agent_rgb = agent['arr'][..., :3]
            o.wrist_rgb = wrist['arr'][..., :3]
            order_agent_first = agent['idx'] < wrist['idx']
        elif len(rgbs) == 1:
            o.agent_rgb = rgbs[0]['arr'][..., :3]
            order_agent_first = True
        else:
            order_agent_first = True
        if deps:
            da = [i for i in deps if cam_of.get(i['idx']) == 'agentview']
            dw = [i for i in deps if cam_of.get(i['idx']) == 'wrist']
            if not da and not dw and len(deps) >= 2:
                da, dw = ([deps[0]], [deps[1]]) if order_agent_first else ([deps[1]], [deps[0]])
            if da:
                o.agent_depth = self._depth_m(da[0]['arr'])
            if dw:
                o.wrist_depth = self._depth_m(dw[0]['arr'])
        o.n_images = len(imgs)

    @staticmethod
    def _depth_m(a):
        a = np.asarray(a)
        if a.ndim == 3:
            a = a[..., 0]
        a = a.astype(float)
        mx = np.nanmax(a) if a.size else 0
        if mx > 50:           # millimetres
            a = a / 1000.0
        a[a <= 0] = np.nan
        return a

    def _set_state(self, st, from_step=False):
        pos = np.array(st['pos'], float)
        if self.state is not None and from_step:
            self.vel = pos - np.array(self.state['pos'], float)
        self.state = st

    @property
    def pos(self):
        return np.array(self.state['pos'], float)

    @property
    def rotvec(self):
        rv = self.state.get('rotvec') if self.state else None
        return np.array(rv, float) if rv is not None else np.array([np.pi, 0, 0])

    @property
    def opening(self):
        fin = self.state.get('fingers') if self.state else None
        if fin is None:
            return None
        return abs(fin[0]) + abs(fin[1])

    def step(self, row):
        if self.ended:
            raise EpisodeEnded()
        row = [float(np.clip(x, -1, 1)) for x in row]
        r = self.call('arena_step', actions=[row])
        self.steps += 1
        metas = mcpio.text_json(r)
        ended, succ = mcpio.episode_flags(metas)
        if succ:
            self.success = True
        st = mcpio.parse_state(metas, prefer_src=getattr(self, 'step_state_src', None)) if self.state_from_step else None
        if st is not None and getattr(self, 'step_state_src', None) is None:
            self.step_state_src = st['src']
            self.log('step-reply state source:', st['src'])
        if st is None:
            if self.state_from_step:
                self.log('no state in arena_step reply; using arena_observe after each step')
            self.state_from_step = False
            if ended:
                self.ended = True
                raise EpisodeEnded()
            prev = None if self.state is None else np.array(self.state['pos'], float)
            self.observe(need_images=False)
            if prev is not None and self.state is not None:
                self.vel = self.pos - prev
        else:
            self._set_state(st, from_step=True)
        if ended:
            self.ended = True
            raise EpisodeEnded()
        return r

    # ------------------------------------------------------------------ motion
    def rot_action(self):
        if self.state is None or self.state.get('rotvec') is None:
            return [0.0, 0.0, 0.0]
        err = orientation_error(self.rotvec)
        return list(np.clip(err / 0.5 * 1.0, -0.4, 0.4))

    def move_to(self, target, tol=0.004, vtol=0.0015, max_steps=120, kp=1.0, kd=1.5, label='', axis_w=None):
        target = np.array(target, float)
        n = 0
        while n < max_steps:
            err = target - self.pos
            if np.linalg.norm(err) < tol and np.linalg.norm(self.vel) < vtol:
                break
            cmd = kp * err - kd * self.vel
            a = np.clip(cmd / 0.05, -1, 1)
            self.step(list(a) + self.rot_action() + [self.grip_cmd])
            n += 1
        err = target - self.pos
        self.log('move_to %-14s target %s reached %s err %.4f steps %d total %d' % (
            label, np.round(target, 3), np.round(self.pos, 3), np.linalg.norm(err), n, self.steps))
        return np.linalg.norm(err)

    def descend_contact(self, xy, z_goal, max_steps=80, label=''):
        """Lower to z_goal (slightly below contact height) holding xy; stop on stall."""
        n = 0; stall = 0
        z_start = self.pos[2]
        while n < max_steps:
            p = self.pos
            err = np.array([xy[0] - p[0], xy[1] - p[1], z_goal - p[2]])
            cmd = 1.0 * err - 1.5 * self.vel
            cmd[2] = max(cmd[2], -0.02)        # limit descent speed (<= ~5 mm/step)
            a = np.clip(cmd / 0.05, -1, 1)
            self.step(list(a) + self.rot_action() + [self.grip_cmd])
            n += 1
            if abs(self.vel[2]) < 0.0007 and (n > 4 or z_start - self.pos[2] > 0.01):
                stall += 1
            else:
                stall = 0
            if stall >= 3 or self.pos[2] <= z_goal + 0.001:
                break
        self.log('descend %-12s xy %s -> pos %s steps %d total %d' % (label, np.round(xy, 3), np.round(self.pos, 3), n, self.steps))
        return self.pos

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip_cmd = grip
        tgt = self.pos.copy()
        for _ in range(n):
            err = tgt - self.pos
            a = np.clip((err - 1.0 * self.vel) / 0.05, -1, 1)
            self.step(list(a) + self.rot_action() + [self.grip_cmd])

    def set_gripper(self, close, n=None):
        g = 1.0 if close else -1.0
        self.grip_cmd = g
        n = n if n is not None else (8 if close else 10)
        tgt = self.pos.copy()
        last = None
        for i in range(n):
            err = tgt - self.pos
            a = np.clip((err - 1.0 * self.vel) / 0.05, -1, 1)
            self.step(list(a) + self.rot_action() + [g])
        self.log('gripper %s opening %s total %d' % ('close' if close else 'open', self.opening, self.steps))

    # ------------------------------------------------------------------ points
    def points(self, obs, camera, uv, force_local=False):
        """World xyz for pixels uv (Nx2 int, u=col, v=row) of the given observation."""
        uv = np.asarray(uv, int)
        P = np.full((len(uv), 3), np.nan)
        if self.p2p_ok is not False and obs.step_id is not None and not force_local:
            try:
                for s in range(0, len(uv), 32):
                    chunk = uv[s:s + 32]
                    sel = [{'camera': camera, 'u': float(u), 'v': float(v)} for u, v in chunk]
                    r = self.call('arena_pixel_to_position', observation_step_id=int(obs.step_id), selections=sel)
                    P[s:s + len(chunk)] = mcpio.pixel_points(r, len(chunk))
                    if s == 0 and self.p2p_ok is None:
                        good = np.isfinite(P[:len(chunk), 0]).sum()
                        if good == 0:
                            self.log('pixel_to_position parse gave nothing; reply head:',
                                     json.dumps(mcpio.text_json(r))[:600])
                            self.p2p_ok = False
                            break
                        self.p2p_ok = True
                if self.p2p_ok:
                    med = np.nanmedian(np.abs(P))
                    if med > 20:          # millimetres?
                        P = P / 1000.0
                    return P
            except Exception as ex:
                self.log('pixel_to_position failed', repr(ex)[:300])
                if self.p2p_ok is None:
                    self.p2p_ok = False
        # local depth fallback
        D = obs.agent_depth if camera == 'agentview' else obs.wrist_depth
        if D is not None and D.shape[:2] == (256, 256):
            if camera == 'agentview':
                K, E = AGENT_K, AGENT_E
            else:
                st = obs.state or self.state
                K, E = WRIST_K, wrist_extrinsic(st['pos'], st.get('rotvec'))
            d = D[uv[:, 1], uv[:, 0]]
            P = backproject_depth(K, E, uv, d)
            return P
        return None
