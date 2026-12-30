"""VideoPlaceOrder controller v2 (plus_* tools, RGB-D).

1. Read instruction + conditioning-video manifest (frames carry robot state).
2. video2.analyse: placements of the instructed cube (gripper releases near the table, colour checked)
   -> slot sequence; target swaps tracked through the whole video -> answer slot (world xy).
3. Pick the instructed cube (front RGB-D estimate, wrist RGB-D refinement of centre and yaw).
4. Carry to the answer target (front + wrist refinement), lower to PLACE_Z and release ONCE
   (opening the gripper after a pick ends the episode).
"""
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import perception as P  # noqa: E402
import robot2  # noqa: E402
import skills as S  # noqa: E402
import video2  # noqa: E402

VERSION = 'vpo-v3.0'
OUT_DIR = '/workspace/output'


class Log:
    def __init__(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        self.f = open(os.path.join(OUT_DIR, 'vpo_log.txt'), 'a')
        self.t0 = time.time()

    def __call__(self, *a):
        s = '[%7.1f] ' % (time.time() - self.t0) + ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        try:
            self.f.write(s + '\n')
            self.f.flush()
        except Exception:
            pass


def _resolve(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.join('/workspace', path)


def load_video(meta, log):
    """Front RGB frames + states of the conditioning video (incl. first exec frame)."""
    from PIL import Image
    fs = meta.get('frame_sequence') or {}
    mp = _resolve(fs.get('manifest_path'))
    if not mp or not os.path.exists(mp):
        log('no manifest', mp)
        return None, None, None
    m = json.load(open(mp))
    frames, states, depths = [], [], []
    for fr in m.get('frames', []):
        st = fr.get('state')
        path = dpath = None
        for f in fr.get('files', []):
            if f.get('camera') == 'front' and f.get('kind') == 'rgb':
                path = _resolve(f.get('path'))
            if f.get('camera') == 'front' and f.get('kind') == 'depth':
                dpath = _resolve(f.get('path'))
        if st is None or len(st) < 8:
            continue
        img = dep = None
        if path and os.path.exists(path):
            try:
                img = np.array(Image.open(path).convert('RGB'))
            except Exception:
                img = None
        if dpath and os.path.exists(dpath):
            try:
                dep = np.array(Image.open(dpath)).astype(np.float32)
                if dep.ndim == 3:
                    dep = dep[..., 0]
                dep = dep / 1000.0
            except Exception:
                dep = None
        frames.append(img)
        depths.append(dep)
        states.append(st[:8])
    log('video frames', len(frames), 'with images', sum(f is not None for f in frames),
        'with depth', sum(d is not None for d in depths))
    return frames, np.array(states, float), depths


class Controller:
    def __init__(self, ctx):
        self.log = Log()
        self.rb = robot2.Robot(ctx, self.log)
        self.color = None
        self.nth = None
        self.answer_xy = None

    # --------------------------------------------------------------- analysis
    def analyse(self):
        o = self.rb.observe()
        meta = o.meta
        self.log(VERSION, 'instruction:', meta.get('instruction'), 'state', o.state)
        if 'front' in o.cams:
            c = o.cams['front']
            Rwc = c.Rcw.T
            P.set_front_calibration(K=c.K, E=np.hstack([Rwc, (-Rwc @ c.C)[:, None]]))
        self.color, self.nth = video2.parse_instruction(meta.get('instruction', ''))
        self.log('color', self.color, 'nth', self.nth)
        frames, S_, depths = load_video(meta, self.log)
        res = None
        if frames:
            try:
                res = video2.analyse(frames, S_, self.color, self.nth or 1, log=self.log, depths=depths)
            except Exception:
                self.log('analyse failed (v3)', traceback.format_exc())
                try:
                    res = video2.analyse(frames, S_, self.color, self.nth or 1, log=self.log, depths=None)
                except Exception:
                    self.log('analyse failed (v2)', traceback.format_exc())
        if res is not None:
            if res['answer'] is not None:
                self.answer_xy = np.array(res['answer_world'])
            elif res['mine']:
                k = res['mine'][-1][3]
                self.answer_xy = np.array(res['slots'][k]['world'])
                self.log('fallback: last placement slot', k)
            elif res['slots']:
                self.answer_xy = np.array(res['slots'][0]['world'])
                self.log('fallback: slot 0')
        if self.color is None:
            self.color = 'red'
        self.log('answer xy', self.answer_xy)

    # --------------------------------------------------------------- pick
    def pick(self):
        rb = self.rb
        cs = S.cubes_front(rb.obs, self.color)
        self.log('front cubes', [(np.round(c['xy'], 3).tolist(), c['n']) for c in cs])
        if cs:
            c0 = max(cs, key=lambda c: c['n'])['xy']
        else:
            c0 = np.array([-0.2, 0.0])
        rb.move_to([c0[0], c0[1], S.HOVER_Z], yaw=0.0, grip=-1)
        cube = None
        gy = 0.0
        for it in range(3):
            cw = S.cube_wrist(rb.obs, self.color, near_xy=c0)
            self.log('wrist cube', cw and (np.round(cw['xy'], 4).tolist(), round(cw['ztop'], 3), round(cw['yaw'], 3)))
            if cw is None:
                break
            cube = cw
            gy = S.grasp_yaw(cw['yaw'], robot2.yaw_of(rb.obs.R))
            ok, d = rb.move_to([cw['xy'][0], cw['xy'][1], S.HOVER_Z], yaw=gy, grip=-1)
            c0 = cw['xy']
            if it >= 1 and np.hypot(*(cw['xy'] - rb.obs.pos[:2])) < 0.003:
                break
        if cube is None:
            self.log('cube not seen in wrist; using front estimate')
            cube = dict(xy=c0, ztop=0.04, yaw=0.0)
        xy = c0
        gz = max(0.012, min(0.03, cube['ztop'] - 0.02))
        rb.move_to([xy[0], xy[1], 0.07], yaw=gy, grip=-1)
        rb.move_to([xy[0], xy[1], gz], yaw=gy, grip=-1, vmax=0.2, tol=0.003)
        self.log('at grasp', np.round(rb.obs.pos, 4).tolist())
        rb.hold(10, grip=1)
        f = rb.obs.fingers
        rb.move_to([xy[0], xy[1], S.HOVER_Z], grip=1, tol=0.006)
        f2 = rb.obs.fingers
        self.log('fingers after close', f, 'after lift', f2)
        return f2 is not None and f2 > 0.01

    # --------------------------------------------------------------- place
    def place(self):
        rb = self.rb
        txy = self.answer_xy
        ts = S.targets_front(rb.obs)
        if ts:
            t = min(ts, key=lambda t: np.hypot(*(t['xy'] - txy)))
            dd = float(np.hypot(*(t['xy'] - txy)))
            self.log('front target', np.round(t['xy'], 4).tolist(), 'd', round(dd, 4))
            if dd < 0.04:
                txy = t['xy']
        rb.move_to([txy[0], txy[1], S.HOVER_Z], grip=1, tol=0.004)
        for it in range(3):
            w = S.target_wrist(rb.obs, txy, max_d=0.04)
            self.log('wrist target', w and (np.round(w['xy'], 4).tolist(), round(w['d'], 4), w['area']))
            if w is None:
                break
            txy = w['xy']
            rb.move_to([txy[0], txy[1], S.HOVER_Z], grip=1, tol=0.003)
            if w['d'] < 0.003:
                break
        rb.move_to([txy[0], txy[1], 0.07], grip=1, tol=0.003)
        rb.move_to([txy[0], txy[1], S.PLACE_Z], grip=1, vmax=0.15, tol=0.003)
        self.log('release at', np.round(rb.obs.pos, 4).tolist(), 'target', np.round(txy, 4).tolist())
        rb.hold(6, grip=-1)
        if not rb.ended:
            rb.move_to([txy[0], txy[1], S.HOVER_Z], grip=-1, tol=0.01, max_steps=30)

    def run(self):
        self.analyse()
        if self.answer_xy is None:
            self.log('no answer; aborting before pick')
            return
        for attempt in range(3):
            if self.rb.ended:
                break
            ok = self.pick()
            self.log('pick attempt', attempt, 'holding', ok)
            if ok:
                self.place()
                break
            # not holding: gripper is empty -> opening is safe
            self.rb.hold(6, grip=-1)
        self.log('done; steps', self.rb.steps, 'ended', self.rb.ended,
                 'meta', json.dumps({k: v for k, v in self.rb.obs.meta.items()
                                     if k in ('step_id', 'episode_ended', 'transition')})[:600])


def main(ctx):
    c = None
    try:
        c = Controller(ctx)
        c.run()
    except Exception:
        msg = traceback.format_exc()
        try:
            (c.log if c else print)('FATAL', msg)
        except Exception:
            print(msg)
