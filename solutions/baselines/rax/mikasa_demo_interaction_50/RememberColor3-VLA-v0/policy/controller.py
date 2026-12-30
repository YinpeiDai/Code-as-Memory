"""RememberColor3: remember the shown cube colour, wait for 3 cubes, descend open-gripper onto the match."""
import os, sys, json, time, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision import parse, blobs, locate, COLORS

OUT = '/workspace/output'
PRE_Z = 0.16      # pre-position height while waiting
HOVER_Z = 0.085   # hover height above target before final descent
FINAL_Z = 0.012   # tcp target height (cube centre ~0.02)
XY_TOL = 0.012
SAFE_Z = 0.055   # lowest tcp height while xy error > XY_TOL
SLOPE = 0.6
UNCOMMIT_D = 0.025  # once descending, only abort if xy error exceeds this
# fitted dynamics: disp ~ 0.3..0.4*prev_disp + 0.02..0.028*action  -> PD on measured tcp
KP = 28.0
KD = 10.0
KP_LOW = 20.0


class Ended(Exception):
    pass


class Bot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = None
        self.ims = None
        self.prev = None
        self.log = open(os.path.join(OUT, 'controller_log.txt'), 'a') if os.path.isdir(OUT) else None

    def p(self, *a):
        s = ' '.join(str(x) for x in a)
        print(s)
        if self.log:
            self.log.write(s + '\n'); self.log.flush()

    def observe(self):
        self.meta, self.ims = parse(self.ctx.call('mikasa_observe'))
        return self.meta

    def remaining(self):
        return self.meta.get('episode_limits', {}).get('remaining_episode_steps', 0)

    def ended(self):
        return bool(self.meta.get('episode_ended'))

    def tcp(self):
        return np.array(self.meta['state'][:3], dtype=float)

    def step(self, a):
        if self.ended() or self.remaining() <= 0:
            raise Ended()
        a = [float(np.clip(v, -1, 1)) for v in a]
        self.meta, self.ims = parse(self.ctx.call('mikasa_step', actions=[a]))
        self.p('step', self.meta.get('step_id'), 'tcp', np.round(self.tcp(), 3).tolist(),
               'act', np.round(a[:3], 2).tolist(), 'rem', self.remaining(), 'ended', self.ended())
        if self.ended():
            raise Ended()

    def move_toward(self, target, grip=-1.0):
        p0 = self.tcp()
        err = np.asarray(target, float) - p0
        v = p0 - self.prev if self.prev is not None else np.zeros(3)
        v = np.clip(v, -0.04, 0.04)
        if p0[2] < 0.05:   # near contact: gentle, no derivative (contacts make v noisy)
            a = KP_LOW * err
        else:
            a = KP * err - KD * v
        self.step(list(a) + [0.0, 0.0, 0.0, grip])
        self.prev = p0


def target_color_from(bot):
    for cam in ('front', 'wrist'):
        rgb = bot.ims.get((cam, 'rgb'))
        if rgb is None:
            continue
        b = blobs(rgb)
        if len(b) >= 1:
            return max(b.items(), key=lambda kv: kv[1]['n'])[0]
    return None


def find_target(bot, color, cams=('front', 'wrist')):
    for cam in cams:
        r = locate(bot.meta, bot.ims, cam, color)
        if r is not None and r[2] >= 15 and r[1] > 0.02:
            return r[0], cam, r
    return None, None, None


def run(bot):
    bot.observe()
    color = None
    seen_empty = False
    start_xy = bot.tcp()[:2].copy()
    # ---- phase 1: memorise colour, wait for the 3 candidates (pre-descend meanwhile)
    while True:
        fb = blobs(bot.ims[('front', 'rgb')]) if ('front', 'rgb') in bot.ims else {}
        wb = blobs(bot.ims[('wrist', 'rgb')]) if ('wrist', 'rgb') in bot.ims else {}
        nb = max(len(fb), len(wb))
        bot.p('obs step', bot.meta.get('step_id'), 'front', sorted(fb), 'wrist', sorted(wb), 'color', color)
        if color is None and nb == 1 and not seen_empty:
            color = target_color_from(bot)
            bot.p('TARGET COLOUR', color)
        if nb == 0:
            seen_empty = True
        if color is not None and (nb >= 2 or (seen_empty and (color in fb or color in wb))):
            break
        if color is None and nb >= 2:
            bot.p('WARNING: multiple cubes before colour known; guessing')
            color = target_color_from(bot)
            break
        bot.move_toward([start_xy[0], start_xy[1], PRE_Z])
    # ---- phase 2: localise and go
    xy, cam, info = find_target(bot, color)
    bot.p('target', color, 'xy', None if xy is None else np.round(xy, 3).tolist(), 'cam', cam)
    attempts = 0
    low_steps = 0
    committed = False
    while True:
        if xy is None:
            bot.move_toward([bot.tcp()[0], bot.tcp()[1], max(bot.tcp()[2], 0.12)])
            xy, cam, info = find_target(bot, color)
            continue
        p = bot.tcp()
        d = float(np.linalg.norm(p[:2] - xy))
        # funnel: may only go low once aligned in xy
        if committed and d > UNCOMMIT_D:
            committed = False
            bot.p('uncommit, d=%.3f' % d)
        if d < XY_TOL:
            committed = True
        zc = FINAL_Z if committed else SAFE_Z + SLOPE * (d - XY_TOL)
        bot.move_toward([xy[0], xy[1], zc])
        p = bot.tcp()
        d = float(np.linalg.norm(p[:2] - xy))
        if 0.06 < p[2] < 0.16 and d < 0.08:
            nxy, ncam, ninfo = find_target(bot, color, cams=('wrist',))
            if nxy is not None and np.linalg.norm(nxy - xy) < 0.04:
                bot.p('wrist refine', np.round(xy, 3).tolist(), '->', np.round(nxy, 3).tolist(), ninfo[2])
                xy = nxy
        if p[2] < FINAL_Z + 0.01 and d < 0.015:
            low_steps += 1
        if low_steps >= 3:
            attempts += 1
            low_steps = 0
            bot.p('not ended after descent; retry', attempts)
            committed = False
            for _ in range(2):
                bot.move_toward([bot.tcp()[0], bot.tcp()[1], 0.10])
            nxy, cam, info = find_target(bot, color)
            if nxy is not None:
                xy = nxy


def main(ctx):
    os.makedirs(OUT, exist_ok=True)
    bot = Bot(ctx)
    t0 = time.time()
    try:
        run(bot)
    except Ended:
        bot.p('episode ended at step', bot.meta.get('step_id') if bot.meta else None)
    except Exception:
        bot.p('ERROR', traceback.format_exc())
        # keep trying something harmless? just stop.
    bot.p('done in %.1fs' % (time.time() - t0))
