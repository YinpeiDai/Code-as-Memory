"""PickHighlight controller: watch for white highlight discs, press the button, pick each highlighted cube.

Entry point: main(ctx).
"""
import glob
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from perception import (detect_cubes, white_mask, pixel_to_plane, project, label, color_masks,
                        wrist_extrinsic, WRIST_K, blob_pixels, top_face_pixels, square_angle, wrap90)
from robot_io import log, Reply
from motion import Bot, wrap_pi

CUBE_Z = 0.018          # cube centre height
CUBE_TOP = 0.036
FRONT_BIAS = np.array([0.006, 0.002])   # front-centroid -> cube centre correction (from demos)
BTN_BIAS = np.array([0.0, 0.002])
HOVER_Z = 0.15
GRASP_Z = 0.02
PLACE_Z = 0.024
HL_THRESH = 70


# ---------------------------------------------------------------- perception helpers
def ellipse_mask(shape, u, v, a, b):
    H, W = shape
    yy, xx = np.mgrid[:H, :W]
    return ((xx - u) / a) ** 2 + ((yy - v) / b) ** 2 < 1


def detect_button(im):
    a = im.astype(int)
    m = (a.max(2) - a.min(2) < 8) & (a.min(2) > 140)
    m[:30, 95:160] = False   # robot base / arm at home
    lab, n = label(m)
    comps = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) >= 15:
            comps.append((len(ys), float(xs.mean()), float(ys.mean())))
    if not comps:
        return None
    comps.sort(reverse=True)
    n, u, v = comps[0]
    p = pixel_to_plane(u, v, 0.01)
    return dict(u=u, v=v, n=n, xy=p[:2] + BTN_BIAS)


class HighlightTracker:
    def __init__(self, cubes, button):
        self.cubes = cubes
        self.button = button
        self.frames = []   # (tag, counts, occluded)
        self.ell = None
        self.gray0 = None
        self.col0 = None

    def _masks(self, shape):
        if self.ell is None:
            self.ell = [ellipse_mask(shape, c['u'], c['v'], 13, 9) for c in self.cubes]
            self.ell_big = [ellipse_mask(shape, c['u'], c['v'] - 4, 16, 14) for c in self.cubes]
        return self.ell

    def add(self, im, tag):
        if im is None or not self.cubes:
            return
        ell = self._masks(im.shape[:2])
        w = white_mask(im)
        a = im.astype(int)
        gray = (a.max(2) - a.min(2) < 12) & (a.min(2) > 40) & (a.min(2) < 215)
        cm = color_masks(im)
        counts = np.array([int(w[e].sum()) for e in ell])
        grays = np.array([int(gray[e].sum()) for e in self.ell_big])
        cols = np.array([int(cm[c['color']][e].sum()) for c, e in zip(self.cubes, self.ell_big)])
        if self.gray0 is None:
            self.gray0 = grays; self.col0 = cols
        occl = (grays - self.gray0 > 15) | (cols < 0.6 * self.col0)
        self.frames.append((tag, counts, occl))

    def decide(self, min_frames=3):
        """Return (set of indices or None, info)."""
        if len(self.frames) < 2:
            return None, 'few frames'
        C = np.array([f[1] for f in self.frames]).astype(float)
        O = np.array([f[2] for f in self.frames])
        Cm = np.where(O, np.nan, C)
        with np.errstate(all='ignore'):
            base = np.nanmin(Cm, axis=0)
        base = np.where(np.isnan(base), 0, base)
        S = Cm - base[None]
        sets = []
        for f in range(len(self.frames)):
            on = tuple(i for i in range(len(self.cubes)) if not np.isnan(S[f, i]) and S[f, i] > HL_THRESH)
            sets.append(on)
        nonempty = [s for s in sets if s]
        if len(nonempty) < min_frames:
            return None, 'hl frames %d' % len(nonempty)
        # union over frames where it was seen at least twice (robust to single-frame occlusion)
        cnt = {}
        for s in nonempty:
            for i in s:
                cnt[i] = cnt.get(i, 0) + 1
        chosen = sorted(i for i, c in cnt.items() if c >= max(2, 0.4 * len(nonempty)))
        if not chosen:
            return None, 'no stable'
        return set(chosen), 'frames %d cnt %s' % (len(nonempty), cnt)

    def decide_absolute(self):
        """Fallback when no baseline frame exists: raw white counts, excluding cubes near the button."""
        if not self.frames:
            return None
        C = np.array([f[1] for f in self.frames]).astype(float)
        O = np.array([f[2] for f in self.frames])
        Cm = np.where(O, np.nan, C)
        with np.errstate(all='ignore'):
            mx = np.nanmax(Cm, axis=0)
        mx = np.where(np.isnan(mx), 0, mx)
        out = set()
        for i, c in enumerate(self.cubes):
            nearb = self.button is not None and np.hypot(c['u'] - self.button['u'], c['v'] - self.button['v']) < 24
            if mx[i] > 100 and not nearb:
                out.add(i)
        return out or None

    def best_guess(self):
        C = np.array([f[1] for f in self.frames]).astype(float)
        if not len(C):
            return set()
        S = C.max(0) - C.min(0)
        return {int(np.argmax(S))}


def disk_front_frames():
    """Fallback: front frames the harness saved for this run (may include the conditioning video)."""
    pats = ['/workspace/runtime/autonomous_controller/runs/*/frames/**/*.png',
            '/workspace/runtime/autonomous_controller/**/frames/**/*.png']
    files = []
    for p in pats:
        try:
            files += glob.glob(p, recursive=True)
        except Exception:
            pass
    files = sorted(set(f for f in files if 'front' in os.path.basename(f).lower()
                       and 'depth' not in os.path.basename(f).lower()))
    files.sort(key=lambda f: os.path.basename(f))
    return files[:400]


def cube_world(c):
    p = pixel_to_plane(c['u'], c['v'], CUBE_Z)
    return p[:2] + FRONT_BIAS


# ---------------------------------------------------------------- wrist refinement
def wrist_locate(bot, rep, color, xy_guess):
    """Locate the target cube in the wrist image; returns (xy, angle) or None."""
    im = rep.wrist if rep is not None else None
    if im is None or not bot.have_state:
        return None
    E = wrist_extrinsic(bot.pos, bot.R)
    uv = project([xy_guess[0], xy_guess[1], CUBE_TOP], E, WRIST_K)
    b = blob_pixels(im, color, uv[0], uv[1])
    if b is None:
        return None
    dist, xs, ys = b
    if dist > 40:
        log('wrist blob too far', round(float(dist), 1))
        return None
    if len(xs) > 1500:
        xs, ys = split_nearest(xs, ys, uv)
    tx, ty = top_face_pixels(im, xs, ys)
    P = np.array([pixel_to_plane(u, v, CUBE_TOP, E, WRIST_K) for u, v in zip(tx, ty)])
    if len(P) < 15:
        return None
    ang = square_angle(P[:, :2])
    return P[:, :2].mean(0), ang, len(xs)


def split_nearest(xs, ys, uv):
    pts = np.stack([xs, ys], 1).astype(float)
    # 2-means initialised along principal axis
    m = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - m, full_matrices=False)
    ax = vt[0]
    proj = (pts - m) @ ax
    c = np.array([m + ax * np.percentile(proj, 25), m + ax * np.percentile(proj, 75)])
    for _ in range(10):
        d = np.linalg.norm(pts[:, None] - c[None], axis=2)
        lab = d.argmin(1)
        for k in range(2):
            if (lab == k).any():
                c[k] = pts[lab == k].mean(0)
    k = int(np.argmin(np.linalg.norm(c - np.asarray(uv)[None], axis=1)))
    return xs[lab == k], ys[lab == k]


def choose_yaw(ang, xy, others, cur_yaw):
    best = None
    for k in range(-3, 4):
        psi = ang + k * np.pi / 2
        if abs(psi) > np.pi / 2 + 0.35:
            continue
        axis = np.array([np.sin(psi), -np.cos(psi)])
        fingers = [xy + 0.05 * axis, xy - 0.05 * axis]
        clr = 0.08
        for o in others:
            for fpt in fingers:
                clr = min(clr, float(np.linalg.norm(o - fpt)))
        score = min(clr, 0.045) - 0.01 * abs(wrap_pi(psi - cur_yaw))
        if best is None or score > best[0]:
            best = (score, psi, clr)
    return best[1], best[2]


# ---------------------------------------------------------------- task phases
def press_button(bot, button_xy):
    yaw0 = 0.0
    bot.move([button_xy[0], button_xy[1], HOVER_Z], yaw_t=yaw0, grip=bot.CLOSE, tol=0.005, label='btn hover')
    bot.move([button_xy[0], button_xy[1], 0.045], yaw_t=yaw0, grip=bot.CLOSE, tol=0.004, vmax=0.4,
             label='btn approach')
    zmin = bot.pos[2]
    for i in range(10):
        bot.step([[0, 0, -0.35, 0, 0, 0, bot.CLOSE]])
        bot.refresh()
        zmin = min(zmin, bot.pos[2])
    log('button press zmin', round(float(zmin), 4))
    bot.hold(2)
    bot.move([button_xy[0], button_xy[1], HOVER_Z], yaw_t=yaw0, grip=bot.CLOSE, tol=0.01, label='btn up')
    return zmin


def holding(bot):
    fm = bot.finger_mean()
    if fm is None:
        rep = bot.refresh()
        return None
    return 0.006 < fm < 0.034


def pick_cube(bot, idx, cubes, xy_all, last):
    c = cubes[idx]
    xy = np.array(xy_all[idx], float)
    others = [np.array(xy_all[j]) for j in range(len(cubes)) if j != idx]
    yaw_t = bot.yaw()
    for attempt in range(3):
        if bot.ended:
            return False
        log('pick cube', idx, c['color'], 'attempt', attempt, 'xy', np.round(xy, 3))
        bot.move([xy[0], xy[1], HOVER_Z], yaw_t=yaw_t, grip=bot.OPEN, tol=0.006, label='hover')
        clr = None
        for it in range(3):
            rep = bot.observe()
            loc = wrist_locate(bot, rep, c['color'], xy)
            if loc is None:
                log('wrist locate failed it', it)
                break
            nxy, ang, npx = loc
            shift = float(np.linalg.norm(nxy - xy))
            xy = nxy
            yaw_t, clr = choose_yaw(ang, xy, others, bot.yaw())
            log('wrist refine it', it, 'xy', np.round(xy, 4), 'shift', round(shift, 4), 'ang',
                round(float(np.rad2deg(ang)), 1), 'yaw_t', round(float(yaw_t), 3), 'clear', round(clr, 3), 'px', npx)
            bot.move([xy[0], xy[1], HOVER_Z], yaw_t=yaw_t, grip=bot.OPEN, tol=0.003, yaw_tol=0.02,
                     label='hover refine')
            if shift < 0.003:
                break
        bot.hold(2, grip=bot.OPEN)
        bot.move([xy[0], xy[1], 0.06], yaw_t=yaw_t, grip=bot.OPEN, tol=0.004, vmax=0.45, label='descend1')
        bot.move([xy[0], xy[1], GRASP_Z], yaw_t=yaw_t, grip=bot.OPEN, tol=0.003, vmax=0.25, label='descend2')
        bot.hold(10, grip=bot.CLOSE)
        bot.move([xy[0], xy[1], HOVER_Z], yaw_t=yaw_t, grip=bot.CLOSE, tol=0.01, vmax=0.4, label='lift')
        bot.hold(2, grip=bot.CLOSE)
        h = holding(bot)
        log('holding?', h, 'fingers', None if bot.fingers is None else np.round(bot.fingers, 4))
        if h is None:
            h = True   # cannot verify; assume success
        if h:
            xy_all[idx] = xy
            if not last:
                bot.move([xy[0], xy[1], PLACE_Z + 0.03], yaw_t=yaw_t, grip=bot.CLOSE, tol=0.005, vmax=0.4,
                         label='place approach')
                bot.move([xy[0], xy[1], PLACE_Z], yaw_t=yaw_t, grip=bot.CLOSE, tol=0.004, vmax=0.2,
                         label='place')
                bot.hold(6, grip=bot.OPEN)
                bot.move([xy[0], xy[1], HOVER_Z], yaw_t=yaw_t, grip=bot.OPEN, tol=0.01, vmax=0.4,
                         label='place up')
            return True
        # missed: open, re-acquire from the front camera
        bot.hold(4, grip=bot.OPEN)
        bot.move([xy[0], xy[1], HOVER_Z], yaw_t=yaw_t, grip=bot.OPEN, tol=0.01, label='retry up')
        rep = bot.observe()
        if rep.front is not None:
            cs = [d for d in detect_cubes(rep.front) if d['color'] == c['color']]
            if cs:
                cand = [cube_world(d) for d in cs]
                j = int(np.argmin([np.linalg.norm(p - xy) for p in cand]))
                if np.linalg.norm(cand[j] - xy) < 0.06:
                    xy = cand[j]
    return False


def order_targets(targets, xy_all, start_xy):
    rem = list(targets); out = []; cur = np.array(start_xy)
    while rem:
        j = min(rem, key=lambda i: np.linalg.norm(np.array(xy_all[i]) - cur))
        out.append(j); rem.remove(j); cur = np.array(xy_all[j])
    return out


def run(ctx):
    t0 = time.time()
    bot = Bot(ctx, t0=t0)
    try:
        st = ctx.call('robomme_status')
        txt = next((b.get('text', '') for b in st.get('content', []) if b.get('type') == 'text'), '')
        log('robomme_status', txt[:1500])
    except Exception as ex:
        log('status failed', ex)
    r0 = bot.observe()
    log('observe summary', r0.summary())
    log('texts', [t[:600] for t in r0.texts[:3]])
    if r0.state is not None:
        log('state', r0.state)
    front0 = r0.front
    if front0 is None:
        log('NO FRONT IMAGE; images', [(h[:60], None if a is None else a.shape) for h, a in r0.images])
    cubes = detect_cubes(front0) if front0 is not None else []
    button = detect_button(front0) if front0 is not None else None
    log('cubes', [(c['color'], round(c['u'], 1), round(c['v'], 1), c['n']) for c in cubes])
    log('button', None if button is None else (round(button['u'], 1), round(button['v'], 1), button['xy']))
    try:
        os.makedirs('/workspace/output', exist_ok=True)
        if front0 is not None:
            from PIL import Image
            Image.fromarray(front0).save('/workspace/output/front0.png')
    except Exception:
        pass
    tracker = HighlightTracker(cubes, button)
    tracker.add(front0, 'home')

    # ---- phase 1: hold at home, close gripper (calibrate), watch for highlights
    chosen = None
    calibrated = False
    for i in range(45):
        if bot.ended:
            break
        bot.step([[0, 0, 0, 0, 0, 0, bot.CLOSE]])
        rep = bot.last if (bot.last is not None and bot.last.front is not None) else bot.observe()
        tracker.add(rep.front, 'home')
        if not calibrated and i == 7:
            if rep.state is None and not bot.fresh:
                rep = bot.observe()
            fm = bot.finger_mean()
            log('gripper calibration fingers', fm)
            if fm is not None and fm > 0.03:
                bot.CLOSE = -bot.CLOSE
                log('gripper convention flipped: CLOSE =', bot.CLOSE)
            calibrated = True
        if i >= 8:
            s, info = tracker.decide(min_frames=4)
            if s is not None:
                chosen = s
                log('highlight decided at home step', bot.steps, sorted(s), info)
                break
    if not calibrated:
        calibrated = True
    if chosen is None:
        log('no highlight at home yet', tracker.decide()[1])
    # verify the gripper is closed with the chosen convention (needed for the button press)
    bot.hold(4, grip=bot.CLOSE)
    bot.refresh()
    fm = bot.finger_mean()
    log('gripper check after home phase', fm, 'CLOSE =', bot.CLOSE)
    if fm is not None and fm > 0.03:
        bot.CLOSE = -bot.CLOSE
        log('gripper still open -> flipping convention: CLOSE =', bot.CLOSE)
        bot.hold(8, grip=bot.CLOSE)
        bot.refresh()
        fm2 = bot.finger_mean()
        log('gripper after second flip', fm2)
        if fm2 is not None and fm2 > 0.03:
            bot.CLOSE = -bot.CLOSE   # neither closes?? revert to calibration result
            log('gripper never closed; reverting to CLOSE =', bot.CLOSE)

    # ---- phase 2: button
    if chosen is None:
        bot.on_front = lambda im: tracker.add(im, 'move')
    if button is None:
        log('button not detected; using default')
        bxy = np.array([-0.2, 0.0])
    else:
        bxy = button['xy']
    zmin = press_button(bot, bxy)
    if zmin > 0.04 and not bot.ended:
        log('button press seems shallow; pressing again')
        press_button(bot, bxy)

    # ---- phase 3: decide highlights if not done
    if chosen is None:
        for i in range(70):
            if bot.ended:
                break
            bot.step([[0, 0, 0, 0, 0, 0, bot.CLOSE]])
            rep = bot.last if (bot.last is not None and bot.last.front is not None) else bot.observe()
            if bot.on_front is None:
                tracker.add(rep.front, 'late')
            s, info = tracker.decide()
            if s is not None and i >= 5:
                chosen = s; log('highlight decided late', sorted(s), info); break
    if chosen is None:
        try:
            from robot_io import load_image_path
            files = disk_front_frames()
            log('disk frames', len(files), files[:3])
            for fpath in files:
                a = load_image_path(fpath)
                if a is not None and a.ndim == 3:
                    tracker.add(a[:, :, :3].astype(np.uint8), 'disk')
            s, info = tracker.decide(min_frames=1)
            if s is not None:
                chosen = s; log('highlight decided from disk', sorted(s), info)
        except Exception as ex:
            log('disk fallback error', ex)
    if chosen is None:
        chosen = tracker.decide_absolute()
        if chosen:
            log('highlight decided absolute', sorted(chosen))
    if chosen is None:
        chosen = tracker.best_guess()
        log('highlight best guess', sorted(chosen))

    bot.on_front = None
    # ---- phase 4: picks
    xy_all = [cube_world(c) for c in cubes]
    order = order_targets(sorted(chosen), xy_all, bxy)
    log('pick order', order, [cubes[i]['color'] for i in order])
    bot.move([bot.pos[0], bot.pos[1], HOVER_Z], grip=bot.OPEN, tol=0.02, label='open')
    bot.hold(4, grip=bot.OPEN)
    results = []
    for n, idx in enumerate(order):
        if bot.ended:
            break
        ok = pick_cube(bot, idx, cubes, xy_all, last=(n == len(order) - 1))
        results.append((idx, ok))
        log('pick result', idx, ok, 'steps', bot.steps, 'elapsed', round(time.time() - t0, 1))
    if not bot.ended:
        bot.hold(3, grip=bot.CLOSE)
    log('DONE results', results, 'steps', bot.steps, 'calls', bot.calls, 'success_flag', bot.success,
        'ended', bot.ended, 'elapsed', round(time.time() - t0, 1))


def main(ctx):
    try:
        run(ctx)
    except Exception as ex:
        log('CONTROLLER EXCEPTION', repr(ex))
        log(traceback.format_exc())
