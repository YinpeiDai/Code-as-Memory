"""PatternLock controller (RoboMME-Plus, stick_change variant).

1. Read the conditioning video (front frames): fit the 5x5 video grid, order cells by first lighting.
2. Fit the (scaled / rotated) execution grid on the current front image.
3. Estimate the stick angle from the wrist camera (lowest visible stick point, via pixel_to_position).
4. Touch each cell in order with the oracle-like tool pose for that stick angle (interpolated from
   the demonstrations), verify the cell turned red, search locally and learn a correction if not.
"""
import os, sys, time, json, math, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from scipy.spatial.transform import Rotation as Rot
from obsparse import reply_json, reply_images, find_pose, find_int, find_bool, parse_points, walk
from video import candidate_sources
from pattern import (best_video_grid, extract_sequence, grid_from_rgb, cell_red_scores, ON,
                     final_cell_fallback)
from vision import WRIST_SAMPLES, stick_feature
from model import theta_from_feature, pose_for_theta

OUT = '/workspace/output'
STEP_M = 0.05
ROT_S = 0.5
GRIP = -1.0
CRUISE = 0.0075     # m/step between targets (oracle ~6.75 mm/step average)
TOL = 0.002
_LOG = None
T0 = time.time()


def log(msg):
    global _LOG
    line = '[%7.2f] %s' % (time.time() - T0, msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _LOG is None:
            os.makedirs(OUT, exist_ok=True)
            _LOG = open(os.path.join(OUT, 'controller_log.txt'), 'a')
        _LOG.write(line + '\n'); _LOG.flush()
    except Exception:
        pass


def summarize(js, depth=0):
    try:
        if isinstance(js, dict):
            return {k: summarize(v, depth + 1) for k, v in list(js.items())[:40]} if depth < 4 else '{...}'
        if isinstance(js, list):
            if len(js) > 12:
                return 'list[%d] %s' % (len(js), str(js[:3])[:80])
            return [summarize(v, depth + 1) for v in js] if depth < 4 else '[...]'
        if isinstance(js, str):
            return js[:120]
        return js
    except Exception:
        return '?'


def label_images(reply):
    """Return (front, wrist) RGB arrays from a reply, using metadata/text hints, else order."""
    imgs = reply_images(reply)
    if not imgs:
        return None, None
    texts = [b.get('text', '') for b in reply.get('content', []) if b.get('type') == 'text']
    front = wrist = None
    for i, a, meta in imgs:
        m = json.dumps(meta).lower()
        if 'wrist' in m or 'hand' in m:
            wrist = a if wrist is None else wrist
        elif 'front' in m or 'third' in m or 'base' in m:
            front = a if front is None else front
    rest = [a for i, a, meta in imgs if not any(t in json.dumps(meta).lower() for t in ('wrist', 'hand', 'front', 'third', 'base'))]
    rgb = [a for a in rest if a.ndim == 3]
    if front is None and wrist is None and rgb:
        # tool description order: front, wrist
        js_txt = ' '.join(texts).lower()
        if len(rgb) >= 2 and js_txt.find('wrist') != -1 and js_txt.find('front') != -1 and js_txt.find('wrist') < js_txt.find('front'):
            wrist, front = rgb[0], rgb[1]
        else:
            front = rgb[0]
            wrist = rgb[1] if len(rgb) > 1 else None
    elif front is None and rgb:
        front = rgb[0]
    elif wrist is None and rgb:
        wrist = rgb[0]
    return front, wrist


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.ended = False
        self.success = False
        self.pos = None
        self.rv = None
        self.front = None
        self.wrist = None
        self.step_id = None
        self.steps = 0
        self.budget = None
        self.js = {}

    def _absorb(self, reply):
        js = reply_json(reply)
        self.js = js
        if find_bool(js, 'episode_ended') is True:
            self.ended = True
        for k in ('task_complete', 'success', 'task_success', 'is_success'):
            if find_bool(js, k) is True:
                self.success = True
        p, rv, src = find_pose(js)
        if p is not None:
            self.pos, self.rv = np.array(p, float), np.array(rv, float)
        sid = find_int(js, ('step_id', 'observation_step_id'))
        if sid is not None:
            self.step_id = sid
        f, w = label_images(reply)
        self.fresh_front = f is not None
        if f is not None:
            self.front = f
        if w is not None:
            self.wrist = w
        return js

    def status(self):
        try:
            r = self.ctx.call('plus_status')
            js = reply_json(r)
            if find_bool(js, 'episode_ended') is True:
                self.ended = True
            rem = None
            for path, v in walk(js):
                if path and isinstance(v, int) and not isinstance(v, bool) and 'remain' in '/'.join(path).lower():
                    rem = v if rem is None else min(rem, v)
            if rem is not None:
                self.budget = rem
            return js
        except Exception as e:
            log('status failed: %r' % e)
            return {}

    def observe(self):
        r = self.ctx.call('plus_observe')
        self._absorb(r)
        return r

    def step(self, rows):
        if self.ended:
            return None
        rows = [[float(max(-1.0, min(1.0, v))) for v in row] for row in rows]
        out = None
        for i in range(0, len(rows), 100):
            chunk = rows[i:i + 100]
            out = self.ctx.call('plus_step', actions=chunk)
            self.steps += len(chunk)
            if self.budget is not None:
                self.budget -= len(chunk)
            self._absorb(out)
            if self.ended:
                break
        return out

    def R(self):
        return Rot.from_rotvec(self.rv)

    def points(self, camera, pixels):
        """World points for pixels of the current observation via plus_pixel_to_position."""
        out = []
        for i in range(0, len(pixels), 32):
            sel = [{'camera': camera, 'u': float(u), 'v': float(v)} for u, v in pixels[i:i + 32]]
            try:
                r = self.ctx.call('plus_pixel_to_position', observation_step_id=int(self.step_id or 0),
                                  selections=sel, depth_window_radius=0)
                pts = parse_points(reply_json(r), len(sel))
            except Exception as e:
                log('pixel_to_position failed: %r' % e)
                if i == 0:
                    return None
                pts = [None] * len(sel)
            out.extend(pts)
        return out


def rot_delta(R_target, R_cur):
    return (R_target * R_cur.inv()).as_rotvec()


def servo(rob, goal, R_goal, speed, tol=TOL, rtol=0.01, max_iter=6, max_rot_step=0.06):
    """Straight-line move of the tcp to goal (xyz) with orientation R_goal."""
    for it in range(max_iter):
        if rob.ended or rob.pos is None:
            return False
        err = np.asarray(goal) - rob.pos
        dr = rot_delta(R_goal, rob.R())
        dist = float(np.linalg.norm(err)); ang = float(np.linalg.norm(dr))
        if dist < tol and ang < rtol:
            return True
        sp = speed if it == 0 else min(speed, 0.004)
        n = max(1, int(math.ceil(max(dist / sp, ang / max_rot_step))))
        if it > 0:
            n = min(n, 12)
        dp = err / n / STEP_M
        da = dr / n / ROT_S
        rows = [[dp[0], dp[1], dp[2], da[0], da[1], da[2], GRIP]] * n
        p_before = rob.pos.copy()
        rob.step(rows)
        if rob.pos is None:
            return False
        moved = float(np.linalg.norm(rob.pos - p_before))
        if dist > 0.01 and moved < 0.15 * dist:
            log('servo: little motion (%.4f of %.4f)' % (moved, dist))
    return float(np.linalg.norm(np.asarray(goal) - rob.pos)) < 3 * tol


def dwell(rob, n=3):
    rob.step([[0, 0, 0, 0, 0, 0, GRIP]] * n)


def lit_cells(rob, grid, fresh=True):
    if fresh or rob.front is None:
        try:
            rob.observe()
        except Exception as e:
            log('observe failed: %r' % e)
    if rob.front is None:
        return set(), {}
    sc = cell_red_scores(rob.front, grid['cells'])
    return set(k for k, s in sc.items() if s >= ON), sc


class Touch:
    def __init__(self, rob, grid, theta):
        self.rob = rob
        self.grid = grid
        self.theta = theta
        self.corr = np.zeros(2)
        self.set_theta(theta)
        self.lit_before = set()
        self.history = []

    def set_theta(self, theta):
        self.theta = theta
        self.off, self.z, self.Rg = pose_for_theta(theta)

    def goal(self, cell, extra=(0.0, 0.0)):
        c = self.grid['cells'][cell]
        xy = c + self.off + self.corr + np.asarray(extra)
        return np.array([xy[0], xy[1], self.z])

    def touched(self, cell, prev2):
        lit, sc = lit_cells(self.rob, self.grid)
        new = lit - self.lit_before
        ok = cell in lit
        if not ok and prev2 is not None and prev2 in self.lit_before and prev2 not in lit and len(new) == 0:
            # target occluded but the cell touched two steps ago turned off
            ok = True
            log('  target %s not visible but %s turned off -> assume touched' % (cell, prev2))
        wrong = [k for k in new if k != cell]
        if wrong:
            log('  WARNING other cells newly lit: %s' % wrong)
        return ok, lit, sc

    def try_at(self, cell, prev2, extra=(0.0, 0.0), dw=3, speed=0.004):
        g = self.goal(cell, extra)
        servo(self.rob, g, self.Rg, speed)
        dwell(self.rob, dw)
        ok, lit, sc = self.touched(cell, prev2)
        return ok, lit, sc


def search_offsets(radius, step):
    pts = []
    n = int(radius / step)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            d = math.hypot(i, j) * step
            if 0 < d <= radius + 1e-9:
                pts.append((d, math.atan2(j, i), (i * step, j * step)))
    pts.sort()
    return [p[2] for p in pts]


def local_search(T, cell, prev2, radius, step, budget_steps):
    rob = T.rob
    used0 = rob.steps
    for ex in search_offsets(radius, step):
        if rob.ended or rob.steps - used0 > budget_steps:
            break
        ok, lit, sc = T.try_at(cell, prev2, ex, dw=2)
        if ok:
            log('  search hit at extra %s (theta %.1f)' % (np.round(ex, 4), T.theta))
            return np.asarray(ex)
        T.lit_before = T.lit_before | (lit - {cell})
    return None


def run(ctx):
    rob = Robot(ctx)
    st = rob.status()
    log('status: %s' % json.dumps(summarize(st))[:1500])
    first = rob.observe()
    log('observe json: %s' % json.dumps(summarize(rob.js))[:3000])
    log('pose %s rv %s step_id %s front %s wrist %s budget %s' % (
        None if rob.pos is None else np.round(rob.pos, 4), None if rob.rv is None else np.round(rob.rv, 4),
        rob.step_id, None if rob.front is None else rob.front.shape, None if rob.wrist is None else rob.wrist.shape,
        rob.budget))
    if rob.ended:
        log('episode already ended'); return
    home_pos = None if rob.pos is None else rob.pos.copy()
    home_rv = None if rob.rv is None else rob.rv.copy()
    front0 = rob.front

    # ---- 1. pattern from the conditioning video
    seq, vgrid, vframes = None, None, None
    try:
        for name, frames in candidate_sources(first, st, log, T0):
            try:
                g = best_video_grid(frames, log)
                if g is None:
                    log('source %s: no video grid' % name); continue
                s = extract_sequence(frames, g, log)
                log('source %s: %d frames, grid c=%s sp=%.4f ang=%.2f inl=%d -> seq %s' % (
                    name, len(frames), np.round(g['center'], 3), g['spacing'], math.degrees(g['angle']),
                    g['n_inliers'], s))
                if len(s) >= 2:
                    seq, vgrid, vframes = s, g, frames
                    break
            except Exception as e:
                log('source %s failed: %r' % (name, e))
    except Exception as e:
        log('video search failed: %r\n%s' % (e, traceback.format_exc()))
    if seq is None:
        log('NO PATTERN FOUND; cannot do the task meaningfully')
        return

    # ---- 2. execution grid
    egrid = None
    for attempt in range(3):
        try:
            if attempt > 0:
                rob.observe()
            egrid = grid_from_rgb(rob.front if attempt > 0 else front0, (0.05, 0.15))
        except Exception as e:
            log('exec grid failed: %r' % e); egrid = None
        if egrid is not None and egrid['n_inliers'] >= 15:
            break
    if egrid is None:
        log('NO EXEC GRID; falling back to the video grid')
        egrid = vgrid
    log('exec grid: c=%s spacing=%.4f angle=%.2f inliers=%d rms=%.4f' % (
        np.round(egrid['center'], 4), egrid['spacing'], math.degrees(egrid['angle']), egrid['n_inliers'], egrid['rms']))

    # ---- 3. stick angle
    theta = None
    try:
        if rob.pos is not None:
            pts = rob.points('wrist', WRIST_SAMPLES)
            if pts:
                good = [p for p in pts if p is not None]
                f, cnt = stick_feature(good, rob.pos, rob.rv)
                theta = theta_from_feature(f)
                log('stick feature f=%s from %d/%d stick points (%d valid) -> theta %s' % (
                    f, cnt, len(pts), len(good), theta))
    except Exception as e:
        log('stick estimate failed: %r\n%s' % (e, traceback.format_exc()))
    theta_known = theta is not None
    if theta is None:
        theta = 13.7
    theta = float(np.clip(theta, 0.0, 40.0))
    if theta < 2.5:
        theta = 0.0

    T = Touch(rob, egrid, theta)
    log('theta %.2f -> offset %s z %.4f rot %s' % (theta, np.round(T.off, 4), T.z, np.round(T.Rg.as_rotvec(), 4)))

    # ---- 4. first target: approach from above
    c0 = seq[0]
    lit0, _ = lit_cells(rob, egrid, fresh=False)
    T.lit_before = set(lit0)
    g0 = T.goal(c0)
    above = g0 + np.array([0, 0, 0.08])
    servo(rob, above, T.Rg, 0.012, tol=0.004, rtol=0.02)
    ok, lit, sc = T.try_at(c0, None, dw=3, speed=0.005)
    log('first target %s goal %s -> lit=%s score=%.2f' % (c0, np.round(g0, 4), ok, sc.get(c0, 0)))
    if not ok:
        # theta candidates around the estimate, xy search at each
        cands = [theta]
        if theta_known:
            cands += [theta + d for d in (3, -3, 6, -6, 9, -9)]
        else:
            cands += [0.0, 29.35, 20.0, 8.0, 35.0]
        cands = [float(np.clip(c, 0, 40)) for c in cands]
        found = False
        for th in cands:
            if rob.ended:
                break
            T.set_theta(th)
            ok, lit, sc = T.try_at(c0, None, dw=3)
            if ok:
                found = True; break
            ex = local_search(T, c0, None, 0.018, 0.006, 160)
            if ex is not None:
                T.corr = T.corr + ex
                found = True; break
            if rob.budget is not None and rob.budget < 150:
                break
        log('first target search: found=%s theta=%.1f corr=%s' % (found, T.theta, np.round(T.corr, 4)))
        if not found:
            T.set_theta(theta); T.corr = np.zeros(2)
    T.lit_before = set(lit)
    T.history.append(c0)

    # ---- 5. remaining targets
    for k in range(1, len(seq)):
        if rob.ended:
            break
        cell = seq[k]
        prev2 = seq[k - 2] if k >= 2 else None
        g = T.goal(cell)
        servo(rob, g, T.Rg, CRUISE, tol=TOL)
        dwell(rob, 3)
        ok, lit, sc = T.touched(cell, prev2)
        log('target %d %s goal %s pos %s lit=%s score=%.2f steps=%d budget=%s' % (
            k, cell, np.round(g, 4), None if rob.pos is None else np.round(rob.pos, 4), ok, sc.get(cell, 0),
            rob.steps, rob.budget))
        if not ok and not rob.ended:
            ex = local_search(T, cell, prev2, 0.012, 0.005, 120)
            if ex is not None:
                T.corr = T.corr + 0.5 * ex
                ok = True
            lit, _ = lit_cells(rob, egrid, fresh=False)
        T.lit_before = set(lit)
        T.history.append(cell)

    if not rob.ended:
        dwell(rob, 5)
        rob.status()
    log('sequence done: ended=%s success=%s steps=%d' % (rob.ended, rob.success, rob.steps))

    # ---- 6. possibly missed final cell (video frames may skip the last lighting)
    if not rob.ended and not rob.success and vframes is not None:
        try:
            extra = final_cell_fallback(vframes, vgrid, seq, log)
            if extra is not None:
                log('trying fallback final cell %s' % (extra,))
                prev2 = seq[-1] if len(seq) >= 1 else None
                g = T.goal(extra)
                servo(rob, g, T.Rg, CRUISE)
                dwell(rob, 4)
                ok, lit, sc = T.touched(extra, None)
                log('fallback cell lit=%s ended=%s' % (ok, rob.ended))
        except Exception as e:
            log('fallback failed: %r' % e)
    if not rob.ended:
        dwell(rob, 5)
    log('done: ended=%s success=%s steps=%d' % (rob.ended, rob.success, rob.steps))


def main(ctx):
    try:
        run(ctx)
    except Exception as e:
        log('FATAL %r\n%s' % (e, traceback.format_exc()))
