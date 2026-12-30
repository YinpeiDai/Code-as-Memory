"""VideoRepick controller: find the block picked in the conditioning video (tracking it through
the swaps), pick it up and put it down N times, then press the button."""
import json
import math
import os
import sys
import time
import traceback

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import mcp_io                                    # noqa: E402
import vision as V                               # noqa: E402
from tracker import VideoTracker                 # noqa: E402
from robot import Robot, EpisodeEnded, wrap      # noqa: E402

OUT_DIR = '/workspace/output'
HOVER_Z = 0.20
GRASP_Z = 0.022
LIFT_Z = 0.12
PLACE_Z = 0.024
WRIST_BIAS = np.array([0.0065, 0.0005])  # wrist object centroid minus expert grasp TCP (demos)
BUTTON_PRESS_Z = 0.030


class Log:
    def __init__(self):
        self.t0 = time.time()
        self.fh = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.fh = open(os.path.join(OUT_DIR, 'videorepick_log.txt'), 'a')
        except Exception:
            self.fh = None

    def __call__(self, *a):
        s = f'[{time.time() - self.t0:7.1f}s] ' + ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        if self.fh:
            try:
                self.fh.write(s + '\n'); self.fh.flush()
            except Exception:
                pass


def save_png(name, rgb):
    try:
        from PIL import Image
        Image.fromarray(np.asarray(rgb, np.uint8)).save(os.path.join(OUT_DIR, name))
    except Exception:
        pass


def summarize(meta, depth=0):
    """Compact description of metadata structure for the log."""
    if isinstance(meta, dict):
        if depth > 3:
            return '{...}'
        return '{' + ', '.join(f'{k}: {summarize(v, depth + 1)}' for k, v in list(meta.items())[:40]) + '}'
    if isinstance(meta, list):
        if meta and all(isinstance(x, (int, float)) for x in meta):
            return '[' + ','.join(f'{x:.4g}' if isinstance(x, float) else str(x) for x in meta[:16]) + \
                   (',...' if len(meta) > 16 else '') + ']'
        return f'list[{len(meta)}]' + (summarize(meta[0], depth + 1) if meta else '')
    if isinstance(meta, str):
        return repr(meta[:120])
    return repr(meta)


# ------------------------------------------------------------------ perception
def run_tracker(frames, log, sub=None):
    if sub is None:
        sub = max(1, int(round(940.0 / max(1, len(frames)))))
    tr = VideoTracker(log=log, sub=sub)
    for f in frames:
        tr.feed(f)
    res = tr.finish()
    return res, tr


def choose_video(seqs, log):
    best = None
    for name, frames in seqs:
        try:
            logs = []
            res, tr = run_tracker(frames, logs.append)
            if res is None:
                log(f'[video] candidate {name}: {len(frames)} frames, no result')
                continue
            score = res.get('margin', 0) + min(len(frames), 400) / 100.0
            log(f'[video] candidate {name}: {len(frames)} frames, margin {res.get("margin")}, '
                f'swapped {res.get("swapped")}')
            if best is None or score > best[0]:
                best = (score, name, frames, res, logs)
        except Exception as e:
            log(f'[video] candidate {name} failed: {e}')
    if best is None:
        return None, None
    for l in best[4]:
        log(l)
    return best[3], best[2]


def locate_target_now(front, res, log):
    """Match the video's final target to a blob in the current front image -> world xy."""
    bl = V.blobs(front)
    if not bl:
        return None, None
    same = [b for b in bl if b['color'] == res['color']] or bl
    b = min(same, key=lambda b: math.hypot(b['u'] - res['u'], b['v'] - res['v']))
    d = math.hypot(b['u'] - res['u'], b['v'] - res['v'])
    log(f'[target] video target {res["color"]}@({res["u"]:.1f},{res["v"]:.1f}) -> current blob '
        f'{b["color"]}@({b["u"]:.1f},{b["v"]:.1f}) dist {d:.1f}px')
    w = V.ray_plane(b['u'], b['v'])
    return np.array(w[:2]), b


def fallback_target(front, log):
    bl = V.blobs(front)
    if not bl:
        return None, None
    b = min(bl, key=lambda b: math.hypot(b['u'] - 128, b['v'] - 100))
    log(f'[target] FALLBACK (no video): guessing {b["color"]}@({b["u"]:.0f},{b["v"]:.0f})')
    return np.array(V.ray_plane(b['u'], b['v'])[:2]), b


def find_button_uv(front):
    """White square button: brightest compact low-saturation blob on the table (threshold sweep
    so that it also works under dim or coloured light)."""
    h, sat, val = V.rgb_to_hsv(front)
    for thr in np.arange(0.95, 0.40, -0.05):
        m = (sat < 0.22) & (val > thr)
        m[:V.TABLE_V0] = False
        lab, n = V._label(m)
        best = None
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            a = len(ys)
            if a < 25 or a > 400:
                continue
            fill = a / float((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
            if fill < 0.45:
                continue
            if best is None or a > best[0]:
                best = (a, float(xs.mean()), float(ys.mean()), float(thr))
        if best:
            return best
    return None


def find_button(front, log):
    b = find_button_uv(front)
    if b is None:
        log('[button] not found in front image')
        return None
    w = V.ray_plane(b[1], b[2], 0.02)
    log(f'[button] blob at ({b[1]:.1f},{b[2]:.1f}) area {b[0]} thr {b[3]:.2f} -> {np.round(w, 3).tolist()}')
    return np.array(w[:2])


BUTTON_TOP_Z = 0.025      # white base top (front depth); the plunger is pressed with TCP z~0.04


def wrist_button_xy(img, pos, yaw, guess, radius=0.06):
    """Button centre from a wrist image: bright, weakly saturated, compact square blob."""
    ext = V.wrist_extrinsic(pos, yaw)
    h, sat, val = V.rgb_to_hsv(img)
    lows = val[:185][sat[:185] < 0.25]
    hi = float(np.percentile(lows, 99)) if lows.size > 50 else 1.0
    best = None
    for frac in (0.92, 0.85, 0.78, 0.70, 0.62, 0.55, 0.48):
        thr = max(0.3, frac * hi)
        m = (sat < 0.32) & (val > thr)
        m[185:, :] = False          # gripper fingers region
        if V._ndi is not None:
            m = V._ndi.binary_fill_holes(m)
        lab, n = V._label(m)
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            if len(ys) < 60:
                continue
            fill = len(ys) / float((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
            if fill < 0.5:
                continue
            P = V.rays_to_plane(xs.astype(float), ys.astype(float), BUTTON_TOP_Z, ext)[:, :2]
            e = np.ptp(P, axis=0)
            if e.max() > 0.09 or e.min() < 0.045:
                continue
            c = P.mean(0) - WRIST_BIAS
            d = float(np.linalg.norm(c - guess))
            sc = d + 2.0 * abs(0.07 - float(e.min()))
            if d < radius and (best is None or sc < best[5]):
                best = (d, c, len(ys), frac, e, sc)
        if best is not None:
            break
    return best


def wrist_button(robot, guess, log, radius=0.06):
    try:
        robot.observe()
        st = robot.state(); img = robot.wrist
        if img is None:
            return None
        best = wrist_button_xy(img, st['pos'], st['yaw'], guess, radius)
        if best is None:
            log('[button] wrist: no button-like blob near guess')
            return None
        log(f'[button] wrist refined {np.round(best[1], 4).tolist()} (moved {best[0]:.3f}, area {best[2]}, '
            f'extent {np.round(best[4], 3).tolist()})')
        return best[1]
    except EpisodeEnded:
        raise
    except Exception as e:
        log(f'[button] wrist refine failed: {e}')
        return None


def wrist_refine(robot, color, xy_guess, log, radius=0.03):
    """Use the wrist camera (pose from TCP state) to refine target xy and choose a grasp yaw."""
    try:
        robot.observe()
        st = robot.state()
        img = robot.wrist
        if img is None:
            return None
        objs = V.wrist_objects(img, st['pos'], st['yaw'])
        if not objs:
            log('[wrist] no object blob')
            return None
        for o in objs:
            o['d'] = float(np.linalg.norm(o['xy'] - WRIST_BIAS - xy_guess))
        o = min(objs, key=lambda o: o['d'])
        if o['d'] > radius:
            log(f'[wrist] nearest blob {o["d"]:.3f} m from guess: rejected')
            return None
        xy = o['xy'] - WRIST_BIAS
        ang, major, minor = V.principal_axes(o['pts'])
        yaw = None
        if major > 1.15 * minor and minor < 0.07:
            yaw = ang + math.pi / 2       # fingers close along the TCP y axis
        log(f'[wrist] refined xy {np.round(xy, 4).tolist()} (moved {o["d"]:.3f}) extents '
            f'{major:.3f}x{minor:.3f} yaw {None if yaw is None else round(math.degrees(yaw), 1)} '
            f'edge {o["touch_edge"]}')
        return {'xy': xy, 'yaw': yaw, 'size': major}
    except Exception as e:
        log(f'[wrist] refine failed: {e}')
        return None


def fingers_now(robot):
    st = robot.last_state
    if st is None:
        try:
            robot.observe(); st = robot.last_state
        except EpisodeEnded:
            raise
        except Exception:
            return None
    if st is None:
        return None
    f = st.get('fingers')
    return None if f is None else float(np.mean(f))


def holding_check(robot, log):
    try:
        robot.observe()
        fw = fingers_now(robot)
        m = V.finger_metric(robot.wrist) if robot.wrist is not None else None
        area = None
        if robot.wrist is not None:
            area = int(V.obj_mask(robot.wrist, top=0)[120:, 40:216].sum())
        log(f'[grasp] fingers {fw}, finger metric {m}, object area in hand region {area}')
        if fw is not None:
            if fw < 0.0025:
                return False
            if fw < 0.036:
                return True
        if m is None:
            return None
        if m > 0.32:
            return False
        if -0.15 < m <= 0.32 or (area or 0) > 3000:
            return True
        return False
    except EpisodeEnded:
        raise
    except Exception as e:
        log(f'[grasp] check failed: {e}')
        return None


def best_yaw(obj_yaw, cur_yaw):
    """Gripper yaw equivalent (mod 180deg) to obj_yaw, nearest the current yaw, within [-pi, pi]."""
    cands = [obj_yaw + k * math.pi for k in range(-3, 4)]
    cands = [c for c in cands if -math.pi <= c <= math.pi] or [wrap(obj_yaw)]
    return min(cands, key=lambda c: abs(wrap(c - cur_yaw)))


# ------------------------------------------------------------------ manipulation
def pick(robot, color, xy, log, attempt_limit=3):
    """Returns (success, xy_used, yaw_used)."""
    xy = np.array(xy, float)
    yaw = robot.state()['yaw'] or 0.0
    for attempt in range(attempt_limit):
        robot.grip_cmd = -1.0
        robot.move_to([xy[0], xy[1], HOVER_Z], yaw=None, speed=0.02, tol=0.006)
        ref = wrist_refine(robot, color, xy, log, radius=0.02 if attempt == 0 else 0.03)
        if ref is not None:
            xy = ref['xy']
            if ref['yaw'] is not None:
                yaw = best_yaw(ref['yaw'], robot.state()['yaw'] or 0.0)
        robot.move_to([xy[0], xy[1], 0.12], yaw=yaw, speed=0.02, tol=0.005)
        ref2 = wrist_refine(robot, color, xy, log, radius=0.015)
        if ref2 is not None:
            xy = ref2['xy']
            if ref2['yaw'] is not None:
                yaw = best_yaw(ref2['yaw'], robot.state()['yaw'] or yaw)
        robot.move_to([xy[0], xy[1], 0.06], yaw=yaw, speed=0.015, tol=0.004)
        robot.move_to([xy[0], xy[1], GRASP_Z], yaw=yaw, speed=0.006, tol=0.004, max_steps=25)
        robot.hold(12, grip=1.0)
        try:
            robot.observe()
            fw = fingers_now(robot)
            m = V.finger_metric(robot.wrist) if robot.wrist is not None else None
            log(f'[pick] after close: fingers {fw} metric {m}')
            not_closed = (fw is not None and fw > 0.037) or (fw is None and m is not None and m < -0.15)
            if not_closed:
                # fingers still wide open: the close command did nothing -> flip the sign
                robot.grip_sign = -robot.grip_sign
                log(f'[gripper] fingers did not close; flipping grip sign to {robot.grip_sign}')
                robot.hold(12, grip=1.0)
                robot.observe()
                fw2 = fingers_now(robot)
                m2 = V.finger_metric(robot.wrist)
                log(f'[pick] after flipped close: fingers {fw2} metric {m2}')
                if (fw2 is not None and fw2 > 0.037) or (fw2 is None and m2 < -0.15):
                    robot.grip_sign = -robot.grip_sign
                    robot.hold(12, grip=1.0)
        except EpisodeEnded:
            raise
        except Exception as e:
            log(f'[pick] finger check failed: {e}')
        robot.move_to([xy[0], xy[1], LIFT_Z], yaw=None, speed=0.012, tol=0.008, max_steps=40)
        ok = holding_check(robot, log)
        log(f'[pick] attempt {attempt + 1}: holding={ok}')
        if ok or ok is None:
            return True, xy, yaw
        robot.hold(8, grip=-1.0)
        # the object may have been pushed: look again from above
        robot.move_to([xy[0], xy[1], HOVER_Z], yaw=None, speed=0.02, tol=0.008, max_steps=20)
    return False, xy, yaw


def place(robot, xy, yaw, log):
    robot.move_to([xy[0], xy[1], 0.06], yaw=None, speed=0.012, tol=0.005, max_steps=40)
    robot.move_to([xy[0], xy[1], PLACE_Z], yaw=None, speed=0.005, tol=0.004, max_steps=25)
    robot.hold(8, grip=-1.0)
    robot.move_to([xy[0], xy[1], 0.10], yaw=None, speed=0.008, tol=0.008, max_steps=20)


def front_layout(front):
    """World xy of every object blob in a front image."""
    return [np.array(V.ray_plane(b['u'], b['v'])[:2]) for b in V.blobs(front)]


def relocate_target(robot, others, place_xy, log):
    """After a place: clear the front view, then find the object that is not one of the others.
    Returns (target xy, new others list)."""
    try:
        robot.move_to([mcp_io.HOME[0], mcp_io.HOME[1], 0.40], yaw=None, speed=0.025, tol=0.02,
                      max_steps=30)
        robot.observe()
        front = robot.front
        if front is None:
            return place_xy, others
        save_png(f'front_relocate_{robot.steps_used}.png', front)
        cur = front_layout(front)
        if not cur:
            log('[relocate] no objects visible; keeping place xy')
            return place_xy, others
        # match others to current blobs; the unmatched blob nearest the place xy is the target
        from tracker import _assign
        C = np.array([[float(np.linalg.norm(o - c)) for c in cur] for o in others]) if others else \
            np.zeros((0, len(cur)))
        used = set()
        if C.size:
            for r, c in _assign(C):
                if C[r, c] < 0.025:
                    used.add(c)
        free = [j for j in range(len(cur)) if j not in used]
        if not free:
            log('[relocate] every blob matched another object; using nearest to place xy')
            free = list(range(len(cur)))
        j = min(free, key=lambda j: float(np.linalg.norm(cur[j] - place_xy)))
        txy = cur[j]
        log(f'[relocate] target at {np.round(txy, 3).tolist()} ({float(np.linalg.norm(txy - place_xy)):.3f} m '
            f'from place xy; {len(free)} unmatched of {len(cur)})')
        new_others = [cur[k] for k in range(len(cur)) if k != j]
        return txy, new_others
    except EpisodeEnded:
        raise
    except Exception as e:
        log(f'[relocate] failed: {e}')
        return place_xy, others


def press_button(robot, bxy, log):
    robot.move_to([bxy[0], bxy[1], 0.15], yaw=0.0, speed=0.02, tol=0.006)
    for k in range(2):
        ref = wrist_button(robot, bxy, log, radius=0.06 if k == 0 else 0.03)
        if ref is None:
            break
        bxy = ref
        robot.move_to([bxy[0], bxy[1], 0.15], yaw=None, speed=0.01, tol=0.004, max_steps=20)
    robot.hold(10, grip=1.0)
    robot.move_to([bxy[0], bxy[1], 0.06], yaw=None, speed=0.012, tol=0.005, max_steps=30)
    robot.move_to([bxy[0], bxy[1], BUTTON_PRESS_Z], yaw=None, speed=0.005, tol=0.003, max_steps=25)
    robot.hold(4)
    robot.move_to([bxy[0], bxy[1], 0.12], yaw=None, speed=0.015, tol=0.01, max_steps=20)


# ------------------------------------------------------------------ main
def main(ctx):
    log = Log()
    log('=== VideoRepick controller start ===')
    robot = Robot(ctx, log)
    try:
        _run(ctx, robot, log)
    except EpisodeEnded:
        log(f'[main] episode ended; success flag {robot.success}; steps {robot.steps_used}')
    except Exception as e:
        log(f'[main] ERROR {e!r}\n{traceback.format_exc()}')
        # last resort: keep going with whatever is possible is not safe; just stop
    log(f'=== done: steps {robot.steps_used}, calls {robot.calls}, success flag {robot.success} ===')


def _run(ctx, robot, log):
    meta, texts, images, _ = robot.observe()
    log(f'[obs] {len(images)} images, {len(texts)} texts; meta: {summarize(meta)[:3000]}')
    for i, d in enumerate(images[:6]):
        im = d['img']
        log(f'[obs] image {i}: mode {getattr(im, "mode", None)} size {getattr(im, "size", None)} '
            f'mime {d.get("mime")}')
    smeta, stexts = {}, []
    try:
        r = mcp_io.call_tool(ctx, 'status')
        smeta, stexts, simages = mcp_io.split_reply(r)
        log(f'[status] {summarize(smeta)[:2000]}')
    except Exception as e:
        log(f'[status] failed: {e}')
        simages = []
    instr = mcp_io.find_instruction(meta, texts) or mcp_io.find_instruction(smeta, stexts)
    n_rep, how = mcp_io.parse_count(instr)
    log(f'[task] instruction: {instr!r} -> {n_rep} pick/place cycles ({how})')

    if robot.front is not None:
        save_png('front_start.png', robot.front)
    if robot.wrist is not None:
        save_png('wrist_start.png', robot.wrist)

    # ---- conditioning video
    seqs = []
    try:
        seqs += mcp_io.video_from_reply(meta, texts, images, log)
        seqs += mcp_io.video_from_reply(smeta, stexts, simages, log)
    except Exception as e:
        log(f'[video] reply search failed: {e}')
    if not seqs:
        try:
            seqs += mcp_io.video_from_disk(log)
        except Exception as e:
            log(f'[video] disk search failed: {e}')
    log(f'[video] {len(seqs)} candidate sequences: ' + ', '.join(f'{n}({len(f)})' for n, f in seqs))
    res, frames = choose_video(seqs, log) if seqs else (None, None)

    front = robot.front
    if front is None:
        raise RuntimeError('no front image')
    if res is not None:
        txy, tb = locate_target_now(front, res, log)
    else:
        try:
            V.OBJ['hue'] = None
            log(f'[target] no video: object hue {V.set_object_hue(front)} single {V.calibrate_single(front)}')
        except Exception as e:
            log(f'[target] hue init failed: {e!r}')
        txy, tb = fallback_target(front, log)
    if txy is None:
        raise RuntimeError('no blocks visible')
    color = tb['color']
    bxy = find_button(front, log)
    log(f'[plan] target {color} at {np.round(txy, 3).tolist()}, button {None if bxy is None else np.round(bxy, 3).tolist()}')

    # ---- state + interface checks
    if not robot.calibrate(meta):
        robot.calibrate(smeta) or None
        if robot.sr.path is not None:
            robot.open_loop = False
    robot.probe()
    robot.check_gripper_sign()

    # ---- pick / place cycles
    xy = txy
    others = [w for w in front_layout(front) if float(np.linalg.norm(w - txy)) > 0.012]
    log(f'[plan] {len(others)} other objects recorded')
    for c in range(n_rep):
        log(f'[cycle] {c + 1}/{n_rep} pick at {np.round(xy, 3).tolist()} (steps used {robot.steps_used})')
        ok, xy, yaw = pick(robot, color, xy, log)
        if not ok:
            log('[cycle] pick failed after retries')
        place(robot, xy, yaw, log)
        if c + 1 < n_rep:
            xy, others = relocate_target(robot, others, xy, log)
    # ---- button
    if bxy is None:
        robot.move_to([xy[0], xy[1], 0.35], speed=0.02, tol=0.01)
        robot.observe()
        bxy = find_button(robot.front, log)
    if bxy is not None:
        log(f'[button] pressing at {np.round(bxy, 3).tolist()}')
        press_button(robot, bxy, log)
    robot.observe()
    if robot.front is not None:
        save_png('front_end.png', robot.front)
    log(f'[main] finished sequence; ended={robot.ended} success={robot.success}')
