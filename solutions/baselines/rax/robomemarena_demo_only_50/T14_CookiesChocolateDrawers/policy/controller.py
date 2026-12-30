"""T14 Cookies/Chocolate/Drawers controller.

Strategy: perceive the layout (cabinet handle, cookie box, chocolate box) from the first
agentview image, choose the nearest expert demonstration, and replay its actions as
feed-forward while a feedback term tracks that demo's end-effector trajectory shifted by
the perceived layout offsets.  Every perception / parsing failure degrades to plain replay.
"""
import base64
import io
import json
import math
import os
import time
import traceback

import numpy as np

try:
    from perception import cabinet_feats, blob
except Exception:  # pragma: no cover - bundled module should always import
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from perception import cabinet_feats, blob

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = '/workspace/output'
POS0 = np.array([-0.05846466056582394, 2.489115381551979e-12, 0.6712794757296399])
ROT0 = np.array([3.140339335468502, 0.0007735038743551996, -0.08922200721618087])
FING0 = np.array([0.03872920141715636, -0.0387291413149506])

KP_POS = 6.0      # action units per metre (same gain as the expert)
KP_ROT = 2.0      # action units per radian (same as the expert)
CORR_POS_MAX = 0.6
CORR_ROT_MAX = 0.3
WALL_LIMIT = 4500.0
EXCLUDE_DEMO = None  # offline testing only
CHOSEN = None

_T_START = time.time()
_LOGF = None


def log(*args):
    global _LOGF
    msg = ' '.join(str(a) for a in args)
    line = '[%7.1fs] %s' % (time.time() - _T_START, msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _LOGF is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            _LOGF = open(os.path.join(OUT_DIR, 'controller_log.txt'), 'a')
        _LOGF.write(line + '\n')
        _LOGF.flush()
    except Exception:
        pass


# ----------------------------------------------------------------------------- rotations
def rotvec_to_mat(v):
    v = np.asarray(v, dtype=float)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def mat_to_rotvec(R):
    R = np.asarray(R, dtype=float)
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: use the symmetric part
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        k = k / np.linalg.norm(k)
        # fix sign using the antisymmetric part
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if np.dot(w, k) < 0:
            k = -k
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2 * math.sin(th)) * th


def quat_xyzw_to_mat(q):
    x, y, z, w = [float(a) for a in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat_xyzw(R):
    v = mat_to_rotvec(R)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.array([0, 0, 0, 1.0])
    k = v / th
    return np.r_[k * math.sin(th / 2), math.cos(th / 2)]


# ----------------------------------------------------------------------------- reply parsing
def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def numeric_lists(obj, path=(), out=None, depth=0):
    """All lists of numbers inside obj, with their access paths."""
    if out is None:
        out = []
    if depth > 12:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            numeric_lists(v, path + (k,), out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 0 and len(obj) <= 64 and all(_is_num(x) for x in obj):
            out.append((path, [float(x) for x in obj]))
        elif len(obj) <= 64:
            for i, v in enumerate(obj):
                numeric_lists(v, path + (i,), out, depth + 1)
    return out


def get_path(obj, path):
    for p in path:
        obj = obj[p]
    return obj


def find_flag(obj, names, depth=0):
    """True if any key in names is set truthy anywhere in obj."""
    if depth > 8:
        return False
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in names and v is True:
                return True
            if isinstance(v, (dict, list)) and find_flag(v, names, depth + 1):
                return True
    elif isinstance(obj, list) and len(obj) < 200:
        for v in obj:
            if isinstance(v, (dict, list)) and find_flag(v, names, depth + 1):
                return True
    return False


def split_reply(reply):
    texts, images = [], []
    if isinstance(reply, list):
        reply = {'content': reply}
    if isinstance(reply, str):
        try:
            reply = {'content': [], 'structuredContent': json.loads(reply)}
        except Exception:
            reply = {'content': []}
    if isinstance(reply, dict):
        content = reply.get('content') or []
        for b in content:
            if not isinstance(b, dict):
                continue
            t = b.get('type')
            if t == 'text':
                s = b.get('text', '')
                try:
                    texts.append(json.loads(s))
                except Exception:
                    texts.append(s)
            elif t == 'image':
                images.append(b)
            elif t == 'resource' and isinstance(b.get('resource'), dict):
                res = b['resource']
                if 'image' in str(res.get('mimeType', '')) and res.get('blob'):
                    images.append({'data': res['blob'], 'mimeType': res.get('mimeType')})
        sc = reply.get('structuredContent')
        if sc is not None:
            texts.append(sc)
    return texts, images


def decode_image(b):
    try:
        from PIL import Image
        data = base64.b64decode(b.get('data', ''))
        im = Image.open(io.BytesIO(data))
        if im.mode not in ('RGB', 'RGBA', 'P'):
            return None
        im = np.asarray(im.convert('RGB'))
        return im
    except Exception:
        return None


class StateReader:
    """Locates the end-effector pose in replies by matching the known initial pose."""

    def __init__(self):
        self.pos_loc = None      # (text_index, path, offset)
        self.rot_loc = None      # (text_index, path, offset, kind)
        self.rel_pos0 = None     # for the relative fallback
        self.mode = None

    def calibrate(self, texts):
        best = None
        for ti, t in enumerate(texts):
            for path, L in numeric_lists(t):
                for o in range(0, len(L) - 2):
                    if np.max(np.abs(np.array(L[o:o + 3]) - POS0)) < 3e-3:
                        score = sum(1 for p in path if isinstance(p, str) and any(
                            s in p.lower() for s in ('state', 'eef', 'pos', 'tcp', 'proprio', 'robot', 'obs')))
                        score -= 3 * sum(1 for p in path if isinstance(p, str) and any(
                            s in p.lower() for s in ('target', 'init', 'home', 'goal', 'command', 'reset', 'start')))
                        if best is None or score > best[0]:
                            best = (score, (ti, path, o))
        if best is not None:
            self.pos_loc = best[1]
            self.mode = 'exact'
        # orientation
        R0 = rotvec_to_mat(ROT0)
        q0 = mat_to_quat_xyzw(R0)
        for ti, t in enumerate(texts):
            for path, L in numeric_lists(t):
                for o in range(0, len(L) - 2):
                    v = np.array(L[o:o + 3])
                    try:
                        if np.linalg.norm(mat_to_rotvec(rotvec_to_mat(v).T @ R0)) < 0.02 and np.linalg.norm(v) > 1.0:
                            self.rot_loc = (ti, path, o, 'rotvec')
                            break
                    except Exception:
                        pass
                    if o + 4 <= len(L):
                        q = np.array(L[o:o + 4])
                        if abs(np.linalg.norm(q) - 1) < 0.02:
                            if min(np.abs(q - q0).max(), np.abs(q + q0).max()) < 0.02:
                                self.rot_loc = (ti, path, o, 'xyzw')
                                break
                            qw = np.r_[q[1:], q[0]]
                            if min(np.abs(qw - q0).max(), np.abs(qw + q0).max()) < 0.02:
                                self.rot_loc = (ti, path, o, 'wxyz')
                                break
                if self.rot_loc is not None:
                    break
            if self.rot_loc is not None:
                break
        if self.pos_loc is None:
            # relative fallback: an 8-vector under a state-like key
            for ti, t in enumerate(texts):
                for path, L in numeric_lists(t):
                    key = ' '.join(str(p).lower() for p in path)
                    if len(L) in (8, 9, 10) and any(s in key for s in ('state', 'proprio', 'eef', 'tcp')):
                        self.pos_loc = (ti, path, 0)
                        self.rel_pos0 = np.array(L[0:3])
                        self.mode = 'relative'
                        break
                if self.pos_loc is not None:
                    break
        log('state calibration: mode', self.mode, 'pos_loc', self.pos_loc, 'rot_loc', self.rot_loc)
        return self.pos_loc is not None

    def calibrate_to(self, texts, p, r):
        """Locate a known current pose (from observe) inside another reply format."""
        for ti, t in enumerate(texts):
            for path, L in numeric_lists(t):
                for o in range(0, len(L) - 2):
                    if np.max(np.abs(np.array(L[o:o + 3]) - p)) < 1e-4:
                        self.pos_loc = (ti, path, o)
                        self.mode = 'exact'
                        break
                if self.pos_loc:
                    break
            if self.pos_loc:
                break
        if self.pos_loc is not None and r is not None:
            for ti, t in enumerate(texts):
                for path, L in numeric_lists(t):
                    for o in range(0, len(L) - 2):
                        v = np.array(L[o:o + 3])
                        if np.linalg.norm(v) > 0.5 and np.linalg.norm(mat_to_rotvec(rotvec_to_mat(v).T @ r)) < 1e-3:
                            self.rot_loc = (ti, path, o, 'rotvec')
                            break
                    if self.rot_loc:
                        break
                if self.rot_loc:
                    break
        log('step-reply reader: pos_loc', self.pos_loc, 'rot_loc', self.rot_loc)
        return self.pos_loc is not None

    def read(self, texts):
        pos = rot = None
        try:
            if self.pos_loc is not None:
                ti, path, o = self.pos_loc
                L = get_path(texts[ti], path)
                p = np.array([float(x) for x in L[o:o + 3]])
                if self.mode == 'relative':
                    p = p - self.rel_pos0 + POS0
                if np.all(np.isfinite(p)) and np.max(np.abs(p)) < 3:
                    pos = p
        except Exception:
            pos = None
        try:
            if self.rot_loc is not None:
                ti, path, o, kind = self.rot_loc
                L = get_path(texts[ti], path)
                if kind == 'rotvec':
                    rot = rotvec_to_mat([float(x) for x in L[o:o + 3]])
                elif kind == 'xyzw':
                    rot = quat_xyzw_to_mat(L[o:o + 4])
                else:
                    q = [float(x) for x in L[o:o + 4]]
                    rot = quat_xyzw_to_mat(q[1:] + q[:1])
        except Exception:
            rot = None
        return pos, rot


# ----------------------------------------------------------------------------- the controller
class Runner:
    def __init__(self, ctx):
        self.ctx = ctx
        self.ended = False
        self.reader = StateReader()
        self.n_calls = 0
        self.t_calls = 0.0
        self.steps = 0
        self.last_texts = []
        self.last_images = []

    def call(self, tool, **args):
        t0 = time.time()
        r = self.ctx.call(tool, **args)
        self.t_calls += time.time() - t0
        self.n_calls += 1
        texts, images = split_reply(r)
        self.last_texts, self.last_images = texts, images
        for t in texts:
            if isinstance(t, dict) and find_flag(t, ('episode_ended', 'task_complete')):
                if not self.ended:
                    log('episode end flag seen after', self.steps, 'steps')
                self.ended = True
        return texts, images

    def observe(self):
        return self.call('arena_observe')

    def step(self, rows):
        clean = []
        for r in rows:
            r = [0.0 if not math.isfinite(float(x)) else max(-1.0, min(1.0, float(x))) for x in r]
            clean.append(r)
        texts, images = self.call('arena_step', actions=clean)
        self.steps += len(clean)
        return texts, images


def image_paths(obj, out=None, depth=0):
    if out is None:
        out = []
    if depth > 10:
        return out
    if isinstance(obj, dict):
        for v in obj.values():
            image_paths(v, out, depth + 1)
    elif isinstance(obj, list) and len(obj) < 500:
        for v in obj:
            image_paths(v, out, depth + 1)
    elif isinstance(obj, str) and obj.lower().endswith('.png') and 'depth' not in obj.lower():
        out.append(obj)
    return out


def load_path_image(p):
    try:
        from PIL import Image
        for cand in (p, os.path.join('/workspace', p)):
            if os.path.isfile(cand):
                im = Image.open(cand)
                if im.mode in ('RGB', 'RGBA', 'P'):
                    return np.asarray(im.convert('RGB'))
    except Exception:
        pass
    return None


def pick_agentview(images, ref, texts=()):
    """Return the decoded image most similar to the reference agentview frame."""
    best = None
    decoded = [decode_image(b) for b in images]
    if not any(d is not None for d in decoded):
        for t in texts:
            for p in image_paths(t)[:8]:
                decoded.append(load_path_image(p))
    for im in decoded:
        if im is None:
            continue
        if im.shape[:2] != (256, 256):
            try:
                from PIL import Image
                im = np.asarray(Image.fromarray(im).resize((256, 256)))
            except Exception:
                continue
        for flip in range(4):
            c = im
            if flip & 1:
                c = c[::-1]
            if flip & 2:
                c = c[:, ::-1]
            # compare outside the cabinet / object regions
            d = np.abs(c[:, :150].astype(float) - ref[:, :150].astype(float)).mean()
            if best is None or d < best[0]:
                best = (d, c, flip)
    return best


def estimate_layout(im, D):
    lay_mean = D['layout'][D['full']].mean(0)
    lo = D['layout'].min(0) - 0.012
    hi = D['layout'].max(0) + 0.012
    est = lay_mean.copy()
    ok = [False, False, False]
    try:
        f = cabinet_feats(im)
        if f is not None:
            est[0:2] = np.r_[f[0], f[1], 1.0] @ D['wH']
            ok[0] = True
    except Exception:
        log('cabinet feature error', traceback.format_exc())
    try:
        f = blob(im, 'cookie')
        if f is not None and 100 <= f[2] <= 260:
            est[2:4] = np.r_[f[0], f[1], 1.0] @ D['wC']
            ok[1] = True
    except Exception:
        log('cookie feature error', traceback.format_exc())
    try:
        f = blob(im, 'choc')
        if f is not None and 40 <= f[2] <= 130:
            est[4:6] = np.r_[f[0], f[1], 1.0] @ D['wK']
            ok[2] = True
    except Exception:
        log('choc feature error', traceback.format_exc())
    clipped = np.clip(est, lo, hi)
    if np.any(np.abs(clipped - est) > 1e-9):
        log('layout estimate clipped', est.round(4).tolist(), '->', clipped.round(4).tolist())
    return clipped, ok


def offset_weights(E, N):
    """Per-step weights (H, cookie, choc) for the offset blend, from the demo's event indices."""
    e1, e2, e3, e8 = int(E[1]), int(E[2]), int(E[3]), int(E[8])
    keys = [(0, (1, 0, 0)), (e1 + 60, (1, 0, 0)), (e2 - 100, (0, 1, 0)), (e2 + 60, (0, 1, 0)),
            (e3 - 60, (1, 0, 0)), (e8 - 110, (1, 0, 0)), (e8 - 50, (0, 0, 1)), (e8 + 60, (0, 0, 1)),
            (e8 + 140, (1, 0, 0)), (N + 1000, (1, 0, 0))]
    W = np.zeros((N, 3))
    for t in range(N):
        for (ta, wa), (tb, wb) in zip(keys[:-1], keys[1:]):
            if ta <= t < tb:
                s = (t - ta) / max(1, tb - ta)
                W[t] = (1 - s) * np.array(wa) + s * np.array(wb)
                break
        else:
            W[t] = (1, 0, 0)
    return W


def main(ctx):
    log('controller start')
    D = dict(np.load(os.path.join(HERE, 'demos.npz')))
    R = Runner(ctx)
    texts, images = [], []
    for attempt in range(3):
        try:
            texts, images = R.observe()
            break
        except Exception:
            log('observe failed', traceback.format_exc())
            time.sleep(2)
    have_state = False
    try:
        have_state = R.reader.calibrate(texts)
    except Exception:
        log('calibration error', traceback.format_exc())
    if not have_state:
        log('no state in observe text; text summary:', str(texts)[:1500])

    # ---- perception
    lay = D['layout'][D['full']].mean(0)
    try:
        best = pick_agentview(images, D['ref'], texts)
        if best is not None:
            log('agentview match diff %.2f flip %d (n images %d)' % (best[0], best[2], len(images)))
            if best[0] < 30:
                lay, ok = estimate_layout(best[1], D)
                log('layout estimate', np.round(lay, 4).tolist(), 'ok', ok)
                try:
                    from PIL import Image
                    Image.fromarray(best[1]).save(os.path.join(OUT_DIR, 'agentview0.png'))
                except Exception:
                    pass
            else:
                log('agentview match too poor; using mean layout')
        else:
            log('no decodable images; using mean layout')
    except Exception:
        log('perception error', traceback.format_exc())

    # ---- choose demo
    full = np.array([i for i in np.nonzero(D['full'])[0] if str(D['names'][i]) != EXCLUDE_DEMO])
    L = D['layout']
    dist = (np.linalg.norm(L[full, 0:2] - lay[0:2], axis=1) * 1.0
            + np.linalg.norm(L[full, 2:4] - lay[2:4], axis=1) * 0.4
            + np.linalg.norm(L[full, 4:6] - lay[4:6], axis=1) * 0.3)
    di = int(full[int(np.argmin(dist))])
    N = int(D['N'][di])
    A = D['A'][di, :N].astype(float)
    T = D['T'][di, :N].astype(float)
    E = D['E'][di]
    dH = lay[0:2] - L[di, 0:2]
    dC = lay[2:4] - L[di, 2:4]
    dK = lay[4:6] - L[di, 4:6]
    log('chosen demo', str(D['names'][di]), 'N', N, 'dH', dH.round(4).tolist(), 'dC', dC.round(4).tolist(),
        'dK', dK.round(4).tolist())
    global CHOSEN
    CHOSEN = di
    W = offset_weights(E, N)
    OFF = np.zeros((N, 3))
    OFF[:, 0:2] = W[:, 0:1] * dH + W[:, 1:2] * dC + W[:, 2:3] * dK
    REF_R = [None] * N

    # ---- replay with feedback
    t = 0
    chunk = 2
    pos, rot = (R.reader.read(texts) if have_state else (None, None))
    fb_fail = 0
    step_fail = 0
    step_reader = None
    step_reader_tried = False
    big_err = 0
    max_err = 0.0
    trace = []
    while t < N and not R.ended:
        elapsed = time.time() - _T_START
        if elapsed > WALL_LIMIT - 120:
            log('wall budget nearly exhausted; stopping')
            break
        # adapt chunk size to latency
        if R.n_calls >= 5:
            per_call = R.t_calls / R.n_calls
            remaining_calls = (WALL_LIMIT - 300 - elapsed) / max(per_call, 1e-3)
            need = (N - t + 60)
            chunk = 2 if remaining_calls > need / 2 * 1.5 else (3 if remaining_calls > need / 3 * 1.3 else 5)
        n = min(chunk, N - t)
        rows = []
        corr_p = np.zeros(3)
        corr_r = np.zeros(3)
        if pos is not None:
            err = (T[t, 0:3] + OFF[t]) - pos
            max_err = max(max_err, float(np.linalg.norm(err)))
            big_err = big_err + 1 if np.linalg.norm(err) > 0.10 else 0
            if big_err >= 8:
                log('tracking error stays large at t', t, np.round(err, 3).tolist(), '-> feedback disabled (pure replay)')
                have_state = False
                pos = rot = None
                err = np.zeros(3)
            corr_p = np.clip(KP_POS * err, -CORR_POS_MAX, CORR_POS_MAX)
            if rot is not None and have_state:
                try:
                    if REF_R[t] is None:
                        REF_R[t] = rotvec_to_mat(T[t, 3:6])
                    rerr = mat_to_rotvec(REF_R[t] @ rot.T)
                    if np.linalg.norm(rerr) < 1.0:
                        corr_r = np.clip(KP_ROT * rerr, -CORR_ROT_MAX, CORR_ROT_MAX)
                except Exception:
                    corr_r = np.zeros(3)
            if t % 50 < n:
                trace.append((t, np.round(pos, 4).tolist(), np.round(err, 4).tolist()))
                log('t', t, 'pos', np.round(pos, 3).tolist(), 'err', np.round(err, 4).tolist(),
                    'corr', np.round(corr_p, 3).tolist(), np.round(corr_r, 3).tolist(), 'chunk', chunk)
        for j in range(n):
            a = A[t + j].copy()
            a[0:3] += corr_p
            a[3:6] += corr_r
            rows.append(a.tolist())
        try:
            texts, images = R.step(rows)
        except Exception:
            log('step error at t', t, traceback.format_exc())
            # check whether the episode is still alive
            step_fail += 1
            alive = False
            for attempt in range(3):
                time.sleep(1.0)
                try:
                    texts, images = R.observe()
                    alive = True
                    break
                except Exception:
                    log('observe failed', attempt)
            if not alive or R.ended or step_fail > 8:
                log('stopping after step failure; alive', alive, 'ended', R.ended, 'fails', step_fail)
                break
            if have_state:
                pos, rot = R.reader.read(texts)
            continue
        t += n
        if have_state:
            step_texts = texts
            p, r = (step_reader.read(step_texts) if step_reader is not None else R.reader.read(step_texts))
            if p is None:
                try:
                    texts2, _ = R.observe()
                    p, r = R.reader.read(texts2)
                    if p is not None and step_reader is None and not step_reader_tried:
                        step_reader_tried = True
                        try:
                            cand = StateReader()
                            if cand.calibrate_to(step_texts, p, r):
                                step_reader = cand
                        except Exception:
                            log('step reader calibration error', traceback.format_exc())
                except Exception:
                    p, r = None, None
            if p is None:
                fb_fail += 1
                if fb_fail > 20:
                    log('state reads keep failing; pure replay from now')
                    have_state = False
            pos, rot = p, r

    log('replay finished at t', t, 'of', N, 'ended', R.ended, 'max tracking err %.4f' % max_err,
        'calls', R.n_calls, 'avg call %.3fs' % (R.t_calls / max(1, R.n_calls)))
    # ---- tail: make sure the last object is released and the arm backs off
    if not R.ended:
        try:
            R.step([[0, 0, 0, 0, 0, 0, -1.0]] * 15)
            if not R.ended:
                R.step([[0, 0, 0.3, 0, 0, 0, -1.0]] * 15)
            if not R.ended:
                R.step([[0, 0, 0, 0, 0, 0, -1.0]] * 20)
        except Exception:
            log('tail error', traceback.format_exc())
    log('controller done; steps', R.steps, 'ended', R.ended)
