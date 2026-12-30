"""T15 ButterFrypanPourMilkTwice controller.

Strategy (developed offline from 50 expert demonstrations, no simulator access):
  * Butter position and the robot start pose are identical in every demo; only the milk
    carton and the frypan move (about +/-1 cm).
  * Perceive milk and pan from the start wrist image (colour blobs -> linear regression onto
    the expert's milk-grasp xy and butter-release xy).
  * Choose the demo whose milk/pan labels are nearest, replay its actions, and add a
    proportional position correction so the TCP follows that demo's TCP trajectory shifted
    phase-wise by (perceived - demo) pan / milk offsets.
  * Every perception / parsing failure degrades to a plain replay of a demo.
"""
import base64
import json
import math
import os
import time
import traceback

import perception as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = '/workspace/output'
WALL_LIMIT = 4500.0
WALL_MARGIN = 700.0
K_POS = 12.0          # action units per metre of position error
MAX_CORR = 0.35       # cap on the added correction per axis
MAX_SHIFT = 0.025     # cap on any phase shift (m)
CHECK_STEP = 25       # step at which the state frame is validated before enabling feedback
FEEDBACK_START = 26

_T0 = time.time()
_LOG = None


def log(**kw):
    global _LOG
    kw['t'] = round(time.time() - _T0, 2)
    try:
        if _LOG is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            _LOG = open(os.path.join(OUT_DIR, 'controller_log.jsonl'), 'a')
        _LOG.write(json.dumps(kw, default=str) + '\n'); _LOG.flush()
    except Exception:
        pass
    try:
        print(json.dumps(kw, default=str)[:600], flush=True)
    except Exception:
        pass


# ----------------------------------------------------------------------------- reply parsing
def reply_json(reply):
    """Merge all JSON found in a tool reply (text blocks + structuredContent)."""
    out = {}
    if not isinstance(reply, dict):
        return out
    sc = reply.get('structuredContent')
    if isinstance(sc, dict):
        out.update(sc)
    for b in reply.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'text':
            try:
                j = json.loads(b.get('text', ''))
                if isinstance(j, dict):
                    for k, v in j.items():
                        out.setdefault(k, v)
                else:
                    out.setdefault('_list', j)
            except Exception:
                pass
    return out


def reply_images(reply):
    """Return list of raw image bytes (inline image blocks or embedded resources)."""
    imgs = []
    if not isinstance(reply, dict):
        return imgs
    for b in reply.get('content', []) or []:
        if not isinstance(b, dict):
            continue
        try:
            if b.get('type') == 'image' and b.get('data'):
                imgs.append((b.get('mimeType', ''), base64.b64decode(b['data'])))
            elif b.get('type') == 'resource':
                res = b.get('resource') or {}
                if res.get('blob') and 'image' in str(res.get('mimeType', 'image')):
                    imgs.append((res.get('mimeType', ''), base64.b64decode(res['blob'])))
        except Exception:
            pass
    return imgs


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and obj and not all(isinstance(x, (int, float)) for x in obj):
        for i, v in enumerate(obj[:50]):
            yield from walk(v, path + (str(i),))


def numlist(v):
    return isinstance(v, list) and len(v) >= 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


STATE_NAMES = ('state', 'proprio', 'proprioception', 'robot_state', 'proprio_state', 'eef', 'ee_pos',
               'eef_pos', 'tcp', 'end_effector', 'position', 'pos', 'robot0_eef_pos')


def pos_candidates(meta):
    c = []
    for path, v in walk(meta):
        if numlist(v) and len(v) in (3, 6, 7, 8, 9):
            c.append((path, [float(x) for x in v[:3]], len(v)))
    return c


def find_flag(meta, names):
    for path, v in walk(meta):
        if path and path[-1] in names and isinstance(v, bool):
            if v:
                return True
    return False


def file_images(meta):
    """Image paths named in the JSON (fallback when no inline image blocks)."""
    out = []
    for path, v in walk(meta):
        if isinstance(v, str) and v.lower().endswith(('.png', '.jpg', '.jpeg')):
            for p in (v, os.path.join('/workspace', v)):
                if os.path.isfile(p):
                    try:
                        out.append(('file:' + '/'.join(path), open(p, 'rb').read()))
                    except Exception:
                        pass
                    break
    return out


class StateReader:
    """Locate the TCP position inside replies, robust to unknown layout."""

    def __init__(self, tcp0):
        self.tcp0 = tcp0
        self.key = None      # (last path element, length)
        self.offset = None   # measured - demo frame offset

    def calibrate(self, meta):
        cands = pos_candidates(meta)
        best = None
        for path, p, n in cands:
            if any(x in ('extrinsic', 'K', 'intrinsic', 'camera', 'cameras', 'calibration') for x in path):
                continue
            d = math.dist(p, self.tcp0)
            if best is None or d < best[0]:
                best = (d, path, p, n)
        if best and best[0] < 0.03:
            self.key = (best[1][-1] if best[1] else '', best[3]); self.offset = [0.0, 0.0, 0.0]
            log(ev='state_calibrated', mode='absolute', path=best[1], pos=best[2], dist=best[0])
            return True
        # name heuristics -> relative frame
        for path, p, n in cands:
            if path and any(s in path[-1].lower() for s in ('state', 'proprio', 'eef', 'tcp', 'ee_pos')) and n in (3, 7, 8):
                self.key = (path[-1], n); self.offset = [p[i] - self.tcp0[i] for i in range(3)]
                log(ev='state_calibrated', mode='relative', path=path, pos=p)
                return True
        log(ev='state_not_found', candidates=[(c[0], c[1], c[2]) for c in cands[:20]])
        return False

    def read(self, meta):
        if self.key is None:
            return None
        name, n = self.key
        for path, v in walk(meta):
            if (path[-1] if path else '') == name and numlist(v) and len(v) == n:
                return [float(v[i]) - self.offset[i] for i in range(3)]
        return None


# ----------------------------------------------------------------------------- perception
def perceive(images, lib):
    """Return (pred_label[4], info).  pred = [milk_x, milk_y, pan_x, pan_y] or None parts."""
    ref_w = lib['wrist_thumb']; ref_a = lib['agent_thumb']
    best = None
    for idx, (mime, data) in enumerate(images):
        try:
            img = P.decode_image(data)
        except Exception as e:
            log(ev='decode_fail', idx=idx, mime=mime, err=str(e)[:200])
            continue
        if len(img) != 256 or len(img[0]) != 256:
            log(ev='image_size', idx=idx, h=len(img), w=len(img[0]) if img else 0)
            continue
        for mode in ('none', 'v', 'h', 'vh'):
            im = P.flip(img, mode)
            th = P.thumb(im)
            dw = P.mad(th, ref_w); da = P.mad(th, ref_a)
            log(ev='image_match', idx=idx, mime=mime, flip=mode, d_wrist=round(dw, 2), d_agent=round(da, 2))
            if dw < da and (best is None or dw < best[0]):
                best = (dw, idx, mode, im)
            if mode == 'none' and da < 15 and dw > 30:
                break  # clearly agentview, upright
    info = {}
    mean = lib['label_mean']; lo = lib['label_min']; hi = lib['label_max']
    pred = [None, None, None, None]
    if best is None or best[0] > 25:
        info['wrist'] = 'not_found' if best is None else 'poor_match %.1f' % best[0]
        return pred, info
    info['wrist'] = dict(idx=best[1], flip=best[2], d=round(best[0], 2))
    ft = P.wrist_features(best[3])
    info['features'] = ft
    fmin = lib['feat_min']; fmax = lib['feat_max']
    if 'milk' in ft:
        v, u, n = ft['milk']
        ok = 0.6 * fmin[2] <= n <= 1.5 * fmax[2] and fmin[0] - 15 <= v <= fmax[0] + 15 and fmin[1] - 15 <= u <= fmax[1] + 15
        if ok:
            w = lib['milk_w']
            pred[0] = v * w[0][0] + u * w[1][0] + w[2][0]
            pred[1] = v * w[0][1] + u * w[1][1] + w[2][1]
        info['milk_ok'] = ok
    if 'pan' in ft:
        v, u, n = ft['pan']
        ok = 0.7 * fmin[5] <= n <= 1.3 * fmax[5] and fmin[3] - 15 <= v <= fmax[3] + 15 and fmin[4] - 15 <= u <= fmax[4] + 15
        if ok:
            w = lib['pan_w']
            pred[2] = v * w[0][0] + u * w[1][0] + w[2][0]
            pred[3] = v * w[0][1] + u * w[1][1] + w[2][1]
        info['pan_ok'] = ok
    # range sanity: far outside the demo range -> distrust; slightly outside -> clamp
    for i in range(4):
        if pred[i] is None:
            continue
        if pred[i] < lo[i] - 0.02 or pred[i] > hi[i] + 0.02:
            info['out_of_range_%d' % i] = pred[i]
            pred[i] = None
        else:
            pred[i] = min(max(pred[i], lo[i] - 0.01), hi[i] + 0.01)
    return pred, info


# ----------------------------------------------------------------------------- planning
def smooth(a):
    a = min(max(a, 0.0), 1.0)
    return a * a * (3 - 2 * a)


def build_shift(demo, d_pan, d_milk):
    ph = demo['phases']; n = demo['n']
    r1a = ph['lift1'] + 2; r1b = ph['trans1'] + 8
    r2a = ph['o1'] + 50; r2b = ph['desc'] - 8
    if r2b <= r2a + 10:
        r2a = ph['zmax']; r2b = ph['desc'] - 4
    r3a = ph['c2'] + 45; r3b = ph['pour'] - 5
    if r3b <= r3a + 10:
        r3b = r3a + 15

    def lerp(p, q, a):
        return [p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a]
    zero = [0.0, 0.0]
    out = []
    for t in range(n + 1):
        if t < r1a:
            s = zero
        elif t < r1b:
            s = lerp(zero, d_pan, smooth((t - r1a) / (r1b - r1a)))
        elif t < r2a:
            s = d_pan
        elif t < r2b:
            s = lerp(d_pan, d_milk, smooth((t - r2a) / (r2b - r2a)))
        elif t < r3a:
            s = d_milk
        elif t < r3b:
            s = lerp(d_milk, d_pan, smooth((t - r3a) / (r3b - r3a)))
        else:
            s = d_pan
        out.append(s)
    return out


def clampv(v, m):
    n = math.hypot(v[0], v[1])
    if n > m:
        return [v[0] * m / n, v[1] * m / n]
    return v


def choose_demo(lib, pred):
    demos = [d for d in lib['demos'] if d['name'] not in lib.get('exclude', [])]
    mean = lib['label_mean']
    full = [pred[i] if pred[i] is not None else mean[i] for i in range(4)]
    best = min(demos, key=lambda d: sum((d['label'][i] - full[i]) ** 2 for i in range(4)))
    return best, full


# ----------------------------------------------------------------------------- main
def _run(ctx, S):
    log(ev='start')
    lib = json.load(open(os.path.join(HERE, 'library.json')))
    tcp0 = lib['demos'][0]['tcp'][0]
    try:
        obs = ctx.call('arena_observe')
    except Exception as e:
        log(ev='observe_fail', err=str(e)[:300]); obs = {}
    meta = reply_json(obs)
    try:
        log(ev='observe_meta_keys', keys=list(meta.keys())[:40],
            blocks=[(b.get('type'), b.get('mimeType'), len(b.get('data', '') or b.get('text', '') or ''))
                    for b in (obs.get('content', []) if isinstance(obs, dict) else []) if isinstance(b, dict)])
        log(ev='observe_meta', meta=json.dumps(meta, default=str)[:3000])
    except Exception:
        pass

    reader = StateReader(tcp0)
    try:
        have_state = reader.calibrate(meta)
    except Exception as e:
        log(ev='calibrate_error', err=traceback.format_exc()[-800:]); have_state = False

    pred = [None] * 4
    try:
        images = reply_images(obs)
        if not images:
            images = file_images(meta)
        log(ev='images', n=len(images), mimes=[m for m, _ in images])
        pred, info = perceive(images, lib)
        log(ev='perception', pred=pred, info=info)
    except Exception:
        log(ev='perception_error', err=traceback.format_exc()[-1500:])

    demo, full = choose_demo(lib, pred)
    lab = demo['label']
    d_milk = [full[0] - lab[0], full[1] - lab[1]] if pred[0] is not None and pred[1] is not None else [0.0, 0.0]
    d_pan = [full[2] - lab[2], full[3] - lab[3]] if pred[2] is not None and pred[3] is not None else [0.0, 0.0]
    d_milk = clampv(d_milk, MAX_SHIFT); d_pan = clampv(d_pan, MAX_SHIFT)
    log(ev='plan', demo=demo['name'], label=lab, target=full, d_milk=d_milk, d_pan=d_pan, n=demo['n'])
    shift = build_shift(demo, d_pan, d_milk)

    acts = demo['actions']; traj = demo['tcp']; n = demo['n']
    S['acts'] = acts; S['n'] = n
    feedback = False
    t = 0; chunk = 1; call_times = []
    complete = False; ended = False
    pos = reader.read(meta) if have_state else None
    while t < n:
        # timing guard: choose chunk size so the remaining steps fit the wall limit
        elapsed = time.time() - _T0
        if len(call_times) >= 10:
            avg = sum(call_times[-30:]) / len(call_times[-30:])
            remain = WALL_LIMIT - WALL_MARGIN - elapsed
            for c in (1, 2, 4, 8, 16, 32, 64):
                if (n - t) / c * avg < remain:
                    break
            if c != chunk:
                log(ev='chunk_change', chunk=c, avg_call=avg, remain=remain)
            chunk = c
        rows = []
        k = K_POS * min(1.0, 2.0 / chunk)
        corr = [0.0, 0.0, 0.0]
        if feedback and pos is not None:
            des = [traj[t][0] + shift[t][0], traj[t][1] + shift[t][1], traj[t][2]]
            corr = [max(-MAX_CORR, min(MAX_CORR, k * (des[i] - pos[i]))) for i in range(3)]
        for j in range(t, min(n, t + chunk)):
            a = list(acts[j])
            for i in range(3):
                a[i] = a[i] + corr[i]
            a = [max(-1.0, min(1.0, float(x))) for x in a]
            rows.append([round(x, 5) for x in a])
        tc = time.time()
        try:
            rep = ctx.call('arena_step', actions=rows)
        except Exception as e:
            log(ev='step_error', t=t, err=str(e)[:500])
            ended = True
            break
        call_times.append(time.time() - tc)
        t += len(rows)
        S['t'] = t
        m = reply_json(rep)
        if t <= 1:
            log(ev='step_meta', meta=json.dumps(m, default=str)[:3000])
        pos = reader.read(m) if have_state else None
        if pos is None and t <= 3:
            # step replies may name the state differently: re-locate it near the demo pose
            r2 = StateReader(traj[t])
            if r2.calibrate(m) and r2.offset == [0.0, 0.0, 0.0]:
                reader = r2; have_state = True
                pos = reader.read(m)
        complete = find_flag(m, ('task_complete',))
        ended = find_flag(m, ('episode_ended',))
        if t == CHECK_STEP or (not feedback and have_state and t > CHECK_STEP and t < CHECK_STEP + 40 and pos is not None):
            if pos is not None:
                err = math.dist(pos, traj[t])
                feedback = err < 0.015
                log(ev='frame_check', t=t, pos=pos, demo=traj[t], err=err, feedback=feedback)
        if t % 25 == 0 or complete or ended:
            e = None
            if pos is not None and t < len(traj):
                e = [round(traj[t][i] + (shift[t][i] if i < 2 else 0) - pos[i], 4) for i in range(3)]
            log(ev='progress', t=t, pos=pos, err=e, corr=corr, chunk=chunk, complete=complete, ended=ended,
                avg_call=round(sum(call_times[-25:]) / max(1, len(call_times[-25:])), 3))
        if complete or ended:
            break
    # demo finished without a completion flag: hold still a little while
    if not complete and not ended:
        last_g = acts[-1][6] if acts else 1.0
        for _ in range(8):
            try:
                rep = ctx.call('arena_step', actions=[[0, 0, 0, 0, 0, 0, last_g]] * 5)
            except Exception as e:
                log(ev='hold_error', err=str(e)[:300]); break
            m = reply_json(rep)
            complete = find_flag(m, ('task_complete',))
            ended = find_flag(m, ('episode_ended',))
            if complete or ended:
                break
    log(ev='end', t=t, complete=complete, ended=ended)
    S['done'] = True


def _fallback(ctx, S):
    """Open-loop replay of whatever remains (no reply parsing)."""
    if 'acts' not in S:
        lib = json.load(open(os.path.join(HERE, 'library.json')))
        d = min((d for d in lib['demos'] if d['name'] not in lib.get('exclude', [])),
                key=lambda d: sum((d['label'][i] - lib['label_mean'][i]) ** 2 for i in range(4)))
        S['acts'] = d['actions']; S['n'] = d['n']; S['t'] = 0
        log(ev='fallback_demo', demo=d['name'])
    acts = S['acts']; t = S.get('t', 0); n = S['n']
    log(ev='fallback_replay', t=t, n=n)
    while t < n:
        rows = [[max(-1.0, min(1.0, float(x))) for x in a] for a in acts[t:t + 20]]
        try:
            rep = ctx.call('arena_step', actions=rows)
        except Exception as e:
            log(ev='fallback_step_error', t=t, err=str(e)[:300]); return
        t += len(rows)
        try:
            m = reply_json(rep)
            if find_flag(m, ('task_complete',)) or find_flag(m, ('episode_ended',)):
                log(ev='fallback_end', t=t); return
        except Exception:
            pass
    log(ev='fallback_done', t=t)


def main(ctx):
    S = {'t': 0}
    try:
        _run(ctx, S)
    except Exception:
        log(ev='run_error', err=traceback.format_exc()[-1500:], t=S.get('t'))
        if not S.get('done'):
            try:
                _fallback(ctx, S)
            except Exception:
                log(ev='fallback_error', err=traceback.format_exc()[-1500:])
