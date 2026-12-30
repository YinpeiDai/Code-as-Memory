"""T20 CookiesChocolateMicrowave controller.

Frame-0 perception (microwave from agentview, cookie/chocolate from wrist view) gives six
layout features F.  The expert demonstrations are time-aligned and linear in F, so the
action at step t is A[t] = Wa[0,t] + sum_k Wa[k+1,t] * (F_k - F_mean_k).  Actions are sent
feed-forward with a weak, dead-banded position feedback toward the regressed tcp path.
"""
import base64
import io
import json
import math
import os
import time

import numpy as np

import percept

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = '/workspace/output'
T_START = time.time()
WALL_BUDGET = 3600.0          # seconds we allow ourselves (episode limit 4500 incl. startup)
KP = 0.3                      # position feedback gain (action units per 0.05 m of error)
FB_CLIP = 0.1
FB_DEADBAND = 0.0015
_LOG = None


def log(*args):
    global _LOG
    msg = '[%7.1fs] ' % (time.time() - T_START) + ' '.join(str(a) for a in args)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if _LOG is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            _LOG = open(os.path.join(OUT_DIR, 'controller_log.txt'), 'a')
        _LOG.write(msg + '\n')
        _LOG.flush()
    except Exception:
        pass


# ---------------------------------------------------------------- reply parsing
def reply_json(reply):
    out = {}
    try:
        for b in reply.get('content', []):
            if b.get('type') == 'text':
                try:
                    out = json.loads(b.get('text', ''))
                    break
                except Exception:
                    continue
    except Exception:
        pass
    if not out and isinstance(reply, dict) and isinstance(reply.get('structuredContent'), dict):
        out = reply['structuredContent']
    return out if isinstance(out, (dict, list)) else {}


def _decode_png(data):
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def reply_rgb_images(reply, js):
    """All 256x256 3-channel uint8 images in the reply (image blocks or referenced files)."""
    imgs = []
    try:
        for b in reply.get('content', []):
            try:
                if b.get('type') == 'image' and b.get('data'):
                    im = _decode_png(base64.b64decode(b['data']))
                    if im.mode in ('RGB', 'RGBA', 'P'):
                        a = np.asarray(im.convert('RGB'))
                        if a.shape[:2] == (256, 256):
                            imgs.append(a)
                elif b.get('type') == 'resource':
                    res = b.get('resource', {})
                    if res.get('blob') and 'png' in str(res.get('mimeType', 'png')):
                        im = _decode_png(base64.b64decode(res['blob']))
                        if im.mode in ('RGB', 'RGBA'):
                            a = np.asarray(im.convert('RGB'))
                            if a.shape[:2] == (256, 256):
                                imgs.append(a)
            except Exception as e:
                log('image block decode failed', repr(e)[:200])
    except Exception:
        pass
    if not imgs:
        # files referenced in the JSON
        for s in _strings(js):
            if s.lower().endswith('.png') and 'depth' not in s.lower():
                for p in (s, os.path.join('/workspace', s)):
                    try:
                        if os.path.isfile(p):
                            im = _decode_png(open(p, 'rb').read())
                            if im.mode in ('RGB', 'RGBA'):
                                a = np.asarray(im.convert('RGB'))
                                if a.shape[:2] == (256, 256):
                                    imgs.append(a)
                            break
                    except Exception:
                        pass
    return imgs


def _strings(o, depth=0):
    if depth > 8:
        return
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _strings(v, depth + 1)
    elif isinstance(o, list) and len(o) < 200:
        for v in o:
            yield from _strings(v, depth + 1)


def _numeric_lists(o, path=(), depth=0):
    if depth > 8:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _numeric_lists(v, path + (k,), depth + 1)
    elif isinstance(o, list):
        if 3 <= len(o) <= 16 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in o):
            yield path, o
        elif len(o) < 64:
            for i, v in enumerate(o):
                yield from _numeric_lists(v, path + (i,), depth + 1)


def _get_path(o, path):
    for k in path:
        o = o[k]
    return o


class StateReader:
    """Locate the end-effector position in the reply JSON by matching the known start pose."""

    def __init__(self, p0):
        self.p0 = np.asarray(p0, float)
        self.path = None

    def calibrate(self, js):
        best = None
        for path, vals in _numeric_lists(js):
            v = np.asarray(vals[:3], float)
            if not np.all(np.isfinite(v)):
                continue
            d = float(np.linalg.norm(v - self.p0))
            names = ' '.join(str(p).lower() for p in path)
            pref = 0 if any(w in names for w in ('state', 'eef', 'tcp', 'proprio', 'pos')) else 1
            if d < 0.002 and (best is None or (pref, d) < (best[0], best[1])):
                best = (pref, d, path)
        if best is not None:
            self.path = best[2]
            log('state path', self.path, 'start error %.4f m' % best[1])
        else:
            log('state path not found; numeric lists:',
                [(p, [round(x, 3) for x in v[:8]]) for p, v in list(_numeric_lists(js))[:20]])
        return self.path is not None

    def read(self, js):
        if self.path is None:
            return None
        try:
            v = np.asarray(_get_path(js, self.path)[:3], float)
            return v if np.all(np.isfinite(v)) else None
        except Exception:
            return None


def episode_over(js):
    hits = []

    def walk(o, depth=0):
        if depth > 6:
            return
        if isinstance(o, dict):
            for k, v in o.items():
                kl = str(k).lower()
                if kl in ('episode_ended', 'task_complete', 'done', 'terminated') and v is True:
                    hits.append(kl)
                walk(v, depth + 1)
        elif isinstance(o, list) and len(o) < 64:
            for v in o:
                walk(v, depth + 1)
    walk(js)
    return hits


# ---------------------------------------------------------------- perception
def _small(img):
    return img.astype(float).reshape(32, 8, 32, 8, 3).mean((1, 3))


def assign_cameras(imgs, model):
    ta = np.asarray(model['tmpl_agentview']); tw = np.asarray(model['tmpl_wrist'])
    best_a = best_w = None
    for i, im in enumerate(imgs):
        s = _small(im)
        da = float(np.abs(s - ta).mean()); dw = float(np.abs(s - tw).mean())
        log('image', i, 'template diff agentview %.1f wrist %.1f' % (da, dw))
        if best_a is None or da < best_a[0]:
            best_a = (da, i)
        if best_w is None or dw < best_w[0]:
            best_w = (dw, i)
    av = imgs[best_a[1]] if best_a and best_a[0] < 35 else None
    wr = imgs[best_w[1]] if best_w and best_w[0] < 35 else None
    if av is not None and wr is not None and best_a[1] == best_w[1]:
        av = wr = None
    return av, wr


def estimate_F(av, wr, model):
    F = np.asarray(model['F_mean'], float).copy()
    src = {'mw': 'mean', 'cookie': 'mean', 'choc': 'mean'}
    feats = {}
    try:
        if av is not None:
            m, _ = percept.microwave_features(av)
            if m is not None:
                feats['mw'] = np.asarray(m[:2], float)
    except Exception as e:
        log('microwave perception error', repr(e))
    try:
        if wr is not None:
            w = percept.wrist_features(wr)
            if w is not None:
                feats['cookie'] = np.asarray(w[0][:2], float)
                feats['choc'] = np.asarray(w[1][:2], float)
    except Exception as e:
        log('wrist perception error', repr(e))
    for k, x in feats.items():
        p = model['perc'][k]
        lo = np.asarray(p['xmin']); hi = np.asarray(p['xmax'])
        span = hi - lo
        if np.any(x < lo - 1.5 * span - 4) or np.any(x > hi + 1.5 * span + 4):
            log('feature', k, 'out of range', x, lo, hi, '-> mean')
            continue
        W = np.asarray(p['W'])
        y = np.r_[1.0, x] @ W
        F[p['ycols']] = y
        src[k] = 'image'
    lo = np.asarray(model['F_min']) - 0.015
    hi = np.asarray(model['F_max']) + 0.015
    F = np.clip(F, lo, hi)
    log('F estimate', np.round(F, 4).tolist(), src)
    return F, src


# ---------------------------------------------------------------- main
def main(ctx):
    try:
        run(ctx)
    except Exception as e:
        import traceback
        log('controller exception', repr(e), traceback.format_exc()[-2000:])
    log('controller done')


def run(ctx):
    model = json.load(open(os.path.join(HERE, 'model.json')))
    L = int(model['L'])
    Wa = np.asarray(model['Wa'], float)   # (7, L, 7)
    Wp = np.asarray(model['Wp'], float)   # (7, L, 3)
    Fm = np.asarray(model['F_mean'], float)

    try:
        st = ctx.call('arena_status')
        log('arena_status', json.dumps(reply_json(st))[:1500])
    except Exception as e:
        log('arena_status failed', repr(e)[:300])

    obs = ctx.call('arena_observe')
    js = reply_json(obs)
    try:
        log('observe json', json.dumps(js)[:3000])
        log('observe blocks', [(b.get('type'), b.get('mimeType'), len(b.get('data', '') or '')) for b in obs.get('content', [])])
    except Exception:
        pass
    imgs = reply_rgb_images(obs, js)
    log('rgb images found', len(imgs))
    av, wr = assign_cameras(imgs, model) if imgs else (None, None)
    try:
        from PIL import Image
        if av is not None:
            Image.fromarray(av).save(os.path.join(OUT_DIR, 'f0_agentview.png'))
        if wr is not None:
            Image.fromarray(wr).save(os.path.join(OUT_DIR, 'f0_wrist.png'))
    except Exception:
        pass
    F, src = estimate_F(av, wr, model)
    dF = np.r_[1.0, F - Fm]
    A = np.tensordot(dF, Wa, axes=(0, 0))          # (L, 7)
    Pref = np.tensordot(dF, Wp, axes=(0, 0))       # (L, 3)
    A[:, :6] = np.clip(A[:, :6], -1, 1)
    A[:, 6] = np.where(A[:, 6] > 0, 1.0, -1.0)

    sr = StateReader(model['p0'])
    feedback = sr.calibrate(js)
    chunk = 1 if feedback else 10
    t = 0
    n_fb = 0
    while t < L:
        if time.time() - T_START > WALL_BUDGET and chunk < 20:
            log('wall budget reached; switching to open-loop chunks')
            feedback = False
            chunk = 20
        rows = []
        p_meas = sr.read(js) if feedback else None
        for k in range(min(chunk, L - t)):
            a = A[t + k].copy()
            if k == 0 and p_meas is not None:
                e = Pref[t] - p_meas
                if np.linalg.norm(e) > FB_DEADBAND:
                    c = np.clip(KP * e / 0.05, -FB_CLIP, FB_CLIP)
                    a[:3] = np.clip(a[:3] + c, -1, 1)
                    n_fb += 1
                if t % 50 == 0:
                    log('t', t, 'tracking error mm', np.round(e * 1000, 2).tolist())
            rows.append([float(x) for x in a])
        try:
            rep = ctx.call('arena_step', actions=rows)
        except Exception as ex:
            log('arena_step failed at t', t, repr(ex)[:500])
            return
        t += len(rows)
        js = reply_json(rep)
        if t <= 1:
            log('step reply json', json.dumps(js)[:2000])
        over = episode_over(js)
        if over:
            log('episode over at t', t, over, json.dumps(js)[:800])
            return
        if feedback:
            p_new = sr.read(js)
            if p_new is None:
                log('no state in step reply; disabling feedback')
                feedback = False
                chunk = 10
            elif t == 1 and np.linalg.norm(p_new - np.asarray(model['p0'])) < 0.001:
                log('state did not change after first step (stale?); disabling feedback')
                feedback = False
                chunk = 10
            elif t < L and np.linalg.norm(Pref[t] - p_new) > 0.02:
                log('tracking error > 2 cm at t', t, np.round((Pref[t] - p_new) * 1000, 1).tolist(),
                    '; disabling feedback')
                feedback = False
                chunk = 10
        if t % 100 < len(rows):
            log('t', t, 'feedback corrections so far', n_fb)

    # trajectory finished without the episode ending: gentle fallback
    log('trajectory finished; fallback sequence')
    last = A[-1].copy()
    seq = []
    for i in range(4):
        r = last.copy(); r[:3] *= (1.0 - 0.25 * i); r[3:6] = 0; seq.append(r)
    seq += [np.array([0, 0, 0, 0, 0, 0, 1.0])] * 6
    seq += [np.array([0, 0, 0, 0, 0, 0, -1.0])] * 15
    for r in seq:
        try:
            rep = ctx.call('arena_step', actions=[[float(x) for x in r]])
        except Exception as ex:
            log('fallback step failed', repr(ex)[:300])
            return
        js = reply_json(rep)
        over = episode_over(js)
        if over:
            log('episode over in fallback', over)
            return
    log('fallback finished; final json', json.dumps(js)[:800])
