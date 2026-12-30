"""T08 ChocolateFrypanPourSauceTwice controller.

Closed-loop re-implementation of the expert phase machine (see policy.py):
pick the chocolate box -> drop it in the frypan -> pick the sauce bottle ->
tilt it over the pan twice (then extra pour as fallback).

Perception: the frypan centre from template matching on the first agentview RGB
frame (fallback: demonstration mean). State: 8-D proprioception parsed
defensively from each tool reply.
"""
import base64
import io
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

from policy import Policy, PAN_DEFAULT  # noqa: E402

DEMO_START = np.array([-0.05846, 0.0, 0.67128, 3.14034, 0.00077, -0.08922, 0.03873, -0.03873])
OUT_DIR = '/workspace/output'
MAX_STEPS_HARD = 1400          # never run more native steps than this
WALL_BUDGET = 4200.0           # seconds; episode wall limit is 4500 incl. startup

_T0 = time.time()
_LOGF = None


def log(*args):
    global _LOGF
    msg = ' '.join(str(a) for a in args)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if _LOGF is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            _LOGF = open(os.path.join(OUT_DIR, 'controller_log.txt'), 'a')
        _LOGF.write('%.1f %s\n' % (time.time() - _T0, msg))
        _LOGF.flush()
    except Exception:
        pass


# ----------------------------------------------------------------------------- reply parsing

def reply_json(reply):
    """All JSON objects found in the text blocks of an MCP reply (and structuredContent)."""
    out = []
    if not isinstance(reply, dict):
        return out
    sc = reply.get('structuredContent')
    if isinstance(sc, dict):
        out.append(sc)
    for b in reply.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'text':
            try:
                j = json.loads(b.get('text', ''))
                if isinstance(j, (dict, list)):
                    out.append(j)
            except Exception:
                pass
    return out


def reply_images(reply):
    imgs = []
    if not isinstance(reply, dict):
        return imgs
    for b in reply.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'image' and b.get('data'):
            imgs.append(b)
    return imgs


def _is_num_list(v, n=None):
    if not isinstance(v, (list, tuple)):
        return False
    if n is not None and len(v) != n:
        return False
    return len(v) > 0 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)


STATE_KEYS = ('state', 'proprio', 'proprioception', 'proprioceptive_state', 'robot_state', 'observation_state',
              'proprioceptive', 'qpos_state', 'robot0_state')


def _from_named_dict(dct):
    """dict with position / axis-angle / finger entries."""
    pos = rot = fing = None
    for k, v in dct.items():
        kl = str(k).lower()
        if _is_num_list(v, 3) and pos is None and ('pos' in kl or 'xyz' in kl or 'translation' in kl) and 'finger' not in kl and 'grip' not in kl:
            pos = v
        elif _is_num_list(v, 3) and rot is None and ('axis' in kl or 'rot' in kl or 'ori' in kl or 'aa' == kl):
            rot = v
        elif _is_num_list(v, 2) and fing is None and ('finger' in kl or 'grip' in kl):
            fing = v
    if pos is not None and rot is None:
        for k, v in dct.items():
            if _is_num_list(v, 4) and 'quat' in str(k).lower():
                try:
                    from scipy.spatial.transform import Rotation as _R
                    rot = list(_R.from_quat(v).as_rotvec())   # assumes xyzw
                except Exception:
                    rot = None
                break
    if pos is not None and rot is not None:
        return np.array(list(pos) + list(rot) + list(fing if fing is not None else [0.0, 0.0]), float)
    return None


def _search_state(obj, depth=0, under_state=False):
    if depth > 8:
        return None
    if isinstance(obj, dict):
        # direct state keys first
        for k, v in obj.items():
            kl = str(k).lower()
            if any(s == kl or kl.endswith(s) or kl.startswith(s) for s in STATE_KEYS):
                if _is_num_list(v, 8):
                    return np.array(v, float)
                if isinstance(v, dict):
                    for kk in ('values', 'value', 'data', 'vector', 'state'):
                        if _is_num_list(v.get(kk), 8):
                            return np.array(v[kk], float)
                    r = _from_named_dict(v)
                    if r is not None:
                        return r
        r = _from_named_dict(obj)
        if r is not None:
            return r
        for k, v in obj.items():
            if str(k).lower() in ('images', 'image', 'depth', 'calibration', 'camera', 'cameras', 'actions', 'action'):
                continue
            r = _search_state(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj[:50]:
            r = _search_state(v, depth + 1)
            if r is not None:
                return r
    return None


def _any_list8(obj, depth=0):
    if depth > 8:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if 'action' in kl or 'calib' in kl or 'intrinsic' in kl or 'extrinsic' in kl:
                continue
            if _is_num_list(v, 8):
                return np.array(v, float)
            r = _any_list8(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj[:50]:
            r = _any_list8(v, depth + 1)
            if r is not None:
                return r
    return None


def plausible(s):
    if s is None or len(s) < 6 or not np.all(np.isfinite(s)):
        return False
    p, r = s[:3], s[3:6]
    return (np.all(np.abs(p) < 2.5) and np.linalg.norm(r) < math.pi + 0.05)


def parse_state(reply):
    for j in reply_json(reply):
        s = _search_state(j)
        if plausible(s):
            return s
    for j in reply_json(reply):
        s = _any_list8(j)
        if plausible(s):
            return s
    return None


def _find_flag(obj, names, depth=0):
    if depth > 6:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in names and isinstance(v, bool):
                return v
        for v in obj.values():
            r = _find_flag(v, names, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj[:50]:
            r = _find_flag(v, names, depth + 1)
            if r is not None:
                return r
    return None


def episode_ended(reply):
    for j in reply_json(reply):
        for names in (('episode_ended',), ('task_complete',)):
            v = _find_flag(j, names)
            if v:
                return True
    return False


def find_key(obj, name, depth=0):
    if depth > 6:
        return None
    if isinstance(obj, dict):
        if name in obj:
            return obj[name]
        for v in obj.values():
            r = find_key(v, name, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj[:50]:
            r = find_key(v, name, depth + 1)
            if r is not None:
                return r
    return None


def decode_image(block):
    from PIL import Image
    raw = base64.b64decode(block['data'])
    im = Image.open(io.BytesIO(raw))
    return np.array(im.convert('RGB'))


# ----------------------------------------------------------------------------- perception

def locate_pan(reply):
    """Returns pan xy from the agentview image in an observation reply."""
    try:
        import perceive
    except Exception as e:
        log('perceive import failed', repr(e))
        return PAN_DEFAULT.copy(), 'import_fail'
    best = (-2.0, None, '')
    for bi, b in enumerate(reply_images(reply)):
        try:
            img = decode_image(b)
        except Exception as e:
            log('image decode failed', bi, repr(e))
            continue
        if img.shape[0] != 256 or img.shape[1] != 256:
            try:
                from PIL import Image
                img = np.array(Image.fromarray(img).resize((256, 256)))
            except Exception:
                continue
        for tag, im in (('id', img), ('flipud', img[::-1]), ('fliplr', img[:, ::-1]), ('rot180', img[::-1, ::-1])):
            s = perceive.agentview_similarity(im)
            if s > best[0]:
                best = (s, im, 'block%d_%s' % (bi, tag))
    if best[0] < 0.5:
        # images may be published as files instead of inline blocks
        paths = []
        def walk(o, d=0):
            if d > 8: return
            if isinstance(o, dict):
                for v in o.values(): walk(v, d + 1)
            elif isinstance(o, list):
                for v in o[:200]: walk(v, d + 1)
            elif isinstance(o, str) and o.lower().endswith(('.png', '.jpg', '.jpeg')) and 'agentview' in o.lower() and 'depth' not in o.lower():
                paths.append(o)
        for j in reply_json(reply):
            walk(j)
        for pth in paths[:4]:
            for cand in (pth, os.path.join('/workspace', pth)):
                try:
                    from PIL import Image
                    img = np.array(Image.open(cand).convert('RGB').resize((256, 256)))
                    s_ = perceive.agentview_similarity(img)
                    if s_ > best[0]:
                        best = (s_, img, 'file:' + cand)
                    break
                except Exception:
                    continue
    sim, img, tag = best
    log('agentview pick', tag, 'similarity %.3f' % sim)
    if img is None or sim < 0.5:
        return PAN_DEFAULT.copy(), 'no_agentview'
    try:
        from PIL import Image
        Image.fromarray(img).save(os.path.join(OUT_DIR, 'agentview_start.png'))
    except Exception:
        pass
    xy, score, dflt = perceive.pan_from_rgb(img)
    log('pan template score %.3f xy %s default=%s' % (score, np.round(xy, 4).tolist(), dflt))
    return xy, ('default' if dflt else 'template')


# ----------------------------------------------------------------------------- main loop

def main(ctx):
    os.makedirs(OUT_DIR, exist_ok=True)
    log('controller start')
    try:
        st = ctx.call('arena_status')
        for j in reply_json(st):
            log('arena_status', json.dumps(j)[:3000])
    except Exception as e:
        log('arena_status failed', repr(e))

    obs = None
    for attempt in range(3):
        try:
            obs = ctx.call('arena_observe')
            break
        except Exception as e:
            log('observe failed', attempt, repr(e)); time.sleep(1.0)
    if obs is None:
        log('no observation; abort'); return
    try:
        for j in reply_json(obs):
            jj = json.dumps(j)
            log('observe json (truncated)', jj[:4000])
        log('observe blocks', [b.get('type') for b in obs.get('content', [])])
    except Exception:
        pass

    state = parse_state(obs)
    log('initial state', None if state is None else np.round(state, 5).tolist())
    if state is None:
        log('could not parse state from observation; abort'); return

    # frame check against the (identical) demonstration start pose
    offset = np.zeros(3)
    dpos = state[:3] - DEMO_START[:3]
    if np.linalg.norm(dpos) > 0.05:
        log('WARNING start pos differs from demo start by', np.round(dpos, 4).tolist())
        if np.linalg.norm(dpos) > 0.15:
            offset = dpos   # assume a translated frame; express targets in it
            log('applying frame offset', np.round(offset, 4).tolist())

    try:
        pan_xy, src = locate_pan(obs)
    except Exception as e:
        log('locate_pan error', repr(e), traceback.format_exc()[-800:])
        pan_xy, src = PAN_DEFAULT.copy(), 'error'
    log('pan xy', np.round(pan_xy, 4).tolist(), src)

    gap0 = abs(state[6] - state[7]) if len(state) >= 8 else 0.0
    grasp_check = 0.06 < gap0 < 0.1     # demo start gap is 0.0775
    log('initial finger gap %.4f grasp_check=%s' % (gap0, grasp_check))
    pol = Policy(pan_xy, grasp_check=grasp_check)
    steps = 0
    last_phase = None
    fails = 0
    t_loop = time.time()
    while steps < MAX_STEPS_HARD:
        if time.time() - _T0 > WALL_BUDGET:
            log('wall budget reached; stop'); break
        pos = state[:3] - offset
        a = pol.act(pos, state[3:6], state[6:8] if len(state) >= 8 else None)
        if pol.phase.name != last_phase:
            log('step %d phase %s pos %s rot %s fing %s' % (steps, pol.phase.name, np.round(pos, 4).tolist(),
                np.round(state[3:6], 3).tolist(), np.round(state[6:8], 4).tolist() if len(state) >= 8 else None))
            last_phase = pol.phase.name
        row = [float(np.clip(x, -1.0, 1.0)) for x in a]
        try:
            rep = ctx.call('arena_step', actions=[row])
            fails = 0
        except Exception as e:
            msg = repr(e)
            log('arena_step error', msg[:500])
            ml = msg.lower()
            if 'ended' in ml or 'no interactive' in ml or ('episode' in ml and 'over' in ml):
                break
            fails += 1
            if fails >= 3:
                break
            time.sleep(0.5)
            try:
                o = ctx.call('arena_observe')
                s2 = parse_state(o)
                if s2 is not None:
                    state = s2
            except Exception:
                pass
            continue
        steps += 1
        if steps == 1:
            try:
                for j in reply_json(rep):
                    log('first step reply json (truncated)', json.dumps(j)[:3000])
            except Exception:
                pass
        if episode_ended(rep):
            log('episode ended at step', steps, 'phase', pol.phase.name)
            try:
                for j in reply_json(rep):
                    log('final reply', json.dumps(j)[:2000])
            except Exception:
                pass
            break
        s2 = parse_state(rep)
        if s2 is None:
            try:
                o = ctx.call('arena_observe')
                if episode_ended(o):
                    log('episode ended (observe) at step', steps); break
                s2 = parse_state(o)
            except Exception as e:
                log('observe error', repr(e)[:300])
        if s2 is not None:
            state = s2
        if steps % 50 == 0:
            log('step %d phase %s k=%d pos %s  %.2fs/step' % (steps, pol.phase.name, pol.k,
                np.round(state[:3], 4).tolist(), (time.time() - t_loop) / steps))
    log('done steps', steps, 'phase', pol.phase.name, 'phase log', pol.log, 'events', pol.events)
