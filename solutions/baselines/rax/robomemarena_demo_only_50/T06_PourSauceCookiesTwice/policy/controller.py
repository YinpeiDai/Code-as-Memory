"""T06_PourSauceCookiesTwice controller.

Pick the sauce bottle (located in the fixed agentview camera), carry it above the cookies,
tilt to pour, untilt, pour again (the demonstrated policy, reverse-engineered from 50 demos).
Every robot reply is parsed defensively; the loop never raises out of main().
"""
import base64
import io
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import perception as P  # noqa: E402
from policy import Policy  # noqa: E402

OUT_DIR = '/workspace/output'
LOG_PATH = os.path.join(OUT_DIR, 'pour_log.jsonl')
MAX_CALLS = 900
WALL_BUDGET_S = 4000.0

with open(os.path.join(HERE, 'params.json')) as _f:
    PRM = json.load(_f)

BOTTLE_OFFSET_DEPTH = np.array([-0.0161, -0.0191])   # descent target - depth centroid (demos)
GRASP_MIN_GAP = 0.03   # |f1|+|f2|: open 0.08, on the bottle 0.062 (demos), empty ~0
DRAINER_FALLBACK = np.array([-0.127, 0.548, 0.70])    # blind fallback only (demos never needed it)


# ----------------------------------------------------------------------------- logging
def _log(kind, **kw):
    rec = {'t': round(time.time(), 3), 'kind': kind}
    rec.update(kw)
    try:
        line = json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    except Exception:
        line = json.dumps({'kind': kind, 'repr': repr(kw)[:2000]})
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(LOG_PATH, 'a') as f:
            f.write(line[:20000] + '\n')
    except Exception:
        pass
    try:
        print(line[:2000], flush=True)
    except Exception:
        pass


# ----------------------------------------------------------------------------- reply parsing
def _content(result):
    if isinstance(result, dict):
        c = result.get('content')
        if isinstance(c, list):
            return c
    if isinstance(result, list):
        return result
    return []


def _meta(result):
    """Merge every JSON text block (and structuredContent) into one dict."""
    meta = {}
    if isinstance(result, dict) and isinstance(result.get('structuredContent'), dict):
        meta.update(result['structuredContent'])
    for b in _content(result):
        if isinstance(b, dict) and b.get('type') == 'text':
            txt = b.get('text', '')
            try:
                d = json.loads(txt)
            except Exception:
                continue
            if isinstance(d, dict):
                for k, v in d.items():
                    meta.setdefault(k, v)
    return meta


def _walk(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path + (str(k),), v
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list) and obj and not all(isinstance(x, (int, float)) for x in obj):
        for i, v in enumerate(obj):
            yield path + (str(i),), v
            yield from _walk(v, path + (str(i),))


def _numlist(v, n=None):
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def _plausible_state(s):
    if s is None or len(s) < 6:
        return False
    p = np.array(s[:3])
    r = np.linalg.norm(np.array(s[3:6]))
    return bool(np.all(np.abs(p) < 2.0) and r < 3.5)


def find_state(meta):
    """Return (pos3, rotvec3, fingers2-or-None) or None."""
    best = None
    # 1. explicit 8-vectors under state-like keys
    for path, v in _walk(meta):
        key = path[-1].lower()
        s = _numlist(v, 8)
        if s and any(w in key for w in ('state', 'proprio')) and _plausible_state(s):
            if 'layout' in key:
                continue
            return np.array(s[:3]), np.array(s[3:6]), np.array(s[6:8])
    # 1b. dict of 8 scalars under a state-like key
    for path, v in _walk(meta):
        key = path[-1].lower()
        if isinstance(v, dict) and any(w in key for w in ('state', 'proprio')):
            vals = list(v.values())
            if len(vals) == 8 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
                s = [float(x) for x in vals]
                if _plausible_state(s):
                    return np.array(s[:3]), np.array(s[3:6]), np.array(s[6:8])
    # 2. named pieces
    for path, v in _walk(meta):
        if isinstance(v, dict):
            pos = rot = fing = None
            for k, x in v.items():
                kl = str(k).lower()
                l3 = _numlist(x, 3)
                if l3 and pos is None and ('pos' in kl) and 'quat' not in kl and 'joint' not in kl:
                    pos = l3
                elif l3 and rot is None and any(w in kl for w in ('axis', 'rot', 'ori', 'aa')):
                    rot = l3
                l2 = _numlist(x, 2)
                if l2 and ('grip' in kl or 'finger' in kl):
                    fing = l2
            if pos is not None and rot is not None and _plausible_state(pos + rot):
                return np.array(pos), np.array(rot), (np.array(fing) if fing else None)
    # 3. any 8-vector that looks like a pose
    for path, v in _walk(meta):
        s = _numlist(v, 8)
        key = '/'.join(path).lower()
        if s and _plausible_state(s) and 'action' not in key and 'layout' not in key:
            r = np.linalg.norm(np.array(s[3:6]))
            if 1.5 < r < 3.5:
                best = (np.array(s[:3]), np.array(s[3:6]), np.array(s[6:8]))
                break
    if best is None:
        for path, v in _walk(meta):
            key = path[-1].lower()
            s = _numlist(v)
            if s and len(s) in (6, 7) and any(w in key for w in ('tcp', 'eef', 'ee_pose', 'state')) and _plausible_state(s):
                best = (np.array(s[:3]), np.array(s[3:6]), None)
                break
    return best


ENDED_KEYS = ('episode_ended', 'task_complete', 'task_completed')


def find_flags(meta):
    """(ended, task_complete). Only the documented flags; generic 'success'/'done' are ignored
    because a tool reply may use them for the call itself."""
    ended = False
    success = False
    for path, v in _walk(meta):
        key = path[-1].lower()
        if v is True and key in ENDED_KEYS:
            if key != 'episode_ended':
                success = True
            ended = True
    return ended, success


def find_step_id(meta):
    for key in ('step_id', 'observation_step_id', 'obs_step_id'):
        if isinstance(meta.get(key), int):
            return meta[key]
    for path, v in _walk(meta):
        if isinstance(v, int) and not isinstance(v, bool) and 'step_id' in path[-1].lower():
            return v
    for path, v in _walk(meta):
        if isinstance(v, int) and not isinstance(v, bool) and path[-1].lower() in ('step', 'steps', 'step_index'):
            return v
    return None


def find_remaining(meta):
    for path, v in _walk(meta):
        key = path[-1].lower()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 'remaining' in key and 'step' in '/'.join(path).lower():
            return v
    return None


def _decode_image(data):
    from PIL import Image
    raw = base64.b64decode(data)
    im = Image.open(io.BytesIO(raw))
    return im


def find_images(result):
    """List of (label, HxWx3 uint8) for every RGB image block in the reply."""
    out = []
    last_text = ''
    for b in _content(result):
        if not isinstance(b, dict):
            continue
        if b.get('type') == 'text':
            last_text = b.get('text', '')[:300]
            continue
        data = None
        if b.get('type') == 'image':
            data = b.get('data')
        elif b.get('type') == 'resource' and isinstance(b.get('resource'), dict):
            data = b['resource'].get('blob')
        if not data:
            continue
        try:
            im = _decode_image(data)
            if im.mode not in ('RGB', 'RGBA', 'P', 'L'):
                continue  # depth (16-bit) etc.
            if im.mode == 'L':
                continue
            arr = np.asarray(im.convert('RGB'))
            out.append((last_text, arr))
        except Exception as e:  # noqa: BLE001
            _log('image_decode_error', err=repr(e))
    if not out:
        # fallback: image file paths in the metadata
        try:
            from PIL import Image
            for path, v in _walk(_meta(result)):
                if isinstance(v, str) and v.lower().endswith('.png') and 'depth' not in v.lower():
                    fp = v if os.path.isabs(v) else os.path.join('/workspace', v)
                    if os.path.exists(fp):
                        im = Image.open(fp)
                        if im.mode in ('RGB', 'RGBA', 'P'):
                            out.append(('/'.join(path) + ' ' + v, np.asarray(im.convert('RGB'))))
        except Exception as e:  # noqa: BLE001
            _log('image_path_error', err=repr(e))
    return out


# ----------------------------------------------------------------------------- agentview identification
_REF = None


def _ref():
    global _REF
    if _REF is None:
        from PIL import Image
        _REF = np.asarray(Image.open(os.path.join(HERE, 'ref_agentview.png')).convert('RGB'))
    return _REF


TRANSFORMS = {
    'id': (lambda a: a, lambda u, v, W, H: (u, v)),
    'flipud': (lambda a: a[::-1], lambda u, v, W, H: (u, H - 1 - v)),
    'fliplr': (lambda a: a[:, ::-1], lambda u, v, W, H: (W - 1 - u, v)),
    'rot180': (lambda a: a[::-1, ::-1], lambda u, v, W, H: (W - 1 - u, H - 1 - v)),
}


def pick_agentview(images):
    """Return (img256, transform_name, scale, raw_shape, diff) for the image closest to the reference."""
    from PIL import Image
    ref = _ref()
    best = None
    for label, arr in images:
        H, W = arr.shape[:2]
        if (H, W) != (256, 256):
            a256 = np.asarray(Image.fromarray(arr).resize((256, 256), Image.BILINEAR))
        else:
            a256 = arr
        for name, (fwd, _) in TRANSFORMS.items():
            cand = np.ascontiguousarray(fwd(a256))
            d = P.image_diff(cand, ref)
            bonus = -3.0 if 'agent' in label.lower() else 0.0
            if best is None or d + bonus < best[4]:
                best = (cand, name, (W / 256.0, H / 256.0), (H, W), d + bonus)
    return best


# ----------------------------------------------------------------------------- perception
def _to_raw_pixel(u, v, tname, scale, raw_shape):
    H, W = 256, 256
    _, inv = TRANSFORMS[tname]
    uu, vv = inv(u, v, W, H)
    return float(uu * scale[0] + (scale[0] - 1) / 2.0), float(vv * scale[1] + (scale[1] - 1) / 2.0)


def _parse_points(result, n):
    meta = _meta(result)
    pts = []
    for path, v in _walk(meta):
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v) and len(v) == n:
            for d in v:
                p = None
                for k in ('world', 'position', 'point', 'xyz', 'world_position', 'world_point', 'position_m'):
                    if _numlist(d.get(k), 3):
                        p = _numlist(d.get(k), 3)
                        break
                if p is None and all(isinstance(d.get(k), (int, float)) for k in ('x', 'y', 'z')):
                    p = [float(d['x']), float(d['y']), float(d['z'])]
                if p is None:
                    for k, x in d.items():
                        if _numlist(x, 3) and 'pix' not in k.lower():
                            p = _numlist(x, 3)
                            break
                pts.append(p)
            return pts
    # list of 3-lists
    for path, v in _walk(meta):
        if isinstance(v, list) and len(v) == n and all(_numlist(x, 3) for x in v):
            return [_numlist(x, 3) for x in v]
    return pts


def depth_centroid(ctx, step_id, blob, tname, scale, raw_shape):
    """Bottle centroid from the tool's back-projected depth, re-rayed with the demo calibration."""
    K, E = PRM['K'], PRM['E']
    pix = blob['pixels']
    pts_all = []
    for i in range(0, len(pix), 32):
        chunk = pix[i:i + 32]
        sels = []
        for (u, v) in chunk:
            ru, rv = _to_raw_pixel(u, v, tname, scale, raw_shape)
            sels.append({'camera': 'agentview', 'u': ru, 'v': rv})
        res = ctx.call('arena_pixel_to_position', observation_step_id=step_id, selections=sels,
                       depth_window_radius=0)
        pts = _parse_points(res, len(chunk))
        if i == 0:
            _log('pixel_to_position_sample', reply=_meta(res), parsed=pts[:3])
        for (u, v), p in zip(chunk, pts):
            if p is not None:
                pts_all.append((u, v, np.array(p)))
    if len(pts_all) < 20:
        return None, {'n': len(pts_all)}
    # consistency with the demo calibration
    resid = []
    for u, v, p in pts_all:
        (pu, pv), zc = P.project(K, E, p)
        resid.append((pu - u, pv - v))
    resid = np.array(resid)
    med = np.median(resid, axis=0)
    spread = np.median(np.abs(resid - med), axis=0)
    hybrid = bool(np.all(np.abs(med) < 3.0) and np.all(spread < 0.5))
    world = []
    for u, v, p in pts_all:
        if hybrid:
            _, zc = P.project(K, E, p)
            world.append(P.backproject(K, E, u, v, zc))
        else:
            world.append(p)
    world = np.array(world)
    keep = world[:, 2] > 0.44
    if keep.sum() < 15:
        return None, {'n': int(keep.sum()), 'hybrid': hybrid}
    c = world[keep].mean(axis=0)
    info = {'n': int(keep.sum()), 'hybrid': hybrid, 'resid_med': med.tolist(), 'resid_spread': spread.tolist(),
            'centroid': c.tolist()}
    return c, info


def perceive(ctx, obs_result):
    meta = _meta(obs_result)
    images = find_images(obs_result)
    info = {'n_images': len(images)}
    B_default = np.array(PRM['bottle_default_xy'])
    T2_default = np.array(PRM['cookie_default_xy'])
    if not images:
        _log('perceive_no_images', meta_keys=list(meta.keys()))
        return B_default, T2_default, info
    img, tname, scale, raw_shape, diff = pick_agentview(images)
    info.update({'transform': tname, 'ref_diff': diff, 'raw_shape': raw_shape})
    try:
        from PIL import Image
        Image.fromarray(img).save(os.path.join(OUT_DIR, 'agentview_start.png'))
    except Exception:
        pass
    # --- bottle (RGB regression, validated on 50 demos: ~1 mm std)
    blob = P.bottle_blob(img)
    B = None
    if blob is not None:
        info['bottle_blob'] = {k: blob[k] for k in ('n', 'u', 'v', 'ncomp', 'second', 'ok')}
        W = np.array(PRM['bottle_W'])
        B_rgb = np.array([blob['u'], blob['v'], 1.0]) @ W
        lo = np.array(PRM['bottle_range'][0]) - 0.06
        hi = np.array(PRM['bottle_range'][1]) + 0.06
        if blob['ok'] and np.all(B_rgb > lo) and np.all(B_rgb < hi):
            B = B_rgb
            info['B_rgb'] = B_rgb.tolist()
            # --- depth cross-check
            step_id = find_step_id(meta)
            info['step_id'] = step_id
            if step_id is not None:
                try:
                    c, dinfo = depth_centroid(ctx, step_id, blob, tname, scale, raw_shape)
                    info['depth'] = dinfo
                    if c is not None and 0.46 < c[2] < 0.51:
                        B_d = c[:2] + BOTTLE_OFFSET_DEPTH
                        info['B_depth'] = B_d.tolist()
                        if np.linalg.norm(B_d - B_rgb) < 0.008:
                            B = 0.5 * (B_rgb + B_d)
                except Exception as e:  # noqa: BLE001
                    info['depth_error'] = repr(e)[:500]
    if B is None:
        B = B_default
        info['bottle_fallback'] = True
    # --- cookies (fixed-ish; ray/plane through the blob centroid)
    T2 = T2_default
    cb = P.cookie_blob(img)
    if cb is not None and cb['ok']:
        cp = P.ray_plane(PRM['K'], PRM['E'], cb['u'], cb['v'], PRM['cookie_plane_z'])
        cand = cp[:2] + np.array(PRM['cookie_offset'])
        info['cookie_blob'] = {k: cb[k] for k in ('n', 'u', 'v', 'ok')}
        if np.linalg.norm(cand - T2_default) < 0.04:
            T2 = cand
    info['B'] = np.asarray(B).tolist()
    info['T2'] = np.asarray(T2).tolist()
    return np.asarray(B, float), np.asarray(T2, float), info


# ----------------------------------------------------------------------------- main loop
def main(ctx):
    t0 = time.time()
    _log('start')
    try:
        st = ctx.call('arena_status')
        _log('arena_status', meta=_meta(st))
    except Exception as e:  # noqa: BLE001
        _log('arena_status_error', err=repr(e)[:500])
    obs = None
    for attempt in range(3):
        try:
            obs = ctx.call('arena_observe')
            break
        except Exception as e:  # noqa: BLE001
            _log('observe_error', err=repr(e)[:500])
            time.sleep(1.0)
    if obs is None:
        return
    meta = _meta(obs)
    _log('observe0', meta=meta)
    state = find_state(meta)
    _log('state0', state=None if state is None else [x.tolist() if x is not None else None for x in state])
    try:
        B, T2, info = perceive(ctx, obs)
    except Exception as e:  # noqa: BLE001
        _log('perceive_error', err=traceback.format_exc()[-1500:])
        B, T2, info = np.array(PRM['bottle_default_xy']), np.array(PRM['cookie_default_xy']), {}
    _log('perception', info=info)

    pol = Policy(B, T2, move_z=PRM['move_z'], drainer_xyz=DRAINER_FALLBACK,
                 log=lambda m: _log('policy', msg=m))
    gap0 = None
    if state is not None and state[2] is not None and len(state[2]) == 2:
        gap0 = abs(float(state[2][0])) + abs(float(state[2][1]))
    calls = 0
    retries = 0
    errors = 0
    no_state = 0
    while calls < MAX_CALLS and time.time() - t0 < WALL_BUDGET_S:
        if state is None:
            try:
                obs = ctx.call('arena_observe')
                meta = _meta(obs)
                state = find_state(meta)
                ended, _ = find_flags(meta)
                if ended:
                    _log('ended_on_observe', meta=meta)
                    return
            except Exception as e:  # noqa: BLE001
                _log('observe_error', err=repr(e)[:500])
            if state is None:
                no_state += 1
                if no_state > 5:
                    _log('no_state_abort', meta=meta)
                    return
                continue
        p, rv, fing = state
        a = pol.step(p, rv, fing)
        if (pol.phase == 'LIFT' and pol.k == 1 and fing is not None and len(fing) == 2
                and retries < 2):
            gap = abs(float(fing[0])) + abs(float(fing[1]))
            _log('grasp_check', gap=gap, p=p.tolist())
            if gap0 is not None and 0.06 < gap0 < 0.1 and gap < GRASP_MIN_GAP:
                retries += 1
                pol.restart_grasp(pol.B)
                a = pol.step(p, rv, fing)
        if pol.phase == 'PERCEIVE':
            B_new = None
            try:
                obs = ctx.call('arena_observe')
                B_new, _, info2 = perceive(ctx, obs)
                _log('reperception', info=info2)
                if info2.get('bottle_fallback'):
                    B_new = None
            except Exception:  # noqa: BLE001
                _log('reperceive_error', err=traceback.format_exc()[-800:])
            pol.set_bottle(B_new)
            a = pol.step(p, rv, fing)
        if pol.done:
            _log('policy_done')
            return
        row = [float(np.clip(x, -1.0, 1.0)) for x in a]
        try:
            res = ctx.call('arena_step', actions=[row])
            errors = 0
        except Exception as e:  # noqa: BLE001
            errors += 1
            msg = repr(e)[:800]
            _log('step_error', err=msg, phase=pol.phase)
            if 'ended' in msg.lower() or 'finished' in msg.lower() or 'no active' in msg.lower() or errors >= 5:
                return
            state = None
            time.sleep(0.5)
            continue
        calls += 1
        meta = _meta(res)
        if calls <= 2:
            _log('step_reply_sample', meta=meta)
        state = find_state(meta)
        ended, success = find_flags(meta)
        if calls % 10 == 0 or ended:
            _log('tick', calls=calls, phase=pol.phase, k=pol.k, a=row,
                 p=None if state is None else state[0].tolist(),
                 rv=None if state is None else state[1].tolist(), ended=ended, success=success,
                 elapsed=round(time.time() - t0, 1))
        if ended:
            _log('episode_ended', success=success, calls=calls, phase=pol.phase, meta=meta)
            return
        rem = find_remaining(meta)
        if rem is not None and rem <= 0:
            _log('budget_exhausted', meta=meta)
            return
    _log('loop_exit', calls=calls, elapsed=time.time() - t0)
