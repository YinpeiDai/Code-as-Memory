"""MoveCube controller: identify demonstrated method from the conditioning video, then execute it."""
import glob, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from robot import Robot, ResetDetected
from percep import find_objects, tool_heads
from method_id import demo_grasp_stats, classify_grip
from skills import Skills

LOGF = None


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    try:
        os.makedirs('/workspace/output', exist_ok=True)
        with open('/workspace/output/controller_log.txt', 'a') as f:
            f.write(f'{time.time():.1f} {s}\n')
    except Exception:
        pass


def find_manifest(obs_meta):
    fs = obs_meta.get('frame_sequence') or {}
    cands = []
    mp = fs.get('manifest_path')
    if mp:
        cands.append(os.path.join('/workspace', mp))
    cands += sorted(glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames/sequence_000000/manifest.json'),
                    key=os.path.getmtime, reverse=True)
    for c in cands:
        try:
            m = json.load(open(c))
            if any(f.get('phase') == 'demo' for f in m.get('frames', [])):
                return c, m
        except Exception:
            continue
    return None, None


def identify_method(rb):
    path, m = find_manifest(rb.obs.meta)
    log('manifest', path)
    if m is None:
        return None, {}
    st = demo_grasp_stats(m['frames'])
    meth = classify_grip(st)
    info = {k: v for k, v in (st or {}).items() if k != 'states'}
    log('demo grasp stats', info, '->', meth)
    return meth, dict(stats=st, manifest=m, path=path)


def dispatch(meth, sk, res, demo, params, log):
    if meth == 'hook':
        from m_hook import do_hook
        return do_hook(sk, res, log)
    if meth == 'ball':
        from m_ball import do_ball
        return do_ball(sk, res, log, demo, dist_scale=params['dist_scale'])
    if meth == 'cue':
        from m_cue import do_cue
        return do_cue(sk, res, log, demo, speed_scale=params['speed_scale'])
    if meth == 'scoop':
        from m_scoop import do_scoop
        return do_scoop(sk, res, log)
    if meth != 'poke':
        log('unknown method; trying poke')
    from m_poke import do_poke
    return do_poke(sk, res, log)


def update_params(meth, out, params, log):
    c0, c1, D = out.get('cube0'), out.get('cube_end'), out.get('D')
    if c0 is None or c1 is None or not D:
        return
    moved = float(np.linalg.norm(np.asarray(c1) - np.asarray(c0)))
    log(f'last attempt: cube moved {moved:.3f} of desired {D:.3f}')
    if moved < 0.02:
        return
    if meth == 'ball':
        params['dist_scale'] *= float(np.clip(D / moved, 0.6, 1.6))
    elif meth == 'cue':
        params['speed_scale'] *= float(np.clip((D / moved) ** 0.75, 0.7, 1.5))


def run(ctx, force_method=None):
    rb = Robot(ctx, log=log)
    rb.observe()
    sk = Skills(rb, log=log)
    meth, demo = identify_method(rb)
    if force_method:
        meth = force_method
    log('METHOD', meth)
    res = tool_heads(find_objects(rb.obs))
    log('scene: cube', res.get('cube', {}).get('xy'), 'target', res.get('target', {}).get('xy'),
        'ball', res.get('ball', {}).get('xy'), 'tools', [(t['kind'], np.round(t['handle_xy'], 3).tolist()) for t in res['tools']])
    if 'cube' not in res or 'target' not in res:
        log('missing cube/target'); return rb, sk
    params = dict(dist_scale=1.0, speed_scale=1.0)
    for attempt in range(3):
        log(f'=== ATTEMPT {attempt} method {meth} params {params} step {rb.obs.step_id} remaining {rb.obs.remaining}')
        out = {}
        try:
            out = dispatch(meth, sk, res, demo, params, log) or {}
            if not isinstance(out, dict):
                out = {}
        except ResetDetected:
            out = {'reset': True}
        except Exception:
            log('METHOD EXCEPTION', traceback.format_exc())
        if rb.ended:
            break
        reset = bool(out.get('reset'))
        if not reset:
            # a failed attempt is followed by an automatic scene reset; wait for it
            try:
                rem0 = rb.obs.remaining or 0
                n_wait = int(np.clip(rem0 - 520, 160, 700))
                log(f'waiting up to {n_wait} steps for an automatic reset')
                for k in range(n_wait // 20):
                    if rb.ended or (rb.obs.remaining or 0) < 60:
                        break
                    rb.hold(20)
            except ResetDetected:
                reset = True
            except Exception:
                log('WAIT EXCEPTION', traceback.format_exc())
        if rb.ended:
            break
        if not reset:
            log('no reset observed after attempt; stopping')
            break
        update_params(meth, out, params, log)
        if (rb.obs.remaining or 0) < 350:
            log('too few steps for another attempt'); break
        try:
            rb.hold(5)
        except ResetDetected:
            pass
        rb.observe(); sk.yaw = sk.current_yaw()
        res = tool_heads(find_objects(rb.obs))
        log('scene after reset: cube', res.get('cube', {}).get('xy'), 'target', res.get('target', {}).get('xy'))
        if 'cube' not in res or 'target' not in res:
            break
    log('finished; steps used', rb.steps, 'ended', rb.ended)
    return rb, sk


def main(ctx):
    try:
        run(ctx)
    except Exception:
        log('EXCEPTION', traceback.format_exc())
