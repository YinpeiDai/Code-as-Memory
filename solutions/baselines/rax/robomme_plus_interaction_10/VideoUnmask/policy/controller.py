"""VideoUnmask controller: read the conditioning video, map cubes to containers, pick in order."""
import math, os, re, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np
import robot as rb
import percept as pc
import skills as sk
import video
from robot import log

COLOR_WORDS = [c for c, _ in pc.COLORS] + ['black', 'white', 'gray'] + list(pc.SYNONYMS)
OUT = '/workspace/output'


def norm_color(c):
    c = c.lower()
    return pc.SYNONYMS.get(c, c)


def parse_targets(instr):
    """-> list of (color, all_flag) in order."""
    s = (instr or '').lower()
    pat = re.compile(r'(all (?:the )?containers? hiding (?:the )?(\w+) cubes?)|(hiding (?:the |a )?(\w+) cube)')
    out = []
    for m in pat.finditer(s):
        if m.group(1):
            out.append((norm_color(m.group(2)), True))
        else:
            out.append((norm_color(m.group(4)), False))
    out = [t for t in out if t[0] in COLOR_WORDS or t[0] in [norm_color(c) for c in COLOR_WORDS]]
    if not out:
        words = re.findall(r'[a-z]+', s)
        out = [(norm_color(w), False) for w in words if w in COLOR_WORDS]
    return out


def save_img(obs, name):
    try:
        from PIL import Image
        Image.fromarray(obs.imgs['front_rgb']).save('%s/img_%s_front.png' % (OUT, name))
        Image.fromarray(obs.imgs['wrist_rgb']).save('%s/img_%s_wrist.png' % (OUT, name))
    except Exception:
        pass


def exec_containers(obs):
    """Containers in the current observation: union of wrist and front (wrist preferred)."""
    allc = []
    for cam in ('wrist', 'front'):
        try:
            for c in pc.containers(obs, cam, min_px=50 if cam == 'wrist' else 30):
                if all(np.linalg.norm(c['xy'] - x) > 0.03 for x in allc):
                    allc.append(c['xy'])
        except Exception as e:
            log('exec_containers failed', cam, e)
    if len(allc) == 0:
        try:
            allc = [c['xy'] for c in pc.containers(obs, 'wrist', min_px=50, white_only=False)]
            log('exec_containers: colour-free fallback', len(allc))
        except Exception as e:
            log('fallback failed', e)
    return allc


def obstacle_height(obs):
    """Max height of tall non-robot structures (pillars etc.) in the workspace."""
    zmax = 0.0
    tcp = obs.pos
    for cam in ('front', 'wrist'):
        try:
            P = obs.points(cam)
            z = P[..., 2]
            m = (z > 0.1) & (z < 0.45) & (P[..., 0] > -0.4) & (P[..., 0] < 0.35) & (np.abs(P[..., 1]) < 0.4)
            m &= np.hypot(P[..., 0] - tcp[0], P[..., 1] - tcp[1]) > 0.15
            if m.sum() > 30:
                zmax = max(zmax, float(np.percentile(z[m], 99)))
        except Exception as e:
            log('obstacle_height failed', e)
    return zmax


def revealed_colors(obs, xy):
    out = []
    for cam in ('front', 'wrist'):
        try:
            for color, xyz, n in video.detect_cubes(obs.imgs[cam + '_rgb'], obs.points(cam)):
                if np.linalg.norm(xyz[:2] - xy) < 0.045 and color != 'white':
                    out.append(color)
        except Exception as e:
            log('revealed failed', e)
    return sorted(set(out))


def assign(cubes, conts):
    """Greedy one-to-one matching cube -> container xy (gate 4 cm)."""
    pairs = []
    for i, cu in enumerate(cubes):
        for j, c in enumerate(conts):
            pairs.append((float(np.linalg.norm(cu['xyz'][:2] - c)), i, j))
    pairs.sort()
    ci, cj = {}, set()
    for d, i, j in pairs:
        if d > 0.04 or i in ci or j in cj:
            continue
        ci[i] = j
        cj.add(j)
    for i, cu in enumerate(cubes):
        cu['cont'] = conts[ci[i]] if i in ci else None
    return cubes


def pick(R, xy0, label):
    xy, yaw = np.asarray(xy0, float), 0.0
    for attempt in range(3):
        R.last_top_z, R.last_others = None, []
        xy_r, yaw_r, ok = sk.refine(R, xy, yaw)
        top = None
        if ok:
            xy, yaw = xy_r, yaw_r
            top = R.last_top_z
            others = list(R.last_others) + [c for c in R.known_conts if np.linalg.norm(c - xy) > 0.03]
            yaw = sk.choose_yaw(xy, yaw, others)
        held = sk.grasp_at(R, xy, yaw, top)
        save_img(R.obs, '%s_lift%d' % (label, attempt))
        if held:
            return True, xy, yaw
        log('pick: grasp missed, attempt', attempt)
        R.move_to([xy[0], xy[1], sk.HOVER_Z], yaw=yaw, grip=rb.OPEN)
        R.hold(5, grip=rb.OPEN)
    return False, xy, yaw


CHECK_REVEAL = True
ALT_GATE = 0.065


def probe(R, col, pool, final, label):
    """Lift unassigned containers nearest-first until one reveals colour col."""
    while pool:
        if R.obs.remaining is not None and R.obs.remaining < 160:
            log('probe: step budget low')
            return
        pos = R.obs.pos[:2]
        pool.sort(key=lambda c: np.linalg.norm(c - pos))
        xy = pool.pop(0)
        log('probe', col, 'container', np.round(xy, 3).tolist())
        held, gxy, gyaw = pick(R, xy, label + '_probe')
        seen = sk.reveal_check(R, gxy, gyaw, video.detect_cubes) if held else []
        log('probe revealed', seen)
        if col in seen and final:
            for _ in range(6):
                R.hold(10, grip=rb.CLOSE)
            return
        sk.place_at(R, gxy, gyaw)
        if col in seen:
            return


def run(ctx):
    R = rb.Robot(ctx)
    R.known_conts = []
    o = R.observe()
    instr = o.meta.get('instruction', '')
    targets = parse_targets(instr)
    log('instruction:', instr, '-> targets', targets)
    save_img(o, 'start')
    try:
        oh = obstacle_height(o)
        if oh > sk.HOVER_Z - 0.04:
            sk.TRAVEL_Z = min(0.42, oh + 0.06)
        log('obstacle height', round(oh, 3), 'travel z', sk.TRAVEL_Z)
    except Exception:
        log('obstacle check failed', traceback.format_exc())
    cubes = []
    try:
        cubes = video.analyse(o.meta) or []
    except Exception:
        log('video analyse crashed', traceback.format_exc())
    conts = exec_containers(o)
    R.known_conts = list(conts)
    log('exec containers', len(conts), [np.round(x, 3).tolist() for x in conts])
    assign(cubes, conts)
    for cu in cubes:
        log('cube', cu['color'], np.round(cu['xyz'][:2], 3).tolist(), '-> container',
            None if cu['cont'] is None else np.round(cu['cont'], 3).tolist())
    # build plan
    plan = []
    used = set()
    for col, all_flag in targets:
        cands = [k for k, cu in enumerate(cubes) if cu['color'] == col and k not in used]
        if not cands:
            log('WARNING: no hidden cube of colour', col, '- will probe unassigned containers')
            plan.append([(col, None)])
            continue
        if not all_flag:
            cands = [max(cands, key=lambda k: (cubes[k]['cont'] is not None, cubes[k]['hits']))]
        group = []
        for k in cands:
            used.add(k)
            cu = cubes[k]
            group.append((col, cu['cont'] if cu['cont'] is not None else cu['xyz'][:2]))
        plan.append(group)
    log('plan', [[(c, None if x is None else np.round(x, 3).tolist()) for c, x in g] for g in plan])
    assigned = [cu['cont'] for cu in cubes if cu.get('cont') is not None]
    probe_pool = [c for c in conts if all(np.linalg.norm(c - a) > 0.02 for a in assigned)]
    log('probe pool', [np.round(c, 3).tolist() for c in probe_pool])
    nitems = sum(len(g) for g in plan)
    done = 0
    lifted_ok = []
    for g in plan:
        g = list(g)
        while g:
            pos = R.obs.pos[:2]
            g.sort(key=lambda t: 0 if t[1] is None else np.linalg.norm(t[1] - pos))
            col, xy = g.pop(0)
            done += 1
            final = done == nitems
            if xy is None:
                probe(R, col, probe_pool, final, '%d_%s' % (done, col))
                continue
            log('target', done, '/', nitems, col, np.round(xy, 4).tolist(), 'final', final)
            alts = [c for c in conts if 0.03 < np.linalg.norm(c - xy) < ALT_GATE and
                    all(np.linalg.norm(c - u) > 0.03 for u in lifted_ok)]
            alts.sort(key=lambda c: np.linalg.norm(c - xy))
            cands = [xy] + alts[:1]
            for ci, cxy in enumerate(cands):
                if ci > 0:
                    log('trying alternate container', np.round(cxy, 3).tolist())
                held, gxy, gyaw = pick(R, cxy, '%d_%s_%d' % (done, col, ci))
                seen = revealed_colors(R.obs, gxy)
                log('after lift: held', held, 'revealed', seen)
                if final:
                    for _ in range(4):
                        R.hold(10, grip=rb.CLOSE)
                    log('final target lifted; episode still running')
                    chk = sk.reveal_check(R, gxy, gyaw, video.detect_cubes) if held else []
                    log('final reveal_check', chk)
                    if chk and col not in chk and ci + 1 < len(cands):
                        sk.place_at(R, gxy, gyaw)
                        continue
                    for _ in range(4):
                        R.hold(10, grip=rb.CLOSE)
                    return
                chk = []
                if held and CHECK_REVEAL and (R.obs.remaining or 0) > 300:
                    try:
                        chk = sk.reveal_check(R, gxy, gyaw, video.detect_cubes)
                        log('reveal_check', chk)
                    except rb.EpisodeOver:
                        raise
                    except Exception:
                        log('reveal_check failed', traceback.format_exc())
                sk.place_at(R, gxy, gyaw)
                if held and (not chk or col in chk):
                    lifted_ok.append(gxy)
                    break
                if not (chk and col not in chk):
                    break
    log('plan exhausted')


def main(ctx):
    t0 = time.time()
    try:
        run(ctx)
    except rb.EpisodeOver:
        log('episode ended')
    except Exception:
        log('controller error', traceback.format_exc())
    log('done in %.1fs' % (time.time() - t0))
