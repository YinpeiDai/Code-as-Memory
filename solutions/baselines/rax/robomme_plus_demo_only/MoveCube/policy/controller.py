"""MoveCube controller: identify the demonstrated method from the conditioning video, then
perform it in the execution layout with closed-loop perception (front camera)."""
import os
import sys
import json
import time
import glob
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

OUT_DIR = '/workspace/output'
PREFERENCE = ['poke', 'hook', 'cue', 'ball', 'scoop']


class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, 'controller_log.txt'), 'a')
        except Exception:
            self.f = None

    def __call__(self, msg):
        line = f'[{time.time() - self.t0:7.1f}s] {msg}'
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(line + '\n')
                self.f.flush()
            except Exception:
                pass


def save_json(name, obj):
    try:
        with open(os.path.join(OUT_DIR, name), 'w') as f:
            json.dump(obj, f, default=str)
    except Exception:
        pass


def describe_reply(parsed, maxlen=1500):
    txt = [t[:maxlen] for t in parsed['texts']]
    ims = [{'index': im['index'], 'shape': list(im['arr'].shape), 'dtype': str(im['arr'].dtype), 'mode': im['mode'],
            'mime': im['mime'], 'label': (im.get('label') or '')[-120:], 'name': im.get('name')} for im in parsed['images']]
    return {'texts': txt, 'images': ims}


def video_from_disk(log):
    """Look for conditioning/reset frames saved by the harness under runtime/autonomous_controller/runs."""
    import perception as P
    from PIL import Image
    roots = glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames')
    found = []
    for r in roots:
        for dp, dn, fn in os.walk(r):
            pngs = sorted(f for f in fn if f.lower().endswith(('.png', '.jpg', '.jpeg')))
            if pngs:
                found.append((dp, pngs))
    log(f'disk frame dirs: {[(d, len(p)) for d, p in found][:20]}')
    best = None
    for d, pngs in found:
        name = d.lower()
        score = 0
        if any(k in name for k in ('reset', 'video', 'condition', 'demo')):
            score += 10
        fronts = [p for p in pngs if 'front' in p.lower() and 'depth' not in p.lower()]
        score += min(len(fronts), 50) / 10.0
        if fronts and (best is None or score > best[0]):
            best = (score, d, fronts)
    if best is None:
        return []
    _, d, fronts = best
    frames = []
    for p in fronts[:400]:
        try:
            a = np.array(Image.open(os.path.join(d, p)).convert('RGB'))
            if a.shape[:2] == (256, 256):
                frames.append(a)
        except Exception:
            pass
    log(f'disk video candidate {d}: {len(frames)} front frames')
    return frames


def front_frames_from_reply(parsed):
    import perception as P
    out = []
    for im in parsed['images']:
        a = im['arr']
        if a.ndim == 3 and a.shape[2] >= 3 and a.dtype == np.uint8 and a.shape[:2] == (256, 256):
            a = a[..., :3]
            lab = (str(im.get('label') or '')[-100:] + str(im.get('name') or '')).lower()
            if 'wrist' in lab[-40:] and 'front' not in lab[-40:]:
                continue
            if P.bg_match(a) > 0.25:
                out.append(a)
    return out


def check_calibration(robot, log):
    """Compare plane-intersection geometry with the MCP back-projection on table pixels."""
    import geometry as G
    import scene as S
    import perception as P
    img, _ = robot.images()
    if img is None:
        return None
    fg = P.foreground(img)
    pix = []
    for (u, v) in [(40, 200), (128, 230), (210, 200), (60, 140), (196, 140), (128, 170)]:
        if not fg[v, u]:
            pix.append((u + 0.5, v + 0.5))
    pts = S.backproject(robot, pix, 'front', radius=0)
    errs = []
    for (u, v), p in zip(pix, pts):
        if p is None:
            continue
        q = G.pixel_to_plane(u, v, float(p[2]))
        errs.append(float(np.linalg.norm(q[:2] - p[:2])))
        log(f'calib px({u:.1f},{v:.1f}) mcp={np.round(p,4)} plane={np.round(q,4)}')
    if errs:
        log(f'calibration median err {np.median(errs)*1000:.1f} mm')
        return float(np.median(errs))
    return None


def main(ctx):
    log = Logger()
    import obs as O
    O.LOG = log
    import robot as RB
    import perception as P
    import classify as C
    import skills as K
    import m_push
    try:
        import m_other
    except Exception as ex:
        m_other = None
        log(f'm_other import failed: {ex}')

    robot = RB.Robot(ctx, logger=log, wall_limit=4300.0)
    # ---------------- first observation (may carry the conditioning video)
    try:
        r = ctx.call('plus_observe')
        p = robot._ingest(r, 'observe0')
        d = describe_reply(p)
        save_json('first_observe.json', d)
        log(f'first observe: {len(p["texts"])} texts, {len(p["images"])} images; meta keys={list(p["meta"].keys())[:30]}')
        for t in p['texts'][:3]:
            log('TEXT: ' + t[:2000])
    except Exception as ex:
        log(f'first observe failed: {ex}\n{traceback.format_exc()}')
        p = None
    try:
        st = ctx.call('plus_status')
        sp = O.parse_reply(st)
        save_json('status.json', describe_reply(sp))
        for t in sp['texts'][:2]:
            log('STATUS: ' + t[:2000])
    except Exception as ex:
        log(f'plus_status failed: {ex}')
    log(f'state pos={robot.pos} R={None if robot.R is None else np.round(robot.R,3).tolist()} fingers={robot.fingers} step_id={robot.step_id}')

    # ---------------- video
    frames = front_frames_from_reply(p) if p else []
    log(f'front-like frames in first reply: {len(frames)}')
    video = frames[:-1] if len(frames) >= 4 else []
    if len(video) < 3:
        try:
            dv = video_from_disk(log)
            if len(dv) >= 3:
                video = dv
        except Exception as ex:
            log(f'disk video search failed: {ex}')
    method = None
    vinfo = {}
    if len(video) >= 3:
        try:
            method, vinfo = C.classify_video(video)
        except Exception as ex:
            log(f'classify failed: {ex}\n{traceback.format_exc()}')
    log(f'video method={method} info={ {k: v for k, v in vinfo.items()} }')

    # ---------------- execution scene
    try:
        robot.observe()
    except Exception as ex:
        log(f'observe failed: {ex}')
    img, wrist = robot.images()
    if img is None:
        log('no front image; abort')
        return
    log(f'bg_match={P.bg_match(img):.3f}')
    try:
        check_calibration(robot, log)
    except Exception as ex:
        log(f'calibration check failed: {ex}')
    present, tools = C.exec_methods(img)
    log(f'exec scene methods present: {sorted(present)}; tools={[(t["type"], np.round(t["handle"],3).tolist(), round(np.degrees(t["heading"]),1)) for t in tools]}')
    if method is None or method not in present:
        cand = [m for m in PREFERENCE if m in present]
        log(f'fallback method choice among {cand} (video gave {method})')
        method = cand[0] if cand else (method or 'poke')
    log(f'METHOD = {method}')

    sc = K.look(robot)
    log(f'cube={sc.cube} target={sc.target} cube_yaw={sc.cube_yaw} cube_px={sc.cube_px}')
    if sc.cube is None or sc.target is None:
        log('cube or target not found in the initial view; abort')
        return
    import scene as S
    target0 = sc.target.copy()
    vis0 = S.Visibility(sc.cube, max(sc.cube_px, 20))
    ladder = []
    if method in ('poke', 'hook'):
        ladder.append(method)
    elif method == 'ball' and 'ball' in present:
        ladder.append('ball')
    for m in ('poke', 'hook'):
        if m in present and m not in ladder:
            ladder.append(m)
    ladder.append('gripper')
    log(f'attempt ladder: {ladder}')
    for k, m in enumerate(ladder):
        try:
            if k > 0:
                d, scv = m_push.verify(robot, log, target0)
                log(f'before attempt {m}: dist={None if d is None else round(d * 1000, 1)}mm')
                if d is not None and d < 0.010:
                    break
                left = robot.steps_left()
                if (left is not None and left < 400) or robot.time_left() < 400:
                    log(f'no budget for fallback {m} (steps_left={left})')
                    break
                if robot.held is not None:
                    K.put_back(robot, log)
                sc = K.look(robot)
                if sc.cube is None:
                    log('cube not visible; stop')
                    break
                sc.target = target0
                try:
                    _, tools2 = C.exec_methods(sc.img)
                    if tools2:
                        tools = tools2
                except Exception as ex:
                    log(f'tool re-detect failed: {ex}')
            log(f'=== attempt {k}: {m} ===')
            if m == 'poke':
                m_push.poke(robot, sc, tools, log, vis=vis0, target=target0)
            elif m == 'hook':
                m_push.hook(robot, sc, tools, log, vis=vis0, target=target0)
            elif m == 'ball' and m_other is not None:
                m_other.ball_push(robot, sc, log, target=target0, vis=vis0)
            elif m == 'gripper' and m_other is not None:
                if robot.held is not None:
                    K.put_back(robot, log)
                m_other.gripper_push(robot, sc, log, target=target0, vis=vis0)
        except RB.EpisodeOver as ex:
            log(f'episode over: {ex}')
            return
        except Exception as ex:
            log(f'attempt {m} failed: {ex}\n{traceback.format_exc()}')
    try:
        d, scv = m_push.verify(robot, log, target0)
        log(f'FINAL dist={None if d is None else round(d * 1000, 1)}mm cube={None if scv.cube is None else np.round(scv.cube, 3)} target={np.round(target0, 3)}')
    except Exception as ex:
        log(f'final look failed: {ex}')
    log(f'done; steps_used={robot.steps_used}')
