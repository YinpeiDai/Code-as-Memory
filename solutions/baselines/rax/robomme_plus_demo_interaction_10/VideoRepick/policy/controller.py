"""VideoRepick controller: track the picked object through the video, pick/place it N times, press button."""
import json, math, os, re, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import track as T      # noqa: E402
import seqio           # noqa: E402
import percept as PC   # noqa: E402
import robot as RB     # noqa: E402

OUT = '/workspace/output'
HOVER_Z = 0.20
LOOK_Z = 0.12
GRASP_Z = 0.027
LIFT_Z = 0.15
PLACE_Z = 0.030
BUTTON_APPROACH_Z = 0.10
BUTTON_DX = -0.008   # visible cap centroid is biased toward the cameras (+x); demos press ~0.8-1.4 cm further -x

_logf = None


def log(*a):
    global _logf
    msg = ' '.join(str(x) for x in a)
    line = '[%.1f] %s' % (time.time() - T0, msg)
    print(line, flush=True)
    try:
        if _logf is None:
            os.makedirs(OUT, exist_ok=True)
            _logf = open(os.path.join(OUT, 'controller.log'), 'a')
        _logf.write(line + '\n'); _logf.flush()
    except Exception:
        pass


T0 = time.time()

WORDS = {'once': 1, 'one time': 1, 'twice': 2, 'two times': 2, 'thrice': 3, 'three times': 3,
         'four times': 4, 'five times': 5}


def parse_count(instr):
    s = (instr or '').lower()
    best = None
    for w, n in WORDS.items():
        i = s.find(w)
        if i >= 0 and (best is None or len(w) > len(best[0])):
            best = (w, n)
    if best:
        return best[1]
    m = re.search(r'(\d+)\s*times', s)
    if m:
        return int(m.group(1))
    if 'again' in s:
        return 1
    return 2


def find_manifest(meta):
    fs = meta.get('frame_sequence') or {}
    p = fs.get('manifest_path')
    cands = []
    if p:
        d = os.path.dirname(os.path.dirname(seqio.resolve(p)))
        cands.append(os.path.join(d, 'sequence_000000', 'manifest.json'))
        cands.append(seqio.resolve(p))
    for c in cands:
        if os.path.exists(c):
            return c
    # fallback: search runs
    import glob
    g = sorted(glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames/sequence_000000/manifest.json'),
               key=os.path.getmtime)
    return g[-1] if g else None


def save_img(arr, name):
    try:
        from PIL import Image
        Image.fromarray(arr).save(os.path.join(OUT, name))
    except Exception:
        pass


class Ctl:
    def __init__(self, ctx):
        self.rb = RB.Robot(ctx, log)
        self.button = None
        self.target = None

    # ------------------------------------------------------------------ perception
    def look(self, xy, radius, hold=2):
        """Observe from the current pose; return (comp, source) nearest xy within radius."""
        self.rb.hold(hold, views=True)
        best = None
        for cam in ('wrist', 'front'):
            v = self.rb.views.get(cam)
            if v is None:
                continue
            comps = PC.detect(v, self.button)
            b = PC.nearest(comps, xy, radius)
            if b is not None:
                return b[1], cam, comps
        return None, None, []

    # ------------------------------------------------------------------ motions
    def pick(self, xy):
        rb = self.rb
        for attempt in range(4):
            rb.move_to([xy[0], xy[1], HOVER_Z], speed=0.03, max_steps=120)
            c, cam, comps = self.look(xy, 0.07 if attempt == 0 else 0.09)
            if c is None:
                log('pick: nothing near %s at hover' % np.round(xy, 3))
                if attempt >= 2:
                    return False
                continue
            xy = c['xy']
            rb.move_to([xy[0], xy[1], LOOK_Z], speed=0.02, max_steps=80)
            c, cam, comps = self.look(xy, 0.04)
            if c is None:
                log('pick: lost object at look height'); continue
            cc, ang, wid, top = PC.footprint_axes(c['pts'])
            a, w = PC.min_width_angle(top[:, :2])
            yaw = PC.grasp_yaw(a, rb.yaw())
            xy = cc
            log('pick attempt %d: obj %s (%s, n=%d) minw dir %.2f w %.3f -> yaw %.2f' % (
                attempt, np.round(xy, 3), cam, c['n'], a, w, yaw))
            save_img(rb.views['wrist']['rgb'], 'look_%d_%d.png' % (self.cycle, attempt))
            rb.move_to([xy[0], xy[1], LOOK_Z], yaw=yaw, speed=0.02, max_steps=60)
            rb.move_to([xy[0], xy[1], 0.06], yaw=yaw, speed=0.015, max_steps=60)
            rb.move_to([xy[0], xy[1], GRASP_Z], yaw=yaw, speed=0.008, max_steps=60)
            rb.hold(12, grip=1.0)
            f_close = rb.fingers()
            rb.move_to([xy[0], xy[1], LIFT_Z], speed=0.015, max_steps=80)
            rb.hold(2)
            f_lift = rb.fingers()
            log('pick: fingers closed %.4f lifted %.4f at %s' % (f_close, f_lift, np.round(rb.pos(), 3)))
            if f_lift > 0.004:
                return True
            # missed: open and retry from re-detection
            rb.hold(6, grip=-1.0)
        return False

    def place(self):
        rb = self.rb
        p = rb.pos()
        rb.move_to([p[0], p[1], PLACE_Z], speed=0.012, max_steps=80)
        rb.hold(8, grip=-1.0)
        rb.move_to([p[0], p[1], LOOK_Z], speed=0.02, max_steps=60)
        c, cam, comps = self.look(p[:2], 0.06)
        if c is not None:
            log('place: object now at %s (%s)' % (np.round(c['xy'], 3), cam))
            return c['xy']
        log('place: object not re-detected; using place xy')
        return p[:2]

    def press_button(self):
        rb = self.rb
        b = self.button[0] if self.button is not None else None
        if b is None:
            for cam in ('front', 'wrist'):
                v = rb.views.get(cam)
                if v is not None:
                    bb = T.find_button(v['P'], v['rgb'])
                    if bb is not None:
                        b = bb[0]; break
        if b is None:
            log('button not found'); return False
        b = np.array([b[0] + BUTTON_DX, b[1]])
        log('button target %s' % np.round(b, 3))
        rb.move_to([b[0], b[1], LOOK_Z], speed=0.03, max_steps=100)
        rb.move_to([b[0], b[1], BUTTON_APPROACH_Z], yaw=0.0, speed=0.02, max_steps=60)
        rb.hold(10, grip=1.0)
        for z in np.arange(0.07, 0.0, -0.004):
            rb.move_to([b[0], b[1], z], speed=0.006, chunk=2, max_steps=6)
        rb.hold(5)
        rb.move_to([b[0], b[1], 0.12], speed=0.02, max_steps=40)
        return True

    # ------------------------------------------------------------------ main flow
    def run(self):
        rb = self.rb
        meta = rb.observe(views=True)
        instr = meta.get('instruction', '')
        n = parse_count(instr)
        log('instruction: %r -> N=%d; state %s' % (instr, n, np.round(rb.state, 3).tolist()))
        man = find_manifest(meta)
        log('manifest', man)
        target = None
        try:
            frames, states, _ = seqio.load_sequence({'manifest_path': man}, log=log)
            log('loaded %d video frames' % len(frames))
            res = T.track_video(frames, states, log=log)
            target = res['target_xy']; self.button = res['button']
            log('TRACK target %s tracks %s' % (np.round(target, 3), np.round(res['tracks'], 3).tolist()))
            del frames
        except Exception as e:
            log('tracking failed: %r\n%s' % (e, traceback.format_exc()))
        if self.button is None:
            for cam in ('wrist', 'front'):
                v = rb.views.get(cam)
                if v is not None:
                    self.button = T.find_button(v['P'], v['rgb'])
                    if self.button is not None:
                        break
        if target is None:
            comps = PC.detect(rb.views['front'], self.button)
            target = comps[0]['xy'] if comps else np.array([-0.05, 0.0])
            log('fallback target %s' % np.round(target, 3))
        xy = np.asarray(target, float)
        for k in range(n):
            self.cycle = k
            ok = self.pick(xy)
            log('cycle %d pick ok=%s steps=%d remaining=%s' % (k, ok, rb.steps, rb.remaining))
            xy = self.place()
        self.press_button()
        log('done: complete=%s steps=%d' % (rb.complete, rb.steps))


def main(ctx):
    global T0
    T0 = time.time()
    c = Ctl(ctx)
    try:
        c.run()
    except RB.EpisodeEnded:
        log('episode ended; complete=%s' % c.rb.complete)
    except Exception as e:
        log('ERROR %r\n%s' % (e, traceback.format_exc()))
        try:
            if not c.rb.ended:
                c.press_button()
        except Exception as e2:
            log('button fallback failed %r' % e2)
    log('exit complete=%s' % c.rb.complete)
