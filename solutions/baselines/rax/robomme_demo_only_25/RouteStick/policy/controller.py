"""RouteStick controller.

1. Read the conditioning video (front camera frames) from the reset reply / saved run frames.
2. Estimate the tool position in each frame (k-NN on robot silhouette) and the last-visited disc
   (red marker), decode the route as a sequence of (disc -> adjacent disc, side) moves.
3. Replay the route with closed-loop end-effector delta control, stopping precisely at every disc.
"""
import base64
import glob
import io
import json
import math
import os
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perception as P  # noqa: E402

OUT_DIR = '/workspace/output/routestick'
RUNS_DIR = '/workspace/runtime/autonomous_controller/runs'
POS_SCALE = 0.05
T0 = time.time()


# ----------------------------------------------------------------------------- logging
class Log:
    def __init__(self):
        self.data = {'events': []}
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
        except Exception:
            pass

    def ev(self, name, **kw):
        rec = {'t': round(time.time() - T0, 2), 'ev': name}
        rec.update(kw)
        self.data['events'].append(rec)
        try:
            print('[routestick]', json.dumps(rec, default=_js)[:2000], flush=True)
        except Exception:
            pass
        self.flush()

    def flush(self):
        try:
            with open(os.path.join(OUT_DIR, 'log.json'), 'w') as fh:
                json.dump(self.data, fh, default=_js)
        except Exception:
            pass


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


LOG = Log()


# ----------------------------------------------------------------------------- reply parsing
def parse_reply(res):
    """Return (json_objects, rgb_images) from an MCP tool result."""
    objs, imgs = [], []
    if not isinstance(res, dict):
        return objs, imgs
    if isinstance(res.get('structuredContent'), (dict, list)):
        objs.append(res['structuredContent'])
    for b in res.get('content', []) or []:
        try:
            if b.get('type') == 'text':
                txt = b.get('text', '')
                try:
                    objs.append(json.loads(txt))
                except Exception:
                    objs.append({'_text': txt})
            elif b.get('type') == 'image':
                im = decode_image_b64(b.get('data', ''))
                if im is not None:
                    imgs.append(im)
        except Exception:
            pass
    return objs, imgs


def decode_image_b64(data):
    try:
        from PIL import Image
        raw = base64.b64decode(data)
        im = Image.open(io.BytesIO(raw))
        if im.mode not in ('RGB', 'RGBA'):
            return None
        return np.asarray(im.convert('RGB'))
    except Exception:
        return None


def load_image(path):
    try:
        if path.endswith('.npy'):
            a = np.load(path)
        else:
            from PIL import Image
            im = Image.open(path)
            if im.mode not in ('RGB', 'RGBA'):
                return None
            a = np.asarray(im.convert('RGB'))
        if a.ndim == 3 and a.shape[2] >= 3 and a.dtype == np.uint8:
            return a[..., :3]
    except Exception:
        pass
    return None


def is_front(img):
    """Front camera: gray wall band at the very top. Wrist camera: table (orange) at top."""
    try:
        im = np.asarray(img)[..., :3].astype(np.int16)
        h = im.shape[0]
        top = im[: max(2, h // 32)]
        sat = (top.max(-1) - top.min(-1)).mean()
        bot = im[int(h * 0.6):]
        bsat = (bot.max(-1) - bot.min(-1)).mean()
        return bool(sat < 30 and bsat > 40)
    except Exception:
        return False


NUM = (int, float)
BAD_KEYS = ('action', 'limit', 'calib', 'intrinsic', 'extrinsic', 'camera_k', 'layout', 'bound', 'scale', 'depth')


def walk_numeric(o, path=(), out=None, depth=0):
    if out is None:
        out = []
    if depth > 12:
        return out
    if isinstance(o, dict):
        for k, v in o.items():
            walk_numeric(v, path + (str(k),), out, depth + 1)
    elif isinstance(o, (list, tuple)):
        if 2 <= len(o) <= 16 and all(isinstance(x, NUM) and not isinstance(x, bool) for x in o):
            out.append((path, [float(x) for x in o]))
        else:
            for i, v in enumerate(o[:64]):
                walk_numeric(v, path + (str(i),), out, depth + 1)
    return out


def find_state(objs):
    """Find end-effector xyz (and rotvec if available) in reply JSON."""
    best = None
    for obj in objs:
        for path, a in walk_numeric(obj):
            p = '/'.join(path).lower()
            if any(b in p for b in BAD_KEYS):
                continue
            score = 0
            if any(t in p for t in ('state', 'proprio', 'tcp', 'eef', 'ee_', 'end_effector', 'pose', 'position')):
                score += 2
            if len(a) in (7, 8) and 2.4 < np.linalg.norm(a[3:6]) < 3.9 and -0.2 < a[2] < 0.5:
                score += 5
                cand = (score, np.array(a[:3]), np.array(a[3:6]))
            elif len(a) == 3 and -0.2 < a[2] < 0.5 and abs(a[0]) < 1.5 and abs(a[1]) < 1.5 and ('pos' in p or 'xyz' in p or 'tcp' in p or 'eef' in p):
                score += 3
                cand = (score, np.array(a), None)
            elif len(a) == 6 and 2.4 < np.linalg.norm(a[3:6]) < 3.9 and -0.2 < a[2] < 0.5:
                score += 4
                cand = (score, np.array(a[:3]), np.array(a[3:6]))
            else:
                continue
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None:
        # scalar x/y/z keys
        for obj in objs:
            stack = [obj]
            while stack:
                o = stack.pop()
                if isinstance(o, dict):
                    if all(isinstance(o.get(k), NUM) for k in ('x', 'y', 'z')):
                        return np.array([float(o['x']), float(o['y']), float(o['z'])]), None
                    stack.extend(v for v in o.values() if isinstance(v, (dict, list)))
                elif isinstance(o, list):
                    stack.extend(x for x in o[:64] if isinstance(x, (dict, list)))
        return None, None
    return best[1], best[2]


def find_key(objs, names, typ=None):
    for obj in objs:
        stack = [obj]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                for k, v in o.items():
                    if str(k).lower() in names and (typ is None or isinstance(v, typ)):
                        return v
                    if isinstance(v, (dict, list)):
                        stack.append(v)
            elif isinstance(o, list):
                stack.extend(x for x in o[:64] if isinstance(x, (dict, list)))
    return None


def episode_done(objs):
    for nm in ('episode_ended', 'done', 'terminated', 'task_complete'):
        v = find_key(objs, {nm}, bool)
        if v:
            return True
    return False


def remaining_steps(objs):
    best = None
    for obj in objs:
        for path, a in []:
            pass
        stack = [(obj, '')]
        while stack:
            o, p = stack.pop()
            if isinstance(o, dict):
                for k, v in o.items():
                    kp = (p + '/' + str(k)).lower()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and 'remain' in kp and 'step' in kp:
                        if best is None or v < best:
                            best = int(v)
                    elif isinstance(v, (dict, list)):
                        stack.append((v, kp))
            elif isinstance(o, list):
                stack.extend((x, p) for x in o[:64] if isinstance(x, (dict, list)))
    return best


# ----------------------------------------------------------------------------- video discovery
def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def collect_path_strings(o, out, depth=0):
    if depth > 12:
        return
    if isinstance(o, dict):
        for v in o.values():
            collect_path_strings(v, out, depth + 1)
    elif isinstance(o, list):
        for v in o[:5000]:
            collect_path_strings(v, out, depth + 1)
    elif isinstance(o, str) and 3 < len(o) < 600 and ('/' in o or o.endswith(('.png', '.jpg', '.npy', '.json'))):
        out.append(o)


def resolve(p):
    for cand in (p, os.path.join('/workspace', p)):
        if os.path.exists(cand):
            return cand
    return None


def image_files_under(d):
    files = []
    for ext in ('png', 'jpg', 'jpeg', 'npy'):
        files += glob.glob(os.path.join(d, '**', '*.' + ext), recursive=True)
    return files


VIDEO_EXT = ('.mp4', '.avi', '.webm', '.mkv', '.mov', '.gif')


def decode_video_file(path):
    frames = []
    try:
        if path.endswith('.gif'):
            from PIL import Image, ImageSequence
            im = Image.open(path)
            for fr in ImageSequence.Iterator(im):
                frames.append(np.asarray(fr.convert('RGB')))
        else:
            import cv2
            cap = cv2.VideoCapture(path)
            while len(frames) < 3000:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr[..., ::-1].copy())
            cap.release()
    except Exception as ex:
        LOG.ev('video_decode_error', path=path, err=str(ex))
    out = []
    for fr in frames:
        if fr.shape[0] != 256 or fr.shape[1] != 256:
            h, w = fr.shape[:2]
            if w == 2 * h:  # side-by-side montage: try both halves
                for half in (fr[:, :w // 2], fr[:, w // 2:]):
                    if is_front(half):
                        fr = half
                        break
            try:
                from PIL import Image
                fr = np.asarray(Image.fromarray(fr).resize((256, 256), Image.BILINEAR))
            except Exception:
                continue
        if is_front(fr):
            out.append(fr)
    return out


def video_files_under(d):
    files = []
    for ext in VIDEO_EXT:
        files += glob.glob(os.path.join(d, '**', '*' + ext), recursive=True)
    return sorted(files, key=natural_key)


def front_video_from_files(files):
    """Order files and keep front-camera RGB frames."""
    files = sorted(set(files), key=natural_key)
    groups = {}
    for f in files:
        groups.setdefault(os.path.dirname(f), []).append(f)
    if len(groups) > 1:
        def nfront(fs):
            return sum(1 for f in fs if 'front' in os.path.basename(f).lower()) or len(fs) // 2
        best = max(groups.values(), key=nfront)
        if nfront(best) >= 5:
            files = best
    named_front = [f for f in files if 'front' in os.path.basename(f).lower() and 'depth' not in f.lower()]
    named_wrist = [f for f in files if 'wrist' in os.path.basename(f).lower()]
    if named_front:
        cand = named_front
    else:
        cand = [f for f in files if f not in named_wrist and 'depth' not in f.lower()]
    frames = []
    for f in cand:
        im = load_image(f)
        if im is None:
            continue
        if not named_front and not is_front(im):
            continue
        frames.append((f, im))
    # Prefer explicitly marked conditioning frames when present.
    tagged = [x for x in frames if re.search(r'demo|condition|video|reset', x[0].lower())]
    if len(tagged) >= 5:
        frames = tagged
    return frames


def discover_video(objs, imgs):
    sources = {}
    # 1) images carried in the reply itself
    fr = [im for im in imgs if is_front(im)]
    if len(fr) >= 5:
        sources['reply_images'] = fr
    # 2) paths referenced in reply JSON
    strs = []
    for o in objs:
        collect_path_strings(o, strs)
    files = []
    for s in strs:
        r = resolve(s)
        if r is None:
            continue
        if os.path.isdir(r):
            files += image_files_under(r)
        elif r.endswith(('.png', '.jpg', '.jpeg', '.npy')):
            files.append(r)
        elif r.endswith('.json'):
            try:
                with open(r) as fh:
                    m = json.load(fh)
                sub = []
                collect_path_strings(m, sub)
                base = os.path.dirname(r)
                for s2 in sub:
                    for c in (s2, os.path.join(base, s2), os.path.join('/workspace', s2)):
                        if os.path.isfile(c) and c.endswith(('.png', '.jpg', '.jpeg', '.npy')):
                            files.append(c)
                            break
            except Exception:
                pass
    if files:
        v = front_video_from_files(files)
        if len(v) >= 5:
            sources['reply_paths'] = [im for _, im in v]
    # 3) run frames directory
    try:
        files = image_files_under(RUNS_DIR)
        if files:
            v = front_video_from_files(files)
            LOG.ev('runs_frames', n_files=len(files), n_front=len(v), first=[f for f, _ in v[:3]], last=[f for f, _ in v[-3:]])
            if len(v) >= 5:
                sources['runs_dir'] = [im for _, im in v]
    except Exception as ex:
        LOG.ev('runs_scan_error', err=str(ex))
    # 4) encoded video files (referenced or under the run directory)
    try:
        vfiles = []
        for s in strs:
            r = resolve(s)
            if r and os.path.isfile(r) and r.lower().endswith(VIDEO_EXT):
                vfiles.append(r)
            elif r and os.path.isdir(r):
                vfiles += video_files_under(r)
        vfiles += video_files_under(RUNS_DIR)
        best = []
        for vf in dict.fromkeys(vfiles):
            fr = decode_video_file(vf)
            LOG.ev('video_file', path=vf, n_front=len(fr))
            if len(fr) > len(best):
                best = fr
        if len(best) >= 5:
            sources['video_file'] = best
    except Exception as ex:
        LOG.ev('video_file_error', err=str(ex))
    LOG.ev('video_sources', sources={k: len(v) for k, v in sources.items()})
    for key in ('reply_images', 'reply_paths', 'runs_dir', 'video_file'):
        if key in sources:
            return sources[key], key
    return None, None


# ----------------------------------------------------------------------------- geometry of the route
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def move_curve(A, Pp, B, ds=0.002):
    """Polar sweep around the stick midpoint from A through side point Pp to B."""
    M = (A + B) / 2
    a0 = math.atan2(*(A - M)[::-1]); aP = math.atan2(*(Pp - M)[::-1]); a1 = math.atan2(*(B - M)[::-1])
    d1 = wrap(aP - a0); d2 = wrap(a1 - aP)
    if d1 * d2 < 0:  # keep same rotation sense through P
        d2 = d2 - math.copysign(2 * math.pi, d2)
    r0 = np.linalg.norm(A - M); rP = np.linalg.norm(Pp - M); r1 = np.linalg.norm(B - M)
    halves = []
    for (sa, da, ra, rb) in ((a0, d1, r0, rP), (aP, d2, rP, r1)):
        L = abs(da) * (ra + rb) / 2
        n = max(8, int(L / ds))
        s = np.linspace(0, 1, n + 1)
        ang = sa + da * s
        rad = ra + (rb - ra) * (1 - np.cos(np.pi * s)) / 2
        pts = M + np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
        pts[0] = A if sa == a0 else Pp
        pts[-1] = Pp if sa == a0 else B
        halves.append(pts)
    return halves


# ----------------------------------------------------------------------------- robot interface
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.steps = 0
        self.done = False
        self.pos = None
        self.rot = None
        self.remaining = None
        self.last_objs = []
        self.G = np.eye(2)  # state displacement = G @ commanded displacement
        self.z0 = None
        self.front = None
        self.gain = 1.0  # commanded/actual displacement compensation (adaptive)

    def _update(self, res):
        objs, imgs = parse_reply(res)
        self.last_objs = objs
        p, r = find_state(objs)
        if p is not None:
            self.pos = p; self.rot = r
        rem = remaining_steps(objs)
        if rem is not None:
            self.remaining = rem
        if episode_done(objs):
            self.done = True
        fr = [im for im in imgs if is_front(im)]
        if fr:
            self.front = fr[0]
        return objs, imgs

    def observe(self):
        res = self.ctx.call('robomme_observe')
        return self._update(res)

    def status(self):
        try:
            res = self.ctx.call('robomme_status')
            return self._update(res)
        except Exception as ex:
            LOG.ev('status_error', err=str(ex))
            return [], []

    def step(self, rows):
        if self.done:
            return
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        if self.remaining is not None:
            rows = rows[:max(0, self.remaining)]
        if not rows:
            self.done = True
            return
        prev_pos = None if self.pos is None else self.pos.copy()
        res = self.ctx.call('robomme_step', actions=rows)
        self.steps += len(rows)
        if self.remaining is not None:
            self.remaining -= len(rows)
        objs, _ = self._update(res)
        p, _ = find_state(objs)
        if p is None and not self.done:
            # step reply without state: refresh from an observation
            self.observe()

    def row(self, dxy_world, dz=0.0):
        """Build an action row for desired xy displacement (m) in state frame."""
        try:
            cmd = np.linalg.solve(self.G, dxy_world)
        except Exception:
            cmd = dxy_world
        a = cmd * self.gain / POS_SCALE
        return [a[0], a[1], dz / POS_SCALE, 0.0, 0.0, 0.0, -1.0]

    def zrow(self, gain=0.5):
        if self.z0 is None or self.pos is None:
            return 0.0
        return float(np.clip((self.z0 - self.pos[2]) * gain, -0.01, 0.01))


def probe_axes(rb):
    """Verify action->motion mapping with tiny moves; keep identity unless clearly different."""
    if rb.pos is None:
        return
    d = 0.008
    disp = []
    cmds = []
    for vec in (np.array([d, 0]), np.array([-d, 0]), np.array([0, d]), np.array([0, -d])):
        p0 = rb.pos.copy()
        a = vec / POS_SCALE
        rb.step([[a[0], a[1], 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0, -1]])
        if rb.done or rb.pos is None:
            return
        disp.append(rb.pos[:2] - p0[:2]); cmds.append(vec)
    D = np.array(disp); Cm = np.array(cmds)
    G, *_ = np.linalg.lstsq(Cm, D, rcond=None)
    G = G.T
    LOG.ev('probe', G=G, disp=D)
    gn = np.abs(np.diag(G))
    if np.all(np.diag(G) > 0.3) and np.all(np.abs(G - np.diag(np.diag(G))) < 0.3 * gn.min()):
        rb.G = np.eye(2)
    elif abs(np.linalg.det(G)) > 0.1:
        # normalise to unit gain, keep orientation/sign mapping
        U, s, Vt = np.linalg.svd(G)
        rb.G = U @ Vt
        LOG.ev('probe_nonidentity', Gused=rb.G)
    else:
        rb.G = np.eye(2)


def follow(rb, pts, vstep, chunk=4, settle_tol=0.003, max_settle=10, offset=np.zeros(2)):
    """Follow dense polyline pts (world xy) and settle at its end."""
    pts = np.asarray(pts) + offset
    # cumulative arclength
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    s_prog = 0.0
    guard = 0
    stall = 0
    best_prog = 0.0
    while not rb.done and guard < 300:
        guard += 1
        if stall > 8:
            LOG.ev('stall', s_prog=s_prog, total=total, pos=rb.pos)
            break
        p = rb.pos[:2]
        # progress: nearest point within a window ahead of current progress
        win = (cum >= s_prog - 0.01) & (cum <= s_prog + 0.05)
        idx = np.nonzero(win)[0]
        if len(idx):
            j = idx[np.argmin(np.linalg.norm(pts[idx] - p, axis=1))]
            s_prog = max(s_prog, cum[j])
        if total - s_prog < 0.004:
            break
        if s_prog > best_prog + 0.001:
            best_prog = s_prog; stall = 0
        else:
            stall += 1
        rows = []
        prev = p.copy()
        for k in range(chunk):
            s_t = min(total, s_prog + vstep * (k + 1))
            tgt = np.array([np.interp(s_t, cum, pts[:, 0]), np.interp(s_t, cum, pts[:, 1])])
            dz = rb.zrow() if k == 0 else 0.0
            delta = tgt - prev
            nrm = np.linalg.norm(delta)
            lim = vstep * 1.8
            if nrm > lim:
                delta = delta / nrm * lim
            rows.append(rb.row(delta, dz))
            prev = prev + delta
            if s_t >= total:
                break
        p_before = rb.pos[:2].copy(); s_before = s_prog
        rb.step(rows)
        if rb.pos is not None and not rb.done:
            commanded = vstep * len(rows)
            moved = float(np.linalg.norm(rb.pos[:2] - p_before))
            if commanded > 1e-4 and moved > 1e-5:
                ratio = moved / commanded
                target_gain = rb.gain / max(ratio, 0.3)
                rb.gain = float(np.clip(0.75 * rb.gain + 0.25 * target_gain, 1.0, 2.0))
    # settle at the end point
    end = pts[-1]
    for _ in range(max_settle):
        if rb.done:
            break
        err = end - rb.pos[:2]
        if np.linalg.norm(err) < settle_tol:
            break
        e = err
        n = np.linalg.norm(e)
        if n > vstep * 1.5:
            e = e / n * vstep * 1.5
        rb.step([rb.row(e * 0.9, rb.zrow()), [0, 0, 0, 0, 0, 0, -1]])
    return np.linalg.norm(end - rb.pos[:2]) if rb.pos is not None else None


# ----------------------------------------------------------------------------- main
def load_knn():
    d = np.load(os.path.join(HERE, 'knn_data.npz'))
    return P.KNN(d['X'].astype(np.float32) / 16.0, d['Y'].astype(np.float64), k=5)


def plan_route(video, S_world, log):
    knn = load_knn()
    feats = np.stack([P.robot_feat(im) for im in video])
    est, nd = knn.query(feats)
    reds = [P.red_world(im) for im in video]
    log['knn_min_d2_median'] = float(np.median(nd))
    log['n_frames'] = len(video)
    log['n_red'] = int(sum(r is not None for r in reds))
    res = P.decode2(S_world, list(est), reds, log=log)
    if res is None:
        return None
    wps, moves, v = res
    return wps, moves, v


def fallback_route(S, front, log):
    """No usable video: guess a route along the disc line toward the longer side."""
    v = None
    log['fallback'] = True
    # try red marker / current image disc line is unknown -> assume line along y
    v = np.array([0.0, -P.SPACING]) if S[1] > 0 else np.array([0.0, P.SPACING])
    t = v / np.linalg.norm(v); n = np.array([-t[1], t[0]])
    wps = []
    for k in range(2):
        A = S + k * v; B = S + (k + 1) * v; M = (A + B) / 2
        wps.append(M + P.SIDE_OFF * np.array([1.0, 0.0]) + P.ALONG_OFF * t); wps.append(B)
    return np.array(wps), [], v


def main(ctx):
    LOG.ev('start', python=sys.version.split()[0])
    rb = Robot(ctx)
    try:
        objs, imgs = rb.observe()
        LOG.ev('observe', n_objs=len(objs), n_imgs=len(imgs), pos=rb.pos, rot=rb.rot, remaining=rb.remaining,
               keys=[list(o.keys())[:40] if isinstance(o, dict) else type(o).__name__ for o in objs])
        try:
            with open(os.path.join(OUT_DIR, 'first_observe.json'), 'w') as fh:
                json.dump(objs, fh, default=_js)
        except Exception:
            pass
        if rb.remaining is None:
            sobjs, _ = rb.status()
            try:
                with open(os.path.join(OUT_DIR, 'status.json'), 'w') as fh:
                    json.dump(sobjs, fh, default=_js)
            except Exception:
                pass
        if rb.pos is None:
            LOG.ev('no_state_found')
            return
        rb.z0 = float(rb.pos[2])
        S_state = rb.pos[:2].copy()

        # World-frame start estimate from the current front image (red marker sits on start disc).
        S_img = None
        if rb.front is not None:
            r = P.red_world(rb.front)
            if r is not None:
                S_img = r
            else:
                try:
                    S_img = load_knn().query(P.robot_feat(rb.front)[None])[0][0]
                except Exception:
                    S_img = None
        offset = np.zeros(2)
        if S_img is not None and np.linalg.norm(S_state - S_img) > 0.05:
            offset = S_state - S_img  # state frame differs from world by a translation
        S_world = S_state - offset
        LOG.ev('start_pose', S_state=S_state, S_img=S_img, offset=offset)

        video, src = None, None
        try:
            video, src = discover_video(objs, imgs)
        except Exception as ex:
            LOG.ev('discover_error', err=str(ex), tb=traceback.format_exc()[-1500:])
        plan_log = {'source': src}
        route = None
        if video is not None:
            try:
                route = plan_route(video, S_world, plan_log)
            except Exception as ex:
                LOG.ev('plan_error', err=str(ex), tb=traceback.format_exc()[-1500:])
                route = None
        if route is not None:
            wps, moves, v = route
            ok = 1 <= len(moves) <= 14 and np.all(np.abs(wps) < 0.6)
            if not ok:
                LOG.ev('route_rejected', wps=wps)
                route = None
        if route is None:
            route = fallback_route(S_world, rb.front, plan_log)
        wps, moves, v = route
        LOG.ev('plan', plan=plan_log, waypoints=wps)

        # Build curves (world frame) for each move.
        halves = []
        cur = S_world.copy()
        for i in range(0, len(wps) - 1, 2):
            Pp, B = wps[i], wps[i + 1]
            h1, h2 = move_curve(cur, Pp, B)
            halves += [h1, h2]
            cur = B
        total_len = sum(float(np.linalg.norm(np.diff(h, axis=0), axis=1).sum()) for h in halves)

        probe_axes(rb)
        if rb.done:
            LOG.ev('ended_during_probe'); return
        # Speed from the step budget.
        budget = rb.remaining
        n_moves = len(halves) // 2
        if budget is not None and budget > 0:
            avail = budget - 14 * n_moves - 10
            vstep = total_len / max(1.0, 0.85 * avail) if avail > 0 else 0.014
            vstep = float(np.clip(vstep, 0.006, 0.014))
        else:
            vstep = 0.0095
        LOG.ev('execute', total_len=total_len, budget=budget, vstep=vstep, n_moves=n_moves)
        # First go back exactly to the start disc after the probe.
        follow(rb, np.array([rb.pos[:2] - offset, S_world]), vstep, offset=offset)
        for hi, h in enumerate(halves):
            if rb.done:
                break
            is_disc = (hi % 2 == 1)
            err = follow(rb, h, vstep, settle_tol=0.003 if is_disc else 0.006,
                         max_settle=10 if is_disc else 3, offset=offset)
            LOG.ev('segment', i=hi, disc=is_disc, err=err, steps=rb.steps, pos=rb.pos, remaining=rb.remaining, done=rb.done)
        # Hold still briefly to let the episode register completion.
        k = 0
        while not rb.done and k < 4:
            rb.step([[0, 0, 0, 0, 0, 0, -1]] * 3)
            k += 1
        LOG.ev('finished', steps=rb.steps, done=rb.done, last=[o for o in rb.last_objs if isinstance(o, dict)][:1])
    except Exception as ex:
        LOG.ev('fatal', err=str(ex), tb=traceback.format_exc()[-3000:])
