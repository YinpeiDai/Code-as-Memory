"""StopCube controller v2 (developed offline from 3 demos of this environment; never run live).

Task: "press the button to stop the cube just as it reaches the target for the Nth time".

Motion model (demos): the cube runs along a closed path through the target with a piecewise
constant phase rate; every target crossing c_k is the time-midpoint of its segment, so the
approach to c_{k+1} mirrors the departure from c_k (timing2.predict_mirror_c).

Phases
  INIT     : status + observe; parse N; find button/target in the front image (percept2)
  APPROACH : close gripper, P-control to (button xy, Z_CAL)            -> CAL_DESC
  CAL_DESC : CAL_ROWS rows of dz=-1 from rest: free-air drop profile D_k -> HOVER_DESC
  HOVER    : choose hover height Z_H so that k press rows reach the trigger with margin;
             hold there; track the cube every step; predict c_N;
             press when t + k >= c_N - PRESS_LEAD                     -> PRESS
  PRESS    : dz=-1 rows (xy held) until below the trigger height       -> HOLD (pushing)
  HOLD     : verify the cube stopped; if still moving -> HOVER for the next crossing; else IDLE
  IDLE     : keep the button held for IDLE_STEPS, then return
Every step: one action row per plus_step call, cube tracked in the front image.
"""
import base64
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
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import perception as P  # noqa: E402
import percept2 as P2  # noqa: E402
import timing2 as T2  # noqa: E402

VERSION = 'stopcube-v2'

# ---- tunables (offline-derived from the demos; never validated live) ----
POS_SCALE = 0.05          # m per unit row (tool doc)
KP = 1.0                  # target = goal when within one row (first-order arm, alpha ~0.4)
VMAX = 1.0                # max row component in free motion
Z_CAL = 0.15              # calibration start height (tcp z)
CAL_ROWS = 3              # free-air dz=-1 rows for the drop profile
Z_TRIG = 0.037            # demos: button registers between tcp z 0.0376 (no) and 0.0362 (yes)
TRIG_MARGIN = 0.0045      # required clearance either side of Z_TRIG in the free-air profile
Z_HOVER_DEFAULT = 0.066   # used if the calibration profile is unusable (2 rows of ~0.02)
Z_HOVER_MIN = 0.050
Z_HOVER_MAX = 0.110
PRESS_ROW = 1.0           # dz row magnitude during the press
PRESS_LEAD = 0.7          # aim the triggering state index at c_N - PRESS_LEAD .. c_N + 0.3
HOLD_ROW = 0.3
HOLD_STEPS = 8
Z_LIFT = 0.12
IDLE_STEPS = 15
XY_PRESS_TOL = 0.012      # tcp must be this close to the button xy to press
DEMO_TCP0 = np.array([-0.0605, 0.0, 0.5211])  # identical in all demos
DEFAULT_N = 5
ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6,
            'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10, 'eleventh': 11,
            'twelfth': 12, 'once': 1, 'twice': 2, 'thrice': 3}
KEYS_STATE = ('tcp', 'eef', 'ee_', 'end_effector', 'state', 'proprio', 'robot', 'pose', 'position')
OBS_TOOL = 'plus_observe'
STEP_TOOL = 'plus_step'
STATUS_TOOL = 'plus_status'
WALL_LIMIT = 4000.0

OUT_DIR = '/workspace/output'


class Log:
    def __init__(self):
        self.fh = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.fh = open(os.path.join(OUT_DIR, 'stopcube_log.txt'), 'a')
        except Exception:
            self.fh = None

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        if self.fh:
            try:
                self.fh.write(s + '\n')
                self.fh.flush()
            except Exception:
                pass


log = Log()


# ----------------------------------------------------------------------------- reply parsing
def reply_json(res):
    if not isinstance(res, dict):
        return {}
    sc = res.get('structuredContent')
    for b in res.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'text':
            try:
                j = json.loads(b.get('text', ''))
                if isinstance(j, dict):
                    if isinstance(sc, dict):
                        for k, v in sc.items():
                            j.setdefault(k, v)
                    return j
            except Exception:
                continue
    return sc if isinstance(sc, dict) else {}


def _png_decode_fallback(data):
    import zlib
    import struct
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos = 8
    idat = b''
    w = h = bitdepth = ctype = None
    while pos < len(data):
        ln, = struct.unpack('>I', data[pos:pos + 4])
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b'IHDR':
            w, h, bitdepth, ctype = struct.unpack('>IIBB', chunk[:10])
        elif typ == b'IDAT':
            idat += chunk
        elif typ == b'IEND':
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = ch * (2 if bitdepth == 16 else 1)
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    p = 0
    for y in range(h):
        ft = raw[p]
        line = np.frombuffer(raw[p + 1:p + 1 + stride], np.uint8).astype(np.int32)
        p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 1:
            cur = line.copy()
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 255
        elif ft == 2:
            cur = (line + prev) & 255
        elif ft == 3:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 255
        else:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 255
        out[y] = cur
        prev = cur
    if bitdepth == 16:
        arr = out.view('>u2').reshape(h, w, ch).astype(np.uint16)
    else:
        arr = out.reshape(h, w, ch)
    return arr[..., 0] if ch == 1 else arr


def decode_image(b64):
    data = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode in ('I;16', 'I;16B', 'I', 'F'):
            return np.array(im)
        if im.mode not in ('RGB', 'L'):
            im = im.convert('RGB')
        return np.array(im)
    except ImportError:
        return _png_decode_fallback(data)


def reply_images(res):
    out = []
    if not isinstance(res, dict):
        return out
    for b in res.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'image' and b.get('data'):
            try:
                out.append(decode_image(b['data']))
            except Exception as e:  # pragma: no cover
                log('image decode failed', repr(e))
    return out


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (k,))
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 64 and obj and isinstance(obj[0], (int, float, list)):
            return  # image-like arrays: not state
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict):
            if p not in obj:
                return None
            obj = obj[p]
        elif isinstance(obj, (list, tuple)):
            if not isinstance(p, int) or p >= len(obj):
                return None
            obj = obj[p]
        else:
            return None
    return obj


def numeric_list(v):
    if isinstance(v, (list, tuple)) and 3 <= len(v) <= 64 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    if isinstance(v, dict):
        ks = {str(k).lower(): k for k in v}
        if all(c in ks for c in ('x', 'y', 'z')):
            try:
                return [float(v[ks['x']]), float(v[ks['y']]), float(v[ks['z']])]
            except Exception:
                return None
    return None


def path_str(path):
    return '/'.join(str(p) for p in path).lower()


def find_bool(j, names):
    for path, v in walk(j):
        if path and isinstance(path[-1], str) and path[-1].lower() in names and isinstance(v, bool):
            return v
    return None


def find_instruction(j):
    best = None
    for path, v in walk(j):
        if isinstance(v, str) and 'button' in v.lower() and ('time' in v.lower() or 'cube' in v.lower()):
            if best is None or len(v) < len(best):
                best = v
    return best


def parse_N(text):
    if not text:
        return None
    t = text.lower()
    m = re.search(r'for the (\w+) time', t)
    if m:
        w = m.group(1)
        if w in ORDINALS:
            return ORDINALS[w]
        m2 = re.match(r'(\d+)', w)
        if m2:
            return int(m2.group(1))
    for w, n in ORDINALS.items():
        if re.search(r'\b' + w + r'\b', t):
            return n
    m = re.search(r'(\d+)(st|nd|rd|th)\b', t)
    if m:
        return int(m.group(1))
    return None


# ----------------------------------------------------------------------------- robot wrapper
FLIPS = (0, 1, 2, 3)


def apply_flip(im, f):
    if im is None or f == 0:
        return im
    if f == 1:
        return np.ascontiguousarray(im[::-1])
    if f == 2:
        return np.ascontiguousarray(im[:, ::-1])
    return np.ascontiguousarray(im[::-1, ::-1])


def resize_to(im, hw):
    if im.shape[:2] == tuple(hw):
        return im
    try:
        from PIL import Image
        return np.array(Image.fromarray(np.ascontiguousarray(im)).resize((hw[1], hw[0]), Image.BILINEAR))
    except Exception:
        ys = (np.arange(hw[0]) * im.shape[0] / hw[0]).astype(int)
        xs = (np.arange(hw[1]) * im.shape[1] / hw[1]).astype(int)
        return im[ys][:, xs]


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.t = 0                 # native steps executed by this controller
        self.tcp = None
        self.fingers = None
        self.tcp_path = None
        self.tcp_off = 0
        self.tcp_bias = np.zeros(3)
        self.front = None
        self.wrist = None
        self.ended = False
        self.complete = None
        self.last_json = {}
        self.bg = P.load_bg()
        self.flip = None
        self.wrist_idx = None
        self.n_rgb = None
        try:
            self.wrist_ref = np.load(os.path.join(HERE, 'wrist_ref.npy')).astype(np.int16)
        except Exception:
            self.wrist_ref = None
        self.n_calls = 0
        self.dead_reckon = False
        self.dead_reckon_forced = False

    # -- state extraction
    def locate_tcp(self, j):
        """Find the numeric triple matching the demo initial TCP (-0.06, 0, 0.521)."""
        cands = []
        for path, v in walk(j):
            nl = numeric_list(v)
            if nl is None:
                continue
            ps = path_str(path)
            for off in range(0, len(nl) - 2):
                tri = np.array(nl[off:off + 3])
                err = np.abs(tri - DEMO_TCP0)
                bonus = 0.0
                for kw in ('tcp', 'eef', 'ee_', 'pose', 'pos', 'state', 'proprio'):
                    if kw in ps:
                        bonus -= 0.001
                if err.max() < 0.03:
                    cands.append((err.max() + bonus + 0.0001 * off, path, off, np.zeros(3)))
                elif err[0] < 0.03 and err[1] < 0.03 and 0.2 < tri[2] < 0.9 and \
                        any(k in ps for k in KEYS_STATE):
                    cands.append((0.5 + err[:2].max() + bonus, path, off,
                                  np.array([0.0, 0.0, tri[2] - DEMO_TCP0[2]])))
                elif err[1] < 0.03 and err[2] < 0.03 and -1.5 < tri[0] < 1.5 and \
                        any(k in ps for k in KEYS_STATE):
                    cands.append((0.8 + err[1:].max() + bonus, path, off,
                                  np.array([tri[0] - DEMO_TCP0[0], 0.0, 0.0])))
        if not cands:
            return False
        cands.sort(key=lambda c: c[0])
        _, self.tcp_path, self.tcp_off, self.tcp_bias = cands[0]
        log('tcp located at', self.tcp_path, 'offset', self.tcp_off, 'bias', self.tcp_bias,
            'n_cands', len(cands))
        return True

    def read_state(self, j):
        if self.tcp_path is None:
            return None, None
        v = numeric_list(get_path(j, self.tcp_path))
        if v is None or len(v) < self.tcp_off + 3:
            return None, None
        tcp = np.array(v[self.tcp_off:self.tcp_off + 3]) - self.tcp_bias
        fing = None
        if len(v) >= self.tcp_off + 8:
            f = np.array(v[self.tcp_off + 6:self.tcp_off + 8])
            if np.all(np.abs(f) < 0.1):
                fing = f
        return tcp, fing

    def ingest(self, res):
        j = reply_json(res)
        self.last_json = j
        ims = reply_images(res)
        self.classify_images(ims)
        e = find_bool(j, {'episode_ended', 'ended', 'done'})
        if e:
            self.ended = True
        c = find_bool(j, {'task_complete', 'success'})
        if c is not None:
            self.complete = c
        tcp, fing = (None, None) if self.dead_reckon_forced else self.read_state(j)
        if fing is not None:
            self.fingers = fing
        return j, tcp, len(ims)

    def classify_images(self, ims):
        rgbs = [im[..., :3] for im in ims
                if im.ndim == 3 and im.shape[2] >= 3 and im.dtype == np.uint8]
        if not rgbs:
            return
        if self.bg is not None:
            rgbs = [resize_to(im, self.bg.shape[:2]) for im in rgbs]
        fi = None
        if self.bg is not None:
            flips = FLIPS if self.flip is None else (self.flip,)
            best = None
            for i, im in enumerate(rgbs):
                if im.shape[:2] != self.bg.shape[:2]:
                    continue
                for f in flips:
                    d = np.abs(apply_flip(im, f).astype(np.int16) - self.bg).max(-1)
                    fr = float((d > P.FG_THRESH).mean())
                    if best is None or fr < best[0]:
                        best = (fr, i, f)
            if best is not None and best[0] < 0.35:
                fi = best[1]
                if self.flip is None:
                    self.flip = best[2]
                    log('front image: index %d of %d rgb, flip %d, fg frac %.3f' % (
                        best[1], len(rgbs), best[2], best[0]))
        if fi is None:
            fi = 0
        f = self.flip or 0
        self.front = apply_flip(rgbs[fi], f)
        rest = [apply_flip(im, f) for k, im in enumerate(rgbs) if k != fi]
        if not rest:
            return
        if len(rest) == 1:
            self.wrist = rest[0]
            return
        if self.wrist_idx is not None and self.n_rgb == len(rgbs) and self.wrist_idx < len(rest):
            self.wrist = rest[self.wrist_idx]
            return
        ref = self.wrist if self.wrist is not None else None
        if ref is None and self.wrist_ref is not None:
            ref = self.wrist_ref
        if ref is None:
            self.wrist_idx, self.n_rgb = 0, len(rgbs)
            self.wrist = rest[0]
            return
        sc = []
        for im in rest:
            if im.shape != ref.shape:
                sc.append(1e9)
            else:
                sc.append(float(np.abs(im.astype(np.int16) - ref).mean()))
        k = int(np.argmin(sc))
        self.wrist_idx, self.n_rgb = k, len(rgbs)
        self.wrist = rest[k]
        log('wrist image chosen: rest index %d scores %s' % (k, [round(s, 1) for s in sc]))

    def observe(self):
        res = self.ctx.call(OBS_TOOL)
        self.n_calls += 1
        j, tcp, nim = self.ingest(res)
        if tcp is not None:
            self.tcp = tcp
        return j

    def step(self, row):
        row = [float(max(-1.0, min(1.0, x))) for x in row]
        prev_tcp = None if self.tcp is None else self.tcp.copy()
        res = self.ctx.call(STEP_TOOL, actions=[row])
        self.n_calls += 1
        self.t += 1
        j, tcp, nim = self.ingest(res)
        if (tcp is None or nim == 0) and not self.ended:
            try:
                j2 = self.observe()
                tcp = None if self.dead_reckon_forced else self.read_state(j2)[0]
            except Exception as e:
                log('observe after step failed', repr(e))
        if tcp is not None:
            self.tcp = tcp
            self.dead_reckon = False
        elif prev_tcp is not None:
            self.tcp = prev_tcp + np.array(row[:3]) * POS_SCALE * 0.4
            self.dead_reckon = True
        return j


# ----------------------------------------------------------------------------- helpers
def gripper_spread(wrist):
    """5-95 percentile spread of dark pixel columns in the bottom of the wrist image.
    Demos: open ~185 px, closed ~33 px."""
    if wrist is None or wrist.ndim != 3:
        return None
    h = wrist.shape[0]
    sub = wrist[int(h * 150 / 256):].astype(np.int16)
    dark = sub.max(-1) < 60
    ys, xs = np.nonzero(dark)
    if len(xs) < 200:
        return None
    p5, p95 = np.percentile(xs, [5, 95])
    return float(p95 - p5) * 256.0 / wrist.shape[1]


def pctrl(goal, pos, vmax=VMAX, kp=KP):
    d = (np.asarray(goal, float) - np.asarray(pos, float)) * kp / POS_SCALE
    n = np.max(np.abs(d))
    if n > vmax:
        d = d * (vmax / n)
    return d


def drops_from_profile(cal_prof, cal_z0):
    """Free-air drop after k rows from rest, k = 1..; None if unusable."""
    if not cal_prof or cal_z0 is None:
        return None
    D = [cal_z0 - z for z in cal_prof]
    if D[-1] < 0.01 or any(D[i + 1] < D[i] - 1e-4 for i in range(len(D) - 1)):
        return None
    return D


def drop_k(D, k):
    if k <= 0:
        return 0.0
    if k <= len(D):
        return D[k - 1]
    inc = D[-1] - (D[-2] if len(D) >= 2 else 0.0)
    return D[-1] + (k - len(D)) * max(inc, 0.003)


def choose_hover(D):
    """Hover height and press latency k: after k-1 rows still >= Z_TRIG+margin, after k rows
    <= Z_TRIG-margin (free-air profile from rest)."""
    best = None
    for k in (1, 2, 3, 4):
        lo = Z_TRIG + TRIG_MARGIN + drop_k(D, k - 1)
        hi = Z_TRIG - TRIG_MARGIN + drop_k(D, k)
        w = hi - lo
        zc = 0.5 * (lo + hi)
        if w < 0.002 or not (Z_HOVER_MIN <= zc <= Z_HOVER_MAX):
            continue
        score = min(w, 0.012) - 0.0015 * abs(k - 2)
        if best is None or score > best[0]:
            best = (score, k, zc, w)
    if best is None:
        return None
    return best[1], best[2], best[3]


def k_for(z, D):
    """Rows from rest at height z until the free-air profile is below Z_TRIG."""
    for k in range(1, 12):
        if z - drop_k(D, k) <= Z_TRIG:
            return k
    return 12


def straight_eta(trk, txy, t):
    """Constant-speed straight-line arrival estimate from the last few detections."""
    if len(trk.ts) < 4 or trk.ts[-1] < t - 1:
        return None
    ts = np.array(trk.ts[-4:], float)
    xy = np.array(trk.xys[-4:], float)
    if ts[-1] - ts[0] > 5:
        return None
    v = (xy[-1] - xy[0]) / (ts[-1] - ts[0])
    sp = np.linalg.norm(v)
    rel = np.asarray(txy) - xy[-1]
    if sp < 1e-3:
        return None
    along = float(rel @ v) / sp
    if along <= 0:
        return None
    return float(ts[-1] + along / sp), float(np.linalg.norm(rel))


def cube_moving(trk, t_from):
    if t_from is None:
        return None
    pts = [(t, xy) for t, xy in zip(trk.ts, trk.xys) if t > t_from + 3]
    if len(pts) < 3:
        return None
    xy = np.array([p[1] for p in pts])
    return bool(np.ptp(xy, 0).max() > 0.01)


def idle(rb, n, grip=1.0):
    for _ in range(n):
        if rb.ended:
            break
        try:
            rb.step([0.0] * 6 + [grip])
        except Exception:
            break


# ----------------------------------------------------------------------------- main
def main(ctx):
    t_wall0 = time.time()
    log('=' * 20, VERSION, 'start', time.strftime('%H:%M:%S'))
    try:
        run(ctx, t_wall0)
    except Exception:
        log('FATAL', traceback.format_exc())
    log('end; wall %.1fs' % (time.time() - t_wall0))


def adapt_background(rb, frame0):
    bg = rb.bg
    if bg is None:
        return None
    fgfrac = float((np.abs(frame0.astype(np.int16) - bg).max(-1) > P.FG_THRESH).mean())
    log('foreground fraction vs bundled bg: %.4f (demos ~0.01)' % fgfrac)
    diff = frame0.astype(np.int16) - bg
    off = np.median(diff.reshape(-1, 3), 0)
    if np.abs(off).max() >= 2:
        bg = np.clip(bg + off.astype(np.int16), 0, 255).astype(np.int16)
        rb.bg = bg
        diff = frame0.astype(np.int16) - bg
        log('bg offset applied', off)
    mad = float(np.median(np.abs(diff - np.median(diff))))
    P.FG_THRESH = int(max(25, min(60, 8 * mad + 10)))
    fgfrac = float((np.abs(diff).max(-1) > P.FG_THRESH).mean())
    log('bg mad %.2f -> FG_THRESH %d, fg fraction %.4f' % (mad, P.FG_THRESH, fgfrac))
    if fgfrac > 0.2:
        log('WARNING: background mismatch (fg %.3f)' % fgfrac)
    return bg


def run(ctx, t_wall0):
    rb = Robot(ctx)
    K, E = P.load_calib()
    try:
        st = reply_json(ctx.call(STATUS_TOOL))
        log('plus_status:', json.dumps(st)[:3000])
    except Exception as e:
        st = {}
        log('plus_status failed', repr(e))
    j0 = rb.observe()
    try:
        log('observe0 json:', json.dumps(j0)[:4000])
    except Exception:
        pass
    if not rb.locate_tcp(j0):
        log('WARNING: tcp not located in observation; trying status')
        if rb.locate_tcp(st):
            rb.tcp = rb.read_state(st)[0]
    else:
        rb.tcp, rb.fingers = rb.read_state(j0)
    if rb.tcp is None:
        rb.tcp = DEMO_TCP0.copy()
        rb.dead_reckon = True
        log('WARNING: tcp unknown -> dead reckoning from demo initial pose')
    log('tcp0', rb.tcp, 'fingers0', rb.fingers)
    instr = find_instruction(j0) or find_instruction(st)
    N = parse_N(instr)
    log('instruction:', instr, '-> N =', N)
    if N is None:
        N = DEFAULT_N
    if rb.front is None:
        log('no front image; abort to idle')
        return idle(rb, 20)

    frame0 = rb.front.copy()
    try:
        bg = adapt_background(rb, frame0)
    except Exception:
        log('bg adapt error', traceback.format_exc())
        bg = rb.bg
    if bg is None:
        bg = np.zeros_like(frame0, dtype=np.int16)
    static = None
    try:
        static = P2.find_static2(frame0, bg, K, E)
    except Exception:
        log('static detect error', traceback.format_exc())
    # retry on the next frames if needed (no motion yet)
    tries = 0
    while (not static or not static.get('ok')) and tries < 3 and not rb.ended:
        log('static detection failed:', None if not static else static.get('notes'))
        rb.step([0.0] * 6 + [1.0])
        tries += 1
        try:
            static = P2.find_static2(rb.front, bg, K, E)
        except Exception:
            static = None
    if not static or not static.get('ok'):
        log('static detection failed permanently; idle')
        return idle(rb, 20)
    bxy = np.asarray(static['button_xy'], float)
    txy = np.asarray(static['target_xy'], float)
    log('button xy', np.round(bxy, 4), 'px', static.get('button_px'), 'target xy', np.round(txy, 4),
        'px', static.get('target_px'), 'merged', static.get('merged'))
    trk = P2.CubeTracker(K, E, bg, static, rb.front)
    trk.update(rb.t, rb.front, rb.tcp)

    # --- control state
    grip = 1.0                # tool doc: +1 closes; verified below
    grip_stage = 0
    fing0 = None if rb.fingers is None else rb.fingers.copy()
    spread0 = gripper_spread(rb.wrist)
    log('gripper t0: fingers %s spread %s' % (fing0, spread0))
    phase = 'APPROACH'
    ph_t0 = rb.t
    settle_cnt = 0
    cal_z0 = None
    cal_prof = []
    D = None
    k_press = None
    z_hover = Z_HOVER_DEFAULT
    N_target = N
    presses = 0
    press_z = []
    press_rows = 0
    t_press_start = None
    t_trig = None
    pred_at_press = None
    n_err = 0
    n_step_err = 0
    last_pred = (None, None)
    last_m = -1
    m = 0
    cN, how = None, None
    hist = []

    while not rb.ended and (time.time() - t_wall0) < WALL_LIMIT:
        try:
            t = rb.t
            tcp = rb.tcp.copy()
            row = [0.0] * 6 + [grip]
            # ---- prediction of the target crossing
            pred = None
            try:
                pred = T2.predict_mirror_c(trk.ts, trk.xys, txy, t)
            except Exception:
                log('predict error', traceback.format_exc())
            m = pred['m'] if pred else 0
            if pred and m != last_m:
                log('t=%d crossings now %d: %s (a_half=%s)' % (
                    t, m, [round(c, 2) for c in pred['cross']],
                    None if pred['a_half'] is None else round(pred['a_half'], 3)))
                last_m = m
            if presses == 0 and m >= N_target:
                log('t=%d WARNING: %d crossings observed >= target %d without a press -> retarget %d'
                    % (t, m, N_target, m + 1))
                N_target = m + 1
            cN = None
            how = None
            if pred and m == N_target - 1:
                if pred['method'] == 'mirror-c' and pred['n_used'] >= 2:
                    cN, how = pred['c_next'], 'mirror-c'
                elif pred['method'] == 'same-rate':
                    cN, how = pred['c_next'], 'same-rate'   # informational only (no press)
            elif pred and N_target == 1 and m == 0:
                se = straight_eta(trk, txy, t)
                if se is not None and se[1] < 0.15:
                    cN, how = se[0], 'straight'
            last_pred = (cN, how)

            # ---- gripper sign check (finger state primary, wrist image secondary)
            if grip_stage in (0, 1) and t >= (12 if grip_stage == 0 else 24):
                f = rb.fingers
                sp = gripper_spread(rb.wrist)
                is_open = None
                if f is not None and fing0 is not None and np.mean(fing0) > 0.02:
                    is_open = bool(np.mean(f) > 0.6 * np.mean(fing0))
                elif sp is not None and spread0 is not None and spread0 > 150:
                    is_open = bool(sp > 120)
                log('t=%d gripper check %d: fingers %s spread %s grip %+.0f -> open=%s' % (
                    t, grip_stage, f, sp, grip, is_open))
                if grip_stage == 0:
                    if is_open:
                        grip = -grip
                        log('gripper still open -> flip sign to %+.0f' % grip)
                    grip_stage = 1 if is_open else 2
                else:
                    if is_open:
                        grip = 1.0
                        log('both signs leave the gripper open: revert to tool-doc +1')
                    grip_stage = 2
            row[6] = grip

            # ---- press decision (any pre-press phase; HOVER is the normal case)
            if phase in ('APPROACH', 'CAL_DESC', 'HOVER') and cN is not None and \
                    how in ('mirror-c', 'straight'):
                Dp = D if D else [0.02, 0.04, 0.06]
                k = k_for(tcp[2], Dp)
                xy_ok = np.linalg.norm(tcp[:2] - bxy) < XY_PRESS_TOL
                if phase == 'HOVER' and t % 5 == 0:
                    log('t=%d hover tcp=%s cN=%.2f (%s) k=%d m=%d' % (
                        t, np.round(tcp, 4), cN, how, k, m))
                if xy_ok and t + k >= cN - PRESS_LEAD:
                    if t + k > cN + 1.5:
                        if t % 5 == 0:
                            log('t=%d press too late for c=%.2f (k=%d, z=%.3f)' % (t, cN, k, tcp[2]))
                    else:
                        se = straight_eta(trk, txy, t)
                        log('t=%d PRESS start from %s: cN=%.2f (%s, r=%s n=%s) straight=%s k=%d tcp=%s m=%d cross=%s' % (
                            t, phase, cN, how, None if not pred or pred['r'] is None else round(pred['r'], 3),
                            None if not pred else pred['n_used'],
                            None if se is None else (round(se[0], 2), round(se[1], 3)), k,
                            np.round(tcp, 4), m, [round(c, 2) for c in pred['cross']]))
                        phase, ph_t0 = 'PRESS', t
                        t_press_start = t
                        pred_at_press = (cN, how, k)
                        press_rows = 0
                        press_z = [tcp[2]]
                        presses += 1

            if phase == 'APPROACH':
                goal = np.array([bxy[0], bxy[1], Z_CAL])
                row[:3] = list(pctrl(goal, tcp))
                err = np.linalg.norm(goal - tcp)
                settle_cnt = settle_cnt + 1 if err < 0.006 else 0
                if settle_cnt >= 2 or t - ph_t0 > 80:
                    short = (m == N_target - 1 and cN is not None and cN - t < 14)
                    log('t=%d APPROACH done err=%.4f tcp=%s cN=%s short=%s' % (
                        t, err, np.round(tcp, 4), last_pred, short))
                    if short:
                        phase, ph_t0, settle_cnt = 'HOVER', t, 0
                        z_hover = Z_HOVER_DEFAULT
                        row[:3] = list(pctrl([bxy[0], bxy[1], z_hover], tcp))
                    else:
                        phase, ph_t0, settle_cnt = 'CAL_DESC', t, 0
                        cal_z0 = tcp[2]
                        cal_prof = []
                        row[:3] = list(pctrl([bxy[0], bxy[1], tcp[2]], tcp))
                        row[2] = -PRESS_ROW
            elif phase == 'CAL_DESC':
                row[:3] = list(pctrl([bxy[0], bxy[1], tcp[2]], tcp))
                row[2] = -PRESS_ROW
                if len(cal_prof) >= CAL_ROWS:
                    D = drops_from_profile(cal_prof, cal_z0)
                    ch = choose_hover(D) if D else None
                    if ch is not None:
                        k_press, z_hover, w = ch
                    else:
                        D = None
                        k_press, z_hover, w = None, Z_HOVER_DEFAULT, 0
                    log('t=%d CAL drops %s -> hover z %.4f k %s window %.4f' % (
                        t, None if not cal_prof else [round(cal_z0 - z, 4) for z in cal_prof],
                        z_hover, k_press, w))
                    phase, ph_t0, settle_cnt = 'HOVER', t, 0
                    row[:3] = list(pctrl([bxy[0], bxy[1], z_hover], tcp))
            elif phase == 'HOVER':
                goal = np.array([bxy[0], bxy[1], z_hover])
                row[:3] = list(pctrl(goal, tcp))
            if phase == 'PRESS':
                dxy = pctrl([bxy[0], bxy[1], tcp[2]], tcp)
                row[:3] = [dxy[0], dxy[1], -PRESS_ROW]
                stalled = len(press_z) >= 3 and (press_z[-2] - press_z[-1]) < 0.001 and tcp[2] < 0.05
                if press_rows > 0 and (tcp[2] <= Z_TRIG - 0.004 or stalled or press_rows >= 8
                                       or rb.complete):
                    log('t=%d PRESS end rows=%d z=%s stalled=%s complete=%s' % (
                        t, press_rows, [round(z, 4) for z in press_z], stalled, rb.complete))
                    phase, ph_t0 = 'HOLD', t
                    row[:3] = [dxy[0], dxy[1], -HOLD_ROW]
                else:
                    press_rows += 1
            elif phase == 'HOLD':
                dxy = pctrl([bxy[0], bxy[1], tcp[2]], tcp, vmax=0.3)
                row[:3] = [dxy[0], dxy[1], -HOLD_ROW]
                if t - ph_t0 >= HOLD_STEPS:
                    moving = cube_moving(trk, t_press_start + 2 if t_press_start is not None else None)
                    log('t=%d VERIFY (pressed) cube moving after press: %s complete=%s tcp=%s' % (
                        t, moving, rb.complete, np.round(tcp, 4)))
                    if moving and not rb.complete and presses < 3:
                        N_target = m + 1
                        log('press did not stop the cube -> lift, re-press at crossing #%d' % N_target)
                        phase, ph_t0 = 'HOVER', t
                    else:
                        phase, ph_t0 = 'IDLE', t
            elif phase == 'IDLE':
                # keep the button held down (success may be judged while pressed)
                dxy = pctrl([bxy[0], bxy[1], tcp[2]], tcp, vmax=0.3)
                row[:3] = [dxy[0], dxy[1], -HOLD_ROW]
                if t - ph_t0 >= IDLE_STEPS:
                    log('t=%d idle done (button held); returning' % t)
                    break
        except Exception:
            log('decision error', traceback.format_exc())
            t = rb.t
            tcp = rb.tcp.copy()
            row = [0.0] * 6 + [grip]
            n_err += 1
            if n_err > 50:
                log('too many decision errors; stop')
                break
        # ---- execute one step
        try:
            rb.step(row)
        except Exception as e:
            log('t=%d step error %r' % (t, e))
            n_step_err += 1
            if n_step_err >= 6:
                log('too many consecutive step errors; stop')
                break
            try:
                rb.observe()
            except Exception:
                pass
            time.sleep(0.2)
            continue
        n_step_err = 0
        if phase == 'CAL_DESC':
            cal_prof.append(rb.tcp[2])
        if phase == 'PRESS':
            press_z.append(rb.tcp[2])
            if t_trig is None and rb.tcp[2] <= Z_TRIG:
                t_trig = rb.t
                log('t=%d tcp z %.4f <= Z_TRIG (aim %s)' % (rb.t, rb.tcp[2], pred_at_press))
        try:
            c = trk.update(rb.t, rb.front, rb.tcp)
        except Exception:
            c = None
            log('track error', traceback.format_exc())
        try:
            if not trk.refreshed and rb.t <= 12:
                s2 = P2.find_static2(rb.front, bg, K, E)
                if s2.get('ok') and not s2.get('merged') and \
                        np.linalg.norm(np.asarray(s2['target_xy']) - txy) < 0.02:
                    if trk.refresh_static(rb.front, s2):
                        log('t=%d target patch refreshed (target xy %s)' % (
                            rb.t, np.round(s2['target_xy'], 4)))
        except Exception:
            log('refresh error', traceback.format_exc())
        try:
            hist.append(dict(t=rb.t, ph=phase, tcp=[round(float(x), 4) for x in rb.tcp],
                             row=[round(float(x), 3) for x in row],
                             cube=None if c is None else [round(float(x), 4) for x in c['xy']],
                             cN=None if last_pred[0] is None else round(float(last_pred[0]), 2),
                             how=last_pred[1], m=m, complete=rb.complete))
            if rb.t % 10 == 0 or phase in ('PRESS', 'HOLD', 'CAL_DESC'):
                log('t=%d ph=%s tcp=%s row=%s cube=%s cN=%s m=%d dr=%s compl=%s' % (
                    rb.t, phase, np.round(rb.tcp, 4), np.round(row, 2),
                    None if c is None else np.round(c['xy'], 3), last_pred, m, rb.dead_reckon,
                    rb.complete))
        except Exception:
            log('bookkeeping error', traceback.format_exc())
    log('loop exit: t=%d ended=%s complete=%s phase=%s presses=%d t_trig=%s aim=%s' % (
        rb.t, rb.ended, rb.complete, phase, presses, t_trig, pred_at_press))
    try:
        with open(os.path.join(OUT_DIR, 'stopcube_track.json'), 'w') as fh:
            json.dump(dict(ts=[float(x) for x in trk.ts], xys=[list(map(float, x)) for x in trk.xys],
                           bxy=bxy.tolist(), txy=txy.tolist(), N=N, hist=hist,
                           cal=[float(z) for z in cal_prof], t_trig=t_trig,
                           aim=None if pred_at_press is None else list(map(str, pred_at_press))), fh)
    except Exception:
        log('track dump failed', traceback.format_exc())
