"""T10_PourWineMugTwice controller: nearest-demo action replay.

Built offline (0 simulator attempts available) from 50 expert demonstrations.

Why replay: the demos were recorded by sending their action rows through the same
robot.step API; the host targets "measured pose + scaled delta" each step, the initial
arm pose is identical in all demos, and layouts vary only ~+-5 mm (bottle and mug).
So replaying the actions of the demo whose frame-0 layout best matches the live
scene reproduces a proven trajectory with ~2 mm mean / 6 mm max layout residual
(leave-one-out over the demos, experiments/build_data.py and memory/PROGRESS.md).

Steps / transitions:
  PERCEIVE  arena_observe -> decode images -> identify agentview by thumbnail match
            -> nearest demo by bottle+mug crop SSD.   any failure -> MEDOID demo.
  REPLAY    send the chosen demo's rows in chunks; stop when episode_ended/task_complete.
  HOLD      hold the second pour pose (gripper closed) for HOLD_STEPS.
  EXTRA     up to EXTRA_CYCLES of [un-pour rotation, pour rotation, hold]; then return.
Never crashes: every MCP call is wrapped; 3 consecutive failures end the run.
"""
import base64
import io
import json
import os
import struct
import time
import traceback
import zlib

VERSION = "pourwine-v1"
CHUNK = 20                 # rows per arena_step call
HOLD_STEPS = 40            # hold after replay before extra pour cycles
EXTRA_CYCLES = 4
EXTRA_HOLD = 40
WALL_BUDGET_S = 3900.0     # episode wall limit is 4500 s incl. startup
AGENT_MAD_ACCEPT = 12.0    # demos: <=0.3 between layouts; flips/wrist >= 27
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = "/workspace/output/pourwine_log.txt"
T0 = time.monotonic()


def log(*parts):
    msg = "[%s %.1fs] " % (VERSION, time.monotonic() - T0) + " ".join(str(p) for p in parts)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as fh:
            fh.write(msg + "\n")
    except Exception:
        pass


# ----------------------------------------------------------------- reply parsing
def reply_meta(reply):
    """JSON metadata from the first parsable text block (or {})."""
    try:
        for b in reply.get("content", []) or []:
            if isinstance(b, dict) and b.get("type") == "text":
                try:
                    m = json.loads(b.get("text", ""))
                    if isinstance(m, dict):
                        return m
                except Exception:
                    continue
        sc = reply.get("structuredContent")
        if isinstance(sc, dict):
            return sc
    except Exception:
        pass
    return {}


def _find_keys(obj, names, out, depth=0):
    if depth > 6:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in names:
                out.append((k, v))
            _find_keys(v, names, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:50]:
            _find_keys(v, names, out, depth + 1)


def is_ended(meta):
    found = []
    _find_keys(meta, ("episode_ended", "task_complete"), found)
    return any(v is True for _, v in found), found


# ----------------------------------------------------------------- image decoding
def _png_decode_stdlib(data):
    """Minimal PNG decoder (8-bit, non-interlaced, gray/RGB/RGBA) -> (w, h, rgb bytes)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos, idat, w = 8, [], None
    while pos < len(data):
        ln, typ = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", chunk)
            if bd != 8 or il != 0 or ct not in (0, 2, 6):
                raise ValueError("unsupported png %s %s %s" % (bd, ct, il))
            bpp = {0: 1, 2: 3, 6: 4}[ct]
        elif typ == b"IDAT":
            idat.append(chunk)
        elif typ == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    out = bytearray(w * h * 3)
    prev = bytearray(stride)
    p = 0
    for y in range(h):
        ft = raw[p]; p += 1
        line = bytearray(raw[p:p + stride]); p += stride
        if ft == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ft == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ft == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif ft == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        prev = line
        o = y * w * 3
        if bpp == 3:
            out[o:o + w * 3] = line
        else:
            for x in range(w):
                if bpp == 1:
                    g = line[x]; out[o + 3 * x:o + 3 * x + 3] = bytes((g, g, g))
                else:
                    out[o + 3 * x:o + 3 * x + 3] = line[4 * x:4 * x + 3]
    return w, h, bytes(out)


def decode_image(data):
    """bytes -> (w, h, rgb bytes) or None (non-8-bit images such as depth are skipped)."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "P", "L"):
            return None
        im = im.convert("RGB")
        return im.size[0], im.size[1], im.tobytes()
    except ImportError:
        pass
    except Exception:
        return None
    try:
        return _png_decode_stdlib(data)
    except Exception:
        return None


def _strings(obj, out, depth=0):
    if depth > 6:
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _strings(v, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:100]:
            _strings(v, out, depth + 1)
    elif isinstance(obj, str) and len(obj) < 512:
        out.append(obj)


def candidate_images(reply, meta):
    """All decodable RGB images in the reply: image blocks, embedded resources, png paths."""
    cands = []
    for b in reply.get("content", []) or []:
        if not isinstance(b, dict):
            continue
        data = None
        if b.get("type") == "image" and isinstance(b.get("data"), str):
            data = b["data"]
        elif b.get("type") == "resource" and isinstance(b.get("resource"), dict):
            data = b["resource"].get("blob")
        if data:
            try:
                img = decode_image(base64.b64decode(data))
                if img:
                    cands.append(("block", img))
            except Exception:
                pass
    if not cands:
        strs = []
        _strings(meta, strs)
        for s in strs:
            if s.lower().endswith(".png") and "depth" not in s.lower():
                for p in (s, os.path.join("/workspace", s)):
                    try:
                        if os.path.isfile(p):
                            with open(p, "rb") as fh:
                                img = decode_image(fh.read())
                            if img:
                                cands.append((s, img))
                            break
                    except Exception:
                        pass
    return cands


def to256(img):
    w, h, px = img
    if w == 256 and h == 256:
        return px
    out = bytearray(256 * 256 * 3)
    for y in range(256):
        sy = min(h - 1, y * h // 256)
        for x in range(256):
            sx = min(w - 1, x * w // 256)
            s = 3 * (sy * w + sx)
            out[3 * (y * 256 + x):3 * (y * 256 + x) + 3] = px[s:s + 3]
    return bytes(out)


def transform(px, kind):
    """px: 256x256 rgb bytes. kind in id, ud, lr, rot180."""
    if kind == "id":
        return px
    rows = [px[768 * y:768 * (y + 1)] for y in range(256)]
    if kind in ("ud", "rot180"):
        rows = rows[::-1]
    if kind in ("lr", "rot180"):
        nr = []
        for r in rows:
            pix = [r[3 * x:3 * x + 3] for x in range(256)]
            nr.append(b"".join(pix[::-1]))
        rows = nr
    return b"".join(rows)


def thumb(px):
    t = [[0.0] * 32 for _ in range(32)]
    for y in range(256):
        ty = y >> 3
        row = px[768 * y:768 * (y + 1)]
        tr = t[ty]
        for x in range(256):
            tr[x >> 3] += row[3 * x] + row[3 * x + 1] + row[3 * x + 2]
    return [[v / (64 * 3) for v in r] for r in t]


def mad(a, b):
    return sum(abs(a[i][j] - b[i][j]) for i in range(32) for j in range(32)) / 1024.0


def crop(px, c):
    r0, r1, c0, c1 = c
    return b"".join(px[768 * y + 3 * c0:768 * y + 3 * c1] for y in range(r0, r1))


# ----------------------------------------------------------------- decision
def load_data():
    with open(os.path.join(HERE, "data", "demos.json")) as fh:
        return json.load(fh)


def find_agentview(cands, data):
    """Return (px, how, mad) of the candidate best matching the agentview reference."""
    best = None
    for name, img in cands:
        try:
            px0 = to256(img)
        except Exception:
            continue
        for kind in ("id", "ud", "lr", "rot180"):
            try:
                px = transform(px0, kind)
                th = thumb(px)
                ma = mad(th, data["agent_thumb"])
                mw = mad(th, data["wrist_thumb"])
            except Exception:
                continue
            if ma < mw and (best is None or ma < best[2]):
                best = (px, "%s/%s" % (name, kind), ma)
    return best


def choose_demo(px, data):
    """Nearest demo by normalised SSD of bottle and mug crops."""
    demos = data["demos"]
    totals = [0.0] * len(demos)
    for key, cbox in (("bottle", data["bottle_crop"]), ("mug", data["mug_crop"])):
        live = crop(px, cbox)
        ssd = []
        for d in demos:
            ref = d[key]
            s = 0
            for i in range(len(ref)):
                e = live[i] - ref[i]
                s += e * e
            ssd.append(float(s))
        med = sorted(ssd)[len(ssd) // 2] or 1.0
        for i, s in enumerate(ssd):
            totals[i] += s / med
    k = min(range(len(demos)), key=lambda i: totals[i])
    return k, totals[k], sorted(totals)[:3]


# ----------------------------------------------------------------- execution
class Runner:
    def __init__(self, ctx):
        self.ctx = ctx
        self.fails = 0
        self.steps = 0
        self.done = False

    def step(self, rows):
        """Send rows in chunks; returns False once the episode is over or calls keep failing."""
        i = 0
        while i < len(rows) and not self.done:
            if time.monotonic() - T0 > WALL_BUDGET_S:
                log("wall budget reached; stopping")
                self.done = True
                break
            chunk = [[max(-1.0, min(1.0, float(v))) for v in r] for r in rows[i:i + CHUNK]]
            try:
                reply = self.ctx.call("arena_step", actions=chunk)
                self.fails = 0
            except Exception as exc:
                self.fails += 1
                log("arena_step failed (%d): %s" % (self.fails, str(exc)[:300]))
                if self.fails >= 3 or self._check_ended_via_observe():
                    self.done = True
                    break
                time.sleep(1.0)
                continue  # retry the same chunk
            i += len(chunk)
            self.steps += len(chunk)
            meta = reply_meta(reply)
            ended, found = is_ended(meta)
            if ended:
                log("episode ended after %d steps: %s" % (self.steps, found))
                self.done = True
        return not self.done

    def _check_ended_via_observe(self):
        try:
            meta = reply_meta(self.ctx.call("arena_observe"))
            ended, found = is_ended(meta)
            log("observe after failure: ended=%s %s" % (ended, found))
            return ended
        except Exception as exc:
            log("observe after failure also failed: %s" % str(exc)[:200])
            return False


def main(ctx):
    log("start")
    try:
        data = load_data()
    except Exception:
        log("FATAL cannot load data", traceback.format_exc())
        return
    k = int(data.get("medoid", 0))
    why = "medoid default"
    try:
        reply = ctx.call("arena_observe")
        meta = reply_meta(reply)
        log("observe meta keys:", list(meta.keys())[:30])
        try:
            log("observe meta:", json.dumps(meta)[:1500])
        except Exception:
            pass
        cands = candidate_images(reply, meta)
        log("decoded images:", [(n, im[0], im[1]) for n, im in cands])
        av = find_agentview(cands, data)
        if av is None:
            why = "no agentview candidate; medoid"
        else:
            px, how, ma = av
            log("agentview match", how, "MAD %.2f" % ma)
            if ma <= AGENT_MAD_ACCEPT:
                k, score, top3 = choose_demo(px, data)
                why = "nearest demo score %.3f top3 %s" % (score, [round(t, 3) for t in top3])
            else:
                why = "agentview MAD %.1f too large; medoid" % ma
    except Exception:
        log("perception error; medoid", traceback.format_exc()[-800:])
    demo = data["demos"][k]
    log("chosen demo", k, demo["name"], why)

    run = Runner(ctx)
    rows = demo["actions"]
    if not run.step(rows):
        log("finished during replay; steps", run.steps)
        return
    log("replay complete without episode end; holding")
    hold = [[0, 0, 0, 0, 0, 0, 1.0]] * HOLD_STEPS
    if not run.step(hold):
        log("finished during hold; steps", run.steps)
        return
    (s1a, s1b), (s2a, s2b), (s3a, s3b) = demo["segs"]
    unpour = [[0.0, 0.0, 0.0] + list(r[3:6]) + [1.0] for r in rows[s2a:s3a]]
    pour = [[0.0, 0.0, 0.0] + list(r[3:6]) + [1.0] for r in rows[s3a:]]
    for c in range(EXTRA_CYCLES):
        log("extra pour cycle", c + 1)
        if not run.step(unpour + pour + [[0, 0, 0, 0, 0, 0, 1.0]] * EXTRA_HOLD):
            log("finished during extra cycle", c + 1, "steps", run.steps)
            return
    log("all cycles done without episode end; steps", run.steps)
