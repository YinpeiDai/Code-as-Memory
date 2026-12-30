"""T24 CookiesPopcornMicrowave controller.

Strategy (learned offline from 50 scripted-expert demos):
  1. Perceive microwave / cookies / popcorn positions from the first agentview RGB image
     (fixed camera; linear regression from blob centroids to expert grasp points).
  2. Generate the expert action sequence for that layout with a per-timestep linear model
     actions[t] = f_t(grasp points), plus mild feedback toward the predicted tcp path.
  3. If the episode has not ended after the modelled horizon, push the held popcorn
     further into the microwave, then release it inside.
"""
import base64
import io
import json
import os
import struct
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

from perception import microwave_features, box_features

HERE = Path(__file__).resolve().parent
OUT = Path("/workspace/output")
K_FB = 0.5            # feedback gain (fraction of position error per 0.05 m action unit)
FB_MAX_ERR = 0.03     # clip feedback error (m)
FB_DEADBAND = 0.002   # ignore tracking errors below 2 mm
NO_FB = (55, 135)     # door-handle contact phase: no position feedback
LOG = None


def log(*args):
    msg = " ".join(str(a) for a in args)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if LOG is not None:
            LOG.write(msg + "\n")
            LOG.flush()
    except Exception:
        pass


# ---------------------------------------------------------------- PNG decoding
def _png_decode_pure(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos = 8
    idat = b""
    w = h = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", body)
            if bd != 8 or il != 0 or ct not in (0, 2, 6):
                raise ValueError("unsupported png %d %d %d" % (bd, ct, il))
            ch = {0: 1, 2: 3, 6: 4}[ct]
        elif typ == b"IDAT":
            idat += body
        elif typ == b"IEND":
            break
    raw = zlib.decompress(idat)
    stride = w * ch
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    p = 0
    for y in range(h):
        f = raw[p]
        line = np.frombuffer(raw[p + 1:p + 1 + stride], np.uint8).astype(np.int32)
        p += 1 + stride
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, np.int32)
            for i in range(stride):
                a = cur[i - ch] if i >= ch else 0
                b = prev[i]
                c = prev[i - ch] if i >= ch else 0
                if f == 1:
                    pr = a
                elif f == 3:
                    pr = (a + b) >> 1
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[y] = cur
        prev = cur
    img = out.reshape(h, w, ch)
    if ch == 1:
        img = np.repeat(img, 3, 2)
    return img[:, :, :3]


def decode_image(b64):
    data = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "L"):
            raise ValueError("mode " + im.mode)
        return np.asarray(im.convert("RGB"))
    except ImportError:
        return _png_decode_pure(data)


# ---------------------------------------------------------------- reply parsing
def reply_json(reply):
    for b in reply.get("content", []):
        if b.get("type") == "text":
            try:
                return json.loads(b.get("text", ""))
            except Exception:
                continue
    return {}


def reply_images(reply):
    imgs = []
    for b in reply.get("content", []):
        if b.get("type") == "image" and b.get("data"):
            try:
                im = decode_image(b["data"])
                if im.shape[:2] == (256, 256):
                    imgs.append(im)
            except Exception as e:
                log("image decode failed:", repr(e))
    return imgs


def _is_num_list(v, n_min=3):
    return isinstance(v, (list, tuple)) and len(v) >= n_min and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


POS_KEYS = ("eef_pos", "ee_pos", "eef_position", "end_effector_position", "tcp_pos", "robot0_eef_pos", "eef_xyz", "position_world")


def find_tcp(obj, depth=0):
    """Return candidate list of 3-vectors for the end-effector position."""
    cands = []
    if depth > 6:
        return cands
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in POS_KEYS and _is_num_list(v):
                cands.append(("key:" + kl, [float(x) for x in v[:3]]))
            elif ("state" in kl or "proprio" in kl or kl in ("tcp", "eef")) and _is_num_list(v) and len(v) in (6, 7, 8, 9):
                cands.append(("state:" + kl, [float(x) for x in v[:3]]))
            if isinstance(v, (dict, list)):
                cands.extend(find_tcp(v, depth + 1))
    elif isinstance(obj, list):
        for v in obj[:20]:
            if isinstance(v, (dict, list)):
                cands.extend(find_tcp(v, depth + 1))
    return cands


def find_flag(obj, names, depth=0):
    if depth > 6:
        return False
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in names and v is True:
                return True
            if isinstance(v, (dict, list)) and find_flag(v, names, depth + 1):
                return True
    elif isinstance(obj, list):
        for v in obj[:20]:
            if isinstance(v, (dict, list)) and find_flag(v, names, depth + 1):
                return True
    return False


END_FLAGS = ("episode_ended", "task_complete")


class Robot:
    def __init__(self, ctx, M):
        self.ctx = ctx
        self.M = M
        self.ended = False
        self.tcp_key = None
        self.nsteps = 0
        self.last_json = {}

    def tcp_from(self, js, expect=None, tol=0.05):
        cands = find_tcp(js)
        if self.tcp_key is not None:
            cands = [c for c in cands if c[0] == self.tcp_key] or cands
        for key, p in cands:
            p = np.array(p)
            if expect is None or np.linalg.norm(p - expect) < tol:
                return key, p
        return None, None

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            reply = self.ctx.call("arena_step", actions=rows)
        except Exception as e:
            log("arena_step error:", repr(e))
            self.retries = getattr(self, "retries", 0) + 1
            ended = False
            try:
                st = reply_json(self.ctx.call("arena_status"))
                ended = find_flag(st, END_FLAGS)
            except Exception:
                pass
            if not ended and self.retries <= 3:
                time.sleep(1.0)
                return self.step(rows)
            self.ended = True
            raise
        self.nsteps += len(rows)
        js = reply_json(reply)
        self.last_json = js
        if find_flag(js, END_FLAGS):
            self.ended = True
        return js


def clip_G(G, M):
    lo = M["Gmin"] - 0.015
    hi = M["Gmax"] + 0.015
    return np.minimum(np.maximum(G, lo), hi)


def perceive(imgs, M):
    Gm = M["Gm"].copy()
    G = Gm.copy()
    if not imgs:
        log("no images; using mean layout")
        return G, False
    ref = M["ref_img"].astype(np.float32)
    errs = [float(((im.astype(np.float32) - ref) ** 2).mean()) for im in imgs]
    k = int(np.argmin(errs))
    log("image mse vs ref:", [round(e, 1) for e in errs], "chosen", k)
    im = imgs[k]
    try:
        np.save(str(OUT / "agentview0.npy"), im)
    except Exception:
        pass
    ok = True
    def lin(W, f):
        return np.concatenate([[1.0], f]) @ W
    try:
        mf = microwave_features(im)
        G[0:2] = lin(M["pm_mw"], mf[:2])
        log("microwave feats", mf, "-> handle", G[0:2])
    except Exception as e:
        ok = False
        log("microwave perception failed:", repr(e))
    try:
        pf, cf = box_features(im)
        G[2:4] = lin(M["pm_ck"], cf[:2])
        G[4:6] = lin(M["pm_pc"], pf[:2])
        log("box feats pop", pf, "cookie", cf, "-> cookie", G[2:4], "popcorn", G[4:6])
    except Exception as e:
        log("box perception failed:", repr(e))
    Gc = clip_G(G, M)
    # if a prediction is far outside the demo range, distrust it
    for i in range(3):
        if np.abs(Gc[2 * i:2 * i + 2] - G[2 * i:2 * i + 2]).max() > 0.02:
            log("object", i, "far outside demo range, using mean")
            Gc[2 * i:2 * i + 2] = Gm[2 * i:2 * i + 2]
    return Gc, ok


def run(ctx):
    M = dict(np.load(str(HERE / "model.npz")))
    N = int(M["N"])
    t0 = time.time()
    try:
        st = ctx.call("arena_status")
        (OUT / "arena_status.json").write_text(json.dumps(reply_json(st))[:20000])
    except Exception as e:
        log("arena_status failed", repr(e))
    obs = ctx.call("arena_observe")
    js0 = reply_json(obs)
    try:
        (OUT / "observe0.json").write_text(json.dumps(js0)[:50000])
        (OUT / "observe0_blocks.txt").write_text(json.dumps([{k: (v if k != "data" else len(v)) for k, v in b.items()} for b in obs.get("content", [])])[:20000])
    except Exception:
        pass
    imgs = reply_images(obs)
    G, ok = perceive(imgs, M)
    log("layout G", G, "perception_ok", ok)
    X = np.concatenate([[1.0], G - M["Gm"]])
    acts = (X @ M["WA"]).reshape(N, 7)
    tpred = (X @ M["WT"]).reshape(N, 6)
    acts[:, 6] = np.sign(acts[:, 6])
    acts[:, 6][acts[:, 6] == 0] = -1

    R = Robot(ctx, M)
    key, p = R.tcp_from(js0, expect=M["tcp0"][:3], tol=0.003)
    fb = key is not None
    R.tcp_key = key
    log("tcp key", key, p, "feedback", fb)
    tcp = p
    bad = 0
    t = 0
    while t < N and not R.ended:
        if fb:
            a = acts[t].copy()
            if tcp is not None and not (NO_FB[0] <= t < NO_FB[1]):
                e = np.clip(tpred[t, :3] - tcp, -FB_MAX_ERR, FB_MAX_ERR)
                e = np.sign(e) * np.maximum(np.abs(e) - FB_DEADBAND, 0.0)
                a[:3] += K_FB * e / 0.05
            js = R.step([a])
            t += 1
            if t < N:
                _, tcp = R.tcp_from(js, expect=tpred[t, :3], tol=0.06)
                if tcp is None:
                    bad += 1
                    if bad > 20:
                        log("tcp unreadable/inconsistent; switching to open loop at", t)
                        fb = False
            if t % 50 == 0:
                log("t", t, "tcp", tcp, "pred", tpred[min(t, N - 1), :3], "elapsed", round(time.time() - t0, 1))
        else:
            n = min(25, N - t)
            js = R.step(acts[t:t + n].tolist())
            t += n
            if t % 100 < 25:
                log("t", t, "open loop, elapsed", round(time.time() - t0, 1))
    log("main sequence done at step", R.nsteps, "ended", R.ended)
    if R.ended:
        return
    # ---- final push: keep moving the held popcorn into the microwave
    end = tpred[N - 1, :3]
    goal = np.array([end[0], min(end[1] + 0.04, G[1] - 0.02), end[2]])
    log("push goal", goal)
    for i in range(60):
        if R.ended:
            return
        tcp = None
        if R.tcp_key is not None:
            _, tcp = R.tcp_from(js, expect=goal, tol=0.15)
        if tcp is None:
            if i >= 2:
                break
            js = R.step([[0.0, 0.4, 0.0, 0, 0, 0, 1]] * 5)
            continue
        e = goal - tcp
        a = np.clip(e / 0.05 * 1.0, -0.5, 0.5)
        js = R.step([[a[0], a[1], a[2], 0, 0, 0, 1]])
        if np.linalg.norm(e) < 0.005:
            break
    log("push done, ended", R.ended, "steps", R.nsteps)
    # ---- release inside the microwave
    for _ in range(4):
        if R.ended:
            return
        R.step([[0, 0, 0, 0, 0, 0, -1]] * 10)
    log("released, ended", R.ended)
    # back off slowly
    for _ in range(4):
        if R.ended:
            return
        R.step([[0, -0.3, 0.1, 0, 0, 0, -1]] * 10)
    for _ in range(10):
        if R.ended:
            return
        R.step([[0, 0, 0, 0, 0, 0, -1]] * 10)
    log("controller finished; steps", R.nsteps, "ended", R.ended)


def main(ctx):
    global LOG
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        LOG = open(str(OUT / "controller_log.txt"), "a")
    except Exception:
        LOG = None
    try:
        run(ctx)
    except Exception:
        log("controller exception:\n" + traceback.format_exc())
    finally:
        try:
            if LOG:
                LOG.close()
        except Exception:
            pass
