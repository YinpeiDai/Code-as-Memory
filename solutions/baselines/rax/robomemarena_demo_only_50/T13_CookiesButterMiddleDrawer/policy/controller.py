"""T13 Cookies+Butter -> middle drawer.

Strategy: perceive the cabinet in the first agentview image, pick the nearest expert
demonstration, replay its actions as feed-forward and add PD feedback on the measured
end-effector pose toward that demo's recorded trajectory, shifted by the perceived
cabinet offset (only around drawer phases) and cookie offset (around the cookie grasp).
Every perception / parsing failure degrades to plain nearest-demo replay.
"""
import base64
import io
import json
import os
import time
import traceback
import zlib

import numpy as np

from perception import cabinet_feat, cookie_feat

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/workspace/output"
KP, KD, KR, KDR = 0.6, 1.0, 0.5, 0.5
CHUNK = 3
WAIT_TOL = 0.008
MAX_WAIT_TOTAL = 90
VALIDATE_T = 24
VAL_POS_TOL = 0.015
VAL_ROT_TOL = 0.08
WALL_LIMIT = 4200.0
T_START = time.time()


# ---------------------------------------------------------------- logging
class Log:
    def __init__(self):
        self.f = None
        try:
            os.makedirs(OUT, exist_ok=True)
            self.f = open(os.path.join(OUT, "controller_log.txt"), "a")
        except Exception:
            self.f = None

    def __call__(self, *a):
        s = "[%7.1f] " % (time.time() - T_START) + " ".join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(s + "\n")
                self.f.flush()
            except Exception:
                pass


LOG = Log()


# ---------------------------------------------------------------- rotations
def aa_to_R(aa):
    aa = np.asarray(aa, float)
    th = np.linalg.norm(aa)
    if th < 1e-9:
        return np.eye(3)
    k = aa / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_aa(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-4:
        # near pi: use eigen decomposition fallback
        w, v = np.linalg.eigh((R + R.T) / 2)
        axis = v[:, np.argmax(w)]
        return axis * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / (2 * np.sin(th)) * th


def quat_to_R(q):
    x, y, z, w = q  # xyzw
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------- reply parsing
def reply_json(reply):
    try:
        for b in reply.get("content", []):
            if b.get("type") == "text":
                try:
                    return json.loads(b.get("text", ""))
                except Exception:
                    continue
    except Exception:
        pass
    sc = reply.get("structuredContent") if isinstance(reply, dict) else None
    return sc if isinstance(sc, dict) else {}


def walk(obj, path=""):
    """Yield (lowercase path, value) for every node."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = path + "/" + str(k).lower()
            yield p, v
            yield from walk(v, p)
    elif isinstance(obj, list):
        if obj and not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            for i, v in enumerate(obj):
                yield from walk(v, path + "[%d]" % i)


def is_num_list(v, n=None):
    return (isinstance(v, list) and len(v) > 0 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            and (n is None or len(v) == n))


BAD = ("cam", "calib", "agentview", "wrist", "extrinsic", "intrinsic", "action", "joint", "limit",
       "target", "delta", "layout", "scale", "bound", "depth", "image")


def find_state(js):
    """Return (pos[3], R[3x3] or None) or None."""
    items = [(p, v) for p, v in walk(js)]
    good = [(p, v) for p, v in items if not any(b in p for b in BAD)]
    # 1) 8-D state vector
    for p, v in good:
        if is_num_list(v, 8) and ("state" in p or "proprio" in p):
            return np.array(v[:3], float), aa_to_R(v[3:6])
    # 2) separate position / orientation entries
    pos = None
    ori = None
    for p, v in good:
        last = p.rsplit("/", 1)[-1]
        if pos is None and is_num_list(v, 3) and any(s in last for s in ("eef_pos", "ee_pos", "tcp_pos", "eef_position", "ee_position", "position", "pos")):
            pos = np.array(v, float)
        if ori is None and is_num_list(v, 3) and any(s in last for s in ("axis", "aa", "rot", "ori")):
            ori = aa_to_R(v)
        if ori is None and is_num_list(v, 4) and "quat" in last:
            ori = quat_to_R(v)
    if pos is not None:
        return pos, ori
    # 3) 6-D pose / tcp
    for p, v in good:
        if (is_num_list(v, 6) or is_num_list(v, 7)) and any(s in p for s in ("tcp", "eef", "pose", "state")):
            return np.array(v[:3], float), (aa_to_R(v[3:6]) if len(v) == 6 else None)
    # 4) any 8-vector
    for p, v in good:
        if is_num_list(v, 8):
            return np.array(v[:3], float), aa_to_R(v[3:6])
    return None


def episode_over(js):
    for p, v in walk(js):
        last = p.rsplit("/", 1)[-1]
        if v is True and last in ("episode_ended", "task_complete"):
            return True
    return False


def decode_png(data):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA"):
            return None
        return np.asarray(im.convert("RGB"))
    except ImportError:
        pass
    except Exception:
        return None
    # minimal stdlib PNG decoder (8-bit RGB/RGBA, non-interlaced)
    try:
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        pos, idat, w = 8, b"", None
        while pos < len(data):
            ln = int.from_bytes(data[pos:pos + 4], "big")
            typ = data[pos + 4:pos + 8]
            body = data[pos + 8:pos + 8 + ln]
            if typ == b"IHDR":
                w, h = int.from_bytes(body[0:4], "big"), int.from_bytes(body[4:8], "big")
                bd, ct = body[8], body[9]
                if bd != 8 or ct not in (2, 6) or body[12] != 0:
                    return None
                ch = 3 if ct == 2 else 4
            elif typ == b"IDAT":
                idat += body
            pos += 12 + ln
        raw = np.frombuffer(zlib.decompress(idat), np.uint8)
        stride = w * ch
        raw = raw.reshape(h, stride + 1)
        out = np.zeros((h, stride), np.int32)
        prev = np.zeros(stride, np.int32)
        for r in range(h):
            ft = raw[r, 0]
            line = raw[r, 1:].astype(np.int32)
            cur = np.zeros(stride, np.int32)
            if ft == 0:
                cur = line
            elif ft == 2:
                cur = (line + prev) & 255
            else:
                for i in range(stride):
                    a = cur[i - ch] if i >= ch else 0
                    b = prev[i]
                    c = prev[i - ch] if i >= ch else 0
                    if ft == 1:
                        pr = a
                    elif ft == 3:
                        pr = (a + b) >> 1
                    else:
                        p = a + b - c
                        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                        pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    cur[i] = (line[i] + pr) & 255
            out[r] = cur
            prev = cur
        return out.reshape(h, w, ch)[..., :3].astype(np.uint8)
    except Exception:
        return None


def reply_images(reply, js):
    ims = []
    try:
        for b in reply.get("content", []):
            if b.get("type") == "image" and b.get("data"):
                im = decode_png(base64.b64decode(b["data"]))
                if im is not None:
                    ims.append(("block", im))
    except Exception as e:
        LOG("image block decode error", repr(e))
    # file paths mentioned in the JSON
    for p, v in walk(js):
        if isinstance(v, str) and v.lower().endswith(".png") and "agentview" in v.lower() and "depth" not in v.lower():
            for cand in (v, os.path.join("/workspace", v)):
                try:
                    if os.path.isfile(cand):
                        with open(cand, "rb") as fh:
                            im = decode_png(fh.read())
                        if im is not None:
                            ims.append(("file:" + v, im))
                        break
                except Exception:
                    pass
    return ims


def summarize(js, depth=0):
    """Compact structure dump for the log (no big arrays)."""
    if isinstance(js, dict):
        return {k: summarize(v, depth + 1) for k, v in list(js.items())[:40]}
    if isinstance(js, list):
        if is_num_list(js):
            return js if len(js) <= 10 else "num[%d]" % len(js)
        return [summarize(v, depth + 1) for v in js[:4]] + (["...%d" % len(js)] if len(js) > 4 else [])
    if isinstance(js, str) and len(js) > 200:
        return js[:200] + "..."
    return js


# ---------------------------------------------------------------- planning
def load_demos():
    d = np.load(os.path.join(HERE, "demos.npz"), allow_pickle=False)
    return d


def pick_demo(d, fh, fc):
    WH, WC = d["WH"], d["WC"]
    FH, FC = d["FH"], d["FC"]
    n = len(d["names"])
    dH = (fh - FH) @ WH[:2]          # per-demo shift (n,2)
    dist = np.linalg.norm(dH, axis=1)
    best = float(dist.min())
    lens = np.array([len(d["act%d" % j]) for j in range(n)])
    cand = [j for j in range(n) if dist[j] <= best + 0.002]
    j = min(cand, key=lambda k: lens[k])
    dC = (fc - FC[j]) @ WC[:2] if fc is not None else np.zeros(2)
    return j, dH[j], dC


def ramp(t, a, b):
    if b <= a:
        return 1.0 if t >= b else 0.0
    return float(min(1.0, max(0.0, (t - a) / (b - a))))


def shift_schedule(T, ev, dH, dC):
    c0, c1, c2, c3, c4, c5 = [int(x) for x in ev]
    S = np.zeros((T + 1, 3))
    for t in range(T + 1):
        # drawer weight
        if t <= c1 + 30:
            wd = ramp(t, 24, 48)
        elif t <= c2:
            wd = 1 - ramp(t, c1 + 30, c1 + 90)
        elif t <= c3 + 50:
            wd = ramp(t, c2 + 80, c3 - 60)
        elif t <= c4:
            wd = 1 - ramp(t, c3 + 50, c3 + 110)
        else:
            wd = ramp(t, c4 + 80, c5 - 60)
        # cookie weight
        if t <= c2:
            wc = ramp(t, c1 + 30, c1 + 90)
        elif t <= c3:
            wc = 1 - ramp(t, c2 + 80, c3 - 60)
        else:
            wc = 0.0
        S[t, :2] = wd * dH + wc * dC
    return S


# ---------------------------------------------------------------- main
def observe(ctx):
    r = ctx.call("arena_observe")
    return r, reply_json(r)


def main(ctx):
    try:
        run(ctx)
    except Exception:
        LOG("FATAL", traceback.format_exc())


def run(ctx):
    d = load_demos()
    try:
        st = ctx.call("arena_status")
        LOG("arena_status", json.dumps(summarize(reply_json(st)))[:3000])
    except Exception as e:
        LOG("arena_status failed", repr(e))

    reply, js = observe(ctx)
    LOG("observe structure", json.dumps(summarize(js))[:4000])

    # ---- perception
    ref = d["ref_agent"].astype(float)
    fh, fc = None, None
    ims = reply_images(reply, js)
    LOG("images found", [(s, im.shape) for s, im in ims])
    best = None
    for s, im in ims:
        if im.shape[:2] != (256, 256):
            continue
        err = float(np.abs(im.astype(float) - ref).mean())
        LOG("image", s, "diff to agentview ref", round(err, 2))
        if best is None or err < best[0]:
            best = (err, im)
    if best is not None and best[0] < 40:
        im = best[1]
        try:
            np.save(os.path.join(OUT, "agentview0.npy"), im)
        except Exception:
            pass
        f = cabinet_feat(im)
        FHa = d["FH_all"]
        lo, hi = FHa.min(0) - 8, FHa.max(0) + 8
        LOG("cabinet feat", f)
        if 1800 < f[2] < 4500 and np.all(f[:2] >= lo) and np.all(f[:2] <= hi):
            fh = f[:2]
        else:
            LOG("cabinet feature out of range -> fallback")
        c = cookie_feat(im)
        FCa = d["FC_all"]
        LOG("cookie feat", c)
        if 60 < c[2] < 400 and np.all(np.abs(c[:2] - FCa.mean(0)) < 4):
            fc = c[:2]
    else:
        LOG("no agentview image identified")
    if fh is None:
        fh = d["FH_all"].mean(0)
    j, dH, dC = pick_demo(d, fh, fc)
    dH = np.clip(dH, -0.03, 0.03)
    dC = np.clip(dC, -0.012, 0.012)
    act = d["act%d" % j].astype(float)
    tcp = d["tcp%d" % j].astype(float)
    ev = d["EV"][j]
    T = len(act)
    LOG("demo", str(d["names"][j]), "T", T, "events", list(ev), "dH", dH, "dC", dC)
    S = shift_schedule(T, ev, dH, dC)

    # ---- state validation
    pos_ok, rot_ok = False, False
    offset = np.zeros(3)
    s0 = find_state(js)
    LOG("state0", None if s0 is None else (s0[0], None if s0[1] is None else R_to_aa(s0[1])))
    if s0 is not None:
        o = s0[0] - tcp[0, :3]
        if np.linalg.norm(o) < 0.5:
            pos_ok, offset = True, o
        if s0[1] is not None:
            ang = np.linalg.norm(R_to_aa(s0[1] @ aa_to_R(tcp[0, 3:6]).T))
            rot_ok = ang < 0.15
            LOG("rot0 diff", ang)
    LOG("feedback pos", pos_ok, "rot", rot_ok, "offset", offset)

    # ---- tracking loop
    t = 0
    e_prev, er_prev, t_prev = None, None, None
    state = s0
    call_times = []
    chunk = CHUNK
    ended = False
    max_err = 0.0
    waited = 0
    validated = False
    val_pos = val_rot = 0.0
    G = act[:, 6] > 0
    event_set = set(k for k in range(1, T) if G[k] != G[k - 1])
    LOG("event check times", sorted(event_set))
    while t < T:
        if time.time() - T_START > WALL_LIMIT:
            LOG("wall limit reached at t", t)
            return
        n = min(chunk, T - t)
        nxt = [k for k in event_set if k > t]
        if nxt:
            n = min(n, min(nxt) - t)
        fbp = np.zeros(3)
        fbr = np.zeros(3)
        try:
            if t < VALIDATE_T and state is not None:
                if pos_ok:
                    ev_ = float(np.linalg.norm(tcp[t, :3] + offset - state[0]))
                    val_pos = max(val_pos, ev_)
                if rot_ok and state[1] is not None:
                    val_rot = max(val_rot, float(np.linalg.norm(R_to_aa(aa_to_R(tcp[t, 3:6]) @ state[1].T))))
            if t >= VALIDATE_T and not validated:
                validated = True
                LOG("validation: max pos dev", round(val_pos, 4), "max rot dev", round(val_rot, 4))
                if val_pos > VAL_POS_TOL:
                    pos_ok = False
                if val_rot > VAL_ROT_TOL:
                    rot_ok = False
                LOG("after validation feedback pos", pos_ok, "rot", rot_ok)
            if t >= VALIDATE_T and pos_ok and state is not None:
                tgt = tcp[t, :3] + S[t] + offset
                e = tgt - state[0]
                en = float(np.linalg.norm(e))
                max_err = max(max_err, en)
                de = (e - e_prev) / (t - t_prev) if e_prev is not None and t > t_prev else np.zeros(3)
                fbp = np.clip((KP * e + KD * de) / 0.05, -1.0, 1.0)
                e_prev = e
                # before a gripper event, wait (hold target) until the pose has converged
                if t in event_set and en > WAIT_TOL and waited < MAX_WAIT_TOTAL:
                    hold_steps = 0
                    e_last = e
                    while en > WAIT_TOL * 0.6 and hold_steps < 30 and waited < MAX_WAIT_TOTAL:
                        fb = np.clip((KP * e + KD * (e - e_last) / 2.0) / 0.05, -1.0, 1.0)
                        e_last = e
                        row = [float(x) for x in np.r_[fb, np.zeros(3), act[max(t - 1, 0), 6]]]
                        rep = ctx.call("arena_step", actions=[row] * 2)
                        hold_steps += 2
                        waited += 2
                        jsw = reply_json(rep)
                        if episode_over(jsw):
                            LOG("episode over during wait")
                            return
                        sw = find_state(jsw)
                        if sw is None:
                            break
                        state = sw
                        e = tgt - state[0]
                        en = float(np.linalg.norm(e))
                    LOG("waited", hold_steps, "before event at t", t, "err_mm", np.round(e * 1000, 1))
                    e_prev = e
                    fbp = np.clip(KP * e / 0.05, -1.0, 1.0)
                if t in event_set:
                    LOG("event t", t, "err_mm", np.round(e * 1000, 1))
            if t >= VALIDATE_T and rot_ok and state is not None:
                if state[1] is not None:
                    er = R_to_aa(aa_to_R(tcp[t, 3:6]) @ state[1].T)
                    if True:
                        der = (er - er_prev) / (t - t_prev) if er_prev is not None and t > t_prev else np.zeros(3)
                        fbr = np.clip((KR * er + KDR * der) / 0.5, -1.0, 1.0)
                        er_prev = er
            if t >= VALIDATE_T:
                t_prev = t
                if t % 60 < chunk:
                    LOG("t", t, "fbp", np.round(fbp, 3), "fbr", np.round(fbr, 3))
        except Exception:
            LOG("feedback error", traceback.format_exc())
            pos_ok = rot_ok = False
            fbp[:] = 0
            fbr[:] = 0
        rows = []
        for i in range(n):
            r = act[t + i].copy()
            r[:3] += fbp
            r[3:6] += fbr
            r = np.clip(r, -1.0, 1.0)
            rows.append([float(x) for x in r])
        t0 = time.time()
        try:
            reply = ctx.call("arena_step", actions=rows)
        except Exception as ex:
            LOG("arena_step error at t", t, repr(ex)[:500])
            try:
                st = reply_json(ctx.call("arena_status"))
                LOG("status after error", json.dumps(summarize(st))[:1500])
                if episode_over(st):
                    return
            except Exception:
                pass
            time.sleep(1.0)
            try:
                reply = ctx.call("arena_step", actions=rows)
            except Exception as ex2:
                LOG("arena_step failed twice", repr(ex2)[:500])
                return
        call_times.append(time.time() - t0)
        if len(call_times) == 10:
            avg = sum(call_times) / len(call_times)
            LOG("avg step call time", round(avg, 3))
            # expected total = T/chunk * avg; keep well inside the wall limit
            if (T / chunk) * avg > 0.6 * WALL_LIMIT:
                chunk = int(min(10, max(chunk, np.ceil(T * avg / (0.5 * WALL_LIMIT)))))
                LOG("increasing chunk to", chunk)
        t += n
        js = reply_json(reply)
        if t <= 3 * CHUNK:
            LOG("step reply structure", json.dumps(summarize(js))[:3000])
        if episode_over(js):
            LOG("episode over at t", t, json.dumps(summarize(js))[:1500])
            ended = True
            break
        state = find_state(js) if pos_ok or rot_ok else None
        if state is None and (pos_ok or rot_ok):
            try:
                _, js2 = observe(ctx)
                state = find_state(js2)
            except Exception:
                state = None
            if state is None:
                LOG("state unavailable at t", t, "-> feedback off")
                pos_ok = rot_ok = False
    LOG("replay done t", t, "ended", ended, "max_err", max_err)
    if ended:
        return
    # ---- settle: keep gripper open, then lift slightly and hold
    tail = [[0, 0, 0, 0, 0, 0, -1]] * 20 + [[0, 0, 0.3, 0, 0, 0, -1]] * 10 + [[0, 0, 0, 0, 0, 0, -1]] * 20
    for k in range(0, len(tail), 10):
        try:
            reply = ctx.call("arena_step", actions=tail[k:k + 10])
        except Exception as ex:
            LOG("tail step error", repr(ex)[:300])
            return
        js = reply_json(reply)
        if episode_over(js):
            LOG("episode over in tail", json.dumps(summarize(js))[:1500])
            return
    LOG("tail done; final", json.dumps(summarize(js))[:1500])
