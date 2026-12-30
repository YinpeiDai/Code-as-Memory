"""T23 CreamPopcornMicrowave controller.

Strategy (offline, from 50 scripted expert demos):
  1. Observe once; locate microwave handle, cream and popcorn from the fixed agentview RGB
     image (pixel features -> world xy via linear maps fitted on the demos, LOO error ~1-3 mm).
  2. Track a per-timestep trajectory model fitted on the demos:
        p*(t), a_ff(t), R*(t) linear in layout [handle_xy, cream_xy, popcorn_xy]
     (LOO error <= 1.5 mm), gripper command(t) identical in all demos.
     action = a_ff(t) + KP*(p* - p) + KD*(v* - v), rot = a_ff_rot + KR*log(R* R^T).
  3. After the model horizon (demo success at ~t=748) continue pushing the popcorn deeper
     into the microwave; if still no task_complete, lower, release and retreat.

Transition table:
  INIT -> (state parsed) TRACK_CLOSED_LOOP | (no state) TRACK_OPEN_LOOP
  TRACK_* -> episode_ended/task_complete: DONE ; t == T: FINISH_PUSH
  FINISH_PUSH -> complete: DONE ; pushed + held: RELEASE -> RETREAT -> DONE
"""
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

import obsparse as OP
import perception as PC
import rot as RT

VERSION = "microwave-v1"
HERE = Path(__file__).resolve().parent
OUT = Path("/workspace/output")

KP = 20.0      # action units per metre (ARX sim of demos: t90 ~13 steps, no overshoot, stable for plant gain x0.5-x3)
KD = 65.0      # action units per (m/step)
KR = 2.0       # action units per rad
END_EXTRA_Y = 0.045   # extra +y push after demo horizon (popcorn still ~11 cm short of cream)
END_SPEED = 0.0105    # m/step, demo's final speed
WALL_LIMIT_S = 4200.0
LAYOUT_MARGIN = 0.02  # clamp perception to demo range +- this


class Logger:
    def __init__(self):
        self.f = None
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            self.f = open(OUT / "controller_log.txt", "a")
        except Exception:
            self.f = None

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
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


log = Logger()


def load_model():
    m = json.load(open(HERE / "traj_model.json"))
    mdl = {
        "T": int(m["T"]),
        "Wp": np.array(m["Wp"]), "Wa": np.array(m["Wa"]), "Wr": np.array(m["Wr"]),
        "Qm": np.array(m["Qm"]), "grip": np.array(m["grip"]),
        "lmean": np.array(m["layout_mean"]), "lmin": np.array(m["layout_min"]),
        "lmax": np.array(m["layout_max"]), "p0": np.array(m["p0"]), "q0": np.array(m["q0"]),
        "end_rel": np.array(m["end_rel_handle"]),
    }
    cal = json.load(open(HERE / "calib.json"))
    tpl_a = np.load(HERE / "agentview_template.npy")
    return mdl, cal, tpl_a


# ---------------------------------------------------------------- perception
ORIENTS = {
    "id": lambda a: a,
    "flipud": lambda a: a[::-1],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
}


def small(img):
    h, w = img.shape[:2]
    if h % 32 or w % 32:
        ys = (np.arange(32) * h / 32).astype(int)
        xs = (np.arange(32) * w / 32).astype(int)
        return img[ys][:, xs].astype(np.float32)
    return img.reshape(32, h // 32, 32, w // 32, 3).mean((1, 3)).astype(np.float32)


def pick_agentview(reply, tpl):
    best = None
    for i, b in enumerate(OP.image_blocks(reply)):
        try:
            arr = OP.decode_image(b)
        except Exception as e:
            log("decode fail", i, repr(e)[:200])
            continue
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            continue
        for name, fn in ORIENTS.items():
            a = np.ascontiguousarray(fn(arr))
            mse = float(((small(a) - tpl) ** 2).mean())
            if best is None or mse < best[0]:
                best = (mse, i, name, a)
    return best


def estimate_layout(img, mdl, cal):
    info = {}
    lay = mdl["lmean"].copy()
    ok = [False, False, False]
    try:
        if img.shape[:2] != (256, 256):
            raise ValueError("image shape %s" % (img.shape,))
        mf, mi = PC.microwave_features(img)
        info["mw"] = mi
        if mf is not None:
            f = mf[cal["mw_feat_idx"]]
            info["mw_feat"] = [round(float(x), 2) for x in f]
            lo, hi = np.array(cal["mw_feat_range"][0]), np.array(cal["mw_feat_range"][1])
            if np.all(f > lo - 6) and np.all(f < hi + 6):
                lay[0:2] = PC.apply_linear(cal["handle"], f)
                ok[0] = True
        c, p, oi = PC.object_features(img)
        info["obj"] = oi
        if c is not None:
            for k, (px, sl, key) in enumerate(((c, slice(2, 4), "cream"), (p, slice(4, 6), "pop"))):
                lo = np.array(cal[key + "_px_range"][0]); hi = np.array(cal[key + "_px_range"][1])
                if np.all(px > lo - 4) and np.all(px < hi + 4):
                    lay[sl] = PC.apply_linear(cal[key], px)
                    ok[1 + k] = True
    except Exception:
        info["error"] = traceback.format_exc()[-800:]
    raw = lay.copy()
    lay = np.clip(lay, mdl["lmin"] - LAYOUT_MARGIN, mdl["lmax"] + LAYOUT_MARGIN)
    info["ok"] = ok
    info["raw"] = [round(float(x), 4) for x in raw]
    return lay, info


# ---------------------------------------------------------------- trajectory model
def traj(mdl, x1, t):
    p = mdl["Wp"][t] @ x1
    a = mdl["Wa"][t] @ x1
    dev = mdl["Wr"][t] @ x1
    Rm = RT.rotvec_to_mat(dev) @ RT.quat_to_mat(mdl["Qm"][t])
    return p, a, Rm, float(mdl["grip"][t])


class Robot:
    """Wraps tool calls, state parsing and frame alignment with the demo frame."""

    def __init__(self, ctx, mdl):
        self.ctx, self.mdl = ctx, mdl
        self.ended = False
        self.complete = False
        self.p_off = np.zeros(3)
        self.C = None              # right-multiplied orientation correction
        self.closed_loop = True
        self.p = None
        self.R = None
        self.prev_p = None
        self.steps = 0
        self.errors = 0
        self.calls = 0
        self.need_observe = False
        self.remaining = None
        self.state_path = None     # (path, kind) chosen at calibration

    def read_state(self, meta):
        if self.state_path is not None:
            st = OP.get_by_path(meta, *self.state_path)
            if st is not None:
                return st
        return OP.find_state(meta)

    def _flags(self, meta):
        if OP.find_flag(meta, {"task_complete"}):
            self.complete = True
        if OP.find_flag(meta, {"episode_ended"}):
            self.ended = True
        lim = meta.get("episode_limits") if isinstance(meta, dict) else None
        if isinstance(lim, dict):
            for k in ("remaining_steps", "steps_remaining", "remaining"):
                if isinstance(lim.get(k), (int, float)):
                    self.remaining = lim.get(k)

    def _set_state(self, st):
        pos, rv, _ = st
        p = np.array(pos) - self.p_off
        Rm = RT.rotvec_to_mat(rv)
        if self.C is not None:
            Rm = Rm @ self.C
        self.prev_p = self.p
        self.p, self.R = p, Rm

    def calibrate(self, st):
        pos, rv, _ = st
        off = np.array(pos) - self.mdl["p0"]
        R0d = RT.quat_to_mat(self.mdl["q0"])
        Rl = RT.rotvec_to_mat(rv)
        ang = RT.angle_between(Rl, R0d)
        log("calib: pos offset", np.round(off, 4).tolist(), "orient diff deg", round(np.degrees(ang), 2))
        if np.linalg.norm(off) > 1.0:
            log("state frame implausible -> open loop")
            self.closed_loop = False
            return
        if np.linalg.norm(off) > 0.003:
            self.p_off = off
        if np.degrees(ang) > 3.0:
            self.C = Rl.T @ R0d
        self._set_state(st)
        self.prev_p = self.p.copy()

    def handle_reply(self, reply):
        meta = OP.text_json(reply)
        self._flags(meta)
        st = self.read_state(meta)
        if st is not None and self.closed_loop:
            self._set_state(st)
            self.need_observe = False
        else:
            self.need_observe = True
        return meta

    def observe(self):
        reply = self.ctx.call("arena_observe")
        meta = self.handle_reply(reply)
        return reply, meta

    def step(self, row):
        self.step_rows([row])

    def step_rows(self, rows):
        rows = [[float(np.clip(v, -1.0, 1.0)) for v in row] for row in rows]
        try:
            self.calls += 1
            reply = self.ctx.call("arena_step", actions=rows)
            self.steps += len(rows)
            self.handle_reply(reply)
        except RuntimeError as e:
            self.errors += 1
            msg = str(e)
            log("step error", self.errors, msg[:400])
            if "ended" in msg.lower() or "no interactive episode" in msg.lower():
                self.ended = True
                return
            try:
                self.observe()
            except Exception as e2:
                log("observe after error failed", repr(e2)[:300])
            if self.errors > 25:
                self.ended = True
            return
        if self.need_observe and self.closed_loop and not self.ended:
            try:
                self.observe()
            except Exception as e:
                log("observe failed", repr(e)[:300])


def control_row(rb, p_ref, v_ref, a_ff, R_ref, grip):
    row = np.zeros(7)
    row[:6] = a_ff[:6]
    if rb.closed_loop and rb.p is not None:
        v = rb.p - (rb.prev_p if rb.prev_p is not None else rb.p)
        row[:3] += KP * (p_ref - rb.p) + KD * (v_ref - v)
        row[3:6] += KR * RT.mat_to_rotvec(R_ref @ rb.R.T)
    row[6] = grip
    return row


def main(ctx):
    t_start = time.time()
    log("controller", VERSION, "start")
    mdl, cal, tpl = load_model()
    try:
        st = ctx.call("arena_status")
        log("arena_status:", json.dumps(OP.text_json(st))[:3000])
    except Exception as e:
        log("arena_status failed", repr(e)[:300])

    rb = Robot(ctx, mdl)
    reply = None
    for attempt in range(3):
        try:
            reply = ctx.call("arena_observe")
            break
        except Exception as e:
            log("observe failed", attempt, repr(e)[:300])
            time.sleep(1.0)
    meta = OP.text_json(reply) if reply else {}
    try:
        slim = {k: (v if len(json.dumps(v)) < 600 else str(type(v))) for k, v in meta.items()}
        log("observe meta:", json.dumps(slim)[:4000])
        log("blocks:", [(b.get("type"), b.get("mimeType"), len(b.get("data", "")) if b.get("data") else len(b.get("text", "")))
                        for b in reply.get("content", [])] if reply else None)
    except Exception:
        pass
    rb._flags(meta)
    st = None
    try:
        cands = OP.all_state_candidates(meta)
        log("state candidates:", [(list(c[0]), c[1], np.round(c[2], 3).tolist()) for c in cands][:10])
        if cands:
            # the demo start pose is identical in all 50 demos: pick the candidate closest to it
            best = min(cands, key=lambda c: np.linalg.norm(np.array(c[2]) - mdl["p0"]))
            rb.state_path = (best[0], best[1])
            st = (best[2], best[3], None)
            log("state path:", list(best[0]), best[1])
    except Exception:
        log("candidate search failed", traceback.format_exc()[-600:])
    if st is None:
        st = OP.find_state(meta)
    if st is None:
        log("no state found in observation -> open loop")
        rb.closed_loop = False
    else:
        rb.calibrate(st)

    # perception
    lay = mdl["lmean"].copy()
    try:
        best = pick_agentview(reply, tpl) if reply else None
        if best is not None:
            mse, idx, orient, img = best
            log("agentview pick: block", idx, "orient", orient, "mse", round(mse, 1))
            try:
                np.save(OUT / "agentview0.npy", img)
            except Exception:
                pass
            if mse < 400:
                lay, info = estimate_layout(img, mdl, cal)
                log("layout info:", json.dumps(info)[:2000])
            else:
                log("template mismatch; using mean layout")
        else:
            log("no usable image; using mean layout")
    except Exception:
        log("perception error", traceback.format_exc()[-1000:])
    log("layout [hx hy cx cy px py]:", np.round(lay, 4).tolist())
    x1 = np.append(lay, 1.0)

    # ------------------------------------------------ tracking
    T = mdl["T"]
    t = 0
    chunk = 1
    t_track0 = time.time()
    while t < T:
        if rb.ended or rb.complete:
            break
        el = time.time() - t_start
        if el > WALL_LIMIT_S:
            log("wall limit reached")
            return
        # wall-time safety: if calls are slow, send several feedforward rows per call
        if t >= 20:
            per_call = (time.time() - t_track0) / max(1, rb.calls)
            need = (T - t + 200) / chunk * per_call
            if need > (WALL_LIMIT_S - el) * 0.8 and chunk < 5:
                chunk += 1
                log("slow calls (%.2f s): chunk -> %d" % (per_call, chunk))
        rows = []
        corr = None
        for j in range(min(chunk, T - t)):
            p_ref, a_ff, R_ref, g = traj(mdl, x1, t + j)
            p_prev = traj(mdl, x1, t + j - 1)[0] if t + j > 0 else p_ref
            if j == 0:
                row = control_row(rb, p_ref, p_ref - p_prev, a_ff, R_ref, g)
                corr = row[:6] - a_ff[:6]
                if t % 10 == 0:
                    err = (p_ref - rb.p) if rb.p is not None else None
                    log("t", t, "steps", rb.steps, "rem", rb.remaining, "err_mm",
                        None if err is None else np.round(err * 1000, 1).tolist(),
                        "rot_err_deg", None if rb.R is None else round(np.degrees(RT.angle_between(R_ref, rb.R)), 2),
                        "row", np.round(row, 3).tolist(), "elapsed", round(time.time() - t_start, 1))
            else:
                row = np.zeros(7)
                row[:6] = a_ff[:6] + 0.5 * corr
                row[6] = g
            rows.append(row)
        rb.step_rows(rows)
        t += len(rows)

    log("tracking done: steps", rb.steps, "complete", rb.complete, "ended", rb.ended)
    if rb.ended or rb.complete:
        log("finished", "complete" if rb.complete else "ended")
        return

    # ------------------------------------------------ finish push
    p_end, _, R_end, g = traj(mdl, x1, T - 1)
    k = 0
    n_push = int(END_EXTRA_Y / END_SPEED) + 1
    for k in range(n_push + 15):
        if rb.ended or rb.complete or time.time() - t_start > WALL_LIMIT_S:
            break
        dy = min((k + 1) * END_SPEED, END_EXTRA_Y)
        p_ref = p_end + np.array([0.0, dy, 0.0])
        v_ref = np.array([0.0, END_SPEED if k < n_push else 0.0, 0.0])
        a_ff = np.zeros(6)
        a_ff[:3] = v_ref / 0.013
        row = control_row(rb, p_ref, v_ref, a_ff, R_end, 1.0)
        if not rb.closed_loop:
            row[:3] = a_ff[:3]
        rb.step(row)
    log("push done: complete", rb.complete, "ended", rb.ended, "p", None if rb.p is None else np.round(rb.p, 3).tolist())
    if rb.ended or rb.complete:
        return

    # ------------------------------------------------ release & retreat
    p_hold = p_end + np.array([0.0, END_EXTRA_Y, -0.015])
    for k in range(40):
        if rb.ended or rb.complete:
            break
        grip = 1.0 if k < 15 else -1.0
        row = control_row(rb, p_hold, np.zeros(3), np.zeros(6), R_end, grip)
        if not rb.closed_loop:
            row[:3] = 0.0
            if k < 15:
                row[2] = -0.1
        rb.step(row)
    p_back = p_hold + np.array([0.0, -0.15, 0.0])
    for k in range(40):
        if rb.ended or rb.complete:
            break
        row = control_row(rb, p_back, np.zeros(3), np.zeros(6), R_end, -1.0)
        if not rb.closed_loop:
            row[:3] = [0.0, -0.3, 0.0]
        rb.step(row)
    log("end: complete", rb.complete, "ended", rb.ended, "steps", rb.steps)
