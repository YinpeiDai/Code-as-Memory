"""T16 PourMilkMugTwice controller.

Strategy (developed offline from 50 expert demos, see /workspace/memory/PROGRESS.md):
1. Observe frame 0, localise milk and mug (pixel_to_position on table-difference mask pixels,
   RGB-centroid regression as fallback).
2. Choose the nearest demo by (milk xy, mug xy) and replay its actions, adding small feed-forward
   xy corrections: milk offset during the slow approach descent, (mug - milk) offset during the lift.
   Response model: displacement = 0.255 * 0.05 m * sum(action) (fitted across demos).
3. If the episode has not ended after the replay: extra hold, one more pour cycle, then place the
   milk into the drainer.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import perception as P  # noqa: E402
import obsparse as O  # noqa: E402

GAIN = 0.255 * 0.05            # metres per unit action per step (perturbation response)
MAX_CORR = 0.02                # clip feed-forward corrections (m)
TCP0 = np.array([-0.0585, 0.0, 0.6713])
LOG_DIR = "/workspace/output"


class Log:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            self.f = open(os.path.join(LOG_DIR, "controller_log.txt"), "a")
        except Exception:
            self.f = None

    def __call__(self, *a):
        msg = "[%7.1fs] " % (time.time() - self.t0) + " ".join(str(x) for x in a)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(msg + "\n")
                self.f.flush()
            except Exception:
                pass


log = Log()


def load_data():
    d = np.load(os.path.join(HERE, "demos.npz"))
    info = json.load(open(os.path.join(HERE, "demo_info.json")))
    reg = json.load(open(os.path.join(HERE, "rgb_regress.json")))
    return d, info, reg


# ----------------------------------------------------------------------------- robot I/O
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.ended = False
        self.complete = False
        self.steps = 0
        self.last_state = None
        self.remaining = None

    def _update(self, reply):
        js = O.text_jsons(reply)
        ended = O.find_bool(js, {"episode_ended"})
        comp = O.find_bool(js, {"task_complete", "success", "task_success"})
        if comp:
            self.complete = True
        if ended:
            self.ended = True
        rem = O.find_int(js, {"remaining_steps", "steps_remaining"})
        if rem is not None:
            self.remaining = rem
        try:
            st = O.find_state(js)
            if st is not None:
                self.last_state = st
        except Exception:
            pass
        return js

    def observe(self):
        reply = self.ctx.call("arena_observe")
        js = self._update(reply)
        return reply, js

    def step(self, rows):
        """Send rows in chunks; stop when the episode ends. Returns number of rows sent."""
        sent = 0
        rows = [list(map(float, np.clip(np.asarray(r, float), -1, 1))) for r in rows]
        i = 0
        while i < len(rows) and not self.ended:
            chunk = rows[i:i + 50]
            try:
                reply = self.ctx.call("arena_step", actions=chunk)
            except Exception as e:  # one retry after checking status
                log("arena_step error:", repr(e)[:300])
                if self._episode_over():
                    self.ended = True
                    break
                time.sleep(1.0)
                reply = self.ctx.call("arena_step", actions=chunk)
            self._update(reply)
            i += len(chunk)
            sent += len(chunk)
            self.steps += len(chunk)
        return sent

    def _episode_over(self):
        try:
            r = self.ctx.call("arena_status")
            js = O.text_jsons(r)
            e = O.find_bool(js, {"episode_ended"})
            return bool(e)
        except Exception as e:
            log("arena_status error", repr(e)[:200])
            return False


# ----------------------------------------------------------------------------- perception
def localise(ctx, reply, js, data, reg):
    """Return dict(milk=xy, mug=xy, method=str) or None."""
    agent_ref, wrist_ref = data["agent_ref"], data["wrist_ref"]
    imgs = O.decode_images(reply)
    log("images:", [(lbl[:60], None if a is None else a.shape) for lbl, a in imgs])
    pick = O.pick_agentview(imgs, agent_ref, wrist_ref)
    if pick is None:
        log("no agentview image found")
        return None
    rgb, tname, idx, score, resized = pick
    log("agentview = image %d transform=%s score=%.1f resized=%s" % (idx, tname, score, resized))
    if score > 40:
        log("agentview match poor; refusing perception")
        return None
    est = {}
    # RGB regression estimate (always available)
    feat = P.rgb_features(rgb)
    log("rgb features", np.round(feat, 2).tolist())
    rgb_est = None
    if np.isfinite(feat).all() and feat[2] > 40 and feat[5] > 150:
        Wm = np.array(reg["W_milk"]); Wg = np.array(reg["W_mug"])
        rgb_est = dict(milk=np.r_[feat[0:2], 1.0] @ Wm, mug=np.r_[feat[3:5], 1.0] @ Wg)
        log("rgb estimate milk", rgb_est["milk"].round(4), "mug", rgb_est["mug"].round(4))
    # Depth estimate through pixel_to_position (only for the untransformed, full-size image)
    dep_est = None
    step_id = None
    for key in ("step_id", "observation_step_id", "step"):
        step_id = O.find_int(js, {key})
        if step_id is not None:
            break
    if tname == "id" and not resized and step_id is not None:
        try:
            dep_est = depth_localise(ctx, rgb, step_id)
        except Exception as e:
            log("depth localise failed", repr(e)[:300])
    else:
        log("skip depth localisation: transform", tname, "step_id", step_id)
    if dep_est is not None and rgb_est is not None:
        dm = np.linalg.norm(dep_est["milk"] - rgb_est["milk"])
        dg = np.linalg.norm(dep_est["mug"] - rgb_est["mug"])
        log("depth vs rgb disagreement milk %.4f mug %.4f" % (dm, dg))
        if dm < 0.012 and dg < 0.012:
            return dict(dep_est, method="depth")
        return dict(rgb_est, method="rgb(disagree)")
    if dep_est is not None:
        return dict(dep_est, method="depth-only")
    if rgb_est is not None:
        return dict(rgb_est, method="rgb")
    return None


def depth_localise(ctx, rgb, step_id):
    def query(pix):
        pts = []
        for i in range(0, len(pix), 32):
            chunk = pix[i:i + 32]
            sel = [{"camera": "agentview", "u": float(u), "v": float(v)} for (u, v) in chunk]
            r = ctx.call("arena_pixel_to_position", observation_step_id=int(step_id),
                         depth_window_radius=0, selections=sel)
            p = O.extract_points(r, len(chunk))
            if p is None:
                if i == 0:
                    try:
                        log("pixel_to_position unparsed reply:", json.dumps(O.text_jsons(r))[:600])
                    except Exception:
                        pass
                p = np.full((len(chunk), 3), np.nan)
            pts.append(p)
        return np.concatenate(pts, 0) if pts else np.zeros((0, 3))

    tab = query(P.TABLE_CHECK_PX)
    log("table check z", np.round(tab[:, 2], 4).tolist())
    if not (np.isfinite(tab).all() and np.all(np.abs(tab[:, 2] - P.TABLE_Z) < 0.015)):
        log("table check failed; depth frame not as expected")
        return None
    mp = P.select_pixels(rgb, P.MILK_ROI, 100000)
    gp = P.select_pixels(rgb, P.MUG_ROI, 100000)
    log("mask pixels milk %d mug %d" % (len(mp), len(gp)))
    milk = P.robust_xy(query(mp))
    mug = P.robust_xy(query(gp))
    if milk is None or mug is None:
        return None
    log("depth estimate milk", milk.round(4), "mug", mug.round(4))
    return dict(milk=milk[:2], mug=mug[:2])


# ----------------------------------------------------------------------------- planning
def plausible(loc, info):
    M = np.array([d["milk"][:2] for d in info]); G = np.array([d["mug"][:2] for d in info])
    ok_m = np.all(loc["milk"] > M.min(0) - 0.04) and np.all(loc["milk"] < M.max(0) + 0.04)
    ok_g = np.all(loc["mug"] > G.min(0) - 0.04) and np.all(loc["mug"] < G.max(0) + 0.04)
    return bool(ok_m and ok_g)


def choose_demo(loc, info):
    M = np.array([d["milk"][:2] for d in info]); G = np.array([d["mug"][:2] for d in info])
    if loc is None:
        X = np.c_[M, G]
        med = np.median(X, 0)
        return int(np.argmin(np.linalg.norm(X - med, axis=1)))
    d = np.linalg.norm(M - loc["milk"], axis=1) ** 2 + np.linalg.norm(G - loc["mug"], axis=1) ** 2
    return int(np.argmin(d))


def add_correction(A, s0, s1, delta, gain=GAIN):
    """Distribute an xy displacement over rows [s0, s1) while respecting the [-1,1] clip."""
    delta = np.clip(np.asarray(delta, float), -MAX_CORR, MAX_CORR)
    rows = list(range(s0, s1))
    if not rows or np.allclose(delta, 0):
        return A
    need = delta / gain   # total extra action units per axis
    for ax in range(2):
        remaining = need[ax]
        for _ in range(3):  # redistribute what clipping removed
            free = [r for r in rows if abs(A[r, ax]) < 0.95]
            if not free or abs(remaining) < 1e-6:
                break
            per = remaining / len(free)
            done = 0.0
            for r in free:
                new = float(np.clip(A[r, ax] + per, -1, 1))
                done += new - A[r, ax]
                A[r, ax] = new
            remaining -= done
    return A


def build_plan(j, loc, data, info):
    n = int(data["lengths"][j])
    A = np.array(data["actions"][j][:n], dtype=float)
    d = info[j]
    close, segs = d["close"], d["segs"]
    if loc is not None:
        dmilk = np.asarray(loc["milk"]) - np.array(d["milk"][:2])
        dmug = np.asarray(loc["mug"]) - np.array(d["mug"][:2])
        # approach: slow descent rows (actions small), before the gripper closes
        add_correction(A, 30, close - 6, dmilk)
        # carry: lift rows after the grasp settled, before transport
        add_correction(A, close + 32, segs[0][0] - 32, dmug - dmilk)
        log("demo %d dmilk %s dmug %s" % (j, np.round(dmilk, 4), np.round(dmug, 4)))
    return A, d


# ----------------------------------------------------------------------------- recovery
def rot_err(aa_cur, aa_tgt):
    def R(aa):
        aa = np.asarray(aa, float); th = np.linalg.norm(aa)
        if th < 1e-9:
            return np.eye(3)
        k = aa / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    Re = R(aa_tgt) @ R(aa_cur).T
    c = np.clip((np.trace(Re) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / (2 * np.sin(th))
    return w * th


def state_trusted(robot):
    st = robot.last_state
    return st is not None and st.get("pos") is not None


def move_to(robot, target, grip, max_steps=60, tol=0.006, kp=12.0, vmax=0.8):
    """Closed-loop xyz move using measured eef position (requires parsed state)."""
    for _ in range(max_steps // 5):
        if robot.ended:
            return False
        st = robot.last_state
        if st is None:
            return False
        err = np.asarray(target) - st["pos"]
        if np.linalg.norm(err) < tol:
            return True
        a = np.clip(kp * err, -vmax, vmax)
        robot.step([[a[0], a[1], a[2], 0, 0, 0, grip]] * 5)
    return False


def recovery(robot, A, d, loc, data):
    segs = d["segs"]
    n = len(A)
    log("recovery: extra hold")
    robot.step([[0, 0, 0, 0, 0, 0, 1]] * 30)
    if robot.ended:
        return
    log("recovery: another pour cycle (replay untilt..end)")
    robot.step(A[segs[1][0]:n].tolist())
    robot.step([[0, 0, 0, 0, 0, 0, 1]] * 40)
    if robot.ended:
        return
    log("recovery: untilt and place into drainer")
    robot.step(A[segs[1][0]:segs[1][0] + 30].tolist())
    if robot.ended:
        return
    drainer = np.array([-0.12, 0.535])
    if state_trusted(robot):
        pos = robot.last_state["pos"]
        log("state pos", np.round(pos, 4))
        move_to(robot, [pos[0], pos[1], 0.86], 1, max_steps=40)
        move_to(robot, [drainer[0], drainer[1], 0.86], 1, max_steps=80)
        move_to(robot, [drainer[0], drainer[1], 0.73], 1, max_steps=40)
    else:
        # open-loop: up, across, down using the response gain
        robot.step([[0, 0, 0.8, 0, 0, 0, 1]] * 6)
        cur = np.array([0.20, -0.06])
        delta = drainer - cur
        steps = 40
        a = delta / (GAIN * steps)
        robot.step([[a[0], a[1], 0, 0, 0, 0, 1]] * steps)
        robot.step([[0, 0, -0.5, 0, 0, 0, 1]] * 8)
    robot.step([[0, 0, 0, 0, 0, 0, -1]] * 15)
    robot.step([[0, 0, 0.6, 0, 0, 0, -1]] * 10)


# ----------------------------------------------------------------------------- main
def main(ctx):
    try:
        run(ctx)
    except Exception:
        log("FATAL", traceback.format_exc()[-2000:])


def run(ctx):
    data, info, reg = load_data()
    robot = Robot(ctx)
    reply, js = robot.observe()
    try:
        log("observe meta:", json.dumps(js)[:1500])
    except Exception:
        pass
    st = robot.last_state
    log("parsed state:", None if st is None else {k: (None if v is None else np.round(v, 4).tolist()) for k, v in st.items()})
    if st is not None and st.get("pos") is not None:
        log("tcp0 deviation from demos: %.4f" % float(np.linalg.norm(st["pos"] - TCP0)))
    loc = None
    try:
        loc = localise(ctx, reply, js, data, reg)
    except Exception:
        log("localise crashed", traceback.format_exc()[-1500:])
        loc = None
    if loc is not None and not plausible(loc, info):
        log("implausible localisation, ignoring:", loc)
        loc = None
    j = choose_demo(loc, info)
    log("localisation:", None if loc is None else {k: (np.round(v, 4).tolist() if not isinstance(v, str) else v) for k, v in loc.items()}, "-> demo", j)
    A, d = build_plan(j, loc, data, info)
    np.save(os.path.join(LOG_DIR, "plan_actions.npy"), A) if os.path.isdir(LOG_DIR) else None
    robot.step(A.tolist())
    log("replay done: steps %d ended %s complete %s" % (robot.steps, robot.ended, robot.complete))
    if robot.last_state is not None:
        log("final state", {k: (None if v is None else np.round(v, 4).tolist()) for k, v in robot.last_state.items()})
    if not robot.ended:
        try:
            recovery(robot, A, d, loc, data)
        except Exception:
            log("recovery crashed", traceback.format_exc()[-1500:])
    log("done: steps %d ended %s complete %s" % (robot.steps, robot.ended, robot.complete))
