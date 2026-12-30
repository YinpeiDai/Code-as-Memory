"""RememberColor5 controller: remember reference cube colour (front depth+RGB),
wait for the cubes, then straddle the matching cube with open fingers and close."""
import json, os, sys, time, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception import parse_reply, find_cubes, color_dist

OUT = "/workspace/output"
LOG = []

GAIN = 1.8          # P gain on position error (action units per 0.1 m)
Z_TOUCH = 0.010     # TCP height when straddling the cube (cube top ~0.04, table 0)
Z_SAFE = 0.085      # height while far from the target
XY_TOL = 0.012
Z_CLOSE = 0.038     # start closing once TCP is below this (fingers beside the cube)
Z_WAIT = 0.16       # pre-lower height during the empty-table wait (home xy kept)
DAMP = 0.4          # derivative term: subtract DAMP * per-step velocity from error
OPEN, CLOSE = -1.0, 1.0


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def saturated(c):
    r = np.asarray(c["rgb"], float)
    return (r.max() - r.min()) > 90 and c["zmax"] > 0.025 and c["zmax"] < 0.06


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = None
        self.imgs = None
        self.ended = False
        self.success = False
        self.remaining = None

    def _update(self, reply):
        self.meta, self.imgs = parse_reply(reply)
        lim = self.meta.get("episode_limits", {})
        self.remaining = lim.get("remaining_episode_steps", self.remaining)
        tr = self.meta.get("transition") or {}
        if tr.get("task_complete") or self.meta.get("task_complete"):
            self.success = True
        if self.meta.get("episode_ended") or tr.get("episode_ended"):
            self.ended = True

    def observe(self):
        self._update(self.ctx.call("mikasa_observe"))

    def step(self, row):
        row = [float(np.clip(v, -1, 1)) for v in row]
        self._update(self.ctx.call("mikasa_step", actions=[row]))
        return self.meta

    @property
    def tcp(self):
        return np.array(self.meta["state"][:3])

    @property
    def width(self):
        s = self.meta["state"]
        return s[6] + s[7]


def cubes_now(rb):
    try:
        return [c for c in find_cubes(rb.meta, rb.imgs, "front") if saturated(c)]
    except Exception as e:
        log("perception error", e)
        return []


def save_json(name, obj):
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(obj, f, indent=1, default=float)
    except Exception:
        pass


def main(ctx):
    t0 = time.time()
    rb = Robot(ctx)
    try:
        for attempt in range(4):
            try:
                run(rb)
                break
            except Exception:
                log("EXCEPTION (attempt %d)" % attempt, traceback.format_exc())
                if rb.ended or rb.success:
                    break
                time.sleep(1.0)
    finally:
        log("done success=%s ended=%s remaining=%s t=%.1fs" % (rb.success, rb.ended, rb.remaining, time.time() - t0))
        save_json("log.json", LOG)


def run(rb):
    rb.observe()
    log("start step", rb.meta.get("step_id"), "remaining", rb.remaining, "tcp", rb.tcp.round(3).tolist())
    if rb.ended or rb.success:
        return
    if getattr(rb, "goal", None) is None:
        if not getattr(rb, "ref_done", False):
            rb.ref = remember(rb)
            rb.ref_done = True
        rb.goal = wait_and_choose(rb, rb.ref)
        if rb.goal is None:
            return
    approach(rb, rb.goal)


def remember(rb):
    # ---- Phase 1: remember reference colour (wait until exactly one cube is seen)
    ref = None
    n_wait = 0
    while ref is None and not rb.ended:
        cs = cubes_now(rb)
        if len(cs) >= 1:
            ref = max(cs, key=lambda c: c["n"])
            log("reference cube", [int(v) for v in ref["rgb"]], "at", np.round(ref["top"], 3).tolist(), "count", len(cs))
            break
        n_wait += 1
        if n_wait > 4:
            break
        rb.step([0, 0, 0, 0, 0, 0, OPEN])
    if ref is None:
        log("WARNING: no reference cube found")
    return ref


def wait_and_choose(rb, ref):
    # ---- Phase 2: wait for the cube set to appear (>=2 saturated cubes)
    cubes = []
    seen_empty = False
    home_xy = rb.tcp[:2].copy()
    prev = rb.tcp.copy()
    while not rb.ended:
        p = rb.tcp
        v = p - prev
        prev = p.copy()
        if ref is not None:
            # pre-lower while waiting; hold home xy so the front view of the table stays clear
            e = np.r_[home_xy - p[:2], Z_WAIT - p[2]] - DAMP * v
            a = np.clip(GAIN * e / 0.1, -1, 1)
        else:
            a = np.zeros(3)
        rb.step([a[0], a[1], a[2], 0, 0, 0, OPEN])
        cs = cubes_now(rb)
        if len(cs) == 0:
            seen_empty = True
        if len(cs) >= 2 and (seen_empty or len(cs) >= 3):
            best = min(color_dist(c["rgb"], ref["rgb"]) for c in cs) if ref is not None else 0.0
            if best < 80 or (rb.remaining is not None and rb.remaining < 12):
                cubes = cs
                break
            log("cubes seen but no colour match (best %.1f); waiting" % best)
    if rb.ended:
        return None
    log("cubes appeared at step", rb.meta.get("step_id"), "remaining", rb.remaining)
    for c in cubes:
        log("  cube rgb", [int(v) for v in c["rgb"]], "top", np.round(c["top"], 3).tolist(), "n", c["n"],
            "d", round(color_dist(c["rgb"], ref["rgb"]), 1) if ref else None)
    if ref is not None:
        tgt = min(cubes, key=lambda c: color_dist(c["rgb"], ref["rgb"]))
    else:
        tgt = cubes[0]
    goal = np.array(tgt["top"][:2])
    log("target rgb", [int(v) for v in tgt["rgb"]], "xy", goal.round(3).tolist())
    save_json("plan.json", {"ref": ref, "cubes": cubes, "target": tgt})
    return goal


def approach(rb, goal):
    # ---- Phase 3: approach and straddle
    closing = 0
    prev = rb.tcp.copy()
    while not rb.ended and not rb.success:
        p = rb.tcp
        v = p - prev
        prev = p.copy()
        e0 = goal - p[:2]
        exy = float(np.linalg.norm(e0))
        e = e0 - DAMP * v[:2]
        if closing == 0:
            zt = Z_TOUCH + min(Z_SAFE - Z_TOUCH, 2.0 * max(0.0, exy - 0.004))
            dz = zt - p[2] - DAMP * v[2]
            a = np.r_[GAIN * e / 0.1, GAIN * dz / 0.1]
            # limit xy speed when low to avoid sweeping into cubes
            a = np.clip(a, -1, 1)
            grip = OPEN
            if exy < XY_TOL and p[2] < Z_CLOSE:
                closing = 1
                grip = CLOSE
            row = [a[0], a[1], a[2], 0, 0, 0, grip]
        else:
            a = np.clip(np.r_[GAIN * e / 0.1, GAIN * (Z_TOUCH - p[2]) / 0.1], -0.3, 0.3)
            row = [a[0], a[1], a[2], 0, 0, 0, CLOSE]
            closing += 1
            if closing > 4 and rb.width < 0.01:
                log("closed on nothing; reopening")
                closing = 0
        rb.step(row)
        log("step", rb.meta.get("step_id"), "tcp", rb.tcp.round(3).tolist(), "exy %.3f" % exy,
            "w %.3f" % rb.width, "act", np.round(row, 2).tolist(), "succ", rb.success)
