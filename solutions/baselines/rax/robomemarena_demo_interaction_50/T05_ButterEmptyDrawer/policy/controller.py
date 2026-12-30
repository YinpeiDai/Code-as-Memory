"""T05_ButterEmptyDrawer controller: check top/middle/bottom drawers in order, put butter in an empty one."""
import os, sys, time, json, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import geom, motion, skills
from motion import EpisodeOver, R_SIDE, R_DOWN

OUT = "/workspace/output"
DEFAULT_HANDLE = (0.137, 0.462)


class Logger:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(os.path.join(OUT, "controller_log.txt"), "a")
        self.t0 = time.time()

    def __call__(self, msg):
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        print(line)
        try:
            self.f.write(line + "\n"); self.f.flush()
        except Exception:
            pass


def perceive_cabinet(r, log):
    for k in range(3):
        cab = geom.locate_cabinet(r.meta, r.rgb, r.depth)
        log(f"cabinet: {cab}")
        if cab and 0.0 < cab["x"] < 0.30 and 0.35 < cab["y"] < 0.60:
            return cab["x"], cab["y"]
        r.observe()
    log("cabinet perception failed; using default")
    return DEFAULT_HANDLE


def grasp_handle(r, hx, hy, z, log, tries=3):
    for t in range(tries):
        dz = [0.0, 0.006, -0.006][t]
        skills.approach_handle(r, hx, hy, z + dz, log)
        r.close_grip()
        log(f"grasp try {t} gap={r.gap:.4f}")
        if r.gap > skills.GAP_HOLD_MIN:
            return True
        r.open_grip()
        r.fast_move(np.array([hx, hy - 0.08, z]), R_SIDE, tol=0.008, gain=0.8, max_steps=60)
    return False


def pull(r, hx, hy, z, log):
    """Pull the grasped handle to the known travel (no pressing against the end stop)."""
    tgt = np.array([hx, hy - skills.TRAVEL_TARGET, z])
    r.fast_move(tgt, R_SIDE, tol=0.008, gain=0.6, vmax=0.8, max_steps=70, max_chunk=8)
    opened = hy - r.pos[1]
    log(f"pulled y={r.pos[1]:.3f} opened={opened:.3f} gap={r.gap:.4f}")
    return opened, r.gap > skills.GAP_HOLD_MIN


def open_drawer(r, hx, hy, name, log, tries=3):
    """Grasp and pull open. Returns (ok, y_open)."""
    z = skills.DRAWER_Z[name]
    for t in range(tries):
        if not grasp_handle(r, hx, hy, z, log):
            continue
        opened, held = pull(r, hx, hy, z, log)
        if opened > 0.12:
            return True, r.pos[1]
        log(f"open {name} attempt {t} insufficient (opened={opened:.3f}, held={held}); retry")
        r.open_grip()
        r.fast_move(np.array([hx, r.pos[1] - 0.06, z]), R_SIDE, tol=0.008, gain=0.8, max_steps=60)
        # if partially open, push it back closed first with open fingers? just retry grasp from current handle position
    return False, r.pos[1]


def close_drawer(r, hx, hy, name, log):
    z = skills.DRAWER_Z[name]
    r.fast_move(np.array([hx, hy + 0.004, z]), R_SIDE, tol=0.006, gain=0.6, vmax=0.8, max_steps=60, max_chunk=8)
    held = r.gap > skills.GAP_HOLD_MIN
    closed = held and r.pos[1] >= hy - 0.006
    log(f"pushed {name}: y={r.pos[1]:.3f} (hy={hy:.3f}) gap={r.gap:.4f} closed={closed}")
    r.open_grip()
    if not closed:
        # lost the handle or blocked: push the drawer front with the open hand (palm/finger tips)
        for k in range(2):
            # start in front of the farthest possible handle position, then push the front with the open hand
            log(f"close fallback {k}: open-hand push")
            r.fast_move(np.array([hx, hy - 0.22, z]), R_SIDE, tol=0.012, gain=0.8, max_steps=50)
            best = r.pos[1]; stall = 0; used = 0
            tgt = np.array([hx, hy + 0.05, z])
            while used < 80:
                far = r.pos[1] < hy - 0.10 and stall == 0
                a = r.action_toward(tgt, R_SIDE, gain=0.5, vmax=0.6 if far else 0.5)
                n = 6 if far else 4
                r.step([a] * n); used += n
                if r.pos[1] > best + 0.002:
                    best = r.pos[1]; stall = 0
                else:
                    stall += 1
                if stall >= 2 or r.pos[1] >= hy + 0.045:
                    break
            log(f"open-hand push reached y={r.pos[1]:.4f} rel={r.pos[1] - hy:+.4f}")
            # calibrated ep7: open-hand push stalls at hy+0.0012 when the drawer is closed (from closed and from 4 cm open)
            if hy - 0.005 <= r.pos[1] <= hy + 0.02:
                closed = True
                break
    r.fast_move(np.array([hx, min(r.pos[1], hy) - 0.07, z]), R_SIDE, tol=0.01, gain=0.8, max_steps=40)
    log(f"close {name}: closed={closed} pos={r.pos.round(3).tolist()} steps={r.steps}")
    return closed


def check_drawer(r, hx, hy, name, log, grasped=False):
    if grasped:
        opened, held = pull(r, hx, hy, skills.DRAWER_Z[name], log)
        ok, y_open = opened > 0.12, r.pos[1]
    else:
        ok, y_open = open_drawer(r, hx, hy, name, log)
    if ok:
        c = geom.drawer_contents(r.meta, r.rgb, r.depth, hx, hy, y_open, skills.DRAWER_Z[name])
    else:
        c = {"occupied": None}
    log(f"drawer {name}: open_ok={ok} contents={json.dumps(c)}")
    close_drawer(r, hx, hy, name, log)
    log(f"steps used {r.steps}, remaining {r.remaining}")
    return c


def choose_target(contents, log):
    def score(c):
        if c.get("occupied") is None:
            return 9.0
        return c.get("frac_colored", 0) * 5 + c.get("frac_raised", 0)
    order = ["bottom", "middle", "top"]
    empties = [n for n in order if contents.get(n, {}).get("occupied") is False]
    target = empties[0] if empties else min(order, key=lambda n: score(contents.get(n, {})))
    log(f"target drawer: {target} (empties={empties})")
    return target


def deliver(r, hx, hy, target, butter0, log):
    ok, y_open = open_drawer(r, hx, hy, target, log)
    if not ok:
        log("re-open failed; trying again")
        ok, y_open = open_drawer(r, hx, hy, target, log)
    z = skills.DRAWER_Z[target]
    r.open_grip()
    r.fast_move(np.array([hx, r.pos[1] - 0.06, z]), R_SIDE, tol=0.015, gain=0.8, max_steps=40)
    for attempt in range(3):
        r.observe()
        b = geom.locate_butter(r.meta, r.rgb, r.depth) or (butter0 if attempt == 0 else None)
        log(f"butter estimate (attempt {attempt}): {b}")
        if b is None:
            b = {"x": geom.BUTTER_DEFAULT[0] + 0.008, "y": geom.BUTTER_DEFAULT[1] - 0.002}
        held = skills.pick_butter(r, b["x"], b["y"], log)
        if held:
            break
        r.open_grip()
        r.fast_move(np.array([r.pos[0], r.pos[1], 0.65]), R_DOWN, tol=0.01, gain=0.8, max_steps=60)
    skills.place_butter(r, hx, y_open, log)
    log("placed; holding")
    r.hold(10)
    r.fast_move(np.array([hx - 0.05, 0.1, 0.85]), R_DOWN, tol=0.02, gain=0.8, max_steps=80)
    r.hold(10)


def run(r, log):
    hx, hy = perceive_cabinet(r, log)
    butter0 = geom.locate_butter(r.meta, r.rgb, r.depth)
    log(f"butter initial: {butter0}")
    contents = {}
    for name in ("top", "middle", "bottom"):
        contents[name] = check_drawer(r, hx, hy, name, log)
    target = choose_target(contents, log)
    deliver(r, hx, hy, target, butter0, log)


def main(ctx):
    log = Logger()
    r = None
    try:
        r = motion.Robot(ctx, log=log)
        log(f"start state {r.pos.round(3).tolist()} remaining={r.remaining}")
        run(r, log)
        log("run() finished without episode end")
    except EpisodeOver:
        log(f"episode ended (steps {r.steps if r else '?'})")
    except Exception as e:
        log("ERROR " + repr(e) + "\n" + traceback.format_exc())
    finally:
        try:
            if r is not None and not r.ended:
                ev = ctx.call("arena_status")
                log("final status: " + ev["content"][0]["text"][:300])
        except Exception:
            pass
