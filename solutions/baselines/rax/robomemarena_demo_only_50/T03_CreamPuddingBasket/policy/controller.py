"""T03_CreamPuddingBasket controller.

Pick the cream, place it in the far basket, then pick the chocolate and place it in
the same basket. Object positions from agentview colour blobs (perception.py), falling
back to the demonstration means; motion is a saturated P controller on the measured
end-effector pose, mirroring the expert demonstrations' waypoints.
"""
import json
import math
import os
import time
import traceback

import obsparse as op
import perception as perc

# ---------------------------------------------------------------- parameters
Z_HOVER_PICK = 0.50      # pre-grasp hover height (tcp z)
Z_GRASP = {"cream": 0.430, "choc": 0.432}   # commanded grasp target (expert reached 0.433/0.435)
Z_GRASP_DONE = {"cream": 0.437, "choc": 0.439}
Z_CARRY = 0.80
Z_RELEASE = 0.655
Z_AFTER_PLACE = 0.78
Z_CHOC_APPROACH = 0.60
K_POS = 10.0             # action = K * error[m], clipped
K_ROT = 4.0
ROT_MAX = 0.3
GAP_MISS_RATIO = 0.25    # closed gap / open gap below which the grasp is considered empty
CLOSE_STEPS = 25
OPEN_STEPS = 15
TARGET_R = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))  # top-down, yaw 0
DYN_A, DYN_B, DYN_C = 0.529, 0.107, 0.0153  # demo-fitted per-step response model
WALL_LIMIT = 4100.0

OUT_DIR = "/workspace/output"


# ---------------------------------------------------------------- small math

def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def rotvec_to_mat(r):
    th = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
    if th < 1e-9:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    kx, ky, kz = r[0] / th, r[1] / th, r[2] / th
    c, s, v = math.cos(th), math.sin(th), 1 - math.cos(th)
    return ((c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s),
            (ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s),
            (kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v))


def matmul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def transpose(A):
    return tuple(tuple(A[j][i] for j in range(3)) for i in range(3))


def mat_to_rotvec(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    c = clip((tr - 1) / 2, -1.0, 1.0)
    th = math.acos(c)
    if th < 1e-6:
        return (0.0, 0.0, 0.0)
    if th < math.pi - 1e-3:
        s = 2 * math.sin(th)
        return (th * (R[2][1] - R[1][2]) / s, th * (R[0][2] - R[2][0]) / s, th * (R[1][0] - R[0][1]) / s)
    # near pi
    xx = math.sqrt(max(0.0, (R[0][0] + 1) / 2))
    yy = math.sqrt(max(0.0, (R[1][1] + 1) / 2))
    zz = math.sqrt(max(0.0, (R[2][2] + 1) / 2))
    if xx >= yy and xx >= zz:
        x = xx
        y = (R[0][1] + R[1][0]) / (4 * x)
        z = (R[0][2] + R[2][0]) / (4 * x)
    elif yy >= zz:
        y = yy
        x = (R[0][1] + R[1][0]) / (4 * y)
        z = (R[1][2] + R[2][1]) / (4 * y)
    else:
        z = zz
        x = (R[0][2] + R[2][0]) / (4 * z)
        y = (R[1][2] + R[2][1]) / (4 * z)
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    return (th * x / n, th * y / n, th * z / n)


def rot_error(rv_cur):
    """World-frame rotation vector taking the current orientation to TARGET_R."""
    Rc = rotvec_to_mat(rv_cur)
    return mat_to_rotvec(matmul(TARGET_R, transpose(Rc)))


# ---------------------------------------------------------------- robot wrapper

class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.state = None          # [x,y,z,rx,ry,rz,f0,f1]
        self.state_source = None
        self.last_reply = None
        self.last_meta = {}
        self.ended = False
        self.complete = False
        self.steps = 0
        self.budget = None
        self.t0 = time.time()
        self.call_times = []
        self.dr_vel = [0.0, 0.0, 0.0]   # dead-reckoning velocity
        self.dr_prev_c = [0.0, 0.0, 0.0]
        self.blind_steps = 0
        self.last_observe_ok = False
        self.open_gap = None

    def elapsed(self):
        return time.time() - self.t0

    def _absorb(self, reply, source):
        meta = op.text_meta(reply)
        self.last_reply, self.last_meta = reply, meta
        if op.episode_ended(meta):
            self.ended = True
        if op.task_complete(meta):
            self.complete = True
            self.ended = True
        st = op.find_state(meta)
        if st is not None:
            self.state = st
            self.state_source = source
            self.blind_steps = 0
            return True
        return False

    def observe(self):
        t = time.time()
        reply = self.ctx.call("arena_observe")
        self.call_times.append(time.time() - t)
        self.last_observe_ok = self._absorb(reply, "observe")
        return reply

    def status(self):
        try:
            reply = self.ctx.call("arena_status")
            meta = op.text_meta(reply)
            self.log("arena_status", meta)
            rem = op.find_int(meta, ("remaining_steps", "steps_remaining", "remaining_native_steps",
                                     "step_budget_remaining", "native_steps_remaining"))
            # only trust a plausible native budget; the host ends the episode itself anyway
            if rem is not None and rem >= 400:
                self.budget = self.steps + rem
            if op.episode_ended(meta):
                self.ended = True
            return meta
        except Exception as exc:  # noqa
            self.log("arena_status failed", repr(exc))
            return None

    def remaining(self):
        if self.budget is None:
            return 10 ** 6
        return self.budget - self.steps

    def step(self, rows):
        if self.ended:
            return False
        rows = [[float(clip(v, -1.0, 1.0)) for v in r] for r in rows]
        if self.budget is not None:
            rows = rows[:max(0, self.remaining())]
            if not rows:
                self.ended = True
                return False
        t = time.time()
        reply = self.ctx.call("arena_step", actions=rows)
        self.call_times.append(time.time() - t)
        n = op.find_int(op.text_meta(reply), ("executed_steps", "steps_executed", "n_steps", "executed"))
        self.steps += n if (n is not None and 0 <= n <= len(rows)) else len(rows)
        prev = list(self.state) if self.state else None
        got = self._absorb(reply, "step")
        if not got and not self.ended:
            try:
                self.observe()
                got = self.last_observe_ok
            except Exception as exc:  # noqa
                self.log("observe after step failed", repr(exc))
        if not got and prev is not None:
            # dead reckoning with the demo-fitted response model
            for r in rows:
                for k in range(3):
                    c = 0.05 * r[k]
                    v = DYN_A * self.dr_vel[k] + DYN_B * c + DYN_C * self.dr_prev_c[k]
                    self.dr_vel[k] = v
                    self.dr_prev_c[k] = c
                    prev[k] += v
            self.state = prev
            self.blind_steps += len(rows)
        return True

    # ------------------------------------------------------------ primitives
    def pos(self):
        return self.state[:3]

    def gap(self):
        if self.state is None or self.blind_steps:
            return None
        g = abs(self.state[6]) + abs(self.state[7])
        return g if math.isfinite(g) else None

    def action_towards(self, target, grip, vmax=1.0, kpos=K_POS):
        p = self.pos()
        row = [clip(kpos * (target[k] - p[k]), -vmax, vmax) for k in range(3)]
        try:
            e = rot_error(self.state[3:6])
            row += [clip(K_ROT * e[k], -ROT_MAX, ROT_MAX) for k in range(3)]
        except Exception:
            row += [0.0, 0.0, 0.0]
        row.append(grip)
        return row

    def move_to(self, target, grip, tol=0.006, max_steps=120, vmax=1.0, chunk=2, done_fn=None, name=""):
        start = self.steps
        best = None
        best_step = self.steps
        while not self.ended and self.steps - start < max_steps and self.remaining() > 0:
            if self.elapsed() > WALL_LIMIT:
                self.log("wall limit reached")
                self.ended = True
                break
            p = self.pos()
            err = math.sqrt(sum((target[k] - p[k]) ** 2 for k in range(3)))
            if done_fn is not None and done_fn(p):
                break
            if done_fn is None and err < tol:
                break
            if best is None or err < best - 0.002:
                best, best_step = err, self.steps
            elif self.steps - best_step > 20:
                self.log("move stalled", name, round(err, 4))
                break
            n = 1 if err < 0.03 else chunk
            row = self.action_towards(target, grip, vmax)
            self.step([row] * n)
        p = self.pos()
        self.log("move_to", name, "target", [round(v, 4) for v in target], "reached", [round(v, 4) for v in p],
                 "steps", self.steps - start, "total", self.steps)
        return p

    def hold(self, grip, n, target=None):
        if target is None:
            target = list(self.pos())
        done = 0
        while done < n and not self.ended:
            k = min(5, n - done)
            row = self.action_towards(target, grip, vmax=0.3)
            self.step([row] * k)
            done += k


# ---------------------------------------------------------------- perception helpers

class Perceiver:
    def __init__(self, robot, log):
        self.robot = robot
        self.log = log
        self.transform = None

    def agentview(self, reply=None):
        try:
            if reply is None:
                reply = self.robot.observe()
            imgs = op.rgb_images(reply, op.text_meta(reply))
            sel = perc.select_agentview(imgs, self.transform)
            if sel is None and self.transform:
                sel = perc.select_agentview(imgs)
            if sel is None:
                self.log("no agentview image", len(imgs))
                return None
            img, tname, score, label = sel
            self.log("agentview", label, tname, round(score, 2), "of", len(imgs))
            if score > 25:
                self.log("agentview match poor; not trusted")
                return None
            self.transform = tname
            return img
        except Exception as exc:
            self.log("agentview failed", repr(exc), traceback.format_exc())
            return None

    def locate(self, kind, img=None, fallback=None, reply=None):
        mean = perc.CREAM_MEAN if kind == "cream" else perc.CHOC_MEAN
        if fallback is None:
            fallback = mean
        if img is None:
            img = self.agentview(reply)
        try:
            x, y, info = perc.locate(img, kind) if img is not None else (None, None, {"reason": "no image"})
        except Exception as exc:
            x, y, info = None, None, {"reason": repr(exc)}
        self.log("locate", kind, x, y, info)
        if x is None:
            return tuple(fallback), False
        return (x, y), True


# ---------------------------------------------------------------- task logic

def pick(robot, per, kind, xy, approach_z, log, attempts=3):
    for attempt in range(attempts):
        if robot.ended:
            return False
        x, y = xy
        robot.move_to((x, y, approach_z), -1.0, tol=0.008, max_steps=150, name=kind + " hover")
        if approach_z > Z_HOVER_PICK + 0.02:
            robot.move_to((x, y, Z_HOVER_PICK), -1.0, tol=0.005, max_steps=80, name=kind + " hover2")
        else:
            robot.move_to((x, y, Z_HOVER_PICK), -1.0, tol=0.005, max_steps=40, name=kind + " hover fine")
        zt, zdone = Z_GRASP[kind], Z_GRASP_DONE[kind]

        def at_grasp(p, x=x, y=y, zdone=zdone):
            return p[2] <= zdone and math.hypot(p[0] - x, p[1] - y) < 0.005

        robot.move_to((x, y, zt), -1.0, max_steps=90, vmax=0.6, done_fn=at_grasp, name=kind + " descend")
        robot.hold(1.0, CLOSE_STEPS)
        g = robot.gap()
        log("gap after close", kind, g)
        robot.move_to((x, y, Z_CARRY), 1.0, tol=0.015, max_steps=100, name=kind + " lift")
        g2 = robot.gap()
        log("gap after lift", kind, g2)
        g_open = robot.open_gap
        if g2 is None or not g_open or g2 >= GAP_MISS_RATIO * g_open:
            return True
        log("grasp missed", kind, "attempt", attempt)
        robot.hold(-1.0, 8)
        robot.move_to((x, y, 0.62), -1.0, tol=0.02, max_steps=60, name="retreat")
        xy, ok = per.locate(kind, fallback=xy)
        approach_z = Z_HOVER_PICK
    return False


def place(robot, log, bxy, final=False):
    bx, by = bxy
    p = robot.pos()
    if p[2] < Z_CARRY - 0.03:
        robot.move_to((p[0], p[1], Z_CARRY), 1.0, tol=0.015, max_steps=60, name="raise")
    robot.move_to((bx, by, Z_CARRY), 1.0, tol=0.012, max_steps=150, name="to basket")
    robot.move_to((bx, by, Z_RELEASE), 1.0, tol=0.008, max_steps=100, name="lower into basket")
    robot.hold(-1.0, OPEN_STEPS)
    if not final:
        robot.move_to((bx, by, Z_AFTER_PLACE), -1.0, tol=0.02, max_steps=60, name="leave basket")
    else:
        robot.move_to((bx, by, Z_AFTER_PLACE), -1.0, tol=0.02, max_steps=40, name="leave basket final")


def main(ctx):
    os.makedirs(OUT_DIR, exist_ok=True)
    logf = open(os.path.join(OUT_DIR, "controller_log.txt"), "a")

    def log(*a):
        try:
            s = " ".join(x if isinstance(x, str) else json.dumps(x, default=str) for x in a)
        except Exception:
            s = " ".join(str(x) for x in a)
        line = "[%7.1f] %s" % (time.time() - t0, s)
        print(line)
        try:
            logf.write(line + "\n")
            logf.flush()
        except Exception:
            pass

    t0 = time.time()
    robot = Robot(ctx, log)
    try:
        robot.status()
        reply = robot.observe()
        meta = robot.last_meta
        log("observe keys", list(meta.keys())[:40])
        log("state", robot.state, "source", robot.state_source)
        if robot.state is None:
            # assume the fixed demo start pose
            robot.state = [-0.0585, 0.0, 0.6713, 3.1403, 0.0008, -0.0892, 0.0387, -0.0387]
            robot.blind_steps = 1
            log("STATE NOT FOUND; using demo start pose and dead reckoning")
        robot.open_gap = robot.gap()
        log("open gap", robot.open_gap)
        per = Perceiver(robot, log)
        img = per.agentview(reply)
        cream_xy, ok_c = per.locate("cream", img=img) if img is not None else (perc.CREAM_MEAN, False)
        choc_xy0, ok_h = per.locate("choc", img=img) if img is not None else (perc.CHOC_MEAN, False)
        log("initial", "cream", cream_xy, ok_c, "choc", choc_xy0, ok_h)
        bxy = perc.BASKET_MEAN

        # ---- cream
        okc = pick(robot, per, "cream", cream_xy, Z_HOVER_PICK, log)
        log("cream pick result", okc)
        place(robot, log, bxy)
        # ---- chocolate (re-perceive after the arm left the table area)
        choc_xy, ok = per.locate("choc", fallback=choc_xy0)
        if not ok:
            choc_xy = choc_xy0
        pick(robot, per, "choc", choc_xy, Z_CHOC_APPROACH, log)
        place(robot, log, bxy, final=True)
        # keep still (gripper open, arm above the basket) so the scorer can register success
        extra = 0
        while not robot.ended and extra < 60 and robot.remaining() > 0:
            robot.hold(-1.0, 5)
            extra += 5
        log("done", "steps", robot.steps, "complete", robot.complete, "ended", robot.ended)
    except Exception as exc:
        log("controller exception", repr(exc), traceback.format_exc())
    finally:
        ct = robot.call_times
        log("calls", len(ct), "mean call s", (sum(ct) / len(ct)) if ct else None, "elapsed", robot.elapsed())
        try:
            logf.close()
        except Exception:
            pass
