import json, time
import numpy as np
import obs as obsmod

LOG = []

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)

class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.last = None
        self.ended = False
        self.complete = False
        self.remaining = None

    def _update(self, reply):
        o = obsmod.parse(reply)
        m = o["meta"]
        self.ended = bool(m.get("episode_ended", False))
        if m.get("task_complete") or (m.get("transition") or {}).get("task_complete"):
            self.complete = True
        if (m.get("transition") or {}).get("episode_ended"):
            self.ended = True
        lim = m.get("episode_limits") or {}
        self.remaining = lim.get("remaining_episode_steps", self.remaining)
        self.last = o
        return o

    def observe(self):
        return self._update(self.ctx.call("arena_observe"))

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        out = None
        for i in range(0, len(rows), 100):
            if self.ended:
                break
            out = self._update(self.ctx.call("arena_step", actions=rows[i:i+100]))
        return out

    @property
    def pos(self):
        return self.last["state"][:3]

    @property
    def grip(self):
        return self.last["state"][6:8]

from geom import rotvec_to_R, R_to_rotvec, Rz

DOWN = np.diag([1.0, -1.0, -1.0])

def down_R(yaw):
    return Rz(yaw) @ DOWN

def wrap_yaw(a):
    # gripper symmetric under 180 deg
    while a > np.pi / 2: a -= np.pi
    while a < -np.pi / 2: a += np.pi
    return a

def near_yaw(target, current, lim=np.pi / 2 + 0.35):
    """Gripper-equivalent yaw (mod pi) nearest to current, kept within +-lim."""
    best = None
    for k in (-2, -1, 0, 1, 2):
        a = target + k * np.pi
        if abs(a) > lim:
            continue
        if best is None or abs(a - current) < abs(best - current):
            best = a
    return wrap_yaw(target) if best is None else best

def cur_yaw(state):
    R = rotvec_to_R(state[3:6])
    x = R[:, 0]
    return np.arctan2(x[1], x[0])

POS_RATIO = 0.26   # measured: action 0.5 -> ~6.5 mm/step steady (0.26 of the 25 mm commanded)
ROT_RATIO = 0.20   # assumed, conservative

def plan_rows(e, re, n, gain, vmax, rgain, grip):
    """Open-loop rows for n steps using the first-order response model."""
    rows = []
    e = np.array(e, float); re = np.array(re, float)
    for _ in range(n):
        a = np.clip(gain * e, -vmax, vmax)
        r = np.clip(rgain * re, -1, 1)
        rows.append(list(a) + list(r) + [grip])
        e = e - 0.05 * POS_RATIO * a
        re = re - 0.5 * ROT_RATIO * r
    return rows

def move_to(rb, target, yaw=None, grip=-1.0, tol=0.006, rot_tol=0.03, max_steps=150,
            chunk=4, gain=12.0, vmax=1.0, rgain=2.0, plan=10):
    """Closed-loop Cartesian move; each call sends a short planned sequence. Returns dict(ok, err, steps)."""
    target = np.asarray(target, float)
    steps = 0
    if rb.last is None:
        rb.observe()
    Rt = down_R(yaw if yaw is not None else cur_yaw(rb.last["state"]))
    stall = 0; prev_err = None; prev_rn = 0.0
    while steps < max_steps and not rb.ended:
        st = rb.last["state"]
        e = target - st[:3]
        Rc = rotvec_to_R(st[3:6])
        re = R_to_rotvec(Rt @ Rc.T)
        en = np.linalg.norm(e); rn = np.linalg.norm(re)
        if en < tol and rn < rot_tol:
            return {"ok": True, "err": en, "rerr": rn, "steps": steps}
        if en > 0.03 or rn > 0.15:
            n = max(chunk, plan)
        elif en > 0.012:
            n = 4
        else:
            n = 2
        n = int(min(n, max_steps - steps)) or 1
        rb.step(plan_rows(e, re, n, gain, vmax, rgain, grip))
        steps += n
        st2 = rb.last["state"]
        en2 = np.linalg.norm(target - st2[:3])
        rn2 = np.linalg.norm(R_to_rotvec(Rt @ rotvec_to_R(st2[3:6]).T))
        if en - en2 < 0.0005 * n / 2 and en2 > tol and rn - rn2 < 0.005:
            stall += 1
        else:
            stall = 0
        if stall >= 5:
            return {"ok": False, "err": en2, "rerr": rn2, "steps": steps, "why": "stall"}
    st = rb.last["state"]
    return {"ok": False, "err": float(np.linalg.norm(target - st[:3])), "steps": steps, "why": "timeout"}

def gripper(rb, val, n=12):
    st = rb.last["state"]
    rb.step([[0, 0, 0, 0, 0, 0, val]] * n)
    return rb.last["state"][6:8]
