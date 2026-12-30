"""Robot interface: observation parsing, closed-loop pose control, logging."""
import base64, io, json, math, os, time
from scipy.spatial.transform import Rotation as Rot
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot

OUT = "/workspace/output"
POS_SCALE = 0.05
ROT_SCALE = 0.5


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    try:
        with open(os.path.join(OUT, "log.txt"), "a") as f:
            f.write(f"{time.time():.1f} {msg}\n")
    except Exception:
        pass


class Obs:
    def __init__(self, reply):
        blocks = reply.get("content", [])
        self.meta = json.loads(next(b["text"] for b in blocks if b.get("type") == "text"))
        self.state = np.array(self.meta.get("state", [np.nan] * 8), float)
        self.images = {}
        for att in self.meta.get("attachments", []):
            idx = att["content_index"]
            if idx < len(blocks) and blocks[idx].get("type") == "image":
                self.images[(att["camera"], att["kind"])] = blocks[idx]["data"]
        self.step_id = self.meta.get("step_id")
        self.ended = bool(self.meta.get("episode_ended", False))
        self.task_complete = bool(self.meta.get("task_complete", False))

    def rgb(self, cam):
        return np.array(Image.open(io.BytesIO(base64.b64decode(self.images[(cam, "rgb")]))).convert("RGB"))

    def depth(self, cam):
        d = np.array(Image.open(io.BytesIO(base64.b64decode(self.images[(cam, "depth")])))).astype(np.float64)
        return d * self.meta["depth"][cam].get("meters_per_unit", 0.001)

    def cam(self, cam):
        K = self.meta["camera_intrinsics"][cam]["matrix"]
        p = self.meta["camera_poses"][cam]
        return K, p["position_m"], p["quaternion_wxyz"]

    def save(self, tag):
        os.makedirs(OUT, exist_ok=True)
        for (cam, kind), data in self.images.items():
            if kind == "rgb" or tag.startswith("D"):
                with open(f"{OUT}/{tag}_{cam}_{kind}.png", "wb") as f:
                    f.write(base64.b64decode(data))
        with open(f"{OUT}/{tag}_meta.json", "w") as f:
            json.dump(self.meta, f)


def rot_of(state):
    return Rot.from_rotvec(state[3:6])


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.obs = None
        self.ended = False
        self.task_complete = False
        self.steps = 0
        self.grip = -1.0
        self.trace = []

    def observe(self):
        self.obs = Obs(self.ctx.call("arena_observe"))
        self._upd()
        return self.obs

    def _upd(self):
        o = self.obs
        self.ended = self.ended or o.ended
        self.task_complete = self.task_complete or o.task_complete
        if o.task_complete:
            log("TASK_COMPLETE reported at step", o.step_id)

    @property
    def pos(self):
        return self.obs.state[:3]

    @property
    def R(self):
        return rot_of(self.obs.state)

    @property
    def fingers(self):
        return float(self.obs.state[6] - self.obs.state[7])

    def step(self, rows):
        if self.ended:
            return self.obs
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        self.obs = Obs(self.ctx.call("arena_step", actions=rows))
        self.steps += len(rows)
        self._upd()
        self.trace.append((self.obs.step_id, [round(float(x), 4) for x in self.obs.state]))
        return self.obs

    def remaining(self):
        lim = self.obs.meta.get("episode_limits", {})
        return lim.get("remaining_episode_steps", 0)

    # ---- control ----
    def action_to(self, target, Rt=None, kp=2.0, kr=1.0, vmax=1.0, rows=1):
        err = np.asarray(target) - self.pos
        a = np.clip(kp * err / POS_SCALE / rows, -vmax, vmax)
        r = np.zeros(3)
        if Rt is not None:
            re = (Rt * self.R.inv()).as_rotvec()
            r = np.clip(kr * re / ROT_SCALE / rows, -1, 1)
        return list(a) + list(r) + [self.grip], np.linalg.norm(err), (np.linalg.norm(re) if Rt is not None else 0.0)

    def move_to(self, target, Rt=None, tol=0.006, rtol=0.05, max_steps=150, kp=2.0, vmax=1.0, rows=1, label=""):
        target = np.asarray(target, float)
        n = 0
        e = er = None
        best, stall = 1e9, 0
        while n < max_steps and not self.ended:
            a, e, er = self.action_to(target, Rt, kp=kp, vmax=vmax, rows=rows)
            if e < tol and er < rtol:
                break
            self.step([a] * rows)
            n += rows
            ef = e + 0.1 * er
            if ef < best - 0.002:
                best, stall = ef, 0
            else:
                stall += rows
            if stall > 20:
                log(f"move_to[{label}] STALL")
                break
        a, e, er = self.action_to(target, Rt)
        log(f"move_to[{label}] target={np.round(target,3)} pos={np.round(self.pos,3)} err={e:.4f} rerr={er:.3f} steps={n}")
        return e

    def goto(self, target, Rt=None, lin_step=0.012, ang_step=0.07, tol=0.008, rtol=0.05, max_steps=200,
             rows=2, label="", settle=40):
        """Interpolated move: position lerp + orientation slerp, then converge. Aborts on stall."""
        from scipy.spatial.transform import Slerp
        target = np.asarray(target, float)
        p0 = self.pos.copy()
        R0 = self.R
        R1 = Rt if Rt is not None else R0
        ang = float(np.linalg.norm((R1 * R0.inv()).as_rotvec()))
        dist = float(np.linalg.norm(target - p0))
        n = int(max(1, math.ceil(max(dist / lin_step, ang / ang_step) / rows)))
        sl = Slerp([0, 1], Rot.concatenate([R0, R1]))
        used = 0
        best = 1e9
        stall = 0
        for i in range(1, n + 1):
            if self.ended or used >= max_steps:
                break
            s = i / n
            pt = p0 + (target - p0) * s
            Ri = sl([s])[0]
            a, e, er = self.action_to(pt, Ri, kp=2.0, kr=1.0, vmax=1.0, rows=1)
            self.step([a] * rows)
            used += rows
            # stall check against the final target
            ef = np.linalg.norm(target - self.pos) + 0.1 * float(np.linalg.norm((R1 * self.R.inv()).as_rotvec()))
            if ef < best - 0.003:
                best, stall = ef, 0
            else:
                stall += rows
            if stall > 30:
                log(f"goto[{label}] STALL at step {used}")
                break
        e = self.move_to(target, R1, tol=tol, rtol=rtol, max_steps=min(settle, max(0, max_steps - used)),
                         rows=1, label=label + "/settle")
        return e

    def hold(self, n, Rt=None):
        tgt = self.pos.copy()
        for _ in range(n):
            if self.ended:
                break
            a, _, _ = self.action_to(tgt, Rt)
            self.step([a])

    def set_gripper(self, g, n=15, Rt=None, stop_open=None, tgt=None):
        """g=+1 close, -1 open. stop_open: stop opening when finger gap >= value (then hold)."""
        self.grip = g
        tgt = self.pos.copy() if tgt is None else np.asarray(tgt)
        for _ in range(n):
            if self.ended:
                break
            if stop_open is not None and self.fingers >= stop_open:
                self.grip = 0.0
            a, _, _ = self.action_to(tgt, Rt)
            self.step([a])
        log(f"gripper {g} fingers={self.fingers:.4f}")
        return self.fingers

    def path(self, waypoints, Rt=None, **kw):
        for w in waypoints:
            self.move_to(w, Rt, **kw)


def down_rot(yaw):
    """Gripper pointing down; yaw (rad) about world z relative to the home orientation family.
    Home orientation ~ rotvec (-pi,0,0): x->x, y->-y, z->-z. Fingers close along world y at yaw=0."""
    return Rot.from_euler("z", yaw) * Rot.from_rotvec([-math.pi, 0, 0])
