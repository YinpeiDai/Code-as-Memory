"""Tracking controller core for PickHighlight (shell-game variant)."""
import time
import numpy as np
import robo, motion, percep, tracker

Z_HOVER = 0.10
Z_GRASP = 0.018
Z_LIFT = 0.10
Z_PLACE = 0.022
ROWS_PER_CALL = 2


class Ctl:
    def __init__(self, ctx, log):
        self.rb = robo.Robot(ctx, log)
        self.log = log
        self.S = None
        self.button = None
        self.hl_phase = False
        self.t_last = None

    # ---------- stepping with tracking ----------
    def track(self, o):
        if self.S is None or not self.S.inited or o is None or o.state is None:
            return
        try:
            self.S.update(o, o.step_id if o.step_id is not None else self.rb.nsteps, hl_phase=self.hl_phase)
        except Exception as e:  # never crash on perception
            self.log(f"track error {e!r}")

    def step(self, rows):
        for i in range(0, len(rows), ROWS_PER_CALL):
            if self.rb.ended:
                return
            o = self.rb.step(rows[i:i+ROWS_PER_CALL])
            self.track(o)

    def hold(self, n, grip):
        self.step([[0, 0, 0, 0, 0, 0, grip]]*n)

    @property
    def remaining(self):
        r = self.rb.obs.remaining if self.rb.obs is not None else None
        return 1500 if r is None else r

    # ---------- motion ----------
    def move_to(self, target, yaw=None, grip=-1.0, tol=0.004, rtol=0.03, max_calls=80, vmax=1.0, gain=0.9):
        """target: xyz array or callable returning xyz (re-evaluated every call)."""
        best = 1e9; stall = 0
        for k in range(max_calls):
            if self.rb.ended:
                return False
            p = np.asarray(target() if callable(target) else target, float)
            e = p-self.rb.pos
            Rc = self.rb.rot
            y = motion.cur_yaw(Rc) if yaw is None else (yaw() if callable(yaw) else yaw)
            er = robo.R_to_axang(motion.target_R(y) @ Rc.T)
            en, ern = np.linalg.norm(e), np.linalg.norm(er)
            if en < tol and ern < rtol:
                return True
            if en < best-0.001 or ern > rtol:
                best = min(best, en); stall = 0
            else:
                stall += 1
                if stall > 8:
                    return False
            a = e/0.05*gain
            nrm = np.abs(a).max()
            if nrm > vmax:
                a = a*vmax/nrm
            ar = np.clip(er/0.5*0.8, -0.6, 0.6)
            self.step([list(a)+list(ar)+[grip]]*ROWS_PER_CALL)
        return False

    # ---------- perception setup ----------
    def find_button(self, o):
        for cam in ("wrist", "front"):
            try:
                b = percep.find_button(o, cam)
            except Exception:
                b = None
            if b is not None and b["n"] > 20:
                return b["xy"]
        return None

    def press_button(self):
        if self.button is None:
            self.log("no button known"); return False
        bx = self.button
        self.move_to([bx[0], bx[1], Z_HOVER], yaw=0.0, grip=1, tol=0.008)
        self.move_to([bx[0], bx[1], 0.05], yaw=0.0, grip=1, tol=0.004)
        zmin = 9
        for i in range(14):
            if self.rb.ended:
                return True
            self.step([[0, 0, -0.3, 0, 0, 0, 1]])
            zmin = min(zmin, self.rb.pos[2])
            if self.rb.pos[2] < 0.025:
                break
        self.log(f"press: zmin {zmin:.4f} pos {self.rb.pos.round(4)}")
        self.move_to([bx[0], bx[1], Z_HOVER], yaw=0.0, grip=1, tol=0.01)
        return zmin < 0.03

    # ---------- picking ----------
    def track_xy(self, k):
        return self.S.T.tracks[k]["xy"].copy()

    def track_moving(self, k):
        return np.linalg.norm(self.S.T.tracks[k]["v"]) > 0.0015

    def pick(self, k):
        """Pick track k, lift, verify, put back. Returns True if lifted while held."""
        tr = self.S.T.tracks[k]
        gy0 = self.grasp_yaw(k)
        gyaw = {"v": gy0}

        def yawf():
            return gyaw["v"]

        # go up first if low
        if self.rb.pos[2] < 0.07:
            self.move_to(np.r_[self.rb.pos[:2], Z_HOVER], grip=-1, tol=0.01)
        ok = self.move_to(lambda: np.r_[self.track_xy(k), Z_HOVER], yaw=yawf, grip=-1, tol=0.008)
        # wait while target is moving (swap in progress), up to 60 steps
        w = 0
        while self.track_moving(k) and w < 60 and not self.rb.ended:
            self.move_to(lambda: np.r_[self.track_xy(k), Z_HOVER], yaw=yawf, grip=-1, tol=0.01, max_calls=2)
            w += 2
        gyaw["v"] = self.grasp_yaw(k)
        self.move_to(lambda: np.r_[self.track_xy(k), Z_HOVER], yaw=yawf, grip=-1, tol=0.004)
        gyaw["v"] = self.grasp_yaw(k)
        self.move_to(lambda: np.r_[self.track_xy(k), 0.05], yaw=yawf, grip=-1, tol=0.004)
        xy = self.track_xy(k)
        self.move_to(np.r_[xy, Z_GRASP], yaw=yawf, grip=-1, tol=0.003, vmax=0.5)
        dxy = np.linalg.norm(self.track_xy(k)-xy)
        if dxy > 0.012:
            self.log(f"pick {k}: target moved {dxy:.3f} during descent; abort")
            self.move_to(np.r_[self.rb.pos[:2], Z_HOVER], yaw=yawf, grip=-1, tol=0.01)
            return False
        self.hold(6, 1)
        self.move_to(np.r_[xy, Z_LIFT], yaw=yawf, grip=1, tol=0.008)
        f = self.rb.fingers.sum()
        held = 0.012 < f < 0.07
        self.log(f"pick {k}: lifted fingers {f:.4f} held={held} pos {self.rb.pos.round(3)} step {self.rb.obs.step_id}")
        if held:
            self.S.T.tracks[k]["done"] = True
            px = self.rb.pos[:2].copy()
            self.move_to(np.r_[px, 0.045], yaw=yawf, grip=1, tol=0.005)
            self.move_to(np.r_[px, Z_PLACE], yaw=yawf, grip=1, tol=0.004, vmax=0.4)
            self.hold(6, -1)
            self.move_to(np.r_[px, Z_HOVER], yaw=yawf, grip=-1, tol=0.01)
        else:
            self.hold(4, -1)
        return held

    def grasp_yaw(self, k):
        tr = self.S.T.tracks[k]
        cy = tr["yaw"] if tr["yaw"] is not None else 0.0
        others = [t["xy"] for j, t in enumerate(self.S.T.tracks) if j != k and not t["held"]]
        try:
            return choose_yaw_clear(cy, motion.cur_yaw(self.rb.rot), tr["xy"], others)
        except Exception:
            return choose_yaw(cy, motion.cur_yaw(self.rb.rot))

    def next_target(self):
        cand = [k for k, tr in enumerate(self.S.T.tracks) if not tr["done"] and not tr.get("skip") and self.S.hl_score(k) >= 0.5]
        if not cand:
            return None
        p = self.rb.pos[:2]
        return min(cand, key=lambda k: np.linalg.norm(self.S.T.tracks[k]["xy"]-p))


def finger_clearance(yaw, xy, others):
    """Margin (m) of neighbouring cubes against the open-finger zone for gripper yaw (<0 = collision).
    Closing axis (gripper y) = (sin yaw, -cos yaw). Finger zone |a| < 0.055, |b| < 0.012, cube radius <= 0.028."""
    ax = np.array([np.sin(yaw), -np.cos(yaw)]); pe = np.array([np.cos(yaw), np.sin(yaw)])
    m = 1.0
    for q in others:
        d = np.asarray(q)-xy
        a, b = abs(d @ ax), abs(d @ pe)
        if a < 0.083 and b < 0.040:
            m = min(m, -min(0.083-a, 0.040-b))
    return m


def choose_yaw_clear(cube_yaw, cur, xy, others):
    cands = [cube_yaw + j*np.pi/2 for j in range(-3, 4)]
    cands = [c for c in cands if abs(c) <= np.pi/2+1e-6]
    def cost(c):
        cl = finger_clearance(c, xy, others)
        return (0 if cl >= 0 else 1, abs(c-cur) if cl >= 0 else -cl, abs(c-cur))
    return min(cands, key=cost)


def choose_yaw(cube_yaw, cur):
    cands = [cube_yaw + j*np.pi/2 for j in range(-3, 4)]
    cands = [c for c in cands if abs(c) <= np.pi/2+1e-6]
    return min(cands, key=lambda c: abs(c-cur))
