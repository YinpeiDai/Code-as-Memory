"""Closed-loop end-effector motion on top of Robot.step."""
import math
import numpy as np
from mcpio import log, EpisodeEnded
from geom import aa_to_R, R_to_aa, Rz, wrap90

POS_SCALE = 0.05
ROT_SCALE = 0.5


class Arm:
    def __init__(self, robot):
        self.r = robot
        s = robot.last.state
        self.R0 = aa_to_R(s[3:6])
        self.Rhold = self.R0.copy()
        try:
            tz = self.R0[:, 2]
            ang = math.acos(max(-1.0, min(1.0, -tz[2])))
            if 0.02 < ang < math.radians(25):
                ax = np.cross(tz, np.array([0, 0, -1.0]))
                ax = ax / (np.linalg.norm(ax) + 1e-12) * ang
                self.Rhold = aa_to_R(ax) @ self.R0
                log("levelling gripper to point down (tilt %.1f deg)" % math.degrees(ang))
        except Exception as e:
            log("level calc failed", e)
        self.rot_ok = True
        self.off = np.zeros(3)   # world = state + off
        self.grip = -1.0
        self.open_fs = float(s[6] + s[7])
        self.home = s[:3].copy()
        self.rot_bad = 0
        log("arm init pos", np.round(s[:3], 4), "aa", np.round(s[3:6], 3), "fingers", np.round(s[6:8], 4),
            "tool z-axis", np.round(self.R0[:, 2], 3))

    @property
    def state(self):
        return self.r.last.state

    def pos(self):
        return self.state[:3] + self.off

    def fingers(self):
        fs = float(self.state[6] + self.state[7])
        if self.grip < 0 and fs > self.open_fs:
            self.open_fs = fs
        return fs

    def R(self):
        return aa_to_R(self.state[3:6])

    def rot_cmd(self, k):
        if not self.rot_ok:
            return np.zeros(3), 0.0
        ea = R_to_aa(self.Rhold @ self.R().T)
        n = float(np.linalg.norm(ea))
        if n < 0.02:
            return np.zeros(3), n
        c = ea / (k * ROT_SCALE) * 0.8
        m = float(np.max(np.abs(c)))
        if m > 0.3:
            c = c * (0.3 / m)
        return c, n

    def hold(self, n=1, grip=None):
        if grip is not None:
            self.grip = float(grip)
        rows = []
        for _ in range(n):
            rows.append([0, 0, 0, 0, 0, 0, self.grip])
        if self.rot_ok:
            c, en = self.rot_cmd(max(1, n))
            if en > 0.02:
                rows = [[0, 0, 0, c[0], c[1], c[2], self.grip] for _ in range(n)]
        o = None
        for i in range(0, n, 50):
            o = self.r.step(rows[i:i + 50])
        return o

    def move(self, target, grip=None, tol=0.004, max_iter=60, vmax=0.6, rot_tol=0.03, name="move", stall_n=5):
        """Move to world target. Returns (ok, why)."""
        if grip is not None:
            self.grip = float(grip)
        target = np.asarray(target, dtype=float)
        hist = []
        rhist = []
        for it in range(max_iter):
            p = self.pos()
            e = target - p
            d = float(np.linalg.norm(e))
            _, en = self.rot_cmd(1)
            if d < tol and (en < rot_tol or not self.rot_ok):
                return True, "reached d=%.4f it=%d" % (d, it)
            hist.append(d)
            rhist.append(en)
            if len(hist) > stall_n and hist[-stall_n - 1] - d < 0.0015 and d >= tol:
                return False, "stall d=%.4f it=%d" % (d, it)
            if self.rot_ok and len(rhist) >= 5 and rhist[-1] > rhist[-5] + 0.05 and rhist[-1] > 0.1:
                self.rot_bad += 1
                log("rotation error growing", np.round(rhist[-5:], 3), "-> disabling rotation control")
                self.rot_ok = False
            k = 1 if d < 0.03 else int(min(4, math.ceil(d / (vmax * POS_SCALE))))
            cp = e / (k * POS_SCALE)
            m = float(np.max(np.abs(cp)))
            if m > vmax:
                cp = cp * (vmax / m)
            if d < 0.03:
                cp = cp * 0.9
            cr, _ = self.rot_cmd(k)
            row = [cp[0], cp[1], cp[2], cr[0], cr[1], cr[2], self.grip]
            self.r.step([row] * k)
        p = self.pos()
        return False, "max_iter d=%.4f" % float(np.linalg.norm(target - p))

    def set_yaw(self, dyaw):
        self.Rhold = Rz(dyaw) @ self.Rhold

    def finger_yaw(self):
        R = self.R()
        f = R[:, 1]
        return math.atan2(f[1], f[0])

    def descend_until_contact(self, z_stop, speed=0.25, max_steps=80, grip=None):
        """Move straight down until z stalls (contact) or z<=z_stop. Returns (contact, z)."""
        if grip is not None:
            self.grip = float(grip)
        zs = [self.pos()[2]]
        xy = self.pos()[:2].copy()
        stalled = 0
        speeds = []
        for i in range(max_steps):
            p = self.pos()
            if p[2] <= z_stop:
                return False, float(p[2])
            exy = (xy - p[:2]) / POS_SCALE
            cr, _ = self.rot_cmd(1)
            row = [float(np.clip(exy[0], -0.3, 0.3)), float(np.clip(exy[1], -0.3, 0.3)), -speed, cr[0], cr[1], cr[2], self.grip]
            self.r.step([row])
            z = self.pos()[2]
            dz = zs[-1] - z
            zs.append(z)
            if i < 4:
                speeds.append(dz)
            vref = max(0.15 * speed * POS_SCALE, float(np.median(speeds)) if speeds else speed * POS_SCALE)
            if i >= 4 and dz < 0.3 * vref:
                stalled += 1
                if stalled >= 2:
                    return True, float(z)
            else:
                stalled = 0
        return False, float(self.pos()[2])
