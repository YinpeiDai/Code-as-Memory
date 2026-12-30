"""Motion skills built on Robot + perception."""
import math, time
import numpy as np
from robot import *
from percep import *

OPEN, CLOSE = -1.0, 1.0
SAFE_Z = 0.13


def ang(v):
    return math.atan2(v[1], v[0])


def unit(v):
    v = np.asarray(v, float); n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def perp(v):
    return np.array([-v[1], v[0]])


def best_yaw(target_yaw, cur_yaw, period=2 * math.pi):
    """Equivalent yaw (mod period) closest to cur_yaw."""
    k = round((cur_yaw - target_yaw) / period)
    return target_yaw + k * period


def clamp_yaw(y, lim=2.7):
    # prefer representation inside [-lim, lim]
    while y > lim:
        y -= 2 * math.pi
    while y < -lim:
        y += 2 * math.pi
    return y


class Skills:
    def __init__(self, rb, log=print):
        self.rb = rb
        self.log = log
        self.yaw = 0.0  # commanded yaw (unwrapped)

    # ---------- basic moves ----------
    def goto(self, xyz, yaw=None, grip=None, speed=0.008, tol=0.004, max_steps=300, rtol=0.03):
        if yaw is not None:
            self.yaw = yaw
        xyz = np.asarray(xyz, float)
        if not pose_ok(xyz, self.yaw, q4min=-3.04, q7lim=2.85):
            self.log(f'WARNING goto target near limits {xyz.round(3)} yaw {self.yaw:.2f} q4 {q4_est(xyz):.2f} q7 {q7_est(xyz, self.yaw):.2f}')
        # route around the near-base region
        a = self.rb.obs.pos.copy()
        bad = [t for t in np.linspace(0, 1, 11) if q4_est(a + t * (xyz - a)) < -3.0]
        if bad and q4_est(xyz) >= -3.0 and q4_est(a) >= -3.0:
            mid = a + 0.5 * (xyz - a)
            v = mid[:2] - BASE; v = v / max(np.linalg.norm(v), 1e-6)
            for rr in (0.36, 0.42, 0.5):
                w = np.array([BASE[0] + v[0] * rr, BASE[1] + v[1] * rr, min(max(mid[2], 0.08), 0.2)])
                if q4_est(w) >= -2.9:
                    break
            self.log(f'routing via {w.round(3)}')
            self.rb.move_to(w, down_R(self.yaw), grip=grip, speed=speed, tol=0.01, rtol=0.05, max_steps=max_steps)
        R = down_R(self.yaw)
        return self.rb.move_to(xyz, R, grip=grip, speed=speed, tol=tol, rtol=rtol, max_steps=max_steps)

    def rotate_to(self, yaw, grip=None, max_steps=120):
        """Rotate in place in small increments (handles >180 deg turns)."""
        cur = self.yaw
        n = max(1, int(math.ceil(abs(yaw - cur) / 0.35)))
        for i in range(1, n + 1):
            y = cur + (yaw - cur) * i / n
            self.yaw = y
            self.rb.move_to(self.rb.obs.pos.copy(), down_R(y), grip=grip, speed=0.01, tol=0.01, rtol=0.05, max_steps=40)
        self.yaw = yaw

    def gripper(self, g, n=12):
        self.rb.hold(n, grip=g)

    def current_yaw(self):
        return yaw_of(self.rb.obs.R)

    def lift(self, z=SAFE_Z, speed=0.015, dmin=0.300):
        """Vertical move; near the base, drift radially outward so the elbow (q4) stays off its limit."""
        p0 = self.rb.obs.pos.copy()
        zs = np.linspace(p0[2], z, 8)
        worst = min(q4_est([p0[0], p0[1], zz]) for zz in zs)
        if worst >= -3.0:
            p = p0.copy(); p[2] = z
            self.goto(p, speed=speed, tol=0.006)
            return
        rel = p0[:2] - BASE; r0 = float(np.linalg.norm(rel)); ur = rel / max(r0, 1e-6)
        self.log(f'lift with elbow compensation from {p0.round(3)} (worst q4 {worst:.3f})')
        r = r0
        for zz in zs[1:]:
            need = math.sqrt(max(0.0, dmin * dmin - (zz - 0.13) ** 2))
            r = max(r, need)
            xy = BASE + ur * r
            self.goto([xy[0], xy[1], zz], speed=speed, tol=0.006, max_steps=60)

    # ---------- perception helpers ----------
    def scene(self):
        o = self.rb.observe()
        return tool_heads(find_objects(o))

    def home_view(self):
        """Move arm out of the front camera's view of the workspace."""
        p = self.rb.obs.pos.copy()
        self.goto([p[0], p[1], max(p[2], 0.25)], tol=0.02, speed=0.012)
        self.goto([-0.08, 0.0, 0.42], tol=0.02, speed=0.012)

    # ---------- tool grasp ----------
    def grasp_handle(self, t, zoff=0.010, yaw=None):
        Q = t['pts']
        top = Q[Q[:, 2] > Q[:, 2].max() - 0.003]
        c = top[:, :2].mean(0)
        d = t['dir']
        # visible-side bias correction: shift slightly away from the camera (camera at +x)
        c = c + np.array([-0.004, 0.0])
        if yaw is None:
            yaw = best_yaw(ang(d), self.yaw, math.pi)
            if abs(q7_est([c[0], c[1], 0.02], yaw)) > 2.5:
                yaw += math.pi if q7_est([c[0], c[1], 0.02], yaw) > 0 else -math.pi
        zg = max(0.012, t['handle_ztop'] - zoff)
        self.log(f'grasp handle at {c.round(3)} z={zg:.3f} yaw={yaw:.2f}')
        self.goto([c[0], c[1], SAFE_Z], yaw=yaw, grip=OPEN, speed=0.012, tol=0.01)
        self.goto([c[0], c[1], zg + 0.05], speed=0.012, tol=0.005)
        self.goto([c[0], c[1], zg], speed=0.006, tol=0.003)
        self.gripper(CLOSE, 15)
        w = float(self.rb.obs.grip.mean())
        self.log(f'grip width {w:.4f}')
        return w, np.array([c[0], c[1], zg]), yaw

    # ---------- held-tool geometry ----------
    def measure_head(self, approx_xy, kind):
        """With tool lifted, find pink head near approx_xy; return head centre (world) or None."""
        o = self.rb.observe()
        P, lab, above = scene_masks(o)
        m = (lab == 7) & above & (P[..., 2] > 0.03)
        best = None
        for c in components(m, 3):
            Q = P[c]; mu = Q[:, :2].mean(0)
            d = np.linalg.norm(mu - approx_xy)
            if d < 0.08 and (best is None or d < best[0]):
                best = (d, Q)
        if best is None:
            return None
        return best[1]

    def held_offset(self, head_xy, head_z=None):
        """Offset of a world point from the EE, expressed in the yaw frame."""
        rel = np.asarray(head_xy[:2]) - self.rb.obs.pos[:2]
        return Rz(-self.current_yaw())[:2, :2] @ rel

    def ee_for_point(self, offset, point_xy, yaw):
        return np.asarray(point_xy) - Rz(yaw)[:2, :2] @ offset


BASE = np.array([-0.615, 0.0])


def q4_est(xyz):
    """Elbow joint estimate fitted on expert data (limit -3.07)."""
    r = np.linalg.norm(np.asarray(xyz[:2]) - BASE)
    dz = xyz[2] + 0.27 - 0.40
    d = math.sqrt(r * r + dz * dz)
    return 3.2497 * d * d + 0.4443 * d - 3.4188


def q7_est(xyz, yaw_unwrapped):
    q1 = math.atan2(xyz[1] - BASE[1], xyz[0] - BASE[0])
    return q1 - yaw_unwrapped + 0.785


def wrist_reach(xyz):
    """Distance shoulder->wrist for a downward gripper (TCP+0.21 z). Expert max 0.783; IK failed at ~0.805."""
    r = np.linalg.norm(np.asarray(xyz[:2]) - BASE)
    return math.hypot(r, xyz[2] + 0.21 - 0.333)


def pose_ok(xyz, yaw=None, q4min=-3.0, q7lim=2.6):
    xyz = np.asarray(xyz, float)
    if q4_est(xyz) < q4min:
        return False
    r = np.linalg.norm(xyz[:2] - BASE)
    if r > 0.80 or xyz[0] > 0.30 or wrist_reach(xyz) > 0.785:
        return False
    if yaw is not None and abs(q7_est(xyz, yaw)) > q7lim:
        return False
    return True


def reach_ok(xy, z=0.025, yaw=None):
    return pose_ok([xy[0], xy[1], z], yaw)


def obstacle_points(res, exclude_xy=(), excl_r=0.05, zmin=0.028):
    P, lab, above = res['_P'], res['_lab'], res['_above']
    m = above & (P[..., 0] > -0.56) & (P[..., 2] > zmin) & (P[..., 2] < 0.22) & (lab != 9)
    Q = P[m][:, :2]
    keep = np.ones(len(Q), bool)
    for c in exclude_xy:
        keep &= np.linalg.norm(Q - np.asarray(c), axis=1) > excl_r
    return Q[keep]


def seg_clearance(Q, a, b):
    """Min distance from points Q to segment a-b (xy)."""
    if len(Q) == 0:
        return 1.0
    a = np.asarray(a); b = np.asarray(b); d = b - a; L2 = max(d @ d, 1e-9)
    t = np.clip(((Q - a) @ d) / L2, 0, 1)
    proj = a + t[:, None] * d
    return float(np.min(np.linalg.norm(Q - proj, axis=1)))


def watch_cube(sk, n_checks=40, hold=3, still_need=4, grip=None, log=print):
    """Hold still while the cube moves; return (last cube xy, reset_seen). Stops when the cube is still."""
    last = None; still = 0; first = None
    try:
        for i in range(n_checks):
            if sk.rb.ended:
                break
            sk.rb.hold(hold, grip=grip)
            c = find_objects(sk.rb.obs).get('cube', {}).get('xy')
            if c is None:
                continue
            if first is None:
                first = c
            if last is not None and np.linalg.norm(c - last) < 0.002:
                still += 1
                if still >= still_need:
                    last = c
                    break
            else:
                still = 0
            last = c
    except ResetDetected:
        return last, True
    return last, False
