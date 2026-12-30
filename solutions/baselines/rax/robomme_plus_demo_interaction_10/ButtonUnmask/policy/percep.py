"""Perception for ButtonUnmask (live rgbd profile). Pure numpy/scipy/cv2."""
import numpy as np
from scipy import ndimage
try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def quat_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class Cam:
    """Camera in OpenCV convention: Xw = R @ pc + t, pc = ((u-cx)/f d, (v-cy)/f d, d)."""
    def __init__(self, K, R, t):
        self.K = np.asarray(K, float); self.R = np.asarray(R, float); self.t = np.asarray(t, float)

    @staticmethod
    def from_gl_pose(pose, K):
        R = quat_R(pose['quaternion_wxyz']) @ np.diag([1., -1., -1.])
        return Cam(K, R, pose['position_m'])

    @staticmethod
    def from_cv_extrinsic(E, K):
        E = np.asarray(E, float); R = E[:, :3]; t = E[:, 3]
        return Cam(K, R.T, -R.T @ t)

    def world(self, depth_m):
        h, w = depth_m.shape
        v, u = np.mgrid[0:h, 0:w]
        f, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        pc = np.stack([(u-cx)/f*depth_m, (v-cy)/fy*depth_m, depth_m], -1)
        return pc @ self.R.T + self.t

    def project(self, X):
        pc = (np.asarray(X, float) - self.t) @ self.R
        u = self.K[0, 0]*pc[..., 0]/pc[..., 2] + self.K[0, 2]
        v = self.K[1, 1]*pc[..., 1]/pc[..., 2] + self.K[1, 2]
        return u, v, pc[..., 2]


def hsv(rgb):
    x = np.asarray(rgb, float)/255.
    mx = x.max(-1); mn = x.min(-1); df = mx-mn+1e-9
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g-b)/df) % 6, np.where(mx == g, (b-r)/df+2, (r-g)/df+4))/6.
    h = np.where(mx-mn < 1e-6, 0, h)
    return np.stack([h*360., (mx-mn)/(mx+1e-9), mx], -1)


COLORS = ('red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple', 'pink')


def hue_name(h):
    if h < 12 or h >= 345: return 'red'
    if h < 50: return 'orange'
    if h < 72: return 'yellow'
    if h < 165: return 'green'
    if h < 195: return 'cyan'
    if h < 258: return 'blue'
    if h < 315: return 'purple'
    return 'pink'


WS = (-0.45, 0.35, -0.45, 0.45)  # x0,x1,y0,y1 workspace for objects


def in_ws(P):
    return (P[..., 0] > WS[0]) & (P[..., 0] < WS[1]) & (P[..., 1] > WS[2]) & (P[..., 1] < WS[3])


def detect_cubes(rgb, P, exclude=(), min_px=3):
    """Saturated elevated blobs. Returns list of (color, x, y, z, npix, u, v)."""
    H = hsv(rgb)
    z = P[..., 2]
    m = (z > 0.008) & (z < 0.05) & (H[..., 1] > 0.45) & (H[..., 2] > 0.25) & in_ws(P)
    for (ex, ey, er) in exclude:
        m &= (P[..., 0]-ex)**2 + (P[..., 1]-ey)**2 > er*er
    lab, n = ndimage.label(m)
    out = []
    for k in range(1, n+1):
        mk = lab == k
        c = int(mk.sum())
        if c < min_px:
            continue
        hues = H[..., 0][mk]
        # circular median-ish: use mode bin of names
        names = [hue_name(h) for h in hues]
        name = max(set(names), key=names.count)
        pts = P[mk]
        if pts[:, 2].max() < 0.024:
            continue
        vs, us = np.nonzero(mk)
        out.append((name, float(np.median(pts[:, 0])), float(np.median(pts[:, 1])),
                    float(pts[:, 2].max()), c, float(us.mean()), float(vs.mean())))
    return out


def detect_button(rgb, P, gripper_v=185):
    """Button = largest low elevated blob (all z < 0.06) at the start. Returns (x,y) or None."""
    z = P[..., 2]
    h = z.shape[0]
    valid = np.ones_like(z, bool)
    valid[gripper_v:, :] = False
    m = (z > 0.006) & in_ws(P) & valid
    lab, n = ndimage.label(m)
    best = None
    for k in range(1, n+1):
        mk = lab == k
        c = int(mk.sum())
        if c < 15:
            continue
        pts = P[mk]
        if pts[:, 2].max() > 0.06:
            continue
        ext = pts[:, :2].max(0) - pts[:, :2].min(0)
        if ext.max() > 0.12:
            continue
        if best is None or c > best[0]:
            best = (c, pts)
    if best is None:
        return None
    pts = best[1]
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    return float((lo[0]+hi[0])/2), float((lo[1]+hi[1])/2), float(pts[:, 2].max())


def tall_obstacles(P, zmin=0.1, gripper_v=185):
    z = P[..., 2]
    m = (z > zmin) & in_ws(P)
    m[gripper_v:, :] = False
    lab, n = ndimage.label(m)
    out = []
    for k in range(1, n+1):
        mk = lab == k
        if mk.sum() < 20:
            continue
        pts = P[mk]
        out.append((pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(), pts[:, 2].max()))
    return out


def min_area_angle(xy):
    """Angle (rad) of a square's edge in world xy, in [-pi/4, pi/4)."""
    xy = np.asarray(xy, np.float32)
    if cv2 is not None and len(xy) >= 5:
        (cx, cy), (w, h), ang = cv2.minAreaRect(xy*1000.)
        a = np.deg2rad(ang)
    else:
        c = xy - xy.mean(0)
        best = None
        for a0 in np.linspace(0, np.pi/2, 91, endpoint=False):
            ca, sa = np.cos(a0), np.sin(a0)
            r = c @ np.array([[ca, -sa], [sa, ca]])
            area = np.ptp(r[:, 0])*np.ptp(r[:, 1])
            if best is None or area < best[0]:
                best = (area, a0)
        a = best[1]
    return float((a + np.pi/4) % (np.pi/2) - np.pi/4)


def detect_bins(P, rgb=None, zlo=0.045, zhi=0.11, min_px=30):
    """Elevated box tops. Returns list of dict(x,y,ztop,yaw,npix,pts)."""
    z = P[..., 2]
    m = (z > zlo) & (z < zhi) & in_ws(P)
    if rgb is not None:
        H = hsv(rgb)
        m &= H[..., 1] < 0.3
    lab, n = ndimage.label(m)
    out = []
    for k in range(1, n+1):
        mk = lab == k
        if mk.sum() < min_px:
            continue
        pts = P[mk]
        out.append(pts)
    return out


def bin_near(P, x, y, r=0.045, rgb=None, zlo=0.045, zhi=0.11):
    """Localize the box whose top is near (x,y). Returns (cx, cy, ztop, yaw, n) or None."""
    z = P[..., 2]
    d2 = (P[..., 0]-x)**2 + (P[..., 1]-y)**2
    m = (z > zlo) & (z < zhi) & (d2 < r*r)
    if rgb is not None:
        H = hsv(rgb)
        m &= H[..., 1] < 0.3
    if m.sum() < 10:
        return None
    ztop = np.percentile(z[m], 90)
    top = m & (z > ztop - 0.008)
    # keep the connected component of the top closest to (x,y)
    lab, n = ndimage.label(top)
    best = None
    for k in range(1, n+1):
        mk = lab == k
        if mk.sum() < 8:
            continue
        pts = P[mk]
        c = pts[:, :2].mean(0)
        dd = np.hypot(c[0]-x, c[1]-y)
        if best is None or (mk.sum()/(1+30*dd)) > best[0]:
            best = (mk.sum()/(1+30*dd), pts)
    if best is None:
        return None
    pts = best[1]
    yaw = min_area_angle(pts[:, :2])
    # center via rotated bbox
    ca, sa = np.cos(yaw), np.sin(yaw)
    Rm = np.array([[ca, -sa], [sa, ca]])
    r2 = pts[:, :2] @ Rm
    cen = np.array([(r2[:, 0].min()+r2[:, 0].max())/2, (r2[:, 1].min()+r2[:, 1].max())/2]) @ Rm.T
    ext = np.ptp(r2, 0)
    return float(cen[0]), float(cen[1]), float(ztop), yaw, int(len(pts)), ext
