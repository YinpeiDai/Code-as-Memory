"""ButtonUnmask controller (plus env, live reveal).

Timeline seen live: cubes appear in waves, white bins drop on them; we must
press the button, then lift the bins hiding the named cubes in order.
"""
import json, base64, io, os, time, math, traceback
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation as Rot

VERSION = "bu-v4"
OUT = "/workspace/output"
GAIN = 0.39            # fraction of commanded delta reached per step
BTN_TOP = 0.034
PRESS_Z = 0.022
BIN_TOP = 0.073
GRASP_Z = 0.062
HOVER_Z = 0.24
WATCH_Z = 0.42
QUIET_STEPS = 22
MAX_WATCH_STEP = 420
LIFT_Z = 0.20
COLORS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "gray", "white"]

LOG = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        LOG.write(s + "\n"); LOG.flush()
    except Exception:
        pass


def hue_name(h, s, v):
    # PIL hue 0-255
    if h < 12 or h >= 236:
        return "red" if s > 170 else "pink"
    if h < 36: return "orange"
    if h < 56: return "yellow"
    if h < 115: return "green"
    if h < 150: return "cyan"
    if h < 185: return "blue"
    if h < 222: return "purple"
    return "pink"


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = None
        self.imgs = None
        self.ended = False
        self.complete = False
        self.nsteps = 0
        self.tracker = None
        self.cache = None

    # ---------- io ----------
    def _parse(self, res):
        meta, imgs = None, []
        for b in res.get("content", []):
            if b.get("type") == "text" and meta is None:
                try:
                    meta = json.loads(b["text"])
                except Exception:
                    pass
            elif b.get("type") == "image":
                imgs.append(b)
        if meta is not None:
            self.meta, self.imgs, self.cache = meta, imgs, None
            if meta.get("episode_ended"):
                self.ended = True
            tr = meta.get("transition") or {}
            if tr.get("task_complete") or meta.get("task_complete"):
                self.complete = True
            if tr.get("episode_ended"):
                self.ended = True
        return meta

    def observe(self):
        self._parse(self.ctx.call("plus_observe"))
        if self.tracker: self.tracker.update(self)
        return self.meta

    def step(self, rows, track=True):
        if self.ended:
            return self.meta
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            self._parse(self.ctx.call("plus_step", actions=rows))
        except RuntimeError as e:
            if "ended" in str(e):
                self.ended = True
                return self.meta
            raise
        self.nsteps += len(rows)
        if track and self.tracker:
            self.tracker.update(self)
        return self.meta

    @property
    def sid(self):
        return self.meta.get("step_id", 0)

    @property
    def state(self):
        return np.array(self.meta["state"], float)

    def yaw(self):
        R = Rot.from_rotvec(self.state[3:6]).as_matrix()
        return math.atan2(R[1, 0], R[0, 0])

    def fingers(self):
        s = self.state
        return float(s[6] + s[7]) if len(s) >= 8 else 0.0

    # ---------- images ----------
    def views(self):
        if self.cache is not None:
            return self.cache
        out = {}
        for a in self.meta.get("attachments", []):
            try:
                b = self.imgs[a["content_index"] - 1]
                im = Image.open(io.BytesIO(base64.b64decode(b["data"])))
                out[(a["camera"], a["kind"])] = im
            except Exception:
                pass
        res = {}
        for cam in ("front", "wrist"):
            if (cam, "rgb") not in out or (cam, "depth") not in out:
                continue
            rgb = np.array(out[(cam, "rgb")].convert("RGB"))
            hsv = np.array(out[(cam, "rgb")].convert("RGB").convert("HSV"))
            dep = np.array(out[(cam, "depth")]).astype(float) * 0.001
            cp = self.meta["camera_poses"][cam]
            q = cp["quaternion_wxyz"]
            Rm = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            t = np.array(cp["position_m"], float)
            K = np.array(self.meta["camera_intrinsics"][cam]["matrix"], float)
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            H, W = dep.shape
            v, u = np.mgrid[0:H, 0:W]
            pc = np.stack([(u - cx) / fx * dep, -(v - cy) / fy * dep, -dep], -1)
            P = pc @ Rm.T + t
            P[dep <= 0] = np.nan
            res[cam] = dict(rgb=rgb.astype(int), hsv=hsv.astype(int), P=P, dep=dep)
        self.cache = res
        return res

    # ---------- motion ----------
    def move_to(self, xyz, yaw=None, grip=1.0, tol=0.004, maxsteps=80, vmax=0.045, chunk=3, ytol=0.03):
        xyz = np.array(xyz, float)
        n = 0
        while n < maxsteps and not self.ended:
            s = self.state
            e = xyz - s[:3]
            ey = 0.0
            if yaw is not None:
                ey = (yaw - self.yaw() + math.pi) % (2 * math.pi) - math.pi
            if np.linalg.norm(e) < tol and abs(ey) < ytol:
                return True
            c = max(1, min(chunk, int(np.linalg.norm(e) / 0.01) + 1))
            d = e * 0.9 / (c * GAIN)
            nn = np.linalg.norm(d)
            if nn > vmax / 0.05 * 0.05:
                d = d * vmax / nn
            dr = float(np.clip(ey * 0.9 / (c * GAIN) / 0.5, -0.6, 0.6))
            row = list(d / 0.05) + [0.0, 0.0, dr, grip]
            self.step([row] * c)
            n += c
        return False

    def hold(self, n, grip):
        for _ in range(n):
            self.step([[0, 0, 0, 0, 0, 0, grip]])


class Tracker:
    """Track coloured cubes in every observation; remember last seen position per cube."""

    def __init__(self, button_xy):
        self.cubes = []   # dict(color, pos, first, last, n)
        self.button_xy = np.array(button_xy[:2]) if button_xy is not None else None
        self.bin_events = []
        self.last_new = 0
        self.last_new_col = 0
        self.last_new_any = 0
        self.white_hist = []

    def detect(self, rob):
        dets = []
        V = rob.views()
        for cam, d in V.items():
            hsv, rgb, P = d["hsv"], d["rgb"], d["P"]
            h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            z = P[..., 2]
            ok = np.isfinite(z) & (z < 0.06) & (z > 0.002)
            col = (((s > 200) & (v > 60)) | ((h > 32) & (h < 250) & (s > 90) & (v > 40))) & ok
            lab, n = ndimage.label(col)
            for i in range(1, n + 1):
                m = lab == i
                k = int(m.sum())
                if k < 6:
                    continue
                pts = P[m]
                pos = np.nanmedian(pts, 0)
                hh = hsv[m]
                hm = float(np.median(hh[:, 0]))
                name = hue_name(hm, float(np.median(hh[:, 1])), float(np.median(hh[:, 2])))
                ext = np.nanmax(pts[:, :2], 0) - np.nanmin(pts[:, :2], 0)
                if max(ext) > 0.06 or pos[2] < 0.015:
                    continue
                dets.append((name, pos, cam, k))
            # gray / white small cubes: low-sat compact blobs entirely below z 0.035
            wh = (rgb.max(2) - rgb.min(2) < 30) & (rgb.min(2) > 90) & np.isfinite(z)
            lab, n = ndimage.label(wh)
            for i in range(1, n + 1):
                m = lab == i
                k = int(m.sum())
                if k < 6:
                    continue
                pts = P[m]
                zmax = np.nanpercentile(pts[:, 2], 95)
                pos = np.nanmedian(pts, 0)
                ext = np.nanmax(pts[:, :2], 0) - np.nanmin(pts[:, :2], 0)
                if zmax > 0.05 or max(ext) > 0.05 or pos[2] < 0.015:
                    continue
                if self.button_xy is not None and np.linalg.norm(pos[:2] - self.button_xy) < 0.05:
                    continue
                if any(math.hypot(pos[0] - ox, pos[1] - oy) < 0.06 for ox, oy, _ in OBST):
                    continue
                if np.linalg.norm(pos[:2] - rob.state[:2]) < 0.05 and rob.state[2] < 0.15:
                    continue
                hi = np.isfinite(z) & (z > 0.055)
                if hi.any():
                    Q = P[hi][:, :2]
                    if (np.linalg.norm(Q - pos[:2], axis=1) < 0.045).any():
                        continue
                dets.append(("gray", pos, cam, k))
        return dets

    def update(self, rob):
        try:
            dets = self.detect(rob)
        except Exception as e:
            log("tracker err", e)
            return
        sid = rob.sid
        if not hasattr(self, "static"):
            self.static = []
        if sid <= 2:
            for name, pos, cam, k in dets:
                self.static.append((name, pos.copy()))
            log(f"[track] step {sid} static objects:", [(n, np.round(p, 3).tolist()) for n, p, _, _ in dets])
            return
        for name, pos, cam, k in dets:
            if self.button_xy is not None and np.linalg.norm(pos[:2] - self.button_xy) < 0.06:
                continue
            if any(n == name and np.linalg.norm(p[:2] - pos[:2]) < 0.05 for n, p in self.static):
                continue
            best = None
            for c in self.cubes:
                if c["color"] == name and np.linalg.norm(c["pos"][:2] - pos[:2]) < 0.04:
                    best = c
            if best is None:
                c = dict(color=name, pos=pos.copy(), first=sid, last=sid, n=1, cams={cam})
                self.cubes.append(c)
                self.last_new = sid
                log(f"[track] step {sid} NEW {name} at {np.round(pos,3)} via {cam} k={k}")
            else:
                w = 0.3 if cam == "front" else 0.5
                best["pos"] = (1 - w) * best["pos"] + w * pos if best["n"] > 0 else pos
                best["last"] = sid
                best["n"] += 1
                if best["n"] == 3:
                    if best["color"] != "gray":
                        self.last_new_col = sid
                    self.last_new_any = sid
                    log(f"[track] step {sid} confirmed {best['color']} at {np.round(best['pos'], 3)}")
                best["cams"].add(cam)

    def real(self):
        return [c for c in self.cubes if c["n"] >= 3]

    def visible(self, sid, window=2, skip_gray=False):
        return [c for c in self.real() if sid - c["last"] <= window and not (skip_gray and c["color"] == "gray")]

    def find_all(self, color):
        if color == "white": color = "gray"
        return sorted([c for c in self.real() if c["color"] == color], key=lambda c: c["first"])

    def find(self, color):
        if color == "white": color = "gray"
        cs = [c for c in self.real() if c["color"] == color]
        if not cs:
            return None
        return max(cs, key=lambda c: (c["n"]))


def snap(rob, tag):
    try:
        for a in rob.meta.get("attachments", []):
            if a["kind"] == "rgb":
                b = rob.imgs[a["content_index"] - 1]
                open(os.path.join(OUT, f"snap_{rob.sid:04d}_{tag}_{a['camera']}.png"), "wb").write(base64.b64decode(b["data"]))
    except Exception as e:
        log("snap err", e)


def find_button(rob):
    """Button = the only low compact object on the empty table at step 0 (colour-agnostic)."""
    V = rob.views()
    best = []
    for cam in ("wrist", "front"):
        if cam not in V: continue
        P, dep = V[cam]["P"], V[cam]["dep"]
        z = P[..., 2]
        m0 = np.isfinite(z) & (z > 0.012) & (z < 0.06) & (dep > 0.12)
        lab, n = ndimage.label(m0)
        for i in range(1, n + 1):
            m = lab == i
            if m.sum() < 10: continue
            pts = P[m]
            ext = np.nanmax(pts[:, :2], 0) - np.nanmin(pts[:, :2], 0)
            if max(ext) > 0.10 or max(ext) < 0.02: continue
            c = np.nanmedian(pts, 0)
            if any(math.hypot(c[0] - ox, c[1] - oy) < 0.07 for ox, oy, _ in OBST): continue
            if np.linalg.norm(c[:2] - rob.state[:2]) < 0.06 and cam == "wrist" and np.nanmin(dep[m]) < 0.15: continue
            zt = np.nanpercentile(pts[:, 2], 90)
            topm = pts[:, 2] > zt - 0.012
            ctr = np.nanmean(pts[topm], 0)
            best.append((int(m.sum()) * (2 if cam == "wrist" else 1), ctr, cam, float(zt)))
    if not best:
        return None
    best.sort(key=lambda b: -b[0])
    log("button candidates", [(b[0], np.round(b[1], 3).tolist(), b[2], round(b[3], 3)) for b in best[:4]])
    return best[0][1]


def bins_near(rob, xy, radius=0.07):
    """Detect bin tops near xy in wrist view. returns list (center, yaw, npts, dist)."""
    V = rob.views()
    out = []
    for cam in ("wrist", "front"):
        if cam not in V: continue
        rgb, P = V[cam]["rgb"], V[cam]["P"]
        z = P[..., 2]
        top = (rgb.max(2) - rgb.min(2) < 40) & (rgb.max(2) > 90) & np.isfinite(z) & (z > BIN_TOP - 0.008) & (z < BIN_TOP + 0.01)
        lab, n = ndimage.label(top)
        for i in range(1, n + 1):
            m = lab == i
            if m.sum() < 8: continue
            pts = P[m][:, :2]
            c = pts.mean(0)
            ext = pts.max(0) - pts.min(0)
            if max(ext) > 0.08 or max(ext) < 0.015: continue
            dist = float(np.linalg.norm(c - np.asarray(xy[:2])))
            if dist > radius: continue
            yaw, side = rect_yaw(pts)
            out.append(dict(center=c, yaw=yaw, side=side, n=int(m.sum()), dist=dist, cam=cam))
        if out and cam == "wrist":
            break
    out.sort(key=lambda d: d["dist"])
    return out


def rect_yaw(pts):
    best = None
    c = pts.mean(0)
    q = pts - c
    for deg in np.arange(-45, 45, 1.0):
        a = math.radians(deg)
        R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        r = q @ R.T
        ext = r.max(0) - r.min(0)
        area = ext[0] * ext[1]
        if best is None or area < best[0]:
            best = (area, a, ext)
    return best[1], best[2]


OBST = []   # list of (x, y, ztop)


def find_obstacles(rob):
    V = rob.views()
    pts = []
    for cam in ("wrist", "front"):
        if cam not in V: continue
        P, dep = V[cam]["P"], V[cam]["dep"]
        m = np.isfinite(P[..., 2]) & (P[..., 2] > 0.10) & (dep > 0.12)
        Q = P[m]
        tcp = rob.state[:3]
        far = np.linalg.norm(Q[:, :2] - tcp[:2], axis=1) > 0.12
        Q = Q[far & (Q[:, 2] < tcp[2] - 0.05) & (Q[:, 0] > -0.42) & (np.abs(Q[:, 1]) < 0.45)]
        pts.append(Q)
    Q = np.concatenate(pts) if pts else np.zeros((0, 3))
    out = []
    if len(Q):
        # coarse 2cm grid
        g = {}
        for x, y, z in Q:
            k = (int(round(x / 0.02)), int(round(y / 0.02)))
            g[k] = max(g.get(k, 0), z)
        out = [(k[0] * 0.02, k[1] * 0.02, z) for k, z in g.items() if z > 0.10]
    log("obstacles cells", len(out), "max z", max([o[2] for o in out]) if out else None,
        "xy range", (np.round(np.min([o[:2] for o in out], 0), 3).tolist(), np.round(np.max([o[:2] for o in out], 0), 3).tolist()) if out else None)
    return out


def clearance(a, b, margin=0.13):
    if not OBST: return 0.0
    a = np.asarray(a[:2]); b = np.asarray(b[:2]); d = b - a; L = float(d @ d)
    best = 0.0
    for x, y, z in OBST:
        p = np.array([x, y])
        t = 0.0 if L < 1e-9 else float(np.clip((p - a) @ d / L, 0, 1))
        if np.linalg.norm(a + t * d - p) < margin:
            best = max(best, z + 0.08)
    return best


def goto(rob, xyz, yaw=None, grip=1.0, **kw):
    cur = rob.state[:3]
    xyz = np.asarray(xyz, float)
    if np.linalg.norm(xyz[:2] - cur[:2]) > 0.03:
        zt = max(cur[2], xyz[2], clearance(cur, xyz))
        if zt > cur[2] + 0.01:
            rob.move_to([cur[0], cur[1], zt], yaw=None, grip=grip, tol=0.01)
        if zt > xyz[2] + 0.01:
            rob.move_to([xyz[0], xyz[1], zt], yaw=yaw, grip=grip, tol=0.01)
    return rob.move_to(xyz, yaw=yaw, grip=grip, **kw)


def press_button(rob, bxy):
    log("press: approach", np.round(bxy, 3))
    if clearance(rob.state[:3], bxy) <= 0.0:
        rob.move_to([bxy[0], bxy[1], 0.07], yaw=0.0, grip=1.0, tol=0.008, vmax=0.05, chunk=2)
    else:
        goto(rob, [bxy[0], bxy[1], 0.07], yaw=0.0, grip=1.0, tol=0.008, vmax=0.05, chunk=2)
    rob.move_to([bxy[0], bxy[1], 0.05], yaw=0.0, grip=1.0, tol=0.003, vmax=0.03)
    rob.move_to([bxy[0], bxy[1], PRESS_Z], yaw=None, grip=1.0, tol=0.003, vmax=0.015, maxsteps=25)
    log("press: bottom z", round(rob.state[2], 4), "step", rob.sid)
    snap(rob, "press")
    rob.hold(4, 1.0)
    rob.move_to([bxy[0], bxy[1], 0.12], yaw=None, grip=1.0, tol=0.01, vmax=0.045)
    log("press: done step", rob.sid)


def pick(rob, target_pos, place_back):
    p = np.array(target_pos, float)
    for attempt in range(4):
        if rob.ended: return False
        goto(rob, [p[0], p[1], max(HOVER_Z, clearance(p, p, 0.10))], yaw=0.0, grip=-1.0, tol=0.006)
        rob.hold(1, -1.0)
        snap(rob, f"hover{attempt}")
        bs = bins_near(rob, p, 0.07)
        log(f"pick attempt {attempt}: bins near {np.round(p,3)}:", [(np.round(b['center'],3).tolist(), round(math.degrees(b['yaw']),1), b['n'], round(b['dist'],3)) for b in bs])
        if not bs:
            bc, by = p[:2], 0.0
        else:
            bc, by = bs[0]["center"], bs[0]["yaw"]
        # refine closer
        rob.move_to([bc[0], bc[1], 0.15], yaw=by, grip=-1.0, tol=0.004)
        rob.hold(1, -1.0)
        bs2 = bins_near(rob, bc, 0.04)
        if bs2:
            bc, by = bs2[0]["center"], bs2[0]["yaw"]
            log("refined", np.round(bc, 3), round(math.degrees(by), 1), bs2[0]["n"])
        rob.move_to([bc[0], bc[1], 0.11], yaw=by, grip=-1.0, tol=0.003)
        zg = GRASP_Z - 0.004 * attempt
        rob.move_to([bc[0], bc[1], zg], yaw=by, grip=-1.0, tol=0.003, vmax=0.02, maxsteps=40)
        log("grasp at", np.round(rob.state[:3], 4), "yaw", round(math.degrees(rob.yaw()), 1))
        rob.hold(8, 1.0)
        f0 = rob.fingers()
        rob.move_to([bc[0], bc[1], LIFT_Z], yaw=None, grip=1.0, tol=0.01, vmax=0.03)
        f1 = rob.fingers()
        log(f"fingers closed {f0:.4f} after lift {f1:.4f} step {rob.sid} complete={rob.complete}")
        snap(rob, "lift")
        if f1 > 0.006:
            if place_back and not rob.complete:
                rob.move_to([bc[0], bc[1], GRASP_Z + 0.008], yaw=None, grip=1.0, tol=0.004, vmax=0.03)
                rob.hold(4, -1.0)
                rob.move_to([bc[0], bc[1], 0.15], yaw=None, grip=-1.0, tol=0.01)
            return True
        rob.hold(3, -1.0)
        p = np.array([bc[0], bc[1], 0])
    return False


def all_bins(rob):
    V = rob.views()
    cs = []
    for cam in ("wrist", "front"):
        if cam not in V: continue
        P, rgb = V[cam]["P"], V[cam]["rgb"]
        z = P[..., 2]
        top = (rgb.max(2) - rgb.min(2) < 40) & (rgb.max(2) > 90) & np.isfinite(z) & (z > BIN_TOP - 0.008) & (z < BIN_TOP + 0.01) & (P[..., 0] > -0.4)
        lab, n = ndimage.label(top)
        for i in range(1, n + 1):
            m = lab == i
            if m.sum() < 8: continue
            pts = P[m][:, :2]
            ext = pts.max(0) - pts.min(0)
            if max(ext) > 0.08 or max(ext) < 0.015: continue
            c = pts.mean(0)
            if any(math.hypot(c[0] - ox, c[1] - oy) < 0.05 for ox, oy, _ in OBST): continue
            if not any(np.linalg.norm(c - d) < 0.03 for d in cs):
                cs.append(c)
    return cs


def gamble(rob, plan):
    last = plan[-1][1]["pos"]
    rob.move_to([last[0], last[1], GRASP_Z + 0.008], yaw=None, grip=1.0, tol=0.005, vmax=0.03)
    rob.hold(4, -1.0)
    goto(rob, [0.0, 0.0, WATCH_Z], yaw=0.0, grip=-1.0, tol=0.01, vmax=0.05)
    rob.hold(1, -1.0)
    bins = all_bins(rob)
    known = [c["pos"][:2] for c in rob.tracker.real()]
    cand = [b for b in bins if all(np.linalg.norm(b - k) > 0.035 for k in known)]
    log("gamble: bins", len(bins), "unmatched", [np.round(b, 3).tolist() for b in cand])
    for b in cand:
        if rob.ended or rob.complete or rob.sid > 1500 - 110: break
        ok = pick(rob, [b[0], b[1], 0.03], place_back=True)
        log("gamble pick", np.round(b, 3), ok, "step", rob.sid, "complete", rob.complete)


def parse_targets(instr):
    s = instr.lower()
    s = s.split("button", 1)[-1] if "button" in s else s
    found = []
    import re
    for m in re.finditer(r"hiding (the|all|every|both)?\s*(\w+) cubes?", s):
        allf = m.group(1) in ("all", "every", "both") or m.group(0).endswith("cubes")
        found.append((m.group(2), allf))
    if not found:
        idx = sorted((s.find(c), c) for c in COLORS if s.find(c) >= 0)
        found = [(c, False) for _, c in idx]
    return found


def run(ctx):
    rob = Robot(ctx)
    rob.observe()
    instr = rob.meta.get("instruction", "")
    targets = parse_targets(instr)
    log("instruction:", instr, "targets:", targets)
    global OBST
    try:
        OBST = find_obstacles(rob)
    except Exception as e:
        log("obstacle err", e); OBST = []
    bpos = find_button(rob)
    log("button at", None if bpos is None else np.round(bpos, 3))
    if bpos is None:
        bpos = np.array([-0.17, 0.0, BTN_TOP])
    rob.tracker = Tracker(bpos)
    rob.tracker.update(rob)
    # Press the button immediately (episode ends ~step 89 otherwise?)
    press_button(rob, bpos)
    # Watch the reveal from high up (wrist sees whole table) until the waves stop.
    W = [0.5 * bpos[0], 0.5 * bpos[1], WATCH_Z]
    if clearance(rob.state[:3], W) <= 0.0:
        rob.move_to(W, yaw=0.0, grip=1.0, tol=0.01, vmax=0.05, chunk=2)
    else:
        goto(rob, W, yaw=0.0, grip=1.0, tol=0.01, vmax=0.05, chunk=2)
    tr = rob.tracker
    skipg = not any(c in ("gray", "white") for c, _ in targets)
    t_hide = rob.sid
    was_vis = True
    while not rob.ended and rob.sid < MAX_WATCH_STEP:
        vis = tr.visible(rob.sid, skip_gray=skipg)
        if vis:
            was_vis = True
        elif was_vis:
            was_vis = False
            t_hide = rob.sid
            log("all cubes hidden at step", rob.sid)
        have = all(tr.find(c) is not None for c, _ in targets)
        ln = tr.last_new_col if skipg else tr.last_new_any
        quiet = rob.sid - max(ln, t_hide)
        if have and not vis and quiet >= QUIET_STEPS:
            break
        if have and vis and rob.sid - ln > 70:
            log("visible cubes never hidden; proceeding", [(c['color'], np.round(c['pos'], 3).tolist()) for c in vis])
            break
        rob.hold(1, 1.0)
    log("watch done at step", rob.sid)
    log("cubes:", [(c['color'], np.round(c['pos'], 3).tolist(), c['first'], c['last'], c['n']) for c in rob.tracker.real()])
    rob.tracker.frozen = True
    plan = []
    for col, allf in targets:
        if allf:
            cs = rob.tracker.find_all(col)
        else:
            c = rob.tracker.find(col); cs = [c] if c else []
        if not cs:
            log("target colour never seen:", col)
        plan += [(col, c) for c in cs]
    log("plan", [(col, np.round(c['pos'], 3).tolist()) for col, c in plan])
    for i, (col, c) in enumerate(plan):
        if rob.ended or rob.complete: break
        ok = pick(rob, c["pos"], place_back=(i < len(plan) - 1))
        log("picked", col, ok, "step", rob.sid, "complete", rob.complete)
    # Not complete: some target cube was probably never seen. The episode is lost anyway,
    # so lift bins that hide no tracked cube (nearest first), checking completion.
    if not rob.complete and not rob.ended and plan:
        try:
            gamble(rob, plan)
        except Exception:
            log("gamble err", traceback.format_exc())
    rob.hold(3, 1.0)
    log("END step", rob.sid, "ended", rob.ended, "complete", rob.complete)
    return rob


def main(ctx):
    global LOG
    os.makedirs(OUT, exist_ok=True)
    LOG = open(os.path.join(OUT, "controller_log.txt"), "a")
    log("controller", VERSION, time.strftime("%H:%M:%S"))
    try:
        run(ctx)
    except Exception:
        log("FATAL", traceback.format_exc())
