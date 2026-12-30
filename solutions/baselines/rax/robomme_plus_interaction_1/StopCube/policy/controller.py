"""StopCube controller (written blind: no exploration episode was available).

Hypothesis: a cube moves (back and forth) across a flat target; pressing a button stops it.
The instruction names which arrival (N) at the target the cube must be stopped on.

Phases / transitions
  init      -> detect                      (grid point cloud, candidates, instruction count N)
  detect    -> approach                    (moving cluster = cube; static cluster = button)
            -> approach (static fallback)  after DETECT_MAX steps without motion
  approach  -> hover                       (above button, latency calibration in the air)
  hover     -> press                       (arrival index == N and time-to-centre <= latency)
  press     -> lift -> monitor
  monitor   -> done                        (cube stopped / task_complete)
            -> hover (retry, deeper press) (cube still moving; at most MAX_PRESSES)
  any       -> return                      (episode ended, step budget or wall deadline)
"""
import json
import math
import os
import re
import time
import traceback

import numpy as np

import mcpio
import perception as pc

VERSION = "stopcube-v1"

# ---- tunables (none tested on the real scene: no exploration available) ----
GRID_STRIDE = 4            # px, initial point cloud grid
ELEV_MIN = 0.012           # m above table to count as an object
ROBOT_MIN_TOP = 0.22       # clusters reaching this height above table are the robot
HOVER_GAP = 0.025          # m between fingertip and button top while waiting
SAFE_ABOVE = 0.15          # m above button top for horizontal travel / calibration
PRESS_DEPTH = 0.02         # m below button top commanded during the press
PRESS_DETECT = 0.006       # m of cap travel assumed to register a press
DETECT_MAX = 60            # steps to wait for motion before static fallback
DEFAULT_RADIUS = 0.05      # m target radius if not measured
MAX_PRESSES = 3
SERVO_GAIN = 0.6           # fraction of the pose error commanded per step (overshoot guard)
WALL_LIMIT = 3900.0        # s, episode limit is 4500 incl. startup
OUT = "/workspace/output"
VIDEO_ROOTS = ["/workspace/runtime/autonomous_controller/runs"]


class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT, exist_ok=True)
            self.f = open(os.path.join(OUT, "controller_log.txt"), "a")
        except Exception:
            self.f = None

    def __call__(self, *a):
        s = "[%s %7.1fs] " % (VERSION, time.time() - self.t0) + " ".join(str(x) for x in a)
        print(s, flush=True)
        if self.f:
            try:
                self.f.write(s + "\n")
                self.f.flush()
            except Exception:
                pass

    def dump(self, name, obj):
        try:
            with open(os.path.join(OUT, name), "w") as fh:
                json.dump(obj, fh, default=str, indent=1)
        except Exception as e:
            self("dump failed", name, repr(e))


class EpisodeOver(Exception):
    pass


# ---------------------------------------------------------------- instruction
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
       "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
CARD = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4,
        "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def parse_count(text):
    """Which arrival at the target to stop on.  Returns (N, reason)."""
    if not text:
        return 1, "no instruction"
    t = text.lower()
    m = re.search(r"\b(\d+)\s*(st|nd|rd|th)\b", t)
    if m:
        return max(1, int(m.group(1))), "ordinal digit"
    for w, n in ORD.items():
        if re.search(r"\b%s\b\s+(time|pass|visit|arriv|reach)" % w, t) or \
                re.search(r"\bthe\s+%s\b" % w, t):
            return n, "ordinal word " + w
    num = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    m = re.search(r"\b%s\s+times?\b" % num, t) or re.search(r"\b(twice|thrice)\b", t) or \
        re.search(r"\b(once)\b(?!\s+(it|the|you|cube|that|this|its))", t)
    if m:
        w = m.group(1)
        k = int(w) if w.isdigit() else CARD.get(w, 1)
        before = t[:m.start()]
        if re.search(r"\bafter\b", before) or re.search(r"\b(already|has|have)\b.*\b(pass|cross)", before):
            return k + 1, "after %d times" % k
        return k, "%d times" % k
    for w, n in ORD.items():
        if re.search(r"\b%s\b" % w, t):
            return n, "loose ordinal " + w
    return 1, "default"


# ---------------------------------------------------------------- controller
class Controller:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.t_start = time.time()
        self.t = 0                 # executed steps
        self.obs = None
        self.dumped = set()
        self.ended = False
        self.complete = False
        self.remaining = None
        self.p2w_calls = 0
        # scene
        self.table_z = 0.0
        self.P = None
        self.cube = None           # dict: xy, z, h, colour, pix
        self.button = None         # dict: xy, top
        self.target = None         # dict: xy, r
        self.N = 1
        self.timeline = []         # list of dict(t, xy, src, pix)
        self.bias = []             # live xy - pixel-method xy
        self.tip_offset = 0.0      # ee_z - fingertip_z
        self.frame_offset = np.zeros(3)  # world = state + offset (if state is in a base frame)
        self.calib = None          # (c1, c2)
        self.presses = 0
        self.retry = False
        self.static_cube = False
        self.lost = 0
        self.frames_pre = []       # (t, front image) before tracking started
        self.video = []            # conditioning video frames (front-like)

    # ------------------------------------------------------------ MCP wrappers
    def call(self, tool, **kw):
        res = self.ctx.call(tool, **kw)
        if tool not in self.dumped:
            self.dumped.add(tool)
            self.log.dump("raw_%s.json" % tool, mcpio.strip_images(res))
        return res

    def _absorb(self, o):
        if o.ended:
            self.ended = True
        if o.complete:
            self.complete = True
        if o.remaining is not None:
            self.remaining = o.remaining

    def observe(self):
        o = mcpio.parse_obs(self.call("plus_observe"))
        self._absorb(o)
        self.obs = o
        return o

    def step(self, row):
        row = [float(max(-1.0, min(1.0, x))) for x in row]
        res = self.call("plus_step", actions=[row])
        self.t += 1
        o = mcpio.parse_obs(res)
        self._absorb(o)
        if o.front is None or o.step_id is None or o.ee is None:
            o2 = mcpio.parse_obs(self.call("plus_observe"))
            self._absorb(o2)
            o = o2
        self.obs = o
        if self.ended:
            raise EpisodeOver("episode ended at t=%d complete=%s" % (self.t, self.complete))
        if time.time() - self.t_start > WALL_LIMIT:
            raise EpisodeOver("wall limit")
        if self.remaining is not None and self.remaining <= 0:
            raise EpisodeOver("no steps remaining")
        return o

    def p2w(self, pix, camera="front", radius=0):
        """World points for pixel list [(u, v)], NaN where invalid."""
        pix = [(float(u), float(v)) for u, v in pix]
        out = np.full((len(pix), 3), np.nan)
        sid = self.obs.step_id
        for s in range(0, len(pix), 32):
            chunk = pix[s:s + 32]
            out[s:s + len(chunk)] = self._p2w_chunk(sid, chunk, camera, radius)
        return out

    def _p2w_chunk(self, sid, chunk, camera, radius):
        sel = [{"camera": camera, "u": u, "v": v} for u, v in chunk]
        try:
            kw = dict(observation_step_id=sid, selections=sel)
            if radius:
                kw["depth_window_radius"] = int(radius)
            res = self.call("plus_pixel_to_position", **kw)
            self.p2w_calls += 1
            pts, how = mcpio.parse_points(res, len(chunk))
            if self.p2w_calls <= 2:
                self.log("p2w parse path:", how, "first:", pts[0].round(4).tolist())
            return pts
        except Exception as e:
            if len(chunk) > 4:
                h = len(chunk) // 2
                return np.vstack([self._p2w_chunk(sid, chunk[:h], camera, radius),
                                  self._p2w_chunk(sid, chunk[h:], camera, radius)])
            if self.p2w_calls < 40:
                self.log("p2w error", repr(e)[:300])
            return np.full((len(chunk), 3), np.nan)

    # ------------------------------------------------------------ helpers
    def ee(self):
        return None if self.obs.ee is None else np.array(self.obs.ee, float) + self.frame_offset

    def grip_cmd(self):
        return 1.0

    def servo_row(self, target, lim=1.0, lim_z=None, grip=1.0):
        """P-servo toward target; straight-line (norm-scaled) unless lim_z is given."""
        e = self.ee()
        if e is None:
            return [0, 0, 0, 0, 0, 0, grip]
        d = SERVO_GAIN * (np.asarray(target, float) - e) / 0.05
        if lim_z is None:
            m = float(np.max(np.abs(d)))
            if m > lim:
                d = d * (lim / m)
        else:
            d = np.array([np.clip(d[0], -lim, lim), np.clip(d[1], -lim, lim), np.clip(d[2], -lim_z, lim_z)])
        return [float(d[0]), float(d[1]), float(d[2]), 0.0, 0.0, 0.0, grip]

    # ------------------------------------------------------------ perception: scene
    def grid_cloud(self):
        H, W = self.obs.front.shape[:2]
        t0 = time.time()
        test = self.p2w([(W / 2, H / 2)])
        dt = time.time() - t0
        stride = GRID_STRIDE if dt < 0.4 else (6 if dt < 1.0 else 8)
        us = np.arange(stride // 2, W, stride)
        vs = np.arange(stride // 2, H, stride)
        pix = [(u, v) for v in vs for u in us]
        t0 = time.time()
        pts = self.p2w(pix)
        self.log("grid cloud stride", stride, "pixels", len(pix), "time %.1fs" % (time.time() - t0),
                 "valid", int(np.isfinite(pts[:, 0]).sum()), "centre", test[0].round(3).tolist())
        G = pts.reshape(len(vs), len(us), 3)
        return us, vs, G

    def analyse_scene(self):
        img = self.obs.front
        us, vs, G = self.grid_cloud()
        self.grid = (us, vs, G)
        ok = np.all(np.isfinite(G), axis=-1)
        z = G[..., 2][ok]
        if len(z) < 50:
            raise RuntimeError("point cloud mostly invalid")
        hist, edges = np.histogram(z, bins=np.arange(np.percentile(z, 1) - 0.01,
                                                     np.percentile(z, 99) + 0.01, 0.004))
        k = int(np.argmax(hist))
        z0 = 0.5 * (edges[k] + edges[k + 1])
        self.table_z = float(np.median(z[np.abs(z - z0) < 0.01]))
        # camera projection from all valid grid points
        UU, VV = np.meshgrid(us, vs)
        pixs = np.stack([UU[ok], VV[ok]], 1)
        self.P, err = pc.fit_projection(pixs, G[ok])
        self.log("table_z %.4f" % self.table_z, "flat frac %.2f" % float(np.mean(np.abs(z - self.table_z) < 0.006)),
                 "P reproj px %.2f" % err)
        if err > 3:
            self.log("WARNING projection fit poor; pixel-method positions unreliable")
        # elevated clusters
        rel = np.where(ok, G[..., 2] - self.table_z, np.nan)
        elev = ok & (rel > ELEV_MIN) & (rel < 1.0)
        lab, comps = pc.grid_components(elev, np.where(ok[..., None], G, 0), link=0.04, gap=2)
        ee = self.ee()
        cands = []
        for ci, mem in enumerate(comps):
            ii = np.array([m[0] for m in mem])
            jj = np.array([m[1] for m in mem])
            P3 = G[ii, jj]
            top = float(np.max(P3[:, 2]) - self.table_z)
            near_ee = ee is not None and np.min(np.linalg.norm(P3 - ee, axis=1)) < 0.08
            c = {"id": ci, "n": len(mem), "top": top, "xy": np.median(P3[:, :2], 0),
                 "ext": np.ptp(P3[:, :2], 0), "near_ee": bool(near_ee),
                 "pix": np.stack([us[jj], vs[ii]], 1), "pts": P3,
                 "rgb": np.median(img[vs[ii], us[jj]].astype(float), 0)}
            c["robot"] = bool(top > ROBOT_MIN_TOP or near_ee or len(mem) > 600)
            cands.append(c)
        robot_pts = [c["pts"] for c in cands if c["robot"]]
        robot_pts = np.vstack(robot_pts) if robot_pts else np.zeros((0, 3))
        for c in cands:
            c["near_robot"] = False
            if not c["robot"] and len(robot_pts):
                dmin = np.min(np.linalg.norm(c["pts"][:, None, :] - robot_pts[None, :, :], axis=2))
                c["near_robot"] = bool(dmin < 0.06)
        self.cands = [c for c in cands if not c["robot"] and c["n"] >= 1]
        self.robot_cl = [c for c in cands if c["robot"]]
        for c in cands:
            self.log("cluster", c["id"], "n", c["n"], "top %.3f" % c["top"], "xy", c["xy"].round(3).tolist(),
                     "ext", c["ext"].round(3).tolist(), "rgb", c["rgb"].astype(int).tolist(),
                     "robot" if c["robot"] else "")
        # refine non-robot candidates densely
        for c in self.cands:
            self.refine_candidate(c)
        self.estimate_tip_offset()

    def refine_candidate(self, c):
        img = self.obs.front
        H, W = img.shape[:2]
        u0, v0 = c["pix"].min(0) - 6
        u1, v1 = c["pix"].max(0) + 6
        u0, v0 = max(0, u0), max(0, v0)
        u1, v1 = min(W - 1, u1), min(H - 1, v1)
        area = (u1 - u0 + 1) * (v1 - v0 + 1)
        s = 1 if area <= 700 else (2 if area <= 2800 else 3)
        pix = [(u, v) for v in range(int(v0), int(v1) + 1, s) for u in range(int(u0), int(u1) + 1, s)]
        if len(pix) > 1200:
            pix = pix[::int(math.ceil(len(pix) / 1200))]
        pts = self.p2w(pix)
        rel = pts[:, 2] - self.table_z
        keep = np.isfinite(rel) & (rel > ELEV_MIN) & (rel < ROBOT_MIN_TOP)
        if keep.any():
            dmin = np.min(np.linalg.norm(pts[:, None, :2] - c["pts"][None, :, :2], axis=2), axis=1)
            keep &= dmin < 0.03
        if keep.sum() < 3:
            c["dense_pix"] = c["pix"]
            c["dense_pts"] = c["pts"]
        else:
            c["dense_pix"] = np.array(pix)[keep]
            c["dense_pts"] = pts[keep]
        P3 = c["dense_pts"]
        c["top"] = float(np.percentile(P3[:, 2], 95) - self.table_z)
        topm = P3[:, 2] >= self.table_z + c["top"] - 0.008
        c["top_xy"] = np.median(P3[topm, :2], 0)
        c["xy"] = np.median(P3[:, :2], 0)
        c["ext"] = np.percentile(P3[:, :2], 95, 0) - np.percentile(P3[:, :2], 5, 0)
        dp = c["dense_pix"].astype(int)
        c["rgb_px"] = img[dp[:, 1], dp[:, 0]]
        c["rgb"] = np.median(c["rgb_px"].astype(float), 0)
        self.log("refined", c["id"], "pts", len(P3), "top %.3f" % c["top"], "top_xy", c["top_xy"].round(3).tolist(),
                 "ext", c["ext"].round(3).tolist(), "rgb", c["rgb"].astype(int).tolist())

    def gripper_support(self, ee):
        """Number of cloud points within 7 cm of a hypothesised ee position (its pixel window)."""
        uv = pc.project(self.P, ee)[0]
        H, W = self.obs.front.shape[:2]
        if not (-20 <= uv[0] < W + 20 and -20 <= uv[1] < H + 20):
            return 0
        pix = [(u, v) for v in range(int(uv[1]) - 12, int(uv[1]) + 30, 4)
               for u in range(int(uv[0]) - 12, int(uv[0]) + 13, 4) if 0 <= u < W and 0 <= v < H]
        if not pix:
            return 0
        pts = self.p2w(pix)
        ok = np.isfinite(pts[:, 2])
        return int((ok & (np.linalg.norm(pts - ee, axis=1) < 0.07)).sum())

    def check_frame(self):
        if self.obs.ee is None or self.P is None:
            return
        raw = np.array(self.obs.ee, float)
        hyps = [np.zeros(3), np.array([-0.615, 0, 0]), np.array([0.615, 0, 0]),
                np.array([0, 0, self.table_z])]
        scores = []
        for h in hyps:
            try:
                scores.append(self.gripper_support(raw + h))
            except Exception:
                scores.append(0)
        self.log("frame check: support per offset hypothesis", [(h.round(3).tolist(), s) for h, s in zip(hyps, scores)])
        if scores[0] >= 3:
            return
        k = int(np.argmax(scores))
        if scores[k] >= 4:
            self.frame_offset = hyps[k]
            self.log("USING frame offset", hyps[k].round(3).tolist())
        else:
            self.log("WARNING ee not found in the cloud under any hypothesis; keeping state as world")

    def estimate_tip_offset(self):
        """ee_z minus lowest gripper point near the ee (0 if state is the TCP)."""
        self.check_frame()
        ee = self.ee()
        if ee is None or self.P is None:
            return
        try:
            uv = pc.project(self.P, ee)[0]
            H, W = self.obs.front.shape[:2]
            pix = [(u, v) for v in range(int(uv[1]) - 30, int(uv[1]) + 31, 3)
                   for u in range(int(uv[0]) - 24, int(uv[0]) + 25, 3) if 0 <= u < W and 0 <= v < H]
            pts = self.p2w(pix)
            ok = np.isfinite(pts[:, 2])
            d = np.linalg.norm(pts[:, :2] - ee[:2], axis=1)
            near = ok & (d < 0.05) & (pts[:, 2] < ee[2] + 0.05) & (pts[:, 2] > self.table_z + 0.005)
            if near.sum() >= 3:
                low = float(np.percentile(pts[near, 2], 3))
                off = ee[2] - low
                self.log("gripper lowest point %.3f ee_z %.3f offset %.3f (n=%d) ee_pix" % (low, ee[2], off, near.sum()),
                         uv.round(1).tolist())
                if 0.03 < off < 0.16:
                    self.tip_offset = off
                    self.log("USING tip offset %.3f (state is not the fingertip)" % off)
        except Exception as e:
            self.log("tip offset failed", repr(e))

    def find_target(self):
        """Flat (table-level) region whose colour stands out (red/white bullseye or saturated)."""
        us, vs, G = self.grid
        img = self.obs_scene_img
        ok = np.all(np.isfinite(G), axis=-1)
        rel = np.where(ok, G[..., 2] - self.table_z, np.nan)
        flat = ok & (np.abs(rel) < 0.007)
        VV, UU = np.meshgrid(vs, us, indexing="ij")
        rgb = img[VV, UU].astype(float)
        base = np.median(rgb[flat], 0)
        cb = pc.chroma(base)
        h, s, v = pc.rgb_to_hsv(rgb)
        hb, sb, vb = pc.rgb_to_hsv(base)
        cd = np.abs(pc.chroma(rgb) - cb).max(-1)
        red = (s > 0.45) & (v > 0.25) & ((h < 18) | (h > 335))
        white = (s < 0.18) & (v > max(0.75, float(vb) * 1.2))
        sat = (cd > 0.07) & (v > 0.25) & (s > 0.35)
        anom = flat & (red | white | sat)
        self.log("table colour", base.astype(int).tolist(), "anomalous flat cells", int(anom.sum()),
                 "red", int((flat & red).sum()), "white", int((flat & white).sum()))
        lab, comps = pc.grid_components(anom, np.where(ok[..., None], G, 0), link=0.05, gap=2)
        res = []
        for mem in comps:
            ii = np.array([m[0] for m in mem])
            jj = np.array([m[1] for m in mem])
            P3 = G[ii, jj]
            nred = int(red[ii, jj].sum())
            nwhite = int(white[ii, jj].sum())
            ctr = P3[:, :2].mean(0)
            rad = float(np.percentile(np.linalg.norm(P3[:, :2] - ctr, axis=1), 90)) if len(mem) > 2 else 0.02
            res.append({"n": len(mem), "xy": ctr, "r": rad, "nred": nred, "nwhite": nwhite,
                        "pix": np.stack([us[jj], vs[ii]], 1),
                        "rgb": np.median(rgb[ii, jj], 0)})
        res.sort(key=lambda c: -c["n"])
        for c in res[:8]:
            self.log("flat-colour region n", c["n"], "xy", c["xy"].round(3).tolist(), "r %.3f" % c["r"],
                     "red", c["nred"], "white", c["nwhite"], "rgb", c["rgb"].astype(int).tolist())
        self.target_cands = res

    def choose_target(self):
        """Pick the flat region best matching a target, using the cube's path if known."""
        cands = [c for c in getattr(self, "target_cands", []) if c["n"] >= 2]
        path = [e["xy"] for e in self.timeline if e["xy"] is not None and e["src"] == "live"]
        line = None
        if len(path) >= 6:
            A = np.array(path)
            if np.ptp(A, 0).max() > 0.04:
                mu = A.mean(0)
                _, _, vt = np.linalg.svd(A - mu)
                line = (mu, vt[0], A)
        best, bs = None, -1e9
        for c in cands:
            sc = math.log(1 + c["n"]) + (1.5 if c["nred"] >= 2 else 0) + (0.5 if c["nwhite"] >= 2 else 0)
            if self.button is not None and np.linalg.norm(c["xy"] - self.button["xy"]) < 0.06:
                sc -= 3
            if line is not None:
                mu, d, A = line
                off = c["xy"] - mu
                perp = abs(off[0] * d[1] - off[1] * d[0])
                along = float(off @ d)
                proj = (A - mu) @ d
                inside_span = proj.min() - 0.05 <= along <= proj.max() + 0.05
                sc -= 20 * max(0.0, perp - max(0.03, c["r"]))
                sc += 1.0 if inside_span else -1.0
            if sc > bs:
                best, bs = c, sc
        if best is None:
            return None
        r = best["r"] if 0.02 <= best["r"] <= 0.15 else DEFAULT_RADIUS
        return {"xy": np.array(best["xy"]), "r": float(r), "score": bs, "line": line is not None}

    def refine_target(self):
        """Dense re-measurement of the chosen target: circle fit to its outer boundary."""
        if self.target is None or self.P is None:
            return False
        c, r = self.target["xy"], self.target["r"]
        img = self.obs.front
        H, W = img.shape[:2]
        ring = np.array([[c[0] + 1.7 * r * math.cos(a), c[1] + 1.7 * r * math.sin(a), self.table_z]
                         for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)])
        uv = pc.project(self.P, ring)
        u0, v0 = np.clip(uv.min(0), 0, [W - 1, H - 1]).astype(int)
        u1, v1 = np.clip(uv.max(0), 0, [W - 1, H - 1]).astype(int)
        area = (u1 - u0 + 1) * (v1 - v0 + 1)
        s = max(1, int(math.ceil(math.sqrt(area / 900.0))))
        us = np.arange(u0, u1 + 1, s)
        vs = np.arange(v0, v1 + 1, s)
        if len(us) < 4 or len(vs) < 4:
            return False
        pix = [(u, v) for v in vs for u in us]
        pts = self.p2w(pix).reshape(len(vs), len(us), 3)
        ok = np.all(np.isfinite(pts), axis=-1)
        rel = np.where(ok, pts[..., 2] - self.table_z, np.nan)
        flat = ok & (np.abs(rel) < 0.007)
        occl = ok & (rel > 0.007)
        VV, UU = np.meshgrid(vs, us, indexing="ij")
        rgb = img[VV, UU].astype(float)
        if flat.sum() < 20:
            return False
        h, s_, v = pc.rgb_to_hsv(rgb)
        base = np.median(rgb[flat & (np.linalg.norm(pts[..., :2] - c, axis=-1) > 1.3 * r)], 0) \
            if (flat & (np.linalg.norm(pts[..., :2] - c, axis=-1) > 1.3 * r)).sum() > 10 else np.median(rgb[flat], 0)
        cd = np.abs(pc.chroma(rgb) - pc.chroma(base)).max(-1)
        hb, sb, vb = pc.rgb_to_hsv(base)
        anom = flat & ((cd > 0.07) | ((s_ < 0.18) & (v > max(0.75, float(vb) * 1.2))))
        # keep the component nearest the old centre
        lab, comps = pc.grid_components(anom, np.where(ok[..., None], pts, 0), link=0.02, gap=2)
        best, bd = None, 1e9
        for mem in comps:
            P3 = pts[[m[0] for m in mem], [m[1] for m in mem]]
            d = np.linalg.norm(P3[:, :2].mean(0) - c)
            if len(mem) >= 10 and d < bd:
                best, bd = mem, d
        if best is None:
            return False
        inm = np.zeros_like(anom)
        for a, b in best:
            inm[a, b] = True
        bnd = []
        Hh, Ww = inm.shape
        for a, b in best:
            nb = [(a + da, b + db) for da in (-1, 0, 1) for db in (-1, 0, 1) if (da or db)]
            nb = [(x, y) for x, y in nb if 0 <= x < Hh and 0 <= y < Ww]
            if any(not inm[x, y] and flat[x, y] for x, y in nb) and not any(occl[x, y] or not ok[x, y] for x, y in nb):
                bnd.append(pts[a, b, :2])
        allp = pts[[m[0] for m in best], [m[1] for m in best], :2]
        newc, newr = allp.mean(0), float(np.percentile(np.linalg.norm(allp - allp.mean(0), axis=1), 95))
        how = "centroid"
        if len(bnd) >= 8:
            B = np.array(bnd)
            A = np.column_stack([2 * B, np.ones(len(B))])
            sol, *_ = np.linalg.lstsq(A, (B ** 2).sum(1), rcond=None)
            cc = sol[:2]
            rr = math.sqrt(max(1e-6, sol[2] + cc @ cc))
            resid = np.abs(np.linalg.norm(B - cc, axis=1) - rr)
            if np.median(resid) < 0.006 and 0.015 < rr < 0.2 and np.linalg.norm(cc - newc) < rr:
                newc, newr, how = cc, rr, "circle"
        self.log("target refined (%s): %s r %.3f -> %s r %.3f (pts %d, boundary %d, occluded %d)" % (
            how, np.round(c, 3).tolist(), r, np.round(newc, 3).tolist(), newr, len(best), len(bnd), int(occl.sum())))
        if np.linalg.norm(newc - c) < 0.08 and 0.015 < newr < 0.2:
            self.target["xy"] = np.array(newc)
            self.target["r"] = float(newr)
            self.target["refined"] = how
            return True
        return False

    # ------------------------------------------------------------ perception: cube
    def cube_from_pixels(self, pix):
        if len(pix) == 0:
            return None
        pts = self.p2w(pix)
        rel = pts[:, 2] - self.table_z
        h = self.cube["h"] if self.cube else 0.1
        ok = np.isfinite(rel) & (rel > 0.006) & (rel < h + 0.025)
        ee = self.ee()
        if ee is not None:
            tipz = ee[2] - self.tip_offset
            near_ee = (np.linalg.norm(pts[:, :2] - ee[:2], axis=1) < 0.045) & (pts[:, 2] > tipz - 0.01)
            ok &= ~near_ee
        if self.button is not None:
            ok &= np.linalg.norm(pts[:, :2] - self.button["xy"], axis=1) > self.button["rad"]
        if ok.sum() < 2:
            return None
        P3 = pts[ok]
        zt = np.max(P3[:, 2])
        top = P3[:, 2] >= zt - 0.008
        xy = np.median(P3[top, :2], 0) if top.sum() >= 2 else np.median(P3[:, :2], 0)
        # reject a second blob: keep points near the median
        return {"xy": xy, "z": float(zt - self.table_z), "n": int(ok.sum()),
                "pix": np.array(pix, float)[ok].mean(0)}

    def track_cube(self):
        img = self.obs.front
        H, W = img.shape[:2]
        last = self.cube["pix"]
        vel = self.cube.get("pix_vel", np.zeros(2))
        pred = last + vel * (self.lost + 1)
        R = int(min(30 + 18 * self.lost, 110))
        u0, u1 = int(max(0, pred[0] - R)), int(min(W, pred[0] + R + 1))
        v0, v1 = int(max(0, pred[1] - R)), int(min(H, pred[1] + R + 1))
        m = np.zeros((H, W), bool)
        if u1 > u0 and v1 > v0:
            m[v0:v1, u0:u1] = self.cube["colour"].mask(img[v0:v1, u0:u1])
        got = None
        comps = pc.mask_components(m)
        if comps:
            # component nearest the prediction, weighted by size
            best, bs = None, -1e9
            for rr, cc in comps:
                if len(rr) < 3:
                    continue
                d = math.hypot(cc.mean() - pred[0], rr.mean() - pred[1])
                sc = math.log(len(rr)) - d / 12.0
                if sc > bs:
                    best, bs = (rr, cc), sc
            if best is not None:
                rr, cc = best
                idx = np.linspace(0, len(rr) - 1, min(32, len(rr))).astype(int)
                got = self.cube_from_pixels([(cc[i], rr[i]) for i in idx])
        if got is None:
            # geometric fallback: elevated points in the ROI
            s = 4 if R <= 40 else 8
            pix = [(u, v) for v in range(v0, v1, s) for u in range(u0, u1, s)]
            if len(pix) > 96:
                pix = pix[::int(math.ceil(len(pix) / 96))]
            got = self.cube_from_pixels(pix)
            if got is not None:
                got["src"] = "geom"
        if got is not None and self.cube.get("xy") is not None and self.lost < 6:
            # plausibility: max ~6 cm per step
            if np.linalg.norm(got["xy"] - self.cube["xy"]) > 0.06 * (self.lost + 1) + 0.03:
                self.log("track reject jump", got["xy"].round(3).tolist())
                got = None
        return got

    def pixel_method_xy(self, pix):
        if self.P is None:
            return None
        zc = self.table_z + 0.5 * self.cube["h"]
        xy = pc.backproject_plane(self.P, pix[0], pix[1], zc)
        if self.bias:
            xy = xy + np.median(np.array(self.bias[-15:]), 0)
        return xy

    def cube_pix_in(self, img, near, maxd=45):
        m = self.cube["colour"].mask(img)
        comps = pc.mask_components(m)
        best, bs = None, 1e9
        for rr, cc in comps:
            if len(rr) < 4:
                continue
            d = math.hypot(cc.mean() - near[0], rr.mean() - near[1])
            if d < maxd and d - 0.5 * math.log(len(rr)) < bs:
                best, bs = np.array([cc.mean(), rr.mean()]), d - 0.5 * math.log(len(rr))
        return best

    # ------------------------------------------------------------ counting
    def inside_flags(self):
        if self.target is None:
            return []
        c, r = self.target["xy"], self.target["r"]
        r_in, r_out = 0.95 * r, r + 0.015
        state = False
        flags = []
        for i, e in enumerate(self.timeline):
            xy = e["xy"]
            if e["src"] == "pix" and e.get("pix") is not None:
                xy = self.pixel_method_xy(e["pix"])
            if xy is None or not np.all(np.isfinite(xy)):
                flags.append(state)
                continue
            d = float(np.linalg.norm(np.asarray(xy) - c))
            if not state and (d < r_in or (i == 0 and d < r)):
                state = True
            elif state and d > r_out:
                state = False
            flags.append(state)
        return flags

    def count(self):
        f = self.inside_flags()
        k = 0
        prev = False
        for x in f:
            if x and not prev:
                k += 1
            prev = x
        return k, (f[-1] if f else False)

    # ------------------------------------------------------------ video
    def find_video(self):
        """Look for conditioning frames on disk / in the first reply; keep front-like ones."""
        found = []
        try:
            for path, v in mcpio.walk(self.obs.meta):
                if isinstance(v, str) and any(s in mcpio.path_str(path) for s in ("video", "frame", "condition", "manifest")):
                    self.log("meta video-ish key", mcpio.path_str(path), v[:200])
            roots = VIDEO_ROOTS
            files = []
            for root in roots:
                if not os.path.isdir(root):
                    continue
                for dp, dn, fn in os.walk(root):
                    if dp.count(os.sep) - root.count(os.sep) > 6:
                        continue
                    for f in fn:
                        if f.lower().endswith((".png", ".jpg", ".jpeg")):
                            files.append(os.path.join(dp, f))
                        if f == "manifest.json":
                            try:
                                with open(os.path.join(dp, f)) as fh:
                                    j = json.load(fh)
                                self.log("manifest", os.path.join(dp, f), json.dumps(j, default=str)[:600])
                            except Exception:
                                pass
            self.log("frame files on disk:", len(files), files[:6])
            extra = [im for im in self.obs.images[2:] if im.get("ok") and im.get("colour")]
            if extra:
                self.log("observe reply carries %d extra colour images" % len(extra))

            def nkey(p):
                return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p)]
            def mkey(p):
                try:
                    return (os.path.getmtime(p), nkey(p))
                except Exception:
                    return (0, nkey(p))
            files.sort(key=mkey)
            from PIL import Image
            ref = self.obs.front.astype(np.int16)
            for p in files[:600]:
                try:
                    a = np.array(Image.open(p).convert("RGB"))
                except Exception:
                    continue
                if a.shape != ref.shape:
                    continue
                d = float(np.median(np.abs(a.astype(np.int16) - ref)))
                if d < 14:
                    found.append(a)
            for im in extra:
                a = im["arr"][..., :3]
                if a.shape == ref.shape and float(np.median(np.abs(a.astype(np.int16) - ref))) < 14:
                    found.append(a)
        except Exception as e:
            self.log("video search error", repr(e))
        self.log("front-like conditioning frames:", len(found))
        self.video = found

    def video_timeline(self):
        """Pixel-method cube positions in the video, tracked backwards from the first live frame."""
        out = []
        if not self.video or self.P is None:
            return out
        near = self.cube["pix0"]
        for a in reversed(self.video):
            p = self.cube_pix_in(a, near, maxd=60)
            if p is not None:
                near = p
            out.append({"t": None, "xy": None, "src": "pix" if p is not None else "none", "pix": p})
        out.reverse()
        return out

    # ------------------------------------------------------------ main flow
    def run(self):
        log = self.log
        o = self.observe()
        log("format: images", [(im.get("mode"), im.get("shape"), im.get("label", "")[:80]) for im in o.images])
        log("format: cam method", o.cam_method, "state path", o.state_path, "ee", None if o.ee is None else o.ee.round(4).tolist(),
            "grip", None if o.grip is None else o.grip.round(4).tolist(), "step_id", o.step_id)
        log("format: limits", o.limits, "remaining", o.remaining, "ended", o.ended)
        log("format: meta keys", list(o.meta.keys())[:40])
        log("instruction:", repr(o.instruction))
        if o.instruction is None:
            for t in o.texts:
                m = re.search(r"instruction[\"']?\s*[:=]\s*[\"']([^\"']+)", t)
                if m:
                    o.instruction = m.group(1)
        self.N, why = parse_count(o.instruction)
        log("target arrival N =", self.N, "(%s)" % why)
        if o.front is None or o.step_id is None:
            log("FATAL: no front image or step_id; holding")
            self.hold_rest()
            return
        self.obs_scene_img = o.front.copy()
        self.find_video()
        self.analyse_scene()
        self.find_target()
        self.detect_cube()
        self.choose_button()
        self.target = self.choose_target()
        try:
            self.refine_target()
        except Exception as ex:
            log("refine_target failed", repr(ex))
        log("target", None if self.target is None else {k: (v.round(3).tolist() if isinstance(v, np.ndarray) else v)
                                                         for k, v in self.target.items()})
        self.loop()

    def hold_rest(self):
        try:
            for _ in range(20):
                self.step([0, 0, 0, 0, 0, 0, 0])
        except EpisodeOver:
            pass

    def detect_cube(self):
        log = self.log
        F0 = self.obs.front.astype(np.int16)
        self.frames_pre = [(0, self.obs.front.copy())]
        grip0 = -1.0 if (self.obs.grip is not None and float(np.mean(self.obs.grip)) > 0.02) else 1.0
        self.grip_hold = grip0
        moving = None
        k = 0
        while k < DETECT_MAX:
            o = self.step([0, 0, 0, 0, 0, 0, grip0])
            k += 1
            self.frames_pre.append((self.t, o.front.copy()))
            if k < 2:
                continue
            D = np.abs(o.front.astype(np.int16) - F0).sum(-1) > 45
            best, bs = None, 0.0
            for c in self.cands:
                dp = c["dense_pix"].astype(int)
                frac = float(D[dp[:, 1], dp[:, 0]].mean())
                c["motion"] = frac
                if frac > bs:
                    best, bs = c, frac
            if best is not None and bs > 0.3:
                moving = best
                break
            if k in (15, 35) and bs <= 0.3:
                log("no motion yet at step", k, "- re-scanning the scene from the current frame")
                try:
                    self.obs_scene_img = o.front.copy()
                    self.analyse_scene()
                    self.find_target()
                    F0 = self.obs.front.astype(np.int16)
                    self.frames_pre = [(self.t, self.obs.front.copy())]
                except Exception as ex:
                    log("re-scan failed", repr(ex))
        if moving is not None:
            log("moving cluster", moving["id"], "motion frac %.2f" % moving["motion"], "after", k, "steps")
        else:
            # static fallback: most cube-like candidate
            log("no moving candidate after", k, "steps; static fallback")
            self.static_cube = True
            best, bs = None, -1e9
            for c in self.cands:
                ext = float(np.max(c["ext"]))
                sc = -abs(c["top"] - 0.04) * 30 - abs(ext - 0.04) * 30
                if sc > bs:
                    best, bs = c, sc
            moving = best
        if moving is None:
            raise RuntimeError("no object candidates at all")
        c = moving
        self.cube = {"id": c["id"], "h": max(0.015, min(0.08, c["top"])), "colour": pc.ColourModel(c["rgb_px"]),
                     "xy": None, "pix": c["dense_pix"].mean(0), "pix0": c["dense_pix"].mean(0)}
        log("cube colour", self.cube["colour"].describe(), "h %.3f" % self.cube["h"])
        # locate the cube in the current frame
        # walk forward through the stored frames (pixel method) to the current one
        near = self.cube["pix"]
        pre = []
        for t, img in self.frames_pre:
            p = self.cube_pix_in(img, near)
            if p is not None:
                near = p
            pre.append({"t": t, "xy": None, "src": "pix" if p is not None else "none", "pix": p})
        self.cube["pix"] = near
        self.timeline = self.video_timeline() + pre[:-1]
        got = self.track_cube()
        if got is None:
            log("WARNING cube not localised in current frame")
            self.timeline.append(pre[-1])
        else:
            self.update_cube(got)
        log("cube now", None if self.cube["xy"] is None else self.cube["xy"].round(3).tolist(),
            "pix", np.round(self.cube["pix"], 1).tolist())

    def choose_button(self):
        log = self.log
        best, bs = None, -1e9
        for c in self.cands:
            if c["id"] == self.cube["id"]:
                continue
            ext = float(np.max(c["ext"]))
            cube_like = abs(c["top"] - self.cube["h"]) < 0.01 and abs(ext - self.cube["h"]) < 0.015 and \
                np.abs(pc.chroma(c["rgb"]) - self.cube["colour"].mean).max() < 0.05
            flatface = float(np.min(c["ext"])) < 0.008
            sc = math.log(1 + len(c["dense_pts"])) - (3 if cube_like else 0) - (2 if ext > 0.25 else 0) \
                - (6 if c.get("near_robot") else 0) - (3 if flatface else 0)
            if c.get("motion", 0) > 0.3:
                sc -= 5
            log("button cand", c["id"], "score %.2f" % sc, "top %.3f" % c["top"], "ext %.3f" % ext, "cube_like", cube_like,
                "near_robot", c.get("near_robot"), "flatface", flatface)
            if sc > bs:
                best, bs = c, sc
        if best is None:
            log("NO BUTTON FOUND")
            self.button = None
            return
        rad = max(0.03, 0.5 * float(np.max(best["ext"])) + 0.01)
        self.button = {"xy": np.array(best["top_xy"]), "top": self.table_z + best["top"], "id": best["id"], "rad": rad}
        log("button", best["id"], "top_xy", self.button["xy"].round(3).tolist(), "top_z %.3f" % self.button["top"])

    def update_cube(self, got):
        prev_pix = self.cube["pix"]
        if got is not None:
            if self.lost == 0 and prev_pix is not None:
                self.cube["pix_vel"] = 0.6 * self.cube.get("pix_vel", np.zeros(2)) + 0.4 * (got["pix"] - prev_pix)
            self.cube["pix"] = got["pix"]
            self.cube["xy"] = got["xy"]
            self.cube["t_seen"] = self.t
            if self.P is not None:
                zc = self.table_z + 0.5 * self.cube["h"]
                pm = pc.backproject_plane(self.P, got["pix"][0], got["pix"][1], zc)
                if np.all(np.isfinite(pm)):
                    self.bias.append(got["xy"] - pm)
            self.lost = 0
            self.timeline.append({"t": self.t, "xy": got["xy"], "src": "live", "pix": got["pix"]})
        else:
            self.lost += 1
            xy = None
            v = self.velocity()
            if v is not None and self.cube.get("xy") is not None and self.lost <= 8:
                xy = self.cube["xy"] + v * (self.t - self.cube["t_seen"])
            self.timeline.append({"t": self.t, "xy": xy, "src": "pred" if xy is not None else "none", "pix": None})

    def velocity(self):
        pts = [(e["t"], e["xy"]) for e in self.timeline[-8:] if e["src"] == "live" and e["t"] is not None]
        pts = [p for p in pts if self.t - p[0] <= 6]
        if len(pts) < 2:
            return None
        pts = pts[-4:]
        return pc.fit_velocity([p[0] for p in pts], np.array([p[1] for p in pts]))

    def current_xy(self):
        if self.cube.get("xy") is None:
            return None
        if self.lost == 0:
            return self.cube["xy"]
        e = self.timeline[-1]
        return e["xy"]

    def latency(self, from_pos=None):
        """Steps from now until the fingertip has depressed the button by PRESS_DETECT."""
        e = self.ee() if from_pos is None else from_pos
        if e is None or self.button is None:
            return 3
        c1, c2 = self.calib if self.calib else (0.02, 0.045)
        vz = max(c2 - c1, 0.008)
        travel = (e[2] - self.tip_offset) - (self.button["top"] - PRESS_DETECT)
        horiz = float(np.linalg.norm(e[:2] - self.button["xy"]))
        if travel <= c1:
            nz = 1
        else:
            nz = 1 + math.ceil((travel - c1) / vz)
        nh = 0 if horiz < 0.012 else 1 + math.ceil(max(0.0, horiz - c1) / vz)
        return max(nz, nh + 1 if nh else nz)

    def should_press(self):
        if self.target is None or self.cube.get("xy") is None:
            return False, "no target/cube"
        if self.lost > 4:
            return False, "lost"
        k, inside = self.count()
        cur = k + (0 if inside else 1)
        if (not self.retry and cur != self.N) or (self.retry and cur < self.N):
            return False, "arrival %d (count %d inside %s) != N %d" % (cur, k, inside, self.N)
        p = self.current_xy()
        v = self.velocity()
        if p is None or v is None:
            return False, "no velocity"
        c, r = self.target["xy"], self.target["r"]
        L = self.latency()
        sp2 = float(v @ v)
        if sp2 > 0.0015 ** 2:
            tau = float((c - p) @ v) / sp2
            closest = float(np.linalg.norm(p + v * tau - c))
            if -0.5 <= tau <= L + 0.5 and closest < 0.8 * r:
                return True, "tau %.2f L %d closest %.3f" % (tau, L, closest)
            if inside and tau < -0.5:
                stop = p + v * L
                if np.linalg.norm(stop - c) < 0.85 * r:
                    return True, "late: stop dist %.3f" % np.linalg.norm(stop - c)
            return False, "tau %.2f L %d closest %.3f" % (tau, L, closest)
        if inside and np.linalg.norm(p - c) < 0.6 * r:
            return True, "slow inside"
        return False, "slow outside"

    def after_step(self):
        got = self.track_cube()
        self.update_cube(got)

    def time_to_centre(self):
        """(cur_arrival, tau steps to closest approach or None)."""
        k, inside = self.count()
        cur = k + (0 if inside else 1)
        p, v = self.current_xy(), self.velocity()
        if self.target is None or p is None or v is None:
            return cur, None
        sp2 = float(v @ v)
        if sp2 < 0.0015 ** 2:
            return cur, (0.0 if inside else None)
        return cur, float((self.target["xy"] - p) @ v) / sp2

    def steps_to(self, pt):
        e = self.ee()
        if e is None:
            return 30
        c1, c2 = self.calib if self.calib else (0.02, 0.045)
        vz = max(c2 - c1, 0.008)
        return 1 + int(math.ceil(float(np.linalg.norm(np.asarray(pt) - e)) / vz))

    def loop(self):
        log = self.log
        if self.button is None:
            log("no button: fallback = block cube at target with gripper")
        phase, sub = "approach", "rise"
        hold = 0
        press_n = 0
        press_prev = None
        monitor = []
        extra_depth = 0.0
        static_wait = 0
        last_log = -100
        cal = []
        while True:
            e = self.ee()
            if e is None:
                log("no ee state; holding")
                self.step([0, 0, 0, 0, 0, 0, 1.0])
                self.after_step()
                continue
            k, inside = self.count()
            if self.button is not None:
                bx, by = self.button["xy"]
                top = self.button["top"] + self.tip_offset   # in ee-z coordinates
            else:
                tg = self.target["xy"] if self.target else (self.cube["xy"] if self.cube.get("xy") is not None else e[:2])
                bx, by = tg
                top = self.table_z + self.cube["h"] + 0.005 + self.tip_offset
            safe = top + SAFE_ABOVE
            hover = top + HOVER_GAP
            hover_pt = np.array([bx, by, hover])
            row = [0, 0, 0, 0, 0, 0, 1.0]
            cur, tau = self.time_to_centre()
            # ---- decisions
            if phase == "approach" and sub in ("rise", "travel", "calib") and not self.static_cube:
                wanted = (cur == self.N) or (self.retry and cur >= self.N)
                if wanted and tau is not None and tau < self.steps_to(hover_pt) + 3 + 8:
                    log("URGENT: arrival %d due in %.1f steps; rushing to hover" % (cur, tau))
                    sub = "rush"
            near_hover = float(np.linalg.norm(e - hover_pt)) < 0.015
            if phase == "hover" or (phase == "approach" and sub in ("rush", "descend") and near_hover):
                go, why = self.should_press()
                if go and not self.static_cube:
                    log("TRIGGER press at t=%d: %s count=%d inside=%s cube=%s" % (
                        self.t, why, k, inside, np.round(self.current_xy(), 3).tolist()))
                    phase, press_n, press_prev = "press", 0, None
                elif not self.static_cube and not self.retry and self.presses == 0 and cur > self.N:
                    log("MISSED arrival %d (now %d); will press at the next arrival" % (self.N, cur))
                    self.retry = True
            if self.static_cube and phase == "hover":
                static_wait += 1
                v = self.velocity()
                if v is not None and np.linalg.norm(v) > 0.003:
                    log("cube started moving on its own at t", self.t)
                    self.static_cube = False
                elif static_wait > 150:
                    log("cube static for long: pressing button once to see if it starts")
                    phase, press_n, press_prev = "press", 0, None
                    static_wait = 0
            # ---- actions
            if phase == "approach":
                if sub == "rise":
                    if e[2] < safe - 0.01:
                        row = self.servo_row([e[0], e[1], safe])
                    else:
                        sub = "travel"
                if sub == "travel":
                    if np.linalg.norm(e[:2] - [bx, by]) > 0.01:
                        row = self.servo_row([bx, by, safe])
                    else:
                        sub = "calib"
                        cal = [e[2]]
                if sub == "calib":
                    n = len(cal)
                    if n <= 2:
                        row = [0, 0, -1, 0, 0, 0, 1.0]
                    else:
                        row = self.servo_row([bx, by, e[2]], lim=0.3)
                        row[2] = 0
                    if n >= 5:
                        c1, c2 = cal[0] - cal[1], cal[0] - cal[2]
                        self.calib = (max(0.003, c1), max(c1 + 0.003, c2))
                        log("latency calibration z drops: %s -> c1 %.4f c2 %.4f overshoot %.4f L(hover)=%d" % (
                            np.round(np.array(cal) - cal[0], 4).tolist(), c1, c2, cal[0] - cal[-1],
                            self.latency(hover_pt)))
                        sub = "descend"
                if sub == "rush":
                    pre_pt = hover_pt + np.array([0, 0, 0.015])
                    if float(np.linalg.norm(e[:2] - [bx, by])) > 0.01 or e[2] > pre_pt[2] + 0.01:
                        row = self.servo_row(pre_pt, lim=1.0)
                    else:
                        row = self.servo_row(hover_pt, lim=0.4, lim_z=0.15)
                    if near_hover and float(np.linalg.norm(e[:2] - [bx, by])) < 0.008 and abs(e[2] - hover) < 0.006:
                        phase = "hover"
                        log("hovering (rushed) at t=%d ee=%s" % (self.t, np.round(e, 3).tolist()))
                if sub == "descend":
                    dz = e[2] - hover
                    if abs(dz) < 0.004 and np.linalg.norm(e[:2] - [bx, by]) < 0.006:
                        phase = "hover"
                        log("hovering at t=%d ee=%s" % (self.t, np.round(e, 3).tolist()))
                    row = self.servo_row(hover_pt, lim=0.6, lim_z=(0.5 if dz > 0.04 else 0.15))
            elif phase == "hover":
                row = self.servo_row(hover_pt, lim=0.3, lim_z=0.15)
            elif phase == "press":
                floor = top - PRESS_DEPTH - extra_depth
                if self.button is None:
                    floor = self.table_z + 0.5 * self.cube["h"] + self.tip_offset
                horiz = float(np.linalg.norm(e[:2] - [bx, by]))
                if horiz > 0.012:
                    row = self.servo_row([bx, by, max(hover, min(e[2], hover + 0.03))], lim=1.0)
                else:
                    press_n += 1
                    row = self.servo_row([bx, by, floor - 0.03], lim=0.3)
                    row[2] = -1.0
                    if e[2] <= floor + 0.002 or press_n >= 8 or (
                            press_n >= 3 and press_prev is not None and abs(press_prev - e[2]) < 0.0015
                            and e[2] < top + 0.01):
                        log("pressed to z=%.3f (button top %.3f) after %d steps" % (e[2], top, press_n))
                        phase, hold = "hold", 0
                    press_prev = e[2]
            elif phase == "hold":
                hold += 1
                row = [0, 0, -0.3, 0, 0, 0, 1.0]
                if hold >= 4:
                    phase = "lift"
            elif phase == "lift":
                lift_to = top + 0.08
                row = self.servo_row([bx, by, lift_to], lim=0.6)
                if e[2] > lift_to - 0.01:
                    phase, monitor = "monitor", []
                    self.presses += 1
            elif phase == "monitor":
                row = self.servo_row([bx, by, top + 0.08], lim=0.3)
                xy = self.cube.get("xy")
                monitor.append(None if self.lost else xy)
                good = [m for m in monitor if m is not None]
                if len(monitor) >= 10:
                    moved = None
                    if len(good) >= 4:
                        G2 = np.array(good)
                        moved = float(np.median(np.linalg.norm(np.diff(G2, axis=0), axis=1)))
                    log("monitor after press %d: per-step motion %s, complete %s" % (
                        self.presses, None if moved is None else "%.4f" % moved, self.complete))
                    if self.static_cube and moved is not None and moved > 0.002:
                        log("button press started the cube: counting from now")
                        self.static_cube = False
                        self.timeline = []
                        phase, sub = "approach", "descend"
                    elif self.complete or (moved is not None and moved < 0.0015):
                        phase, hold = "done", 0
                        log("cube appears stopped at", None if xy is None else np.round(xy, 3).tolist(),
                            "target", None if self.target is None else np.round(self.target["xy"], 3).tolist())
                    elif self.presses >= MAX_PRESSES:
                        phase, hold = "done", 0
                        log("giving up after", self.presses, "presses")
                    else:
                        log("cube still moving: retry with deeper press at next arrival")
                        extra_depth += 0.012
                        self.retry = True
                        phase, sub = "approach", "descend"
            elif phase == "done":
                hold += 1
                row = self.servo_row([bx, by, top + 0.08], lim=0.3)
                if hold > 25:
                    log("done; returning at t=%d complete=%s" % (self.t, self.complete))
                    return
            if self.t - last_log >= 5 or phase in ("press", "hold"):
                last_log = self.t
                xy = self.current_xy()
                d = None if (xy is None or self.target is None) else float(np.linalg.norm(xy - self.target["xy"]))
                log("t=%d ph=%s/%s ee=%s cube=%s d=%s count=%d inside=%s cur=%d tau=%s lost=%d rem=%s" % (
                    self.t, phase, sub, np.round(e, 3).tolist(),
                    None if xy is None else np.round(xy, 3).tolist(), None if d is None else "%.3f" % d,
                    k, inside, cur, None if tau is None else "%.1f" % tau, self.lost, self.remaining))
            self.step(row)
            if phase == "approach" and sub == "calib" and self.ee() is not None:
                cal.append(self.ee()[2])
            self.after_step()
            if self.target is None or (self.t % 10 == 0 and self.t < 200 and self.presses == 0
                                       and phase == "approach" and not self.target.get("late_refined")):
                t2 = self.choose_target()
                if t2 is not None:
                    if self.target is None or np.linalg.norm(t2["xy"] - self.target["xy"]) > 0.02:
                        log("target (re)chosen", np.round(t2["xy"], 3).tolist(), "r %.3f" % t2["r"], "line", t2["line"])
                        self.target = t2
                        try:
                            self.refine_target()
                        except Exception as ex:
                            log("refine_target failed", repr(ex))
            # once: re-measure the target when the cube is well clear of it (no occlusion bias)
            if self.target is not None and not self.target.get("late_refined") and self.presses == 0 \
                    and phase in ("approach", "hover") and self.lost == 0 and self.cube.get("xy") is not None:
                xy = self.cube["xy"]
                cur2, tau2 = self.time_to_centre()
                if np.linalg.norm(xy - self.target["xy"]) > self.target["r"] + 0.07 and (tau2 is None or abs(tau2) > 6):
                    self.target["late_refined"] = True
                    try:
                        self.refine_target()
                    except Exception as ex:
                        log("refine_target failed", repr(ex))


def main(ctx):
    log = Logger()
    log("start", VERSION)
    c = None
    try:
        c = Controller(ctx, log)
        c.run()
    except EpisodeOver as e:
        log("episode over:", e)
    except Exception:
        log("EXCEPTION", traceback.format_exc())
        # keep the robot still for a moment rather than leaving mid-motion
        try:
            if c is not None and not c.ended:
                c.hold_rest()
        except Exception:
            pass
    finally:
        if c is not None:
            log("final: t=%d presses=%d complete=%s ended=%s p2w_calls=%d" % (
                c.t, c.presses, c.complete, c.ended, c.p2w_calls))
