"""ButtonUnmaskSwap controller (written blind: one simulator attempt in total).

Pipeline (each step logs, never raises out of main):
  INIT     observe, parse instruction -> plan, fit front camera model (plus_pixel_to_position)
  SCENE    height-above-table segmentation -> bins / cubes / button; bin tracker init
  VIDEO    if conditioning frames are reachable on disk: 2D tracking -> cube->bin labels
  PRESS    close gripper, hover, push down on button, lift   (tracking every observation)
  WATCH    park arm, observe every step until bins static     (tracking every observation)
  PICK     approach labelled bin, refine, descend, close, lift (verify fingers not closed empty)
  HOLD     keep lifted until task_complete / episode end
Exits: episode_ended -> return; exceptions -> logged, continue with next phase.
"""
import json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from obsparse import parse_reply, describe
from geom import fit_camera, tool_grid, rotvec_to_mat, mat_to_rotvec, query_points, lut_fit, lut_points
from percept import segment, classify, choose_button, blob_str, lab, table_height, is_cube_like
from track import Tracker, assign
from plan import parse_instruction
import video as videomod

VERSION = "bus-v1"
OUT = "/workspace/output"

# ---- tunables (untested: written before any simulator contact) ----
VMAX = 0.4            # action units (x0.05 m per step)
VSLOW = 0.15
HOVER = 0.10          # m above object top for approach
GRASP_DEPTH = 0.028   # m below bin top for finger centre
LIFT = 0.17           # m lift above grasp
PRESS_DEPTH = 0.018   # m below button top to push
WATCH_STATIC = 40     # steps without bin motion to declare settled
WATCH_MIN = 30
WATCH_MAX = 500
WATCH_NOMOTION = 110
WALL_SOFT = 3000      # s: stop watching / tracking, go straight to the pick
WALL_HARD = 4150      # s: stop issuing actions (episode wall limit 4500 s incl. startup)


class EpisodeEnded(Exception):
    pass


class Logger:
    def __init__(self):
        self.t0 = time.time()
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
                self.f.write(s + "\n"); self.f.flush()
            except Exception:
                pass


def save_img(arr, name):
    try:
        from PIL import Image
        a = np.asarray(arr)
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        Image.fromarray(a).save(os.path.join(OUT, name))
    except Exception:
        pass


class Controller:
    def __init__(self, ctx):
        self.ctx = ctx
        self.log = Logger()
        self.obs = None
        self.nsteps = 0
        self.ended = False
        self.complete = False
        self.cam = None
        self.ztab = 0.0
        self.R0 = np.eye(3)
        self.rot_ok = True
        self.grip_cmd = -1.0
        self.tracker = None
        self.bin_model = None
        self.button = None
        self.cube_names = []
        self.roi = None
        self.grid_stride = 5
        self.track_enabled = True
        self.last_motion_step = None
        self.nobs = 0
        self.home = None
        self.remaining = None

    # ------------------------------------------------------------------ I/O
    def _ingest(self, rep, what):
        o = parse_reply(rep)
        if o.ended:
            self.ended = True
        if o.complete:
            if not self.complete:
                self.log("TASK_COMPLETE reported at step", self.nsteps)
            self.complete = True
        if o.remaining is not None:
            self.remaining = o.remaining
        return o

    def observe(self):
        rep = None
        for k in range(3):
            try:
                rep = self.ctx.call("plus_observe")
                break
            except Exception as e:
                self.log("observe error %r (try %d)" % (e, k))
                if k == 2:
                    raise
                time.sleep(1.0)
        o = self._ingest(rep, "observe")
        if self.nobs == 0:
            self.log("first observe reply structure:\n" + describe(rep, 4000))
        self.nobs += 1
        if o.state is None and self.obs is not None:
            o.state = self.obs.state
        self.obs = o
        return o

    def elapsed(self):
        return time.time() - self.log.t0

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        if self.elapsed() > WALL_HARD:
            self.log("wall-clock hard limit reached; stopping")
            self.ended = True
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        if self.remaining is not None and self.remaining <= 0:
            self.ended = True
            raise EpisodeEnded()
        if self.remaining is not None:
            rows = rows[:max(1, self.remaining)]
        rep = self.ctx.call("plus_step", actions=rows)
        self.nsteps += len(rows)
        o = self._ingest(rep, "step")
        if self.nsteps == len(rows):
            self.log("first step reply structure:\n" + describe(rep, 2500))
        if o.state is None or "front" not in o.rgb or (self.cam is not None and self.cam.ok_dense() and self.cam.get_depth(o) is None):
            if self.ended:
                raise EpisodeEnded()
            o2 = self.observe()
            o = o2
        self.obs = o
        if self.ended:
            raise EpisodeEnded()
        return o

    # -------------------------------------------------------------- motion
    def rot_row(self, Rt, nrows=1):
        if not self.rot_ok or self.obs.ee_rotvec is None:
            return [0.0, 0.0, 0.0]
        Rc = rotvec_to_mat(self.obs.ee_rotvec)
        e = mat_to_rotvec(Rt @ Rc.T)
        n = np.linalg.norm(e)
        if n < 0.03:
            return [0.0, 0.0, 0.0]
        r = np.clip(e / 0.5 * 0.7 / max(1, nrows), -0.3, 0.3)
        return list(r)

    def rot_err(self, Rt):
        if self.obs.ee_rotvec is None:
            return 0.0
        Rc = rotvec_to_mat(self.obs.ee_rotvec)
        return float(np.linalg.norm(mat_to_rotvec(Rt @ Rc.T)))

    def hold(self, n, per_call=1, track=True):
        for _ in range(max(1, n // per_call)):
            self.step([[0, 0, 0, 0, 0, 0, self.grip_cmd]] * per_call)
            if track:
                self.track_obs()

    def move_to(self, target, tol=0.006, vmax=VMAX, max_steps=150, per_call=8, track=True, Rt=None, zmin=None):
        target = np.asarray(target, float).copy()
        if zmin is not None:
            target[2] = max(target[2], zmin)
        Rt = self.R0 if Rt is None else Rt
        used = 0
        hist = []
        rerr_hist = []
        while used < max_steps:
            p = self.obs.ee_pos
            if p is None:
                self.observe(); p = self.obs.ee_pos
                if p is None:
                    return False
            err = target - p
            d = float(np.linalg.norm(err))
            re = self.rot_err(Rt)
            rerr_hist.append(re)
            if len(rerr_hist) >= 6 and rerr_hist[-1] > rerr_hist[-6] + 0.15 and rerr_hist[-1] > 0.3 and self.rot_ok:
                self.log("rotation control diverging (%.2f -> %.2f); disabling" % (rerr_hist[-6], rerr_hist[-1]))
                self.rot_ok = False
            if d < tol and (re < 0.06 or not self.rot_ok):
                return True
            speed = min(vmax, max(0.05, 0.8 * d / 0.05))
            n = max(1, min(per_call, int(0.6 * d / (speed * 0.05))))
            if d < tol:
                speed = 0.0
            row = list(err / max(d, 1e-9) * speed) + self.rot_row(Rt, n) + [self.grip_cmd]
            self.step([row] * n)
            used += n
            if track:
                self.track_obs()
            hist.append(d)
            if len(hist) >= 5 and hist[-5] - hist[-1] < 0.002 and d > tol:
                self.log("move_to stalled at d=%.3f target=%s ee=%s" % (d, np.round(target, 3), np.round(self.obs.ee_pos, 3)))
                return False
        return False

    def gripper(self, cmd, n=12, track=True, calib=False):
        self.grip_cmd = float(cmd)
        for _ in range(max(1, n // 3)):
            self.step([[0, 0, 0, 0, 0, 0, self.grip_cmd]] * 3)
            if track:
                self.track_obs()
        if calib:
            w = self.finger_width()
            if cmd > 0:
                self.w_closed = w
            else:
                self.w_open = w
            self.log("gripper calib: cmd %+.0f -> width %s" % (cmd, w))

    def finger_width(self):
        f = self.obs.fingers
        if f is None:
            return None
        return float(np.sum(np.abs(f)))

    def grasp_empty(self, w):
        """True if finger reading w looks like a closed-on-nothing gripper (uses runtime calibration)."""
        if w is None:
            return False
        wo, wc = getattr(self, "w_open", None), getattr(self, "w_closed", None)
        if wo is not None and wc is not None and abs(wo - wc) > 1e-4:
            return abs(w - wc) < 0.2 * abs(wo - wc)
        return w < 0.006

    # ---------------------------------------------------------- perception
    def scene(self, obs=None, full=False, ignore_robot=False, roi=None, stride=None):
        obs = obs or self.obs
        rgbf = obs.rgb.get("front")
        if rgbf is None:
            return [], None
        P = None
        if self.cam is not None and self.cam.ok_dense():
            d = self.cam.get_depth(obs)
            if d is not None:
                P = self.cam.backproject(d)
        elif getattr(self, "lut", None) is not None:
            try:
                self.check_lut(obs)
                P = lut_points(self.lut, obs, "front")
            except Exception as e:
                self.log("lut_points error %r" % e); P = None
        if P is not None:
            if True:
                H, W = P.shape[:2]
                V, U = np.mgrid[0:H, 0:W]
                rgb = rgbf if rgbf.shape[:2] == (H, W) else rgbf[(V * rgbf.shape[0] // H), (U * rgbf.shape[1] // W)]
                blobs, aux = segment(P, rgb, U, V, self.ztab, ee=obs.ee_pos, stride=1, ignore_robot=ignore_robot)
                return blobs, dict(aux, P=P)
        if obs.step_id is None:
            return [], None
        box = roi if roi is not None else (None if (full or self.roi is None) else self.roi)
        if stride is None:
            stride = 6 if box is None else self.grid_stride
        P, us, vs = tool_grid(self.ctx, obs, "front", stride=stride, box=box)
        U, V = np.meshgrid(us, vs)
        rgb = rgbf[np.clip(V, 0, rgbf.shape[0] - 1), np.clip(U, 0, rgbf.shape[1] - 1)]
        blobs, aux = segment(P, rgb, U, V, self.ztab, ee=obs.ee_pos, stride=stride, ignore_robot=ignore_robot)
        return blobs, dict(aux, P=P)

    def check_lut(self, obs):
        last = getattr(self, "_lut_check", -999)
        if self.nsteps - last < 25 or obs.step_id is None:
            return
        self._lut_check = self.nsteps
        rng = np.random.default_rng(self.nsteps)
        H, W = obs.rgb["front"].shape[:2]
        uvs = [(float(rng.integers(4, W - 4)), float(rng.integers(4, H - 4))) for _ in range(24)]
        pts = query_points(self.ctx, obs.step_id, "front", uvs)
        P = lut_points(self.lut, obs, "front")
        errs = []
        for (u, v), p in zip(uvs, pts):
            if p is not None and np.all(np.isfinite(P[int(v), int(u)])):
                errs.append(np.linalg.norm(P[int(v), int(u)] - np.asarray(p)))
        med = float(np.median(errs)) if errs else 1.0
        if med > 0.012:
            self.log("lut check: median err %.3f -> relearn" % med)
            lut = lut_fit(self.ctx, obs, "front", self.cam.M, log=self.log)
            if lut is not None:
                self.lut = lut

    def dense(self):
        return (self.cam is not None and self.cam.ok_dense()) or getattr(self, "lut", None) is not None

    def bin_match(self, b):
        m = self.bin_model
        if m is None:
            return False
        if np.linalg.norm(lab(b["color"]) - m["lab"]) > m.get("cthr", 30.0):
            return False
        if not (0.35 * m["ext"] <= b["ext"][0] <= 2.0 * m["ext"]):
            return False
        if b["npx"] < 0.2 * m["npx"]:
            return False
        if b["htop"] < 0.55 * m["htop"]:
            return False
        return True

    def cube_dets(self, blobs):
        out = {}
        for b in blobs:
            if self.bin_model is not None and self.bin_match(b):
                continue
            if self.button is not None and np.linalg.norm(b["top_xyz"][:2] - self.button["top_xyz"][:2]) < 0.03:
                continue
            if is_cube_like(b) and (b["cname"] in self.cube_names or not self.tracker_ready()):
                if b["cname"] not in out:
                    out[b["cname"]] = b["top_xyz"][:2]
        return out

    def tracker_ready(self):
        return self.tracker is not None and self.tracker.initialized()

    def try_init_bins(self, blobs, why="", need_stable=True):
        cls = classify(blobs)
        bins = [b for b in cls["bins"] if b["htop"] < 0.15]
        if len(bins) >= 2 and need_stable:
            prev = getattr(self, "_bin_cand", None)
            prev_t = getattr(self, "_bin_cand_t", None)
            if prev is not None and prev_t == self.nsteps:
                return None
            self._bin_cand = [b["top_xyz"].copy() for b in bins]
            self._bin_cand_t = self.nsteps
            if prev is None or len(prev) != len(bins):
                return None
            D = np.array([[np.linalg.norm(p - b["top_xyz"]) for b in bins] for p in prev])
            if D.min(1).max() > 0.006:
                return None
        if len(bins) >= 2:
            labs = np.array([lab(b["color"]) for b in bins])
            spread = float(np.max(np.linalg.norm(labs - labs.mean(0), axis=1)))
            self.bin_model = dict(lab=labs.mean(0), cthr=max(30.0, spread + 15.0),
                                  ext=float(np.median([b["ext"][0] for b in bins])),
                                  npx=float(np.median([b["npx"] for b in bins])),
                                  htop=float(np.median([b["htop"] for b in bins])),
                                  uvr=float(np.median([max(b["bbox"][2] - b["bbox"][0], b["bbox"][3] - b["bbox"][1]) for b in bins])) / 2)
            if self.tracker is None:
                self.tracker = Tracker(gate=0.07, cover_r=0.045, vanish_frames=2, move_eps=0.0025, log=self.log, name="live")
            self.tracker.init_bins([b["top_xyz"][:2] for b in bins], extra=bins)
            self.log("bins initialised (%s): %d model=%s" % (why, len(bins), {k: np.round(v, 3).tolist() if isinstance(v, np.ndarray) else round(v, 3) for k, v in self.bin_model.items()}))
            return cls
        return None

    def track_obs(self):
        if not self.track_enabled:
            return
        if self.elapsed() > WALL_SOFT + 600:
            return
        try:
            blobs, aux = self.scene()
            if not self.tracker_ready():
                cls = self.try_init_bins(blobs, "late@%d" % self.nsteps)
                if self.tracker is None:
                    self.tracker = Tracker(gate=0.07, cover_r=0.045, vanish_frames=2, move_eps=0.0025, log=self.log, name="live")
                cubes = self.cube_dets(blobs)
                for c in cubes:
                    if c not in self.cube_names:
                        self.cube_names.append(c)
                self.tracker.update([], cubes, t=self.nsteps)
                return
            dets = [b for b in blobs if self.bin_match(b)]
            cubes = self.cube_dets(blobs)
            moved = self.tracker.update([b["top_xyz"][:2] for b in dets], cubes, t=self.nsteps, dt=max(1, self.nsteps - getattr(self, "_last_track_t", self.nsteps - 1)), extras=dets)
            self._last_track_t = self.nsteps
            if moved:
                if self.last_motion_step is None:
                    self.log("bin motion first seen at step", self.nsteps)
                self.last_motion_step = self.nsteps
            if self.nsteps % 10 == 0:
                self.log("step %d track: %s | cubes %s | dets %d" % (self.nsteps, self.tracker.summary(), {c: np.round(p, 3).tolist() for c, p in cubes.items()}, len(dets)))
        except EpisodeEnded:
            raise
        except Exception as e:
            self.log("track_obs error", repr(e), traceback.format_exc()[-800:])

    # ------------------------------------------------------------ phases
    def init(self):
        o = self.observe()
        self.obs0 = o
        self.obs0_images_n = o.n_images
        self.instruction = o.instruction
        if not self.instruction:
            for t in o.texts:
                if len(t) > 10:
                    self.instruction = t
                    break
        self.plan = parse_instruction(self.instruction)
        if not any(a[0] == "press" for a in self.plan):
            # task family is ButtonUnmaskSwap: a button press precedes the unmasking
            self.plan.insert(0, ("press", None))
        self.log("instruction:", repr(self.instruction), "plan:", self.plan)
        self.log("state:", None if o.state is None else np.round(o.state, 4).tolist(), "step_id:", o.step_id,
                 "remaining:", o.remaining, "rgb:", {k: v.shape for k, v in o.rgb.items()},
                 "depth:", {k: [(n, a.shape, str(a.dtype), float(np.nanmin(a)) if a.size else None, float(np.nanmax(a)) if a.size else None) for n, a in v] for k, v in o.depth.items()})
        try:
            self.log("calib:", json.dumps(o.calib)[:1500])
        except Exception:
            pass
        if o.ee_rotvec is not None:
            self.R0 = rotvec_to_mat(o.ee_rotvec)
        self.home = None if o.ee_pos is None else o.ee_pos.copy()
        if "front" in o.rgb:
            save_img(o.rgb["front"], "front_000_init.png")
        if "wrist" in o.rgb:
            save_img(o.rgb["wrist"], "wrist_000_init.png")
        self.cam, good = fit_camera(self.ctx, o, "front", log=self.log)
        self.log("camera dense:", self.cam.ok_dense(), "rms:", self.cam.rms, "src:", self.cam.depth_src)
        if not self.cam.ok_dense() and len(good) < 8:
            # try again with a depth window
            self.log("few valid tool points; retry with radius 2")
        self.lut = None
        if not self.cam.ok_dense() and self.cam.M is not None and o.cands:
            try:
                self.lut = lut_fit(self.ctx, o, "front", self.cam.M, log=self.log)
                self.log("lut depth decoder:", None if self.lut is None else "ok med err %.4f" % self.lut["med"])
            except Exception as e:
                self.log("lut_fit error %r" % e); self.lut = None
        if self.cam.ok_dense():
            d = self.cam.get_depth(o)
            P = self.cam.backproject(d)
        elif self.lut is not None:
            P = lut_points(self.lut, o, "front")
        else:
            P, us, vs = tool_grid(self.ctx, o, "front", stride=6)
        try:
            Pt = P
            if self.home is not None:
                dxy = np.linalg.norm(np.nan_to_num(P[..., :2], nan=99) - self.home[:2], axis=-1)
                sel = (dxy < 0.55) & (np.nan_to_num(P[..., 2], nan=99) < self.home[2] - 0.05)
                if sel.sum() > 200:
                    Pt = np.where(sel[..., None], P, np.nan)
            self.ztab = table_height(Pt)
        except Exception as e:
            self.log("table estimate error %r" % e)
            self.ztab = table_height(P)
        self.log("table z = %.4f" % self.ztab)

    def initial_scene(self):
        blobs, aux = self.scene(full=True)
        self.log("initial blobs: %d" % len(blobs))
        for b in sorted(blobs, key=lambda b: -b["npx"])[:25]:
            self.log("  blob", blob_str(b))
        cls = classify(blobs)
        self.log("classify: bins=%d cubes=%s others=%d tall=%d" % (len(cls["bins"]), [c["cname"] for c in cls["cubes"]], len(cls["others"]), len(cls["tall"])))
        self.cube_names = [c["cname"] for c in cls["cubes"]]
        self.tracker = Tracker(gate=0.07, cover_r=0.045, vanish_frames=2, move_eps=0.0025, log=self.log, name="live")
        if len(cls["bins"]) >= 2:
            self.try_init_bins(blobs, "initial", need_stable=False)
        btn_col = None
        for a in self.plan:
            if a[0] == "press" and a[1]:
                btn_col = a[1]
        self.button = choose_button(cls["others"], cls["cubes"], cls["bins"], color=btn_col)
        if self.button is None and any(a[0] == "press" for a in self.plan):
            # second pass with lower height threshold
            P = aux["P"] if aux else None
            if P is not None:
                H, W = P.shape[:2]
                V, U = np.mgrid[0:H, 0:W]
                rgbf = self.obs.rgb["front"]
                rgb = rgbf if rgbf.shape[:2] == (H, W) else rgbf[np.clip(V * rgbf.shape[0] // H, 0, rgbf.shape[0] - 1), np.clip(U * rgbf.shape[1] // W, 0, rgbf.shape[1] - 1)]
                if not self.dense():
                    U = U * 6 + 3; V = V * 6 + 3
                b2, _ = segment(P, rgb, U, V, self.ztab, ee=self.obs.ee_pos, stride=1 if self.dense() else 6, hmin=0.003)
                known = cls["bins"] + cls["cubes"]
                rest = [b for b in b2 if not b["tall"] and all(np.linalg.norm(b["top_xyz"][:2] - k["top_xyz"][:2]) > 0.03 for k in known)]
                self.button = choose_button(rest, cls["cubes"], cls["bins"], color=btn_col)
        if self.button is not None:
            self.log("button:", blob_str(self.button))
        else:
            self.log("NO BUTTON FOUND")
        # region of interest for grid-mode tracking
        objs = cls["bins"] + cls["cubes"] + ([self.button] if self.button else []) + cls["others"]
        if objs:
            u0 = min(b["bbox"][0] for b in objs) - 50; v0 = min(b["bbox"][1] for b in objs) - 40
            u1 = max(b["bbox"][2] for b in objs) + 50; v1 = max(b["bbox"][3] for b in objs) + 40
            H, W = self.obs.rgb["front"].shape[:2]
            self.roi = (int(max(0, u0)), int(max(0, v0)), int(min(W, u1)), int(min(H, v1)))
        # first tracker update with cubes
        cubes = {c["cname"]: c["top_xyz"][:2] for c in cls["cubes"]}
        self.tracker.update([b["top_xyz"][:2] for b in cls["bins"]] if self.tracker.initialized() else [], cubes, t=self.nsteps)
        self._last_track_t = self.nsteps
        self.init_cls = cls
        self.init_aux = aux

    def run_video(self):
        try:
            seqs = videomod.find_video_frames(self.obs.meta, log=self.log)
        except Exception as e:
            self.log("find_video_frames error", repr(e)); seqs = []
        try:
            if self.obs0_images_n > 4:
                fr = [a for lab_, a in self.obs0.raw_images if a.ndim == 3 and a.shape[:2] == self.obs.rgb["front"].shape[:2] and "wrist" not in lab_.lower() and "depth" not in lab_.lower()]
                if len(fr) >= 3:
                    seqs.insert(0, ("reply-images", fr))
        except Exception as e:
            self.log("reply-image video error %r" % e)
        if not seqs or not self.tracker_ready() or self.bin_model is None:
            self.log("video: skipped (seqs=%d tracker=%s)" % (len(seqs), self.tracker_ready()))
            return
        front = self.obs.rgb["front"]
        for name, paths in seqs[:3]:
            frames = paths if (paths and isinstance(paths[0], np.ndarray)) else videomod.load_frames(paths, front.shape[:2])
            if len(frames) < 3:
                continue
            diff = float(np.mean(np.abs(frames[-1].astype(float) - front.astype(float))))
            diff0 = float(np.mean(np.abs(frames[0].astype(float) - front.astype(float))))
            self.log("video %s: %d frames, last-vs-current diff %.1f first-vs-current %.1f" % (name, len(frames), diff, diff0))
            if min(diff, diff0) > 40:
                continue
            excl = np.zeros(front.shape[:2], bool)
            try:
                robot = self.init_aux.get("robot") if self.init_aux else None
                mask = self.init_aux.get("mask") if self.init_aux else None
                h = self.init_aux.get("h")
                if robot is not None and robot.shape == excl.shape:
                    excl |= robot
                if h is not None and h.shape == excl.shape:
                    excl |= (h > 0.22)
            except Exception:
                pass
            table_lab = None
            try:
                h = self.init_aux.get("h")
                if h is not None and h.shape == front.shape[:2]:
                    tm = (h > -0.004) & (h < 0.004)
                    if tm.sum() > 100:
                        table_lab = np.median(lab(front[tm].astype(float)), 0)
            except Exception:
                pass
            names = list(dict.fromkeys(self.cube_names + [a[1] for a in self.plan if a[0] == "pick" and a[1]]))
            area = float(self.bin_model["npx"]) if self.dense() else float(self.bin_model["npx"]) * 16
            vt = videomod.track_video(frames, names, self.bin_model["lab"], area, self.bin_model.get("uvr", 15), excl, table_lab=table_lab,
                                      expected=len(self.tracker.tracks), log=self.log)
            if vt is None or not vt.initialized():
                # fallback: cube last positions in image -> live bin containing that pixel
                if vt is not None:
                    for col, c in vt.cubes.items():
                        self.assign_from_pixel(col, c["p"])
                continue
            # hand off: video bins (pixels) -> live bins (uv)
            live = self.tracker.tracks
            luv = [tr["extra"]["uv"] if tr.get("extra") else None for tr in live]
            D = np.array([[np.linalg.norm(vtr["p"] - u) if u is not None else 1e6 for u in luv] for vtr in vt.tracks])
            pairs = assign(D, 40.0)
            for i, j in pairs:
                for col in vt.tracks[i]["labels"]:
                    for tr in live:
                        if col in tr["labels"]:
                            tr["labels"].remove(col)
                    live[j]["labels"].append(col)
                    self.log("video label %s -> live bin %d (d=%.1fpx)" % (col, live[j]["id"], D[i, j]))
            for col, c in vt.cubes.items():
                if self.tracker.bin_for(col) is None and col not in [k for k, v in self.tracker.cubes.items() if v["miss"] == 0]:
                    self.assign_from_pixel(col, c["p"])
            break

    def assign_from_pixel(self, col, uv):
        best = None
        for tr in self.tracker.tracks:
            e = tr.get("extra")
            if not e:
                continue
            u0, v0, u1, v1 = e["bbox"]
            inside = (u0 - 4 <= uv[0] <= u1 + 4) and (v0 - 4 <= uv[1] <= v1 + 4)
            d = np.linalg.norm(np.asarray(uv) - e["uv"])
            if inside and (best is None or d < best[0]):
                best = (d, tr)
        if best is not None and self.tracker.bin_for(col) is None:
            best[1]["labels"].append(col)
            self.log("pixel label %s -> live bin %d" % (col, best[1]["id"]))

    def do_press(self):
        b = self.button
        if b is None:
            self.log("press: no button; skipping")
            return False
        x, y = b["top_xyz"][:2]
        ztop = self.ztab + b["htop"]
        self.log("PRESS start step %d at (%.3f,%.3f) top %.3f" % (self.nsteps, x, y, ztop))
        self.gripper(1.0, n=12, calib=True)
        self.move_to([x, y, ztop + HOVER], per_call=3, zmin=self.ztab + 0.05)
        self.move_to([x, y, ztop + 0.03], vmax=0.25, per_call=2, tol=0.005)
        zgoal = max(ztop - PRESS_DEPTH, self.ztab + 0.004)
        zs = []
        for k in range(30):
            p = self.obs.ee_pos
            exy = np.array([x, y]) - p[:2]
            dz = zgoal - p[2]
            row = [float(np.clip(exy[0] / 0.05 * 0.6, -0.1, 0.1)), float(np.clip(exy[1] / 0.05 * 0.6, -0.1, 0.1)),
                   float(np.clip(dz / 0.05 * 0.8, -VSLOW, 0.0) if dz < 0 else -0.02)] + self.rot_row(self.R0) + [1.0]
            self.step([row])
            self.track_obs()
            zs.append(self.obs.ee_pos[2])
            if self.obs.ee_pos[2] <= zgoal + 0.002:
                break
            if len(zs) >= 5 and zs[-5] - zs[-1] < 0.001:
                self.log("press: contact/stall at z=%.3f (top %.3f)" % (zs[-1], ztop))
                # keep pushing a bit
                for _ in range(6):
                    self.step([[0, 0, -0.3] + [0, 0, 0] + [1.0]])
                    self.track_obs()
                break
        self.log("press: reached z=%.3f goal %.3f" % (self.obs.ee_pos[2], zgoal))
        self.hold(3)
        self.press_step = self.nsteps
        if "front" in self.obs.rgb:
            save_img(self.obs.rgb["front"], "front_%04d_press.png" % self.nsteps)
        self.move_to([x, y, ztop + HOVER], per_call=2, vmax=0.3)
        return True

    def watch(self):
        start = self.nsteps
        if self.home is not None:
            self.move_to(self.home, per_call=2, vmax=0.35, max_steps=60)
        cap = WATCH_MAX
        if self.remaining is not None:
            cap = min(cap, max(0, self.remaining - 260))
        self.log("WATCH start step %d cap %d" % (self.nsteps, cap))
        while self.nsteps - start < cap and self.elapsed() < WALL_SOFT:
            self.hold(1)
            since = self.nsteps - start
            lm = self.last_motion_step
            if lm is not None and lm >= start - 5:
                if since >= WATCH_MIN and self.nsteps - lm >= WATCH_STATIC:
                    break
            elif since >= WATCH_NOMOTION:
                break
        self.log("WATCH end step %d (last motion %s) %s" % (self.nsteps, self.last_motion_step, self.tracker.summary() if self.tracker else None))
        if "front" in self.obs.rgb:
            save_img(self.obs.rgb["front"], "front_%04d_watched.png" % self.nsteps)

    def choose_target(self, col):
        if not self.tracker_ready():
            return None
        tr = self.tracker.bin_for(col) if col else None
        if tr is not None:
            self.log("target bin %d for %s" % (tr["id"], col))
            return tr
        free = [t for t in self.tracker.tracks if not t["labels"]]
        pool = free if free else self.tracker.tracks
        tr = pool[len(pool) // 2]
        self.log("NO LABEL for %s; guessing bin %d from %d candidates" % (col, tr["id"], len(pool)))
        return tr

    def refine(self, tr):
        roi = None; stride = None
        if not self.dense():
            e = tr.get("extra") or {}
            bb = e.get("bbox")
            if bb is not None and self.cam is not None and self.cam.M is not None:
                uv = self.cam.project(np.array([[tr["p"][0], tr["p"][1], self.ztab + 0.5 * self.bin_model["htop"]]]))[0]
                hw = max(bb[2] - bb[0], bb[3] - bb[1]) * 0.5 + 14
                H, W = self.obs.rgb["front"].shape[:2]
                roi = (int(max(0, uv[0] - hw)), int(max(0, uv[1] - hw)), int(min(W, uv[0] + hw)), int(min(H, uv[1] + hw)))
                stride = 2
        blobs, _ = self.scene(roi=roi, stride=stride)
        best = None
        for b in blobs:
            if self.bin_match(b) or (b["htop"] > 0.03 and not b["tall"]):
                d = np.linalg.norm(b["top_xyz"][:2] - tr["p"])
                if d < 0.05 and (best is None or d < best[0]):
                    best = (d, b)
        return best[1] if best else None

    def do_pick(self, col, place_back=False):
        tr = self.choose_target(col)
        if tr is None:
            # last resort: re-classify
            blobs, _ = self.scene()
            self.try_init_bins(blobs, "pick")
            tr = self.choose_target(col)
            if tr is None:
                self.log("pick: no bins known")
                return False
        info = tr.get("extra") or {}
        htop = float(info.get("htop", self.bin_model["htop"] if self.bin_model else 0.06))
        for attempt in range(3):
            x, y = tr["p"]
            self.log("PICK attempt %d bin %d at (%.3f,%.3f) htop %.3f step %d" % (attempt, tr["id"], x, y, htop, self.nsteps))
            self.gripper(-1.0, n=12, calib=(attempt == 0))
            self.move_to([x, y, self.ztab + htop + HOVER], per_call=3, zmin=self.ztab + 0.08)
            # if the bin moved meanwhile, follow it
            for _ in range(3):
                if np.linalg.norm(tr["p"] - np.array([x, y])) > 0.015:
                    x, y = tr["p"]
                    self.move_to([x, y, self.ztab + htop + HOVER], per_call=3)
                else:
                    break
            b = self.refine(tr)
            Rt = self.R0
            if b is not None:
                x, y = b["top_xyz"][:2]
                htop = b["htop"]
                self.log("refined:", blob_str(b))
                ext = b["ext"]
                if ext[1] > 0 and ext[0] / max(ext[1], 1e-3) > 1.3 and ext[1] > 0.055 and self.obs.ee_rotvec is not None:
                    R = rotvec_to_mat(self.obs.ee_rotvec)
                    cd = R[:2, 1]
                    minor = b["ang"] + np.pi / 2
                    dyaw = (minor - np.arctan2(cd[1], cd[0]) + np.pi / 2) % np.pi - np.pi / 2
                    if abs(dyaw) > 0.15:
                        c, s = np.cos(dyaw), np.sin(dyaw)
                        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                        Rt = Rz @ self.R0
                        self.log("yaw align %.2f rad" % dyaw)
            self.move_to([x, y, self.ztab + htop + 0.035], per_call=3, vmax=0.3, Rt=Rt)
            zg = self.ztab + max(htop - GRASP_DEPTH, 0.5 * htop, 0.014)
            ok = self.move_to([x, y, zg], per_call=2, vmax=0.15, tol=0.005, Rt=Rt, track=False)
            if not ok and self.obs.ee_pos[2] > zg + 0.015:
                self.log("descent blocked at z=%.3f (goal %.3f); re-perceive and retry" % (self.obs.ee_pos[2], zg))
                self.move_to([x, y, self.ztab + htop + HOVER], per_call=3, Rt=Rt)
                continue
            self.gripper(1.0, n=15, track=False)
            w = self.finger_width()
            self.log("closed: finger width %s" % w)
            if self.grasp_empty(w):
                self.log("grasp missed (fingers closed)")
                self.gripper(-1.0, n=6, track=False)
                self.move_to([x, y, self.ztab + htop + HOVER], per_call=3)
                continue
            self.move_to([x, y, zg + LIFT], per_call=4, vmax=0.25, Rt=Rt, track=False)
            w2 = self.finger_width()
            self.log("lifted: ee=%s finger width %s complete=%s" % (np.round(self.obs.ee_pos, 3).tolist(), w2, self.complete))
            if "front" in self.obs.rgb:
                save_img(self.obs.rgb["front"], "front_%04d_lift.png" % self.nsteps)
            if self.grasp_empty(w2):
                self.log("lost grip during lift")
                self.gripper(-1.0, n=6, track=False)
                continue
            self.hold(8, track=False)
            if place_back and not self.complete:
                self.move_to([x, y, zg + 0.005], per_call=3, vmax=0.2, Rt=Rt, track=False)
                self.gripper(-1.0, n=9, track=False)
                self.move_to([x, y, self.ztab + htop + HOVER], per_call=3, track=False)
                self.tracker.tracks = [t for t in self.tracker.tracks if t is not tr] + [tr]
            return True
        return False

    def run(self):
        self.init()
        try:
            self.initial_scene()
        except EpisodeEnded:
            raise
        except Exception as e:
            self.log("initial_scene error", repr(e), traceback.format_exc()[-1500:])
        try:
            self.run_video()
        except EpisodeEnded:
            raise
        except Exception as e:
            self.log("video error", repr(e), traceback.format_exc()[-1500:])
        if self.tracker_ready():
            self.log("after video: %s" % self.tracker.summary())
        picks = [a for a in self.plan if a[0] == "pick"]
        npick = 0
        for i, (kind, col) in enumerate(self.plan):
            if self.ended:
                break
            try:
                if kind == "press":
                    self.do_press()
                    self.watch()
                elif kind == "pick":
                    npick += 1
                    self.do_pick(col, place_back=npick < len(picks))
            except EpisodeEnded:
                raise
            except Exception as e:
                self.log("phase %s error %r\n%s" % (kind, e, traceback.format_exc()[-1500:]))
        self.log("plan done: complete=%s step=%d" % (self.complete, self.nsteps))
        # hold lifted pose a while so success can register
        for _ in range(20):
            if self.ended or self.complete:
                break
            self.hold(2, per_call=2, track=False)
        if self.complete and not self.ended:
            self.hold(6, per_call=2, track=False)


def main(ctx):
    c = Controller(ctx)
    try:
        c.run()
    except EpisodeEnded:
        c.log("episode ended at step %d complete=%s" % (c.nsteps, c.complete))
    except Exception as e:
        c.log("FATAL", repr(e), traceback.format_exc())
    c.log("main return: steps=%d complete=%s ended=%s" % (c.nsteps, c.complete, c.ended))
