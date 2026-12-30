"""InsertPeg controller (blind-built; see README.md for the transition table).

Pipeline: init -> calibrate -> scan -> hole -> grasp -> peg_in_hand -> carry -> insert -> finish.
Every phase catches its own failures; main() never raises.
"""
import math
import os
import time
import traceback

import numpy as np

from geom import (rotvec_to_mat, mat_to_rotvec, rot_axis, topdown_R, yaw_of_R, wrap, unit, dlt_fit, project)
from ipio import log
from robot import Robot, EpisodeOver
import perception as pc
import video as vid

VERSION = "insertpeg-v2"
WALL_BUDGET_S = 3700.0          # of the 4500 s limit (startup included)
CLEAR_Z = 0.10                  # clearance above box top for transit
GRASP_OFF_FRAC = 0.65           # grasp point offset from peg centre toward tail, fraction of half-length
PRE_INSERT_GAP = 0.04           # head distance before face at pre-insert
INSERT_STEP = 0.004             # m per step along hole axis
HAND_CLEAR = 0.035              # TCP must stay this far outside the face
COARSE_STEP = 3                 # px grid for the full-image front scan
INSPECT_TILT_DEG = 15.0         # wrist view looks this much below horizontal
INSPECT_DIST = 0.16             # TCP distance from face during wrist inspection


def main(ctx):
    t0 = time.time()
    log("controller", VERSION, "start")
    robot = None
    try:
        robot = Robot(ctx, t0 + WALL_BUDGET_S)
        Task(robot).run()
    except EpisodeOver as e:
        log("episode over:", e)
    except Exception:
        log("FATAL", traceback.format_exc())
    finally:
        try:
            log("end: steps=%s calls=%s complete=%s ended=%s wall=%.0fs" % (
                getattr(robot, "steps", None), getattr(robot, "n_calls", None), getattr(robot, "complete", None),
                getattr(robot, "ended", None), time.time() - t0))
        except Exception:
            pass


def signed_perm_rotations():
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                M[j, i] = s
            if abs(np.linalg.det(M) - 1) < 1e-6:
                out.append(M)
    return out


class Task:
    def __init__(self, robot):
        self.r = robot
        self.P_front = None      # DLT of front camera
        self.dlt_rms = None
        self.table = 0.0
        self.peg = None
        self.box = None
        self.hole = None         # dict(center, normal(n into box), lat_axis, half_box)
        self.grasp = None        # dict(sgn, q_t, e_t, a_head, tip_t)
        self.rgb_front = None
        self.rgb_front0 = None
        self.video = None
        self.demo = None
        self.instruction = None
        self.empty_close = False

    # ================================================================== run
    def run(self):
        r = self.r
        self.init()
        for name, fn in (("calibrate", self.calibrate), ("scan", self.scan)):
            self._phase(name, fn)
        if self.peg is None or self.box is None:
            log("scan failed; retry after retract")
            self.retract_for_view()
            self._phase("scan2", self.scan)
        if self.peg is None or self.box is None:
            log("ABORT: objects not found")
            self.idle_end()
            return
        if self.peg_suspicious():
            self._phase("wrist_peg", self.wrist_peg_scan)
        self._phase("hole", self.find_hole)
        if self.hole is None:
            self.hole = self.fallback_hole()
        if self.video is not None:
            self._phase("video", self.apply_video)
        ok = False
        for attempt in range(3):
            ok = self._phase("grasp%d" % attempt, lambda: self.do_grasp(attempt))
            if ok:
                break
            self._phase("rescan_peg%d" % attempt, self.rescan_peg)
        if not ok:
            log("ABORT: grasp failed")
            self.idle_end()
            return
        self._phase("peg_in_hand", lambda: self.estimate_in_hand(stage="lift"))
        res = None
        for attempt in range(2):
            self._phase("carry%d" % attempt, self.carry_to_preinsert)
            res = self._phase("insert%d" % attempt, lambda: self.insert(attempt))
            if res or r.complete:
                break
            self._phase("reperceive%d" % attempt, lambda: self.estimate_in_hand(stage="pre"))
        self._phase("finish", lambda: self.finish(res))

    def _phase(self, name, fn):
        t = time.time()
        s0 = self.r.steps
        log("=== phase %s start (steps=%d, remaining=%s, wall_left=%.0f)" % (name, s0, self.r.remaining,
                                                                           self.r.time_left()))
        try:
            out = fn()
        except EpisodeOver:
            raise
        except Exception:
            log("phase %s error:\n%s" % (name, traceback.format_exc()))
            out = None
            try:
                self.r.observe()
            except EpisodeOver:
                raise
            except Exception:
                pass
        log("=== phase %s end -> %s (steps %d, %.1fs)" % (name, _short(out), self.r.steps - s0, time.time() - t))
        if self.r.complete or self.r.ended:
            raise EpisodeOver("complete=%s ended=%s" % (self.r.complete, self.r.ended))
        return out

    # ================================================================== init
    def init(self):
        r = self.r
        obs = r.observe()
        meta = obs["meta"]
        log("observe keys:", list(meta.keys())[:40] if isinstance(meta, dict) else type(meta))
        log("state:", r.state, "flags:", r.ended, r.complete, r.remaining, "step_id:", obs["step_id"])
        log("images:", [(k, v.shape) for k, v in obs["rgb"].items()], "n_img_blocks:", len(obs["images"]))
        try:
            st = r.call("plus_status")
            log("plus_status:", st.all_text[:3000])
            r._update(st)
        except Exception as ex:
            log("plus_status error", repr(ex)[:300])
        self.instruction = r.instruction
        log("instruction:", self.instruction)
        self._list_frames()
        self.rgb_front0 = obs["rgb"].get("front")
        try:
            metas = [meta]
            try:
                metas.append(st.meta)
            except Exception:
                pass
            self.video = vid.load_front_video(metas, self.rgb_front0)
        except Exception:
            log("video load error", traceback.format_exc())
            self.video = None
        if r.state is None:
            raise RuntimeError("no state parsed")
        p, R = r.pose()
        log("pose0 p=%s z-axis=%s x-axis=%s" % (np.round(p, 4), np.round(R[:, 2], 3), np.round(R[:, 0], 3)))
        if R[:, 2] @ np.array([0, 0, -1.0]) < 0.8:
            best = None
            for C in signed_perm_rotations():
                R2 = R @ C
                sc = R2[:, 2] @ np.array([0, 0, -1.0]) + 0.3 * R2[:, 0] @ np.array([1.0, 0, 0])
                if best is None or sc > best[0]:
                    best = (sc, C)
            r.Rcorr = best[1]
            p, R = r.pose()
            log("orientation correction applied; new z-axis", np.round(R[:, 2], 3))
        self.p0, self.R0 = p.copy(), R.copy()
        g = r.state["grip"]
        self.grip_open = g.copy()
        self.grip_like_fingers = bool(np.all(np.isfinite(g)) and np.all(g >= -0.001) and np.all(g <= 0.06)
                                      and np.sum(g) > 0.02)
        log("gripper reading at start %s finger-like=%s" % (np.round(g, 4), self.grip_like_fingers))

    def _list_frames(self):
        try:
            base = "/workspace/runtime/autonomous_controller/runs"
            if os.path.isdir(base):
                for d in sorted(os.listdir(base))[-3:]:
                    fd = os.path.join(base, d)
                    items = []
                    for root, dirs, files in os.walk(fd):
                        items.append((root[len(fd):], len(files), sorted(files)[:5]))
                        if len(items) > 8:
                            break
                    log("runs dir", d, items)
        except Exception as ex:
            log("list frames error", repr(ex))

    def idle_end(self):
        try:
            self.r.hold(2)
        except EpisodeOver:
            raise
        except Exception:
            pass

    # ================================================================== calibrate
    def calibrate(self):
        r = self.r
        if r.remaining is not None and r.remaining < 250:
            log("skip calibration (few steps)")
            return "skipped"
        p0, R0 = r.pose()
        M = np.zeros((3, 3))
        for ax, (amt, n) in zip(range(3), ((0.3, 2), (0.3, 2), (0.4, 2))):
            # z first moves up which is safest: order z, x, y
            pass
        order = [2, 0, 1]
        for ax in order:
            pa, _ = r.pose()
            row = [0.0] * 7
            row[ax] = 0.3
            row[6] = r.grip_cmd
            r.step([row] * 2)
            r.hold(1)
            pb, _ = r.pose()
            M[:, ax] = (pb - pa) / 0.6  # metres per unit action
            back = [0.0] * 7
            back[ax] = -0.3
            back[6] = r.grip_cmd
            if ax != 2:
                r.step([back] * 2)
        log("calib M (m/unit):\n%s" % np.round(M, 4))
        D = np.zeros((3, 3))
        okdiag = True
        for i in range(3):
            n = np.linalg.norm(M[:, i])
            if n < 0.004:
                okdiag = False
                continue
            D[:, i] = M[:, i] / n
            if D[i, i] < 0.85:
                okdiag = False
        if okdiag:
            log("translation axes OK (world frame)")
        else:
            # sign flips only, when dominant axis matches
            for i in range(3):
                n = np.linalg.norm(M[:, i])
                if n >= 0.004 and abs(D[i, i]) > 0.85 and D[i, i] < 0:
                    r.tsign[i] = -1.0
            log("translation calib not identity; tsign=", r.tsign)
        # rotation test
        pa, Ra = r.pose()
        row = [0, 0, 0, 0, 0, 0.3, r.grip_cmd]
        r.step([row])
        r.hold(1)
        pb, Rb = r.pose()
        w_world = mat_to_rotvec(Rb @ Ra.T)
        w_body = mat_to_rotvec(Ra.T @ Rb)
        log("rot test: w_world=%s w_body=%s" % (np.round(w_world, 3), np.round(w_body, 3)))
        if np.linalg.norm(w_world) > 0.03:
            if w_world[2] > 0.6 * np.linalg.norm(w_world):
                r.rot_mode = "world"
            elif w_body[2] > 0.6 * np.linalg.norm(w_body):
                r.rot_mode = "body"
        log("rot_mode", r.rot_mode)
        res = r.move_to(p0 + np.array([0, 0, 0.03]), Ra, max_steps=40, label="calib_return")
        return {"M": M.tolist(), "rot": r.rot_mode, "ret": res["ok"]}

    def retract_for_view(self):
        r = self.r
        p, R = r.pose()
        tgt = np.array([p[0] - 0.22, p[1], max(p[2], self.table + 0.42)])
        r.move_to(tgt, topdown_R(yaw_of_R(R)), max_steps=60, label="retract")

    # ================================================================== scan
    def scan(self):
        r = self.r
        obs = r.observe()
        self.rgb_front = obs["rgb"].get("front")
        # probe latency with one batch, then pick the grid density
        probe = pc.grid_pixels(0, 255, 0, 255, 48)[:32]
        pc.sample(r, "front", probe, obs)
        lat = float(np.median(r.pix_times)) if r.pix_times else 0.2
        global COARSE_STEP
        COARSE_STEP = 3 if lat < 1.0 else (4 if lat < 2.5 else 6)
        log("pix2pos latency %.3fs -> coarse step %d" % (lat, COARSE_STEP))
        pix = pc.grid_pixels(0, 255, 0, 255, COARSE_STEP)
        uv, P = pc.sample(r, "front", pix, obs)
        log("front coarse: %d/%d valid" % (len(P), len(pix)))
        self.scan_uv, self.scan_P = uv, P
        if len(P) < 100:
            return None
        Pm, rms = dlt_fit(P, uv)
        if Pm is not None:
            self.P_front, self.dlt_rms = Pm, rms
            C = _camera_center(Pm)
            log("front DLT rms=%.2fpx camera centre=%s" % (rms, np.round(C, 3)))
        p, _ = r.pose()
        self.table = pc.table_height(P, p[:2])
        log("table z=%.4f" % self.table)
        box, peg, feats = pc.detect_objects(P, self.table, p[:2], uv, COARSE_STEP)
        for f in feats[:8]:
            log("cluster n=%d h=%.3f top_len=%.3f top_wid=%.3f touch=%s c=%s" % (
                f["n"], f["height"], f["top_len"], f["top_wid"], f["touch"], np.round(f["center"], 3)))
        if box is None or peg is None:
            log("detect failed box=%s peg=%s" % (box is not None, peg is not None))
            return None
        self.check_tcp_frame(obs, uv, P, feats)
        # dense peg
        self.peg = self._dense_peg(obs, uv[peg["idx"]], P[peg["idx"]])
        self.box_scan = self._dense_box(obs, uv[box["idx"]], P[box["idx"]])
        return {"peg": _short(self.peg), "box": _short(self.box)}

    def _near_tcp_dist(self, obs, p):
        """Smallest distance from p to front-camera points sampled around p's projection (None if unknown)."""
        if self.P_front is None or self.dlt_rms is None or self.dlt_rms > 3.0:
            return None
        uvp = project(self.P_front, p[None])[0]
        if not np.all(np.isfinite(uvp)) or not (0 <= uvp[0] < 256 and 0 <= uvp[1] < 256):
            return float("inf")  # reported TCP projects outside the image: suspicious
        pix = pc.grid_pixels(uvp[0] - 14, uvp[0] + 14, uvp[1] - 14, uvp[1] + 14, 2)
        _, Pw = pc.sample(self.r, "front", pix, obs)
        if len(Pw) == 0:
            return float("inf")
        return float(np.linalg.norm(Pw - p[None], axis=1).min())

    def check_tcp_frame(self, obs, uv, P, feats):
        """Check that the reported TCP lies on the visible gripper (world frame); else estimate an offset."""
        try:
            r = self.r
            p, R = r.pose()
            d = self._near_tcp_dist(obs, p)
            log("tcp frame check: nearest visible point to reported TCP = %s m" % (None if d is None else round(d, 4)))
            if d is None or d < 0.12:
                return
            # candidate: lowest point of a floating cluster (the hand/fingers)
            best = None
            for f in feats:
                if f["touch"] or f["n"] < 8:
                    continue
                Q = P[f["idx"]]
                zlo = Q[:, 2].min()
                tips = Q[Q[:, 2] < zlo + 0.02]
                yax = R[:, 1]
                ty = tips @ yax
                mid = tips.mean(0) + yax * ((ty.min() + ty.max()) / 2 - ty.mean())
                mid[2] = zlo + 0.005
                cand = mid - p
                base = np.array([-0.615, 0.0, 0.0])
                if np.linalg.norm(cand - base) < 0.05:
                    cand = base
                elif np.linalg.norm(cand + base) < 0.05:
                    cand = -base
                if best is None or f["n"] > best[0]:
                    best = (f["n"], cand)
            if best is None:
                log("tcp frame check: no floating cluster; keep reported frame")
                return
            off = best[1]
            # prefer the canonical robot-base offsets (pose reported in the base frame) when they also fit
            base = np.array([-0.615, 0.0, 0.0])
            for cand in (base, -base, off):
                if np.linalg.norm(cand - off) > 0.10:
                    continue
                d2 = self._near_tcp_dist(obs, p + cand)
                log("tcp frame candidate offset %s -> nearest %s" % (np.round(cand, 3), d2))
                if d2 is not None and np.isfinite(d2) and d2 < 0.05 and np.linalg.norm(cand) > 0.15:
                    r.pos_off = cand.copy()
                    log("APPLIED position offset", np.round(cand, 3))
                    break
        except EpisodeOver:
            raise
        except Exception:
            log("tcp frame check error", traceback.format_exc())

    def _dense(self, obs, uv_c, P_c, max_px=2600, pad=6, camera="front"):
        u0, u1, v0, v1 = pc.bbox_uv(uv_c, pad=pad)
        area = (u1 - u0 + 1) * (v1 - v0 + 1)
        step = 1 if area <= max_px else (2 if area <= 4 * max_px else 3)
        pix = pc.grid_pixels(u0, u1, v0, v1, step)
        pix_all, pts_all = pc.sample_all(self.r, camera, pix, obs)
        return step, pix_all, pts_all

    def _near(self, P, ref, rad):
        if len(P) == 0:
            return np.zeros(0, bool)
        d = np.sqrt(((P[:, None, :2] - ref[None, :, :2]) ** 2).sum(-1)).min(1)
        return d < rad

    def _dense_peg(self, obs, uv_c, P_c):
        step, pix, pts = self._dense(obs, uv_c, P_c)
        ok = [i for i, q in enumerate(pts) if q is not None]
        P = np.array([pts[i] for i in ok]).reshape(-1, 3)
        uv = np.array([pix[i] for i in ok], float).reshape(-1, 2)
        m = (P[:, 2] > self.table + 0.006) & (P[:, 2] < self.table + 0.08) & self._near(P, P_c, 0.02)
        P, uv = P[m], uv[m]
        log("peg dense: %d pts (step %d)" % (len(P), step))
        if len(P) < 15:
            P, uv = P_c, uv_c
        rgb = self.rgb_front
        if rgb is not None:
            rgb = self._color_orientation_check(rgb, uv)
        peg = pc.peg_model(P, uv, self.table, rgb, self.instruction)
        peg["uv"] = uv
        peg["P3"] = P
        if self.demo is not None and self.demo.get("end") == "tail":
            peg["head_dir"] = -np.asarray(peg["head_dir"])
            peg["why"] += " [video: other end]"
        L, rr = peg["L"], peg["r"]
        log("PEG centre=%s axis=%s head=%s L=%.4f r=%.4f (%s) n_top=%d" % (
            np.round(peg["center"], 4), np.round(peg["axis"], 3), np.round(peg["head_dir"], 3), L, rr,
            peg["why"], peg["n_top"]))
        return peg

    def _color_orientation_check(self, rgb, uv):
        """Verify that rgb[v,u] indexing matches pixel_to_position (u=column)."""
        try:
            table_col = np.median(rgb.reshape(-1, 3), axis=0)
            u = np.clip(uv[:, 0].astype(int), 0, 255)
            v = np.clip(uv[:, 1].astype(int), 0, 255)
            a = np.linalg.norm(rgb[v, u].astype(float) - table_col, axis=1).mean()
            b = np.linalg.norm(rgb[u, v].astype(float) - table_col, axis=1).mean()
            log("colour index check: [v,u]=%.1f [u,v]=%.1f" % (a, b))
            if b > a * 1.3:
                return np.ascontiguousarray(np.transpose(rgb, (1, 0, 2)))
        except Exception:
            pass
        return rgb

    def _dense_box(self, obs, uv_c, P_c):
        step, pix, pts = self._dense(obs, uv_c, P_c, max_px=3000, pad=16)
        ok = [i for i, q in enumerate(pts) if q is not None]
        P = np.array([pts[i] for i in ok]).reshape(-1, 3)
        zmax_c = P_c[:, 2].max()
        m = (P[:, 2] > self.table + 0.006) & (P[:, 2] < zmax_c + 0.01) & self._near(P, P_c, 0.06)
        # exclude the peg
        if self.peg is not None:
            dpeg = np.linalg.norm(P[:, :2] - self.peg["center"][:2], axis=1)
            m &= ~((P[:, 2] < self.table + 2 * self.peg["r"] + 0.01) & (dpeg < self.peg["L"] + 0.03))
        PB = P[m] if m.sum() > 30 else P_c
        cam_xy = None
        if getattr(self, "P_front", None) is not None:
            try:
                cam_xy = _camera_center(self.P_front)[:2]
            except Exception:
                cam_xy = None
        self.box = pc.box_model(PB, self.table, self.peg["center"], cam_xy)
        b = self.box
        log("BOX centre=%s H=%.4f sizes=%s u1=%s n_top=%d fixed=%s" % (np.round(b["center"], 4), b["H"],
                                                             np.round(b["sizes"], 4), np.round(b["u1"], 3),
                                                             b["n_top"], b.get("fixed")))
        return {"step": step, "pix": pix, "pts": pts}

    def peg_suspicious(self):
        pg = self.peg
        if pg is None:
            return False
        why = []
        if not (0.08 <= pg["L"] <= 0.135):
            why.append("L=%.3f" % pg["L"])
        if not (0.012 <= pg["r"] <= 0.028):
            why.append("r=%.3f" % pg["r"])
        cd = pg.get("color_diff")
        if cd is None or cd < 40:
            why.append("color_diff=%s" % cd)
        if why:
            log("peg suspicious: %s" % ", ".join(why))
        return bool(why)

    def wrist_peg_scan(self):
        """Look straight down at the peg with the wrist camera and rebuild the peg model."""
        r = self.r
        if r.remaining is not None and r.remaining < 500:
            return None
        old = self.peg
        c = old["center"]
        p, R = r.pose()
        z_safe = self.table + self.box["H"] + CLEAR_Z
        if p[2] < z_safe - 0.01:
            r.move_to(np.array([p[0], p[1], z_safe]), R, max_steps=40, label="up_wpeg")
        yaw = yaw_of_R(R)
        tgt = np.array([c[0], c[1], self.table + 0.30])
        Rt = topdown_R(yaw)
        r.move_to(np.array([tgt[0], tgt[1], max(z_safe, tgt[2])]), Rt, max_steps=60, label="over_wpeg")
        r.move_to(tgt, Rt, max_steps=40, label="down_wpeg")
        r.step([[0, 0, 0, 0, 0, 0, r.grip_cmd]] * 3)
        obs = r.observe()
        rgb = obs["rgb"].get("wrist")
        pix = pc.grid_pixels(0, 255, 0, 255, 4)
        uv, P = pc.sample(r, "wrist", pix, obs)
        log("wrist peg view tcp=%s; coarse: %d/%d valid" % (np.round(r.pose()[0], 3), len(P), len(pix)))
        if len(P) < 30:
            return None
        d = np.linalg.norm(P[:, :2] - c[None, :2], axis=1)
        m = (P[:, 2] > self.table + 0.007) & (P[:, 2] < self.table + 0.08) & (d < 0.22)
        idx = np.nonzero(m)[0]
        if len(idx) < 8:
            log("wrist peg: too few low points %d" % len(idx))
            return None
        cl = pc.grid_clusters(uv, P, idx, 4, thr=0.02)
        cl = pc.merge_peg_fragments(P, cl, self.table, gap=0.03)
        log("wrist peg: %d low pts, %d clusters" % (len(idx), len(cl)))
        best, bsc = None, 1e9
        for cc in cl:
            f = pc.cluster_features(P, cc, self.table)
            if f["n"] < 8:
                continue
            dd = np.linalg.norm(f["center"][:2] - c[:2])
            sc = dd - 0.0005 * min(f["n"], 200)
            log("wrist peg cluster n=%d h=%.3f len=%.3f wid=%.3f d=%.3f" % (f["n"], f["height"], f["top_len"],
                                                                          f["top_wid"], dd))
            if 0.05 <= f["top_len"] <= 0.32 and f["top_wid"] <= 0.07 and sc < bsc:
                best, bsc = cc, sc
        if best is None:
            return None
        step, pix2, pts2 = self._dense(obs, uv[best], P[best], max_px=3000, pad=6, camera="wrist")
        ok = [i for i, q in enumerate(pts2) if q is not None]
        P2 = np.array([pts2[i] for i in ok]).reshape(-1, 3)
        uv2 = np.array([pix2[i] for i in ok], float).reshape(-1, 2)
        m2 = (P2[:, 2] > self.table + 0.006) & (P2[:, 2] < self.table + 0.08) & self._near(P2, P[best], 0.015)
        P2, uv2 = P2[m2], uv2[m2]
        log("wrist peg dense: %d pts (step %d)" % (len(P2), step))
        if len(P2) < 20:
            return None
        if rgb is not None:
            rgb = self._color_orientation_check(rgb, uv2)
        peg = pc.peg_model(P2, uv2, self.table, rgb, self.instruction)
        peg["uv"] = old.get("uv")
        peg["P3"] = old.get("P3")
        log("WRIST PEG centre=%s axis=%s head=%s L=%.4f r=%.4f (%s)" % (
            np.round(peg["center"], 4), np.round(peg["axis"], 3), np.round(peg["head_dir"], 3), peg["L"],
            peg["r"], peg["why"]))
        if not (0.05 <= peg["L"] <= 0.16) or np.linalg.norm(peg["center"][:2] - c[:2]) > 0.15:
            log("wrist peg rejected")
            return None
        # keep the old (front) radius if the new one is implausible
        if not (0.008 <= peg["r"] <= 0.035):
            peg["r"] = old["r"]
        self.peg = peg
        r.move_to(np.array([tgt[0], tgt[1], z_safe]), Rt, max_steps=40, label="up_after_wpeg")
        return True

    def rescan_peg(self):
        r = self.r
        p, R = r.pose()
        if p[2] < self.table + 0.15:
            r.move_to(np.array([p[0], p[1], self.table + 0.2]), R, max_steps=40, label="up_for_rescan")
        obs = r.observe()
        self.rgb_front = obs["rgb"].get("front", self.rgb_front)
        pix = pc.grid_pixels(0, 255, 0, 255, COARSE_STEP)
        uv, P = pc.sample(r, "front", pix, obs)
        box, peg, feats = pc.detect_objects(P, self.table, p[:2], uv, COARSE_STEP)
        if peg is None:
            return None
        self.peg = self._dense_peg(obs, uv[peg["idx"]], P[peg["idx"]])
        return True

    # ================================================================== hole
    def find_hole(self):
        box, peg = self.box, self.peg
        expect = peg["r"] + 0.003
        faces = box["faces"]
        front = []
        Cam = _camera_center(self.P_front) if self.P_front is not None else None
        for fi, face in enumerate(faces):
            fc, n, lat = pc.face_frame(box, face)
            vis = Cam is None or (Cam - fc) @ (-n) > 0
            if not vis:
                continue
            try:
                h = pc.hole_from_points(self.box_scan["pix"], self.box_scan["pts"], fc, n, lat, box["H"],
                                        self.table, self.box_scan["step"], expect_half=expect)
            except Exception:
                log("front hole err", traceback.format_exc())
                h = None
            if h:
                log("front hole on face %d: c=%s half=(%.4f,%.4f) n_comp=%d" % (
                    fi, np.round(h["center"], 4), h["half_w"], h["half_h"], h["n_comp"]))
                front.append((fi, h))
        # decide axis pair
        order = [0, 1]
        if front:
            fi = front[0][0]
            pair = fi % 2
            order = [pair, 1 - pair]
        result = None
        for k, fi in enumerate(order):
            face = faces[fi]  # peg-side face of this axis
            fc, n, lat = pc.face_frame(box, face)
            hw = None
            enough = self.r.remaining is None or self.r.remaining > 650
            if k == 0 or (not front and enough):
                try:
                    hw = self.inspect_face(fc, n, lat, expect)
                except EpisodeOver:
                    raise
                except Exception:
                    log("inspect error", traceback.format_exc())
            if hw is not None:
                result = {"center": hw["center"], "n": unit(hw["normal"]), "half_box": face["half"],
                          "src": "wrist", "face": fi, "half_w": hw["half_w"]}
                break
            fh = [h for (f2, h) in front if f2 % 2 == fi % 2]
            if fh:
                h = fh[0]
                # move centre to this face plane along the axis
                nn = unit(h["normal"])
                if nn @ n < 0:
                    nn = -nn
                c = h["center"] + nn * ((fc - h["center"]) @ nn)
                result = {"center": c, "n": nn, "half_box": face["half"], "src": "front", "face": fi,
                          "half_w": h["half_w"]}
                break
        self._leave_inspection()
        if result is not None:
            log("HOLE centre=%s n=%s src=%s face=%d half_w=%.4f" % (
                np.round(result["center"], 4), np.round(result["n"], 4), result["src"], result["face"],
                result["half_w"]))
            self.hole = result
        return result

    def apply_video(self):
        """Follow the demonstration: which peg end goes in, and from which side of the box."""
        if self.video is None or self.rgb_front0 is None:
            return None
        res = vid.analyse(self.video, self.rgb_front0, self.P_front, self.peg, self.box, self.hole, self.table)
        self.demo = res
        log("VIDEO decision: end=%s side=%s same_cam=%s why=%s" % (res.get("end"), res.get("side"),
                                                                   res.get("same_cam"), res.get("why")))
        if res.get("end") == "tail":
            self.peg["head_dir"] = -np.asarray(self.peg["head_dir"])
            log("peg: inserting the other end (video) -> head_dir=%s" % np.round(self.peg["head_dir"], 3))
        if res.get("side") == "far" and self.hole is not None:
            self.switch_far_side()
        return {"end": res.get("end"), "side": res.get("side")}

    def switch_far_side(self):
        h = self.hole
        fi = int(h.get("face", 0))
        fj = (fi + 2) % 4
        face = self.box["faces"][fj]
        fc, n, lat = pc.face_frame(self.box, face)
        # mirrored estimate through the box (the hole runs straight through)
        c_m = h["center"] + h["n"] * (2.0 * h["half_box"])
        new = {"center": c_m, "n": -h["n"], "half_box": h["half_box"], "src": "mirror", "face": fj,
               "half_w": h.get("half_w", 0)}
        hw = None
        if self.r.remaining is None or self.r.remaining > 600:
            try:
                hw = self.inspect_face(fc, n, lat, self.peg["r"] + 0.003)
            except EpisodeOver:
                raise
            except Exception:
                log("far inspect error", traceback.format_exc())
            self._leave_inspection()
        if hw is not None and np.linalg.norm(hw["center"] - c_m) < 0.05:
            nn = unit(hw["normal"])
            if nn @ new["n"] < 0:
                nn = -nn
            new.update({"center": hw["center"], "n": nn, "src": "wrist-far", "half_w": hw["half_w"]})
        log("FAR-SIDE HOLE centre=%s n=%s src=%s" % (np.round(new["center"], 4), np.round(new["n"], 4), new["src"]))
        self.hole = new
        return new

    def fallback_hole(self):
        face = self.box["faces"][0]
        fc, n, lat = pc.face_frame(self.box, face)
        log("FALLBACK hole at face centre", np.round(fc, 4))
        return {"center": fc, "n": n, "half_box": face["half"], "src": "fallback", "face": 0, "half_w": 0}

    def z_safe(self):
        return self.table + self.box["H"] + CLEAR_Z

    def inspect_face(self, fc, n, lat, expect):
        r = self.r
        p, R = r.pose()
        zs = self.z_safe()
        yaw = math.atan2(n[1], n[0])
        a = unit(np.cross(n, np.array([0, 0, 1.0])))
        beta = math.radians(INSPECT_TILT_DEG)
        R_insp = rot_axis(a, math.pi / 2 - beta) @ topdown_R(yaw)
        d = n * math.cos(beta) - np.array([0, 0, 1.0]) * math.sin(beta)
        target = fc - d * INSPECT_DIST
        target[2] = max(target[2], self.table + 2 * self.peg["r"] + 0.065)
        # go up, over, rotate, down
        r.move_to(np.array([p[0], p[1], max(p[2], zs)]), R, max_steps=40, label="insp_up")
        p, R = r.pose()
        r.move_to(np.array([target[0], target[1], zs]), topdown_R(_near_yaw(yaw, yaw_of_R(R))), max_steps=80,
                  label="insp_over")
        r.move_to(np.array([target[0], target[1], zs]), R_insp, max_steps=60, label="insp_rot", tol_r=0.03)
        res = r.move_to(target, R_insp, max_steps=60, label="insp_down", vmax=0.02, tol_r=0.03)
        r.hold(3)
        obs = r.observe()
        pt, Rt = r.pose()
        log("inspection pose p=%s z-axis=%s move_ok=%s" % (np.round(pt, 3), np.round(Rt[:, 2], 3), res["ok"]))
        pix = pc.grid_pixels(0, 255, 0, 255, 4)
        pix_all, pts = pc.sample_all(r, "wrist", pix, obs)
        nval = sum(q is not None for q in pts)
        log("wrist coarse: %d/%d valid" % (nval, len(pix)))
        h = pc.hole_from_points(pix_all, pts, fc, n, lat, self.box["H"], self.table, 4, expect_half=expect)
        if h is None:
            log("wrist: no hole (coarse)")
            return None
        log("wrist coarse hole c=%s half=(%.4f,%.4f) bbox=%s" % (np.round(h["center"], 4), h["half_w"],
                                                               h["half_h"], h.get("uv_bbox")))
        bb = h.get("uv_bbox")
        if bb is not None:
            u0, u1, v0, v1 = bb
            u0, u1, v0, v1 = u0 - 8, u1 + 8, v0 - 8, v1 + 8
            area = (u1 - u0 + 1) * (v1 - v0 + 1)
            step = 1 if area <= 3200 else 2
            pix2 = pc.grid_pixels(u0, u1, v0, v1, step)
            pix2, pts2 = pc.sample_all(r, "wrist", pix2, obs)
            h2 = pc.hole_from_points(pix2, pts2, fc, n, lat, self.box["H"], self.table, step, expect_half=expect)
            if h2 is not None and np.linalg.norm(h2["center"] - h["center"]) < 0.012:
                log("wrist fine hole c=%s half=(%.4f,%.4f) n=%s" % (np.round(h2["center"], 4), h2["half_w"],
                                                                  h2["half_h"], np.round(h2["normal"], 4)))
                return h2
            log("wrist fine failed/inconsistent:", None if h2 is None else np.round(h2["center"], 4))
        return h

    def _leave_inspection(self):
        r = self.r
        p, R = r.pose()
        zs = self.z_safe()
        if R[:, 2] @ np.array([0, 0, -1.0]) < 0.9 or p[2] < zs - 0.01:
            # back off along the view direction, then up, then rotate to top-down
            back = p - R[:, 2] * 0.05
            back[2] = p[2]
            r.move_to(back, R, max_steps=20, label="insp_back")
            r.move_to(np.array([back[0], back[1], zs]), R, max_steps=40, label="insp_up2")
            r.move_to(np.array([back[0], back[1], zs]), topdown_R(yaw_of_R(_level_x(R))), max_steps=60,
                      label="insp_unrot", tol_r=0.03)

    # ================================================================== grasp
    def do_grasp(self, attempt):
        r = self.r
        peg, hole = self.peg, self.hole
        L, rr = peg["L"], peg["r"]
        off = float(np.clip(GRASP_OFF_FRAC * L, 0.045, max(0.045, L - 0.015)))
        gxy = peg["center"][:2] - peg["head_dir"][:2] * off
        th = math.atan2(peg["head_dir"][1], peg["head_dir"][0])
        n = hole["n"]
        p, R = r.pose()
        ycur = yaw_of_R(_level_x(R))
        best = None
        for psi_g, sgn in ((th, 1.0), (wrap(th + math.pi), -1.0)):
            nn = sgn * n
            psi_i = math.atan2(nn[1], nn[0])
            d1 = wrap(psi_g - ycur)
            d2 = wrap(psi_i - psi_g)
            cost = max(abs(d1), abs(d1 + d2)) + 0.3 * (abs(d1) + abs(d2))
            if best is None or cost < best[0]:
                best = (cost, psi_g, sgn, psi_i)
        _, psi_g, sgn, psi_i = best
        rotate = (attempt == 2 and not self.empty_close) or (attempt == 1 and self.empty_close)
        if rotate:
            psi_g = wrap(psi_g + math.pi / 2)
            log("attempt 2: rotating grasp yaw by 90 deg (finger-axis convention fallback)")
        log("grasp: off=%.3f gxy=%s yaw_g=%.2f sgn=%d yaw_ins=%.2f" % (off, np.round(gxy, 4), psi_g, sgn, psi_i))
        Rg = topdown_R(psi_g)
        zs = self.z_safe()
        # open, rise, go over
        r.gripper(-1.0, 6)
        if p[2] < zs - 0.02:
            r.move_to(np.array([p[0], p[1], zs]), R, max_steps=40, label="g_up")
        r.move_to(np.array([gxy[0], gxy[1], zs]), Rg, max_steps=80, label="g_over", tol_r=0.03)
        z_above = self.table + 2 * rr + 0.06
        r.move_to(np.array([gxy[0], gxy[1], z_above]), Rg, max_steps=60, label="g_above", tol_p=0.002, tol_r=0.015)
        z_g = self.table + rr + 0.002
        res = r.move_to(np.array([gxy[0], gxy[1], z_g]), Rg, max_steps=50, label="g_down", vmax=0.008,
                        tol_p=0.002, tol_r=0.015, stall_check=True)
        p, R = r.pose()
        if res["stalled"]:
            dz = p[2] - z_g
            log("descent stalled %.4f above grasp height" % dz)
            if p[2] > self.table + 2 * rr + 0.02:
                # reported point is above the true TCP (e.g. hand frame); fingertips touch table
                d = p[2] - (self.table + 0.006)
                r.tcp_d += d
                log("adjust tcp_d by %.4f -> %.4f" % (d, r.tcp_d))
                r.move_to(np.array([gxy[0], gxy[1], z_g]), Rg, max_steps=30, label="g_down2", vmax=0.008)
            elif dz > 0.008:
                log("fingers on peg? lift and retry")
                r.move_to(np.array([p[0], p[1], z_above]), Rg, max_steps=30, label="g_abort")
                return False
        p_grasp, R_grasp = r.pose()
        r.gripper(1.0, 14)
        g = r.state["grip"]
        log("closed: grip=%s (open was %s)" % (np.round(g, 4), np.round(self.grip_open, 4)))
        if self.grip_like_fingers and np.all(np.isfinite(g)) and np.sum(np.abs(g)) < 0.003:
            log("gripper closed on nothing")
            self.empty_close = attempt == 0 or self.empty_close
            r.gripper(-1.0, 6)
            r.move_to(np.array([p[0], p[1], z_above]), Rg, max_steps=30, label="g_empty_up")
            return False
        # lift
        r.move_to(np.array([p_grasp[0], p_grasp[1], self.table + 0.13]), R_grasp, max_steps=40, label="g_lift",
                  vmax=0.015)
        r.hold(2)
        g2 = r.state["grip"]
        lifted = self._verify_lift()
        log("after lift grip=%s lifted=%s" % (np.round(g2, 4), lifted))
        if lifted is False or (self.grip_like_fingers and np.all(np.isfinite(g2)) and np.sum(np.abs(g2)) < 0.003):
            r.gripper(-1.0, 6)
            return False
        # grasp model in TCP frame
        head_tip_w = peg["center"] + np.r_[peg["head_dir"][:2], 0.0] * L
        tip_t = R_grasp.T @ (head_tip_w - p_grasp)
        e_t = R_grasp.T @ np.r_[peg["head_dir"][:2], 0.0]
        self.grasp = {"sgn": sgn, "tip_t": tip_t, "e_t": unit(e_t), "psi_i": psi_i, "off": off,
                      "a_head": float(np.linalg.norm(tip_t[:2]) if True else L + off)}
        log("grasp model tip_t=%s e_t=%s" % (np.round(tip_t, 4), np.round(e_t, 3)))
        return True

    def _verify_lift(self):
        """Peg top pixels (from the table scan) should no longer show the peg at rest height."""
        try:
            r = self.r
            obs = r.observe()
            uv = self.peg["uv"]
            if len(uv) == 0:
                return None
            sel = uv[np.linspace(0, len(uv) - 1, min(64, len(uv))).astype(int)]
            pts = r.pix2pos("front", [tuple(x) for x in sel], step_id=obs.get("step_id"))
            ztop = self.table + 2 * self.peg["r"]
            still = 0
            tot = 0
            for q in pts:
                if q is None:
                    continue
                tot += 1
                if abs(q[2] - ztop) < 0.006 and np.linalg.norm(q[:2] - self.peg["center"][:2]) < self.peg["L"] + 0.02:
                    still += 1
            log("lift check: %d/%d still at rest height" % (still, tot))
            if tot < 8:
                return None
            return still < 0.5 * tot
        except EpisodeOver:
            raise
        except Exception:
            log("verify_lift err", traceback.format_exc())
            return None

    # ================================================================== in-hand estimate
    def estimate_in_hand(self, stage="lift"):
        r = self.r
        if self.P_front is None or self.dlt_rms is None or self.dlt_rms > 3.0 or self.grasp is None:
            return None
        obs = r.observe()
        p, R = r.pose()
        g = self.grasp
        tip_t = g["tip_t"]
        e_t = g["e_t"]
        tip_w = p + R @ tip_t
        tail_w = p - R @ e_t * (2 * self.peg["L"] - np.linalg.norm(tip_t[:2]))
        pts3 = [tip_w, tail_w, p, tip_w + [0, 0, 0.03], tail_w - [0, 0, 0.03]]
        uvp = project(self.P_front, np.array(pts3))
        if not np.all(np.isfinite(uvp)):
            return None
        u0, v0 = uvp.min(0) - 6
        u1, v1 = uvp.max(0) + 6
        if u1 < 0 or v1 < 0 or u0 > 255 or v0 > 255:
            log("in-hand: peg out of front view")
            return None
        area = (min(u1, 255) - max(u0, 0)) * (min(v1, 255) - max(v0, 0))
        step = 1 if area < 2500 else (2 if area < 10000 else 3)
        pix = pc.grid_pixels(u0, u1, v0, v1, step)
        uv, P = pc.sample(r, "front", pix, obs)
        xdir = unit(R @ e_t)  # head direction (world)
        xdir_h = unit(np.r_[xdir[:2], 0])
        ydir = np.cross(np.array([0, 0, 1.0]), xdir_h)
        a_head = float(tip_t @ e_t)
        est = pc.peg_in_hand(P, p, xdir_h, ydir, 1.0, self.peg["r"], a_head)
        if est is None:
            log("in-hand: no estimate (%d pts)" % len(P))
            return None
        tip_w_rel = R @ tip_t
        cur_slope = tip_w_rel[2] / max(1e-6, np.linalg.norm(tip_w_rel[:2]))
        log("in-hand[%s]: n=%d bins=%d slope=%.4f mad=%.4f dz_axis=%.4f tip=%.4f (model a_head=%.4f slope=%.4f)" % (
            stage, est["n"], est["n_bins"], est["pitch_slope"], est["mad"], est["dz_axis"], est["tip"], a_head,
            cur_slope))
        slope = est["pitch_slope"]
        # accept only a confident, clearly non-zero tilt; the peg pivots about the finger axis through the TCP,
        # so keep the model's axis height at the TCP and change only the direction.
        if est["n_bins"] >= 5 and est["mad"] < 0.0015 and 0.012 < abs(slope - cur_slope) < 0.2:
            L_tip = float(np.linalg.norm(tip_t))
            dz0 = g.get("dz0", tip_w_rel[2] - cur_slope * L_tip)
            g["dz0"] = dz0
            dir_w = unit(xdir_h + slope * np.array([0, 0, 1.0]))
            tip_new = p + np.array([0, 0, dz0]) + dir_w * L_tip
            g["tip_t"] = R.T @ (tip_new - p)
            g["e_t"] = unit(R.T @ dir_w)
            log("in-hand pitch update: tip_t=%s e_t=%s" % (np.round(g["tip_t"], 4), np.round(g["e_t"], 4)))
        return est

    # ================================================================== carry / insert
    def insertion_R(self):
        """Rotation that maps the peg head direction e_t onto the hole axis n, gripper near top-down."""
        g, n = self.grasp, self.hole["n"]
        e_t = g["e_t"]
        n_h = unit(np.r_[n[:2], 0])
        a = unit(np.cross(n_h, np.array([0, 0, 1.0])))
        psi = g["psi_i"]
        th = 0.0
        for _ in range(8):
            R = rot_axis(a, th) @ topdown_R(psi)
            e = R @ e_t
            elev = math.asin(max(-1, min(1, e[2])))
            yerr = wrap(math.atan2(e[1], e[0]) - math.atan2(n_h[1], n_h[0]))
            psi -= yerr
            th -= elev
        R = rot_axis(a, th) @ topdown_R(psi)
        return R

    def tcp_for_head(self, head, R):
        return head - R @ self.grasp["tip_t"]

    def carry_to_preinsert(self):
        r = self.r
        h = self.hole
        n = h["n"]
        Rin = self.insertion_R()
        self.R_ins = Rin
        zs = self.z_safe() + 0.02
        p, R = r.pose()
        head = p + R @ self.grasp["tip_t"]
        s_now = (head - h["center"]) @ n
        if s_now > -0.03 and np.linalg.norm((head - h["center"]) - n * s_now) < 0.08:
            # head may be in or at the hole: back straight out along the axis first
            r.move_to(p - n * (s_now + 0.04), R, max_steps=40, label="c_backout", vmax=0.006, tol_p=0.003)
            p, R = r.pose()
        r.move_to(np.array([p[0], p[1], zs]), R, max_steps=50, label="c_up", vmax=0.02)
        p, R = r.pose()
        r.move_to(np.array([p[0], p[1], zs]), Rin, max_steps=60, label="c_rot", tol_r=0.02)
        head_pre = h["center"] - n * PRE_INSERT_GAP
        tcp_pre = self.tcp_for_head(head_pre, Rin)
        r.move_to(np.array([tcp_pre[0], tcp_pre[1], zs]), Rin, max_steps=80, label="c_over", tol_r=0.02)
        r.move_to(tcp_pre + np.array([0, 0, 0.03]), Rin, max_steps=60, label="c_down", vmax=0.02, tol_r=0.015)
        res = r.move_to(tcp_pre, Rin, max_steps=40, label="c_pre", vmax=0.01, tol_p=0.0015, tol_r=0.01)
        p, R = r.pose()
        head = p + R @ self.grasp["tip_t"]
        log("pre-insert: head=%s target=%s err=%.4f" % (np.round(head, 4), np.round(head_pre, 4),
                                                       np.linalg.norm(head - head_pre)))
        return res["ok"]

    def insert(self, attempt):
        r = self.r
        h, g = self.hole, self.grasp
        n = h["n"]
        z = np.array([0, 0, 1.0])
        lat = unit(np.cross(z, n))
        c = h["center"]
        a_head = float(np.linalg.norm(g["tip_t"]))
        s_target = min(h["half_box"] + 0.015, a_head - HAND_CLEAR)
        s_target = max(s_target, 0.03)
        log("insert: s_target=%.4f half_box=%.4f a_head=%.4f" % (s_target, h["half_box"], a_head))
        offsets = [(0.0, 0.0)]
        for rad in (0.0015, 0.003, 0.0045, 0.006):
            for k in range(8):
                ang = k * math.pi / 4
                offsets.append((rad * math.cos(ang), rad * math.sin(ang)))
        if attempt == 1:
            offsets = offsets[:1] + offsets[9:] + offsets[1:9]
        oi = 0
        hist = []
        max_s = -1.0
        jam = 0
        steps0 = r.steps
        step_cap = 600 if r.remaining is None else max(60, r.remaining - 30)
        while r.steps - steps0 < step_cap:
            p, R = r.pose()
            head = p + R @ g["tip_t"]
            s = (head - c) @ n
            el = (head - c) @ lat
            ez = (head - c) @ z
            max_s = max(max_s, s)
            if s >= s_target - 0.003:
                log("insert reached s=%.4f" % s)
                return True
            ol, oz = offsets[oi]
            # desired head: advance along n, servo laterally to offset line
            ds = min(INSERT_STEP, s_target - s + 0.002)
            dl = np.clip(ol - el, -0.003, 0.003)
            dz = np.clip(oz - ez, -0.003, 0.003)
            if s < -0.004 and (abs(ol - el) > 0.0015 or abs(oz - ez) > 0.0015):
                ds = 0.0  # align before touching
            dp = n * ds + lat * dl + z * dz
            er = mat_to_rotvec(self.R_ins @ R.T)
            er = np.clip(er, -0.05, 0.05)
            r.step([r.make_row(dp, er)])
            hist.append(s)
            if len(hist) % 10 == 0:
                log("ins s=%.4f el=%.4f ez=%.4f off=(%.4f,%.4f) oi=%d" % (s, el, ez, ol, oz, oi))
            if len(hist) >= 4 and ds > 0:
                prog = hist[-1] - hist[-4]
                if prog < 0.0015:
                    # stalled
                    hist = []
                    if s < 0.008:
                        oi += 1
                        log("face contact at s=%.4f el=%.4f ez=%.4f -> offset #%d" % (s, el, ez, oi))
                        if oi >= len(offsets):
                            log("offsets exhausted")
                            return False
                        self._back_off(c, n, lat, z, -0.008, offsets[oi])
                    else:
                        jam += 1
                        log("jam at s=%.4f (jam %d)" % (s, jam))
                        if jam > 8:
                            return False
                        # back off a little and wiggle orientation
                        wig = [(0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)][jam % 4]
                        Rw = rot_axis(z, wig[0]) @ rot_axis(lat, wig[1]) @ self.R_ins
                        p, R = r.pose()
                        r.step([r.make_row(-n * 0.003, mat_to_rotvec(Rw @ R.T))] * 2)
        return False

    def _back_off(self, c, n, lat, z, s_back, off):
        r = self.r
        p, R = r.pose()
        head = p + R @ self.grasp["tip_t"]
        tgt_head = c + n * s_back + lat * off[0] + z * off[1]
        # first retreat along n only
        s = (head - c) @ n
        if s > s_back:
            mid = head + n * (s_back - s)
            r.move_to(self.tcp_for_head(mid, self.R_ins), self.R_ins, max_steps=10, label="bo1", vmax=0.006,
                      tol_p=0.0015, tol_r=0.02)
        r.move_to(self.tcp_for_head(tgt_head, self.R_ins), self.R_ins, max_steps=12, label="bo2", vmax=0.004,
                  tol_p=0.0008, tol_r=0.01)

    def finish(self, inserted):
        r = self.r
        r.hold(3)
        if r.complete:
            return "complete"
        if inserted:
            # push a little deeper if allowed, then release and retract
            h, g = self.hole, self.grasp
            a_head = float(np.linalg.norm(g["tip_t"]))
            p, R = r.pose()
            head = p + R @ g["tip_t"]
            s = (head - h["center"]) @ h["n"]
            s_max = a_head - HAND_CLEAR + 0.01
            if s < s_max - 0.005:
                tgt = head + h["n"] * (s_max - s)
                r.move_to(self.tcp_for_head(tgt, self.R_ins), self.R_ins, max_steps=15, label="deeper",
                          vmax=0.003, tol_p=0.002)
                r.hold(3)
            if r.complete:
                return "complete"
            r.gripper(-1.0, 8)
            p, R = r.pose()
            r.move_to(p + np.array([0, 0, 0.08]), R, max_steps=25, label="retreat", vmax=0.01)
            r.hold(10)
            return "released"
        r.hold(5)
        return "not inserted"


def _camera_center(P):
    try:
        _, _, vt = np.linalg.svd(P)
        C = vt[-1]
        return C[:3] / C[3]
    except Exception:
        return None


def _near_yaw(target, cur):
    """Return target yaw or target+pi, whichever is nearer to cur (gripper symmetric)."""
    a, b = target, wrap(target + math.pi)
    return a if abs(wrap(a - cur)) <= abs(wrap(b - cur)) else b


def _level_x(R):
    """Return a matrix whose x column is the horizontal projection of R's x (or z if x is vertical)."""
    x = R[:, 0].copy()
    x[2] = 0
    if np.linalg.norm(x) < 0.3:
        x = R[:, 2].copy()
        x[2] = 0
    x = unit(x)
    return np.stack([x, np.cross([0, 0, -1.0], x), [0, 0, -1.0]], axis=1)


def _short(o):
    s = repr(o)
    return s if len(s) < 300 else s[:300] + "..."
