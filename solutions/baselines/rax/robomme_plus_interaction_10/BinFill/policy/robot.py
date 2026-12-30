"""Robot wrapper: observation, state, closed-loop delta motion through robomme_step."""
import json
import math
import time

import numpy as np

import mcp_io as io
import perception as P

POS_SCALE = 0.05
ROT_SCALE = 0.5


class EpisodeEnded(Exception):
    pass


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def Rz(y):
    c, s = math.cos(y), math.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


R_DOWN = np.diag([1.0, -1.0, -1.0])  # Rx(pi): gripper pointing down, yaw 0


class Robot:
    def __init__(self, ctx, deadline):
        self.ctx = ctx
        self.deadline = deadline
        self.reader = io.StateReader()
        self.g_open, self.g_close = -1.0, 1.0   # per tool documentation
        self.grip = self.g_open
        self.steps = 0
        self.ended = False
        self.success = None
        self.max_steps = None
        self.remaining = None
        self.est_pos = io.HOME_XYZ.copy()
        self.est_yaw = 0.0
        self.last_meta = {}
        self.last_front = None
        self.front_flip = None
        self.front_index = None
        self.step_id = None
        self.instruction = None
        self.last_state = dict(pos=None, R=None, yaw=None, finger=None)
        self.obs_count = 0
        self.step_has_state = None
        self.rot_untrusted = False
        self.rot_sign = 1.0
        self.gain = 0.4
        self.frame_hook = None

    # ------------------------------------------------------------ tool calls
    def call(self, tool, **kw):
        if time.time() > self.deadline:
            raise EpisodeEnded("wall deadline")
        return self.ctx.call(tool, **kw)

    def status(self):
        try:
            rep = self.call("plus_status")
            meta, _, texts = io.split_reply(rep)
            if self.obs_count == 0:
                io.dump_json("status_first.json", {"meta": meta, "texts": texts})
            self._read_flags(meta)
            return meta
        except EpisodeEnded:
            raise
        except Exception as exc:
            io.log("status failed", exc)
            return {}

    def _read_flags(self, meta):
        if not meta:
            return
        try:
            e = io.find_bool(meta, {"episode_ended", "ended", "done", "terminated", "episode_done"})
            if e:
                self.ended = True
            s = io.find_bool(meta, {"task_complete", "success", "task_success"})
            if s is not None:
                self.success = s
                if s:
                    self.ended = True
            lim = io.find_key(meta, {"episode_limits", "limits"})
            if isinstance(lim, dict):
                for k, v in lim.items():
                    kl = k.lower()
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        if "remain" in kl and "step" in kl:
                            self.remaining = int(v)
                        elif ("max" in kl or "limit" in kl) and "step" in kl:
                            self.max_steps = int(v)
            if self.instruction is None:
                ins = io.find_instruction(meta)
                if ins:
                    self.instruction = ins
        except Exception as exc:
            io.log("read_flags failed", exc)

    def _ingest(self, meta, images, texts, source):
        """Update state / images from a reply. Returns True if state found."""
        self.last_meta = meta
        self._read_flags(meta)
        sid = io.find_step_id(meta)
        if sid is not None:
            self.step_id = sid
        if self.instruction is None:
            ins = io.find_instruction(meta, texts)
            if ins:
                self.instruction = ins
        # images
        front = None
        att = meta.get("attachments") if isinstance(meta, dict) else None
        if images and isinstance(att, list):
            try:
                n_text = 0
                # content_index counts every content block; images[] holds the image blocks in order
                idx = {}
                for a in att:
                    if isinstance(a, dict) and a.get("camera") == "front":
                        idx[a.get("kind")] = int(a.get("content_index")) - 1
                if "rgb" in idx and 0 <= idx["rgb"] < len(images):
                    front = io.decode_image(images[idx["rgb"]])
                    if front is not None and (front.ndim != 3 or front.shape[:2] != (256, 256)):
                        front = None
                if front is not None and "depth" in idx and 0 <= idx["depth"] < len(images):
                    dep = io.decode_image(images[idx["depth"]])
                    if dep is not None and dep.ndim == 2:
                        P.set_world(P.depth_to_world(dep))
                        self.last_depth = dep
                    else:
                        P.set_world(None)
                elif front is not None:
                    P.set_world(None)
                if front is not None:
                    self.front_flip = "id"
                    images = []
            except Exception as exc:
                io.log("attachment parse failed", exc)
                front = None
        if images:
            best = (1e9, None, None, None)
            decoded = []
            for i, b in enumerate(images):
                img = io.decode_image(b)
                decoded.append(img)
                if img is None or img.ndim != 3:
                    continue
                d, flip = io.front_score(img)
                if d < best[0]:
                    best = (d, i, flip, img)
            if best[1] is not None and best[0] < 12.0:
                front = io.apply_flip(best[3], best[2])
                if self.front_index != best[1] or self.front_flip != best[2]:
                    io.log("front image = block", best[1], "flip", best[2], "score %.2f" % best[0])
                self.front_index, self.front_flip = best[1], best[2]
            elif decoded:
                # fallback: first RGB image
                for i, img in enumerate(decoded):
                    if img is not None and img.ndim == 3 and img.shape[2] == 3:
                        front = img
                        if self.obs_count < 3:
                            io.log("WARNING: front not matched (best %.1f); using block %d" % (best[0], i))
                        break
        if front is not None:
            self.last_front = front
            if self.frame_hook is not None:
                try:
                    self.frame_hook(self.step_id, front)
                except Exception as exc:
                    io.log("frame hook failed", exc)
        st = self.reader.read(meta) if self.reader.ok else dict(pos=None, R=None, yaw=None, finger=None)
        if st["pos"] is not None:
            self.last_state = st
            return True
        return False

    def observe(self):
        rep = self.call("plus_observe")
        meta, images, texts = io.split_reply(rep)
        if self.obs_count == 0:
            io.dump_json("observe_first.json", {"meta": meta, "texts": texts,
                                                "image_blocks": [{k: (v if k != "data" else len(v)) for k, v in b.items()}
                                                                 for b in images]})
            if not self.reader.ok:
                self.reader.calibrate(meta)
        self.obs_count += 1
        self._ingest(meta, images, texts, "observe")
        return self.last_front

    # ------------------------------------------------------------ state
    def state(self, fresh=False):
        """Current (pos, yaw, R, finger). Uses measured state when available."""
        if fresh or self.last_state["pos"] is None:
            try:
                self.observe()
            except EpisodeEnded:
                raise
            except Exception as exc:
                io.log("observe failed", exc)
        st = dict(self.last_state)
        if self.rot_untrusted:
            st["R"] = None
            st["yaw"] = None
        if st["pos"] is None:
            st["pos"] = self.est_pos.copy()
        if st["yaw"] is None:
            st["yaw"] = self.est_yaw
        return st

    # ------------------------------------------------------------ stepping
    def step(self, rows):
        if self.ended:
            raise EpisodeEnded("ended")
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None:
            rows = rows[:max(1, self.remaining)]
        try:
            rep = self.call("plus_step", actions=rows)
        except EpisodeEnded:
            raise
        except Exception as exc:
            io.log("step failed:", str(exc)[:300])
            self.status()
            if self.ended:
                raise EpisodeEnded("ended after step error")
            raise
        self.steps += len(rows)
        for r in rows:
            self.est_pos = self.est_pos + np.array(r[:3]) * POS_SCALE
            self.est_yaw = wrap(self.est_yaw + self.rot_sign * r[5] * ROT_SCALE)
        meta, images, texts = io.split_reply(rep)
        if self.steps <= len(rows):
            io.dump_json("step_first.json", {"meta": meta, "texts": texts,
                                             "image_blocks": [{k: (v if k != "data" else len(v)) for k, v in b.items()}
                                                              for b in images]})
        self.last_state = dict(pos=None, R=None, yaw=None, finger=None)
        got = self._ingest(meta, images, texts, "step")
        if self.step_has_state is None:
            self.step_has_state = got
            io.log("step reply carries state:", got)
        if not got and self.reader.ok:
            try:
                self.observe()
            except EpisodeEnded:
                raise
            except Exception as exc:
                io.log("observe after step failed", exc)
        if self.last_state["pos"] is not None:
            # resync dead-reckoning estimate
            self.est_pos = self.last_state["pos"].copy()
            if self.last_state["yaw"] is not None and not self.rot_untrusted:
                self.est_yaw = self.last_state["yaw"]
        if self.remaining is not None:
            pass
        if self.ended:
            raise EpisodeEnded("episode ended (success=%s)" % self.success)
        return meta

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        rows = [[0, 0, 0, 0, 0, 0, self.grip]] * n
        self.step(rows)

    def set_grip(self, g, n=8):
        self.grip = g
        self.hold(n)

    # ------------------------------------------------------------ motion
    def _rot_cmd(self, st, yaw_des):
        """World-frame axis-angle error to the down-pointing pose at yaw_des."""
        R = st.get("R")
        Rd = Rz(yaw_des) @ R_DOWN
        if R is not None and not self.rot_untrusted:
            tilt = math.acos(max(-1.0, min(1.0, -R[2, 2])))
            if tilt > 0.35:
                io.log("WARNING: measured tilt %.2f rad; orientation reading untrusted" % tilt)
                self.rot_untrusted = True
        if R is not None and not self.rot_untrusted:
            try:
                return io.R_to_rotvec(Rd @ R.T)
            except Exception:
                pass
        cur = st["yaw"] if not self.rot_untrusted else self.est_yaw
        return np.array([0.0, 0.0, wrap(yaw_des - cur)])

    def move_to(self, target, yaw=None, speed=0.03, tol=0.004, yaw_tol=0.04, max_calls=40, chunk=10,
                stall_check=False):
        """Closed-loop Cartesian move. Returns final state dict."""
        target = np.asarray(target, float)
        target = np.array([np.clip(target[0], -0.45, 0.30), np.clip(target[1], -0.40, 0.40),
                           np.clip(target[2], -0.01, 0.60)])
        last_d = None
        stall = 0
        for it in range(max_calls):
            st = self.state()
            pos = st["pos"]
            err = target - pos
            d = float(np.linalg.norm(err))
            yaw_des = st["yaw"] if yaw is None else yaw
            rot = self._rot_cmd(st, yaw_des)
            rerr = float(np.linalg.norm(rot))
            if d < tol and (abs(rot[2]) < yaw_tol and float(np.linalg.norm(rot[:2])) < 0.12):
                return st
            if float(np.linalg.norm(rot[:2])) < 0.03:
                rot = np.array([0.0, 0.0, rot[2]])
                rerr = abs(rot[2])
            if stall_check and last_d is not None:
                if last_d - d < 0.001:
                    stall += 1
                    if stall >= 3:
                        st["stalled"] = True
                        return st
                else:
                    stall = 0
            last_d = d
            n = int(max(1, min(chunk, math.floor(d / speed))))
            nr = int(max(1, min(chunk, math.ceil(rerr / 0.25))))
            n = max(n, nr) if d >= tol else nr
            if d < speed * 1.5:
                n = max(1, nr) if nr > 1 else 1
            dp = err / n
            if np.linalg.norm(dp) > speed:
                dp = dp / np.linalg.norm(dp) * speed
            dr = rot / n
            if np.linalg.norm(dr) > 0.25:
                dr = dr / np.linalg.norm(dr) * 0.25
            # the arm realises only ~GAIN of each per-step delta: compensate far from the goal
            kp = 1.0 + (1.0 / self.gain - 1.0) * min(1.0, d / 0.03)
            kr = 1.0 + (1.0 / self.gain - 1.0) * min(1.0, rerr / 0.3)
            dp = dp * kp
            if np.linalg.norm(dp) > 0.05:
                dp = dp / np.linalg.norm(dp) * 0.05
            dr = dr * kr
            if np.linalg.norm(dr) > 0.5:
                dr = dr / np.linalg.norm(dr) * 0.5
            rs = self.rot_sign
            row = [dp[0] / POS_SCALE, dp[1] / POS_SCALE, dp[2] / POS_SCALE,
                   rs * dr[0] / ROT_SCALE, rs * dr[1] / ROT_SCALE, rs * dr[2] / ROT_SCALE, self.grip]
            self.step([row] * n)
        return self.state()

    def finger(self):
        st = self.state()
        return st.get("finger")


def _unflip_uv(u, v, flip):
    if flip == "flipud":
        return u, 256.0 - v
    if flip == "fliplr":
        return 256.0 - u, v
    if flip == "rot180":
        return 256.0 - u, 256.0 - v
    return u, v


def front_points(robot, uvs, radius=1):
    """World points for front-camera pixels via robomme_pixel_to_position; list of arrays/None."""
    out = [None] * len(uvs)
    if robot.step_id is None or not uvs:
        return out
    if getattr(robot, "_p2p_broken", 0) >= 3:
        return out
    sels = []
    for (u, v) in uvs:
        uu, vv = _unflip_uv(u, v, robot.front_flip)
        sels.append({"camera": "front", "u": float(uu), "v": float(vv)})
    try:
        rep = robot.call("plus_pixel_to_position", observation_step_id=int(robot.step_id),
                         selections=sels[:32], depth_window_radius=int(radius))
    except EpisodeEnded:
        raise
    except Exception as exc:
        robot._p2p_broken = getattr(robot, "_p2p_broken", 0) + 1
        io.log("pixel_to_position failed", str(exc)[:200])
        return out
    meta, _, texts = io.split_reply(rep)
    if not getattr(robot, "_p2p_logged", False):
        io.dump_json("p2p_first.json", {"meta": meta, "texts": texts, "sels": sels})
        robot._p2p_logged = True
    # find a list of per-selection results
    results = None
    for path, v in io.walk(meta):
        if isinstance(v, list) and len(v) == len(sels) and all(isinstance(x, (dict, list)) for x in v):
            results = v
            break
    if results is None:
        return out
    for i, res in enumerate(results):
        pt = None
        if isinstance(res, list) and io.is_num_list(res, 3):
            pt = res
        elif isinstance(res, dict):
            for key in ("position", "world", "world_position", "point", "xyz", "position_m", "world_point"):
                for path, v in io.walk(res):
                    if path and isinstance(path[-1], str) and path[-1].lower() == key and io.is_num_list(v, 3):
                        pt = v
                        break
                if pt is not None:
                    break
            if pt is None:
                for path, v in io.walk(res):
                    if io.is_num_list(v, 3) and not (path and isinstance(path[-1], str) and
                                                     any(s in path[-1].lower() for s in ("pixel", "uv", "cam"))):
                        pt = v
                        break
        if pt is not None:
            out[i] = np.array(pt, float)
    return out
