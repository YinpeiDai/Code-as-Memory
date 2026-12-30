"""Thin robot wrapper: observe, step, back-project, with logging and budget tracking."""
import json
import math
import os
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import mcpio

POS_SCALE = 0.05   # m per unit action (tool docs)
ROT_SCALE = 0.5    # rad per unit action (tool docs)
WALL_LIMIT_S = 3900.0  # stop acting before the 4500 s episode limit (startup included)

OUT_DIR = "/workspace/output"


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, t0=None):
        self.ctx = ctx
        self.t0 = t0 or time.time()
        self.step_count = 0
        self.last_meta = {}
        self.last_reply = None
        self.state = None
        self.images = {}
        self.step_id = None
        self.remaining = None
        self.ended = False
        self.complete = False
        self.instruction = ""
        self.p2p_calls = 0
        self.p2p_time = 0.0
        self.grip_cmd = -1.0
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.logf = open(os.path.join(OUT_DIR, "controller_log.txt"), "a")
        except Exception:
            self.logf = None

    # ------------------------------------------------------------------ logging
    def log(self, *a):
        msg = "[t=%.1f s=%d rem=%s] " % (time.time() - self.t0, self.step_count, self.remaining) + " ".join(str(x) for x in a)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        if self.logf:
            try:
                self.logf.write(msg + "\n")
                self.logf.flush()
            except Exception:
                pass

    def save_json(self, name, obj):
        try:
            with open(os.path.join(OUT_DIR, name), "w") as f:
                json.dump(obj, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o), indent=1)
        except Exception:
            pass

    def save_image(self, name, arr):
        try:
            from PIL import Image
            Image.fromarray(arr).save(os.path.join(OUT_DIR, name))
        except Exception:
            pass

    # ------------------------------------------------------------------ budget
    def time_left(self):
        return WALL_LIMIT_S - (time.time() - self.t0)

    def check_alive(self):
        if self.ended:
            raise EpisodeOver("episode ended")
        if self.time_left() < 0:
            raise EpisodeOver("wall budget exhausted")

    # ------------------------------------------------------------------ parse
    def _ingest(self, reply, from_step=False):
        meta = mcpio.meta_of(reply)
        self.last_meta = meta
        self.last_reply = reply
        st = mcpio.get_state(meta)
        if st is not None:
            self.state = st
        sid = mcpio.get_step_id(meta)
        if sid is not None:
            self.step_id = sid
        rem = mcpio.remaining_steps(meta)
        if rem is not None:
            self.remaining = rem
        if mcpio.episode_ended(meta):
            self.ended = True
        if mcpio.task_complete(meta):
            if not self.complete:
                self.log("TASK_COMPLETE reported")
            self.complete = True
        ins = mcpio.get_instruction(meta)
        if ins:
            self.instruction = ins
        try:
            ims = mcpio.get_images(reply, meta)
            if ims:
                self.images = ims
        except Exception as e:
            self.log("image parse error", e)
        fb = mcpio.find_key_contains(meta, ["feedback"])
        if fb and from_step:
            self.log("feedback:", str(fb)[:300])
        return meta

    def observe(self):
        self.check_alive()
        for k in range(3):
            try:
                r = self.ctx.call("plus_observe")
                return self._ingest(r)
            except Exception as e:
                msg = str(e)
                self.log("plus_observe error:", msg[:300])
                if "no interactive episode" in msg.lower() or "ended" in msg.lower():
                    self.ended = True
                    raise EpisodeOver("observe failed: " + msg[:200])
                time.sleep(0.5)
        raise EpisodeOver("observe failed 3x")

    def status(self):
        try:
            r = self.ctx.call("plus_status")
            return mcpio.meta_of(r)
        except Exception as e:
            self.log("plus_status failed", e)
            return {}

    # ------------------------------------------------------------------ act
    def step(self, rows):
        self.check_alive()
        rows = [[float(max(-1.0, min(1.0, x))) if math.isfinite(x) else 0.0 for x in r] for r in rows]
        if self.remaining is not None:
            if self.remaining <= 0:
                self.ended = True
                raise EpisodeOver("no steps left")
            rows = rows[: max(1, self.remaining)]
        try:
            r = self.ctx.call("plus_step", actions=rows)
        except Exception as e:
            msg = str(e)
            self.log("plus_step error:", msg[:400])
            self.step_errors = getattr(self, "step_errors", 0) + 1
            low = msg.lower()
            if "ended" in low or "no interactive episode" in low or "closed" in low or self.step_errors > 4:
                self.ended = True
                raise EpisodeOver("step failed: " + msg[:200])
            time.sleep(0.5)
            # re-sync with the robot (the action may or may not have executed)
            try:
                self._ingest(self.ctx.call("plus_observe"))
            except Exception as e2:
                self.log("observe after step error failed:", str(e2)[:300])
                self.ended = True
                raise EpisodeOver("cannot re-sync")
            return self.last_meta
        self.step_errors = 0
        self.step_count += len(rows)
        if self.remaining is not None:
            self.remaining -= len(rows)
        meta = self._ingest(r, from_step=True)
        if mcpio.get_state(meta) is None:
            try:
                self._ingest(self.ctx.call("plus_observe"))
            except Exception as e:
                self.log("observe after step failed", e)
        return meta

    def hold(self, n, grip=None):
        g = self.grip_cmd if grip is None else grip
        self.grip_cmd = g
        return self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    # ------------------------------------------------------------------ state
    @property
    def pos(self):
        return np.array(self.state[0], dtype=float)

    @property
    def rotm(self):
        return Rot.from_rotvec(np.array(self.state[1], dtype=float)).as_matrix()

    @property
    def fingers(self):
        return np.array(self.state[2], dtype=float)

    # ------------------------------------------------------------------ back-projection
    def p2p(self, cam, uvs, radius=0):
        """World points for pixel list [(u,v),...] of the current observation."""
        n = len(uvs)
        out = np.full((n, 3), np.nan)
        if n == 0:
            return out
        for s in range(0, n, 32):
            chunk = uvs[s:s + 32]
            sel = [{"camera": cam, "u": float(u), "v": float(v)} for (u, v) in chunk]
            t = time.time()
            try:
                args = {"observation_step_id": int(self.step_id if self.step_id is not None else 0),
                        "selections": sel}
                if radius:
                    args["depth_window_radius"] = int(radius)
                r = self.ctx.call("plus_pixel_to_position", **args)
                meta = mcpio.meta_of(r)
                if self.p2p_calls == 0:
                    self.save_json("p2p_first_reply.json", meta)
                pts = mcpio.parse_points(meta, len(chunk))
                out[s:s + len(chunk)] = pts
            except Exception as e:
                self.log("p2p error", str(e)[:300])
                if self.p2p_calls == 0:
                    self.log(traceback.format_exc()[-800:])
            self.p2p_calls += 1
            self.p2p_time += time.time() - t
        return out
