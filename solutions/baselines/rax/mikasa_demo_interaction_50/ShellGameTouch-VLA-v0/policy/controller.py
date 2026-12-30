"""ShellGameTouch controller: see the ball at reset, wait for the cups, touch the ball's cup.

Perception is colour thresholds + depth back-projection (no Gemini).
"""
import base64
import io
import json
import math
import os
import time

import numpy as np
from PIL import Image

OUT = "/workspace/output"
HOVER_Z = 0.17          # travel height above cups (cup tops ~0.105 m)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def meta_of(reply):
    return json.loads(reply["content"][0]["text"])


def images_of(reply, m):
    """Return dict (camera, kind) -> ndarray from an observe/step reply."""
    out = {}
    blocks = reply["content"]
    for att in m.get("attachments", []):
        b = blocks[att["content_index"]]
        raw = base64.b64decode(b["data"])
        img = np.array(Image.open(io.BytesIO(raw)))
        if att["kind"] == "depth":
            img = img.astype(np.float64) * m["depth"][att["camera"]]["meters_per_unit"]
        else:
            img = img[..., :3].astype(np.int32)
        out[(att["camera"], att["kind"])] = img
    return out


def quat_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def backproject(m, cam, us, vs, depth):
    """Pixels (u=col, v=row) -> world points, OpenGL camera convention (verified vs tool)."""
    K = np.array(m["camera_intrinsics"][cam]["matrix"])
    pose = m["camera_poses"][cam]
    R = quat_R(pose["quaternion_wxyz"])
    t = np.array(pose["position_m"])
    d = depth[vs, us]
    ok = d > 0
    us, vs, d = us[ok], vs[ok], d[ok]
    pc = np.stack([(us - K[0, 2]) / K[0, 0] * d, -(vs - K[1, 2]) / K[1, 1] * d, -d], axis=1)
    return pc @ R.T + t


def ball_mask(rgb):
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (R > 150) & (G < 70) & (B < 70) & (R - G > 110)


def cup_mask(rgb):
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (R > 50) & (R < 190) & (G < 60) & (B < 65) & (R > 2 * G + 20)


def find_ball(m, imgs):
    found = []
    for cam in ("front", "wrist"):
        rgb = imgs.get((cam, "rgb"))
        dep = imgs.get((cam, "depth"))
        if rgb is None or dep is None:
            continue
        vs, us = np.nonzero(ball_mask(rgb))
        if len(us) < 4:
            log("ball not seen in", cam, len(us))
            continue
        P = backproject(m, cam, us, vs, dep)
        P = P[(P[:, 2] > 0.0) & (P[:, 2] < 0.08)]
        if len(P) < 3:
            continue
        c = np.median(P, axis=0)
        log("ball", cam, "px", len(us), "uv", round(us.mean(), 1), round(vs.mean(), 1), "xyz", np.round(c, 4))
        found.append((cam, c))
    return found


def components(mask):
    """4-connected components (simple BFS); returns list of (vs, us) arrays."""
    H, W = mask.shape
    lab = np.zeros(mask.shape, np.int32)
    comps = []
    nxt = 0
    for v0, u0 in zip(*np.nonzero(mask)):
        if lab[v0, u0]:
            continue
        nxt += 1
        stack = [(v0, u0)]
        lab[v0, u0] = nxt
        pts = []
        while stack:
            v, u = stack.pop()
            pts.append((v, u))
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = v + dv, u + du
                if 0 <= a < H and 0 <= b < W and mask[a, b] and not lab[a, b]:
                    lab[a, b] = nxt
                    stack.append((a, b))
        arr = np.array(pts)
        comps.append((arr[:, 0], arr[:, 1]))
    return comps


def find_cups(m, imgs, cam="front"):
    rgb, dep = imgs[(cam, "rgb")], imgs[(cam, "depth")]
    cups = []
    for vs, us in components(cup_mask(rgb)):
        if len(us) < 60:
            continue
        P = backproject(m, cam, us, vs, dep)
        P = P[(P[:, 2] > 0.02) & (P[:, 2] < 0.3)]
        if len(P) < 30:
            continue
        ztop = np.percentile(P[:, 2], 97)
        top = P[P[:, 2] > ztop - 0.012]
        c = np.median(top, axis=0)
        cups.append({"xy": c[:2], "ztop": float(ztop), "n": len(us), "uv": (float(us.mean()), float(vs.mean()))})
    for cdesc in cups:
        log("cup", cam, "n", cdesc["n"], "uv", np.round(cdesc["uv"], 1), "xy", np.round(cdesc["xy"], 4), "ztop", round(cdesc["ztop"], 4))
    return cups


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.m = None
        self.ended = False
        self.remaining = None

    def observe(self):
        r = self.ctx.call("mikasa_observe")
        self.m = meta_of(r)
        self._upd(self.m)
        return r, self.m

    def _upd(self, m):
        self.ended = bool(m.get("episode_ended")) or self.ended
        lim = m.get("episode_limits") or {}
        self.remaining = lim.get("remaining_episode_steps", self.remaining)

    @property
    def pos(self):
        return np.array(self.m["state"][:3])

    def step(self, rows):
        r = self.ctx.call("mikasa_step", actions=[[float(x) for x in row] for row in rows])
        self.m = meta_of(r)
        self._upd(self.m)
        return r, self.m

    def move_toward(self, target, gain=1.0, grip=1.0):
        d = (np.asarray(target) - self.pos) / 0.1 * gain
        a = np.clip(d, -1, 1)
        self.step([list(a) + [0, 0, 0, grip]])
        log("step", np.round(a, 3), "pos", np.round(self.pos, 4), "rem", self.remaining, "ended", self.ended)

    def goto(self, target, tol=0.012, max_steps=10, axes_tol=None):
        for _ in range(max_steps):
            if self.ended or (self.remaining is not None and self.remaining <= 0):
                return False
            err = np.asarray(target) - self.pos
            if np.linalg.norm(err) < tol:
                return True
            self.move_toward(target)
        return np.linalg.norm(np.asarray(target) - self.pos) < tol


def save_log():
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "controller_log.txt"), "w") as f:
            f.write("\n".join(LOG) + "\n")
    except Exception as e:  # never crash on logging
        print("log save failed", e)


def run(ctx):
    rb = Robot(ctx)
    r, m = rb.observe()
    log("start step", m.get("step_id"), "pos", np.round(rb.pos, 4), "rem", rb.remaining)
    imgs = images_of(r, m)
    balls = find_ball(m, imgs)
    ball = None
    if balls:
        # prefer front camera estimate
        ball = next((c for cam, c in balls if cam == "front"), balls[0][1])
    else:
        log("WARNING: ball not found at start")

    # Wait for the cups to come down (they appear at step 3).
    cups = []
    # While waiting, drift toward a high point above the ball (stays well above cup tops).
    pre = None if ball is None else np.array([ball[0], ball[1], 0.24])
    for attempt in range(8):
        if rb.ended:
            break
        if pre is not None:
            rb.move_toward(pre)
            r, m = rb.observe()
        else:
            r, m = rb.step([[0, 0, 0, 0, 0, 0, 1]])
        if m.get("step_id", 0) < 3:
            continue
        imgs = images_of(r, m)
        if ball is None:
            balls = find_ball(m, imgs)
            if balls:
                ball = balls[0][1]
                continue
        cups = find_cups(m, imgs)
        if len(cups) >= 3 and ball is not None:
            break
        log("cups seen", len(cups), "step", m.get("step_id"))

    if ball is None and not cups:
        log("FAIL: nothing perceived")
        return
    if ball is not None and cups:
        dists = [float(np.linalg.norm(c["xy"] - ball[:2])) for c in cups]
        k = int(np.argmin(dists))
        log("cup dists to ball", np.round(dists, 4), "chosen", k)
        tgt_xy = cups[k]["xy"]
        ztop = cups[k]["ztop"]
        if dists[k] > 0.06:
            log("WARNING: nearest cup far from ball; using ball xy")
            tgt_xy = ball[:2]
    elif ball is not None:
        tgt_xy, ztop = ball[:2], 0.105
    else:
        # no ball memory: guess the middle cup (1/3 chance)
        cups.sort(key=lambda c: c["xy"][1])
        tgt_xy, ztop = cups[len(cups) // 2]["xy"], cups[len(cups) // 2]["ztop"]
        log("WARNING: guessing middle cup")
    log("target xy", np.round(tgt_xy, 4), "ztop", round(ztop, 4))

    # Rise/translate at hover height, then descend onto the cup top.
    hover = np.array([tgt_xy[0], tgt_xy[1], max(HOVER_Z, ztop + 0.06)])
    rb.goto(hover, tol=0.015, max_steps=9)
    press = np.array([tgt_xy[0], tgt_xy[1], ztop - 0.015])
    n = 0
    while not rb.ended and (rb.remaining is None or rb.remaining > 0) and n < 25:
        rb.move_toward(press, gain=0.8)
        n += 1
    log("done ended", rb.ended, "rem", rb.remaining, "pos", np.round(rb.pos, 4))


def main(ctx):
    t0 = time.time()
    try:
        run(ctx)
    except Exception as e:
        import traceback
        log("EXCEPTION", repr(e), traceback.format_exc())
    finally:
        log("wall", round(time.time() - t0, 2))
        save_log()
