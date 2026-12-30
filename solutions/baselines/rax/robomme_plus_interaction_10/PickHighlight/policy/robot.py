"""Thin wrapper around plus_* MCP tools with a known reply format."""
import base64, io, json, time
import numpy as np
from PIL import Image

POS_SCALE = 0.05
ROT_SCALE = 0.5


class EpisodeOver(Exception):
    pass


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rotvec_R(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # 180 deg: axis from diagonal
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def R_down(yaw):
    """Gripper pointing down (euler (pi,0,yaw)-like), tool yaw about world z."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return Rz @ np.diag([1.0, -1.0, -1.0])


def yaw_of(R):
    # R = Rz(yaw) @ diag(1,-1,-1) -> first column = (cos, sin, 0)
    return float(np.arctan2(R[1, 0], R[0, 0]))


class Obs:
    pass


def world_map(depth_m, K, pose):
    R = quat_R(pose["quaternion_wxyz"]) @ np.diag([1.0, -1.0, -1.0])
    c = np.asarray(pose["position_m"], float)
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W].astype(float)
    K = np.asarray(K, float)
    x = (u - K[0, 2]) / K[0, 0] * depth_m
    y = (v - K[1, 2]) / K[1, 1] * depth_m
    pc = np.stack([x, y, depth_m], -1)
    pw = pc @ R.T + c
    pw[depth_m <= 0] = np.nan
    return pw


def project(pts, K, pose):
    """world pts Nx3 -> pixel u,v (OpenCV)"""
    R = quat_R(pose["quaternion_wxyz"]) @ np.diag([1.0, -1.0, -1.0])
    c = np.asarray(pose["position_m"], float)
    pc = (np.asarray(pts, float) - c) @ R
    K = np.asarray(K, float)
    u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
    v = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
    return np.stack([u, v], 1), pc[:, 2]


def parse(result):
    content = result.get("content", [])
    meta = None
    imgs = []
    for b in content:
        if b.get("type") == "text" and meta is None:
            try:
                meta = json.loads(b["text"])
            except Exception:
                meta = {"_text": b.get("text")}
        elif b.get("type") == "image":
            imgs.append(b)
    if meta is None:
        meta = result.get("structuredContent") or {}
    ob = Obs()
    ob.meta = meta
    ob.step_id = meta.get("step_id")
    st = meta.get("state") or [0] * 8
    ob.state = np.asarray(st, float)
    ob.pos = ob.state[:3]
    ob.R = rotvec_R(ob.state[3:6])
    ob.yaw = yaw_of(ob.R)
    ob.fingers = ob.state[6:8]
    ob.ended = bool(meta.get("episode_ended")) or bool((meta.get("transition") or {}).get("episode_ended"))
    lim = meta.get("episode_limits") or {}
    ob.remaining = lim.get("remaining_episode_steps")
    ob.rgb = {}; ob.depth = {}
    att = meta.get("attachments") or []
    for a in att:
        idx = a.get("content_index")
        # content_index counts the text block as 0
        blk = None
        if idx is not None and 0 <= idx < len(content) and content[idx].get("type") == "image":
            blk = content[idx]
        if blk is None:
            continue
        try:
            arr = np.array(Image.open(io.BytesIO(base64.b64decode(blk["data"]))))
        except Exception:
            continue
        if a.get("kind") == "rgb":
            ob.rgb[a.get("camera")] = arr[..., :3] if arr.ndim == 3 else arr
        elif a.get("kind") == "depth":
            ob.depth[a.get("camera")] = arr.astype(np.float64) * float(
                ((meta.get("depth") or {}).get(a.get("camera")) or {}).get("meters_per_unit", 0.001))
    ob.K = {k: np.asarray(v["matrix"], float) for k, v in (meta.get("camera_intrinsics") or {}).items()}
    ob.poses = meta.get("camera_poses") or {}
    ob._pw = {}
    return ob


def obs_pw(ob, cam):
    if cam not in ob._pw:
        if cam not in ob.depth or cam not in ob.poses:
            return None
        ob._pw[cam] = world_map(ob.depth[cam], ob.K[cam], ob.poses[cam])
    return ob._pw[cam]


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.ob = None
        self.grip = -1.0
        self.nsteps = 0
        self.history = []  # (step_id, pos)
        self.on_obs = None

    def observe(self):
        r = self.ctx.call("plus_observe")
        self.ob = parse(r)
        if self.ob.ended:
            raise EpisodeOver()
        return self.ob

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        for i in range(0, len(rows), 100):
            r = self.ctx.call("plus_step", actions=rows[i:i + 100])
            self.ob = parse(r)
            self.nsteps += len(rows[i:i + 100])
            if self.on_obs is not None:
                try:
                    self.on_obs(self.ob, len(rows[i:i + 100]))
                except Exception as ex:
                    self.log("on_obs error %r" % ex)
            if self.ob.ended:
                raise EpisodeOver()
        return self.ob

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        return self.step([[0, 0, 0, 0, 0, 0, self.grip]] * n)

    def set_grip(self, g, n=6):
        self.grip = g
        return self.hold(n)

    def move_to(self, target, yaw=None, vmax=0.6, tol=0.003, rot_tol=0.03, max_steps=80, chunk=1):
        """Closed-loop move: one step per call (measured pose each step)."""
        target = np.asarray(target, float)
        ob = self.ob or self.observe()
        Rt = R_down(yaw) if yaw is not None else None
        for k in range(max_steps):
            d = target - ob.pos
            rot = np.zeros(3)
            rerr = 0.0
            if Rt is not None:
                Rerr = Rt @ ob.R.T
                rv = R_rotvec(Rerr)
                rerr = np.linalg.norm(rv)
                rot = rv / ROT_SCALE
                n = np.linalg.norm(rot)
                if n > 0.4:
                    rot *= 0.4 / n
            if np.linalg.norm(d) < tol and rerr < rot_tol:
                return True
            a = d / POS_SCALE
            n = np.linalg.norm(a)
            if n > vmax:
                a *= vmax / n
            ob = self.step([list(a) + list(rot) + [self.grip]])
        return False
