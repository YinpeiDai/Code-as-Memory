"""Thin wrapper over the plus_* MCP tools with parsed observations."""
import base64, io, json, time
import numpy as np
from PIL import Image

GL2CV = np.diag([1.0, -1.0, -1.0])


def quat_wxyz_to_R(q):
    w, x, y, z = q
    n = np.sqrt(w*w + x*x + y*y + z*z); w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def axang_to_R(v):
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th)*K + (1-np.cos(th))*K@K


def R_to_axang(R):
    c = np.clip((np.trace(R)-1)/2, -1, 1); th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: use symmetric part
        M = (R + np.eye(3))/2
        i = int(np.argmax(np.diag(M))); k = M[:, i]/np.sqrt(max(M[i, i], 1e-12))
        return k*th
    k = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])/(2*np.sin(th))
    return k*th


class Obs:
    pass


def parse(result):
    content = result.get("content", [])
    meta = {}
    for b in content:
        if b.get("type") == "text":
            try:
                meta = json.loads(b["text"]); break
            except Exception:
                continue
    o = Obs(); o.meta = meta
    o.step_id = meta.get("step_id")
    st = meta.get("state")
    o.state = np.array(st, float) if st is not None else None
    o.ended = bool(meta.get("episode_ended", False))
    lim = meta.get("episode_limits") or {}
    o.remaining = lim.get("remaining_episode_steps")
    o.rgb, o.depth = {}, {}
    for a in meta.get("attachments", []) or []:
        idx = a.get("content_index")
        if idx is None or idx >= len(content):
            continue
        b = content[idx]
        data = b.get("data")
        if data is None:
            continue
        img = Image.open(io.BytesIO(base64.b64decode(data)))
        arr = np.array(img)
        if a.get("kind") == "rgb":
            o.rgb[a.get("camera")] = arr[..., :3].astype(np.uint8)
        elif a.get("kind") == "depth":
            d = arr.astype(np.float64)
            info = (meta.get("depth") or {}).get(a.get("camera"), {})
            mpu = info.get("meters_per_unit", 0.001)
            inv = info.get("invalid_value", 0)
            d = np.where(arr == inv, np.nan, d*mpu)
            o.depth[a.get("camera")] = d
    o.K, o.cam = {}, {}
    for c, v in (meta.get("camera_intrinsics") or {}).items():
        o.K[c] = np.array(v["matrix"], float)
    for c, v in (meta.get("camera_poses") or {}).items():
        R = quat_wxyz_to_R(v["quaternion_wxyz"])
        if str(v.get("convention", "OpenGL")).lower() == "opengl":
            R = R @ GL2CV
        o.cam[c] = (R, np.array(v["position_m"], float))  # cam->world, OpenCV axes
    return o


def backproject(o, cam, uv):
    """uv: (N,2) array (u=col, v=row). Returns world points (N,3); nan where no depth."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    K = o.K[cam]; R, t = o.cam[cam]; d = o.depth[cam]
    ui = np.clip(np.round(uv[:, 0]).astype(int), 0, d.shape[1]-1)
    vi = np.clip(np.round(uv[:, 1]).astype(int), 0, d.shape[0]-1)
    z = d[vi, ui]
    x = (uv[:, 0]-K[0, 2])/K[0, 0]*z; y = (uv[:, 1]-K[1, 2])/K[1, 1]*z
    pc = np.stack([x, y, z], 1)
    return pc @ R.T + t


def backproject_mask(o, cam, mask):
    vv, uu = np.nonzero(mask)
    K = o.K[cam]; R, t = o.cam[cam]; z = o.depth[cam][vv, uu]
    x = (uu-K[0, 2])/K[0, 0]*z; y = (vv-K[1, 2])/K[1, 1]*z
    P = np.stack([x, y, z], 1) @ R.T + t
    ok = np.isfinite(P).all(1)
    return P[ok], uu[ok], vv[ok]


def project(o, cam, P):
    K = o.K[cam]; R, t = o.cam[cam]
    pc = (np.asarray(P, float).reshape(-1, 3) - t) @ R
    uv = pc[:, :2]/pc[:, 2:3]*K[0, 0] + K[0, 2]
    return uv, pc[:, 2]


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx; self.log = log
        self.obs = None; self.nsteps = 0; self.ended = False

    def observe(self):
        o = parse(self.ctx.call("plus_observe"))
        self._upd(o); return o

    def _upd(self, o):
        if o.state is not None:
            self.obs = o
        if o.ended:
            self.ended = True

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        out = None
        for i in range(0, len(rows), 100):
            if self.ended:
                break
            o = parse(self.ctx.call("plus_step", actions=rows[i:i+100]))
            self.nsteps += len(rows[i:i+100])
            self._upd(o); out = o
        return out if out is not None else self.obs

    @property
    def pos(self):
        return self.obs.state[:3].copy()

    @property
    def rot(self):
        return axang_to_R(self.obs.state[3:6])

    @property
    def fingers(self):
        return self.obs.state[6:8].copy()
