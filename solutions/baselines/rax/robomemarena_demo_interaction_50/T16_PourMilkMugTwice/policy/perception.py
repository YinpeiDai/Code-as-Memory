import json, base64, io
import numpy as np
from PIL import Image

def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def parse_obs(reply):
    blocks = reply["content"]
    meta = json.loads(blocks[0]["text"])
    out = {"meta": meta, "state": np.array(meta["state"]), "rgb": {}, "depth": {}}
    for att in meta.get("attachments", []):
        b = blocks[att["content_index"]]
        img = Image.open(io.BytesIO(base64.b64decode(b["data"])))
        arr = np.array(img)
        if att["kind"] == "rgb":
            out["rgb"][att["camera"]] = arr[..., :3]
        else:
            out["depth"][att["camera"]] = arr.astype(np.float32) * meta["depth"][att["camera"]]["meters_per_unit"]
    return out

def deproject(obs, cam, us, vs, depth=None):
    """Pixel arrays -> world points (N,3). depth: optional override array of metres."""
    meta = obs["meta"]
    K = np.array(meta["camera_intrinsics"][cam]["matrix"])
    pose = meta["camera_poses"][cam]
    R = quat_to_R(pose["quaternion_wxyz"]); t = np.array(pose["position_m"])
    us = np.asarray(us, float); vs = np.asarray(vs, float)
    if depth is None:
        D = obs["depth"][cam]
        depth = D[np.clip(np.round(vs).astype(int), 0, 255), np.clip(np.round(us).astype(int), 0, 255)]
    d = np.asarray(depth, float)
    xc = (us - K[0, 2]) / K[0, 0] * d
    yc = -(vs - K[1, 2]) / K[1, 1] * d
    zc = -d
    P = np.stack([xc, yc, zc], -1)
    return P @ R.T + t

def cloud(obs, cam):
    D = obs["depth"][cam]
    vs, us = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    P = deproject(obs, cam, us.ravel(), vs.ravel(), D.ravel())
    return P.reshape(D.shape + (3,))
