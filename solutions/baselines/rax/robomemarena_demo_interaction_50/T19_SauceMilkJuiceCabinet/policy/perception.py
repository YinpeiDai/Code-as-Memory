"""Observation parsing and back-projection."""
import base64, io, json
import numpy as np
from PIL import Image


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Obs:
    """Parsed observation: meta dict, rgb/depth per camera, camera models."""

    def __init__(self, result):
        content = result["content"]
        self.meta = json.loads(content[0]["text"])
        m = self.meta
        self.rgb, self.depth = {}, {}
        for att in m.get("attachments", []):
            blk = content[att["content_index"]]
            data = base64.b64decode(blk["data"])
            im = Image.open(io.BytesIO(data))
            if att["kind"] == "rgb":
                self.rgb[att["camera"]] = np.array(im.convert("RGB"))
            elif att["kind"] == "depth":
                self.depth[att["camera"]] = np.array(im).astype(np.float64) * m["depth"][att["camera"]]["meters_per_unit"]
        self.K = {c: np.array(v["matrix"]) for c, v in m.get("camera_intrinsics", {}).items()}
        self.pose = {}
        for c, v in m.get("camera_poses", {}).items():
            R = quat_wxyz_to_R(v["quaternion_wxyz"]) @ np.diag([1.0, -1.0, -1.0])  # GL -> CV
            self.pose[c] = (R, np.array(v["position_m"]))
        self.state = np.array(m.get("state", []))
        self.step_id = m.get("step_id")
        self.ended = m.get("episode_ended", False)

    def points(self, cam):
        """World xyz (H,W,3) for every pixel of cam (nan where depth invalid)."""
        d = self.depth[cam]
        K = self.K[cam]
        H, W = d.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        x = (u - K[0, 2]) / K[0, 0] * d
        y = (v - K[1, 2]) / K[1, 1] * d
        pc = np.stack([x, y, d], -1)
        R, t = self.pose[cam]
        pw = pc @ R.T + t
        pw[d <= 0] = np.nan
        return pw

    def project(self, cam, pw):
        R, t = self.pose[cam]
        pc = (np.asarray(pw) - t) @ R
        K = self.K[cam]
        return np.stack([K[0, 0] * pc[..., 0] / pc[..., 2] + K[0, 2], K[1, 1] * pc[..., 1] / pc[..., 2] + K[1, 2]], -1)


def load_call(call_dir):
    """Rebuild an Obs from a saved calls/NNNNNN directory (response.json + image_XX.png)."""
    import os
    d = json.load(open(os.path.join(call_dir, "response.json")))
    content = d["content"]
    for i, blk in enumerate(content):
        if blk.get("type") == "image" and "data" not in blk:
            p = os.path.join(call_dir, f"image_{i:02d}.png")
            blk = dict(blk)
            blk["data"] = base64.b64encode(open(p, "rb").read()).decode()
            content[i] = blk
    return Obs({"content": content})
