"""Observation decoding and depth back-projection (numpy only)."""
import base64, io, json
import numpy as np
from PIL import Image


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Obs:
    def __init__(self, reply):
        content = reply['content']
        self.meta = {}
        for b in content:
            if b.get('type') == 'text':
                try:
                    self.meta = json.loads(b['text'])
                    break
                except Exception:
                    pass
        m = self.meta
        self.step_id = m.get('step_id')
        self.state = np.array(m.get('state') or [np.nan] * 8, float)
        self.ended = bool(m.get('episode_ended'))
        lim = m.get('episode_limits') or {}
        self.remaining = lim.get('remaining_episode_steps')
        self.instruction = m.get('instruction', '')
        self.rgb, self.depth = {}, {}
        for a in m.get('attachments') or []:
            try:
                blk = content[a['content_index']]
                im = Image.open(io.BytesIO(base64.b64decode(blk['data'])))
                arr = np.array(im)
                if a['kind'] == 'rgb':
                    self.rgb[a['camera']] = arr[..., :3]
                elif a['kind'] == 'depth':
                    self.depth[a['camera']] = arr.astype(np.float32) * 0.001
            except Exception:
                pass
        self.K = {k: np.array(v['matrix'], float) for k, v in (m.get('camera_intrinsics') or {}).items()}
        self.pose = {}
        for k, v in (m.get('camera_poses') or {}).items():
            self.pose[k] = (np.array(v['position_m'], float), quat_to_R(v['quaternion_wxyz']))

    @property
    def pos(self):
        return self.state[:3]

    @property
    def fingers(self):
        return self.state[6:8]

    def cloud(self, cam):
        """World xyz for every pixel (H,W,3); NaN where depth invalid."""
        d = self.depth[cam]
        K = self.K[cam]
        H, W = d.shape
        u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
        # pixel centres: test both conventions offline; tool comparison decides
        x = (u - K[0, 2]) / K[0, 0] * d
        y = -(v - K[1, 2]) / K[1, 1] * d
        z = -d
        P = np.stack([x, y, z], -1)
        t, R = self.pose[cam]
        Wp = P @ R.T + t
        Wp[d <= 0] = np.nan
        return Wp

    def project(self, cam, X):
        """World points (N,3) -> pixel (u,v)."""
        t, R = self.pose[cam]
        P = (np.asarray(X, float) - t) @ R
        K = self.K[cam]
        u = K[0, 0] * P[:, 0] / (-P[:, 2]) + K[0, 2]
        v = -K[1, 1] * P[:, 1] / (-P[:, 2]) + K[1, 2]
        return np.stack([u, v], -1)
