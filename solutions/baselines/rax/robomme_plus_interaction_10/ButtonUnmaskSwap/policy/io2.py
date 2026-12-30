"""Live MCP reply parsing for cam_robomme_plus (plus_* tools)."""
import base64, io, json
import numpy as np
from PIL import Image


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class Obs:
    def __init__(self, result):
        content = result.get('content', [])
        self.meta = {}
        for b in content:
            if b.get('type') == 'text':
                try:
                    self.meta = json.loads(b['text']); break
                except Exception:
                    pass
        m = self.meta
        imgs = [b for b in content if b.get('type') == 'image']
        self.rgb, self.depth = {}, {}
        for att in m.get('attachments', []):
            ci = att['content_index']
            # content_index counts all blocks (text is 0)
            blk = content[ci] if ci < len(content) and content[ci].get('type') == 'image' else None
            if blk is None:
                continue
            im = Image.open(io.BytesIO(base64.b64decode(blk['data'])))
            a = np.array(im)
            if att['kind'] == 'rgb':
                self.rgb[att['camera']] = np.array(im.convert('RGB'))
            else:
                self.depth[att['camera']] = a.astype(np.float32) * 0.001
        self.step_id = m.get('step_id')
        self.state = m.get('state')
        self.instruction = m.get('instruction', '')
        self.ended = bool(m.get('episode_ended', False))
        lim = m.get('episode_limits') or {}
        self.remaining = lim.get('remaining_episode_steps')
        self.K = {c: np.array(v['matrix']) for c, v in (m.get('camera_intrinsics') or {}).items()}
        self.pose = {}
        for c, v in (m.get('camera_poses') or {}).items():
            self.pose[c] = (np.array(v['position_m']), quat_to_R(v['quaternion_wxyz']))
        self.manifest = (m.get('frame_sequence') or {}).get('manifest_path')
        tr = m.get('transition') or {}
        self.motion_errors = [s.get('motion_error') for s in tr.get('steps', []) if s.get('motion_error')]

    def tcp(self):
        return np.array(self.state[:3]) if self.state else None

    def rot(self):
        return np.array(self.state[3:6]) if self.state else None

    def fingers(self):
        return np.array(self.state[6:8]) if self.state else None

    def backproject(self, cam, uv=None):
        """World points for pixels (N,2 array of u,v) or full image (H,W,3). OpenGL camera: x right, y up, looks -z."""
        K = self.K[cam]; pos, R = self.pose[cam]; d = self.depth[cam]
        if uv is None:
            v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        else:
            uv = np.asarray(uv, float); u, v = uv[:, 0], uv[:, 1]
        ui = np.clip(np.round(u).astype(int), 0, d.shape[1]-1); vi = np.clip(np.round(v).astype(int), 0, d.shape[0]-1)
        z = d[vi, ui]
        xc = (u - K[0, 2]) / K[0, 0] * z
        yc = -(v - K[1, 2]) / K[1, 1] * z
        zc = -z
        P = np.stack([xc, yc, zc], -1)
        return P @ R.T + pos

    def project(self, cam, X):
        K = self.K[cam]; pos, R = self.pose[cam]
        Pc = (np.asarray(X) - pos) @ R
        z = -Pc[..., 2]
        u = K[0, 0] * Pc[..., 0] / z + K[0, 2]
        v = -K[1, 1] * Pc[..., 1] / z + K[1, 2]
        return np.stack([u, v], -1)
