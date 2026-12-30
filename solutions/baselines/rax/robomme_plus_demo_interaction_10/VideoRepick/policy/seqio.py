"""Load the conditioning-video frame sequence published with the reset reply."""
import json, os
import numpy as np
from PIL import Image
import track as T

ROOTS = ['/workspace', os.getcwd()]


def resolve(path):
    if os.path.isabs(path) and os.path.exists(path):
        return path
    for r in ROOTS:
        p = os.path.join(r, path)
        if os.path.exists(p):
            return p
    return path


def load_depth(path):
    return np.array(Image.open(path)).astype(np.float64) / 1000.0


def load_rgb(path):
    return np.array(Image.open(path).convert('RGB'))


def load_sequence(frame_sequence, log=None, demo_only=True):
    """frame_sequence: dict from the reply. Returns (frames, states, meta) for the video frames."""
    man_path = resolve(frame_sequence['manifest_path'])
    man = json.load(open(man_path))
    pattern = frame_sequence.get('frame_path_pattern')
    base = os.path.dirname(man_path)
    frames, states = [], []
    for fr in man['frames']:
        if demo_only and fr.get('phase') not in (None, 'demo'):
            continue
        idx = fr['frame_index']

        def fp(cam, kind):
            if pattern:
                p = resolve(pattern.format(frame_index=idx, camera=cam, kind=kind))
                if os.path.exists(p):
                    return p
            return os.path.join(base, 'frame_%06d_%s_%s.png' % (idx, cam, kind))
        poses = fr.get('camera_poses', {})
        K = {c: np.array(v['matrix'], float) for c, v in fr.get('camera_intrinsics', {}).items()}
        item = {}
        for cam in ('front', 'wrist'):
            try:
                ext = T.ext_from_pose(poses[cam]) if cam in poses else (T.EXT_DEFAULT if cam == 'front' else None)
                if ext is None:
                    continue
                d = load_depth(fp(cam, 'depth'))
                P = T.backproject(d, ext, K.get(cam, T.K_DEFAULT))
                item[cam] = (P, load_rgb(fp(cam, 'rgb')))
                if cam == 'wrist':
                    item['wrist_z'] = float((-ext[:, :3].T @ ext[:, 3])[2])
            except Exception as e:  # missing file etc.
                if log:
                    log('frame %d cam %s load error %r' % (idx, cam, e))
        frames.append(item)
        states.append(fr['state'])
    return frames, states, man
