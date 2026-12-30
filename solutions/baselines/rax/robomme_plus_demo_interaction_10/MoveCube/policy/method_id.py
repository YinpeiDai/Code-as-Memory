"""Identify the demonstrated method from the conditioning video's per-frame states."""
import json, os, glob
import numpy as np


def demo_grasp_stats(frames):
    st = [np.array(f['state'], float) for f in frames if f.get('phase') == 'demo']
    if not st:
        return None
    S = np.array(st)
    g = S[:, 6]
    closed = np.where(g < 0.035)[0]
    if len(closed) == 0:
        return dict(n=len(S), closed=False)
    i0 = closed[0]
    seg = closed[closed < i0 + 400]
    # settled grip: frames 15+ after closure begins
    later = seg[seg > i0 + 15]
    grip = float(np.median(g[later])) if len(later) else float(np.median(g[seg]))
    # height at close
    z = float(S[i0, 2]); xy = S[i0, :2]
    zmax_closed = float(S[closed, 2].max())
    return dict(n=len(S), closed=True, i0=int(i0), grip=grip, z_close=z, xy_close=xy.tolist(),
                zmax_closed=zmax_closed, n_closed=int(len(closed)), states=S)


def classify_grip(st):
    """Handle widths are fixed per tool (hook 0.014, scoop 0.012, poke 0.011, ball = radius); grasp heights
    differ (cue post ~0.115, scoop handle ~0.03, hook ~0.017, poke ~0.014)."""
    if st is None or not st.get('closed'):
        return None
    g, z = st['grip'], st['z_close']
    if z > 0.07:
        return 'cue'
    if g > 0.0165:
        return 'ball'
    if g >= 0.0137:
        return 'hook'
    if z > 0.020:
        return 'scoop'
    if g >= 0.0128:
        return 'hook'
    if g >= 0.0117:
        return 'scoop'
    return 'poke'


def load_manifest(path):
    return json.load(open(path))
