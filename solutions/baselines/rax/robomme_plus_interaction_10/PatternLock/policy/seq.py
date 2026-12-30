"""Pattern extraction from the conditioning video (front RGB frames) and from recorded states."""
import numpy as np
from geom import disc_scores

ON = 0.12


def adjacent(i, j, discs, pitch):
    a, b = discs[i], discs[j]
    return i != j and float(np.hypot(a[0] - b[0], a[1] - b[1])) < 1.6 * pitch


def sequence_from_frames(frames, cam, discs):
    """frames: front RGB arrays in time order (demo phase). Order discs by first lighting.
    Returns list of disc indices."""
    acts = []
    for img in frames:
        s = disc_scores(img, cam, discs)
        acts.append((set(int(i) for i in np.nonzero(s >= ON)[0]), s))
    seq, prev = [], set()
    dense = len(frames) > 60
    for t, (act, sc) in enumerate(acts):
        if dense:
            nb = set()
            if t > 0:
                nb |= acts[t - 1][0]
            if t + 1 < len(acts):
                nb |= acts[t + 1][0]
            act = act & nb
        new = act - prev
        if new:
            for c in sorted(new, key=lambda c: -sc[c]):
                if c not in seq:
                    seq.append(c)
        if act:
            prev = act
    return seq


def sequence_from_states(states, discs, radius=0.012, zmax=0.085, min_dwell=6):
    """Discs where the demonstrator's tcp dwelt (low, within radius, >= min_dwell frames), in order."""
    seq = []
    D = np.array(discs)
    run_i, run_n = None, 0
    prev_s = None
    for s in states:
        i = None
        if prev_s is not None and np.linalg.norm(np.array(s[:3]) - np.array(prev_s[:3])) > 0.0015:
            i = None
        elif s[2] <= zmax:
            d = np.hypot(D[:, 0] - s[0], D[:, 1] - s[1])
            j = int(np.argmin(d))
            if d[j] < radius:
                i = j
        if i is not None and i == run_i:
            run_n += 1
        else:
            run_i, run_n = i, 1
        prev_s = s
        if run_i is not None and run_n == min_dwell and run_i not in seq:
            seq.append(run_i)
    return seq
