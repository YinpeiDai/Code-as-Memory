"""Bin tracking with constant-velocity prediction and cube->bin labelling at cube vanish events."""
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None


def assign(cost, gate):
    """Return list of (i, j) pairs with cost < gate."""
    cost = np.asarray(cost, float)
    if cost.size == 0:
        return []
    pairs = []
    if linear_sum_assignment is not None:
        c = np.where(cost < gate, cost, 1e6)
        r, cc = linear_sum_assignment(c)
        for i, j in zip(r, cc):
            if cost[i, j] < gate:
                pairs.append((int(i), int(j)))
        return pairs
    used_i, used_j = set(), set()
    for k in np.argsort(cost, axis=None):
        i, j = np.unravel_index(k, cost.shape)
        if i in used_i or j in used_j or cost[i, j] >= gate:
            continue
        used_i.add(i); used_j.add(j); pairs.append((int(i), int(j)))
    return pairs


class Tracker:
    """Generic tracker in a metric space (world xy metres or image pixels)."""

    def __init__(self, gate, cover_r, vanish_frames=2, move_eps=None, log=print, name="trk", expected=None, cover_fn=None):
        self.gate = gate
        self.cover_r = cover_r
        self.vanish_frames = vanish_frames
        self.move_eps = move_eps if move_eps is not None else gate * 0.04
        self.tracks = []
        self.cubes = {}  # colour -> dict(p, last_t, miss, label_bin)
        self.t = 0
        self.last_motion_t = None
        self.log = log
        self.name = name
        self.events = []
        self.expected = expected
        self.cover_fn = cover_fn

    def init_bins(self, positions, extra=None):
        self.tracks = []
        for k, p in enumerate(positions):
            self.tracks.append(dict(id=k, p=np.asarray(p, float), v=np.zeros(len(p)), labels=[], miss=0,
                                    extra=(extra[k] if extra else None), path=[np.asarray(p, float)]))

    def initialized(self):
        return len(self.tracks) > 0

    def update(self, bin_dets, cube_dets, t=None, dt=1.0, extras=None):
        """bin_dets: list of positions; cube_dets: dict colour -> position."""
        self.t = self.t + dt if t is None else t
        moved = False
        if self.tracks:
            pred = [tr["p"] + tr["v"] * dt for tr in self.tracks]
            D = np.array([[np.linalg.norm(pp - np.asarray(d, float)) for d in bin_dets] for pp in pred]) if bin_dets else np.zeros((len(pred), 0))
            pairs = assign(D, self.gate) if bin_dets else []
            matched = set()
            for i, j in pairs:
                tr = self.tracks[i]
                newp = np.asarray(bin_dets[j], float)
                vel = (newp - tr["p"]) / max(dt, 1e-6)
                tr["v"] = 0.5 * tr["v"] + 0.5 * vel if tr["miss"] == 0 else vel * 0.5
                if np.linalg.norm(newp - tr["p"]) > self.move_eps * dt:
                    moved = True
                tr["p"] = newp
                tr["miss"] = 0
                if extras is not None:
                    tr["extra"] = extras[j]
                matched.add(i)
                tr["path"].append(newp)
            for i, tr in enumerate(self.tracks):
                if i not in matched:
                    tr["miss"] += 1
                    if tr["miss"] <= 10:
                        tr["p"] = tr["p"] + tr["v"] * dt
                    tr["v"] = tr["v"] * 0.85
                    if np.linalg.norm(tr["v"]) > self.move_eps:
                        moved = True
            # spawn tracks for unexplained detections while fewer than expected
            if self.expected is not None and len(self.tracks) < self.expected and bin_dets:
                used = set(j for _, j in pairs)
                for j, d in enumerate(bin_dets):
                    if j in used or len(self.tracks) >= self.expected:
                        continue
                    dd = min(np.linalg.norm(tr["p"] - np.asarray(d, float)) for tr in self.tracks)
                    if dd > self.gate * 0.8:
                        k = max(tr["id"] for tr in self.tracks) + 1
                        self.tracks.append(dict(id=k, p=np.asarray(d, float), v=np.zeros(len(d)), labels=[], miss=0,
                                                extra=(extras[j] if extras is not None else None), path=[np.asarray(d, float)]))
                        self.log("[%s] t=%s spawned track %d at %s" % (self.name, self.t, k, np.round(d, 3).tolist()))
        if moved:
            self.last_motion_t = self.t
        # cubes
        for col, p in cube_dets.items():
            p = np.asarray(p, float)
            c = self.cubes.get(col)
            if c is None:
                self.cubes[col] = dict(p=p, last_t=self.t, miss=0, label_bin=None, seen=1)
                continue
            c["seen"] += 1
            if c["label_bin"] is not None:
                tr = self._track(c["label_bin"])
                if tr is None or np.linalg.norm(tr["p"] - p) > self.cover_r * 1.2:
                    self.events.append((self.t, "reveal", col, c["label_bin"]))
                    self.log("[%s] t=%s cube %s visible again -> unlabel bin %s" % (self.name, self.t, col, c["label_bin"]))
                    if tr is not None and col in tr["labels"]:
                        tr["labels"].remove(col)
                    c["label_bin"] = None
            c["p"] = p; c["last_t"] = self.t; c["miss"] = 0
        for col, c in self.cubes.items():
            if col in cube_dets:
                continue
            c["miss"] += 1
            if c["miss"] >= self.vanish_frames and c["label_bin"] is None and self.tracks:
                d = [np.linalg.norm(tr["p"] - c["p"]) for tr in self.tracks]
                if self.cover_fn is not None:
                    inside = [bool(self.cover_fn(tr, c["p"])) for tr in self.tracks]
                    d = [dd if ins else dd + 1e3 for dd, ins in zip(d, inside)]
                i = int(np.argmin(d))
                if d[i] < self.cover_r or (self.cover_fn is not None and d[i] < 1e3):
                    tr = self.tracks[i]
                    for other in self.tracks:
                        if col in other["labels"]:
                            other["labels"].remove(col)
                    tr["labels"].append(col)
                    c["label_bin"] = tr["id"]
                    self.events.append((self.t, "cover", col, tr["id"]))
                    self.log("[%s] t=%s cube %s covered by bin %d (d=%.3f)" % (self.name, self.t, col, tr["id"], d[i]))
        return moved

    def _track(self, tid):
        for tr in self.tracks:
            if tr["id"] == tid:
                return tr
        return None

    def bin_for(self, col):
        for tr in self.tracks:
            if col in tr["labels"]:
                return tr
        return None

    def summary(self):
        return "; ".join("bin%d p=%s labels=%s miss=%d" % (tr["id"], np.round(tr["p"], 3).tolist(), tr["labels"], tr["miss"]) for tr in self.tracks)
