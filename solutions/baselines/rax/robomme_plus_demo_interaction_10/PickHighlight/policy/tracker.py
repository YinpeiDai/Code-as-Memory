"""Fixed-identity multi-cube tracker over fused front+wrist detections."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import percep


def fused_detections(o, button_xy=None, cams=("front", "wrist")):
    dets = []
    for cam in cams:
        if cam not in o.rgb or cam not in o.depth:
            continue
        try:
            cs, W = percep.detect(o, cam)
        except Exception:
            continue
        for c in cs:
            c["cam"] = cam
            if cam == "wrist" or True:
                c["hl"] = c.get("hl", 0.0)
            if button_xy is not None and np.linalg.norm(c["xy"]-button_xy) < 0.045:
                continue
            dets.append(c)
    # merge across cameras: greedy, wrist preferred
    dets.sort(key=lambda c: (c["cam"] != "wrist", -c["n"]))
    out = []
    for c in dets:
        for m in out:
            if np.linalg.norm(m["xy"]-c["xy"]) < 0.025:
                m.setdefault("also", []).append(c)
                m["hl"] = max(m["hl"], c["hl"]) if c["cam"] == m["cam"] else m["hl"]
                m.setdefault("hl_" + c["cam"], c["hl"])
                break
        else:
            c["hl_" + c["cam"]] = c["hl"]
            out.append(c)
    return out


class Tracker:
    def __init__(self, gate=0.035):
        self.tracks = []
        self.gate = gate
        self.t = None

    def init(self, dets, t):
        self.tracks = []
        for i, d in enumerate(dets):
            self.tracks.append({"id": i, "xy": d["xy"].copy(), "v": np.zeros(2), "t": t, "yaw": d["yaw"],
                                "hl_votes": [], "done": False, "held": False, "miss": 0})
        self.t = t

    def add_hl(self, dets):
        """Record highlight evidence (assignment-based) for current frame."""
        pass

    def update(self, dets, t, exclude=None):
        """Assign detections to tracks. exclude: set of track ids that are not to be updated (held)."""
        dt = max(1, t-self.t) if self.t is not None else 1
        self.t = t
        act = [k for k, tr in enumerate(self.tracks) if not tr["held"]]
        if not dets or not act:
            for k in act:
                self.tracks[k]["miss"] += 1
            return {}
        P = np.array([self.tracks[k]["xy"] + self.tracks[k]["v"]*min(dt, 4) for k in act])
        X = np.array([d["xy"] for d in dets])
        D = np.linalg.norm(P[:, None]-X[None], axis=2)
        gate = self.gate + 0.006*dt
        C = np.where(D < gate, D, 1e3)
        r, c = linear_sum_assignment(C)
        matched = {}
        for i, j in zip(r, c):
            if C[i, j] >= 1e3:
                continue
            k = act[i]; tr = self.tracks[k]
            nv = (X[j]-tr["xy"])/dt
            tr["v"] = 0.5*tr["v"] + 0.5*nv if np.linalg.norm(nv) < 0.02 else np.zeros(2)
            tr["xy"] = X[j].copy(); tr["yaw"] = dets[j]["yaw"]; tr["miss"] = 0; tr["t"] = t
            matched[k] = j
        for k in act:
            if k not in matched:
                tr = self.tracks[k]; tr["miss"] += 1
                tr["v"] *= 0.5
        # re-associate long-missing tracks with free detections that are far from every track
        tcp = getattr(self, "tcp", None)
        lost = [k for k in act if k not in matched and self.tracks[k]["miss"] >= 4 and
                (tcp is None or np.linalg.norm(self.tracks[k]["xy"]-tcp) > 0.06)]
        used = set(matched.values())
        free = [j for j in range(len(dets)) if j not in used and
                min(np.linalg.norm(tr["xy"]-X[j]) for tr in self.tracks) > 0.03]
        if lost and free:
            P2 = np.array([self.tracks[k]["xy"] for k in lost]); X2 = X[free]
            D2 = np.linalg.norm(P2[:, None]-X2[None], axis=2)
            C2 = np.where(D2 < 0.10, D2, 1e3)
            r2, c2 = linear_sum_assignment(C2)
            for i, j in zip(r2, c2):
                if C2[i, j] >= 1e3:
                    continue
                k = lost[i]; tr = self.tracks[k]; jj = free[j]
                tr["xy"] = X[jj].copy(); tr["v"] = np.zeros(2); tr["miss"] = 0; tr["t"] = t
                tr["yaw"] = dets[jj]["yaw"]; tr["reassoc"] = tr.get("reassoc", 0)+1
                matched[k] = jj
        return matched


class SceneTracker:
    """Tracker + highlight votes + held-cube bookkeeping driven by observations."""
    def __init__(self, button_xy=None, log=print):
        self.T = Tracker(); self.button_xy = button_xy; self.log = log
        self.held = None; self.inited = False; self.nobs = 0

    def init(self, o, t):
        dets = fused_detections(o, self.button_xy)
        self.T.init(dets, t)
        for k, tr in enumerate(self.T.tracks):
            tr["hl_votes"] = [dets[k].get("hl_wrist", dets[k]["hl"])]
            tr["hl_front"] = [dets[k].get("hl_front", 0.0)]
        self.inited = True
        return len(dets)

    def vote_hl(self, o, matched, dets):
        for k, j in matched.items():
            d = dets[j]
            if "hl_wrist" in d:
                self.T.tracks[k]["hl_votes"].append(d["hl_wrist"])
            if "hl_front" in d:
                self.T.tracks[k]["hl_front"].append(d["hl_front"])

    def hl_score(self, k):
        tr = self.T.tracks[k]
        w = np.median(tr["hl_votes"]) if tr["hl_votes"] else 0.0
        f = np.median(tr["hl_front"]) if tr.get("hl_front") else 0.0
        return float(max(w, f))

    def update(self, o, t, hl_phase=False):
        st = o.state; tcp = st[:3]; fs = st[6]+st[7]
        holding = 0.012 < fs < 0.07
        if holding and self.held is None and tcp[2] < 0.05:
            d = [np.linalg.norm(tr["xy"]-tcp[:2]) if not tr["done"] or True else 9 for tr in self.T.tracks]
            k = int(np.argmin(d))
            if d[k] < 0.04:
                self.held = k; self.T.tracks[k]["held"] = True
                self.log(f"[trk] t={t} grasped track {k} d={d[k]:.3f}")
        if self.held is not None:
            tr = self.T.tracks[self.held]; tr["xy"] = tcp[:2].copy(); tr["v"] = np.zeros(2)
            if fs > 0.07 or fs < 0.006:
                tr["held"] = False; self.log(f"[trk] t={t} released track {self.held} at {tcp[:2].round(3)} z={tcp[2]:.3f}")
                self.held = None
        dets = fused_detections(o, self.button_xy)
        if self.held is not None:
            dets = [d for d in dets if np.linalg.norm(d["xy"]-tcp[:2]) > 0.03]
        self.T.tcp = tcp[:2].copy()
        matched = self.T.update(dets, t)
        self.last_dets = dets
        if hl_phase:
            self.vote_hl(o, matched, dets)
        self.nobs += 1
        return matched, dets
