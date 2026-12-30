"""Defensive parsing of MCP tool replies whose exact JSON layout was never observed live.

Every function returns None instead of raising when it cannot find what it looks for.
"""
import json
import math

import numpy as np


def reply_json(reply):
    """All JSON payloads in a tools/call result: structuredContent and parsable text blocks."""
    out = []
    if not isinstance(reply, dict):
        return out
    sc = reply.get("structuredContent")
    if isinstance(sc, (dict, list)):
        out.append(sc)
    for block in reply.get("content", []) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            txt = block.get("text", "")
            try:
                out.append(json.loads(txt))
            except Exception:
                pass
    return out


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        if len(obj) <= 64 and not all(_isnum(x) for x in obj):
            for i, v in enumerate(obj):
                yield from walk(v, path + (i,))


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def numlists(obj):
    """(path, list of floats) for every flat numeric list (length 1..64)."""
    res = []
    for p, v in walk(obj):
        if isinstance(v, list) and 0 < len(v) <= 64 and all(_isnum(x) for x in v):
            res.append((p, [float(x) for x in v]))
    return res


def find_key(objs, names, want=None):
    """First value whose key (lower-case) is in names (optionally of type want)."""
    names = {n.lower() for n in names}
    for obj in objs:
        for p, v in walk(obj):
            if p and isinstance(p[-1], str) and p[-1].lower() in names:
                if want is None or isinstance(v, want):
                    return v
    return None


def find_bool(objs, names):
    v = find_key(objs, names)
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.lower() in ("true", "1", "yes")
    return None


def get_path(obj, path):
    try:
        for k in path:
            obj = obj[k]
        return obj
    except Exception:
        return None


# ---------------------------------------------------------------- rotation helpers
def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_rotvec(R):
    R = np.asarray(R, float)
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    if th > math.pi - 1e-4:
        # near pi: axis from the largest diagonal element
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        ax = A[:, i] / math.sqrt(max(A[i, i], 1e-12))
        return ax * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def rot_dist(r1, r2):
    R = rotvec_to_mat(r1) @ rotvec_to_mat(r2).T
    return float(np.linalg.norm(mat_to_rotvec(R)))


# ---------------------------------------------------------------- robot state
class StateFinder:
    """Locate the 8-D proprio state (pos3, rotvec3, fingers2) in replies.

    The layout is discovered by matching the known start pose, then the found path is
    reused; if it disappears or jumps, it is rediscovered against the last state.
    """

    def __init__(self, ref_pose, log=print):
        self.ref = np.asarray(ref_pose, float)  # 8-vector
        self.path = None       # (payload_index, path) for an 8-list
        self.split = None      # (pos_path, rot_path, fing_path)
        self.log = log

    def _score(self, v, ref):
        v = np.asarray(v, float)
        dp = np.linalg.norm(v[:3] - ref[:3])
        dr = rot_dist(v[3:6], ref[3:6])
        return dp + 0.2 * dr

    def _candidates(self, objs):
        cands = []
        for i, obj in enumerate(objs):
            nl = numlists(obj)
            for p, v in nl:
                if len(v) == 8:
                    cands.append(((i, p, None, None), np.array(v)))
            # split layout: pos3 + rot3 (+ fingers2)
            pos = [(p, v) for p, v in nl if len(v) == 3 and _keyhas(p, ("pos", "xyz", "position", "translation"))]
            rot = [(p, v) for p, v in nl if len(v) == 3 and _keyhas(p, ("axis", "rot", "ori", "aa", "angle"))]
            fin = [(p, v) for p, v in nl if len(v) == 2 and _keyhas(p, ("grip", "finger", "qpos", "jaw"))]
            for pp, pv in pos[:4]:
                for rp, rv in rot[:4]:
                    fv = fin[0][1] if fin else [0.04, -0.04]
                    fp = fin[0][0] if fin else None
                    cands.append(((i, pp, rp, fp), np.array(pv + rv + list(fv))))
            # 7-list or 6-list (pose without / with one finger value)
            for p, v in nl:
                if len(v) in (6, 7) and _keyhas(p, ("state", "proprio", "eef", "ee", "tcp", "pose")):
                    fv = [0.04, -0.04] if len(v) == 6 else [v[6] / 2, -v[6] / 2]
                    cands.append(((i, p, "6", None), np.array(v[:6] + fv)))
        return cands

    def find(self, reply, ref=None, tol=0.12):
        objs = reply_json(reply)
        ref = self.ref if ref is None else np.asarray(ref, float)
        if self.path is not None:
            v = self._extract(objs, self.path)
            if v is not None and self._score(v, ref) < tol:
                return v
        best = None
        for key, v in self._candidates(objs):
            if not np.all(np.isfinite(v)):
                continue
            s = self._score(v, ref)
            if best is None or s < best[0]:
                best = (s, key, v)
        if best is not None and best[0] < tol:
            if best[1] != self.path:
                self.log(f"state layout: {best[1]} score {best[0]:.4f}")
            self.path = best[1]
            return best[2]
        return None

    def _extract(self, objs, key):
        i, p, rp, fp = key
        if i >= len(objs):
            return None
        if rp is None:
            v = get_path(objs[i], p)
            if isinstance(v, list) and len(v) == 8 and all(_isnum(x) for x in v):
                return np.array(v, float)
            return None
        if rp == "6":
            v = get_path(objs[i], p)
            if isinstance(v, list) and len(v) in (6, 7) and all(_isnum(x) for x in v):
                fv = [0.04, -0.04] if len(v) == 6 else [v[6] / 2, -v[6] / 2]
                return np.array(list(v[:6]) + fv, float)
            return None
        pv, rv = get_path(objs[i], p), get_path(objs[i], rp)
        fv = get_path(objs[i], fp) if fp else [0.04, -0.04]
        try:
            return np.array(list(pv) + list(rv) + list(fv), float)
        except Exception:
            return None


def _keyhas(path, subs):
    for k in reversed(path):
        if isinstance(k, str):
            kl = k.lower()
            return any(s in kl for s in subs)
    return False


def episode_flags(reply):
    objs = reply_json(reply)
    ended = find_bool(objs, ["episode_ended"])
    complete = find_bool(objs, ["task_complete"])
    return bool(ended), bool(complete)


def remaining_steps(reply):
    objs = reply_json(reply)
    lim = find_key(objs, ["episode_limits"])
    cand = []
    if isinstance(lim, dict):
        for k, v in lim.items():
            kl = k.lower()
            if "remain" in kl and _isnum(v):
                cand.append(float(v))
    if not cand:
        v = find_key(objs, ["remaining_steps", "steps_remaining", "remaining"])
        if _isnum(v):
            cand.append(float(v))
    return min(cand) if cand else None


def step_id(reply):
    objs = reply_json(reply)
    for names in (["step_id"], ["observation_step_id"], ["step"]):
        v = find_key(objs, names)
        if _isnum(v):
            return int(v)
    return None


def parse_points(reply, selections):
    """World points for each selection (list of (cam,u,v)); None where unavailable."""
    objs = reply_json(reply)
    n = len(selections)
    # 1) dicts carrying u and v
    found = {}
    for obj in objs:
        for p, v in walk(obj):
            if isinstance(v, dict) and "u" in v and "v" in v:
                pt = None
                for kk, vv in v.items():
                    if kk in ("u", "v"):
                        continue
                    if isinstance(vv, list) and len(vv) == 3 and all(_isnum(x) for x in vv):
                        pt = [float(x) for x in vv]
                        if any(s in kk.lower() for s in ("world", "pos", "point", "xyz")):
                            break
                    if isinstance(vv, dict) and all(c in vv for c in "xyz"):
                        try:
                            pt = [float(vv["x"]), float(vv["y"]), float(vv["z"])]
                        except Exception:
                            pass
                if pt is None and all(c in v for c in "xyz") and all(_isnum(v[c]) for c in "xyz"):
                    pt = [float(v["x"]), float(v["y"]), float(v["z"])]
                valid = v.get("valid", True)
                cam = v.get("camera")
                try:
                    key = (round(float(v["u"])), round(float(v["v"])), cam)
                except Exception:
                    continue
                found[key] = pt if valid is not False else None
    if found:
        out = []
        for cam, u, vv in selections:
            key = (round(u), round(vv), cam)
            if key in found:
                out.append(found[key])
            else:
                out.append(found.get((round(u), round(vv), None)))
        if sum(p is not None for p in out) > 0:
            return out
    # 2) ordered list of n entries (lists of 3 or nulls)
    for obj in objs:
        for p, v in walk(obj):
            if isinstance(v, list) and len(v) == n and all(
                    (x is None) or (isinstance(x, list) and len(x) == 3) for x in v):
                out = []
                for x in v:
                    if x is None or not all(_isnum(c) for c in x):
                        out.append(None)
                    else:
                        out.append([float(c) for c in x])
                return out
    # 3) all 3-lists in order
    for obj in objs:
        tri = [v for p, v in numlists(obj) if len(v) == 3]
        if len(tri) == n:
            return tri
    return [None] * n
