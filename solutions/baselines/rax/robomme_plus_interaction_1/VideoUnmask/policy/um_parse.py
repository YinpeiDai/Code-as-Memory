"""Defensive parsing of MCP replies whose exact layout was never observed before freezing.

Every function here tolerates unknown layouts and returns None/empty instead of raising.
"""
import base64
import io
import json
import math
from collections import deque

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def is_numlist(v, n=None):
    if not isinstance(v, (list, tuple)) or not v:
        return False
    if n is not None and len(v) != n:
        return False
    return all(is_num(x) for x in v)


def bfs(obj, max_nodes=200000):
    """Yield (path, value) breadth-first so shallow keys come first."""
    q = deque([((), obj)])
    n = 0
    while q and n < max_nodes:
        path, v = q.popleft()
        n += 1
        yield path, v
        if isinstance(v, dict):
            for k, c in v.items():
                q.append((path + (k,), c))
        elif isinstance(v, (list, tuple)) and len(v) <= 5000 and not is_numlist(v):
            for i, c in enumerate(v):
                q.append((path + (i,), c))


def key_of(path):
    for p in reversed(path):
        if isinstance(p, str):
            return p.lower()
    return ""


def path_str(path):
    return "/".join(str(p) for p in path).lower()


def reply_meta(reply):
    """JSON metadata of the first text block (merged with later JSON text blocks)."""
    meta = {}
    texts = []
    try:
        for b in reply.get("content", []) or []:
            if isinstance(b, dict) and b.get("type") == "text":
                texts.append(b.get("text", ""))
    except Exception:
        pass
    for i, t in enumerate(texts):
        try:
            d = json.loads(t)
        except Exception:
            d = {"_text%d" % i: t}
        if isinstance(d, dict):
            for k, v in d.items():
                if k not in meta:
                    meta[k] = v
        else:
            meta["_json%d" % i] = d
    try:
        sc = reply.get("structuredContent")
        if isinstance(sc, dict):
            for k, v in sc.items():
                meta.setdefault(k, v)
    except Exception:
        pass
    return meta


def reply_images(reply):
    """List of (block_index, PIL.Image) for every decodable image block, in order."""
    out = []
    if Image is None:
        return out
    try:
        blocks = reply.get("content", []) or []
    except Exception:
        return out
    for i, b in enumerate(blocks):
        try:
            if not isinstance(b, dict):
                continue
            data = None
            if b.get("type") == "image" and b.get("data"):
                data = b["data"]
            elif b.get("type") == "resource" and isinstance(b.get("resource"), dict):
                r = b["resource"]
                if str(r.get("mimeType", "")).startswith("image/") and r.get("blob"):
                    data = r["blob"]
            if data is None:
                continue
            img = Image.open(io.BytesIO(base64.b64decode(data)))
            img.load()
            out.append((i, img))
        except Exception:
            continue
    return out


def strip_images(meta, limit=400):
    """Copy of meta with long strings shortened (for logging)."""
    def rec(v, depth=0):
        if depth > 12:
            return "..."
        if isinstance(v, dict):
            return {k: rec(c, depth + 1) for k, c in v.items()}
        if isinstance(v, list):
            if len(v) > 60:
                return [rec(c, depth + 1) for c in v[:60]] + ["...(%d items)" % len(v)]
            return [rec(c, depth + 1) for c in v]
        if isinstance(v, str) and len(v) > limit:
            return v[:limit] + "...(%d chars)" % len(v)
        return v
    return rec(meta)


def find_first(meta, names, pred=None):
    names = [n.lower() for n in names]
    for path, v in bfs(meta):
        k = key_of(path) if path and isinstance(path[-1], str) else None
        if k is None:
            continue
        if k in names and (pred is None or pred(v)):
            return v
    return None


def find_bool(meta, names):
    v = find_first(meta, names, lambda x: isinstance(x, bool))
    return bool(v) if v is not None else False


def find_instruction(meta):
    for names in (["instruction", "language_instruction", "task_instruction", "lang", "language", "prompt"],
                  ["task_description", "description", "goal", "task"]):
        v = find_first(meta, names, lambda x: isinstance(x, str) and len(x) > 3)
        if v:
            return v
    return ""


def find_step_id(meta):
    for names in (["step_id", "observation_step_id", "obs_step_id"], ["step", "step_index", "t"]):
        v = find_first(meta, names, lambda x: isinstance(x, int) and not isinstance(x, bool))
        if v is not None:
            return v
    return None


def _state_from_dict(d):
    pos = rot = grip = None
    for k, v in d.items():
        kl = str(k).lower()
        if pos is None and is_numlist(v, 3) and ("pos" in kl or "xyz" in kl or "translation" in kl):
            pos = list(map(float, v))
        elif rot is None and is_numlist(v, 3) and ("axis" in kl or "rot" in kl or "orient" in kl or "aa" == kl):
            rot = list(map(float, v))
        elif grip is None and ("grip" in kl or "finger" in kl):
            if is_numlist(v):
                grip = list(map(float, v))
            elif is_num(v):
                grip = [float(v)]
    if pos is not None:
        return {"pos": pos, "rot": rot, "grip": grip}
    return None


STATE_LAYOUT = None  # optional index map {'pos':[i,j,k],'rot':[..],'grip':[..]} from plus_status


def layout_indices(meta):
    """Index map from an 8-name state layout (list of strings) if one is present and unambiguous."""
    for path, v in bfs(meta):
        if isinstance(v, list) and len(v) == 8 and all(isinstance(e, (str, dict)) for e in v):
            ps = path_str(path)
            if "state" not in ps and "proprio" not in ps:
                continue
            names = [(e if isinstance(e, str) else json.dumps(e)).lower() for e in v]
            pos, rot, grip = [], [], []
            for i, n in enumerate(names):
                if any(t in n for t in ("grip", "finger")):
                    grip.append(i)
                elif any(t in n for t in ("rot", "axis", "aa", "orient", "angle", "rx", "ry", "rz")):
                    rot.append(i)
                elif any(t in n for t in ("pos", "x", "y", "z", "trans")):
                    pos.append(i)
            if len(pos) == 3 and len(rot) == 3 and len(grip) == 2:
                return {"pos": pos, "rot": rot, "grip": grip, "names": names}
    return None


def _split8(v):
    v = list(map(float, v))
    L = STATE_LAYOUT
    if L:
        return {"pos": [v[i] for i in L["pos"]], "rot": [v[i] for i in L["rot"]], "grip": [v[i] for i in L["grip"]]}
    return {"pos": v[0:3], "rot": v[3:6], "grip": v[6:8]}


def extract_state(meta):
    """Return {'pos':[3], 'rot':[3] or None, 'grip':[..] or None} or None."""
    # 1. explicit 8-vector under a state-like key
    for path, v in bfs(meta):
        if is_numlist(v, 8):
            ps = path_str(path)
            if ("state" in ps or "proprio" in ps) and "layout" not in ps and "action" not in ps:
                return _split8(v)
    # 2. dict-form state
    for path, v in bfs(meta):
        if isinstance(v, dict):
            ps = path_str(path)
            if ("state" in ps or "proprio" in ps or "ee" in ps or "tcp" in ps) and "layout" not in ps:
                s = _state_from_dict(v)
                if s:
                    return s
    for path, v in bfs(meta):
        if isinstance(v, dict):
            s = _state_from_dict(v)
            if s and "layout" not in path_str(path) and "target" not in path_str(path):
                return s
    # 3. any 8-vector
    for path, v in bfs(meta):
        if is_numlist(v, 8):
            ps = path_str(path)
            if "layout" in ps or "action" in ps:
                continue
            return _split8(v)
    return None


def parse_points(meta, n):
    """Parse plus_pixel_to_position reply into a list of n entries ([x,y,z] or None)."""
    # find a list of length n whose items are dicts or 3-lists
    best = None
    for path, v in bfs(meta):
        if isinstance(v, list) and len(v) == n and all(isinstance(e, (dict, list)) or e is None for e in v):
            best = v
            break
    if best is None:
        if n == 1:
            for path, v in bfs(meta):
                if is_numlist(v, 3):
                    return [list(map(float, v))]
        return [None] * n
    out = []
    for e in best:
        out.append(_point_of(e))
    return out


def _point_of(e):
    if e is None:
        return None
    if is_numlist(e, 3):
        return list(map(float, e))
    if isinstance(e, dict):
        valid = e.get("valid", True)
        if valid is False:
            return None
        pref = ["position", "world", "world_position", "point", "xyz", "position_m", "world_xyz", "p"]
        for k in pref:
            if k in e and is_numlist(e[k], 3):
                return list(map(float, e[k]))
        for k, v in e.items():
            kl = str(k).lower()
            if is_numlist(v, 3) and ("pos" in kl or "world" in kl or "point" in kl or "xyz" in kl):
                return list(map(float, v))
        if all(k in e for k in ("x", "y", "z")) and all(is_num(e[k]) for k in ("x", "y", "z")):
            return [float(e["x"]), float(e["y"]), float(e["z"])]
        for k, v in e.items():
            if isinstance(v, dict):
                p = _point_of(v)
                if p is not None:
                    return p
        for k, v in e.items():
            if is_numlist(v, 3) and "pixel" not in str(k).lower() and "cam" not in str(k).lower():
                return list(map(float, v))
    return None


def find_remaining_steps(meta):
    lim = find_first(meta, ["episode_limits", "limits"], lambda x: isinstance(x, dict))
    src = lim if isinstance(lim, dict) else meta
    for path, v in bfs(src):
        k = key_of(path)
        if is_num(v) and "remaining" in k and "step" in k:
            return int(v)
    for path, v in bfs(src):
        k = key_of(path)
        if is_num(v) and "remaining" in k and "second" not in k and "time" not in k:
            return int(v)
    return None
