"""RouteStick controller v1 (blind: written without any live observation).

Strategy: imitation of the conditioning video.
  phase A  probe     : plus_status / plus_observe, dump formats to /workspace/output
  phase B  find video: search replies + run records on disk for the conditioning-video
                       frame sequence; extract per-frame 8-D EE states (pos, axis-angle, fingers)
  phase C  plan      : waypoints (subsampled path), gripper command per waypoint, stop points
  phase D  replay    : closed-loop pure pursuit along the path, 1 row per call
  phase E  fallback  : no states -> track the gripper in front frames (template matching),
                       lift to 3-D on plane z = current EE z via DLT projection fitted with
                       plus_pixel_to_position, then replay as in D.
Transitions: A -> B -> (states? C -> D : E -> D) -> (not ended & budget? D again once) -> return.
Every phase is wrapped; main never raises.
"""
import glob
import json
import math
import os
import time
import traceback

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

VERSION = "routestick-v1"
OUT = "/workspace/output"
RUNS_ROOT = "/workspace/runtime/autonomous_controller/runs"
WALL_BUDGET_S = 3600.0          # leave >10 min of the 4500 s limit
POS_SCALE = 0.05                # m per unit action
ROT_SCALE = 0.5                 # rad per unit action
LOOKAHEAD_M = 0.010             # pure-pursuit lookahead
VMAX_M = 0.015                  # max commanded translation per step
RMAX_RAD = 0.10                 # max commanded rotation per step
STOP_TOL_M = 0.005              # convergence at stop points
FINAL_TOL_M = 0.006
SUBSAMPLE_M = 0.004             # waypoint spacing
SUBSAMPLE_RAD = 0.05
GRIP_HOLD_STEPS = 12            # steps to actuate gripper at a stop
WAYPOINT_STALL_STEPS = 25       # steps without reaching current waypoint -> skip it
MAX_JUMP_FROM_START_M = 0.6     # safety clamp for fallback targets

_T0 = time.time()
_LOG = None
_STATE = {"ended": False, "complete": False, "steps": 0, "remaining": None, "last_meta": None, "errors": 0}
MAX_CONSEC_ERRORS = 6


# ----------------------------------------------------------------------------- logging
def log(*a):
    global _LOG
    msg = "[%7.1fs] %s" % (time.time() - _T0, " ".join(str(x) for x in a))
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if _LOG is None:
            os.makedirs(OUT, exist_ok=True)
            _LOG = open(os.path.join(OUT, "controller_log.txt"), "a")
        _LOG.write(msg + "\n")
        _LOG.flush()
    except Exception:
        pass


def dump(name, obj, limit=400000):
    try:
        os.makedirs(OUT, exist_ok=True)
        s = obj if isinstance(obj, str) else json.dumps(obj, default=str, indent=1)
        if len(s) > limit:
            s = s[:limit] + "\n...TRUNCATED(%d)" % len(s)
        with open(os.path.join(OUT, name), "w") as f:
            f.write(s)
    except Exception as e:
        log("dump failed", name, e)


def wall_left():
    return WALL_BUDGET_S - (time.time() - _T0)


# ----------------------------------------------------------------------------- reply parsing
def strip_big(obj, depth=0):
    """Copy of a JSON object with long strings shortened (for logging)."""
    if depth > 12:
        return "..."
    if isinstance(obj, dict):
        return {k: strip_big(v, depth + 1) for k, v in list(obj.items())[:200]}
    if isinstance(obj, list):
        out = [strip_big(v, depth + 1) for v in obj[:60]]
        if len(obj) > 60:
            out.append("...(%d items)" % len(obj))
        return out
    if isinstance(obj, str) and len(obj) > 300:
        return obj[:120] + "...(%d chars)" % len(obj)
    return obj


def parse(result):
    meta, images, texts = {}, [], []
    if not isinstance(result, dict):
        return meta, images, texts
    for b in result.get("content", []) or []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            txt = b.get("text", "")
            texts.append(txt)
            if not meta:
                try:
                    j = json.loads(txt)
                    meta = j if isinstance(j, dict) else {"value": j}
                except Exception:
                    pass
        elif t == "image":
            images.append(b)
    sc = result.get("structuredContent")
    if isinstance(sc, dict):
        if not meta:
            meta = sc
        else:
            for k, v in sc.items():
                meta.setdefault(k, v)
    return meta, images, texts


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_numlist(v, n=None):
    return (isinstance(v, (list, tuple)) and len(v) > 0 and all(is_num(x) for x in v)
            and (n is None or len(v) == n))


STATE_NAMES = ("state", "proprio", "proprioception", "proprioceptive_state", "robot_state",
               "agent_state", "ee_state", "eef_state", "state_8d", "observation_state", "proprio_state")
SKIP_NAMES = ("video", "conditioning", "history", "frames", "demo", "reset_frames", "sequence")


def compose_state(d):
    """Dict with separate pos / axis-angle / finger entries -> 8-vector."""
    if not isinstance(d, dict):
        return None
    pos = rot = grip = None
    for k, v in d.items():
        kl = str(k).lower()
        if pos is None and is_numlist(v, 3) and ("pos" in kl or "xyz" in kl or "translation" in kl):
            pos = v
        elif rot is None and is_numlist(v, 3) and ("axis" in kl or "rot" in kl or "orient" in kl or "aa" == kl):
            rot = v
        elif grip is None and ("grip" in kl or "finger" in kl):
            if is_numlist(v, 2):
                grip = v
            elif is_numlist(v, 1) or is_num(v):
                g = v[0] if isinstance(v, (list, tuple)) else v
                grip = [g / 2.0, g / 2.0]
    if pos is not None and rot is not None:
        if grip is None:
            keys = " ".join(str(k).lower() for k in d.keys())
            if not any(t in keys for t in ("ee", "eef", "tcp", "end_effector", "hand")):
                return None
        return list(pos) + list(rot) + list(grip if grip is not None else [0.02, 0.02])
    return None


def state_from(v):
    if is_numlist(v, 8):
        return [float(x) for x in v]
    if is_numlist(v) and len(v) > 8 and len(v) <= 12:
        return None
    if isinstance(v, dict):
        for kk in ("values", "value", "vector", "data", "state"):
            if is_numlist(v.get(kk), 8):
                return [float(x) for x in v[kk]]
        c = compose_state(v)
        if c:
            return c
        for kk, vv in v.items():
            if is_numlist(vv, 8):
                return [float(x) for x in vv]
    return None


ALWAYS_SKIP = ("camera", "calib", "intrinsic", "extrinsic", "layout", "joint", "qpos", "action")


def plausible_state(s):
    if not s or len(s) != 8:
        return False
    if any(abs(x) > 3.0 for x in s[:3]):
        return False
    if any(abs(x) > 7.0 for x in s[3:6]):
        return False
    if any(x < -0.05 or x > 2.0 for x in s[6:8]):
        return False
    return True


def find_state(obj, skip=True, max_depth=5):
    """BFS for the current proprio state, avoiding video/history subtrees when skip."""
    frontier = [obj]
    for _ in range(max_depth):
        nxt = []
        for o in frontier:
            if not isinstance(o, dict):
                continue
            for exact in (True, False):
                for k, v in o.items():
                    kl = str(k).lower()
                    if any(a in kl for a in ALWAYS_SKIP) or "episode" in kl:
                        continue
                    if (kl in STATE_NAMES) if exact else ("state" in kl or "proprio" in kl):
                        st = state_from(v)
                        if st and plausible_state(st):
                            return st
            c = compose_state(o)
            if c and plausible_state(c):
                return c
            for k, v in o.items():
                kl = str(k).lower()
                if any(a in kl for a in ALWAYS_SKIP):
                    continue
                if skip and any(sn in kl for sn in SKIP_NAMES):
                    continue
                if isinstance(v, dict):
                    nxt.append(v)
        frontier = nxt
    return None


def find_key(obj, names, max_depth=6):
    frontier = [obj]
    for _ in range(max_depth):
        nxt = []
        for o in frontier:
            if isinstance(o, dict):
                for k, v in o.items():
                    if str(k).lower() in names:
                        return v
                for v in o.values():
                    if isinstance(v, (dict, list)):
                        nxt.append(v)
            elif isinstance(o, list):
                nxt.extend([x for x in o[:50] if isinstance(x, (dict, list))])
        frontier = nxt
    return None


def update_episode_flags(meta):
    if not isinstance(meta, dict):
        return
    e = find_key(meta, ("episode_ended",))
    if e is True:
        _STATE["ended"] = True
    for name in ("task_complete", "success", "task_success"):
        c = find_key(meta, (name,))
        if c is True:
            _STATE["complete"] = True
            _STATE["ended"] = True if name == "task_complete" else _STATE["ended"]
    lim = find_key(meta, ("episode_limits",))
    if isinstance(lim, dict):
        got = False
        for k, v in lim.items():
            if "remain" in str(k).lower() and "second" not in str(k).lower() and is_num(v):
                _STATE["remaining"] = int(v)
                got = True
                break
        if not got:
            mx = next((v for k, v in lim.items() if is_num(v) and ("max" in str(k).lower() or "limit" in str(k).lower())
                       and "second" not in str(k).lower()), None)
            used = next((v for k, v in lim.items() if is_num(v) and any(t in str(k).lower() for t in
                         ("used", "elapsed", "taken", "current", "step_count", "steps"))
                         and "max" not in str(k).lower() and "limit" not in str(k).lower()), None)
            if mx is not None and used is not None:
                _STATE["remaining"] = int(mx - used)
    if _STATE["remaining"] is None:
        r = find_key(meta, ("remaining_steps", "steps_remaining", "remaining"))
        if is_num(r):
            _STATE["remaining"] = int(r)


# ----------------------------------------------------------------------------- robot I/O
def call(ctx, tool, **kw):
    try:
        res = ctx.call(tool, **kw)
    except Exception as e:
        log("CALL ERROR", tool, repr(e)[:500])
        _STATE["errors"] += 1
        low = str(e).lower()
        if "ended" in low or "no interactive episode" in low or _STATE["errors"] >= MAX_CONSEC_ERRORS:
            log("stopping robot calls (ended or repeated errors)")
            _STATE["ended"] = True
        return None, None, None
    _STATE["errors"] = 0
    meta, imgs, texts = parse(res)
    _STATE["last_meta"] = meta
    update_episode_flags(meta)
    return meta, imgs, texts


def observe(ctx):
    meta, imgs, texts = call(ctx, "plus_observe")
    st = find_state(meta) if meta else None
    return meta, imgs, st


def step(ctx, rows):
    """Send rows, return (state, meta). Fetches state via observe if reply lacks it."""
    if _STATE["ended"]:
        return None, None
    rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
    if _STATE["remaining"] is not None:
        if _STATE["remaining"] <= 0:
            _STATE["ended"] = True
            return None, None
        rows = rows[:max(1, _STATE["remaining"])]
    meta, imgs, texts = call(ctx, "plus_step", actions=rows)
    if _STATE["steps"] == 0 and meta is not None:
        dump("first_step_reply.json", strip_big(meta))
        log("first step reply keys:", list(meta.keys())[:40], "images:", len(imgs or []))
    _STATE["steps"] += len(rows)
    if meta is None:
        return None, None
    if _STATE["remaining"] is not None and find_key(meta, ("episode_limits",)) is None:
        _STATE["remaining"] -= len(rows)
    st = find_state(meta)
    if st is None and not _STATE["ended"]:
        _, _, st = observe(ctx)
    return st, meta


# ----------------------------------------------------------------------------- rotations
def rv2m(r):
    r = np.asarray(r, dtype=float).reshape(3)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def m2rv(R):
    R = np.asarray(R, dtype=float)
    if cv2 is not None:
        v, _ = cv2.Rodrigues(R)
        return v.reshape(3)
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def rot_err(r_target, r_cur):
    """World-frame axis-angle taking current orientation to target."""
    return m2rv(rv2m(r_target) @ rv2m(r_cur).T)


# ----------------------------------------------------------------------------- video discovery
def frame_list_candidates(obj, path="", out=None, depth=0):
    """Find lists that look like per-frame records (dicts or 8-vectors)."""
    if out is None:
        out = []
    if depth > 8:
        return out
    if isinstance(obj, list):
        if len(obj) >= 3:
            if all(is_numlist(x, 8) for x in obj[:5]):
                out.append((path, obj))
            elif all(isinstance(x, dict) for x in obj[:5]):
                out.append((path, obj))
        for i, x in enumerate(obj[:3]):
            if isinstance(x, (dict, list)):
                frame_list_candidates(x, path + "[%d]" % i, out, depth + 1)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                frame_list_candidates(v, path + "." + str(k), out, depth + 1)
    return out


IMG_EXT = (".png", ".jpg", ".jpeg")


def natural_key(p):
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(p))]


def frame_record(x, base_dir):
    """-> dict(state, front, depth, order)"""
    rec = {"state": None, "front": None, "order": None}
    if is_numlist(x, 8):
        rec["state"] = [float(v) for v in x]
        return rec
    if not isinstance(x, dict):
        return rec
    rec["state"] = find_state(x, skip=False, max_depth=3)
    for k in ("step_id", "step", "frame_index", "index", "frame", "t", "timestep", "idx"):
        if is_num(x.get(k)):
            rec["order"] = float(x[k])
            break

    def scan(d, depth=0):
        if depth > 3:
            return
        if isinstance(d, dict):
            for k, v in d.items():
                kl = str(k).lower()
                if isinstance(v, str) and v.lower().endswith(IMG_EXT):
                    if "depth" in kl or "depth" in v.lower():
                        continue
                    if "front" in kl or "front" in v.lower() or "third" in kl or "base" in kl:
                        if rec["front"] is None:
                            rec["front"] = v
                elif isinstance(v, (dict, list)):
                    scan(v, depth + 1)
        elif isinstance(d, list):
            for v in d[:10]:
                if isinstance(v, str) and v.lower().endswith(IMG_EXT) and "front" in v.lower() and "depth" not in v.lower():
                    if rec["front"] is None:
                        rec["front"] = v
                elif isinstance(v, (dict, list)):
                    scan(v, depth + 1)
    scan(x)
    if rec["front"]:
        p = rec["front"]
        cands = [p, os.path.join(base_dir, p), os.path.join("/workspace", p)]
        rec["front"] = next((c for c in cands if os.path.isfile(c)), None)
    return rec


def sequences_from_json(obj, base_dir, source):
    seqs = []
    for path, lst in frame_list_candidates(obj):
        recs = [frame_record(x, base_dir) for x in lst]
        n_state = sum(1 for r in recs if r["state"])
        n_front = sum(1 for r in recs if r["front"])
        if n_state < 3 and n_front < 3:
            continue
        if all(r["order"] is not None for r in recs):
            recs = sorted(recs, key=lambda r: r["order"])
        seqs.append({"source": source + ":" + path, "recs": recs, "n_state": n_state, "n_front": n_front,
                     "base_dir": base_dir})
    return seqs


def manifest_paths_in(obj, out=None, depth=0):
    if out is None:
        out = []
    if depth > 10:
        return out
    if isinstance(obj, dict):
        for v in obj.values():
            manifest_paths_in(v, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:200]:
            manifest_paths_in(v, out, depth + 1)
    elif isinstance(obj, str) and obj.endswith(".json") and len(obj) < 400:
        out.append(obj)
    return out


def load_json_file(p, max_bytes=60_000_000):
    try:
        if os.path.getsize(p) > max_bytes:
            return None
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def discover_sequences(metas):
    seqs = []
    # 1. replies themselves
    for name, m in metas:
        if isinstance(m, dict):
            try:
                seqs += sequences_from_json(m, "/workspace", "reply-" + name)
            except Exception as e:
                log("seq-from-reply error", name, e)
    # 2. json files referenced in replies
    refs = []
    for name, m in metas:
        refs += manifest_paths_in(m)
    # 3. run records on disk
    disk = []
    try:
        disk = sorted(glob.glob(os.path.join(RUNS_ROOT, "*", "frames", "**", "*.json"), recursive=True))
        other = sorted(set(glob.glob(os.path.join(RUNS_ROOT, "*", "**", "*.json"), recursive=True)) - set(disk))
        disk += other[:300]
    except Exception as e:
        log("glob error", e)
    seen = set()
    for p in refs + disk:
        cands = [p, os.path.join("/workspace", p)]
        fp = next((c for c in cands if os.path.isfile(c)), None)
        if not fp or fp in seen:
            continue
        seen.add(fp)
        j = load_json_file(fp)
        if j is None:
            continue
        try:
            s = sequences_from_json(j, os.path.dirname(fp), fp)
            seqs += s
        except Exception as e:
            log("seq-from-file error", fp, e)
    # 4. npy state arrays
    try:
        for p in glob.glob(os.path.join(RUNS_ROOT, "*", "frames", "**", "*.npy"), recursive=True)[:200]:
            try:
                a = np.load(p, allow_pickle=False)
                if a.ndim == 2 and a.shape[1] == 8 and a.shape[0] >= 3:
                    seqs.append({"source": p, "recs": [{"state": list(map(float, r)), "front": None, "order": i}
                                                       for i, r in enumerate(a)],
                                 "n_state": a.shape[0], "n_front": 0, "base_dir": os.path.dirname(p)})
            except Exception:
                pass
    except Exception:
        pass
    # 5. jsonl records (per-line objects; also lines that are themselves frame records)
    try:
        jl = sorted(set(glob.glob(os.path.join(RUNS_ROOT, "*", "*.jsonl")) +
                        glob.glob(os.path.join(RUNS_ROOT, "*", "frames", "**", "*.jsonl"), recursive=True)))
        for p in jl[:40]:
            try:
                if os.path.getsize(p) > 150_000_000:
                    continue
                line_recs = []
                with open(p) as f:
                    for ln, line in enumerate(f):
                        try:
                            o = json.loads(line)
                        except Exception:
                            continue
                        # MCP replies wrap JSON text inside content blocks: unwrap
                        objs = [o]
                        try:
                            for holder in (o.get("result"), o.get("response"), o):
                                if isinstance(holder, dict):
                                    for b in holder.get("content", []) or []:
                                        if isinstance(b, dict) and b.get("type") == "text":
                                            try:
                                                objs.append(json.loads(b.get("text", "")))
                                            except Exception:
                                                pass
                        except Exception:
                            pass
                        for oo in objs:
                            if isinstance(oo, (dict, list)):
                                seqs += sequences_from_json(oo, os.path.dirname(p), "%s#%d" % (p, ln))
                        r = frame_record(o, os.path.dirname(p)) if isinstance(o, dict) else None
                        if r and (r["state"] or r["front"]):
                            line_recs.append(r)
                if len(line_recs) >= 3:
                    seqs.append({"source": p + "#lines", "recs": line_recs,
                                 "n_state": sum(1 for r in line_recs if r["state"]),
                                 "n_front": sum(1 for r in line_recs if r["front"]), "base_dir": os.path.dirname(p)})
            except Exception as e:
                log("jsonl error", p, e)
    except Exception as e:
        log("jsonl scan error", e)
    # 6. image-only sequence directories (no manifest frames found)
    try:
        pngs = glob.glob(os.path.join(RUNS_ROOT, "*", "frames", "**", "*.png"), recursive=True)
        groups = {}
        for p in pngs:
            groups.setdefault(os.path.dirname(p), []).append(p)
        for d, fl in sorted(groups.items()):
            dlow = os.path.basename(d).lower()
            if "depth" in dlow:
                continue
            fr = sorted((p for p in fl if "depth" not in os.path.basename(p).lower() and
                         ("front" in os.path.basename(p).lower() or "front" in dlow)), key=natural_key)
            if len(fr) >= 3:
                seqs.append({"source": "dir:" + d, "recs": [{"state": None, "front": p, "order": i}
                                                            for i, p in enumerate(fr)],
                             "n_state": 0, "n_front": len(fr), "base_dir": d})
    except Exception as e:
        log("png scan error", e)
    return seqs, refs, disk


def list_runs_tree(limit=400):
    lines = []
    try:
        for root, dirs, files in os.walk(RUNS_ROOT):
            lines.append(root + "/  (%d files)" % len(files))
            for f in sorted(files)[:15]:
                try:
                    lines.append("   " + f + "  %d" % os.path.getsize(os.path.join(root, f)))
                except Exception:
                    pass
            if len(lines) > limit:
                break
    except Exception as e:
        lines.append("walk error %r" % e)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- planning
def finger_open_threshold(values):
    vals = [v for v in values if is_num(v)]
    if not vals:
        return 0.034
    mx = max(vals)
    if mx <= 0.06:
        return 0.034          # Panda-like metres, 0.04 per finger fully open
    return 0.85 * mx


def plan_from_states(states, cur):
    S = np.array(states, dtype=float)
    d_end = float(np.linalg.norm(S[-1, :3] - np.array(cur[:3])))
    if d_end > 0.02:
        off = np.array(cur[:3]) - S[-1, :3]
        log("video end differs from current pose by %.3f m -> shifting path by %s" % (d_end, np.round(off, 3).tolist()))
        S[:, :3] += off
    opening = S[:, 6:8].mean(axis=1)
    cur_open = float(np.mean(cur[6:8]))
    thr = finger_open_threshold(list(opening) + [cur_open])
    rng = float(opening.max() - opening.min())
    if rng > 0.006:
        mid = 0.5 * (opening.max() + opening.min())
        G = np.where(opening < mid, 1.0, -1.0)
    else:
        G = np.full(len(S), 1.0 if cur_open < thr else -1.0)
    # Initial command follows the current physical gripper, to avoid dropping a held stick.
    g0 = 1.0 if cur_open < thr else -1.0
    log("gripper: opening range %.4f thr %.4f cur_open %.4f g0 %+.0f changes %d" %
        (rng, thr, cur_open, g0, int(np.sum(G[1:] != G[:-1]))))
    # subsample, keep gripper change points
    keep = [0]
    for i in range(1, len(S)):
        last = S[keep[-1]]
        dp = np.linalg.norm(S[i, :3] - last[:3])
        dr = np.linalg.norm(rot_err(S[i, 3:6], last[3:6]))
        if dp >= SUBSAMPLE_M or dr >= SUBSAMPLE_RAD or G[i] != G[keep[-1]] or i == len(S) - 1:
            keep.append(i)
    P = S[keep, :3]
    R = S[keep, 3:6]
    Gk = G[keep]
    stops = [i for i in range(1, len(keep)) if Gk[i] != Gk[i - 1]] + [len(keep) - 1]
    return {"P": P, "R": R, "G": Gk, "stops": sorted(set(stops)), "g0": g0, "zmin": float(S[:, 2].min()),
            "src_idx": keep}


def resample_path(P, dmax=0.004):
    """Insert points so consecutive waypoints are at most dmax apart (for fallback paths)."""
    out = [P[0]]
    for i in range(1, len(P)):
        d = np.linalg.norm(P[i] - out[-1])
        n = int(math.ceil(d / dmax))
        for j in range(1, n + 1):
            out.append(out[-1] + (P[i] - out[-1]) * (1.0 / (n - j + 1)))
    return np.array(out)


# ----------------------------------------------------------------------------- replay
def replay(ctx, plan, cur, label="replay"):
    P, R, G, stops = plan["P"], plan["R"], plan["G"], plan["stops"]
    zfloor = plan.get("zmin", -1e9) - 0.004
    g = plan["g0"]
    n = len(P)
    idx = 0
    st = cur
    steps = 0
    stall = 0
    best_d = 1e9
    rot_on = True
    rot_hist = []
    t_phase = time.time()
    log("%s: %d waypoints, %d stops, start dist %.3f m" % (label, n, len(stops), np.linalg.norm(P[0] - np.array(cur[:3]))))
    for si, stop in enumerate(stops):
        while not _STATE["ended"]:
            if wall_left() < 60:
                log("wall budget low; abort replay")
                return st
            p = np.array(st[:3])
            # advance along the path (bounded window so loops are not skipped)
            while idx < stop and np.linalg.norm(P[idx] - p) < LOOKAHEAD_M:
                idx += 1
                stall, best_d = 0, 1e9
            if idx < stop:
                w_end = min(stop, idx + 6)
                ds = [np.linalg.norm(P[k] - p) for k in range(idx, w_end + 1)]
                k = int(np.argmin(ds))
                if k > 0 and ds[k] < ds[0] - 0.002:
                    idx = idx + k
                    stall, best_d = 0, 1e9
            tgt = P[idx].copy()
            tgt[2] = max(tgt[2], zfloor)
            err = tgt - p
            d = float(np.linalg.norm(err))
            e_rot = rot_err(R[idx], st[3:6]) if rot_on else np.zeros(3)
            if idx == stop and d < (FINAL_TOL_M if stop == n - 1 else STOP_TOL_M) and np.linalg.norm(e_rot) < 0.08:
                break
            # stall / skip logic
            if d < best_d - 0.0005:
                best_d, stall = d, 0
            else:
                stall += 1
            if stall > WAYPOINT_STALL_STEPS:
                log("%s: stall at wp %d/%d d=%.4f -> skip" % (label, idx, n, d))
                if idx == stop:
                    break
                idx += 1
                stall, best_d = 0, 1e9
                continue
            if idx == stop:
                v = err * 0.7
            else:
                v = err * (VMAX_M / max(d, 1e-9)) if d > VMAX_M else err
            vn = np.linalg.norm(v)
            if vn > VMAX_M:
                v *= VMAX_M / vn
            rr = e_rot * 0.6
            rn = np.linalg.norm(rr)
            if rn > RMAX_RAD:
                rr *= RMAX_RAD / rn
            row = list(v / POS_SCALE) + list(rr / ROT_SCALE) + [g]
            nst, meta = step(ctx, [row])
            steps += 1
            if nst is None:
                if _STATE["ended"]:
                    break
                continue
            # rotation sanity: if rotation error grows steadily, disable rotation control
            if rot_on:
                rot_hist.append(float(np.linalg.norm(rot_err(R[idx], nst[3:6]))))
                if len(rot_hist) > 30 and rot_hist[-1] > 0.6 and rot_hist[-1] > rot_hist[-30] + 0.2:
                    log("%s: rotation error diverging (%.2f) -> rotation control off" % (label, rot_hist[-1]))
                    rot_on = False
            st = nst
            if steps % 20 == 0:
                log("%s: step %d wp %d/%d d=%.4f rot=%.3f pos=%s g=%+.0f rem=%s" %
                    (label, steps, idx, n, d, float(np.linalg.norm(e_rot)), np.round(st[:3], 3).tolist(), g,
                     _STATE["remaining"]))
        if _STATE["ended"]:
            break
        # stop reached
        if stop < n - 1 or G[stop] != g:
            if G[stop] != g:
                g = float(G[stop])
                log("%s: gripper -> %+.0f at wp %d pos=%s" % (label, g, stop, np.round(st[:3], 3).tolist()))
                nst, _ = step(ctx, [[0, 0, 0, 0, 0, 0, g]] * GRIP_HOLD_STEPS)
                steps += GRIP_HOLD_STEPS
                if nst is not None:
                    st = nst
        idx = min(stop + 1, n - 1) if si + 1 < len(stops) else idx
    log("%s: done, %d steps, %.1fs, ended=%s complete=%s" % (label, steps, time.time() - t_phase,
                                                             _STATE["ended"], _STATE["complete"]))
    return st


# ----------------------------------------------------------------------------- fallback: image tracking
def decode_image_block(b):
    try:
        import base64
        raw = base64.b64decode(b.get("data", ""))
        arr = np.frombuffer(raw, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        return im
    except Exception:
        return None


def pick_front_image(imgs, meta):
    """Choose the front RGB image block. Assume order front, wrist (+depth) unless metadata says otherwise."""
    dec = [decode_image_block(b) for b in imgs]
    rgb = [i for i, im in enumerate(dec) if im is not None and im.ndim == 3 and im.dtype == np.uint8]
    if not rgb:
        return None
    return dec[rgb[0]]


def parse_points(meta):
    """Find (u, v, xyz) triples in a plus_pixel_to_position reply."""
    out = []

    def walk(o, depth=0):
        if depth > 6:
            return
        if isinstance(o, dict):
            u, v = o.get("u"), o.get("v")
            xyz = None
            for k in ("position", "world", "xyz", "point", "world_position", "position_m", "world_point"):
                if is_numlist(o.get(k), 3):
                    xyz = o[k]
                    break
                if isinstance(o.get(k), dict):
                    dd = o[k]
                    if all(is_num(dd.get(c)) for c in "xyz"):
                        xyz = [dd["x"], dd["y"], dd["z"]]
                        break
            if is_num(u) and is_num(v) and xyz is not None:
                out.append((float(u), float(v), [float(c) for c in xyz], o))
                return
            for val in o.values():
                walk(val, depth + 1)
        elif isinstance(o, list):
            for val in o:
                walk(val, depth + 1)
    walk(meta)
    return out


def fit_dlt(pts):
    A = []
    for u, v, X, _ in pts:
        Xh = [X[0], X[1], X[2], 1.0]
        A.append([*Xh, 0, 0, 0, 0, *[-u * c for c in Xh]])
        A.append([0, 0, 0, 0, *Xh, *[-v * c for c in Xh]])
    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    Pm = Vt[-1].reshape(3, 4)
    errs = []
    for u, v, X, _ in pts:
        q = Pm @ np.array([*X, 1.0])
        errs.append(math.hypot(q[0] / q[2] - u, q[1] / q[2] - v))
    return Pm, float(np.median(errs)), float(np.max(errs))


def project(Pm, X):
    q = Pm @ np.array([X[0], X[1], X[2], 1.0])
    return q[0] / q[2], q[1] / q[2]


def backproject_z(Pm, u, v, z):
    # Pm [x y z 1]^T ~ [u v 1]: two linear equations in x, y
    a = Pm[0] - u * Pm[2]
    b = Pm[1] - v * Pm[2]
    M = np.array([[a[0], a[1]], [b[0], b[1]]])
    rhs = -np.array([a[2] * z + a[3], b[2] * z + b[3]])
    xy = np.linalg.solve(M, rhs)
    return np.array([xy[0], xy[1], z])


def _mat(v):
    try:
        a = np.array(v, dtype=float)
    except Exception:
        return None
    if a.size == 16:
        return a.reshape(4, 4)
    if a.size == 12:
        return np.vstack([a.reshape(3, 4), [0, 0, 0, 1]])
    if a.size == 9:
        return a.reshape(3, 3)
    return None


def metadata_projections(meta):
    """Candidate 3x4 projections for the front camera from observation calibration metadata."""
    out = []
    cams = []

    def walk(o, path, depth=0):
        if depth > 6:
            return
        if isinstance(o, dict):
            keys = " ".join(str(k).lower() for k in o.keys())
            if "intrinsic" in keys or "fx" in o or " k" in " " + keys:
                cams.append((path, o))
            for k, v in o.items():
                walk(v, path + "." + str(k), depth + 1)
        elif isinstance(o, list):
            for i, v in enumerate(o[:10]):
                walk(v, path + "[%d]" % i, depth + 1)
    walk(meta, "")
    for path, c in cams:
        if "wrist" in path.lower() and "front" not in path.lower():
            continue
        K = None
        for k, v in c.items():
            kl = str(k).lower()
            if "intrinsic" in kl or kl == "k":
                if isinstance(v, dict) and all(is_num(v.get(t)) for t in ("fx", "fy", "cx", "cy")):
                    K = np.array([[v["fx"], 0, v["cx"]], [0, v["fy"], v["cy"]], [0, 0, 1.0]])
                else:
                    m = _mat(v)
                    if m is not None and m.shape == (3, 3):
                        K = m
                    elif m is not None and m.shape == (4, 4):
                        K = m[:3, :3]
        if K is None and all(is_num(c.get(t)) for t in ("fx", "fy", "cx", "cy")):
            K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
        if K is None:
            continue
        for k, v in c.items():
            kl = str(k).lower()
            if not any(t in kl for t in ("extrinsic", "pose", "cam2world", "world2cam", "camera_to_world",
                                          "world_to_camera", "transform", "matrix", "view")):
                continue
            E = _mat(v)
            if E is None or E.shape != (4, 4):
                continue
            for inv in (False, True):
                T = np.linalg.inv(E) if inv else E
                for flip in (False, True):
                    F = np.diag([1.0, -1.0, -1.0, 1.0]) if flip else np.eye(4)
                    Pm = K @ (F @ T)[:3, :]
                    out.append(("%s.%s inv=%d flip=%d" % (path, k, inv, flip), Pm))
    return out


def fallback_plan(ctx, seq, cur, obs_meta, obs_imgs):
    if cv2 is None:
        log("fallback: no cv2")
        return None
    frames = [r["front"] for r in seq["recs"] if r["front"]]
    if len(frames) < 3:
        log("fallback: too few front frames")
        return None
    step_id = find_key(obs_meta, ("step_id", "observation_step_id"))
    if not is_num(step_id):
        step_id = 0
    img = pick_front_image(obs_imgs, obs_meta)
    if img is None:
        log("fallback: no front image in observation")
        return None
    H, W = img.shape[:2]
    pts = []
    grid = [(fu, fv) for fv in np.linspace(0.02, 0.98, 10) for fu in np.linspace(0.02, 0.98, 10)]
    for c0 in range(0, len(grid), 32):
        sel = [{"camera": "front", "u": float(fu * (W - 1)), "v": float(fv * (H - 1))} for fu, fv in grid[c0:c0 + 32]]
        meta, _, _ = call(ctx, "plus_pixel_to_position", observation_step_id=int(step_id), selections=sel,
                          depth_window_radius=0)
        if c0 == 0:
            dump("pixel_to_position_reply.json", strip_big(meta) if meta else {})
        pts += parse_points(meta) if meta else []
    pts = [p for p in pts if all(abs(c) < 5 for c in p[2])]
    log("fallback: %d calibration points" % len(pts))
    if len(pts) < 8:
        return None
    zs = np.array([p[2][2] for p in pts])
    cands = []
    if float(np.std(zs)) > 0.02:
        try:
            Pm, med, mx = fit_dlt(pts)
            cands.append(("dlt", Pm, med))
            log("fallback: DLT reproj median %.2f px max %.2f px (z std %.3f)" % (med, mx, float(np.std(zs))))
        except Exception as e:
            log("dlt error", e)
    else:
        log("fallback: calibration points nearly coplanar (z std %.4f); DLT skipped" % float(np.std(zs)))
    try:
        for name, Pm in metadata_projections(obs_meta):
            errs = []
            for u, v, X, _ in pts:
                q = Pm @ np.array([*X, 1.0])
                errs.append(math.hypot(q[0] / q[2] - u, q[1] / q[2] - v) if q[2] > 1e-6 else 1e9)
            cands.append((name, Pm, float(np.median(errs))))
    except Exception as e:
        log("metadata projection error", e)
    cands.sort(key=lambda c: c[2])
    log("fallback: projection candidates", [(c[0], round(c[2], 2)) for c in cands[:6]])
    if not cands or cands[0][2] > 3.0:
        return None
    Pm = cands[0][1]
    p0 = np.array(cur[:3])
    u0, v0 = project(Pm, p0)
    log("fallback: EE projects to (%.1f, %.1f) in %dx%d" % (u0, v0, W, H))
    if not (5 <= u0 < W - 5 and 5 <= v0 < H - 5):
        return None
    ims = []
    for f in frames:
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (H, W):
            continue
        ims.append(im)
    if len(ims) < 3:
        return None
    cur_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.shape[2] == 3 else img[:, :, :3]
    diff_last = float(np.mean(np.abs(ims[-1].astype(float) - cur_bgr.astype(float))))
    diff_last_rgb = float(np.mean(np.abs(ims[-1].astype(float) - img[:, :, :3].astype(float))))
    log("fallback: last video frame vs current diff bgr %.1f rgb %.1f" % (diff_last, diff_last_rgb))
    half = 14
    def patch(im, u, v):
        u, v = int(round(u)), int(round(v))
        u = min(max(u, half), W - half - 1)
        v = min(max(v, half), H - half - 1)
        return im[v - half:v + half + 1, u - half:u + half + 1]
    track = [(u0, v0, 1.0)]
    fixed_t = patch(ims[-1], u0, v0)
    prev_t = fixed_t
    u, v = u0, v0
    R_s = 28
    for k in range(len(ims) - 2, -1, -1):
        im = ims[k]
        x0, y0 = int(max(0, u - half - R_s)), int(max(0, v - half - R_s))
        x1, y1 = int(min(W, u + half + R_s + 1)), int(min(H, v + half + R_s + 1))
        win = im[y0:y1, x0:x1]
        if win.shape[0] <= 2 * half + 1 or win.shape[1] <= 2 * half + 1:
            track.append((u, v, 0.0))
            continue
        s1 = cv2.matchTemplate(win, fixed_t, cv2.TM_CCOEFF_NORMED)
        s2 = cv2.matchTemplate(win, prev_t, cv2.TM_CCOEFF_NORMED)
        s = 0.4 * s1 + 0.6 * s2
        _, sc, _, loc = cv2.minMaxLoc(s)
        nu, nv = x0 + loc[0] + half, y0 + loc[1] + half
        if sc > 0.3:
            u, v = float(nu), float(nv)
            prev_t = patch(im, u, v)
        track.append((u, v, float(sc)))
    track = track[::-1]
    dump("fallback_track.json", track)
    P = []
    for (uu, vv, sc) in track:
        X = backproject_z(Pm, uu, vv, p0[2])
        if np.linalg.norm(X - p0) > MAX_JUMP_FROM_START_M:
            continue
        P.append(X)
    if len(P) < 3:
        return None
    P = np.array(P)
    # light smoothing
    if len(P) >= 5:
        Ps = P.copy()
        for i in range(1, len(P) - 1):
            Ps[i] = 0.25 * P[i - 1] + 0.5 * P[i] + 0.25 * P[i + 1]
        P = Ps
    P[-1] = p0
    P = resample_path(P, 0.004)
    extent = float(np.max(np.linalg.norm(P - p0, axis=1)))
    log("fallback: path %d pts, max excursion %.3f m" % (len(P), extent))
    if extent < 0.02:
        log("fallback: no motion found")
        return None
    cur_open = float(np.mean(cur[6:8]))
    g0 = 1.0 if cur_open < finger_open_threshold([cur_open]) else -1.0
    R = np.tile(np.array(cur[3:6]), (len(P), 1))
    return {"P": P, "R": R, "G": np.full(len(P), g0), "stops": [len(P) - 1], "g0": g0, "zmin": p0[2] - 0.01}


# ----------------------------------------------------------------------------- main
def choose_sequence(seqs, cur):
    best, best_key = None, None
    for s in seqs:
        states = [r["state"] for r in s["recs"] if r["state"]]
        if len(states) < 3:
            continue
        S = np.array(states)
        ext = float(np.max(np.linalg.norm(S[:, :3] - S[-1, :3], axis=1)))
        d_end = float(np.linalg.norm(S[-1, :3] - np.array(cur[:3]))) if cur else 1.0
        src = s["source"].lower()
        name_bonus = any(t in src for t in ("reset", "condition", "video", "demo"))
        key = (d_end < 0.03, ext > 0.03, name_bonus, len(states))
        log("candidate seq %s: %d states, extent %.3f, end-to-current %.3f, key %s" %
            (s["source"][-120:], len(states), ext, d_end, key))
        if best_key is None or key > best_key:
            best, best_key = s, key
    return best


def main(ctx):
    log("controller", VERSION, "start")
    try:
        _main(ctx)
    except BaseException as e:  # never let anything escape
        log("FATAL (caught)", repr(e))
        log(traceback.format_exc())
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            pass
    log("controller exit; steps=%d ended=%s complete=%s" % (_STATE["steps"], _STATE["ended"], _STATE["complete"]))
    try:
        if _LOG:
            _LOG.flush()
    except Exception:
        pass


def _main(ctx):
    metas = []
    # ---- phase A: probe
    st_meta, _, st_texts = call(ctx, "plus_status")
    if st_meta is not None:
        dump("plus_status.json", st_meta)
        metas.append(("plus_status", st_meta))
        log("plus_status keys:", list(st_meta.keys())[:40])
        instr = find_key(st_meta, ("instruction", "task_instruction", "language_instruction"))
        log("instruction:", instr)
    obs_res = None
    try:
        obs_res = ctx.call("plus_observe")
    except Exception as e:
        log("observe error", repr(e)[:300])
    obs_meta, obs_imgs, _ = parse(obs_res) if obs_res else ({}, [], [])
    update_episode_flags(obs_meta)
    cur = find_state(obs_meta)
    metas.append(("plus_observe", obs_meta))
    dump("observe_meta.json", strip_big(obs_meta))
    log("observe keys:", list(obs_meta.keys())[:40], "images:", len(obs_imgs),
        [(b.get("mimeType"), len(b.get("data", ""))) for b in obs_imgs][:8])
    log("current state:", cur)
    try:
        for i, b in enumerate(obs_imgs[:6]):
            import base64
            ext = ".png" if "png" in str(b.get("mimeType", "")) else ".jpg"
            with open(os.path.join(OUT, "obs0_img%d%s" % (i, ext)), "wb") as f:
                f.write(base64.b64decode(b.get("data", "")))
    except Exception as e:
        log("save image error", e)
    if cur is None:
        log("no state in observation; trying one zero step to read state")
        cur, _ = step(ctx, [[0, 0, 0, 0, 0, 0, 1.0]])
        # NOTE: +1 (close) is the safe default if a stick is held.
    if cur is None:
        log("cannot read robot state; giving up")
        return
    log("episode remaining steps:", _STATE["remaining"])

    # ---- phase B: discover the conditioning video
    tree = list_runs_tree()
    dump("runs_tree.txt", tree)
    log("runs tree (head):\n" + tree[:3000])
    seqs, refs, disk = discover_sequences(metas)
    log("json refs in replies:", refs[:20])
    log("json files on disk:", len(disk), disk[:10])
    for s in seqs:
        log("sequence %s: %d recs, %d states, %d fronts" % (s["source"][-140:], len(s["recs"]), s["n_state"],
                                                          s["n_front"]))
    # copy small manifests for post-mortem
    try:
        for i, p in enumerate(disk[:6]):
            with open(p) as f:
                dump("manifest_copy_%d.json" % i, f.read(), limit=200000)
    except Exception:
        pass

    plan = None
    best = choose_sequence(seqs, cur)
    if best is not None:
        states = [r["state"] for r in best["recs"] if r["state"]]
        log("using state sequence", best["source"][-160:], "n=%d" % len(states))
        dump("video_states.json", states)
        try:
            plan = plan_from_states(states, cur)
            log("plan: %d waypoints from %d states, zmin %.3f" % (len(plan["P"]), len(states), plan["zmin"]))
        except Exception as e:
            log("plan error", repr(e), traceback.format_exc())
            plan = None
    if plan is None:
        img_seqs = sorted([s for s in seqs if s["n_front"] >= 3], key=lambda s: s["n_front"], reverse=True)
        for s in img_seqs[:2]:
            try:
                log("fallback with image sequence", s["source"][-140:])
                plan = fallback_plan(ctx, s, cur, obs_meta, obs_imgs)
            except Exception as e:
                log("fallback error", repr(e), traceback.format_exc())
                plan = None
            if plan is not None:
                break
    if plan is None:
        log("no usable conditioning video found; holding")
        return
    try:
        dump("plan.json", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in plan.items()})
    except Exception:
        pass

    # ---- phase D: replay (up to two passes)
    st = cur
    for attempt in range(2):
        if _STATE["ended"] or wall_left() < 120:
            break
        if attempt > 0:
            if _STATE["remaining"] is not None and _STATE["remaining"] < 0.6 * len(plan["P"]) + 30:
                log("not enough steps for second pass")
                break
            _, _, st2 = observe(ctx)
            st = st2 or st
            plan["g0"] = 1.0 if float(np.mean(st[6:8])) < finger_open_threshold([float(np.mean(st[6:8]))]) else -1.0
        st = replay(ctx, plan, st, label="replay%d" % attempt) or st
        if not _STATE["ended"]:
            # brief settle so a success check at rest can fire
            nst, _ = step(ctx, [[0, 0, 0, 0, 0, 0, plan["G"][-1]]] * 10)
            st = nst or st
        log("after pass %d: ended=%s complete=%s remaining=%s" % (attempt, _STATE["ended"], _STATE["complete"],
                                                                 _STATE["remaining"]))
    try:
        if not _STATE["ended"]:
            meta, imgs, _ = call(ctx, "plus_observe")
            for i, b in enumerate(imgs[:2]):
                import base64
                with open(os.path.join(OUT, "obs_end_img%d.png" % i), "wb") as f:
                    f.write(base64.b64decode(b.get("data", "")))
            dump("observe_end_meta.json", strip_big(meta or {}))
    except Exception:
        pass
