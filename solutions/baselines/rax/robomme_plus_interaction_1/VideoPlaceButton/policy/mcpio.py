"""Generic MCP reply parsing and a robot wrapper (format-agnostic, defensive)."""
import base64, io, json, math, re, time, traceback
import numpy as np

T0 = time.time()


def log(*a):
    try:
        print("[%7.1fs] " % (time.time() - T0) + " ".join(str(x) for x in a), flush=True)
    except Exception:
        pass


class EpisodeEnded(Exception):
    pass


def walk(obj, path=()):
    """Yield (path, key, value) for all nested dict items / list items."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k, v
            yield from walk(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield path, i, v
            yield from walk(v, path + (i,))


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num_list(v, n=None):
    if isinstance(v, (list, tuple)) and v and all(is_num(x) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def find_first(meta, keys, typ=None):
    keys = [k.lower() for k in keys]
    for want in keys:
        for _, k, v in walk(meta):
            if isinstance(k, str) and k.lower() == want:
                if typ is None or isinstance(v, typ):
                    if typ is int and isinstance(v, bool):
                        continue
                    return v
    return None


def short(obj, n=1500):
    try:
        s = json.dumps(obj, default=str)
    except Exception:
        s = str(obj)
    return s if len(s) <= n else s[:n] + "...(%d chars)" % len(s)


def strip_big(obj, depth=0):
    """Copy of json with long strings/lists truncated, for logging."""
    if depth > 8:
        return "..."
    if isinstance(obj, dict):
        return {k: strip_big(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > 24:
            return [strip_big(x, depth + 1) for x in obj[:12]] + ["...%d items" % len(obj)]
        return [strip_big(x, depth + 1) for x in obj]
    if isinstance(obj, str) and len(obj) > 300:
        return obj[:120] + "...(%d chars)" % len(obj)
    return obj


def decode_image(data_b64):
    from PIL import Image
    raw = base64.b64decode(data_b64)
    im = Image.open(io.BytesIO(raw))
    im.load()
    mode = im.mode
    if mode in ("RGB", "RGBA", "P", "LA"):
        arr = np.array(im.convert("RGB"))
        return "rgb", arr, mode
    arr = np.array(im)
    return "depth", arr, mode


def parse_reply(res):
    """Return (meta dict, list of image dicts)."""
    meta = {}
    images = []
    content = res.get("content", []) if isinstance(res, dict) else []
    texts = []
    last_text = ""
    for i, b in enumerate(content):
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            txt = b.get("text", "")
            texts.append(txt)
            last_text = txt
            if not meta:
                try:
                    j = json.loads(txt)
                    if isinstance(j, dict):
                        meta = j
                except Exception:
                    pass
        elif t == "image":
            info = {"index": i, "mime": b.get("mimeType"), "label": last_text[-200:] if last_text and len(last_text) < 400 else "",
                    "block_meta": {k: v for k, v in b.items() if k not in ("data", "type")}}
            try:
                kind, arr, mode = decode_image(b.get("data", ""))
                info.update(kind=kind, arr=arr, mode=mode)
            except Exception as e:
                info.update(kind="bad", err=str(e))
            images.append(info)
        elif t == "resource":
            r = b.get("resource", {})
            info = {"index": i, "mime": r.get("mimeType"), "label": str(r.get("uri", "")), "block_meta": {k: v for k, v in r.items() if k not in ("blob", "text")}}
            if r.get("blob"):
                try:
                    kind, arr, mode = decode_image(r["blob"])
                    info.update(kind=kind, arr=arr, mode=mode)
                except Exception as e:
                    info.update(kind="bad", err=str(e))
                images.append(info)
    sc = res.get("structuredContent") if isinstance(res, dict) else None
    if isinstance(sc, dict):
        for k, v in sc.items():
            meta.setdefault(k, v)
    if not meta and texts:
        meta = {"_texts": texts}
    return meta, images


def camera_names_from_meta(meta):
    """Try to find the ordered list of camera names for image blocks."""
    for _, k, v in walk(meta):
        if isinstance(k, str) and k.lower() in ("cameras", "camera_order", "image_order", "images", "attachments"):
            if isinstance(v, list) and v:
                names = []
                for x in v:
                    if isinstance(x, str):
                        names.append(x)
                    elif isinstance(x, dict):
                        nm = x.get("camera") or x.get("name") or x.get("uid") or x.get("id")
                        kind = str(x.get("kind") or x.get("type") or x.get("modality") or "")
                        names.append((str(nm) if nm else None, kind))
                if names:
                    return names
    return None


def assign_cameras(meta, images):
    rgb, depth = {}, {}
    rgbs = [im for im in images if im.get("kind") == "rgb"]
    deps = [im for im in images if im.get("kind") == "depth"]

    def label_of(im):
        s = (str(im.get("label", "")) + " " + short(im.get("block_meta", {}), 400)).lower()
        if "wrist" in s or "hand" in s:
            return "wrist"
        if "front" in s or "base" in s or "third" in s:
            return "front"
        return None

    for group, out in ((rgbs, rgb), (deps, depth)):
        labs = [label_of(im) for im in group]
        if len(set(l for l in labs if l)) == len([l for l in labs if l]) and all(labs):
            for im, l in zip(group, labs):
                out[l] = im["arr"]
        else:
            order = ["front", "wrist"]
            for i, im in enumerate(group):
                if i < len(order):
                    out[order[i]] = im["arr"]
    return rgb, depth


class Obs:
    pass


def extract_state(meta):
    best = None
    for path, k, v in walk(meta):
        if isinstance(k, str):
            kl = k.lower()
            lst = num_list(v, 8)
            if lst and ("state" in kl or "proprio" in kl or "robot" in kl or "qpos" not in kl):
                if "state" in kl or "proprio" in kl:
                    return np.array(lst)
                if best is None:
                    best = np.array(lst)
    if best is not None:
        return best
    # dict-style
    pos = aa = fing = None
    for path, k, v in walk(meta):
        if not isinstance(k, str):
            continue
        kl = k.lower()
        l3 = num_list(v, 3)
        if l3 and pos is None and ("pos" in kl or "xyz" in kl or "translation" in kl) and "pixel" not in kl:
            pos = l3
        elif l3 and aa is None and ("axis" in kl or "rot" in kl or "ori" in kl):
            aa = l3
        l2 = num_list(v, 2)
        if l2 and fing is None and ("grip" in kl or "finger" in kl):
            fing = l2
    if pos is not None:
        return np.array(pos + (aa or [math.pi, 0.0, 0.0]) + (fing or [0.04, 0.04]))
    return None


def parse_obs(meta, images):
    o = Obs()
    o.meta = meta
    o.images_info = [{k: v for k, v in im.items() if k != "arr"} | ({"shape": list(im["arr"].shape), "dtype": str(im["arr"].dtype)} if "arr" in im else {}) for im in images]
    o.rgb, o.depth = assign_cameras(meta, images)
    sid = find_first(meta, ["step_id", "observation_step_id", "obs_step_id"], int)
    o.step_id = sid
    o.state = extract_state(meta)
    o.ended = bool(find_first(meta, ["episode_ended"], bool) or False)
    tc = find_first(meta, ["task_complete"], bool)
    o.has_complete_field = tc is not None
    o.complete = bool(tc) if tc is not None else False
    ins = find_first(meta, ["instruction", "task_instruction", "language_instruction", "lang"], str)
    o.instruction = ins
    o.limits = find_first(meta, ["episode_limits"])
    return o


def remaining_steps(limits):
    if not isinstance(limits, dict):
        return None
    for k, v in limits.items():
        if isinstance(k, str) and "remain" in k.lower() and is_num(v):
            return int(v)
    for _, k, v in walk(limits):
        if isinstance(k, str) and "remain" in k.lower() and is_num(v):
            return int(v)
    return None


def extract_points(meta, n):
    """Find list of n results in pixel_to_position reply; return list of xyz or None."""
    cands = []
    for _, k, v in walk(meta):
        if isinstance(v, list) and len(v) == n and all(isinstance(x, (dict, list)) for x in v):
            cands.append(v)
    if not cands and n == 1:
        cands = [[meta]]
    pref = ("position", "world", "world_position", "point", "xyz", "position_m", "world_point", "world_xyz")
    for lst in cands:
        out = []
        good = 0
        for x in lst:
            p = None
            if isinstance(x, list):
                p = num_list(x, 3)
            elif isinstance(x, dict):
                for key in pref:
                    if key in x and num_list(x[key], 3):
                        p = num_list(x[key], 3)
                        break
                if p is None:
                    for kk, vv in x.items():
                        if isinstance(kk, str) and "pixel" not in kk.lower() and "uv" not in kk.lower() and num_list(vv, 3):
                            p = num_list(vv, 3)
                            break
                if p is None:
                    for _, kk, vv in walk(x):
                        if isinstance(kk, str) and any(s in kk.lower() for s in ("pos", "world", "point", "xyz")) and num_list(vv, 3):
                            p = num_list(vv, 3)
                            break
                if p is not None:
                    vflag = x.get("valid", True)
                    if vflag is False:
                        p = None
            if p is not None:
                good += 1
            out.append(p)
        if good:
            return out
    return [None] * n


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.last = None
        self.steps_used = 0
        self.calls = 0
        self.ended = False
        self.complete = False
        self.has_complete_field = False
        self.p2p_logged = False
        self.step_logged = False
        self.remaining = None

    def _call(self, tool, **kw):
        self.calls += 1
        if tool == "plus_step":
            return self.ctx.call(tool, **kw)
        last = None
        for attempt in range(4):
            try:
                return self.ctx.call(tool, **kw)
            except Exception as e:
                last = e
                msg = str(e)
                log("tool error (%s, attempt %d): %s" % (tool, attempt + 1, msg[:300]))
                if "ended" in msg.lower() and "episode" in msg.lower():
                    self.ended = True
                    raise EpisodeEnded()
                time.sleep(0.5 * (attempt + 1))
        raise last

    def status(self):
        try:
            res = self._call("plus_status")
            meta, _ = parse_reply(res)
            return meta
        except Exception as e:
            log("plus_status failed", e)
            return {}

    def observe(self):
        res = self._call("plus_observe")
        meta, images = parse_reply(res)
        o = parse_obs(meta, images)
        self._update(o)
        self.last = o
        return o

    def _update(self, o):
        if o.ended:
            self.ended = True
        if o.has_complete_field:
            self.has_complete_field = True
        if o.complete:
            self.complete = True
        r = remaining_steps(o.limits)
        if r is not None:
            self.remaining = r

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None:
            if self.remaining <= 0:
                self.ended = True
                raise EpisodeEnded()
            rows = rows[: max(1, self.remaining)]
        try:
            res = self._call("plus_step", actions=rows)
            self.step_errors = 0
        except EpisodeEnded:
            raise
        except Exception as e:
            self.step_errors = getattr(self, "step_errors", 0) + 1
            log("plus_step error #%d: %s" % (self.step_errors, str(e)[:300]))
            if "ended" in str(e).lower() and "episode" in str(e).lower():
                self.ended = True
                raise EpisodeEnded()
            if self.step_errors >= 6:
                self.ended = True
                raise EpisodeEnded()
            time.sleep(0.5)
            o = self.observe()   # ambiguous: refresh state, let the closed loop re-plan
            if o.ended:
                raise EpisodeEnded()
            return o
        meta, images = parse_reply(res)
        if not self.step_logged:
            self.step_logged = True
            log("first plus_step meta:", short(strip_big(meta), 3000))
            log("first plus_step images:", short([{k: v for k, v in im.items() if k != "arr"} for im in images], 800))
        o = parse_obs(meta, images)
        self.steps_used += len(rows)
        if o.state is None or o.step_id is None:
            # fall back to a fresh observation for state / step id
            o2 = self.observe()
            if o.ended or o.complete:
                o2.ended = o2.ended or o.ended
                o2.complete = o2.complete or o.complete
            o = o2
        else:
            if not o.rgb and self.last is not None:
                o.rgb = self.last.rgb
            self.last = o
        self._update(o)
        if o.ended:
            self.ended = True
        return o

    def p2p(self, step_id, cam, pix, radius=0):
        """pix: list of (u,v). returns list of np.array xyz or None."""
        out = []
        for i in range(0, len(pix), 32):
            chunk = pix[i:i + 32]
            sels = [{"camera": cam, "u": float(u), "v": float(v)} for u, v in chunk]
            kw = dict(observation_step_id=int(step_id), selections=sels)
            if radius:
                kw["depth_window_radius"] = int(radius)
            try:
                res = self._call("plus_pixel_to_position", **kw)
                meta, _ = parse_reply(res)
                if not self.p2p_logged:
                    self.p2p_logged = True
                    log("first p2p reply:", short(strip_big(meta), 2500))
                pts = extract_points(meta, len(chunk))
            except Exception as e:
                log("p2p error", str(e)[:300])
                pts = [None] * len(chunk)
            for p in pts:
                out.append(None if p is None else np.array(p, dtype=float))
        return out
