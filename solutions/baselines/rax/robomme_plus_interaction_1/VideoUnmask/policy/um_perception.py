"""Perception without Gemini: colour masks on the conditioning video + depth back-projection."""
import glob
import json
import math
import os
import re

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VID_EXT = (".mp4", ".avi", ".webm", ".mkv", ".gif")
ARR_EXT = (".npy", ".npz")
RUNS_ROOT = "/workspace/runtime"

# hue ranges in degrees for saturated colours
COLOR_HUES = {
    "red": [(342, 360), (0, 14)],
    "orange": [(16, 40)],
    "yellow": [(42, 72)],
    "green": [(75, 165)],
    "cyan": [(166, 196)],
    "blue": [(197, 258)],
    "purple": [(259, 300)],
    "violet": [(259, 300)],
    "magenta": [(295, 335)],
    "pink": [(300, 345)],
}
COLOR_WORDS = list(COLOR_HUES.keys()) + ["white", "black", "gray", "grey", "brown"]


def parse_colors(instruction):
    """Colour words in order of appearance (duplicates removed)."""
    text = (instruction or "").lower()
    found = []
    for m in re.finditer(r"[a-z]+", text):
        w = m.group(0)
        if w in COLOR_WORDS and w not in found:
            found.append(w)
    return found


def to_rgb_array(img, size=None):
    if img.mode not in ("RGB",):
        img = img.convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def is_rgb_like(img):
    return img.mode in ("RGB", "RGBA", "P")


def hsv(arr):
    a = arr.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1)
    mn = a.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = (60 * ((g[rm] - b[rm]) / d[rm])) % 360
    h[gm] = 60 * ((b[gm] - r[gm]) / d[gm]) + 120
    h[bm] = 60 * ((r[bm] - g[bm]) / d[bm]) + 240
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return h, s, mx


def color_mask(arr, color, s_min=0.45, v_min=0.18):
    h, s, v = hsv(arr)
    if color in COLOR_HUES:
        m = np.zeros(h.shape, bool)
        for lo, hi in COLOR_HUES[color]:
            m |= (h >= lo) & (h <= hi)
        return m & (s >= s_min) & (v >= v_min)
    if color == "white":
        return (s < 0.15) & (v > 0.85)
    if color == "black":
        return v < 0.12
    if color in ("gray", "grey"):
        return (s < 0.12) & (v > 0.3) & (v < 0.7)
    if color == "brown":
        return (h >= 10) & (h <= 40) & (s > 0.4) & (v > 0.15) & (v < 0.6)
    return np.zeros(h.shape, bool)


def components(mask):
    """Connected components as list of (count, ys, xs), largest first."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        out = []
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            out.append((len(ys), ys, xs))
        out.sort(key=lambda t: -t[0])
        return out
    except Exception:
        pass
    H, W = mask.shape
    seen = np.zeros_like(mask, bool)
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        ys, xs = [], []
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        out.append((len(ys), np.array(ys), np.array(xs)))
    out.sort(key=lambda t: -t[0])
    return out


# --------------------------------------------------------------------------- video frames

def _natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _load_image_file(path):
    try:
        img = Image.open(path)
        img.load()
        return img
    except Exception:
        return None


def _load_video_file(path, max_frames=400):
    frames = []
    try:
        if path.lower().endswith(".gif"):
            img = Image.open(path)
            i = 0
            while i < max_frames:
                try:
                    img.seek(i)
                except EOFError:
                    break
                frames.append(img.convert("RGB").copy())
                i += 1
            return frames
        import cv2
        cap = cv2.VideoCapture(path)
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(Image.fromarray(fr[..., ::-1].copy()))
        cap.release()
    except Exception:
        pass
    return frames


def _load_array_file(path, max_frames=400):
    """RGB frames from .npy/.npz arrays shaped (H,W,3) or (T,H,W,3)."""
    out = []
    try:
        if os.path.getsize(path) > 400e6:
            return out
        d = np.load(path, allow_pickle=False)
        arrs = [d[k] for k in d.files] if hasattr(d, "files") else [d]
        for a in arrs:
            a = np.asarray(a)
            if a.ndim == 3 and a.shape[-1] in (3, 4):
                a = a[None]
            if a.ndim == 4 and a.shape[-1] in (3, 4):
                if a.dtype != np.uint8:
                    a = np.clip(a * (255.0 if a.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
                for fr in a[:max_frames]:
                    out.append(Image.fromarray(np.ascontiguousarray(fr[..., :3])))
    except Exception:
        pass
    return out


def _paths_in_json(obj, base_dirs):
    out = []
    stack = [obj]
    n = 0
    while stack and n < 200000:
        v = stack.pop(0)
        n += 1
        if isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)
        elif isinstance(v, str) and v.lower().endswith(IMG_EXT + VID_EXT + ARR_EXT) and len(v) < 1000:
            for b in base_dirs:
                p = v if os.path.isabs(v) else os.path.join(b, v)
                if os.path.isfile(p):
                    out.append(os.path.normpath(p))
                    break
    return out


def gather_candidate_files(log, roots=(RUNS_ROOT,), max_files=3000):
    """Ordered list of image/video file paths found under run frame directories."""
    ordered = []
    seen = set()
    manifests = []
    for root in roots:
        for pat in ("**/manifest*.json", "**/*.json"):
            try:
                manifests += glob.glob(os.path.join(root, pat), recursive=True)
            except Exception:
                pass
    manifests = sorted(set(manifests), key=lambda p: (0 if "manifest" in os.path.basename(p) else 1, _natural_key(p)))
    for mf in manifests[:400]:
        try:
            if os.path.getsize(mf) > 30e6:
                continue
            with open(mf) as f:
                d = json.load(f)
        except Exception:
            continue
        bases = [os.path.dirname(mf)]
        for _ in range(4):
            bases.append(os.path.dirname(bases[-1]))
        for p in _paths_in_json(d, bases + ["/workspace"]):
            if p not in seen:
                seen.add(p)
                ordered.append(p)
    extra = []
    for root in roots:
        try:
            for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
                if p.lower().endswith(IMG_EXT + VID_EXT + ARR_EXT) and os.path.isfile(p):
                    p = os.path.normpath(p)
                    if p not in seen:
                        seen.add(p)
                        extra.append(p)
        except Exception:
            pass
    extra.sort(key=_natural_key)
    allp = ordered + extra
    log("video: %d manifest-referenced files, %d other files, %d manifests" % (len(ordered), len(extra), len(manifests)))
    return allp[:max_files]


def roots_from_meta(metas, log):
    """Directories mentioned in reply metadata (artifact/frame paths) outside RUNS_ROOT."""
    out = []
    for m in metas:
        stack = [m]
        n = 0
        while stack and n < 100000:
            v = stack.pop()
            n += 1
            if isinstance(v, dict):
                stack.extend(v.values())
            elif isinstance(v, list):
                stack.extend(v)
            elif isinstance(v, str) and "/" in v and len(v) < 500 and "\n" not in v:
                for cand in (v, os.path.join("/workspace", v)):
                    try:
                        d = cand if os.path.isdir(cand) else os.path.dirname(cand)
                        if d and os.path.isdir(d) and d not in out and os.path.abspath(d) not in ("/", "/workspace"):
                            ad = os.path.abspath(d)
                            if ad.startswith("/workspace/") and not ad.startswith(os.path.abspath(RUNS_ROOT)) \
                                    and not ad.startswith("/workspace/code") and "/." not in ad:
                                out.append(os.path.abspath(d))
                            break
                    except Exception:
                        pass
    if out:
        log("video: extra roots from metadata %s" % out[:5])
    return out[:5]


def _gray_small(arr):
    g = arr.astype(np.float32).mean(-1)
    H, W = g.shape
    f = max(1, H // 64)
    g = g[: (H // f) * f, : (W // f) * f].reshape(H // f, f, W // f, f).mean((1, 3))
    g = g - g.mean()
    n = np.linalg.norm(g)
    return g / n if n > 1e-6 else g


def collect_front_frames(log, cur_front, extra_images=(), roots=(RUNS_ROOT,), max_frames=600):
    """Return list of (label, HxWx3 uint8) front-camera frames similar to cur_front."""
    H, W = cur_front.shape[:2]
    ref = _gray_small(cur_front)
    cands = []

    def add(label, img):
        try:
            if img is None or not is_rgb_like(img):
                return
            w, h = img.size
            tiles = [img]
            if w >= 2 * h - 2 and w > h:  # side-by-side composite
                k = int(round(w / float(h)))
                tiles = [img.crop((i * w // k, 0, (i + 1) * w // k, h)) for i in range(k)]
            elif h >= 2 * w - 2 and h > w:
                k = int(round(h / float(w)))
                tiles = [img.crop((0, i * h // k, w, (i + 1) * h // k)) for i in range(k)]
            for ti, t in enumerate(tiles):
                arr = to_rgb_array(t, (W, H))
                cands.append(("%s#%d" % (label, ti), arr))
        except Exception:
            pass

    for i, img in enumerate(extra_images):
        add("reply%d" % i, img)
    files = gather_candidate_files(log, roots)
    if len(files) > 600:
        k = int(math.ceil(len(files) / 600.0))
        log("video: subsampling %d files by %d" % (len(files), k))
        files = files[::k]
    for p in files:
        if len(cands) > max_frames * 3:
            break
        low = os.path.basename(p).lower()
        if "depth" in low or "segment" in low:
            continue
        if p.lower().endswith(VID_EXT):
            for j, fr in enumerate(_load_video_file(p)):
                add("%s@%d" % (p, j), fr)
        elif p.lower().endswith(ARR_EXT):
            for j, fr in enumerate(_load_array_file(p)):
                add("%s@%d" % (p, j), fr)
        else:
            low = os.path.basename(p).lower()
            if "depth" in low or "segment" in low:
                continue
            add(p, _load_image_file(p))
    scored = []
    for label, arr in cands:
        c = float((_gray_small(arr) * ref).sum())
        scored.append((c, label, arr))
    if not scored:
        log("video: no candidate frames found")
        return []
    # file-name hints: prefer files named after the front camera, drop wrist/hand-camera files
    def _base(label):
        return os.path.basename(label.split("@")[0].split("#")[0]).lower() if not label.startswith("reply") else ""
    named_front = [x for x in scored if "front" in _base(x[1]) or "front" in x[1].lower().replace(RUNS_ROOT.lower(), "")]
    if named_front:
        scored = named_front + [x for x in scored if x[1].startswith("reply")]
        log("video: %d candidates named 'front'" % len(named_front))
    scored = [x for x in scored if not any(w in _base(x[1]) for w in ("wrist", "hand", "gripper"))] or scored
    cs = sorted([s[0] for s in scored], reverse=True)
    thr = 0.75
    keep = [(l, a) for c, l, a in scored if c >= thr]
    if len(keep) < 3:
        thr2 = cs[min(len(cs) - 1, 9)] if cs else 0
        keep = [(l, a) for c, l, a in scored if c >= max(0.3, thr2)]
    log("video: %d candidates, %d kept as front-like (corr top=%s)" % (len(scored), len(keep), [round(c, 3) for c in cs[:5]]))
    names = [l for l, _ in keep]
    log("video: kept examples %s" % (names[:3] + ["..."] + names[-3:] if len(names) > 6 else names))
    return keep[:max_frames]


def locate_color_pixel(frames, final_front, color, log, min_px=4):
    """Pixel (u, v) of the `color` object in the frame where it is most visible and later covered."""
    if not frames:
        return None
    best = (0, None, None, None)
    best_raw = (0, None, None, None)
    for label, arr in frames:
        try:
            m = color_mask(arr, color)
            if not m.any():
                continue
            diff = np.abs(arr.astype(np.int16) - final_front.astype(np.int16)).max(-1) > 40
            mc = m & diff
            cnt_c = int(mc.sum())
            cnt_r = int(m.sum())
            if cnt_c > best[0]:
                best = (cnt_c, label, mc, arr)
            if cnt_r > best_raw[0]:
                best_raw = (cnt_r, label, m, arr)
        except Exception:
            continue
    use = best if best[0] >= min_px else best_raw
    if use[0] < min_px:
        log("cube[%s]: not found in video (best changed=%d raw=%d)" % (color, best[0], best_raw[0]))
        return None
    comps = components(use[2])
    cnt, ys, xs = comps[0]
    u, v = float(xs.mean()), float(ys.mean())
    log("cube[%s]: frame=%s changed_px=%d raw_px=%d comp=%d ncomp=%d -> pixel u=%.1f v=%.1f" %
        (color, use[1], best[0], best_raw[0], cnt, len(comps), u, v))
    return {"u": u, "v": v, "npx": int(cnt), "frame": use[1], "frame_arr": use[3],
            "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))}


def all_color_blobs(frames, final_front, log):
    """For logging/fallback: per colour the best changed blob pixel."""
    out = {}
    for c in ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "pink"):
        try:
            r = locate_color_pixel(frames, final_front, c, lambda *_: None, min_px=6)
            if r:
                out[c] = (round(r["u"], 1), round(r["v"], 1), r["npx"])
        except Exception:
            pass
    log("video: colour blobs %s" % out)
    return out


# --------------------------------------------------------------------------- geometry

def min_area_rect(xy):
    """(cx, cy, theta, a, b): rectangle with axis theta of extent a and perpendicular extent b."""
    xy = np.asarray(xy, float)
    best = None
    for deg in np.arange(0, 90, 2.0):
        t = math.radians(deg)
        d = np.array([math.cos(t), math.sin(t)])
        n = np.array([-math.sin(t), math.cos(t)])
        p = xy @ d
        q = xy @ n
        lo_p, hi_p = np.percentile(p, 3), np.percentile(p, 97)
        lo_q, hi_q = np.percentile(q, 3), np.percentile(q, 97)
        area = (hi_p - lo_p) * (hi_q - lo_q)
        if best is None or area < best[0]:
            c = d * (lo_p + hi_p) / 2 + n * (lo_q + hi_q) / 2
            best = (area, c[0], c[1], t, hi_p - lo_p, hi_q - lo_q)
    _, cx, cy, t, a, b = best
    return cx, cy, t, a, b


def wrap(a, lo=-math.pi, period=2 * math.pi):
    return (a - lo) % period + lo


# --------------------------------------------------------------------------- camera model from back-projections

def fit_camera(us, vs, G, log=None):
    """Robust DLT fit (two inlier refits) of a 3x4 projection from grid pixels and world points."""
    uu, vv = np.meshgrid(us, vs)
    m = np.isfinite(G).all(-1)
    X = G[m]
    u = uu[m].astype(float)
    v = vv[m].astype(float)
    cam = None
    for it in range(3):
        if len(X) < 30:
            return None
        cam = _dlt(X, u, v)
        if cam is None:
            return None
        inl = cam["_err"] < max(2.0, 3 * cam["err_med"])
        if inl.all() or it == 2:
            break
        X, u, v = X[inl], u[inl], v[inl]
    if log:
        log("camera fit: centre=%s reproj median=%.2fpx p90=%.2fpx n=%d" %
            (np.round(cam["C"], 3).tolist(), cam["err_med"], cam["err_p90"], len(X)))
    if cam["err_med"] > 1.5:
        return None
    cam["sample"] = X.mean(0)
    return cam


def _dlt(X, u, v):
    mu = X.mean(0)
    s = np.sqrt(((X - mu) ** 2).sum(1).mean() / 3) + 1e-9
    T3 = np.diag([1 / s, 1 / s, 1 / s, 1.0])
    T3[:3, 3] = -mu / s
    pm = np.array([u.mean(), v.mean()])
    ps = np.sqrt(((np.stack([u, v], 1) - pm) ** 2).sum(1).mean() / 2) + 1e-9
    T2 = np.array([[1 / ps, 0, -pm[0] / ps], [0, 1 / ps, -pm[1] / ps], [0, 0, 1]])
    Xh = np.c_[X, np.ones(len(X))] @ T3.T
    xh = np.c_[u, v, np.ones(len(u))] @ T2.T
    A = np.zeros((2 * len(X), 12))
    A[0::2, 0:4] = Xh
    A[0::2, 8:12] = -xh[:, 0:1] * Xh
    A[1::2, 4:8] = Xh
    A[1::2, 8:12] = -xh[:, 1:2] * Xh
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Pn = Vt[-1].reshape(3, 4)
    Pm = np.linalg.inv(T2) @ Pn @ T3
    proj = np.c_[X, np.ones(len(X))] @ Pm.T
    uv = proj[:, :2] / proj[:, 2:3]
    err = np.sqrt(((uv - np.stack([u, v], 1)) ** 2).sum(1))
    _, _, Vt2 = np.linalg.svd(Pm)
    Ch = Vt2[-1]
    C = Ch[:3] / Ch[3]
    return {"P": Pm, "C": C, "err_med": float(np.median(err)), "err_p90": float(np.percentile(err, 90)), "_err": err}


def project(cam, X):
    p = cam["P"] @ np.r_[np.asarray(X, float), 1.0]
    return float(p[0] / p[2]), float(p[1] / p[2])


def ray_plane(cam, u, v, z):
    """World point where pixel (u, v)'s ray meets the horizontal plane at height z."""
    M = cam["P"][:, :3]
    d = np.linalg.solve(M, np.array([u, v, 1.0]))
    if d @ (cam["sample"] - cam["C"]) < 0:
        d = -d
    if abs(d[2]) < 1e-6:
        return None
    t = (z - cam["C"][2]) / d[2]
    if t <= 0:
        return None
    return cam["C"] + t * d
