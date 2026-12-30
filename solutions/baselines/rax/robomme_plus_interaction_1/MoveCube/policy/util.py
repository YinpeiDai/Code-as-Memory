"""Parsing, math and logging helpers (numpy + PIL only; scipy optional)."""
import base64
import io
import json
import math
import os
import time
import traceback

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

OUT_DIR = "/workspace/output"


# ----------------------------------------------------------------------------- logging
class Log:
    def __init__(self, name="movecube_log.txt"):
        self.t0 = time.time()
        self.path = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.path = os.path.join(OUT_DIR, name)
            self.f = open(self.path, "a", buffering=1)
        except Exception:
            self.f = None
        self.n_images = 0

    def __call__(self, *a):
        msg = "[%7.1f] " % (time.time() - self.t0) + " ".join(str(x) for x in a)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        try:
            if self.f:
                self.f.write(msg + "\n")
        except Exception:
            pass

    def exc(self, where):
        self("EXCEPTION in", where, ":", traceback.format_exc()[-3000:])

    def save_img(self, arr, name, max_images=40):
        try:
            if arr is None or self.n_images >= max_images or Image is None:
                return
            self.n_images += 1
            Image.fromarray(np.asarray(arr).astype(np.uint8)).save(
                os.path.join(OUT_DIR, "%02d_%s.png" % (self.n_images, name)))
        except Exception:
            pass

    def save_json(self, obj, name):
        try:
            with open(os.path.join(OUT_DIR, name), "w") as f:
                json.dump(obj, f, default=str, indent=1)
        except Exception:
            pass


# ----------------------------------------------------------------------------- json search
def iter_items(obj, depth=0, max_depth=8):
    """BFS over (key, value) pairs of nested dict/list structures."""
    queue = [(None, obj, 0)]
    while queue:
        k, v, d = queue.pop(0)
        yield k, v, d
        if d >= max_depth:
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                queue.append((kk, vv, d + 1))
        elif isinstance(v, list) and len(v) < 2000:
            for vv in v:
                if isinstance(vv, (dict, list)):
                    queue.append((None, vv, d + 1))


def find_key(obj, names, types=None):
    names = [n.lower() for n in names]
    for k, v, _ in iter_items(obj):
        if isinstance(k, str) and k.lower() in names:
            if types is None or isinstance(v, types):
                return v
    return None


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def num_list(v, n=None):
    if isinstance(v, (list, tuple)) and v and all(is_num(x) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def flat_nums(v):
    """Flatten nested numeric lists."""
    if is_num(v):
        return [float(v)]
    if isinstance(v, (list, tuple)):
        out = []
        for x in v:
            r = flat_nums(x)
            if r is None:
                return None
            out.extend(r)
        return out
    return None


# ----------------------------------------------------------------------------- replies
def reply_blocks(reply):
    if isinstance(reply, dict):
        c = reply.get("content")
        if isinstance(c, list):
            return c
    return []


def reply_json(reply):
    """Merge all JSON text blocks (first wins on conflicts) plus structuredContent."""
    merged = {}
    found = []
    for b in reply_blocks(reply):
        if isinstance(b, dict) and b.get("type") == "text":
            try:
                j = json.loads(b.get("text", ""))
                found.append(j)
            except Exception:
                continue
    if isinstance(reply, dict) and isinstance(reply.get("structuredContent"), dict):
        found.append(reply["structuredContent"])
    for j in found:
        if isinstance(j, dict):
            for k, v in j.items():
                merged.setdefault(k, v)
    if not merged and found:
        merged = {"_list": found}
    return merged


def decode_image(b64):
    if Image is None:
        return None, None
    raw = base64.b64decode(b64)
    im = Image.open(io.BytesIO(raw))
    mode = im.mode
    if mode in ("RGB", "RGBA", "P", "CMYK", "YCbCr", "LA"):
        arr = np.asarray(im.convert("RGB"))
    else:
        arr = np.asarray(im)
    return arr, mode


def reply_images(reply):
    """List of dicts {arr, mode, label} in block order."""
    imgs = []
    last_text = ""
    for b in reply_blocks(reply):
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            last_text = b.get("text", "")[:300]
        elif t == "image" and b.get("data"):
            try:
                arr, mode = decode_image(b["data"])
            except Exception:
                continue
            if arr is None:
                continue
            meta = {k: v for k, v in b.items() if k not in ("data",)}
            label = json.dumps(meta, default=str).lower()
            if len(last_text) < 120:
                label += " " + last_text.lower()
            imgs.append({"arr": arr, "mode": mode, "label": label})
            last_text = ""
    return imgs


# ----------------------------------------------------------------------------- rotations
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def aa_to_mat(aa):
    aa = np.asarray(aa, float)
    th = np.linalg.norm(aa)
    if th < 1e-9:
        return np.eye(3)
    k = aa / th
    K = skew(k)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_aa(R):
    R = np.asarray(R, float)
    c = (np.trace(R) - 1) / 2
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near 180 deg: axis from the largest diagonal
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        ax = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return ax * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def rotz(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap_mod(a, period):
    """Wrap angle to (-period/2, period/2]."""
    return (a + period / 2) % period - period / 2


# ----------------------------------------------------------------------------- image ops
def rgb_to_lab(img):
    x = np.asarray(img, float) / 255.0
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = x @ M.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def label_components(mask, connectivity=8):
    """Connected components; returns (labels, n). Uses scipy if present."""
    try:
        from scipy import ndimage
        st = np.ones((3, 3)) if connectivity == 8 else None
        lab, n = ndimage.label(mask, structure=st)
        return lab, n
    except Exception:
        pass
    H, W = mask.shape
    lab = np.zeros((H, W), int)
    n = 0
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)] if connectivity == 8 \
        else [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for i in range(H):
        for j in range(W):
            if mask[i, j] and lab[i, j] == 0:
                n += 1
                stack = [(i, j)]
                lab[i, j] = n
                while stack:
                    a, b = stack.pop()
                    for da, db in nb:
                        x, y = a + da, b + db
                        if 0 <= x < H and 0 <= y < W and mask[x, y] and lab[x, y] == 0:
                            lab[x, y] = n
                            stack.append((x, y))
    return lab, n


def dilate(mask, r=1):
    m = mask.copy()
    H, W = m.shape
    out = m.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di == 0 and dj == 0:
                continue
            sh = np.zeros_like(m)
            si = slice(max(di, 0), H + min(di, 0))
            so = slice(max(-di, 0), H + min(-di, 0))
            sj = slice(max(dj, 0), W + min(dj, 0))
            sk = slice(max(-dj, 0), W + min(-dj, 0))
            sh[si, sj] = m[so, sk]
            out |= sh
    return out


def erode(mask, r=1):
    return ~dilate(~mask, r)


def min_area_rect(xy):
    """Return (center(2), (len, wid), angle_of_long_axis) of the min-area bounding rectangle."""
    xy = np.asarray(xy, float)
    if len(xy) < 3:
        c = xy.mean(0) if len(xy) else np.zeros(2)
        return c, (0.0, 0.0), 0.0
    best = None
    for deg in np.arange(0, 90, 1.0):
        a = math.radians(deg)
        R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        p = xy @ R.T
        lo = np.percentile(p, 2, axis=0)
        hi = np.percentile(p, 98, axis=0)
        ext = hi - lo
        area = ext[0] * ext[1]
        if best is None or area < best[0]:
            cen_r = (lo + hi) / 2
            cen = R.T @ cen_r
            best = (area, cen, ext, a)
    _, cen, ext, a = best
    if ext[0] >= ext[1]:
        L, Wd, ang = ext[0], ext[1], a
    else:
        L, Wd, ang = ext[1], ext[0], a + math.pi / 2
    return cen, (float(L), float(Wd)), float(wrap(ang))


def single_linkage(xy, thr):
    """Cluster points: labels array via union-find on pairs closer than thr."""
    n = len(xy)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    if n == 0:
        return np.zeros(0, int)
    xy = np.asarray(xy, float)
    # grid hashing
    cells = {}
    keys = np.floor(xy / thr).astype(int)
    for i, k in enumerate(map(tuple, keys)):
        cells.setdefault(k, []).append(i)
    thr2 = thr * thr
    import itertools
    offsets = list(itertools.product((-1, 0, 1), repeat=xy.shape[1]))
    for k, idx in cells.items():
        cand = []
        for off in offsets:
            cand.extend(cells.get(tuple(a + b for a, b in zip(k, off)), []))
        cand = np.array(cand)
        for i in idx:
            d2 = ((xy[cand] - xy[i]) ** 2).sum(1)
            for j in cand[d2 < thr2]:
                ri, rj = find(i), find(int(j))
                if ri != rj:
                    parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    _, lab = np.unique(roots, return_inverse=True)
    return lab
