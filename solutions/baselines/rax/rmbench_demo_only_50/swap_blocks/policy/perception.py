"""Red-block perception from the head camera (numpy only, PIL/cv2 optional)."""
import base64
import io
import math
import struct
import zlib
import numpy as np

# Fixed head camera calibration measured in all 50 demonstrations.
HEAD_K = np.array([[257.34082, 0.0, 160.0], [0.0, 257.34082, 120.0], [0.0, 0.0, 1.0]])
HEAD_E = np.array([[1.0, 0.0, 0.0, 0.032], [0.0, -0.8, -0.6, 0.45], [0.0, 0.6, -0.8, 1.35]])
TOP_Z = 0.772     # block top face height
TABLE_Z = 0.742


def _png_decode(data):
    """Minimal PNG decoder (8-bit, non-interlaced, gray/RGB/RGBA)."""
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos = 8
    idat = b''
    w = h = None
    while pos < len(data):
        n = struct.unpack('>I', data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if typ == b'IHDR':
            w, h, depth, ctype, _, _, interlace = struct.unpack('>IIBBBBB', body)
            if depth != 8 or interlace != 0:
                raise ValueError('unsupported png')
            ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
        elif typ == b'IDAT':
            idat += body
        elif typ == b'IEND':
            break
    raw = zlib.decompress(idat)
    stride = w * ch
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    p = 0
    for r in range(h):
        ft = raw[p]
        line = np.frombuffer(raw[p + 1:p + 1 + stride], np.uint8).astype(np.int32)
        p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, np.int32)
            for i in range(stride):
                a = cur[i - ch] if i >= ch else 0
                b = prev[i]
                c = prev[i - ch] if i >= ch else 0
                if ft == 1:
                    pr = a
                elif ft == 3:
                    pr = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[r] = cur
        prev = cur
    img = out.reshape(h, w, ch)
    if ch == 1:
        img = np.repeat(img, 3, 2)
    return img[..., :3] if ch >= 3 else img


def decode_image(b64):
    data = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ('RGB', 'RGBA', 'L'):
            return None  # e.g. 16-bit depth
        return np.array(im.convert('RGB'))
    except ImportError:
        pass
    try:
        import cv2
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None or arr.dtype != np.uint8:
            return None
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, 2)
        return arr[..., [2, 1, 0]] if arr.shape[2] >= 3 else None
    except ImportError:
        pass
    return _png_decode(data)


def red_mask(rgb):
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return (r > 90) & (g < 45) & (b < 45) & (r - g > 60)


def blobs(mask, min_pix=20):
    """4-connected components of a sparse mask -> list of (us, vs) arrays."""
    vs, us = np.nonzero(mask)
    pts = set(zip(vs.tolist(), us.tolist()))
    out = []
    while pts:
        seed = pts.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            v, u = stack.pop()
            for nb in ((v + 1, u), (v - 1, u), (v, u + 1), (v, u - 1)):
                if nb in pts:
                    pts.remove(nb)
                    stack.append(nb)
                    comp.append(nb)
        if len(comp) >= min_pix:
            a = np.array(comp)
            out.append((a[:, 1], a[:, 0]))
    out.sort(key=lambda b: -len(b[0]))
    return out


def plane_project(us, vs, z=TOP_Z, K=HEAD_K, E=HEAD_E):
    R = E[:, :3]
    t = E[:, 3]
    C = -R.T @ t
    pix = np.stack([np.asarray(us, float), np.asarray(vs, float), np.ones(len(us))])
    rays = (R.T @ (np.linalg.inv(K) @ pix)).T
    s = (z - C[2]) / rays[:, 2]
    return C + rays * s[:, None]


def rect_yaw(xy):
    """Edge direction (deg, mod 90) of the minimum-area bounding rectangle."""
    xy = np.asarray(xy, float)
    xy = xy - xy.mean(0)
    best = (1e9, 0.0)
    for th in np.arange(0.0, 90.0, 0.5):
        t = math.radians(th)
        c, s = math.cos(t), math.sin(t)
        x = xy[:, 0] * c + xy[:, 1] * s
        y = -xy[:, 0] * s + xy[:, 1] * c
        area = (x.max() - x.min()) * (y.max() - y.min())
        if area < best[0]:
            best = (area, th)
    # refine
    th0 = best[1]
    for th in np.arange(th0 - 0.5, th0 + 0.5, 0.05):
        t = math.radians(th)
        c, s = math.cos(t), math.sin(t)
        x = xy[:, 0] * c + xy[:, 1] * s
        y = -xy[:, 0] * s + xy[:, 1] * c
        area = (x.max() - x.min()) * (y.max() - y.min())
        if area < best[0]:
            best = (area, th)
    return best[1] % 90.0


def analyse_blob(points):
    """points: Nx3 world points of one blob (depth-based). Returns centre, yaw or None."""
    P = np.asarray([p for p in points if p is not None and np.all(np.isfinite(p))], float)
    if len(P) < 8:
        return None
    P = P[(P[:, 2] > 0.70) & (P[:, 2] < 0.90)]
    if len(P) < 8:
        return None
    zmax = np.percentile(P[:, 2], 97)
    top = P[P[:, 2] > zmax - 0.006]
    if len(top) < 6:
        top = P
    c = np.median(top, 0)
    yaw = rect_yaw(top[:, :2]) if len(top) >= 10 else 0.0
    return {'center': c, 'yaw': float(yaw), 'n_top': int(len(top)), 'n': int(len(P)), 'zmax': float(zmax)}


def analyse_blob_plane(us, vs):
    P = plane_project(us, vs, TOP_Z)
    c = np.median(P, 0)
    c[1] += 0.005   # side-face bias measured on demonstrations
    c[2] = TOP_Z
    yaw = rect_yaw(P[:, :2]) if len(P) >= 10 else 0.0
    return {'center': c, 'yaw': float(yaw), 'n_top': int(len(P)), 'n': int(len(P)), 'zmax': TOP_Z, 'plane': True}


VARIANTS = ('id', 'rot180', 'flipud', 'fliplr')


def apply_variant(img, v):
    if v == 'rot180':
        return img[::-1, ::-1]
    if v == 'flipud':
        return img[::-1]
    if v == 'fliplr':
        return img[:, ::-1]
    return img


def variant_to_raw(v, u, vv, w=320, h=240):
    """Map pixel (u, v) of the transformed image back to the delivered image."""
    if v == 'rot180':
        return w - 1 - u, h - 1 - vv
    if v == 'flipud':
        return u, h - 1 - vv
    if v == 'fliplr':
        return w - 1 - u, vv
    return u, vv
