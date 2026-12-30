"""Observation decoding and geometry helpers."""
import base64, io, json
import numpy as np
from PIL import Image


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def parse_reply(reply):
    """Return (meta, images) where images maps (camera, kind) -> ndarray."""
    content = reply["content"]
    meta = None
    for b in content:
        if b.get("type") == "text":
            try:
                meta = json.loads(b["text"]); break
            except Exception:
                continue
    imgs = {}
    if meta is None:
        return None, imgs
    for att in meta.get("attachments", []):
        idx = att["content_index"]
        if idx >= len(content):
            continue
        b = content[idx]
        if b.get("type") != "image":
            continue
        raw = base64.b64decode(b["data"])
        im = Image.open(io.BytesIO(raw))
        arr = np.array(im)
        imgs[(att["camera"], att["kind"])] = arr
    return meta, imgs


def cloud_from(d, K, Rgl, p):
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, -y, -d], -1)  # OpenCV -> OpenGL camera frame
    pw = pc @ Rgl.T + p
    pw[d <= 0] = np.nan
    return pw


class Obs:
    def __init__(self, reply):
        self.meta, self.imgs = parse_reply(reply)
        m = self.meta
        self.step_id = m.get("step_id")
        self.state = np.array(m.get("state", [0] * 8), dtype=float)
        self.ended = bool(m.get("episode_ended", False))
        self.limits = m.get("episode_limits", {})

    def rgb(self, cam):
        return self.imgs.get((cam, "rgb"))

    def depth_m(self, cam):
        d = self.imgs.get((cam, "depth"))
        if d is None:
            return None
        mpu = self.meta.get("depth", {}).get(cam, {}).get("meters_per_unit", 0.001)
        return d.astype(np.float64) * mpu

    def cloud(self, cam):
        """World-frame point cloud HxWx3 (NaN where invalid)."""
        d = self.depth_m(cam)
        K = np.array(self.meta["camera_intrinsics"][cam]["matrix"], dtype=float)
        pose = self.meta["camera_poses"][cam]
        Rgl = quat_to_R(pose["quaternion_wxyz"])
        p = np.array(pose["position_m"], dtype=float)
        return cloud_from(d, K, Rgl, p)

    def project(self, cam, pts):
        """World points (N,3) -> pixel (u,v)."""
        K = np.array(self.meta["camera_intrinsics"][cam]["matrix"], dtype=float)
        pose = self.meta["camera_poses"][cam]
        Rgl = quat_to_R(pose["quaternion_wxyz"])
        p = np.array(pose["position_m"], dtype=float)
        pc = (np.asarray(pts) - p) @ Rgl
        z = -pc[:, 2]
        u = K[0, 0] * pc[:, 0] / z + K[0, 2]
        v = -K[1, 1] * pc[:, 1] / z + K[1, 2]
        return np.stack([u, v], -1)


def components(mask, min_px=20):
    """4-connected components of a boolean mask -> list of (N,2) arrays of (v,u)."""
    H, W = mask.shape
    lab = -np.ones((H, W), dtype=int)
    comps = []
    for v0, u0 in zip(*np.where(mask)):
        if lab[v0, u0] >= 0:
            continue
        stack = [(v0, u0)]
        lab[v0, u0] = len(comps)
        pix = []
        while stack:
            v, u = stack.pop()
            pix.append((v, u))
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = v + dv, u + du
                if 0 <= a < H and 0 <= b < W and mask[a, b] and lab[a, b] < 0:
                    lab[a, b] = len(comps)
                    stack.append((a, b))
        comps.append(np.array(pix))
    return [c for c in comps if len(c) >= min_px]


def plateau_z(z, lo=0.55, hi=0.80, bin=0.004):
    z = z[np.isfinite(z)]
    z = z[(z > lo) & (z < hi)]
    if len(z) == 0:
        return None
    h, e = np.histogram(z, bins=np.arange(lo, hi + bin, bin))
    i = int(np.argmax(h))
    sel = z[(z >= e[i] - bin) & (z <= e[i + 1] + bin)]
    return float(np.median(sel))


def components_z(mask, z, dz=0.006, min_px=20):
    """Components where neighbours must also be depth-continuous (|dz| < dz)."""
    H, W = mask.shape
    lab = -np.ones((H, W), dtype=int)
    comps = []
    for v0, u0 in zip(*np.where(mask)):
        if lab[v0, u0] >= 0:
            continue
        stack = [(v0, u0)]
        lab[v0, u0] = len(comps)
        pix = []
        while stack:
            v, u = stack.pop()
            pix.append((v, u))
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = v + dv, u + du
                if 0 <= a < H and 0 <= b < W and mask[a, b] and lab[a, b] < 0 \
                        and abs(z[a, b] - z[v, u]) < dz:
                    lab[a, b] = len(comps)
                    stack.append((a, b))
        comps.append(np.array(pix))
    return [c for c in comps if len(c) >= min_px]


def is_red(col):
    col = np.asarray(col, dtype=int)
    return (col[..., 0] > 110) & (col[..., 0] > col[..., 1] * 1.6) & (col[..., 0] > col[..., 2] * 2.0)


def objects_on_top(P, rgb, zt, region=None, min_px=40):
    """Segment objects standing on a plateau at height zt. Returns list of dicts."""
    z = P[..., 2]
    m = (z > zt + 0.010) & (z < zt + 0.20) & np.isfinite(z)
    if region is not None:
        (x0, x1), (y0, y1) = region
        m &= (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
    zz = np.nan_to_num(z, nan=-1)
    out = []
    for c in components_z(m, zz, 0.006, min_px):
        pts = P[c[:, 0], c[:, 1]]
        col = rgb[c[:, 0], c[:, 1]].astype(int)
        out.append(dict(n=len(c), pix=c, center=pts.mean(0),
                        xmin=pts[:, 0].min(), xmax=pts[:, 0].max(),
                        ymin=pts[:, 1].min(), ymax=pts[:, 1].max(),
                        ztop=float(np.percentile(pts[:, 2], 90)),
                        zmin=float(pts[:, 2].min()),
                        red=float(is_red(col).mean()), col=col.mean(0)))
    return out


def detect_cabinets(P, xr=(-0.45, 0.45), yr=(-0.75, 0.75), zr=(0.55, 0.80)):
    """Find flat cabinet tops in a world cloud (agentview). Returns list sorted by y of dicts
    with zt, x0,x1,y0,y1,cx,cy,n."""
    pts = P.reshape(-1, 3)
    ok = np.isfinite(pts[:, 2])
    pts = pts[ok]
    m = (pts[:, 0] > xr[0]) & (pts[:, 0] < xr[1]) & (pts[:, 1] > yr[0]) & (pts[:, 1] < yr[1]) \
        & (pts[:, 2] > zr[0]) & (pts[:, 2] < zr[1])
    pts = pts[m]
    if len(pts) < 50:
        return []
    zt = plateau_z(pts[:, 2], zr[0], zr[1])
    top = pts[np.abs(pts[:, 2] - zt) < 0.006]
    # cluster along y using 1 cm bins with gap
    ys = np.sort(top[:, 1])
    groups = []
    start = 0
    for i in range(1, len(ys) + 1):
        if i == len(ys) or ys[i] - ys[i - 1] > 0.03:
            groups.append((ys[start], ys[i - 1], i - start))
            start = i
    cabs = []
    for y0, y1, n in groups:
        if n < 80 or (y1 - y0) < 0.08:
            continue
        s = top[(top[:, 1] >= y0) & (top[:, 1] <= y1)]
        # robust extents
        x0, x1 = np.percentile(s[:, 0], [1, 99])
        ya, yb = np.percentile(s[:, 1], [1, 99])
        cabs.append(dict(zt=float(np.median(s[:, 2])), x0=float(x0), x1=float(x1), y0=float(ya), y1=float(yb),
                         cx=float((x0 + x1) / 2), cy=float((ya + yb) / 2), n=int(len(s))))
    return sorted(cabs, key=lambda c: c['cy'])


def _summ(P, rgb, c):
    pts = P[c[:, 0], c[:, 1]]
    col = rgb[c[:, 0], c[:, 1]].astype(int)
    return dict(n=len(c), pix=c, center=pts.mean(0),
                xmin=float(pts[:, 0].min()), xmax=float(pts[:, 0].max()),
                ymin=float(pts[:, 1].min()), ymax=float(pts[:, 1].max()),
                ztop=float(np.percentile(pts[:, 2], 90)), zmin=float(pts[:, 2].min()),
                red=float(is_red(col).mean()), col=col.mean(0))


def detect_items(P, rgb, zt, region, choc_dz=0.026, min_px=60):
    """Return (choc, butter) dicts or None. P: wrist cloud; zt: cabinet top height;
    region ((x0,x1),(y0,y1)) cabinet footprint (slightly enlarged)."""
    z = np.nan_to_num(P[..., 2], nan=-1.0)
    (x0, x1), (y0, y1) = region
    inreg = (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
    inreg &= np.isfinite(P[..., 2])
    # chocolate: tall part
    cm = inreg & (z > zt + choc_dz) & (z < zt + 0.20)
    cc = components_z(cm, z, 0.008, min_px)
    choc = None
    if cc:
        cands = [_summ(P, rgb, c) for c in cc]
        cands = [c for c in cands if c['red'] < 0.25] or cands
        choc = max(cands, key=lambda d: d['n'])
    # butter: low flat part, red
    bm = inreg & (z > zt + 0.010) & (z < zt + choc_dz)
    if choc is not None:
        # exclude chocolate footprint (dilated by ~1.2 cm in xy)
        cx = (P[..., 0] > choc['xmin'] - 0.012) & (P[..., 0] < choc['xmax'] + 0.012) & \
             (P[..., 1] > choc['ymin'] - 0.012) & (P[..., 1] < choc['ymax'] + 0.012)
        bm &= ~cx
    bc = components_z(bm, z, 0.006, min_px)
    butter = None
    if bc:
        cands = [_summ(P, rgb, c) for c in bc]
        reds = [c for c in cands if c['red'] > 0.2]
        if reds:
            butter = max(reds, key=lambda d: d['n'])
    return choc, butter
