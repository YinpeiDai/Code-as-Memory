"""Scene perception from RGB-D: table plane, small objects, microwave box + handle."""
import math
import numpy as np
import cv2
from scipy import ndimage
from geom import backproject
from robot import log


def cloud(obs, cam):
    K, p, q = obs.cam(cam)
    return backproject(obs.depth(cam), K, p, q)


def table_height(P):
    z = P[..., 2]
    z = z[np.isfinite(z)]
    z = z[(z > 0.2) & (z < 0.9)]
    hist, edges = np.histogram(z, bins=np.arange(0.2, 0.9, 0.004))
    i = int(np.argmax(hist))
    sel = z[(z >= edges[i] - 0.004) & (z < edges[i + 1] + 0.004)]
    return float(np.median(sel))


def classify(rgb_pixels):
    """Return butter score (>0 butter, <0 chocolate) from object top pixels."""
    c = rgb_pixels.astype(float)
    bright = c.mean()
    blue = np.mean(c[:, 2] > c[:, 0] + 15)
    white = np.mean(c.min(1) > 170)
    return (bright - 90) / 30 + 4 * blue + 4 * white, dict(bright=round(bright, 1), blue=round(float(blue), 3), white=round(float(white), 3))


def small_objects(obs, cam, zt, exclude=None, min_px=15, ee=None):
    """Segment objects 0.5-6 cm above the table. Returns list of dicts."""
    P = cloud(obs, cam)
    rgb = obs.rgb(cam)
    h = P[..., 2] - zt
    m = np.isfinite(h) & (h > 0.005) & (h < 0.07)
    m &= (P[..., 0] > -0.45) & (P[..., 0] < 0.6) & (np.abs(P[..., 1]) < 0.8)
    if exclude is not None:
        m &= ~exclude(P)
    if ee is not None:
        m &= np.linalg.norm(P[..., :2] - np.asarray(ee[:2]), axis=-1) > 0.0  # placeholder
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        s = lab == i
        if s.sum() < min_px:
            continue
        pts = P[s]
        if np.ptp(pts[:, 0]) > 0.2 or np.ptp(pts[:, 1]) > 0.2:
            continue
        top = pts[:, 2] > np.percentile(pts[:, 2], 30)
        score, f = classify(rgb[s][top])
        xy = pts[:, :2]
        rect = cv2.minAreaRect(xy.astype(np.float32))
        (cx, cy), (w, l), ang = rect
        # long axis angle
        if w >= l:
            long_ang = math.radians(ang)
        else:
            long_ang = math.radians(ang + 90)
        out.append(dict(center=[float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))],
                        rect_center=[float(cx), float(cy)], dims=[float(max(w, l)), float(min(w, l))],
                        long_ang=float(long_ang), top=float(np.percentile(pts[:, 2], 90)),
                        npx=int(s.sum()), score=float(score), feat=f))
    return out


def microwave(obs, zt, cam="agentview", ee=None):
    P = cloud(obs, cam)
    h = P[..., 2] - zt
    m = np.isfinite(h) & (h > 0.08) & (h < 0.40) & (P[..., 0] > -0.42) & (np.abs(P[..., 1]) < 0.9)
    if ee is not None:
        m &= np.linalg.norm(P - np.asarray(ee), axis=-1) > 0.15
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    pts = P[lab == k]
    ztop = float(np.percentile(pts[:, 2], 97))
    topp = pts[pts[:, 2] > ztop - 0.012]
    # footprint: all mw points above 3 cm
    rect = cv2.minAreaRect(topp[:, :2].astype(np.float32))
    (cx, cy), (w, l), ang = rect
    box = cv2.boxPoints(rect)
    c = np.array([cx, cy])
    # side normals
    a = math.radians(ang)
    u1 = np.array([math.cos(a), math.sin(a)])
    u2 = np.array([-math.sin(a), math.cos(a)])
    half = {tuple(u1): w / 2, tuple(-u1): w / 2, tuple(u2): l / 2, tuple(-u2): l / 2}
    # handle: points in full cloud at mid height just outside the rectangle
    allp = P[np.isfinite(P[..., 2])]
    mid = allp[(allp[:, 2] > zt + 0.06) & (allp[:, 2] < ztop - 0.015)]
    best = None
    for nrm, hd in half.items():
        nrm = np.array(nrm)
        d = (mid[:, :2] - c) @ nrm - hd
        lat = (mid[:, :2] - c) @ np.array([-nrm[1], nrm[0]])
        other = list(half.values())
        lat_half = [v for kk, v in half.items() if abs(np.dot(np.array(kk), nrm)) < 0.5][0]
        sel = (d > 0.008) & (d < 0.07) & (np.abs(lat) < lat_half - 0.01)
        cnt = int(sel.sum())
        if best is None or cnt > best[0]:
            best = (cnt, nrm, hd, lat_half, mid[sel])
    cnt, nrm, hd, lat_half, hp = best
    info = dict(center=c.tolist(), dims=[float(w), float(l)], ang=float(ang), ztop=ztop, zt=zt,
                handle_count=cnt)
    if cnt < 8:
        # fallback: front faces table center
        cands = []
        for nn, hdd in half.items():
            nn = np.array(nn)
            cands.append((np.dot(nn, -c / (np.linalg.norm(c) + 1e-9)), nn, hdd))
        cands.sort(key=lambda t: -t[0])
        _, nrm, hd = cands[0]
        lat_half = [v for kk, v in half.items() if abs(np.dot(np.array(kk), nrm)) < 0.5][0]
        info["handle"] = None
    else:
        hc = np.median(hp, axis=0)
        info["handle"] = hc.tolist()
        info["handle_zrange"] = [float(np.percentile(hp[:, 2], 5)), float(np.percentile(hp[:, 2], 95))]
        info["handle_front_d"] = float(np.percentile((hp[:, :2] - c) @ nrm - hd, 90))
    info["normal"] = nrm.tolist()
    info["half_depth"] = float(hd)
    info["half_width"] = float(lat_half)
    info["face_center"] = (c + nrm * hd).tolist()
    return info


def door_angle(obs, mw, zt, hinge, u0, s, cam="agentview"):
    """Opening angle (deg) of the door about `hinge` from agentview depth, measured from the closed direction u0
    in rotation sense s. Uses points in front of the face, between table+5cm and the microwave top."""
    P = cloud(obs, cam).reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    n = np.array(mw["normal"])
    fc = np.array(mw["face_center"])
    v = P[:, :2] - np.asarray(hinge)
    r = np.linalg.norm(v, axis=1)
    front = (P[:, :2] - fc) @ n
    sel = (P[:, 2] > zt + 0.05) & (P[:, 2] < mw["ztop"] + 0.005) & (r > 0.06) & (r < 0.27) & (front > 0.015)
    if sel.sum() < 30:
        return None, int(sel.sum())
    v = v[sel]
    cr = u0[0] * v[:, 1] - u0[1] * v[:, 0]
    phi = np.degrees(np.arctan2(s * cr, v @ u0))
    phi = phi[(phi > 4) & (phi < 178)]
    if len(phi) < 30:
        return None, len(phi)
    hist, edges = np.histogram(phi, bins=np.arange(4, 180, 3))
    i = int(np.argmax(hist))
    if hist[i] < 15:
        return None, int(hist[i])
    m = 0.5 * (edges[i] + edges[i + 1])
    near = phi[np.abs(phi - m) < 6]
    return float(np.median(near)), int(len(near))
