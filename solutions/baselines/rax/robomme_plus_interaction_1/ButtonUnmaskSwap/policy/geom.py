"""Camera model fitting from plus_pixel_to_position correspondences (convention free)."""
import numpy as np
from obsparse import parse_points, point_depth


def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        v = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return v * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def query_points(ctx, step_id, cam, uvs, radius=0):
    """Return list of xyz (or None) for list of (u,v)."""
    out = []
    for i in range(0, len(uvs), 32):
        chunk = uvs[i:i + 32]
        sel = [{"camera": cam, "u": float(u), "v": float(v)} for (u, v) in chunk]
        args = {"observation_step_id": step_id, "selections": sel}
        if radius:
            args["depth_window_radius"] = int(radius)
        try:
            rep = ctx.call("plus_pixel_to_position", **args)
            pts, _ = parse_points(rep, len(chunk))
        except Exception as e:
            print("query_points error", repr(e)[:300])
            pts = [None] * len(chunk)
        out.extend(pts)
    return out


def depth_variants(arr):
    """Yield (name, HxW float array) interpretations of a decoded depth attachment."""
    a = np.asarray(arr)
    if a.ndim == 2:
        yield "raw", a.astype(np.float64)
    elif a.ndim == 3:
        a = a[..., :3].astype(np.float64)
        if np.allclose(a[..., 0], a[..., 1]) and np.allclose(a[..., 1], a[..., 2]):
            yield "gray", a[..., 0]
        else:
            yield "r", a[..., 0]
            yield "packed_rgb", a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]
            yield "packed_bgr", a[..., 2] * 65536 + a[..., 1] * 256 + a[..., 0]
            yield "rg16", a[..., 0] * 256 + a[..., 1]
            yield "gr16", a[..., 1] * 256 + a[..., 0]


class CamModel:
    """World points from depth: P = A @ [u d, v d, d] + t ; projection via DLT 3x4 matrix."""

    def __init__(self):
        self.A = None
        self.t = None
        self.depth_src = None  # (index into obs.depth[cam], variant name, transpose flag)
        self.M = None  # 3x4 projection
        self.rms = None
        self.shape = None

    def ok_dense(self):
        return self.A is not None

    def get_depth(self, obs, cam="front"):
        if self.depth_src is None:
            return None
        key, vname, tr = self.depth_src
        arr = cand_lookup(obs, key)
        if arr is None:
            return None
        for name, d in depth_variants(arr):
            if name == vname:
                return d.T if tr else d
        return None

    def backproject(self, d):
        H, W = d.shape
        v, u = np.mgrid[0:H, 0:W].astype(np.float64)
        F = np.stack([u * d, v * d, d], -1)
        P = F @ self.A.T + self.t
        bad = ~np.isfinite(d) | (d <= 0)
        P[bad] = np.nan
        return P

    def project(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        if self.M is None:
            return None
        X = np.concatenate([P, np.ones((len(P), 1))], 1) @ self.M.T
        return X[:, :2] / X[:, 2:3]


def cand_lookup(obs, key):
    for k, a in getattr(obs, "cands", []):
        if k == key:
            return a
    return None


def fit_dlt(X, uv):
    n = len(X)
    A = []
    for (x, y, z), (u, v) in zip(X, uv):
        A.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        A.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    A = np.asarray(A)
    _, _, Vt = np.linalg.svd(A)
    M = Vt[-1].reshape(3, 4)
    pr = np.concatenate([X, np.ones((n, 1))], 1) @ M.T
    pr = pr[:, :2] / pr[:, 2:3]
    err = np.linalg.norm(pr - np.asarray(uv), axis=1)
    return M, err


def fit_camera(ctx, obs, cam="front", log=print):
    m = CamModel()
    img = obs.rgb.get(cam)
    if img is None:
        lst = obs.depth.get(cam) or []
        if lst:
            H, W = np.asarray(lst[0][1]).shape[:2]
        else:
            H, W = 256, 256
    else:
        H, W = img.shape[:2]
    m.shape = (H, W)
    us = np.linspace(6, W - 7, 9)
    vs = np.linspace(6, H - 7, 9)
    uvs = [(float(round(u)), float(round(v))) for v in vs for u in us]
    pts = query_points(ctx, obs.step_id, cam, uvs)
    good = [(uv, p) for uv, p in zip(uvs, pts) if p is not None and np.all(np.isfinite(p)) and np.linalg.norm(p) < 20]
    log("fit_camera: %d/%d valid points" % (len(good), len(uvs)))
    if len(good) < 8:
        return m, good
    UV = np.array([g[0] for g in good])
    X = np.array([g[1] for g in good])
    try:
        M, err = fit_dlt(X, UV)
        m.M = M
        log("DLT reproj err px median %.3f max %.3f" % (np.median(err), err.max()))
    except Exception as e:
        log("dlt fail %r" % e)
    best = None
    lst = getattr(obs, "cands", [])
    for idx, (nm, arr) in enumerate(lst):
        if np.asarray(arr).shape[:2] != (H, W):
            continue
        for vname, d in depth_variants(arr):
            for tr in (False, True):
                dd = d.T if tr else d
                if dd.shape[0] < H or dd.shape[1] < W:
                    if dd.shape != (H, W):
                        continue
                try:
                    vals = np.array([dd[int(v), int(u)] for (u, v) in UV], float)
                except Exception:
                    continue
                ok = np.isfinite(vals) & (vals > 0)
                if ok.sum() < 8:
                    continue
                F = np.stack([UV[ok, 0] * vals[ok], UV[ok, 1] * vals[ok], vals[ok], np.ones(ok.sum())], 1)
                sol, *_ = np.linalg.lstsq(F, X[ok], rcond=None)
                res = np.linalg.norm(F @ sol - X[ok], axis=1)
                rms = float(np.sqrt(np.mean(res ** 2)))
                # robust: refit without outliers
                if ok.sum() > 12:
                    keep = res < max(3 * np.median(res), 0.004)
                    if keep.sum() >= 8:
                        sol, *_ = np.linalg.lstsq(F[keep], X[ok][keep], rcond=None)
                        res2 = np.linalg.norm(F[keep] @ sol - X[ok][keep], axis=1)
                        frac = keep.sum() / float(len(UV))
                        rms = float(np.sqrt(np.mean(res2 ** 2))) if frac >= 0.7 else 1e3
                if best is None or rms < best[0]:
                    best = (rms, nm, vname, tr, sol)
    if best is not None:
        log("best depth fit rms %.4f src %s" % (best[0], best[1:4]))
        if best[0] < 0.006:
            rms, idx, vname, tr, sol = best
            m.A = sol[:3].T
            m.t = sol[3]
            m.depth_src = (idx, vname, tr)
            m.rms = rms
    return m, good


def tool_grid(ctx, obs, cam="front", stride=8, box=None):
    """Fallback dense map from tool queries on a grid. Returns (P grid, us, vs)."""
    H, W = (obs.rgb[cam].shape[:2] if cam in obs.rgb else (256, 256))
    if box is None:
        box = (0, 0, W, H)
    u0, v0, u1, v1 = box
    us = np.arange(u0 + stride // 2, u1, stride)
    vs = np.arange(v0 + stride // 2, v1, stride)
    uvs = [(float(u), float(v)) for v in vs for u in us]
    pts = query_points(ctx, obs.step_id, cam, uvs)
    P = np.full((len(vs), len(us), 3), np.nan)
    for k, p in enumerate(pts):
        if p is not None:
            P[k // len(us), k % len(us)] = p
    return P, us, vs


def _ray_model(M):
    M3 = M[:, :3]; m4 = M[:, 3]
    Minv = np.linalg.inv(M3)
    C = -Minv @ m4
    return Minv, C


def lut_fit(ctx, obs, cam, M, nsamp=256, log=print):
    """Learn colour(depth attachment) -> ray distance from tool samples. Returns dict or None."""
    lst = [(k, a) for k, a in getattr(obs, "cands", []) if np.asarray(a).ndim in (2, 3)]
    if not lst or M is None:
        return None
    try:
        Minv, C = _ray_model(M)
    except Exception:
        return None
    best = None
    for idx, (nm, arr) in enumerate(lst):
        a = np.asarray(arr, float)
        if a.ndim == 2:
            a = a[..., None]
        H, W = a.shape[:2]
        if obs.rgb.get(cam) is not None and obs.rgb[cam].shape[:2] != (H, W):
            continue
        # pick pixels with diverse colours
        q = np.round(a[..., :3] / 8.0).astype(int)
        key = q[..., 0] * 1000000 + (q[..., 1] if q.shape[-1] > 1 else 0) * 1000 + (q[..., 2] if q.shape[-1] > 2 else 0)
        flat = key.ravel()
        _, first = np.unique(flat, return_index=True)
        rng = np.random.default_rng(0)
        if len(first) > nsamp // 2:
            first = rng.choice(first, nsamp // 2, replace=False)
        extra = rng.choice(H * W, nsamp - len(first), replace=False)
        sel = np.concatenate([first, extra])
        uvs = [(float(i % W), float(i // W)) for i in sel]
        pts = query_points(ctx, obs.step_id, cam, uvs)
        cols, Ps = [], []
        for (u, v), p in zip(uvs, pts):
            if p is None or not np.all(np.isfinite(p)):
                continue
            cols.append(a[int(v), int(u)])
            Ps.append(np.asarray(p, float))
        if len(Ps) < 30:
            continue
        cols = np.asarray(cols, float); Ps = np.asarray(Ps)
        ax = M[2, :3] / np.linalg.norm(M[2, :3])
        if np.mean((Ps - C) @ ax) < 0:
            ax = -ax
        D = np.linalg.norm(cols[:, None, :] - cols[None, :, :], axis=-1)
        np.fill_diagonal(D, np.inf)
        nn = np.argsort(D, 1)[:, :2]
        w = 1.0 / (np.take_along_axis(D, nn, 1) + 1e-3)
        for kind in ("z", "r"):
            rs = (Ps - C) @ ax if kind == "z" else np.linalg.norm(Ps - C, axis=1)
            pred = (rs[nn] * w).sum(1) / w.sum(1)
            err = np.abs(pred - rs)
            near = Ps[:, 2] > np.percentile(Ps[:, 2], 10) - 0.05  # table and above (drop floor/far background)
            near &= Ps[:, 2] > np.median(Ps[:, 2]) - 0.1
            if near.sum() >= 20:
                err = err[near]
            med = float(np.median(err)); p90 = float(np.percentile(err, 90))
            log("lut fit src %d kind %s: %d samples, LOO err median %.4f p90 %.4f" % (idx, kind, len(rs), med, p90))
            if best is None or med < best[0]:
                best = (med, p90, nm, cols, rs, kind, ax)
    if best is None or best[0] > 0.008 or best[1] > 0.05:
        return None
    med, p90, idx, cols, rs, kind, ax = best
    return dict(idx=idx, cols=cols, rs=rs, Minv=Minv, C=C, med=med, kind=kind, ax=ax)


def lut_points(lut, obs, cam):
    a = cand_lookup(obs, lut["idx"])
    if a is None:
        return None
    a = np.asarray(a, float)
    if a.ndim == 2:
        a = a[..., None]
    H, W = a.shape[:2]
    flat = a.reshape(-1, a.shape[-1])
    # unique colours to save time
    uq, inv = np.unique(np.round(flat, 1), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    cols, rs = lut["cols"], lut["rs"]
    out = np.empty(len(uq))
    for s in range(0, len(uq), 4096):
        D = np.linalg.norm(uq[s:s + 4096, None, :] - cols[None], axis=-1)
        nn = np.argsort(D, 1)[:, :2]
        dd = np.take_along_axis(D, nn, 1)
        w = 1.0 / (dd + 1e-3)
        out[s:s + 4096] = np.where(dd[:, 0] < 40, (rs[nn] * w).sum(1) / w.sum(1), np.nan)
    r = out[inv].reshape(H, W)
    v, u = np.mgrid[0:H, 0:W].astype(float)
    pix = np.stack([u, v, np.ones_like(u)], -1)
    d = pix @ lut["Minv"].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    ax = lut["ax"]
    if np.mean(d @ ax) < 0:
        d = -d
    if lut.get("kind") == "z":
        scale = r / np.maximum(d @ ax, 1e-3)
    else:
        scale = r
    return lut["C"] + d * scale[..., None]
