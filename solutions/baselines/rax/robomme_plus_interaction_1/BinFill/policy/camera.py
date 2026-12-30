"""World-frame point maps for a camera.

Primary: a depth array from the observation + a linear back-projection model
X = M @ [u*d, v*d, d, 1] fitted against plus_pixel_to_position (convention-free).
Fallback: query plus_pixel_to_position on a pixel grid.
"""
import time

import numpy as np

from mcpio import parse_points


class PointSource:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.query_time = None
        self.models = {}   # cam -> (cand_index, swap, M, resid) last good
        self.nquery = 0
        self.centers = {}

    def query(self, step_id, pix, cam, radius=0):
        """pix: list of (u, v). Returns list of xyz arrays or None."""
        out = []
        for i in range(0, len(pix), 32):
            chunk = pix[i:i + 32]
            sel = [{"camera": cam, "u": float(u), "v": float(v)} for u, v in chunk]
            t0 = time.time()
            try:
                rep = self.ctx.call("plus_pixel_to_position", observation_step_id=int(step_id),
                                    selections=sel, depth_window_radius=int(radius))
            except Exception as e:
                self.log(f"pixel_to_position error: {str(e)[:300]}")
                out.extend([None] * len(chunk))
                continue
            dt = time.time() - t0
            self.query_time = dt if self.query_time is None else 0.8 * self.query_time + 0.2 * dt
            self.nquery += 1
            if self.nquery == 1:
                try:
                    txt = next((b.get("text", "") for b in rep.get("content", []) if b.get("type") == "text"), "")
                    self.log("first pixel_to_position reply: " + txt[:1500])
                except Exception:
                    pass
            pts = parse_points(rep, len(chunk))
            out.extend(pts)
        return out

    def fit(self, D, step_id, cam, H, W):
        """Fit linear model for depth array D. Returns (M, swap, resid, n) or None."""
        h, w = D.shape
        good = np.isfinite(D) & (D > 0)
        if good.sum() < 200:
            return None
        # sample a spread of valid pixels, avoiding depth edges
        gy = np.linspace(6, h - 7, 7).astype(int)
        gx = np.linspace(6, w - 7, 7).astype(int)
        samp = []
        for y in gy:
            for x in gx:
                if good[y, x]:
                    win = D[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
                    if np.nanmax(win) - np.nanmin(win) < 0.02 * max(1e-6, abs(D[y, x])) + 1e-9:
                        samp.append((x, y))
        if len(samp) < 8:
            return None
        samp = samp[:32]
        # pixel coords in RGB resolution
        sx, sy = W / w, H / h
        pix = [(x * sx, y * sy) for x, y in samp]
        pts = self.query(step_id, pix, cam)
        rows, tg = [], []
        for (x, y), (u, v), p in zip(samp, pix, pts):
            if p is None or not np.all(np.isfinite(p)):
                continue
            rows.append((u, v, D[y, x]))
            tg.append(p)
        if len(rows) < 8:
            return None
        rows = np.array(rows)
        tg = np.array(tg)
        best = None
        for swap in (False, True):
            u = rows[:, 1] if swap else rows[:, 0]
            v = rows[:, 0] if swap else rows[:, 1]
            d = rows[:, 2]
            A = np.stack([u * d, v * d, d, np.ones_like(d)], 1)
            M, *_ = np.linalg.lstsq(A, tg, rcond=None)
            r = np.linalg.norm(A @ M - tg, axis=1)
            med = float(np.median(r))
            if best is None or med < best[2]:
                best = (M, swap, med, float(np.percentile(r, 90)), len(rows))
        return best

    def pointmap_from_depth(self, D, M, swap, H, W):
        h, w = D.shape
        sx, sy = W / w, H / h
        vv, uu = np.mgrid[0:h, 0:w].astype(np.float64)
        uu = uu * sx
        vv = vv * sy
        if swap:
            uu, vv = vv, uu
        d = D
        A = np.stack([uu * d, vv * d, d, np.ones_like(d)], -1)
        P = A @ M
        bad = ~(np.isfinite(D) & (D > 0))
        P[bad] = np.nan
        return P

    def pointmap(self, reply, cam, rgb, step_id, stride_fallback=4):
        """Return (P, rgb_aligned, stride, method)."""
        H, W = rgb.shape[:2]
        cands = reply.depth_candidates()
        tried = []
        ordered = [c for c in cands if c[0] == cam] + [c for c in cands if c[0] is None] + \
                  [c for c in cands if c[0] not in (cam, None)]
        for ci, (hint, D) in enumerate(ordered):
            if D.shape[0] < 16:
                continue
            try:
                f = self.fit(D, step_id, cam, H, W)
            except Exception as e:
                self.log(f"fit error {e}")
                f = None
            if f is None:
                continue
            M, swap, med, p90, n = f
            tried.append((hint, D.shape, round(med, 4), round(p90, 4), n))
            if med < 0.006 and p90 < 0.02:
                P = self.pointmap_from_depth(D, M, swap, H, W)
                if D.shape != (H, W):
                    # resample to rgb resolution (nearest)
                    yi = (np.arange(H) * D.shape[0] / H).astype(int)
                    xi = (np.arange(W) * D.shape[1] / W).astype(int)
                    P = P[yi][:, xi]
                cam_center = M[3]
                self.centers[cam] = np.asarray(cam_center, dtype=np.float64)
                self.log(f"pointmap {cam}: depth fit ok hint={hint} shape={D.shape} med={med:.4f} p90={p90:.4f} n={n} cam_center={np.round(cam_center, 3).tolist()}")
                return P, rgb, 1, "depth"
        self.log(f"pointmap {cam}: no usable depth (cands={len(cands)} tried={tried}); grid query stride {stride_fallback}")
        s = stride_fallback
        ys = np.arange(s // 2, H, s)
        xs = np.arange(s // 2, W, s)
        pix = [(float(x), float(y)) for y in ys for x in xs]
        pts = self.query(step_id, pix, cam)
        P = np.full((len(ys), len(xs), 3), np.nan)
        k = 0
        for iy in range(len(ys)):
            for ix in range(len(xs)):
                p = pts[k]
                k += 1
                if p is not None and np.all(np.isfinite(p)):
                    P[iy, ix] = p
        rgb_s = rgb[ys][:, xs]
        return P, rgb_s, s, "grid"
