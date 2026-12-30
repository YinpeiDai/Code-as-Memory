"""Track the (possibly moving) purple target in the front camera and predict its motion.

The target in medium/hard layouts moves along a closed loop (ellipse-like, constant angular
rate) and stops while the cube rests on it.  Model per motion segment k:
    p(t) = c + A cos(w t + phi_k) + B sin(w t + phi_k)
c, A, B, w are shared; phi_k is re-estimated after every pause.
"""
import numpy as np

from perception import masks, components, ray_plane_front, dilate

TARGET_Z = 0.008


def detect_target_front(img, exclude=None):
    """Return (xy, npix, (u, v)) of the purple target in the front image or None."""
    M = masks(img[:, :, :3])['purple']
    if exclude is not None:
        M = M & ~exclude
    comps = components(M, 3)
    if not comps:
        return None
    main = comps[0]
    vc, uc = main.mean(0)
    pts = [main]
    for c in comps[1:]:
        v, u = c.mean(0)
        if abs(v - vc) < 14 and abs(u - uc) < 18:
            pts.append(c)
    P = np.concatenate(pts, 0)
    v, u = P.mean(0)
    xy = ray_plane_front(u + 0.5, v + 0.5, TARGET_Z)[:2]
    return xy, len(P), (u, v)


class TargetTracker:
    def __init__(self, log=print):
        self.log = log
        self.samples = []  # (t, x, y, npix, good)
        self.max_pix = 0.0
        self.model = None  # dict c, A, B, w, rms
        self.phi = None
        self.phi_t = None
        self.seg_start = 0  # sample index where the current motion segment starts
        self.paused_since = None
        self.n_fit = 0
        self.last_fit_n = -1
        self.breaks = []

    # ----------------------------------------------------------- samples
    def add(self, t, det, robot_near=False):
        if det is None:
            return
        xy, n, _ = det
        # pixel count scales with 1/distance^2 from the front camera at (0.3, 0, 0.4)
        d2 = (xy[0] - 0.3) ** 2 + xy[1] ** 2 + 0.392 ** 2
        nn = float(n) * d2
        self.max_pix = max(self.max_pix * 0.999, nn)
        good = (nn >= 0.8 * self.max_pix) and not robot_near
        if self.samples and self.samples[-1][0] == t:
            self.samples[-1] = (t, float(xy[0]), float(xy[1]), n, good)
        else:
            self.samples.append((t, float(xy[0]), float(xy[1]), n, good))

    def mark_break(self, t):
        """Samples at or after t belong to a new motion segment (e.g. target paused/resumed)."""
        self.breaks.append(t)
        self.last_fit_n = -1

    def good(self, since_t=None):
        S = [s for s in self.samples if s[4] and (since_t is None or s[0] >= since_t)]
        return S

    def last(self):
        G = self.good()
        return np.array(G[-1][1:3]) if G else None

    def is_moving(self, window=60):
        G = self.good()
        if len(G) < 3:
            return None
        tl = G[-1][0]
        W = np.array([s[1:3] for s in G if s[0] >= tl - window])
        if len(W) < 3:
            W = np.array([s[1:3] for s in G[-6:]])
        span = float(np.max(np.linalg.norm(W - W.mean(0), axis=1)))
        return span > 0.015

    def ever_moved(self):
        G = self.good()
        if len(G) < 3:
            return False
        W = np.array([s[1:3] for s in G])
        return float(np.max(np.linalg.norm(W - np.median(W, 0), axis=1))) > 0.02

    def speed_recent(self, n=4):
        G = self.good()
        if len(G) < 2:
            return None
        G = G[-n:]
        if G[-1][0] - G[0][0] <= 0:
            return None
        return float(np.linalg.norm(np.array(G[-1][1:3]) - np.array(G[0][1:3])) / (G[-1][0] - G[0][0]))

    # ----------------------------------------------------------- segments
    def segments(self, gap=8):
        """Split good samples into motion segments separated by pauses (no motion > 6 steps),
        explicit breaks and (unless gap is None) observation gaps longer than `gap` steps."""
        G = self.good()
        segs, cur = [], []
        for s in G:
            if cur and ((gap is not None and s[0] - cur[-1][0] > gap) or any(cur[-1][0] < b <= s[0] for b in self.breaks)):
                segs.append(cur)
                cur = []
            if cur:
                dt = s[0] - cur[-1][0]
                dp = np.hypot(s[1] - cur[-1][1], s[2] - cur[-1][2])
                if dt > 0 and dp / dt < 0.0012 and dt >= 1:
                    # stationary between samples: pause candidate
                    cur.append(s)
                    # count trailing stationary run
                    run = [cur[-1]]
                    for q in reversed(cur[:-1]):
                        if np.hypot(q[1] - s[1], q[2] - s[2]) < 0.004:
                            run.append(q)
                        else:
                            break
                    if run[0][0] - run[-1][0] >= 6 and len(run) >= 3:
                        moving_part = cur[:len(cur) - len(run)]
                        if moving_part:
                            segs.append(moving_part)
                        cur = [s]  # stationary sample starts new segment (pause point)
                        continue
                    continue
            cur.append(s)
        if cur:
            segs.append(cur)
        return segs

    # ----------------------------------------------------------- fitting
    @staticmethod
    def _design(t, w):
        return np.stack([np.ones_like(t), np.cos(w * t), np.sin(w * t)], 1)

    def fit(self):
        segs = [s for s in self.segments() if len(s) >= 4]
        if not segs:
            return None
        n_tot = sum(len(s) for s in segs)
        if n_tot == self.last_fit_n and self.model is not None:
            return self.model
        self.last_fit_n = n_tot
        main = max(segs, key=lambda s: s[-1][0] - s[0][0])
        # chains: like segments but spanning observation gaps (the phase is continuous unless paused)
        chains = [c for c in self.segments(gap=None) if len(c) >= 6]
        cands = [main]
        if chains:
            ch = max(chains, key=lambda s: s[-1][0] - s[0][0])
            if ch[-1][0] - ch[0][0] > main[-1][0] - main[0][0] + 5:
                cands.insert(0, ch)
        best = None
        for cand in cands:
            T = np.array([s[0] for s in cand], float)
            P = np.array([s[1:3] for s in cand], float)
            span_t = T[-1] - T[0]
            if span_t < 25 or len(cand) < 6:
                continue
            b = self._period_search(T, P)
            arc_c = abs(b[1]) * span_t
            # coverage: enough samples and no long unobserved stretch inside the fitted arc
            maxgap = float(np.max(np.diff(T))) if len(T) > 1 else 1e9
            cover_ok = len(cand) >= 12 and maxgap * abs(b[1]) < 1.2
            if not cover_ok:
                arc_c = min(arc_c, 2.0)  # not trusted as a full-arc fit
            if b[0] < 0.008 and arc_c > 2.2:
                best = b + (T, span_t)
                break
            if best is None or (b[0] < best[0] and arc_c > abs(best[1]) * best[4]):
                best = b + (T, span_t)
        if best is None:
            return self.model
        rms, w, coef, T, span_t = best
        maxgap = float(np.max(np.diff(T))) if len(T) > 1 else 1e9
        cover_ok = len(T) >= 12 and maxgap * abs(w) < 1.2
        c = coef[0]; A = coef[1]; B = coef[2]
        # require that the fitted arc covers enough of the loop for w to be trustworthy
        arc = abs(w) * span_t
        amp = max(np.linalg.norm(A), np.linalg.norm(B))
        # parametrise so that phase phi is relative to T[0]
        model = dict(c=c, A=A, B=B, w=w, rms=rms, arc=arc, amp=amp, t0=T[0], n=len(main))
        # refine shared geometry with the other segments (phase per segment)
        if len(segs) > 1:
            model = self._joint_refine(model, segs)
        ok = model['rms'] < 0.012 and model['arc'] > 2.2 and model['amp'] > 0.02 and cover_ok
        model['ok'] = bool(ok)
        if self.model is None or self.n_fit % 5 == 0 or ok != self.model.get('ok'):
            self.log(f"[track] fit period={2 * np.pi / abs(model['w']):.1f} dir={np.sign(model['w'])} rms={model['rms']:.4f} "
                     f"arc={model['arc']:.2f} amp={model['amp']:.3f} c={np.round(model['c'], 3)} ok={ok} segs={len(segs)} n={n_tot}")
        self.n_fit += 1
        self.model = model
        return model

    def _period_search(self, T, P):
        best = None
        for period in np.arange(50, 420, 1.0):
            for sgn in (1, -1):
                w = sgn * 2 * np.pi / period
                X = self._design(T - T[0], w)
                coef, res, rk, _ = np.linalg.lstsq(X, P, rcond=None)
                r = P - X @ coef
                rms = float(np.sqrt((r ** 2).sum(1).mean()))
                if best is None or rms < best[0]:
                    best = (rms, w, coef)
        return best

    def _phase_of(self, model, T, P):
        """Best phase phi such that p(t) = c + A cos(w t + phi) + B sin(w t + phi) fits samples."""
        c, A, B, w = model['c'], model['A'], model['B'], model['w']
        phis = np.linspace(-np.pi, np.pi, 720, endpoint=False)
        th = w * T[None, :] + phis[:, None]  # (nphi, n)
        pred = c[None, None, :] + np.cos(th)[..., None] * A[None, None, :] + np.sin(th)[..., None] * B[None, None, :]
        err = ((pred - P[None]) ** 2).sum(-1).mean(1)
        i = int(np.argmin(err))
        # local refine
        lo, hi = phis[i] - 0.01, phis[i] + 0.01
        for _ in range(20):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            e1 = self._phase_err(model, T, P, m1); e2 = self._phase_err(model, T, P, m2)
            if e1 < e2:
                hi = m2
            else:
                lo = m1
        phi = (lo + hi) / 2
        return phi, float(np.sqrt(self._phase_err(model, T, P, phi)))

    @staticmethod
    def _phase_err(model, T, P, phi):
        th = model['w'] * T + phi
        pred = model['c'][None] + np.cos(th)[:, None] * model['A'][None] + np.sin(th)[:, None] * model['B'][None]
        return float(((pred - P) ** 2).sum(1).mean())

    def _joint_refine(self, model, segs):
        m = dict(model)
        for _ in range(3):
            rows, ys = [], []
            for s in segs:
                T = np.array([q[0] for q in s], float)
                P = np.array([q[1:3] for q in s], float)
                if len(s) < 3:
                    continue
                phi, _ = self._phase_of(m, T, P)
                th = m['w'] * T + phi
                X = np.stack([np.ones_like(th), np.cos(th), np.sin(th)], 1)
                rows.append(X); ys.append(P)
            X = np.concatenate(rows); Y = np.concatenate(ys)
            coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
            m['c'], m['A'], m['B'] = coef[0], coef[1], coef[2]
            r = Y - X @ coef
            m['rms'] = float(np.sqrt((r ** 2).sum(1).mean()))
        m['amp'] = max(np.linalg.norm(m['A']), np.linalg.norm(m['B']))
        return m

    def current_phase(self, t_now=None, min_samples=3):
        """Phase of the current (latest) motion segment, from its samples."""
        if self.model is None or not self.model.get('ok'):
            return None
        segs = self.segments(gap=None)
        if not segs:
            return None
        s = segs[-1]
        s = [q for q in s if q[0] >= s[-1][0] - 60]  # recent part only
        if len(s) < min_samples or s[-1][0] - s[0][0] < 3:
            return None
        if t_now is not None and any(s[-1][0] < b <= t_now for b in self.breaks):
            return None  # the target paused/resumed since these samples
        s = s[-12:]
        T = np.array([q[0] for q in s], float)
        P = np.array([q[1:3] for q in s], float)
        # if the latest segment is stationary, the target is paused
        if T[-1] - T[0] >= 3 and np.linalg.norm(P[-1] - P[0]) < 0.003:
            return None
        phi, err = self._phase_of(self.model, T, P)
        self.phase_err = err
        if err > 0.008:
            return None
        self.phi, self.phi_t = phi, T[-1]
        return phi

    def set_pause(self, t_resume, xy):
        """The target was (believed) stopped at xy and resumes moving at about t_resume."""
        self.stop_t = float(t_resume)
        self.stop_xy = np.asarray(xy, float)[:2].copy()

    def resume_phase(self, t_now, min_samples=3):
        """Phase after a pause, from the known stop point plus loose (partly occluded) detections.

        The target resumes from its stop point, so the phase is theta_stop - w * t_resume; t_resume is
        searched near the break time and scored with a robust error over all later detections."""
        m = self.model
        sxy = getattr(self, 'stop_xy', None)
        st = getattr(self, 'stop_t', None)
        if m is None or not m.get('ok') or sxy is None or st is None or t_now - st < 2:
            return None
        th = np.linspace(-np.pi, np.pi, 1440, endpoint=False)
        path = m['c'][None] + np.cos(th)[:, None] * m['A'][None] + np.sin(th)[:, None] * m['B'][None]
        dpath = np.linalg.norm(path - sxy[None], axis=1)
        i = int(np.argmin(dpath))
        if dpath[i] > 0.02:
            return None  # stop point is not on the modelled path
        th_stop = th[i]
        S = []
        for q in self.samples:
            if q[0] < st - 4 or q[0] > t_now:
                continue
            d2 = (q[1] - 0.3) ** 2 + q[2] ** 2 + 0.392 ** 2
            if q[3] * d2 >= 0.2 * max(self.max_pix, 1e-9):
                S.append(q)
        moving = [q for q in S if np.hypot(q[1] - sxy[0], q[2] - sxy[1]) > 0.015]
        if len(moving) < min_samples:
            return None
        T = np.array([q[0] for q in S], float)
        P = np.array([q[1:3] for q in S], float)
        best = None
        for tr_ in np.arange(st - 4, t_now + 0.01, 0.25):
            phi = th_stop - m['w'] * tr_
            ang = m['w'] * T + phi
            pred = m['c'][None] + np.cos(ang)[:, None] * m['A'][None] + np.sin(ang)[:, None] * m['B'][None]
            pred[T < tr_] = sxy
            e = np.linalg.norm(pred - P, axis=1)
            loss = float(np.mean(np.minimum(e, 0.03)))
            if best is None or loss < best[0]:
                best = (loss, tr_, phi, float(np.median(e[T >= tr_])) if (T >= tr_).any() else 1.0)
        loss, tr_, phi, med = best
        self.resume_info = dict(loss=loss, t_resume=tr_, med=med, n=len(S), n_moving=len(moving))
        if med > 0.015 or loss > 0.012:
            return None
        self.phi, self.phi_t = phi, t_now
        return phi

    def predict(self, t, phi=None):
        m = self.model
        if phi is None:
            phi = self.phi
        th = m['w'] * t + phi
        return m['c'] + np.cos(th) * m['A'] + np.sin(th) * m['B']

    def path_points(self, n=72):
        m = self.model
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return m['c'][None] + np.cos(th)[:, None] * m['A'][None] + np.sin(th)[:, None] * m['B'][None]

    def period(self):
        return 2 * np.pi / abs(self.model['w'])
