"""Track the block picked in the conditioning video through the later swaps."""
import numpy as np
import vision as _V
from vision import blobs, slot_stats, make_slot, ray_plane, project, change_counts

try:
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # pragma: no cover
    _lsa = None


def _assign(cost):
    """Minimum-cost assignment rows->cols; returns list of (r, c)."""
    cost = np.asarray(cost, float)
    if cost.size == 0:
        return []
    if _lsa is not None:
        r, c = _lsa(cost)
        return list(zip(r.tolist(), c.tolist()))
    pairs = []; used_r = set(); used_c = set()
    for idx in np.argsort(cost, axis=None):
        r, c = divmod(int(idx), cost.shape[1])
        if r in used_r or c in used_c:
            continue
        used_r.add(r); used_c.add(c); pairs.append((r, c))
    return pairs


LIFT_DZ = 0.13      # lifted block centre above its resting centre (TCP lift ~0.15)


class VideoTracker:
    ARM_MOVING = 40     # arm-like changed pixels between consecutive frames
    ARM_QUIET = 8
    BLOCK_MOVING = 8
    GATE = 0.06

    def __init__(self, log=print, sub=1):
        self.log = log
        self.sub = max(1, int(sub))
        self.quiet_need = max(1, int(round(12.0 / self.sub)))
        self.quiet = 0
        self.prev = None
        self.slots = None
        self.n = 0
        self.phase = 'pick'          # pick -> swap
        self.arm_seen = False
        self.tracks = None
        self.target = None
        self.vac_score = None
        self.lift_score = None
        self.notes = []

    # ---------------- pick phase -----------------
    def _init_slots(self, img):
        _V.set_object_hue(img)
        _V.calibrate_single(img)
        self.log(f"[video] object hue {_V.OBJ['hue']} single ad2 {_V.OBJ['ad2']}")
        bl = blobs(img, svfilter=False)
        self.slots = [make_slot(b) for b in bl]
        self.W = [np.array(ray_plane(s['u'], s['v'])) for s in self.slots]
        self.L = [project(w + np.array([0, 0, LIFT_DZ])) for w in self.W]
        self.vac_score = np.zeros(len(self.slots))
        self.lift_score = np.zeros(len(self.slots))
        self.log(f'[video] {len(self.slots)} blocks: ' + ', '.join(
            f"{s['color']}@({s['u']:.0f},{s['v']:.0f})" for s in self.slots))

    def _pick_evidence(self, img):
        occ, wood = slot_stats(img, self.slots)
        self.vac_score += (occ < 0.35)
        for b in blobs(img, svfilter=False):
            if any(b['color'] == s['color'] and np.hypot(b['u'] - s['u'], b['v'] - s['v']) < 5
                   for s in self.slots):
                continue
            for j, s in enumerate(self.slots):
                if s['color'] == b['color'] and b['area'] > 0.7 * s['area'] and \
                        np.hypot(b['u'] - self.L[j][0], b['v'] - self.L[j][1]) < 6:
                    self.lift_score[j] += 1

    def _decide_pick(self):
        sc = self.vac_score + self.lift_score
        if len(sc) == 0:
            return None
        t = int(np.argmax(sc))
        srt = np.sort(sc)[::-1]
        margin = srt[0] - (srt[1] if len(srt) > 1 else 0)
        self.pick_margin = float(margin)
        self.log(f'[video] pick -> slot {t} {self.slots[t]["color"]}@({self.slots[t]["u"]:.0f},'
                 f'{self.slots[t]["v"]:.0f}) vac={self.vac_score.astype(int).tolist()} '
                 f'lift={self.lift_score.astype(int).tolist()} margin={margin:.0f}')
        return t

    # ---------------- swap phase -----------------
    def _start_tracks(self, img):
        # refresh resting positions from the last pre-swap frame
        bl = blobs(img, svfilter=False)
        tracks = []
        for i, s in enumerate(self.slots):
            best, bd = None, 1e9
            for b in bl:
                if b['color'] != s['color']:
                    continue
                d = np.hypot(b['u'] - s['u'], b['v'] - s['v'])
                if d < bd:
                    bd, best = d, b
            if best is not None and bd < 8:
                u, v, a = best['u'], best['v'], best['area']
            else:
                u, v, a = s['u'], s['v'], s['area']
            tracks.append({'color': s['color'], 'p': np.array(ray_plane(u, v)[:2]),
                           'vel': np.zeros(2), 'area': a, 'uv': (u, v), 'coast': 0, 'pp': None})
        self.tracks = tracks

    def _predictions(self):
        """Candidate predicted positions per track (constant velocity and pair rotation)."""
        T = self.tracks
        cands = []
        for i, t in enumerate(T):
            c = [t['p'] + a * t['vel'] for a in (0.5, 1.0, 1.5)] if np.linalg.norm(t['vel']) > 0.001 \
                else [t['p'].copy()]
            cands.append(c)
        moving = [i for i, t in enumerate(T) if np.linalg.norm(t['vel']) > 0.001 and t.get('pp') is not None]
        for i in moving:
            best = None
            for j in moving:
                if j == i or T[j]['color'] != T[i]['color']:
                    continue
                vi, vj = T[i]['vel'], T[j]['vel']
                cosv = float(vi @ vj) / (np.linalg.norm(vi) * np.linalg.norm(vj))
                if cosv < -0.5 and (best is None or cosv < best[1]):
                    best = (j, cosv)
            if best is None:
                continue
            j = best[0]
            M = (T[i]['p'] + T[j]['p']) / 2; Mp = (T[i]['pp'] + T[j]['pp']) / 2
            r0 = T[i]['pp'] - Mp; r1 = T[i]['p'] - M
            if np.linalg.norm(r0) < 0.005 or np.linalg.norm(r1) < 0.005:
                continue
            w = np.arctan2(r0[0] * r1[1] - r0[1] * r1[0], r0 @ r1)
            for a in (0.5, 1.0, 1.5):
                ang = a * w; ca, sa = np.cos(ang), np.sin(ang)
                cands[i].append(M + np.array([ca * r1[0] - sa * r1[1], sa * r1[0] + ca * r1[1]]))
        return cands

    def _track(self, img):
        dets = blobs(img, svfilter=False)
        dpos = [np.array(ray_plane(d['u'], d['v'])[:2]) for d in dets]
        cands = self._predictions()
        for color in set(t['color'] for t in self.tracks):
            ti = [i for i, t in enumerate(self.tracks) if t['color'] == color]
            di = [j for j, d in enumerate(dets) if d['color'] == color]
            ref = np.median([self.tracks[i]['area'] for i in ti])
            cols = []
            for j in di:
                a = dets[j]['area']
                cap = 3 if a > 2.4 * ref else (2 if a > 1.4 * ref else 1)
                cols += [(j, cap)] * cap
            C = np.zeros((len(ti), len(cols)))
            for r, i in enumerate(ti):
                for c, (j, cap) in enumerate(cols):
                    C[r, c] = min(np.linalg.norm(p - dpos[j]) for p in cands[i])
            pairs = _assign(C) if cols else []
            assigned = {r: cols[c] for r, c in pairs if C[r, c] < self.GATE}
            for r, i in enumerate(ti):
                t = self.tracks[i]
                if r in assigned and assigned[r][1] == 1:
                    j = assigned[r][0]; d = dets[j]; pn = dpos[j]
                    t['pp'] = t['p'].copy()
                    t['vel'] = pn - t['p'] if t['coast'] == 0 else (pn - t['p']) / (t['coast'] + 1)
                    t['p'] = pn; t['uv'] = (d['u'], d['v']); t['coast'] = 0
                    if np.linalg.norm(t['vel']) < 0.0005:
                        t['area'] = 0.8 * t['area'] + 0.2 * d['area']
                else:
                    # merged or missing: coast on the best non-velocity-scaled prediction
                    pred = cands[i][-1] if len(cands[i]) > 3 else cands[i][min(1, len(cands[i]) - 1)]
                    if r in assigned:   # merged blob: keep moving along prediction
                        t['pp'] = t['p'].copy(); t['p'] = pred
                    t['coast'] += 1
                    pc = np.array([t['p'][0], t['p'][1], 0.02])
                    t['uv'] = tuple(project(pc))

    # ---------------- driver -----------------
    def feed(self, img):
        img = np.asarray(img)[..., :3]
        self.n += 1
        if self.slots is None:
            self._init_slots(img)
            self.prev = img
            return
        arm, blk = change_counts(self.prev, img)
        if self.phase == 'pick':
            if arm > self.ARM_MOVING:
                self.arm_seen = True
            occ, _ = slot_stats(img, self.slots)
            n_off = int((occ < 0.6).sum())
            many = n_off >= max(2, int(np.ceil(0.4 * len(self.slots))))
            arm_small = arm <= max(self.ARM_QUIET, 0.25 * blk)
            if arm > self.ARM_QUIET and not (many and arm_small):
                self._pick_evidence(img)
                self.quiet = 0
            else:
                self.quiet += 1
            if self.arm_seen and arm_small and (many or (self.quiet >= self.quiet_need
                                                         and blk > self.BLOCK_MOVING * self.sub)):
                # arm (nearly) still, blocks moving: swaps have begun
                self.target = self._decide_pick()
                self.phase = 'swap'
                self._start_tracks(self.prev)
                self.log(f'[video] swaps begin at frame {self.n} (off-slot {n_off}, arm {arm}, blk {blk})')
                self._track(img)
        else:
            if arm > self.ARM_MOVING:
                self.notes.append(f'arm moved during swap phase at frame {self.n}')
            self._track(img)
        self.prev = img

    def finish(self):
        if self.slots is None or not self.slots:
            return None
        if self.phase == 'pick':
            self.target = self._decide_pick()
            if self.target is None:
                return None
            s = self.slots[self.target]
            # refresh with blob nearest the slot in the last frame
            u, v = s['u'], s['v']
            if self.prev is not None:
                cand = [b for b in blobs(self.prev, svfilter=False) if b['color'] == s['color']]
                if cand:
                    b = min(cand, key=lambda b: np.hypot(b['u'] - u, b['v'] - v))
                    if np.hypot(b['u'] - u, b['v'] - v) < 8:
                        u, v = b['u'], b['v']
            return {'color': s['color'], 'u': u, 'v': v, 'swapped': False,
                    'margin': getattr(self, 'pick_margin', 0)}
        t = self.tracks[self.target]
        self.log(f'[video] final target track uv=({t["uv"][0]:.1f},{t["uv"][1]:.1f}) coast={t["coast"]}')
        return {'color': t['color'], 'u': float(t['uv'][0]), 'v': float(t['uv'][1]), 'swapped': True,
                'margin': getattr(self, 'pick_margin', 0)}
