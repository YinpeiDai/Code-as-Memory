"""Obstacle- and reach-aware planning of 1-2 leg cube pushes/pulls with a held tool (or bare gripper).

A leg moves the cube from c to q along u = unit(q-c). The tool shaft direction d (from TCP to the
working end) may be rotated by alpha from the nominal direction (u for peg push, -u for hook pull).
"""
import numpy as np
from perception import grid_max

BASE = np.array([-0.615, 0.0])
REACH_MIN, REACH_MAX = 0.40, 0.768
X_MAX = 0.20

def unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-9)

def rot90(v):
    return np.array([-v[1], v[0]])

def rot(a, v):
    c, s = np.cos(a), np.sin(a); return np.array([c*v[0]-s*v[1], s*v[0]+c*v[1]])

def reach_ok(xy, lo=REACH_MIN, hi=REACH_MAX):
    d = float(np.linalg.norm(np.asarray(xy[:2]) - BASE))
    return lo <= d <= hi and xy[0] <= X_MAX and abs(xy[1]) <= 0.55

class ToolModel:
    """kind: 'peg' (push), 'hook' (pull), 'gripper' (push with closed fingers)."""
    R_BALL = 0.02
    def __init__(self, kind, L=0.33, s_c=0.27, t_c=0.035, side=1.0):
        self.kind, self.L, self.s_c, self.t_c, self.side = kind, L, s_c, t_c, side

    def alphas(self):
        """Modes (alpha, s_k): s_k None = working end leads; s_k = contact distance along shaft (side sweep)."""
        if self.kind == 'peg':
            m = [(np.radians(a), None) for a in (0, 15, -15, 30, -30, 45, -45, 60, -60, 70, -70, 78, -78)]
            if getattr(self, 'tip_only', False): return m
            for sk in (0.20, 0.25, 0.15, self.L - 0.05):
                m += [(np.radians(90), sk), (np.radians(-90), sk)]
            return m
        if self.kind == 'hook':
            return [(np.radians(a), None) for a in (0, 10, -10, 20, -20)]
        return [(0.0, None)]

    def shaft(self, u, alpha):
        base = u if self.kind in ('peg', 'gripper') else -u
        return unit(rot(alpha, base))

    def tcp_for(self, cpos, u, mode=(0.0, None), gap=0.0):
        """TCP xy when cube center at cpos, motion u; gap = extra clearance before contact."""
        cpos = np.asarray(cpos[:2], float)
        alpha, sk = mode[0], mode[1]
        d = self.shaft(u, alpha)
        if self.kind == 'peg' and sk is not None:
            P = cpos - (0.02 + 0.008 + gap) * u
            return P - sk * d
        if self.kind == 'peg':
            B = cpos - (0.02 + self.R_BALL + gap) * u
            return B - self.L * d
        if self.kind == 'gripper':
            return cpos - (0.032 + gap) * u
        lat = rot90(d) * self.side
        return cpos - (self.s_c - gap) * d - self.t_c * lat

    def footprint(self, tcp, u, mode=(0.0, None)):
        """List of (xy, radius, max_height) that must be clear for this pose."""
        pts = []; d = self.shaft(u, mode[0])
        if self.kind == 'peg':
            for s in np.linspace(0.07, self.L - 0.02, 10):
                pts.append((tcp + s*d, 0.012, 0.035))
            pts.append((tcp + self.L*d, 0.022, 0.035))
        elif self.kind == 'hook':
            lat = rot90(d) * self.side
            for s in np.linspace(0.07, self.s_c + 0.03, 10):
                pts.append((tcp + s*d, 0.012, 0.035))
            for t in np.linspace(0, self.t_c*2 + 0.005, 5):
                pts.append((tcp + (self.s_c + 0.03)*d + t*lat, 0.012, 0.035))
        pts.append((tcp, 0.035, 0.03))   # fingers
        pts.append((tcp, 0.07, 0.06))    # hand body
        # arm rises toward the base: require clearance growing with distance
        b = unit(BASE - tcp)
        for h in (0.08, 0.14, 0.2):
            pts.append((tcp + h*b, 0.04, 0.06 + h))
        return pts

def pose_ok(hg, tool, tcp, u, alpha=(0.0, None)):
    if not reach_ok(tcp): return False, 'reach %.3f' % np.linalg.norm(tcp - BASE)
    for xy, r, hmax in tool.footprint(tcp, u, alpha):
        h = grid_max(hg, [xy], r)
        if h > hmax: return False, 'obst h=%.3f at %s' % (h, np.round(xy, 3))
    return True, ''

def leg_ok(hg, tool, c, q, alpha, gap=0.065):
    c = np.asarray(c[:2], float); q = np.asarray(q[:2], float)
    u = unit(q - c)
    s_tcp = tool.tcp_for(c, u, alpha, gap); e_tcp = tool.tcp_for(q, u, alpha)
    n = max(3, int(np.linalg.norm(e_tcp - s_tcp) / 0.03) + 1)
    for a in np.linspace(0, 1, n):
        ok, why = pose_ok(hg, tool, s_tcp*(1-a) + e_tcp*a, u, alpha)
        if not ok: return False, why
    return True, ''

def best_alpha(hg, tool, c, q, alpha_pref=None):
    """Smallest feasible |alpha| (or closest to alpha_pref) for leg c->q; None if infeasible."""
    al = [a for a in tool.alphas() if mstr(a) not in getattr(tool, 'excluded', set())]
    if alpha_pref is not None:
        al.sort(key=lambda a: abs(a[0] - alpha_pref[0]) + 0.3*abs(a[0]))
    last = ''
    for a in al:
        for gap in (0.065, 0.035, 0.02):
            ok, why = leg_ok(hg, tool, c, q, a, gap=gap)
            if ok: return (a[0], a[1], gap), ''
            if not why.startswith('obst'): break
        last = why
    return None, last

def wrapa(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def yaw_feasible(tool, legs, phis, ymax):
    """Some grasp offset phi keeps every leg's hand yaw (= shaft angle - phi) within +-ymax."""
    if phis is None: return True
    for phi in phis:
        ok = True
        for c0, q0, m0 in legs:
            d = tool.shaft(unit(np.asarray(q0[:2]) - np.asarray(c0[:2])), m0[0])
            if abs(wrapa(np.arctan2(d[1], d[0]) - phi)) > ymax: ok = False; break
        if ok: return True
    return False

def plan(hg, tool, c, q, log=print, alpha_pref=None, phis=None, ymax=np.radians(105)):
    """Returns list of legs (c_i, q_i, alpha_i). phis: allowed grasp offsets (shaft angle - hand yaw);
    legs needing hand yaw beyond +-ymax are avoided (wrist snaps near the yaw limits)."""
    # peg: the demo pushes with the BALL TIP (working end leads); side sweeps only as a last resort
    tip_opts = (True, False) if tool.kind == 'peg' else (False,)
    try:
        for tip in tip_opts:
            tool.tip_only = tip
            if phis is not None:
                for ym in (ymax, ymax + np.radians(12), ymax + np.radians(25)):
                    out = _plan(hg, tool, c, q, log, alpha_pref, phis, ym)
                    if out:
                        log('plan (tip_only=%s) within hand-yaw limit %.0f deg' % (tip, np.degrees(ym))); return out
            out = _plan(hg, tool, c, q, log, alpha_pref, None, ymax)
            if out:
                log('plan (tip_only=%s) without yaw limit' % tip); return out
        return []
    finally:
        tool.tip_only = False

def _plan(hg, tool, c, q, log, alpha_pref, phis, ymax):
    c = np.asarray(c[:2], float); q = np.asarray(q[:2], float)
    a, why = best_alpha(hg, tool, c, q, alpha_pref)
    if a is not None and not yaw_feasible(tool, [(c, q, a)], phis, ymax):
        al = [b for b in tool.alphas() if mstr(b) not in getattr(tool, 'excluded', set())
              and yaw_feasible(tool, [(c, q, b)], phis, ymax) and leg_ok(hg, tool, c, q, b)[0]]
        a = al[0] if al else None
        why = 'yaw limit'
    if a is not None:
        log('direct leg ok mode', mstr(a))
        return [(c, q, a)]
    log('direct leg infeasible:', why)
    best = None
    for phi in np.radians(np.arange(0, 360, 15)):
        e = np.array([np.cos(phi), np.sin(phi)])
        for dist in np.arange(0.04, 0.27, 0.03):
            m = c + dist*e
            if grid_max(hg, [m], 0.03) > 0.012: continue
            if abs(m[1]) > 0.45 or m[0] > 0.15 or m[0] < -0.45: continue
            cost0 = dist + np.linalg.norm(q - m)
            if best is not None and cost0 >= best[0]: continue
            a1, _ = best_alpha(hg, tool, c, m)
            if a1 is None: continue
            a2, _ = best_alpha(hg, tool, m, q)
            if a2 is None: continue
            if not yaw_feasible(tool, [(c, m, a1), (m, q, a2)], phis, ymax): continue
            cost = cost0 + 0.03*(abs(a1[0]) + abs(a2[0]))
            if best is None or cost < best[0]: best = (cost, m, a1, a2)
    if best is None:
        log('no feasible plan')
        return []
    log('2-leg plan via', np.round(best[1], 3), 'cost %.3f' % best[0], 'modes', mstr(best[2]), mstr(best[3]))
    return [(c, best[1], best[2]), (best[1], q, best[3])]

def mstr(m):
    return '(%.0f,%s)' % (np.degrees(m[0]), 'end' if m[1] is None else '%.2f' % m[1]) + ('' if len(m) < 3 or m[2] >= 0.06 else 'g%.0f' % (m[2]*1000))

def tool_discs(t, r=0.03):
    """Discs covering a detected tool lying on the table (so the carried tool is not an obstacle)."""
    out = []
    for s in np.arange(-0.03, t['s_max'] + 0.011, 0.02):
        out.append((t['grip'] + s*t['axis'], r))
    if t['type'] == 'hook':
        for s in (t['s_max'] - 0.05, t['s_max'] - 0.02):
            for tt in (0.03, 0.06, 0.08):
                out.append((t['grip'] + s*t['axis'] + tt*t['lat'], r))
    return out
