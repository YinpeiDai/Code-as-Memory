"""Global (window) data association for identical moving containers.

Given labelled anchor positions at t_a and a window of per-frame detections up to t_b where all N
containers are visible, build confident tracklets and link them with a min-cost flow so that each
label follows exactly one path. Returns the labelled positions at t_b.
"""
import numpy as np


def clean_dets(frame, typ_area, ex_r=0.07, ex_z=0.2, amin=0.3, amax=1.6):
    t, dets, tcp = frame['t'], frame['dets'], frame.get('tcp')
    out = []
    for d in dets:
        a = d['area']
        if typ_area and (a < amin * typ_area or a > amax * typ_area):
            continue
        if tcp is not None and tcp[2] < ex_z and np.hypot(d['xy'][0] - tcp[0], d['xy'][1] - tcp[1]) < ex_r:
            continue
        out.append(np.asarray(d['xy'], float))
    for q in frame.get('forced', []):
        out = [p for p in out if np.hypot(*(p - q)) > 0.05]
        out.append(np.asarray(q, float))
    return out


def build_tracklets(frames, anchor_xy, typ_area, link=0.012, amb=0.02):
    """frames: list of dict(t, dets, tcp) strictly after the anchor time. anchor_xy: (N,2) at frames[0]['t']-?"""
    tracklets = [dict(pts=[(None, np.asarray(p, float))], anchor=i) for i, p in enumerate(anchor_xy)]
    active = list(range(len(tracklets)))
    for fr in frames:
        t = fr['t']
        D = clean_dets(fr, typ_area)
        prev = [tracklets[k]['pts'][-1][1] for k in active]
        newactive = []
        usedD = set()
        if prev and D:
            P = np.array(prev); Q = np.array(D)
            C = np.linalg.norm(P[:, None] - Q[None], axis=2)
            for a in range(len(P)):
                j = int(np.argmin(C[a]))
                if C[a, j] > link:
                    continue
                if int(np.argmin(C[:, j])) != a:
                    continue
                s1 = np.partition(C[a], 1)[1] if C.shape[1] > 1 else 9
                s2 = np.partition(C[:, j], 1)[1] if C.shape[0] > 1 else 9
                if s1 < C[a, j] + amb or s2 < C[a, j] + amb:
                    continue
                k = active[a]
                tracklets[k]['pts'].append((t, Q[j]))
                newactive.append(k); usedD.add(j)
        for j, q in enumerate(D):
            if j not in usedD:
                tracklets.append(dict(pts=[(t, q)], anchor=None))
                newactive.append(len(tracklets) - 1)
        active = newactive
    return tracklets, active


def _vel(pts, end=True, n=5):
    ps = [p for p in pts if p[0] is not None]
    if len(ps) < 2:
        return np.zeros(2)
    seg = ps[-n:] if end else ps[:n]
    dt = seg[-1][0] - seg[0][0]
    return (seg[-1][1] - seg[0][1]) / max(1, dt)


def solve(frames, anchor_xy, anchor_t, typ_area, vmax=0.0095, maxgap=120, reward=1.0, log=None):
    """Returns (final_xy (N,2) in anchor order or None, info)."""
    import networkx as nx
    tracklets, active = build_tracklets(frames, anchor_xy, typ_area)
    N = len(anchor_xy)
    tb = frames[-1]['t']
    ends = [k for k in active if tracklets[k]['pts'][-1][0] == tb]
    if len(ends) < N:
        return None, dict(reason='ends<N', ends=len(ends))
    for tr in tracklets:
        tr['t0'] = tr['pts'][0][0] if tr['pts'][0][0] is not None else anchor_t
        tr['t1'] = tr['pts'][-1][0] if tr['pts'][-1][0] is not None else anchor_t
        tr['p0'] = tr['pts'][0][1]; tr['p1'] = tr['pts'][-1][1]
        tr['v0'] = _vel(tr['pts'], end=False); tr['v1'] = _vel(tr['pts'], end=True)
        tr['len'] = len(tr['pts'])
    G = nx.DiGraph()
    S, T = 'S', 'T'
    G.add_node(S, demand=-N); G.add_node(T, demand=N)
    SC = 100
    for k, tr in enumerate(tracklets):
        G.add_edge(('i', k), ('o', k), capacity=1, weight=int(-reward * SC * min(tr['len'], 30)))
        if tr['anchor'] is not None:
            G.add_edge(S, ('i', k), capacity=1, weight=0)
    for k in ends:
        G.add_edge(('o', k), T, capacity=1, weight=0)
    # sort by start time for linking
    order = sorted(range(len(tracklets)), key=lambda k: tracklets[k]['t0'])
    for a, ta in enumerate(tracklets):
        if a in ends and ta['t1'] == tb:
            continue
        for b in order:
            tb_ = tracklets[b]
            if b == a or tracklets[b]['anchor'] is not None:
                continue
            g = tb_['t0'] - ta['t1']
            if g < 1:
                continue
            if g > maxgap:
                continue
            dist = np.linalg.norm(tb_['p0'] - ta['p1'])
            if dist > vmax * g + 0.02:
                continue
            gf = min(g, 10)
            e1 = np.linalg.norm(tb_['p0'] - (ta['p1'] + ta['v1'] * gf))
            e2 = np.linalg.norm(ta['p1'] - (tb_['p0'] - tb_['v0'] * gf))
            sig = 0.006 + 0.004 * g
            c = 0.5 * ((e1 / sig) ** 2 + (e2 / sig) ** 2) + 0.2 * g
            G.add_edge(('o', a), ('i', b), capacity=1, weight=int(SC * min(c, 400)))
    try:
        flow = nx.min_cost_flow(G)
    except Exception as ex:  # infeasible
        return None, dict(reason='flow:' + str(ex)[:80])
    final = np.zeros((N, 2)); paths = []
    for k, tr in enumerate(tracklets):
        if tr['anchor'] is None or flow[S].get(('i', k), 0) < 1:
            continue
        cur = k; path = [k]
        while True:
            nxt = [v for v, f in flow[('o', cur)].items() if f > 0]
            if not nxt or nxt[0] == T:
                break
            cur = nxt[0][1]; path.append(cur)
        final[tr['anchor']] = tracklets[cur]['p1']
        paths.append(path)
    return final, dict(ntracklets=len(tracklets), paths=paths)
