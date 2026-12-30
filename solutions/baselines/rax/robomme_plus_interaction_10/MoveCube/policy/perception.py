"""Perception from RGB-D observations (numpy + PIL only)."""
import io, base64, json
import numpy as np
from PIL import Image

def quat2mat(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def decode_png(b64):
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))))

def backproject(meta, cam, depth):
    K = np.array(meta['camera_intrinsics'][cam]['matrix']); p = meta['camera_poses'][cam]
    R = quat2mat(p['quaternion_wxyz']); t = np.array(p['position_m'])
    d = depth.astype(np.float64)*0.001
    H,W = d.shape; u,v = np.meshgrid(np.arange(W)+0.5, np.arange(H)+0.5)
    xc = (u-K[0,2])/K[0,0]*d; yc = -(v-K[1,2])/K[1,1]*d; zc = -d
    P = np.stack([xc,yc,zc],-1) @ R.T + t
    P[depth == 0] = np.nan
    return P

class View:
    """One camera's rgb + world points."""
    def __init__(self, meta, cam, rgb, depth):
        self.cam = cam; self.rgb = rgb[...,:3].astype(int); self.P = backproject(meta, cam, depth)
        self.z = self.P[...,2]

def views_from_reply(meta, imgs):
    """imgs: list of image blocks in order front_rgb, wrist_rgb, front_depth, wrist_depth (per attachments)."""
    att = meta.get('attachments') or []
    arr = {}
    for a in att:
        idx = a['content_index'] - 1
        if 0 <= idx < len(imgs):
            arr[(a['camera'], a['kind'])] = decode_png(imgs[idx]['data'])
    out = {}
    for cam in ('front','wrist'):
        if (cam,'rgb') in arr and (cam,'depth') in arr:
            out[cam] = View(meta, cam, arr[(cam,'rgb')], arr[(cam,'depth')])
    return out

# ---- color masks ----
def red_mask(rgb):
    return (rgb[...,0] > 150) & (rgb[...,1] < 70) & (rgb[...,2] < 70)
def purple_mask(rgb):
    return (np.abs(rgb[...,0]-187) < 45) & (np.abs(rgb[...,1]-90) < 50) & (np.abs(rgb[...,2]-224) < 45)
def teal_mask(rgb):
    return (np.abs(rgb[...,0]-69) < 30) & (np.abs(rgb[...,1]-135) < 35) & (np.abs(rgb[...,2]-138) < 35)

def table_region(P, xlim=(-0.55, 0.30), ylim=(-0.5, 0.5)):
    x, y = P[...,0], P[...,1]
    return (x > xlim[0]) & (x < xlim[1]) & (y > ylim[0]) & (y < ylim[1])

def cube_center(view, top_only=True):
    m = red_mask(view.rgb) & (view.z > 0.01) & (view.z < 0.08)
    if m.sum() < 5: return None, 0
    pts = view.P[m]
    if top_only:
        zt = np.nanpercentile(pts[:,2], 90)
        sel = pts[:,2] > zt - 0.006
        if sel.sum() >= 4: pts = pts[sel]
    return np.nanmedian(pts, 0), int(m.sum())

def cube_yaw(view):
    """Yaw of cube faces (mod 90deg) from top-face points; returns radians in [-pi/4, pi/4)."""
    m = red_mask(view.rgb) & (view.z > 0.01) & (view.z < 0.08)
    if m.sum() < 8: return 0.0
    pts = view.P[m]; zt = np.nanpercentile(pts[:,2], 90); pts = pts[pts[:,2] > zt-0.006][:, :2]
    c = pts.mean(0); best, besta = 1e9, 0.0
    for a in np.radians(np.arange(-45, 45, 2)):
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        q = (pts-c) @ R.T
        area = np.ptp(q[:,0]) * np.ptp(q[:,1])
        if area < best: best, besta = area, a
    return float(besta)

def target_center(view):
    m = purple_mask(view.rgb) & (view.z > -0.01) & (view.z < 0.03)
    if m.sum() < 3: return None, 0
    return np.nanmedian(view.P[m], 0), int(m.sum())

def obstacle_height(view, exclude=None):
    """Max height of scene points over the table region (robot excluded by region heuristics)."""
    P = view.P; ok = table_region(P) & np.isfinite(P[...,2]) & (P[...,2] < 0.4)
    if exclude is not None: ok &= ~exclude
    if ok.sum() == 0: return 0.2
    return float(np.nanpercentile(P[ok][:,2], 99.9))

def find_hook(view):
    """Locate the hook from a top-down (wrist) view. Returns dict(grip, axis, lat, side, length) or None.
    axis: unit xy from handle toward bracket; lat: unit xy toward bracket opening; grip: handle centroid xy."""
    P, rgb, z = view.P, view.rgb, view.z
    low = (z > 0.003) & (z < 0.045) & table_region(P)
    teal = teal_mask(rgb) & (z > 0.008) & (z < 0.045)
    # connected components of low-object mask (4-neighbour flood fill)
    H, W = z.shape; lab = np.zeros((H,W), int); n = 0; comps = []
    ys, xs = np.nonzero(low)
    for y0, x0 in zip(ys, xs):
        if lab[y0,x0]: continue
        n += 1; stack = [(y0,x0)]; lab[y0,x0] = n; pix = []
        while stack:
            y,x = stack.pop(); pix.append((y,x))
            for dy,dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                yy,xx = y+dy, x+dx
                if 0<=yy<H and 0<=xx<W and low[yy,xx] and not lab[yy,xx]:
                    lab[yy,xx] = n; stack.append((yy,xx))
        comps.append(np.array(pix))
    best = None
    for pix in comps:
        if len(pix) < 25: continue
        pts = P[pix[:,0], pix[:,1]]; xy = pts[:,:2]
        tm = teal[pix[:,0], pix[:,1]]
        if tm.sum() < 5: continue
        c = xy.mean(0); X = xy - c; w, v = np.linalg.eigh(X.T @ X); ax = v[:,1]
        s = X @ ax; length = np.ptp(s)
        if length < 0.2 or length > 0.45: continue
        g = xy[tm].mean(0)
        # make axis point from handle to far end
        if (g - c) @ ax > 0: ax = -ax
        # refit axis on shaft part only (exclude bracket end) through the handle centroid
        for _ in range(2):
            s = (xy - g) @ ax
            sh = (s > 0.03) & (s < s.max() - 0.07)
            if sh.sum() < 5: break
            Y = xy[sh] - g; w2, v2 = np.linalg.eigh(Y.T @ Y); ax2 = v2[:,1]
            ax = ax2 if ax2 @ ax > 0 else -ax2
        lat = np.array([-ax[1], ax[0]])
        s = (xy - g) @ ax; t = (xy - g) @ lat
        far = s > s.max() - 0.06
        tf = t[far]
        side = 1.0 if np.median(tf) > 0 else -1.0
        width_far = np.ptp(tf) if len(tf) else 0
        score = width_far
        cand = dict(grip=g, axis=ax, lat=lat*side, side=side, length=float(s.max()), width_far=float(width_far),
                    n=len(pix), handle_z=float(np.nanmax(pts[tm][:,2])), s_max=float(s.max()))
        if best is None or score > best['width_far']: best = cand
    return best

def hook_in_hand(view, tcp, zlo, zhi):
    """Measure held hook from front view at elevated pose. Returns dict(axis angle, s_max, t_prong, pink_top_z) or None."""
    P, rgb, z = view.P, view.rgb, view.z
    band = (z > zlo) & (z < zhi)
    pink = (rgb[...,0] > 190) & (rgb[...,1] > 110) & (rgb[...,1] < 195) & (rgb[...,2] > 90) & (rgb[...,2] < 175) & band
    shaft = (rgb[...,2] > 165) & (np.abs(rgb[...,0]-rgb[...,2]) < 45) & band
    if pink.sum() < 10 or shaft.sum() < 10: return None
    pp = P[pink]; ps = P[shaft]
    # keep shaft points that are away from gripper (> 4 cm) to avoid gripper fingers
    dxy = np.linalg.norm(ps[:,:2]-tcp[:2], axis=1); ps = ps[(dxy > 0.05) & (dxy < 0.35)]
    if len(ps) < 8: return None
    pm = pp[:,:2].mean(0)
    # shaft direction: from TCP through shaft points (line through TCP)
    X = ps[:,:2] - tcp[:2]; w, v = np.linalg.eigh(X.T @ X); ax = v[:,1]
    if (pm - tcp[:2]) @ ax < 0: ax = -ax
    lat = np.array([-ax[1], ax[0]])
    rel = pp[:,:2] - tcp[:2]; s = rel @ ax; t = rel @ lat
    side = 1.0 if np.median(t) > 0 else -1.0
    t = t*side
    s_max = float(np.percentile(s, 97))
    prong = s < s_max - 0.02
    t_prong = float(np.median(t[prong])) if prong.sum() >= 3 else float(np.percentile(t, 90)) - 0.005
    t_shaft = float(np.median(((ps[:,:2]-tcp[:2]) @ lat)*side))
    return dict(angle=float(np.arctan2(ax[1], ax[0])), axis=ax, lat=lat*side, side=side, s_max=s_max,
                t_prong=t_prong, t_shaft=t_shaft, pink_top=float(np.percentile(pp[:,2], 90)), n_pink=int(pink.sum()), n_shaft=len(ps))

def _components(mask):
    H, W = mask.shape; lab = np.zeros((H,W), int); n = 0; comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0,x0]: continue
        n += 1; stack = [(y0,x0)]; lab[y0,x0] = n; pix = []
        while stack:
            y,x = stack.pop(); pix.append((y,x))
            for dy,dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                yy,xx = y+dy, x+dx
                if 0<=yy<H and 0<=xx<W and mask[yy,xx] and not lab[yy,xx]:
                    lab[yy,xx] = n; stack.append((yy,xx))
        comps.append(np.array(pix))
    return comps

def find_tools(view):
    """Elongated low objects with a teal handle. Returns list of dicts with type 'hook' or 'peg'."""
    P, rgb, z = view.P, view.rgb, view.z
    low = (z > 0.003) & (z < 0.05) & table_region(P) & ~red_mask(rgb) & ~purple_mask(rgb)
    teal = teal_mask(rgb) & (z > 0.008) & (z < 0.05)
    out = []
    for pix in _components(low):
        if len(pix) < 20: continue
        pts = P[pix[:,0], pix[:,1]]; xy = pts[:,:2]
        tm = teal[pix[:,0], pix[:,1]]
        if tm.sum() < 4: continue
        g = xy[tm].mean(0)
        c = xy.mean(0); X = xy - c; w, v = np.linalg.eigh(X.T @ X); ax = v[:,1]
        if (g - c) @ ax > 0: ax = -ax
        for _ in range(3):
            s = (xy - g) @ ax
            sh = (s > 0.03) & (s < s.max() - 0.07)
            if sh.sum() < 5: break
            Y = xy[sh] - g; w2, v2 = np.linalg.eigh(Y.T @ Y); ax2 = v2[:,1]
            ax = ax2 if ax2 @ ax > 0 else -ax2
        lat = np.array([-ax[1], ax[0]])
        s = (xy - g) @ ax; t = (xy - g) @ lat
        L = float(s.max())
        if L < 0.12 or L > 0.45 or s.min() < -0.08: continue
        far = s > L - 0.05
        tf = t[far]; width_far = float(np.ptp(tf)) if len(tf) else 0.0
        side = 1.0 if np.median(tf) > 0 else -1.0
        mid = (s > 0.05) & (s < L - 0.08)
        width_mid = float(np.ptp(t[mid])) if mid.sum() > 2 else 0.0
        # fill ratio of the far (working-end) region on a 5mm grid -> pan (filled plate) vs hook (U/L outline)
        fill = 0.0
        if far.sum() > 3 and width_far > 0.03:
            fr_s, fr_t = s[far], t[far]
            gs = np.floor((fr_s - fr_s.min()) / 0.005).astype(int); gt = np.floor((fr_t - fr_t.min()) / 0.005).astype(int)
            occ = len(set(zip(gs.tolist(), gt.tolist())))
            fill = occ / max(1, (gs.max() + 1) * (gt.max() + 1))
        far_z = float(np.nanmedian(pts[far][:,2])) if far.sum() else 0.02
        typ = 'hook' if width_far > 0.045 else 'peg'
        if typ == 'hook' and (fill > 0.7 or (far_z < 0.007 and fill > 0.5)): typ = 'pan'
        if typ == 'peg' and L < 0.2: continue
        out.append(dict(type=typ, fill=float(fill), far_z=far_z, grip=g, axis=ax, lat=lat*side, side=side, s_max=L, length=L, width_far=width_far,
                        width_mid=width_mid, n=len(pix), handle_z=float(np.nanmax(pts[tm][:,2])),
                        tip_z=float(np.nanmax(pts[far][:,2])) if far.sum() else 0.02))
    return out

def height_grid(views, res=0.01, exclude_masks=None, clear_discs=()):
    """Max-height grid over the table from given views. Returns (grid dict-like array, origin, res)."""
    x0, x1, y0, y1 = -0.7, 0.35, -0.6, 0.6
    nx, ny = int((x1-x0)/res)+1, int((y1-y0)/res)+1
    G = np.zeros((nx, ny))
    for k, v in enumerate(views):
        P = v.P; ok = np.isfinite(P[...,2]) & (P[...,2] < 0.45) & (P[...,2] > 0.003)
        if exclude_masks is not None and exclude_masks[k] is not None: ok &= ~exclude_masks[k]
        pts = P[ok]
        ix = ((pts[:,0]-x0)/res).astype(int); iy = ((pts[:,1]-y0)/res).astype(int)
        good = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        np.maximum.at(G, (ix[good], iy[good]), pts[good,2])
    gx = x0 + (np.arange(nx)+0.5)*res; gy = y0 + (np.arange(ny)+0.5)*res
    for (cx, cy), rad in clear_discs:
        D = (gx[:,None]-cx)**2 + (gy[None,:]-cy)**2 < rad**2
        G[D] = 0.0
    return dict(G=G, x0=x0, y0=y0, res=res)

def grid_max(hg, pts_xy, radius=0.0):
    G, x0, y0, res = hg['G'], hg['x0'], hg['y0'], hg['res']
    r = int(np.ceil(radius/res)); m = 0.0
    for x, y in pts_xy:
        ix = int((x-x0)/res); iy = int((y-y0)/res)
        a, b = max(ix-r, 0), min(ix+r+1, G.shape[0]); c, d = max(iy-r, 0), min(iy+r+1, G.shape[1])
        if a < b and c < d: m = max(m, float(G[a:b, c:d].max()))
    return m

def yellow_mask(rgb):
    return (rgb[...,0] > 150) & (rgb[...,1] > 130) & (rgb[...,2] < 90) & (rgb[...,0] - rgb[...,2] > 90)

def blue_mask(rgb):
    return (rgb[...,2] > 120) & (rgb[...,2] - rgb[...,0] > 40) & (rgb[...,1] > 100)

def ball_center(view, near=None, radius=None):
    """Yellow ball on/above table: returns (center xyz estimate, n). Center = visible-surface median shifted
    away from the camera by ~0.6 r, z = top - r."""
    m = yellow_mask(view.rgb) & np.isfinite(view.z) & (view.z > 0.003) & (view.z < 0.3) & table_region(view.P)
    if near is not None and radius is not None:
        m &= np.linalg.norm(view.P[..., :2] - np.asarray(near[:2]), axis=-1) < radius
    if m.sum() < 5: return None, int(m.sum())
    comps = _components(m); pix = max(comps, key=len)
    P = view.P[pix[:, 0], pix[:, 1]]
    if len(P) < 5: return None, len(P)
    med = np.median(P, 0); top = np.percentile(P[:, 2], 95); r = 0.0205
    return np.array([med[0], med[1], top - r]), len(P)

def ramp_fit(view, seed=0):
    """Fit the blue ramp's sloped top plane. Returns dict(down (unit xy downhill), coef (z=a x+b y+c), slope (rad),
    low_edge, high_edge, s_range, t_range, zmax) or None."""
    m = blue_mask(view.rgb) & np.isfinite(view.z) & (view.z > 0.01) & (view.z < 0.3)
    comps = _components(m)
    if not comps: return None
    pix = max(comps, key=len)
    if len(pix) < 100: return None
    P = view.P[pix[:, 0], pix[:, 1]]
    rng = np.random.default_rng(seed); best = None
    for _ in range(300):
        smp = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(smp[1] - smp[0], smp[2] - smp[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n = n / nn
        if abs(n[2]) < 0.3 or abs(n[2]) > 0.995: continue
        inl = np.abs((P - smp[0]) @ n) < 0.004
        if best is None or inl.sum() > best[0]: best = (int(inl.sum()), inl)
    if best is None: return None
    Q = P[best[1]]
    A = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]; coef, *_ = np.linalg.lstsq(A, Q[:, 2], rcond=None)
    g = coef[:2]; down = -g / max(np.linalg.norm(g), 1e-9)
    lat = np.array([-down[1], down[0]])
    s = Q[:, :2] @ down; t = Q[:, :2] @ lat
    return dict(down=down, lat=lat, coef=coef, slope=float(np.arctan(np.linalg.norm(g))), n_inl=best[0],
                s_range=(float(s.min()), float(s.max())), t_range=(float(t.min()), float(t.max())),
                zmax=float(Q[:, 2].max()),
                low_edge=Q[s > s.max() - 0.01][:, :2].mean(0), high_edge=Q[s < s.min() + 0.01][:, :2].mean(0))

def ramp_z(rp, xy):
    a, b, c = rp['coef']; return float(a * xy[0] + b * xy[1] + c)

# ---- cue lever (vertical dark post on a rod that pivots/slides in a bracket) ----
def dark_post_mask(rgb):
    r, g, b = rgb[...,0], rgb[...,1], rgb[...,2]
    return (r < 125) & (r > 45) & (np.abs(r-g) < 22) & (b-r > 3) & (b-r < 40)

def find_lever(views, log=None):
    """Returns dict(post, post_top, pivot, u_tip (unit, pivot->tip), r_post, r_tip, rod_z) or None."""
    pts_post, pts_all = [], []
    for cam in ('front', 'wrist'):
        v = views.get(cam)
        if v is None: continue
        P = v.P; ok = np.isfinite(P[...,2]) & table_region(P) & (P[...,2] < 0.2)
        m = ok & dark_post_mask(v.rgb) & (P[...,2] > 0.07)
        if m.sum() >= 5: pts_post.append(P[m])
        q = ok & (P[...,2] > 0.008) & ~red_mask(v.rgb) & ~yellow_mask(v.rgb) & ~purple_mask(v.rgb)
        pts_all.append(np.c_[P[q], v.rgb[q]])
    if not pts_post: return None
    pp = np.concatenate(pts_post)
    # largest xy cluster of post points
    sub = pp[::max(1, len(pp)//300), :2]
    cnt = [(np.linalg.norm(pp[:, :2] - q, axis=1) < 0.015).sum() for q in sub]
    c0 = sub[int(np.argmax(cnt))]
    for _ in range(3):
        d = np.linalg.norm(pp[:, :2] - c0, axis=1); sel = d < 0.03
        if sel.sum() < 5: return None
        c0 = np.median(pp[sel, :2], 0)
    top = float(np.percentile(pp[sel, 2], 95))
    # post center: use points of the top region (top face), its xy median
    tsel = sel & (pp[:, 2] > top - 0.01)
    post = np.median(pp[tsel, :2], 0) if tsel.sum() >= 3 else c0
    A = np.concatenate(pts_all)
    P3 = A[:, :3]; col = A[:, 3:]
    # rod: thin low points (z 0.012..0.031); search the ray from the post with max support
    rod = (P3[:, 2] > 0.012) & (P3[:, 2] < 0.031)
    R2 = P3[rod, :2] - post
    best = (-1, 0.0)
    for a in np.radians(np.arange(-180, 180, 1.0)):
        u = np.array([np.cos(a), np.sin(a)])
        s_ = R2 @ u; t_ = R2 @ np.array([-u[1], u[0]])
        n = int(((s_ > 0.02) & (s_ < 0.45) & (np.abs(t_) < 0.006)).sum())
        if n > best[0]: best = (n, a)
    a0 = best[1]; best = (-1, a0)
    for a in a0 + np.radians(np.arange(-1.5, 1.51, 0.1)):
        u = np.array([np.cos(a), np.sin(a)])
        s_ = R2 @ u; t_ = R2 @ np.array([-u[1], u[0]])
        n = int(((s_ > 0.02) & (s_ < 0.45) & (np.abs(t_) < 0.004)).sum())
        if n > best[0]: best = (n, a)
    a = best[1]; u = np.array([np.cos(a), np.sin(a)]); nrm = np.array([-u[1], u[0]])
    s_ = R2 @ u; t_ = R2 @ nrm
    on = (s_ > 0.02) & (s_ < 0.5) & (np.abs(t_) < 0.007)
    if on.sum() < 5: return None
    ss = np.sort(s_[on]); gaps = np.where(np.diff(ss) > 0.03)[0]
    L_tip = float(ss[gaps[0]] if len(gaps) else ss[-1]) + 0.008      # post -> tip distance
    # bracket: points z 0.036..0.052 near the ray
    Q = P3[:, :2] - post; sq = Q @ u; tq = Q @ nrm
    br = (P3[:, 2] > 0.036) & (P3[:, 2] < 0.052) & (sq > 0.02) & (sq < L_tip - 0.03) & (np.abs(tq) < 0.035)
    if br.sum() < 8: return None
    sb = np.sort(sq[br]); 
    # densest 6cm window along the ray
    k = [((sb >= x) & (sb < x + 0.06)).sum() for x in sb]; x0 = sb[int(np.argmax(k))]
    inb = br & (sq >= x0) & (sq < x0 + 0.06)
    xc = float(np.median(sq[inb]))
    inb = br & (np.abs(sq - xc) < 0.045)
    s_piv = float((np.percentile(sq[inb], 2) + np.percentile(sq[inb], 98)) / 2)
    t_off = float(np.median(t_[on]))
    pivot = post + s_piv * u + t_off * nrm
    r_post = s_piv; r_tip = L_tip - s_piv; lat_post = -t_off
    cb = post + s_piv * u
    out = dict(post=post, post_top=top, pivot=pivot, u_tip=u, r_post=r_post, r_tip=r_tip,
               lat_post=lat_post, n_rod=int(on.sum()), n_br=int(br.sum()), bracket_raw=cb)
    if log: log('lever', {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v)) for k, v in out.items()})
    return out

def rod_angle(views, pivot, a_hint=None, span_deg=180):
    """Angle (pivot->tip) of the low rod around a known pivot; returns (angle, support, r_tip)."""
    pts = []
    for cam in ('front', 'wrist'):
        v = views.get(cam)
        if v is None: continue
        P = v.P; ok = np.isfinite(P[...,2]) & (P[...,2] > 0.012) & (P[...,2] < 0.031) & ~red_mask(v.rgb)
        pts.append(P[ok][:, :2])
    if not pts: return None
    R2 = np.concatenate(pts) - pivot
    d = np.linalg.norm(R2, axis=1); R2 = R2[(d > 0.05) & (d < 0.45)]
    def score(a, w):
        u = np.array([np.cos(a), np.sin(a)]); s = R2 @ u; t = R2 @ np.array([-u[1], u[0]])
        return int(((s > 0) & (np.abs(t) < w)).sum())
    c = 0.0 if a_hint is None else a_hint
    grid = c + np.radians(np.arange(-span_deg, span_deg, 1.0))
    a0 = max(grid, key=lambda a: score(a, 0.006))
    a1 = max(a0 + np.radians(np.arange(-1.5, 1.51, 0.1)), key=lambda a: score(a, 0.004))
    u = np.array([np.cos(a1), np.sin(a1)]); s = R2 @ u; t = R2 @ np.array([-u[1], u[0]])
    on = (s > 0) & (np.abs(t) < 0.006); ss = np.sort(s[on])
    if len(ss) < 5: return None
    gaps = np.where(np.diff(ss) > 0.03)[0]
    r_tip = float(ss[gaps[0]] if len(gaps) else ss[-1]) + 0.008
    return float(np.arctan2(np.sin(a1), np.cos(a1))), int(on.sum()), r_tip

def rod_line(views, p_guess, a_guess, r_lo=0.05, r_hi=0.40, width=0.012):
    """Free 2D line fit to the low rod near a guessed line (through p_guess at angle a_guess, rays with s>0).
    Returns (point_on_line (closest to p_guess), angle (same sense as a_guess), n_points, s_max)."""
    pts = []
    for cam in ('front', 'wrist'):
        v = views.get(cam)
        if v is None: continue
        P = v.P; ok = np.isfinite(P[...,2]) & (P[...,2] > 0.012) & (P[...,2] < 0.031) & ~red_mask(v.rgb)
        pts.append(P[ok][:, :2])
    if not pts: return None
    Q = np.concatenate(pts) - p_guess
    u = np.array([np.cos(a_guess), np.sin(a_guess)])
    for w in (width, 0.006, 0.004):
        nrm = np.array([-u[1], u[0]]); s = Q @ u; t = Q @ nrm
        sel = (s > r_lo) & (s < r_hi) & (np.abs(t) < w)
        if sel.sum() < 20: return None
        X = Q[sel]; c = X.mean(0); _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
        d = Vt[0] if Vt[0] @ u > 0 else -Vt[0]
        u = d
        # re-center the guessed line on the fit
        p_line = c - (c @ u) * u      # point on the fitted line closest to p_guess (origin)
        Q2 = Q - p_line; Q = Q2; p_guess = p_guess + p_line
    s = Q @ u; t = Q @ np.array([-u[1], u[0]])
    on = (s > r_lo) & (s < 0.5) & (np.abs(t) < 0.005)
    ss = np.sort(s[on]); gaps = np.where(np.diff(ss) > 0.03)[0] if len(ss) else []
    s_max = float(ss[gaps[0]] if len(gaps) else (ss[-1] if len(ss) else 0.0))
    return p_guess, float(np.arctan2(u[1], u[0])), int(on.sum()), s_max

def line_intersect(p0, a0, p1, a1):
    u0 = np.array([np.cos(a0), np.sin(a0)]); u1 = np.array([np.cos(a1), np.sin(a1)])
    A = np.c_[u0, -u1]
    if abs(np.linalg.det(A)) < 0.05: return None
    t = np.linalg.solve(A, np.asarray(p1) - np.asarray(p0)); return np.asarray(p0) + t[0] * u0
