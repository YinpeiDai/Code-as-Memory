"""Shell-game tracking of containers in the front-camera conditioning video."""
import numpy as np

COLORS = ('red', 'green', 'blue')
TOP_EXCLUDE = 32  # robot base rows at the top of the front image


def white_mask(rgb):
    rgb = np.asarray(rgb)[..., :3].astype(np.float32)
    mx = rgb.max(-1); mn = rgb.min(-1)
    s = (mx - mn) / np.maximum(mx, 1.0)
    m = (s < 0.18) & (mx > 120)
    m[:TOP_EXCLUDE] = False
    return m


def cube_masks(rgb):
    rgb = np.asarray(rgb)[..., :3].astype(np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    out = {'red': (r > 150) & (g < 80) & (b < 80),
           'green': (g > 130) & (r < 100) & (b < 100),
           'blue': (b > 130) & (r < 80) & (g < 80)}
    for m in out.values():
        m[:TOP_EXCLUDE] = False
    weak = [c for c, m in out.items() if m.sum() < 3]
    if weak:
        # fallback for other shades: hue / saturation ranges
        mx = rgb.max(-1); mn = rgb.min(-1)
        sat = (mx - mn) / np.maximum(mx, 1)
        dlt = np.maximum(mx - mn, 1)
        h = np.where(mx == r, ((g - b) / dlt) % 6, np.where(mx == g, (b - r) / dlt + 2, (r - g) / dlt + 4)) * 60.0
        base = (sat > 0.5) & (mx > 70)
        hue = {'red': (h < 12) | (h > 345), 'green': (h > 90) & (h < 155), 'blue': (h > 200) & (h < 250)}
        for c in weak:
            m = base & hue[c]
            m[:TOP_EXCLUDE] = False
            out[c] = m
    return out


def label(mask):
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        return lab, n
    except Exception:
        h, w = mask.shape
        lab = np.zeros((h, w), np.int32); n = 0
        for y0, x0 in zip(*np.nonzero(mask)):
            if lab[y0, x0]:
                continue
            n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
            while stack:
                y, x = stack.pop()
                for yy, xx in ((y+1, x), (y-1, x), (y, x+1), (y, x-1)):
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n; stack.append((yy, xx))
        return lab, n


def blobs(mask, minarea=15):
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) >= minarea:
            out.append({'x': float(xs.mean()), 'y': float(ys.mean()), 'area': int(len(ys)),
                        'pts': np.stack([xs, ys], 1).astype(np.float32)})
    return out


def kmeans(pts, centers, iters=15):
    c = np.array(centers, np.float32).copy()
    for _ in range(iters):
        d = ((pts[:, None, :] - c[None]) ** 2).sum(-1)
        a = d.argmin(1)
        new = c.copy()
        for k in range(len(c)):
            sel = pts[a == k]
            if len(sel):
                new[k] = sel.mean(0)
        if np.abs(new - c).max() < 0.05:
            c = new; break
        c = new
    return c


def split_blobs(bl, single_area):
    """Split merged blobs into round(area/single_area) parts with k-means."""
    cents = []
    for b in bl:
        k = max(1, int(round(b['area'] / single_area)))
        if k == 1:
            cents.append((b['x'], b['y']))
        else:
            p = b['pts']
            order = np.argsort(p[:, 0] + 0.01 * p[:, 1])
            init = [p[order[int((i + 0.5) * len(p) / k)]] for i in range(k)]
            for c in kmeans(p, init):
                cents.append((float(c[0]), float(c[1])))
    return cents


def analyse(frames, log=print):
    """frames: ordered list of front RGB arrays. Returns dict with final positions and contents."""
    n = len(frames)
    # 1. cubes: last frame where each colour is visible before containers cover them
    cube_pos = {}
    first_cont = None
    for i, f in enumerate(frames):
        wm = white_mask(f)
        big = [b for b in blobs(wm, 150)]
        if big and sum(b['area'] for b in big) > 600:
            first_cont = i
            break
        for c, m in cube_masks(f).items():
            bl = blobs(m, 3)
            if bl:
                b = max(bl, key=lambda b: b['area'])
                cube_pos[c] = (b['x'], b['y'])
    if first_cont is None:
        raise RuntimeError('no containers found in video')
    log(f'cubes {cube_pos} first container frame {first_cont}/{n}')
    # 2. initial containers: use the frame (among a few after placement) with the most separate blobs
    best = None
    for i in range(first_cont, first_cont + 1):
        bl = blobs(white_mask(frames[i]), 150)
        if best is None or len(bl) > len(best[1]):
            best = (i, bl)
    i0, bl = best
    # containers are dropped onto the cubes: seed one centre per cube, then add
    # any remaining white blob far from every cube as an extra (empty) container.
    m0 = white_mask(frames[i0])
    ys, xs = np.nonzero(m0)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    cents = [cube_pos[c] for c in COLORS if c in cube_pos]
    if cents:
        d = np.sqrt(((pts[:, None, :] - np.array(cents, np.float32)[None]) ** 2).sum(-1)).min(1)
        rest = np.zeros_like(m0)
        far = d > 20
        rest[ys[far], xs[far]] = True
    else:
        rest = m0
    for b in blobs(rest, 200):
        k = max(1, int(round(b['area'] / 430.0)))
        if k == 1:
            cents.append((b['x'], b['y']))
        else:
            for c in split_blobs([b], b['area'] / k):
                cents.append(c)
    cents = [tuple(c) for c in kmeans(pts, cents)]
    tracks = np.array(cents, np.float32)
    N = len(tracks)
    content = [None] * N
    for c, p in cube_pos.items():
        d = np.hypot(tracks[:, 0] - p[0], tracks[:, 1] - p[1])
        content[int(d.argmin())] = c
    log(f'init frame {i0}: {N} containers {np.round(tracks,1).tolist()} contents {content}')
    vel = np.zeros_like(tracks)
    prev_i = i0
    for i in range(i0 + 1, n):
        m = white_mask(frames[i])
        ys, xs = np.nonzero(m)
        if len(xs) < 100:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        pred = tracks + vel * 0.8
        new = kmeans(pts, pred)
        vel = new - tracks
        tracks = new
        prev_i = i
    log(f'final {np.round(tracks,1).tolist()}')
    return {'positions': tracks.tolist(), 'contents': content, 'cubes': cube_pos, 'n': N}
