import numpy as np

def gray(img):
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3:
        img = img[..., :3].mean(-1)
    return img

def match_template(img_gray, tmpl, top, left, search=14):
    """Exhaustive NCC around nominal (top,left). Returns (dv, du, score) with sub-pixel refinement."""
    th, tw = tmpl.shape
    t = tmpl - tmpl.mean(); tn = np.sqrt((t * t).sum()) + 1e-9
    H, W = img_gray.shape
    best = (-2, 0, 0)
    S = np.full((2 * search + 1, 2 * search + 1), -2.0)
    for dv in range(-search, search + 1):
        for du in range(-search, search + 1):
            r, c = top + dv, left + du
            if r < 0 or c < 0 or r + th > H or c + tw > W:
                continue
            p = img_gray[r:r + th, c:c + tw]
            p = p - p.mean()
            s = (p * t).sum() / (np.sqrt((p * p).sum()) * tn + 1e-9)
            S[dv + search, du + search] = s
            if s > best[0]:
                best = (s, dv, du)
    s, dv, du = best
    i, j = dv + search, du + search
    fv = fu = 0.0
    if 0 < i < 2 * search and S[i - 1, j] > -2 and S[i + 1, j] > -2:
        den = S[i - 1, j] - 2 * S[i, j] + S[i + 1, j]
        if den < 0: fv = 0.5 * (S[i - 1, j] - S[i + 1, j]) / den
    if 0 < j < 2 * search and S[i, j - 1] > -2 and S[i, j + 1] > -2:
        den = S[i, j - 1] - 2 * S[i, j] + S[i, j + 1]
        if den < 0: fu = 0.5 * (S[i, j - 1] - S[i, j + 1]) / den
    return dv + fv, du + fu, s
