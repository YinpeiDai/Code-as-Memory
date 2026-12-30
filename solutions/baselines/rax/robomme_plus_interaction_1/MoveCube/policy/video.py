"""Load conditioning-video frames and classify the demonstrated way of moving the cube."""
import glob
import os
import re

import numpy as np

from util import rgb_to_lab, label_components, dilate

RUNS_GLOB = "/workspace/runtime/autonomous_controller/runs"
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VID_EXT = (".mp4", ".avi", ".webm", ".mov", ".mkv", ".gif")


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _small_gray(a):
    a = np.asarray(a, float)
    if a.ndim == 3:
        a = a.mean(2)
    H, W = a.shape
    a = a[:H - H % 8, :W - W % 8].reshape(H // 8, 8, W // 8, 8).mean((1, 3))
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-9)


def load_frames(log, front_now, wrist_now, max_files=4000, t_before=None):
    """Return list of front-camera RGB frames (time order) from the run's frames dirs."""
    from PIL import Image
    files = []
    roots = []
    try:
        for d in glob.glob(os.path.join(RUNS_GLOB, "*")):
            if os.path.isdir(d):
                roots.append(d)
        roots.sort(key=lambda d: os.path.getmtime(d), reverse=True)
    except Exception:
        log.exc("list runs")
    listing = []
    for root in roots[:3]:
        for dp, dn, fn in os.walk(root):
            if "exports" in dp.split(os.sep):
                continue
            for f in fn:
                p = os.path.join(dp, f)
                listing.append(p)
                if f.lower().endswith(IMG_EXT + VID_EXT + (".npy", ".npz")):
                    files.append(p)
            if len(listing) > 20000:
                break
        if files:
            break
    log("video: runs roots", roots[:3], "n files", len(listing), "candidates", len(files))
    for p in sorted(listing, key=natural_key)[:60]:
        log("   file", p)
    files.sort(key=natural_key)
    files = files[:max_files]
    fr_front, fr_unknown = [], []
    gf = _small_gray(front_now) if front_now is not None else None
    gw = _small_gray(wrist_now) if wrist_now is not None else None
    shape = front_now.shape if front_now is not None else None

    def add(arr, name):
        arr = np.asarray(arr)
        if arr.ndim == 4:
            for a in arr:
                add(a, name)
            return
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            return
        arr = arr[..., :3]
        if arr.dtype != np.uint8:
            mx = float(arr.max()) if arr.size else 1
            arr = (arr * (255.0 if mx <= 1.0 else 1.0)).clip(0, 255).astype(np.uint8)
        nl = name.lower()
        if "depth" in nl or "seg" in nl or "mask" in nl:
            return
        if "wrist" in nl or "hand" in nl:
            return
        if shape is not None and arr.shape != shape:
            try:
                arr = np.asarray(Image.fromarray(arr).resize((shape[1], shape[0])))
            except Exception:
                return
        if "front" in nl:
            fr_front.append(arr)
        else:
            fr_unknown.append(arr)

    for p in files:
        try:
            pl = p.lower()
            if pl.endswith(IMG_EXT):
                add(np.asarray(Image.open(p).convert("RGB")), p)
            elif pl.endswith(".npy"):
                add(np.load(p, allow_pickle=False), p)
            elif pl.endswith(".npz"):
                z = np.load(p, allow_pickle=False)
                for k in z.files:
                    add(z[k], p + ":" + k)
            elif pl.endswith(VID_EXT):
                try:
                    import cv2
                    cap = cv2.VideoCapture(p)
                    while True:
                        ok, fr = cap.read()
                        if not ok:
                            break
                        add(fr[..., ::-1].copy(), p)
                    cap.release()
                except Exception:
                    log.exc("video read " + p)
        except Exception:
            log("frame load failed", p)
    frames = fr_front
    if not frames and fr_unknown and gf is not None:
        for a in fr_unknown:
            g = _small_gray(a)
            cf = float((g * gf).sum())
            cw = float((g * gw).sum()) if gw is not None else -1
            if cf > 0.4 and cf >= cw:
                frames.append(a)
    log("video: front frames", len(frames), "(named front %d, unknown %d)" % (len(fr_front),
                                                                                len(fr_unknown)))
    return frames


def color_model(img, uv):
    lab = rgb_to_lab(img)
    v = lab[uv[:, 1], uv[:, 0]]
    med = np.median(v, 0)
    return med


def color_mask(lab, med, tol):
    w = np.array([0.5, 1.0, 1.0])
    d = np.sqrt((((lab - med) * w) ** 2).sum(-1))
    return d < tol


def track(frames_lab, med, tol, start_uv, exclude):
    """Track the blob of colour `med`; returns array (T,3) of (u, v, area) or nan."""
    out = np.full((len(frames_lab), 3), np.nan)
    prev = np.asarray(start_uv, float) if start_uv is not None else None
    for t, lab in enumerate(frames_lab):
        m = color_mask(lab, med, tol) & ~exclude
        labs, n = label_components(m)
        best = None
        for k in range(1, n + 1):
            ys, xs = np.nonzero(labs == k)
            if len(ys) < 4:
                continue
            c = np.array([xs.mean(), ys.mean()])
            d = np.linalg.norm(c - prev) if prev is not None else 0.0
            sc = len(ys) / (1.0 + (d / 15.0) ** 2) if prev is not None else len(ys)
            if best is None or sc > best[0]:
                best = (sc, c, len(ys), d)
        if best is None:
            continue
        if prev is not None and best[3] > 60 and best[2] < 15:
            continue
        out[t] = [best[1][0], best[1][1], best[2]]
        prev = best[1]
    return out


def seg_dist(p, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-9:
        return float(np.linalg.norm(p - a)), a
    s = max(0.0, min(1.0, float((p - a) @ ab) / L2))
    q = a + s * ab
    return float(np.linalg.norm(p - q)), q


def classify(frames, scene, log, up_img=None):
    """Return (method or None, info dict)."""
    info = {"n_frames": len(frames)}
    if len(frames) < 4 or scene.get("cube") is None:
        return None, info
    now = scene["img"]
    cube = scene["cube"]
    labs = [rgb_to_lab(f) for f in frames]
    lab_now = rgb_to_lab(now)
    res = {}
    for name in ("cube", "peg"):
        t = scene.get(name)
        if t is None:
            continue
        top = t.pts[:, 2] - scene["table_z"] > 0.5 * t.hmax
        uv = t.uv[top] if top.sum() >= 4 else t.uv
        med = color_model(now, uv)
        w = np.array([0.5, 1.0, 1.0])
        spread = np.median(np.sqrt((((lab_now[uv[:, 1], uv[:, 0]] - med) * w) ** 2).sum(-1)))
        tol = float(max(10.0, 2.5 * spread))
        # pixels of other objects/regions with the same colour in the current image
        own = np.zeros(now.shape[:2], bool)
        own[t.uv[:, 1], t.uv[:, 0]] = True
        own = dilate(own, 4)
        same = color_mask(lab_now, med, tol) & ~own
        excl = dilate(same, 1)
        tr = track(labs, med, tol, t.uv.mean(0), excl)
        ok = np.isfinite(tr[:, 0])
        info[name + "_tol"] = round(tol, 1)
        info[name + "_tracked"] = int(ok.sum())
        if ok.sum() < 3:
            continue
        pts = tr[ok, :2]
        tt = np.nonzero(ok)[0]
        S = np.median(pts[:3], 0)
        disp = np.linalg.norm(pts - S, axis=1)
        px_size = float(np.sqrt(np.median(tr[ok, 2])))
        region = np.zeros(now.shape[:2], bool)
        region[t.uv[:, 1], t.uv[:, 0]] = True
        region = dilate(dilate(region, 3), 3)
        res[name] = (tr, ok, pts, tt, S, disp, px_size, region)
        info[name + "_maxdisp"] = round(float(disp.max()), 1)
        info[name + "_px"] = round(px_size, 1)
        log("video track", name, "tol", round(tol, 1), "tracked", int(ok.sum()), "/", len(frames),
            "maxdisp", round(float(disp.max()), 1), "px", round(px_size, 1))
        try:
            step = max(1, len(tt) // 40)
            log("   track uv:", [(int(t_), round(float(p[0]), 1), round(float(p[1]), 1))
                                 for t_, p in zip(tt[::step], pts[::step])])
        except Exception:
            pass
    if "cube" not in res:
        return None, info
    tr, ok, pts, tt, S, disp, px, _ = res["cube"]
    move_thr = max(5.0, 0.5 * px)
    peg_moved = False
    if "peg" in res:
        _, _, ppts, _, _, pdisp, ppx, _ = res["peg"]
        ptr, pok = res["peg"][0], res["peg"][1]
        region = res["peg"][7]
        H, W = region.shape
        run = 0
        best_run = 0
        for t_ in range(len(ptr)):
            inside = True
            if pok[t_] and ptr[t_, 2] >= 12:
                u_, v_ = int(round(ptr[t_, 0])), int(round(ptr[t_, 1]))
                inside = bool(region[min(max(v_, 0), H - 1), min(max(u_, 0), W - 1)])
            if not inside:
                run += 1
                best_run = max(best_run, run)
            else:
                run = 0
        info["peg_run"] = best_run
        peg_moved = best_run >= 3
    info["peg_moved"] = peg_moved
    cube_moved = float(disp.max()) > move_thr
    info["cube_moved"] = cube_moved
    if not cube_moved:
        return ("peg" if peg_moved else None), info
    # end position: latest quasi-stationary point far from start
    E = None
    tE = None
    for i in range(len(pts) - 2, 0, -1):
        if disp[i] > move_thr and np.linalg.norm(pts[i] - pts[i - 1]) < 1.5 and \
                np.linalg.norm(pts[i + 1] - pts[i]) < 1.5:
            E, tE = pts[i], i
            break
    if E is None:
        i = int(np.argmax(disp))
        E, tE = pts[i], i
    i0 = int(np.argmax(disp > 3.0)) if (disp > 3.0).any() else 0
    if up_img is None:
        up_img = np.array([0.0, -1.0])
    up_img = up_img / (np.linalg.norm(up_img) + 1e-9)
    best_up = 0.0
    for i in range(max(0, i0 - 1), tE + 1):
        d, q = seg_dist(pts[i], S, E)
        off = pts[i] - q
        upc = float(off @ up_img)
        if upc > best_up:
            best_up = upc
    info["lift_px"] = round(best_up, 1)
    info["S"] = np.round(S, 1).tolist()
    info["E"] = np.round(E, 1).tolist()
    info["E_t"] = int(tt[tE])
    lift_thr = max(4.0, 0.45 * px)
    info["lift_thr"] = round(lift_thr, 1)
    if peg_moved:
        method = "peg"
    elif best_up > lift_thr:
        method = "pick"
    else:
        method = "push"
    log("video classify:", method, info)
    return method, info
