"""World-frame scene estimates from the current front image (+ optional MCP back-projection)."""
import numpy as np
import cv2
import json
import geometry as G
import perception as P
import obs as O


def cube_xy(img, ms=None):
    """Cube centre (x, y) from bright top-face pixels; None if not visible."""
    if ms is None:
        ms = P.class_masks(img)
    im = img.astype(np.int16)
    comps = P.components(ms['red'], 8)
    if not comps:
        return None, 0
    m = comps[0]['mask']
    top = m & (im[..., 0] > 195)
    if top.sum() >= 6:
        W = P._world(top, 0.04)
        return W[:, :2].mean(0), int(top.sum())
    # fallback: all red pixels on mid-height plane, corrected towards robot side
    W = P._world(m, 0.03)
    return W[:, :2].mean(0) + np.array([-0.006, 0.0]), int(m.sum())


def cube_yaw(img, ms=None):
    """Cube yaw (mod 90 deg) from the top face outline, radians in [-pi/4, pi/4)."""
    if ms is None:
        ms = P.class_masks(img)
    im = img.astype(np.int16)
    comps = P.components(ms['red'], 8)
    if not comps:
        return None
    top = comps[0]['mask'] & (im[..., 0] > 195)
    if top.sum() < 10:
        return None
    W = P._world(top, 0.04)[:, :2].astype(np.float32)
    rect = cv2.minAreaRect((W * 1000).astype(np.float32))
    ang = np.radians(rect[2])
    return float((ang + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def target_xy(img, ms=None):
    if ms is None:
        ms = P.class_masks(img)
    comps = P.components(ms['purple'], 5)
    if not comps:
        return None
    comp = comps[0]['mask']
    # merge nearby purple components (rings may split)
    for c in comps[1:]:
        if np.hypot(c['centroid'][0] - comps[0]['centroid'][0], c['centroid'][1] - comps[0]['centroid'][1]) < 10:
            comp = comp | c['mask']
    cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(np.concatenate(cnts))
    hm = np.zeros(comp.shape, np.uint8)
    cv2.fillPoly(hm, [hull], 1)
    W = P._world(hm > 0, 0.0075)
    return W[:, :2].mean(0)


def ball_xy(img, ms=None):
    if ms is None:
        ms = P.class_masks(img)
    comps = P.components(ms['yellow'], 10)
    if not comps:
        return None, None
    m = comps[0]['mask']
    # radius estimate from pixel area at that range
    W = P._world(m, 0.025)
    c = W[:, :2].mean(0)
    uv, depth = G.project(np.array([c[0], c[1], 0.025]))
    r_px = np.sqrt(m.sum() / np.pi)
    r = float(np.clip(r_px * depth[0] / 128.0, 0.015, 0.035))
    W = P._world(m, r)
    c = W[:, :2].mean(0) + np.array([0.0064, 0.0])
    return c, r


def parse_points(reply):
    """Extract list of 3-vectors (or None) from plus_pixel_to_position reply."""
    p = O.parse_reply(reply)
    pts = []
    meta = p['jsons'][0] if p['jsons'] else {}
    # look for list of selections/points
    cand = None
    for path, v in O.iter_json(meta):
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            cand = v
            break
    if cand is not None:
        for d in cand:
            got = None
            for k in ('position', 'world', 'xyz', 'point', 'world_xyz', 'position_m', 'world_position'):
                if k in d and O._is_numlist(d[k], 3):
                    got = np.array(d[k], float)
                    break
            if got is None:
                for path, v in O.iter_json(d):
                    if O._is_numlist(v, 3):
                        got = np.array(v, float)
                        break
            pts.append(got)
        return pts
    for path, v in O.iter_json(meta):
        if O._is_numlist(v, 3):
            pts.append(np.array(v, float))
    return pts


def backproject(robot, pixels, camera='front', radius=1):
    """pixels: list of (u, v). Returns list of 3-vectors or None (uses MCP tool)."""
    if robot.step_id is None:
        return [None] * len(pixels)
    out = []
    for i in range(0, len(pixels), 32):
        chunk = pixels[i:i + 32]
        sel = [{'camera': camera, 'u': float(u), 'v': float(v)} for u, v in chunk]
        try:
            r = robot.ctx.call('plus_pixel_to_position', observation_step_id=int(robot.step_id),
                               selections=sel, depth_window_radius=int(radius))
            pts = parse_points(r)
        except Exception as ex:
            robot.log(f'pixel_to_position failed: {ex}')
            pts = []
        if len(pts) != len(chunk):
            pts = (pts + [None] * len(chunk))[:len(chunk)]
        out.extend(pts)
    return out


def sample_pixels(mask, n=24, seed=0):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    idx = np.linspace(0, len(xs) - 1, min(n, len(xs))).astype(int)
    return [(float(xs[i]) + 0.5, float(ys[i]) + 0.5) for i in idx]


def top_area(xy, half=0.02, z=0.04):
    """Projected pixel area of the cube top face at xy (axis-aligned approx)."""
    import geometry as G
    c = np.array([[xy[0] - half, xy[1] - half, z], [xy[0] + half, xy[1] - half, z],
                  [xy[0] + half, xy[1] + half, z], [xy[0] - half, xy[1] + half, z]])
    uv, _ = G.project(c)
    x, y = uv[:, 0], uv[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


class Visibility:
    """Expected visible top-face pixels, calibrated on an unoccluded view."""

    def __init__(self, xy, px):
        self.k = px / max(top_area(xy), 1.0)

    def frac(self, xy, px):
        return px / max(self.k * top_area(xy), 1.0)


def cube_top_points(img, ms=None):
    """World xy of visible bright cube-top pixels (largest red component), or empty array."""
    if ms is None:
        ms = P.class_masks(img)
    im = img.astype(np.int16)
    comps = P.components(ms['red'], 4)
    if not comps:
        return np.zeros((0, 2))
    m = comps[0]['mask']
    top = m & (im[..., 0] > 195)
    if top.sum() == 0:
        return np.zeros((0, 2))
    return P._world(top, 0.04)[:, :2]


def consistent(points, xy, yaw=0.0, half=0.02, margin=0.006):
    """Fraction of points inside the (rotated) cube footprint at xy."""
    if len(points) == 0:
        return 0.0
    c, s = np.cos(-yaw), np.sin(-yaw)
    d = (points - np.asarray(xy)) @ np.array([[c, s], [-s, c]])
    inside = (np.abs(d[:, 0]) < half + margin) & (np.abs(d[:, 1]) < half + margin)
    return float(inside.mean())
