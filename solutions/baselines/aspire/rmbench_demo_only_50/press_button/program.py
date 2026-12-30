# press_button CaP program — v03 point-cloud projection retry
# Reads the two card digits from the head camera (pure-Python glyph reader), localizes the
# three buttons with SAM + depth, then presses left x <left digit>, middle x <right digit>
# with the primary arm and the right button once with the secondary arm.
import math

DIGIT_TEMPLATES = [
    (1, 0.481, 0, (0.000, 0.051, 0.407, 0.977, 0.231, 0.068, 0.632, 0.932, 1.000, 0.231, 0.000, 0.000, 0.692, 0.994, 0.222, 0.000, 0.034, 0.829, 0.846, 0.000, 0.000, 0.077, 1.000, 0.846, 0.000, 0.000, 0.105, 1.000, 0.704, 0.000, 0.000, 0.533, 1.000, 0.533, 0.000, 0.889, 0.983, 1.000, 0.983, 0.889)),
    (1, 0.519, 0, (0.071, 0.513, 0.958, 0.151, 0.000, 0.712, 0.905, 1.000, 0.214, 0.000, 0.000, 0.571, 1.000, 0.214, 0.000, 0.000, 0.413, 1.000, 0.214, 0.000, 0.000, 0.214, 1.000, 0.413, 0.000, 0.000, 0.214, 1.000, 0.571, 0.000, 0.000, 0.280, 1.000, 0.638, 0.000, 0.571, 0.952, 1.000, 0.992, 0.889)),
    (1, 0.519, 0, (0.071, 0.513, 0.958, 0.151, 0.000, 0.712, 0.905, 1.000, 0.214, 0.000, 0.000, 0.571, 1.000, 0.214, 0.000, 0.000, 0.413, 1.000, 0.214, 0.000, 0.000, 0.214, 1.000, 0.519, 0.000, 0.000, 0.214, 1.000, 0.571, 0.000, 0.000, 0.280, 1.000, 0.638, 0.000, 0.571, 0.952, 1.000, 0.992, 0.889)),
    (1, 0.519, 0, (0.071, 0.513, 0.958, 0.151, 0.000, 0.712, 0.905, 1.000, 0.214, 0.000, 0.000, 0.571, 1.000, 0.214, 0.000, 0.000, 0.519, 1.000, 0.214, 0.000, 0.000, 0.214, 1.000, 0.413, 0.000, 0.000, 0.214, 1.000, 0.571, 0.000, 0.000, 0.280, 1.000, 0.638, 0.000, 0.571, 0.952, 1.000, 0.992, 0.889)),
    (1, 0.481, 0, (0.000, 0.051, 0.407, 0.977, 0.231, 0.068, 0.632, 0.932, 1.000, 0.231, 0.000, 0.000, 0.692, 0.994, 0.222, 0.000, 0.034, 0.829, 0.846, 0.000, 0.000, 0.077, 1.000, 0.846, 0.000, 0.000, 0.219, 1.000, 0.818, 0.000, 0.000, 0.533, 1.000, 0.533, 0.000, 0.889, 0.983, 1.000, 0.983, 0.889)),
    (2, 0.714, 0, (0.000, 0.571, 0.821, 1.000, 0.464, 0.214, 1.000, 0.036, 0.786, 0.964, 0.000, 0.000, 0.000, 0.857, 0.714, 0.000, 0.000, 0.429, 1.000, 0.214, 0.000, 0.321, 1.000, 0.429, 0.000, 0.214, 0.964, 0.571, 0.000, 0.000, 0.714, 0.786, 0.143, 0.643, 0.357, 1.000, 1.000, 1.000, 1.000, 0.357)),
    (2, 0.643, 0, (0.556, 0.921, 0.929, 0.698, 0.071, 1.000, 0.429, 0.262, 1.000, 0.405, 0.000, 0.000, 0.262, 1.000, 0.405, 0.000, 0.016, 0.802, 0.937, 0.071, 0.000, 0.651, 1.000, 0.294, 0.000, 0.381, 0.984, 0.571, 0.008, 0.000, 0.921, 0.794, 0.143, 0.524, 0.635, 1.000, 1.000, 1.000, 1.000, 1.000)),
    (3, 0.643, 0, (0.024, 0.587, 0.929, 0.952, 0.603, 0.167, 0.984, 0.198, 0.429, 1.000, 0.000, 0.000, 0.000, 0.548, 0.762, 0.000, 0.016, 0.730, 0.992, 0.286, 0.000, 0.000, 0.222, 0.841, 0.643, 0.206, 0.190, 0.000, 0.667, 0.722, 0.881, 0.810, 0.349, 0.968, 0.524, 0.437, 0.968, 1.000, 0.778, 0.111)),
    (3, 0.607, 0, (0.420, 0.916, 0.908, 0.950, 0.210, 0.874, 0.597, 0.067, 0.866, 0.580, 0.000, 0.000, 0.025, 0.866, 0.496, 0.000, 0.202, 0.866, 1.000, 0.244, 0.000, 0.000, 0.185, 0.832, 0.832, 0.202, 0.218, 0.000, 0.513, 1.000, 0.706, 0.866, 0.345, 0.697, 1.000, 0.252, 0.866, 1.000, 0.950, 0.462)),
    (3, 0.607, 0, (0.420, 0.916, 0.908, 0.950, 0.210, 0.874, 0.597, 0.067, 0.866, 0.580, 0.000, 0.000, 0.025, 0.866, 0.580, 0.000, 0.202, 0.866, 1.000, 0.244, 0.000, 0.000, 0.269, 0.832, 0.832, 0.202, 0.218, 0.000, 0.513, 1.000, 0.706, 0.866, 0.345, 0.697, 1.000, 0.252, 0.866, 1.000, 0.950, 0.462)),
    (3, 0.607, 0, (0.420, 0.916, 0.908, 0.950, 0.210, 0.874, 0.597, 0.067, 0.866, 0.580, 0.000, 0.000, 0.025, 0.866, 0.412, 0.000, 0.202, 0.866, 1.000, 0.244, 0.000, 0.000, 0.202, 0.899, 0.832, 0.202, 0.218, 0.000, 0.513, 1.000, 0.664, 0.866, 0.345, 0.697, 1.000, 0.210, 0.866, 1.000, 0.950, 0.462)),
    (4, 0.667, 1, (0.000, 0.000, 0.733, 0.750, 0.000, 0.000, 0.267, 1.000, 0.917, 0.000, 0.000, 0.800, 0.917, 1.000, 0.000, 0.333, 0.867, 0.550, 1.000, 0.000, 0.933, 0.600, 0.467, 1.000, 0.217, 0.867, 0.867, 0.933, 1.000, 0.683, 0.000, 0.000, 0.400, 1.000, 0.367, 0.000, 0.000, 1.000, 1.000, 1.000)),
    (4, 0.667, 1, (0.000, 0.000, 0.050, 0.933, 0.567, 0.000, 0.000, 0.683, 1.000, 0.500, 0.000, 0.383, 0.917, 1.000, 0.500, 0.067, 0.950, 0.350, 1.000, 0.433, 0.683, 0.800, 0.267, 1.000, 0.467, 0.717, 0.867, 0.933, 1.000, 0.833, 0.000, 0.017, 0.467, 1.000, 0.217, 0.000, 0.250, 1.000, 1.000, 0.750)),
    (4, 0.667, 1, (0.000, 0.000, 0.050, 0.933, 0.633, 0.000, 0.000, 0.683, 1.000, 0.500, 0.000, 0.383, 0.917, 1.000, 0.500, 0.067, 0.950, 0.350, 1.000, 0.433, 0.683, 0.800, 0.267, 1.000, 0.467, 0.717, 0.867, 0.933, 1.000, 0.833, 0.000, 0.017, 0.467, 1.000, 0.217, 0.000, 0.250, 1.000, 1.000, 0.750)),
    (4, 0.667, 1, (0.000, 0.000, 0.800, 0.750, 0.000, 0.000, 0.267, 1.000, 0.917, 0.000, 0.000, 0.800, 0.917, 1.000, 0.000, 0.333, 0.867, 0.550, 1.000, 0.000, 0.933, 0.600, 0.467, 1.000, 0.217, 0.867, 0.867, 0.933, 1.000, 0.683, 0.000, 0.000, 0.400, 1.000, 0.367, 0.000, 0.000, 1.000, 1.000, 1.000)),
    (4, 0.667, 1, (0.000, 0.000, 0.733, 0.750, 0.000, 0.000, 0.267, 1.000, 0.917, 0.000, 0.000, 0.800, 0.917, 1.000, 0.000, 0.333, 0.867, 0.550, 1.000, 0.000, 0.933, 0.600, 0.467, 1.000, 0.217, 0.867, 0.867, 0.933, 1.000, 0.683, 0.000, 0.000, 0.400, 1.000, 0.350, 0.000, 0.000, 1.000, 1.000, 0.950)),
    (5, 0.567, 0, (0.922, 1.000, 1.000, 1.000, 0.333, 1.000, 0.506, 0.067, 0.067, 0.027, 1.000, 0.647, 0.333, 0.286, 0.008, 1.000, 0.859, 0.514, 1.000, 0.510, 0.000, 0.078, 0.000, 0.765, 0.922, 0.400, 0.188, 0.000, 0.765, 1.000, 0.980, 0.804, 0.098, 0.843, 0.980, 0.282, 0.796, 1.000, 0.875, 0.439)),
    (5, 0.600, 0, (0.033, 0.911, 1.000, 1.000, 1.000, 0.167, 0.963, 0.126, 0.067, 0.067, 0.407, 0.800, 0.274, 0.333, 0.074, 0.444, 0.911, 0.585, 0.985, 0.667, 0.000, 0.074, 0.000, 0.722, 0.722, 0.400, 0.156, 0.000, 0.944, 0.722, 1.000, 0.504, 0.200, 0.963, 0.537, 0.659, 0.970, 1.000, 0.615, 0.033)),
    (5, 0.600, 0, (0.078, 0.941, 1.000, 1.000, 1.000, 0.167, 0.963, 0.126, 0.067, 0.067, 0.407, 0.800, 0.274, 0.333, 0.074, 0.444, 0.911, 0.585, 0.985, 0.667, 0.000, 0.074, 0.000, 0.722, 0.722, 0.400, 0.156, 0.000, 0.944, 0.722, 1.000, 0.504, 0.200, 0.963, 0.537, 0.659, 0.970, 1.000, 0.615, 0.033)),
    (5, 0.600, 0, (0.078, 0.941, 1.000, 1.000, 1.000, 0.167, 0.963, 0.126, 0.067, 0.067, 0.407, 0.800, 0.274, 0.304, 0.030, 0.444, 0.911, 0.585, 0.985, 0.667, 0.000, 0.074, 0.000, 0.722, 0.722, 0.400, 0.156, 0.000, 0.944, 0.722, 1.000, 0.504, 0.200, 0.963, 0.537, 0.659, 0.970, 1.000, 0.615, 0.033)),
    (5, 0.567, 0, (0.922, 1.000, 1.000, 1.000, 0.333, 1.000, 0.506, 0.067, 0.067, 0.106, 1.000, 0.647, 0.333, 0.286, 0.008, 1.000, 0.859, 0.514, 1.000, 0.510, 0.000, 0.078, 0.000, 0.765, 0.922, 0.400, 0.188, 0.000, 0.765, 1.000, 0.980, 0.804, 0.098, 0.843, 0.980, 0.282, 0.796, 1.000, 0.875, 0.439)),
    (6, 0.621, 1, (0.693, 0.943, 0.828, 0.776, 0.123, 1.000, 0.418, 0.000, 0.879, 0.414, 1.000, 0.389, 0.000, 0.000, 0.000, 1.000, 0.933, 0.828, 0.927, 0.268, 1.000, 0.667, 0.000, 0.782, 0.722, 1.000, 0.667, 0.000, 0.667, 0.933, 0.895, 0.778, 0.103, 0.778, 0.895, 0.293, 0.816, 1.000, 0.893, 0.293)),
    (6, 0.655, 1, (0.094, 0.826, 0.846, 0.927, 0.564, 0.446, 0.902, 0.040, 0.539, 0.931, 0.537, 0.842, 0.000, 0.000, 0.000, 0.737, 0.973, 0.828, 0.944, 0.421, 0.819, 0.615, 0.000, 0.842, 0.737, 1.000, 0.525, 0.000, 0.842, 0.737, 1.000, 0.532, 0.234, 0.946, 0.465, 0.506, 0.840, 0.971, 0.623, 0.036)),
    (6, 0.655, 1, (0.094, 0.826, 0.846, 0.927, 0.564, 0.446, 0.902, 0.040, 0.466, 0.931, 0.537, 0.842, 0.000, 0.000, 0.000, 0.737, 0.973, 0.828, 0.944, 0.421, 0.819, 0.615, 0.000, 0.842, 0.737, 1.000, 0.525, 0.000, 0.842, 0.737, 1.000, 0.532, 0.234, 0.946, 0.465, 0.506, 0.840, 0.971, 0.623, 0.036)),
    (7, 0.586, 0, (1.000, 0.909, 0.828, 0.909, 1.000, 0.931, 0.195, 0.004, 0.669, 0.899, 0.000, 0.000, 0.211, 1.000, 0.473, 0.000, 0.000, 0.677, 0.976, 0.112, 0.000, 0.008, 0.943, 0.824, 0.000, 0.000, 0.235, 1.000, 0.682, 0.000, 0.000, 0.266, 1.000, 0.529, 0.000, 0.000, 0.529, 1.000, 0.529, 0.000)),
    (7, 0.586, 0, (1.000, 0.909, 0.828, 0.959, 1.000, 0.899, 0.146, 0.057, 0.911, 0.716, 0.000, 0.000, 0.576, 0.957, 0.150, 0.000, 0.203, 0.982, 0.580, 0.000, 0.000, 0.702, 0.982, 0.162, 0.000, 0.089, 0.957, 0.799, 0.000, 0.000, 0.422, 1.000, 0.454, 0.000, 0.000, 0.706, 1.000, 0.272, 0.000, 0.000)),
    (8, 0.571, 2, (0.009, 0.482, 0.946, 0.929, 0.446, 0.152, 1.000, 0.393, 0.446, 1.000, 0.375, 1.000, 0.259, 0.625, 0.955, 0.089, 0.929, 0.955, 1.000, 0.509, 0.509, 0.946, 0.393, 0.946, 0.643, 0.955, 0.875, 0.000, 0.875, 1.000, 1.000, 0.714, 0.250, 0.964, 0.643, 0.464, 1.000, 1.000, 0.768, 0.071)),
    (8, 0.571, 2, (0.009, 0.482, 0.946, 0.929, 0.446, 0.152, 1.000, 0.393, 0.446, 1.000, 0.375, 1.000, 0.259, 0.625, 0.955, 0.089, 0.929, 0.955, 1.000, 0.509, 0.509, 0.946, 0.393, 0.946, 0.643, 0.955, 0.875, 0.000, 0.875, 1.000, 1.000, 0.804, 0.250, 0.964, 0.643, 0.464, 1.000, 1.000, 0.768, 0.071)),
    (8, 0.571, 2, (0.312, 0.929, 1.000, 0.518, 0.009, 0.955, 0.625, 0.393, 1.000, 0.241, 0.955, 0.625, 0.259, 1.000, 0.375, 0.509, 1.000, 0.955, 1.000, 0.107, 0.821, 0.902, 0.482, 0.946, 0.509, 1.000, 0.830, 0.000, 0.875, 0.866, 0.866, 0.893, 0.196, 0.929, 0.777, 0.223, 0.929, 1.000, 0.929, 0.312)),
    (9, 0.667, 1, (0.019, 0.572, 0.944, 0.963, 0.506, 0.311, 0.988, 0.224, 0.440, 1.000, 0.444, 0.944, 0.000, 0.564, 1.000, 0.444, 0.986, 0.510, 0.897, 0.877, 0.115, 0.708, 0.675, 0.815, 0.722, 0.288, 0.247, 0.000, 0.852, 0.722, 1.000, 0.728, 0.251, 0.971, 0.537, 0.506, 1.000, 1.000, 0.770, 0.068)),
    (9, 0.630, 1, (0.410, 0.922, 0.928, 0.808, 0.081, 0.946, 0.612, 0.083, 0.878, 0.564, 1.000, 0.656, 0.000, 0.765, 0.706, 0.869, 0.869, 0.462, 0.939, 0.706, 0.261, 0.741, 0.636, 0.869, 0.869, 0.261, 0.283, 0.000, 0.765, 1.000, 0.706, 0.808, 0.185, 0.808, 0.946, 0.235, 0.948, 1.000, 0.948, 0.410)),
]

# =====================================================================================
# Tunable generic parameters (relative offsets / tolerances / step caps only).
# Offsets are end-effector-frame height above the perceived button-cap top, measured
# from the demonstrations' EE trajectory relative to the cap top seen in demo depth.
# =====================================================================================
HOVER_OFFSET = 0.186        # EE z above cap top while hovering between presses
APPROACH_OFFSET = 0.235     # EE z above cap top for the staged arrival over a button
PRESS_OFFSET = 0.145        # EE z above cap top at the bottom of a press (demo: ~0.146)
CONTACT_OFFSET = 0.151      # a press that does not get the EE below this is re-issued
RELEASE_OFFSET = 0.176      # a release that does not lift the EE above this is re-issued
HOLD_TICKS = 3              # idle ticks at hover after each press (lets the cap return)
BOTTOM_TICKS = 2            # idle ticks at the bottom of each press
MIN_CYCLE = 25              # min control ticks between consecutive presses (demo cap latch ~15)
STEP_BUDGET = 1500

report = {"version": "v03_cloud_retry", "notes": []}
STATE = {"steps": 0, "hold_ok": True}


def note(msg):
    print(msg)
    report["notes"].append(str(msg))


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    k = int((len(ordered) - 1) * fraction)
    return ordered[k]


def to_list(arr):
    try:
        return arr.tolist()
    except Exception:
        pass
    try:
        return list(arr)
    except Exception:
        return None


def neg_first(item):
    return -item[0]


def first_key(item):
    return item[0]


def second_key(item):
    return item[1]


# =====================================================================================
# Observation access (defensive: attribute names tried in order)
# =====================================================================================
def camera_entry(obs, name):
    cams = None
    try:
        cams = obs.cameras
    except Exception:
        cams = None
    if cams is None:
        try:
            cams = obs.images
        except Exception:
            cams = None
    if cams is None:
        try:
            cams = obs["cameras"]
        except Exception:
            cams = None
    if cams is None:
        return None
    try:
        return cams[name]
    except Exception:
        pass
    try:
        for cam in cams:
            try:
                if cam.name == name:
                    return cam
            except Exception:
                pass
    except Exception:
        pass
    return None


def entry_rgb(entry):
    arr = None
    try:
        arr = entry.rgb
    except Exception:
        arr = None
    if arr is None:
        try:
            arr = entry.image
        except Exception:
            arr = None
    if arr is None:
        try:
            arr = entry.color
        except Exception:
            arr = None
    if arr is None:
        try:
            arr = entry["rgb"]
        except Exception:
            arr = None
    if arr is None:
        return None
    rows = to_list(arr)
    if rows is None or len(rows) < 10:
        return None
    try:
        first = rows[0][0]
        if len(first) < 3:
            return None
    except Exception:
        return None
    # scale floats in [0, 1] to 0..255
    peak = 0.0
    for y in range(0, len(rows), 7):
        row = rows[y]
        for x in range(0, len(row), 7):
            v = row[x][0]
            if v > peak:
                peak = v
    if peak <= 1.0:
        rows = [[[255.0 * p[0], 255.0 * p[1], 255.0 * p[2]] for p in row] for row in rows]
    return rows


def head_rgb():
    obs = None
    try:
        obs = get_observation(["head"])
    except Exception:
        try:
            obs = get_observation()
        except Exception as exc:
            note("get_observation failed: %s" % exc)
            return None
    entry = camera_entry(obs, "head")
    if entry is None:
        try:
            obs = get_observation()
            entry = camera_entry(obs, "head")
        except Exception:
            entry = None
    if entry is None:
        note("no head camera entry in observation")
        return None
    rows = entry_rgb(entry)
    if rows is None:
        note("head camera entry has no readable rgb")
    return rows


# =====================================================================================
# Pure-Python digit reader: tan card regions -> darkest connected glyph -> features
# -> nearest template (templates are glyph-appearance prototypes, not scene state).
# =====================================================================================
GRID_W = 5
GRID_H = 8


def components(mask, width, height, min_area):
    seen = [0] * (width * height)
    comps = []
    for start in range(width * height):
        if not mask[start] or seen[start]:
            continue
        stack = [start]
        seen[start] = 1
        pix = []
        while stack:
            idx = stack.pop()
            pix.append(idx)
            py = idx // width
            px = idx - py * width
            if px > 0:
                nb = idx - 1
                if mask[nb] and not seen[nb]:
                    seen[nb] = 1
                    stack.append(nb)
            if px < width - 1:
                nb = idx + 1
                if mask[nb] and not seen[nb]:
                    seen[nb] = 1
                    stack.append(nb)
            if py > 0:
                nb = idx - width
                if mask[nb] and not seen[nb]:
                    seen[nb] = 1
                    stack.append(nb)
            if py < height - 1:
                nb = idx + width
                if mask[nb] and not seen[nb]:
                    seen[nb] = 1
                    stack.append(nb)
        if len(pix) >= min_area:
            xs = [p % width for p in pix]
            ys = [p // width for p in pix]
            comps.append((len(pix), min(xs), min(ys), max(xs), max(ys), pix))
    comps = sorted(comps, key=neg_first)
    return comps


def find_cards(rgb, width, height):
    mask = [0] * (width * height)
    for y in range(height):
        row = rgb[y]
        base = y * width
        for x in range(width):
            p = row[x]
            r = p[0]
            g = p[1]
            b = p[2]
            if r > 90 and r >= g and g >= b and (r - b) > 28 and (r - b) < 120 and (r - g) < 60:
                mask[base + x] = 1
    comps = components(mask, width, height, 60)
    cards = []
    for comp in comps[:8]:
        area, x0, y0, x1, y1, pix = comp
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        if bw < 12 or bh < 12:
            continue
        fill = area / float(bw * bh)
        aspect = bw / float(bh)
        if fill < 0.35 or aspect < 0.4 or aspect > 2.5:
            continue
        cards.append(comp)
    return cards


def lum(p):
    return 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]


def card_glyph(rgb, card, width, height):
    area, x0, y0, x1, y1, pix = card
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    lums = sorted(lum(rgb[p // width][p % width]) for p in pix)
    ref = lums[len(lums) // 2]
    thresh = 0.55 * ref
    mx = int(0.08 * bw) + 1
    my = int(0.08 * bh) + 1
    sx0 = x0 + mx
    sx1 = x1 - mx
    sy0 = y0 + my
    sy1 = y1 - my
    sw = sx1 - sx0 + 1
    sh = sy1 - sy0 + 1
    if sw < 5 or sh < 5:
        return None
    dark = [0] * (sw * sh)
    for yy in range(sh):
        row = rgb[sy0 + yy]
        for xx in range(sw):
            if lum(row[sx0 + xx]) < thresh:
                dark[yy * sw + xx] = 1
    comps = components(dark, sw, sh, 8)
    best = None
    for comp in comps:
        carea, cx0, cy0, cx1, cy1, cpix = comp
        cw = cx1 - cx0 + 1
        ch = cy1 - cy0 + 1
        if cw > 0.8 * sw and ch > 0.8 * sh:
            continue
        if ch < 0.25 * sh:
            continue
        best = comp
        break
    if best is None:
        return None
    carea, cx0, cy0, cx1, cy1, cpix = best
    keep = set(cpix)
    for comp in comps:
        if comp is best:
            continue
        a2, ax0, ay0, ax1, ay1, apix = comp
        if ax0 >= cx0 - 2 and ax1 <= cx1 + 2 and ay0 >= cy0 - 2 and ay1 <= cy1 + 2:
            for q in apix:
                keep.add(q)
    gw = cx1 - cx0 + 1
    gh = cy1 - cy0 + 1
    glyph = [[0] * gw for k in range(gh)]
    for q in keep:
        qy = q // sw
        qx = q - qy * sw
        if cx0 <= qx <= cx1 and cy0 <= qy <= cy1:
            glyph[qy - cy0][qx - cx0] = 1
    return glyph


def count_holes(glyph):
    gh = len(glyph)
    gw = len(glyph[0])
    W = gw + 2
    H = gh + 2
    bg = [0] * (W * H)
    for y in range(H):
        for x in range(W):
            if y == 0 or x == 0 or y == H - 1 or x == W - 1:
                bg[y * W + x] = 1
            elif not glyph[y - 1][x - 1]:
                bg[y * W + x] = 1
    comps = components(bg, W, H, 3)
    holes = 0
    for comp in comps:
        area, x0, y0, x1, y1, pix = comp
        if x0 == 0 or y0 == 0 or x1 == W - 1 or y1 == H - 1:
            continue
        holes += 1
    return holes


def glyph_features(glyph):
    gh = len(glyph)
    gw = len(glyph[0])
    feats = []
    for gy in range(GRID_H):
        ya = gy * gh / float(GRID_H)
        yb = (gy + 1) * gh / float(GRID_H)
        for gx in range(GRID_W):
            xa = gx * gw / float(GRID_W)
            xb = (gx + 1) * gw / float(GRID_W)
            total = 0.0
            cover = 0.0
            yy = int(ya)
            while yy < yb and yy < gh:
                oy = min(yb, yy + 1) - max(ya, yy)
                xx = int(xa)
                while xx < xb and xx < gw:
                    ox = min(xb, xx + 1) - max(xa, xx)
                    w = ox * oy
                    total += w
                    cover += w * glyph[yy][xx]
                    xx += 1
                yy += 1
            feats.append(cover / total if total > 0 else 0.0)
    aspect = gw / float(gh)
    return feats, aspect, count_holes(glyph)


def class_distances(feat):
    fv, aspect, holes = feat
    best = {}
    for tmpl in DIGIT_TEMPLATES:
        label, t_aspect, t_holes, t_feats = tmpl
        d = 0.0
        for k in range(len(t_feats)):
            diff = fv[k] - t_feats[k]
            d += diff * diff
        d += 4.0 * (aspect - t_aspect) ** 2 + 3.0 * (holes - t_holes) ** 2
        if label not in best or d < best[label]:
            best[label] = d
    return best


def choose_pair(dist_left, dist_right):
    pairs = []
    for a in dist_left:
        for b in dist_right:
            pairs.append((dist_left[a] + dist_right[b], a, b))
    pairs = sorted(pairs, key=first_key)
    best = pairs[0]
    # Every demonstration satisfies left + right <= 10; use it only as a near-tie breaker.
    if best[1] + best[2] > 10:
        for cand in pairs:
            if cand[1] + cand[2] <= 10:
                if cand[0] - best[0] < 1.0:
                    note("sum<=10 tie-break %s -> %s" % (str(best), str(cand)))
                    best = cand
                break
    return best


def glyph_from_mask(mask_rows):
    # mask_rows: 2D list of truthy values. Returns cropped glyph (bbox) or None.
    ys = []
    xs = []
    for y in range(len(mask_rows)):
        row = mask_rows[y]
        for x in range(len(row)):
            if row[x]:
                ys.append(y)
                xs.append(x)
    if len(ys) < 15:
        return None, None
    x0 = min(xs)
    x1 = max(xs)
    y0 = min(ys)
    y1 = max(ys)
    glyph = [[0] * (x1 - x0 + 1) for k in range(y1 - y0 + 1)]
    for k in range(len(ys)):
        glyph[ys[k] - y0][xs[k] - x0] = 1
    return glyph, (x0, y0, x1, y1)


def seg_list(segset):
    lst = None
    try:
        lst = segset.segmentations
    except Exception:
        lst = None
    if lst is None:
        try:
            lst = segset.masks
        except Exception:
            lst = None
    if lst is None:
        return []
    try:
        return list(lst)
    except Exception:
        return []


def seg_mask_rows(cand):
    arr = None
    try:
        arr = cand.mask
    except Exception:
        arr = None
    if arr is None:
        arr = cand
    rows = to_list(arr)
    if rows is None:
        return None
    try:
        rows[0][0]
    except Exception:
        return None
    return rows


def read_digits_rgb(rgb):
    height = len(rgb)
    width = len(rgb[0])
    cards = find_cards(rgb, width, height)
    note("card components: %s" % str([(c[0], c[1], c[2], c[3], c[4]) for c in cards[:4]]))
    if len(cards) < 2:
        return None
    # two largest card blobs that share a row band
    chosen = None
    for i in range(len(cards)):
        for j in range(i + 1, len(cards)):
            ci = cards[i]
            cj = cards[j]
            cyi = 0.5 * (ci[2] + ci[4])
            cyj = 0.5 * (cj[2] + cj[4])
            hi = ci[4] - ci[2] + 1
            if abs(cyi - cyj) < 0.6 * hi and ci[0] < 2.5 * cj[0] and cj[0] < 2.5 * ci[0]:
                chosen = (ci, cj)
                break
        if chosen is not None:
            break
    if chosen is None:
        return None
    if chosen[0][1] <= chosen[1][1]:
        left_card = chosen[0]
        right_card = chosen[1]
    else:
        left_card = chosen[1]
        right_card = chosen[0]
    gl = card_glyph(rgb, left_card, width, height)
    gr = card_glyph(rgb, right_card, width, height)
    if gl is None or gr is None:
        note("glyph extraction failed")
        return None
    fl = glyph_features(gl)
    fr = glyph_features(gr)
    dl = class_distances(fl)
    dr = class_distances(fr)
    best = choose_pair(dl, dr)
    report["digit_left_dist"] = sorted([(round(v, 3), k) for k, v in dl.items()])[:3]
    report["digit_right_dist"] = sorted([(round(v, 3), k) for k, v in dr.items()])[:3]
    return (best[1], best[2], "rgb")


def read_digits_sam():
    prompts = ("black number", "number", "digit")
    for prompt in prompts:
        try:
            segset = segment_text("head", prompt)
        except Exception as exc:
            note("segment_text(%s) failed: %s" % (prompt, exc))
            continue
        glyphs = []
        for cand in seg_list(segset)[:8]:
            rows = seg_mask_rows(cand)
            if rows is None:
                continue
            glyph, box = glyph_from_mask(rows)
            if glyph is None:
                continue
            gw = box[2] - box[0] + 1
            gh = box[3] - box[1] + 1
            if gh < 8 or gw > 1.3 * gh or gh > 0.4 * len(rows):
                continue
            dup = False
            for other in glyphs:
                ob = other[1]
                if abs(ob[0] - box[0]) < 4 and abs(ob[1] - box[1]) < 4:
                    dup = True
            if not dup:
                glyphs.append((glyph, box))
        if len(glyphs) >= 2:
            glyphs = glyphs[:2]
            if glyphs[0][1][0] > glyphs[1][1][0]:
                glyphs = [glyphs[1], glyphs[0]]
            dl = class_distances(glyph_features(glyphs[0][0]))
            dr = class_distances(glyph_features(glyphs[1][0]))
            best = choose_pair(dl, dr)
            return (best[1], best[2], "sam:" + prompt)
    return None


def read_digits():
    rgb = head_rgb()
    if rgb is not None:
        try:
            got = read_digits_rgb(rgb)
            if got is not None:
                return got, rgb
        except Exception as exc:
            note("rgb digit reading error: %s" % exc)
    try:
        got = read_digits_sam()
        if got is not None:
            return got, rgb
    except Exception as exc:
        note("sam digit reading error: %s" % exc)
    return None, rgb


# =====================================================================================
# Button localization (SAM text masks -> world point clouds), red-blob point fallback
# =====================================================================================
def cloud_points(cloud):
    try:
        pts = cloud.points
    except Exception:
        return []
    rows = to_list(pts)
    if rows is None:
        return []
    out = []
    for p in rows:
        try:
            out.append((float(p[0]), float(p[1]), float(p[2])))
        except Exception:
            pass
    return out


def cand_cloud(cand, frame):
    try:
        return mask_to_point_cloud(cand, "head", target_frame=frame)
    except Exception as exc:
        first = exc
    try:
        return mask_to_point_cloud(cand.mask, "head", target_frame=frame)
    except Exception as exc:
        note("mask_to_point_cloud failed: %s / %s" % (first, exc))
    return None


def button_from_points(pts):
    if len(pts) < 12:
        return None
    top = quantile([p[2] for p in pts], 0.95)
    tops = [p for p in pts if p[2] >= top - 0.005]
    if len(tops) < 5:
        return None
    cx = quantile([p[0] for p in tops], 0.5)
    cy = quantile([p[1] for p in tops], 0.5)
    spread_x = quantile([p[0] for p in tops], 0.9) - quantile([p[0] for p in tops], 0.1)
    spread_y = quantile([p[1] for p in tops], 0.9) - quantile([p[1] for p in tops], 0.1)
    return {"x": cx, "y": cy, "top": top, "n": len(pts), "sx": spread_x, "sy": spread_y}


def split_by_x(pts):
    # split a multi-button cloud into x clusters of elevated points
    if len(pts) < 30:
        return [pts]
    zs = [p[2] for p in pts]
    high = quantile(zs, 0.9)
    elevated = [p for p in pts if p[2] >= high - 0.01]
    elevated = sorted(elevated)
    groups = []
    current = [elevated[0]]
    for p in elevated[1:]:
        if p[0] - current[-1][0] > 0.03:
            groups.append(current)
            current = [p]
        else:
            current.append(p)
    groups.append(current)
    return groups


def add_button(found, btn):
    if btn is None:
        return
    if btn["sx"] > 0.09 or btn["sy"] > 0.09:
        return
    for other in found:
        if abs(other["x"] - btn["x"]) < 0.035 and abs(other["y"] - btn["y"]) < 0.035:
            if btn["n"] > other["n"]:
                other.update(btn)
            return
    found.append(btn)


def red_blob_pixels(rgb):
    height = len(rgb)
    width = len(rgb[0])
    mask = [0] * (width * height)
    for y in range(height):
        row = rgb[y]
        for x in range(width):
            p = row[x]
            if p[0] > 140 and p[1] < 110 and p[2] < 110 and p[0] - p[1] > 70:
                mask[y * width + x] = 1
    comps = components(mask, width, height, 25)
    centers = []
    for comp in comps[:6]:
        area, x0, y0, x1, y1, pix = comp
        sx = 0
        sy = 0
        for q in pix:
            sy += q // width
            sx += q % width
        centers.append((area, int(sx / len(pix)), int(sy / len(pix)), pix))
    return centers


def locate_buttons(frame, rgb):
    found = []
    for prompt in ("red button", "red round button", "button"):
        try:
            segset = segment_text("head", prompt)
        except Exception as exc:
            note("segment_text(%s) error: %s" % (prompt, exc))
            continue
        cands = seg_list(segset)
        note("segment_text(%s): %d candidates" % (prompt, len(cands)))
        for cand in cands[:10]:
            cloud = cand_cloud(cand, frame)
            if cloud is None:
                continue
            pts = cloud_points(cloud)
            btn = button_from_points(pts)
            if btn is not None and (btn["sx"] > 0.09 or btn["sy"] > 0.09):
                for group in split_by_x(pts):
                    add_button(found, button_from_points(group))
            else:
                add_button(found, btn)
        if len(found) >= 3:
            break
    if len(found) < 3 and rgb is not None:
        note("text segmentation gave %d buttons; trying red-blob point prompts" % len(found))
        for blob in red_blob_pixels(rgb):
            try:
                segset = segment_points("head", [[blob[1], blob[2]]])
                cands = seg_list(segset)
                if not cands:
                    continue
                cloud = cand_cloud(cands[0], frame)
                if cloud is not None:
                    add_button(found, button_from_points(cloud_points(cloud)))
            except Exception as exc:
                note("segment_points error: %s" % exc)
    if len(found) < 3 and rgb is not None:
        note("point prompts gave %d buttons; projecting own red-pixel masks" % len(found))
        try:
            height = len(rgb)
            width = len(rgb[0])
            for blob in red_blob_pixels(rgb):
                mask = [[False] * width for k in range(height)]
                for q in blob[3]:
                    mask[q // width][q % width] = True
                cloud = mask_to_point_cloud(mask, "head", target_frame=frame)
                add_button(found, button_from_points(cloud_points(cloud)))
        except Exception as exc:
            note("own-mask projection error: %s" % exc)
    if len(found) > 3:
        # keep the three that sit highest (button caps stand above the table and cards)
        found = sorted(found, key=neg_top)[:3]
    found = sorted(found, key=x_key)
    return found


def neg_top(btn):
    return -btn["top"]


def x_key(btn):
    return btn["x"]


# =====================================================================================
# Motion helpers
# =====================================================================================
def quat_from_matrix(m):
    # m[row][col]; returns wxyz
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2][1] - m[1][2]) / s
        y = (m[0][2] - m[2][0]) / s
        z = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if w < 0:
        n = -n
    return (w / n, x / n, y / n, z / n)


def tool_down_quat(phi_deg):
    # EE local x axis (the tool/approach axis of this arm's EE frame) points straight down;
    # local y axis lies horizontal at heading phi.
    phi = math.radians(phi_deg)
    c = math.cos(phi)
    s = math.sin(phi)
    xa = (0.0, 0.0, -1.0)
    ya = (c, s, 0.0)
    za = (s, -c, 0.0)
    m = [[xa[0], ya[0], za[0]], [xa[1], ya[1], za[1]], [xa[2], ya[2], za[2]]]
    return quat_from_matrix(m)


def ee_position(arm):
    try:
        st = get_robot_state()
        p = st.end_effector_poses[arm].position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


def arm_joints(arm):
    try:
        st = get_robot_state()
        return [float(v) for v in to_list(st.joint_positions[arm])]
    except Exception:
        return None


def result_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def result_text(res):
    parts = []
    try:
        parts.append(str(res.status))
    except Exception:
        pass
    try:
        parts.append(str(res.error))
    except Exception:
        pass
    return " ".join(parts)


def result_ok(res):
    try:
        return bool(res.ok)
    except Exception:
        return False


def go_pose(arm, pos, quat, frame, tol, max_steps, label):
    if STATE["steps"] >= STEP_BUDGET - 5:
        note("step budget exhausted before %s" % label)
        return False
    pose = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(quat), frame)
    cap = max_steps
    for attempt in range(3):
        try:
            res = move_to_pose(pose, tolerance=tol, max_steps=cap, arm=arm)
        except Exception as exc:
            note("%s: move_to_pose raised %s" % (label, exc))
            return False
        n = result_steps(res)
        STATE["steps"] += n
        if result_ok(res):
            return True
        text = result_text(res)
        if "exceed" in text and n == 0:
            cap = int(cap * 2)
            continue
        note("%s: not ok after %d steps (%s)" % (label, n, text[:160]))
        return False
    return False


def hold(arm, ticks):
    if not STATE["hold_ok"] or ticks <= 0:
        return
    joints = arm_joints(arm)
    if joints is None:
        STATE["hold_ok"] = False
        return
    emb = None
    try:
        emb = get_robot_state().embodiment
    except Exception:
        emb = None
    for tick in range(ticks):
        cmd = None
        try:
            cmd = ArmCommand("joint_position", joints, gripper_position=0.0, embodiment=emb)
        except Exception:
            try:
                cmd = ArmCommand("joint_position", joints, gripper_position=0.0)
            except Exception as exc:
                note("ArmCommand unavailable: %s" % exc)
                STATE["hold_ok"] = False
                return
        try:
            step(RobotAction(arms={arm: cmd}))
            STATE["steps"] += 1
        except Exception as exc:
            note("hold step failed: %s" % exc)
            STATE["hold_ok"] = False
            return


def wait_ticks(arm, ticks, hover, quat, frame):
    # Idle at hover for `ticks` control ticks. Uses one-tick holds; if those are unavailable,
    # bobs 1.5 cm above the hover pose instead (never toward the button).
    if ticks <= 0 or STATE["steps"] >= STEP_BUDGET - 150:
        return
    start = STATE["steps"]
    if STATE["hold_ok"]:
        hold(arm, ticks)
        if STATE["hold_ok"]:
            return
    for k in range(3):
        if STATE["steps"] - start >= ticks:
            return
        go_pose(arm, (hover[0], hover[1], hover[2] + 0.015), quat, frame, 0.01, 60, "wait up")
        go_pose(arm, hover, quat, frame, 0.01, 60, "wait down")


def pick_orientation(arm, btn, frame, preferred):
    candidates = []
    for phi in preferred:
        candidates.append(tool_down_quat(phi))
    pos = (btn["x"], btn["y"], btn["top"] + HOVER_OFFSET)
    for quat in candidates:
        try:
            ik = solve_ik(Pose(pos, quat, frame), arm=arm)
            if result_ok(ik):
                return quat, True
        except Exception as exc:
            note("solve_ik error: %s" % exc)
    return candidates[0], False


def press_button(arm, btn, count, quat, frame, label, arrive=True):
    cx = btn["x"]
    cy = btn["y"]
    top = btn["top"]
    hover = (cx, cy, top + HOVER_OFFSET)
    if arrive:
        go_pose(arm, (cx, cy, top + APPROACH_OFFSET), quat, frame, 0.02, 250, label + " approach")
    go_pose(arm, hover, quat, frame, 0.01, 150, label + " hover")
    done = 0
    last_press_end = None
    for k in range(count):
        if last_press_end is not None:
            wait_ticks(arm, MIN_CYCLE - (STATE["steps"] - last_press_end) - 6, hover, quat, frame)
        if STATE["steps"] >= STEP_BUDGET - 20:
            note("budget nearly spent; stopping presses on %s" % label)
            break
        go_pose(arm, (cx, cy, top + PRESS_OFFSET), quat, frame, 0.012, 40, label + " press")
        if STATE["steps"] < STEP_BUDGET - 150:
            hold(arm, BOTTOM_TICKS)
        last_press_end = STATE["steps"]
        ee = ee_position(arm)
        if ee is not None and ee[2] > top + CONTACT_OFFSET:
            note("%s press %d: EE z %.4f above contact level; re-issuing" % (label, k, ee[2]))
            go_pose(arm, (cx, cy, top + PRESS_OFFSET - 0.004), quat, frame, 0.012, 40, label + " press retry")
        go_pose(arm, hover, quat, frame, 0.01, 40, label + " release")
        ee = ee_position(arm)
        if ee is not None and ee[2] < top + RELEASE_OFFSET:
            note("%s release %d: EE z %.4f still low; re-issuing" % (label, k, ee[2]))
            go_pose(arm, hover, quat, frame, 0.01, 40, label + " release retry")
        if STATE["steps"] < STEP_BUDGET - 150:
            hold(arm, HOLD_TICKS)
        done += 1
    return done


def return_arm(arm, joints0, btn, quat, frame):
    if btn is not None:
        go_pose(arm, (btn["x"], btn["y"], btn["top"] + APPROACH_OFFSET), quat, frame, 0.02, 200, arm + " lift")
    if joints0 is not None:
        try:
            res = move_to_joints(joints0, tolerance=0.02, max_steps=200, arm=arm)
            STATE["steps"] += result_steps(res)
            if result_ok(res):
                return
        except Exception as exc:
            note("move_to_joints home failed: %s" % exc)
    try:
        res = go_home(arm=arm)
        STATE["steps"] += result_steps(res)
    except Exception as exc:
        note("go_home failed: %s" % exc)


def retreat_arm(arm, joints0, btn, quat, frame, other_arm):
    # Lift, then clear sideways to the outermost button on this arm's own side, at approach
    # height; fall back to the start configuration if that is not reachable.
    if btn is None:
        return
    go_pose(arm, (btn["x"], btn["y"], btn["top"] + APPROACH_OFFSET), quat, frame, 0.02, 150, arm + " lift")
    side = buttons[0] if arm == ARM_L else buttons[-1]
    if side is btn:
        return
    if not go_pose(arm, (side["x"], side["y"], side["top"] + APPROACH_OFFSET), quat, frame, 0.02, 150, arm + " clear"):
        return_arm(arm, joints0, None, quat, frame)


# =====================================================================================
# Instruction parsing
# =====================================================================================
def parse_plan(language):
    text = language.lower().replace(",", " , ").replace(".", " . ")
    words = text.split()
    clauses = []
    current = []
    for w in words:
        if w in (",", ".", "then", "and") and current:
            clauses.append(current)
            current = []
        elif w not in (",", "."):
            current.append(w)
    if current:
        clauses.append(current)
    plan = []
    for cl in clauses:
        if "button" not in cl:
            continue
        bi = cl.index("button")
        which = None
        if bi > 0 and cl[bi - 1] in ("left", "middle", "right", "center", "centre"):
            which = cl[bi - 1]
            if which in ("center", "centre"):
                which = "middle"
        if which is None:
            continue
        source = None
        if "once" in cl:
            source = "once"
        for i in range(len(cl) - 1):
            if cl[i] == "number" and i + 3 < len(cl) and cl[i + 1] == "on" and cl[i + 2] == "the":
                if cl[i + 3] in ("left", "right"):
                    source = cl[i + 3]
        if source is None:
            continue
        plan.append((which, source))
    return plan


# =====================================================================================
# Main
# =====================================================================================
language = ""
try:
    language = get_task_context().language
except Exception as exc:
    note("task context error: %s" % exc)
report["language"] = language
note("language: %s" % language)

state0 = get_robot_state()
frame = "world"
try:
    frame = state0.base_frame
except Exception:
    frame = "world"
report["frame"] = frame
try:
    report["controller"] = str(cam_rmbench.get_controller_metadata())[:600]
except Exception as exc:
    report["controller"] = "unavailable: %s" % exc

ARM_L = "primary"
ARM_R = "secondary"
joints0 = {ARM_L: arm_joints(ARM_L), ARM_R: arm_joints(ARM_R)}
note("initial EE: L=%s R=%s" % (str(ee_position(ARM_L)), str(ee_position(ARM_R))))

# 1) read the two numbers before anything moves into view
digits, rgb0 = read_digits()
if digits is None:
    note("DIGITS UNREADABLE: falling back to prior guess")
    digits = (5, 1, "prior")
left_num = int(digits[0])
right_num = int(digits[1])
report["digits"] = [left_num, right_num, digits[2]]
note("digits read: left=%d right=%d via %s" % (left_num, right_num, digits[2]))

# 2) plan from the instruction (defaults to the demonstrated structure)
plan = parse_plan(language)
names = [p[0] for p in plan]
if len(plan) < 2 or "right" not in names and "left" not in names:
    plan = [("left", "left"), ("middle", "right"), ("right", "once")]
    note("instruction parse incomplete; using default plan")
report["plan"] = plan

# 3) locate buttons
buttons = locate_buttons(frame, rgb0)
report["buttons"] = [(round(b["x"], 4), round(b["y"], 4), round(b["top"], 4), b["n"]) for b in buttons]
note("buttons: %s" % str(report["buttons"]))
if len(buttons) < 3:
    raise ValueError("expected three buttons, perceived %d" % len(buttons))
by_name = {"left": buttons[0], "middle": buttons[1], "right": buttons[2]}

# 4) close both grippers (press with closed fingertips, as demonstrated)
for arm in (ARM_L, ARM_R):
    try:
        res = close_gripper(arm=arm)
        STATE["steps"] += result_steps(res)
    except Exception as exc:
        note("close_gripper(%s) failed: %s" % (arm, exc))

# 5) execute plan
quats = {}
last_btn = {ARM_L: None, ARM_R: None}
active = None
pressed = []
for item in plan:
    which, source = item
    if source == "once":
        count = 1
    elif source == "left":
        count = left_num
    else:
        count = right_num
    btn = by_name[which]
    arm = ARM_R if which == "right" else ARM_L
    if active is not None and active != arm:
        retreat_arm(active, joints0[active], last_btn[active], quats.get(active), frame, arm)
    if arm not in quats:
        pref = (90.0, -90.0, 0.0, 180.0) if arm == ARM_L else (-90.0, 90.0, 180.0, 0.0)
        quat, ik_ok = pick_orientation(arm, btn, frame, pref)
        quats[arm] = quat
        note("%s orientation %s ik_ok=%s" % (arm, str(quat), ik_ok))
    if last_btn[arm] is not None and last_btn[arm] is not btn and active == arm:
        prev = last_btn[arm]
        go_pose(arm, (prev["x"], prev["y"], prev["top"] + APPROACH_OFFSET), quats[arm], frame, 0.02, 120, which + " leave previous")
    done = press_button(arm, btn, count, quats[arm], frame, which, arrive=True)
    pressed.append((which, count, done))
    last_btn[arm] = btn
    active = arm
    note("pressed %s %d/%d times; steps so far %d" % (which, done, count, STATE["steps"]))

if active is not None:
    go_pose(active, (last_btn[active]["x"], last_btn[active]["y"], last_btn[active]["top"] + APPROACH_OFFSET),
            quats[active], frame, 0.02, 150, "final lift")

report["pressed"] = pressed
report["steps_used"] = STATE["steps"]
result = report
