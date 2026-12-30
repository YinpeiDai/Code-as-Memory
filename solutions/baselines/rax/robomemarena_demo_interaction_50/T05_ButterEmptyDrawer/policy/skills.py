"""Task skills: drawer open/close, butter pick and place."""
import numpy as np
import motion
from motion import R_SIDE, R_DOWN

DRAWER_Z = {"top": 0.670, "middle": 0.605, "bottom": 0.530}
TRAVEL = 0.18          # demo drawers open ~0.175-0.18 m
TRAVEL_TARGET = 0.172  # pull target (end stop at ~0.183)
GAP_HOLD_MIN = 0.006   # finger gap when holding the handle ~0.017


def approach_handle(r, hx, hy, z, log):
    r.grip_cmd = -1.0
    pre = np.array([hx, hy - 0.08, z])
    # go to pre-grasp: first move above/level at back-off distance
    e1, _ = r.fast_move(pre, R_SIDE, tol=0.006, gain=0.9, max_steps=160)
    e2, _ = r.fast_move(np.array([hx, hy, z]), R_SIDE, tol=0.004, gain=0.6, max_steps=80)
    log(f"approach z={z:.3f} pre_err={e1:.4f} err={e2:.4f} pos={r.pos.round(3).tolist()}")
    return e2


def pull_drawer(r, hx, hy, z, log, travel=TRAVEL):
    r.close_grip()
    log(f"grasp gap={r.gap:.4f}")
    if r.gap < GAP_HOLD_MIN:
        return False, 0.0
    tgt = np.array([hx, hy - travel - 0.02, z])
    best = r.pos[1]; stall = 0; used = 0
    while used < 120:
        a = r.action_toward(tgt, R_SIDE, gain=0.8, vmax=0.8)
        r.step([a] * 5); used += 5
        if r.pos[1] < best - 0.002:
            best = r.pos[1]; stall = 0
        else:
            stall += 1
        if r.pos[1] <= tgt[1] + 0.003 or stall >= 2:
            break
    opened = hy - r.pos[1]
    log(f"pulled: y={r.pos[1]:.3f} opened={opened:.3f} gap={r.gap:.4f} used={used}")
    return r.gap > GAP_HOLD_MIN, opened


def push_drawer(r, hx, hy, z, log):
    tgt = np.array([hx, hy + 0.01, z])
    best = r.pos[1]; stall = 0; used = 0
    while used < 120:
        a = r.action_toward(tgt, R_SIDE, gain=0.8, vmax=0.8)
        r.step([a] * 5); used += 5
        if r.pos[1] > best + 0.002:
            best = r.pos[1]; stall = 0
        else:
            stall += 1
        if r.pos[1] >= hy - 0.005 or stall >= 2:
            break
    log(f"pushed: y={r.pos[1]:.3f} (hy={hy:.3f}) gap={r.gap:.4f} used={used}")
    return r.pos[1]


def release_and_back(r, hx, hy, z, log, back=0.08):
    r.open_grip()
    r.fast_move(np.array([hx, r.pos[1] - back, z]), R_SIDE, tol=0.008, gain=0.8, max_steps=60)
    log(f"released, backed to {r.pos.round(3).tolist()}")


BUTTER_GRASP_OFFSET = (-0.008, 0.002)   # detected blob centre -> demo grasp point
BUTTER_GRASP_Z = 0.437


def pick_butter(r, bx, by, log):
    """Assumes gripper free, somewhere in front of cabinet. Returns True if holding."""
    r.grip_cmd = -1.0
    gx, gy = bx + BUTTER_GRASP_OFFSET[0], by + BUTTER_GRASP_OFFSET[1]
    # retreat from the cabinet and rise
    r.fast_move(np.array([r.pos[0], min(r.pos[1], 0.16), max(r.pos[2], 0.70)]), R_SIDE, tol=0.01, gain=0.9, max_steps=80)
    # travel + rotate to top-down above butter
    r.fast_move(np.array([gx, gy, 0.62]), R_DOWN, tol=0.006, rtol=0.05, gain=0.9, max_steps=160)
    r.fast_move(np.array([gx, gy, 0.50]), R_DOWN, tol=0.005, gain=0.7, max_steps=80)
    r.fast_move(np.array([gx, gy, BUTTER_GRASP_Z]), R_DOWN, tol=0.003, gain=0.5, max_steps=60)
    log(f"at butter grasp pos={r.pos.round(3).tolist()}")
    r.close_grip()
    log(f"butter grasp gap={r.gap:.4f}")
    r.fast_move(np.array([gx, gy, 0.60]), R_DOWN, tol=0.01, gain=0.7, max_steps=60)
    held = r.gap > 0.02
    log(f"lifted pos={r.pos.round(3).tolist()} gap={r.gap:.4f} held={held}")
    return held


def place_butter(r, hx, y_open, log, z_release=0.745):
    tx, ty = hx - 0.01, y_open + 0.09
    r.fast_move(np.array([r.pos[0], r.pos[1], 0.82]), R_DOWN, tol=0.01, gain=0.9, max_steps=60)
    r.fast_move(np.array([tx, ty, 0.82]), R_DOWN, tol=0.008, gain=0.9, max_steps=160)
    r.fast_move(np.array([tx, ty, z_release]), R_DOWN, tol=0.005, gain=0.6, max_steps=60)
    log(f"release at {r.pos.round(3).tolist()}")
    r.open_grip()
    r.fast_move(np.array([tx, ty - 0.05, 0.85]), R_DOWN, tol=0.01, gain=0.8, max_steps=60)
    log(f"after release pos={r.pos.round(3).tolist()} gap={r.gap:.4f}")
