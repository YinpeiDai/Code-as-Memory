import numpy as np
from motion import move_fast


def grip_rows(grip, n):
    return [[0, 0, 0, 0, 0, 0, grip]] * n


def finger_gap(st):
    return float(st[6] - st[7])


def pick(rb, xy, ztop, top_z, yaw=0.0, log=print, carry_z=0.87):
    """Top-down grasp. Returns (state, ok, grasp_z)."""
    x, y = xy
    zg = max(ztop - 0.025, top_z + 0.03)
    st = move_fast(rb, [x, y, max(ztop + 0.06, zg + 0.07)], grip=-1, yaw=yaw, tol=0.007)
    st = move_fast(rb, [x, y, zg + 0.035], grip=-1, yaw=yaw, tol=0.006, vmax=0.8)
    st = move_fast(rb, [x, y, zg], grip=-1, yaw=yaw, tol=0.005, vmax=0.4, max_calls=3)
    log(f"pick: at grasp pose {np.round(st[:3],3)} target ({x:.3f},{y:.3f},{zg:.3f})")
    grasp_z = float(st[2])
    st, _ = rb.step(grip_rows(1, 10))
    gap = finger_gap(st)
    st = move_fast(rb, [st[0], st[1], carry_z], grip=1, yaw=yaw, tol=0.012, max_calls=3)
    gap2 = finger_gap(st)
    log(f"pick: gap after close {gap:.4f}, after lift {gap2:.4f}")
    return st, gap2 > 0.01, grasp_z


def place(rb, xy, rel_z, top_z, yaw=0.0, log=print, carry_z=0.87):
    x, y = xy
    st = move_fast(rb, [x, y, carry_z], grip=1, yaw=yaw, tol=0.008)
    zr = top_z + rel_z + 0.015
    st = move_fast(rb, [x, y, zr + 0.04], grip=1, yaw=yaw, tol=0.006, vmax=0.8)
    st = move_fast(rb, [x, y, zr], grip=1, yaw=yaw, tol=0.005, vmax=0.4, max_calls=3, stall=0.003)
    log(f"place: at release pose {np.round(st[:3],3)} target ({x:.3f},{y:.3f},{zr:.3f})")
    st, _ = rb.step(grip_rows(-1, 6))
    st = move_fast(rb, [st[0], st[1], carry_z], grip=-1, yaw=yaw, tol=0.012, max_calls=3)
    return st
