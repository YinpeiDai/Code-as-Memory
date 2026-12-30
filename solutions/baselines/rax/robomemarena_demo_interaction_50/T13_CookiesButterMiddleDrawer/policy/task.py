"""Task phases for: put cookies then butter into the middle drawer."""
import numpy as np

from motion import R_DOWN, R_HANDLE

OPEN, CLOSE = -1.0, 1.0

COOKIES = np.array([0.216, -0.328, 0.433])
BUTTER = np.array([0.110, -0.203, 0.434])
PULL = 0.24            # drawer pull distance along -y
COOKIE_DROP = np.array([-0.037, -0.036, 0.133])  # relative to handle grasp point
BUTTER_DROP = np.array([-0.001, -0.045, 0.121])
# The drawer drop zone and the far side of the objects are near the arm's reach limit:
# z 0.95 / 0.85 stalled there (ep6, ep7). Lift to LIFT_Z at the object, pass over the drawer at OVER_Z.
LIFT_Z = 0.75
OVER_Z = 0.80
TRANSPORT_Z = OVER_Z


def open_drawer(rb, H, log=print):
    H = np.asarray(H, float)
    pre = H + np.array([0.0, -0.10, 0.0])
    log(f"[drawer] pregrasp {pre.round(3)}")
    rb.move_to(pre + [0, 0, 0.01], R_HANDLE, OPEN, tol=0.008, rtol=0.04, max_steps=100, chunk=8)
    rb.move_to(pre, R_HANDLE, OPEN, tol=0.004, rtol=0.02, max_steps=40, chunk=4, final_chunk=3)
    log(f"[drawer] at pre {rb.pos.round(3)} rerr {np.linalg.norm(rb.rot_err(R_HANDLE)):.3f}")
    rb.linear(H, R_HANDLE, OPEN, speed=0.008, tol=0.002, max_steps=80)
    log(f"[drawer] at handle {rb.pos.round(4)} target {H.round(4)}")
    rb.hold(CLOSE, 10)
    log(f"[drawer] closed gap {rb.gap:.4f}")
    end = H + np.array([0.0, -PULL, 0.0])
    rb.linear(end, R_HANDLE, CLOSE, speed=0.008, tol=0.003, max_steps=120)
    log(f"[drawer] pulled to {rb.pos.round(4)} gap {rb.gap:.4f}")
    rb.hold(OPEN, 10)
    back = end + np.array([0.0, -0.10, 0.0])
    rb.linear(back, R_HANDLE, OPEN, speed=0.012, tol=0.01, max_steps=40, settle=False)
    log(f"[drawer] backed off {rb.pos.round(3)}")
    return end


def pick(rb, obj, log=print, name="obj", close_steps=12):
    obj = np.asarray(obj, float)
    above = obj + np.array([0, 0, 0.20])
    rb.move_to(above, R_DOWN, OPEN, tol=0.01, rtol=0.04, max_steps=120, chunk=8)
    rb.move_to(obj + [0, 0, 0.06], R_DOWN, OPEN, tol=0.005, rtol=0.03, max_steps=50, chunk=6, final_chunk=3)
    rb.linear(obj, R_DOWN, OPEN, speed=0.01, tol=0.003, max_steps=50)
    log(f"[{name}] at grasp {rb.pos.round(4)} target {obj.round(4)}")
    rb.hold(CLOSE, close_steps)
    log(f"[{name}] gap after close {rb.gap:.4f}")
    rb.linear(obj + [0, 0, 0.15], R_DOWN, CLOSE, speed=0.01, tol=0.01, max_steps=40, settle=False)
    return rb.gap


def place(rb, drop, log=print, name="obj"):
    drop = np.asarray(drop, float)
    up = rb.pos.copy(); up[2] = LIFT_Z
    rb.move_to(up, R_DOWN, CLOSE, tol=0.03, rtol=0.05, max_steps=40, chunk=8)
    over = drop.copy(); over[2] = OVER_Z
    rb.move_to(over, R_DOWN, CLOSE, tol=0.01, rtol=0.04, max_steps=100, chunk=8)
    rb.linear(drop, R_DOWN, CLOSE, speed=0.012, tol=0.005, max_steps=50)
    log(f"[{name}] at drop {rb.pos.round(4)} target {drop.round(4)} gap {rb.gap:.4f}")
    rb.hold(OPEN, 10)
    rb.linear(drop + [0, 0, 0.15], R_DOWN, OPEN, speed=0.012, tol=0.02, max_steps=30, settle=False)
