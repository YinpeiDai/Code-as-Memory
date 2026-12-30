"""Task phases for T20 cookies/chocolate/microwave, mirroring the expert demo structure.
All targets are relative to perceived geometry: handle grasp point g, box grasp xy."""
import numpy as np
from robot import Bot, R_DOWN, R_SIDE, EpisodeEnded
from pull_rows import PULL_ROWS

HOME = np.array([-0.058, 0.0, 0.671])


class PhaseFailed(Exception):
    pass


def approach_handle(b, g, log):
    pre = g + np.array([-0.002, -0.171, 0.0])
    b.grip = -1.0
    b.servo(pre, R_SIDE, tol=0.006, rtol=0.04, max_steps=120, chunk=10, label='pre-handle')
    b.servo(pre, R_SIDE, tol=0.003, rtol=0.02, max_steps=30, chunk=5, label='pre-handle-fine')
    b.servo(g, R_SIDE, tol=0.0025, rtol=0.03, max_steps=60, chunk=6, label='handle')
    log(f'at handle pos={np.round(b.pos,4)} target={np.round(g,4)}')


def phase_open_door(b, g, log):
    """g: handle grasp point (x,y,z). Returns True if the grip held the handle."""
    g = np.asarray(g, float)
    approach_handle(b, g, log)
    b.gripper(True, 18)
    gap = b.finger_gap
    log(f'handle closed gap={gap:.4f}')
    if gap < 0.008:
        log('handle grasp missed (gap small)')
        b.gripper(False, 8)
        b.servo(g + np.array([0, -0.12, 0]), R_SIDE, tol=0.01, max_steps=40, label='handle-backoff')
        return False
    for i in range(0, len(PULL_ROWS), 21):
        b.step(PULL_ROWS[i:i + 21])
    log(f'after pull pos={np.round(b.pos,4)} rel={np.round(b.pos-g,4)} gap={b.finger_gap:.4f}')
    b.gripper(False, 10)
    return True


def pick_top(b, xy, z_grasp, log, label, z_above=0.677):
    """Top-down grasp of a box at xy, then lift to 0.557+. Returns finger gap after lift."""
    xy = np.asarray(xy, float)
    b.grip = -1.0
    b.servo([xy[0], xy[1], z_above], R_DOWN, tol=0.008, rtol=0.05, max_steps=150, chunk=10, label=label + '-above')
    b.servo([xy[0], xy[1], z_above], R_DOWN, tol=0.003, rtol=0.02, max_steps=40, chunk=5, label=label + '-above-fine')
    b.servo([xy[0], xy[1], z_grasp], R_DOWN, tol=0.003, rtol=0.03, max_steps=80, chunk=6, label=label + '-descend')
    log(f'{label} at grasp pos={np.round(b.pos,4)} target=({xy[0]:.4f},{xy[1]:.4f},{z_grasp})')
    b.gripper(True, 18)
    log(f'{label} closed gap={b.finger_gap:.4f}')
    b.servo([xy[0], xy[1], z_grasp + 0.12], R_DOWN, tol=0.006, max_steps=60, chunk=10, label=label + '-lift')
    gap = b.finger_gap
    log(f'{label} lifted gap={gap:.4f}')
    return gap


def place_cookies(b, g, cook, log):
    transit = [cook[0] - 0.147, cook[1] + 0.192, 0.557]
    b.servo(transit, R_DOWN, tol=0.006, max_steps=80, chunk=10, label='cook-transit')
    b.servo(transit, R_SIDE, tol=0.006, rtol=0.04, max_steps=80, chunk=10, label='cook-rotate')
    log(f'cook transit pos={np.round(b.pos,4)} gap={b.finger_gap:.4f}')
    b.servo(g + [-0.046, 0.034, 0.016], R_SIDE, tol=0.004, rtol=0.04, max_steps=100, chunk=10, label='cook-insert')
    b.servo(g + [-0.029, 0.056, -0.004], R_SIDE, tol=0.004, rtol=0.04, max_steps=40, chunk=6, label='cook-place')
    log(f'cook place pos={np.round(b.pos,4)} rel={np.round(b.pos-g,4)} gap={b.finger_gap:.4f}')
    b.gripper(False, 14)
    b.servo(g + [-0.002, -0.093, -0.010], R_SIDE, tol=0.006, rtol=0.05, max_steps=60, chunk=10, label='cook-retreat')
    b.servo(g + [0.0, -0.104, 0.129], R_SIDE, tol=0.008, rtol=0.05, max_steps=60, chunk=10, label='cook-up')


def insert_chocolate(b, g, choc, log):
    transit = [choc[0] - 0.196, choc[1] + 0.191, 0.56]
    b.servo(transit, R_DOWN, tol=0.006, max_steps=80, chunk=10, label='choc-transit')
    b.servo(transit, R_SIDE, tol=0.006, rtol=0.04, max_steps=80, chunk=10, label='choc-rotate')
    log(f'choc transit pos={np.round(b.pos,4)} gap={b.finger_gap:.4f}')
    b.servo(g + [-0.058, -0.065, 0.018], R_SIDE, tol=0.004, rtol=0.04, max_steps=100, chunk=8, label='choc-insert')
    log(f'choc insert pos={np.round(b.pos,4)} rel={np.round(b.pos-g,4)} gap={b.finger_gap:.4f}')
    # expert success happened by here; push a little deeper if needed
    for dy in (-0.05, -0.035, -0.02):
        b.servo(g + [-0.055, dy, 0.018], R_SIDE, tol=0.004, rtol=0.05, max_steps=30, chunk=6, label='choc-deeper')
        log(f'choc deeper pos={np.round(b.pos,4)} rel={np.round(b.pos-g,4)}')
