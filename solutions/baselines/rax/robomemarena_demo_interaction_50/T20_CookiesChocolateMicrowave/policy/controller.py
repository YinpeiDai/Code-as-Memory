"""Autonomous controller for T20_CookiesChocolateMicrowave.
Open microwave door (side grasp on handle, pull), put cookies (bright box) inside, then push chocolate (dark box)
into the microwave where the cookies were placed. Targets come from agentview depth perception."""
import os, sys, time, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Bot, EpisodeEnded, R_DOWN, R_SIDE  # noqa: E402
from percep import perceive_meta, box_near, COOK_OFF, CHOC_OFF  # noqa: E402
from task import (phase_open_door, pick_top, place_cookies, insert_chocolate, HOME)  # noqa: E402

# Priors (means of 50 expert demos), used only if perception fails
PRIOR_G = np.array([0.047, 0.414, 0.582])
PRIOR_COOK = np.array([0.164, -0.094])
PRIOR_CHOC = np.array([0.165, -0.191])


def make_logger():
    os.makedirs('/workspace/output', exist_ok=True)
    fh = open('/workspace/output/controller_log.txt', 'a')
    t0 = time.time()

    def log(msg):
        line = f'[{time.time()-t0:7.1f}s] {msg}'
        print(line, flush=True)
        try:
            fh.write(line + '\n'); fh.flush()
        except Exception:
            pass
    return log


def sane(v, prior, tol):
    return v is not None and np.all(np.abs(np.asarray(v)[:len(prior)] - prior[:len(v)]) < tol)


def perceive(b, log):
    meta, im = b.observe(decode=True)
    r = perceive_meta(meta, im)
    log(f'perception: handle={np.round(r.get("handle", np.zeros(3)), 4)} cook={np.round(r.get("cook", np.zeros(2)), 4)} '
        f'choc={np.round(r.get("choc", np.zeros(2)), 4)} notes={r.get("notes")} bright={r.get("bright")}')
    return r


def regrasp_box(b, xy, off, z_grasp, z_above, log, label):
    """Pick a box with verification; re-locate it near the last estimate after a miss."""
    xy = np.asarray(xy, float)
    for attempt in range(3):
        if attempt > 0:
            b.grip = -1.0
            b.hold(6)
            b.servo(HOME, R_DOWN, tol=0.02, rtol=0.1, max_steps=120, chunk=10, label='home')
            try:
                meta, im = b.observe(decode=True)
                cand = box_near(meta, im, xy, off)
                log(f'{label}: re-located at {cand}')
                if cand is not None:
                    xy = cand
            except Exception as e:
                log(f'{label}: re-perception error {e!r}')
        gap = pick_top(b, xy, z_grasp, log, f'{label}{attempt}', z_above=z_above)
        if gap > 0.015:
            return xy, True
        log(f'{label}: grasp failed (gap {gap:.4f}), retrying')
    return xy, False


def run(b, log):
    r = perceive(b, log)
    g = r.get('handle'); cook = r.get('cook'); choc = r.get('choc')
    if not sane(g, PRIOR_G, 0.15):
        log('handle perception implausible -> prior'); g = PRIOR_G.copy()
    if not sane(cook, PRIOR_COOK, 0.12):
        log('cookie perception implausible -> prior'); cook = PRIOR_COOK.copy()
    if not sane(choc, PRIOR_CHOC, 0.12):
        log('chocolate perception implausible -> prior'); choc = PRIOR_CHOC.copy()
    g = np.asarray(g, float)

    # 1. open the door
    for attempt in range(3):
        if phase_open_door(b, g, log):
            break
        log(f'door attempt {attempt} failed')
    log(f'door done steps={b.steps}')

    # 2. cookies
    cook, ok = regrasp_box(b, cook, COOK_OFF, 0.438, 0.677, log, 'cook')
    log(f'cookie grasp ok={ok}')
    place_cookies(b, g, cook, log)
    log(f'cookies placed steps={b.steps}')

    # 3. chocolate
    choc, ok = regrasp_box(b, choc, CHOC_OFF, 0.441, 0.684, log, 'choc')
    log(f'chocolate grasp ok={ok}')
    insert_chocolate(b, g, choc, log)
    log(f'chocolate inserted steps={b.steps}; episode not ended yet')


def main(ctx):
    log = make_logger()
    b = Bot(ctx, log=log)
    try:
        run(b, log)
    except EpisodeEnded:
        log(f'episode ended (steps={b.steps})')
    except Exception:
        log('controller exception:\n' + traceback.format_exc())
    log(f'done steps={b.steps} ended={b.ended} wall={time.time()-b.t0:.0f}s')
