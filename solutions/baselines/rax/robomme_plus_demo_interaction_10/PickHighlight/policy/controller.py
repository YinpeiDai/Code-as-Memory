"""PickHighlight controller (shell-game variant): track all cubes, pick highlighted ones, press button."""
import os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np
import ctl, tracker, percep

OUT = "/workspace/output"


class Logger:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(os.path.join(OUT, "controller_log.txt"), "a")
        self.t0 = time.time()

    def __call__(self, s):
        line = f"[{time.time()-self.t0:7.1f}] {s}"
        try:
            print(line, flush=True)
        except Exception:
            pass
        try:
            self.f.write(line+"\n"); self.f.flush()
        except Exception:
            pass


def n_hl(dets):
    return sum(1 for d in dets if d.get("hl_wrist", 0) >= 0.6)


def run(ctx, log):
    C = ctl.Ctl(ctx, log)
    o = C.rb.observe()
    log(f"start step {o.step_id} state {np.round(o.state, 4).tolist()} remaining {o.remaining}")
    C.button = C.find_button(o)
    log(f"button {None if C.button is None else C.button.round(4)}")
    C.S = tracker.SceneTracker(C.button, log=log)
    n = C.S.init(o, o.step_id or 0)
    log(f"tracker init {n} cubes")
    # ---- watch highlights from home ----
    C.hl_phase = True
    seen = 0; t_start = o.step_id or 0
    while not C.rb.ended:
        C.hold(2, -1)
        o = C.rb.obs; t = o.step_id
        dets = C.S.last_dets if hasattr(C.S, "last_dets") else []
        k = n_hl(dets)
        if k > 0:
            seen += 1
        if (seen >= 8) or (seen > 0 and k == 0) or t >= 46:
            break
    C.hl_phase = False
    for k, tr in enumerate(C.S.T.tracks):
        tr["hl_votes"] = tr["hl_votes"][1:]  # drop init (pre-highlight) votes
        tr["hl_front"] = tr.get("hl_front", [])[1:]
    hl = [k for k in range(len(C.S.T.tracks)) if C.S.hl_score(k) >= 0.5]
    log(f"highlight frames {seen} at step {C.rb.obs.step_id}; targets {hl} "
        f"{[C.S.T.tracks[k]['xy'].round(3).tolist() for k in hl]}")
    log("scores " + str([round(C.S.hl_score(k), 2) for k in range(len(C.S.T.tracks))]))
    # ---- first press ----
    C.press_button()
    # ---- picks ----
    attempts = {}
    while not C.rb.ended:
        k = C.next_target()
        if k is None:
            break
        if C.remaining < 90:
            log(f"step budget low ({C.remaining}); stop picking"); break
        attempts[k] = attempts.get(k, 0)+1
        log(f"target {k} attempt {attempts[k]} at {C.track_xy(k).round(3)} step {C.rb.obs.step_id}")
        ok = C.pick(k)
        if not ok and attempts[k] >= 3:
            log(f"giving up on {k} (skip; recovery may retry)"); C.S.T.tracks[k]["skip"] = True
    # ---- final press ----
    if not C.rb.ended:
        C.press_button()
    if not C.rb.ended:
        C.hold(4, 1)
    if not C.rb.ended:
        log("episode not ended after final press; pressing again")
        C.press_button(); C.hold(4, 1)
    # ---- recovery: some target missed (tracking confusion) -> try next most likely cubes ----
    tries = 0
    while not C.rb.ended and C.remaining > 110 and tries < 6:
        cand = [k for k, tr in enumerate(C.S.T.tracks) if not tr["done"]]
        if not cand:
            break
        p = C.rb.pos[:2]
        cand.sort(key=lambda k: (-round(C.S.hl_score(k), 1), -C.S.T.tracks[k].get("reassoc", 0),
                                 np.linalg.norm(C.S.T.tracks[k]["xy"]-p)))
        k = cand[0]; tries += 1
        log(f"recovery {tries}: track {k} score {C.S.hl_score(k):.2f} at {C.track_xy(k).round(3)}")
        if not C.pick(k):
            C.S.T.tracks[k]["done"] = True
            continue
        C.press_button(); C.hold(4, 1)
    log(f"end: step {C.rb.obs.step_id} ended {C.rb.ended}")


def main(ctx):
    log = Logger()
    try:
        run(ctx, log)
    except Exception as e:
        log("FATAL " + repr(e) + "\n" + traceback.format_exc())
