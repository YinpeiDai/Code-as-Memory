"""T19: move tomato sauce, milk, orange juice from cabinet1 top to cabinet2 top, in order."""
import os, sys, time, json, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motion import Robot, move_fast, EpisodeEnded  # noqa: E402
from scene import find_cabinets  # noqa: E402
from objects import segment, assign, box_yaw, choose_yaw  # noqa: E402
from skills import pick, place  # noqa: E402

ORDER = ("sauce", "milk", "juice")
SLOTS = {"sauce": (-0.045, 0.045), "milk": (0.055, 0.045), "juice": (0.0, -0.045)}
HOVER_Z = 0.95
CAM_DX = 0.05  # wrist camera sits ~5 cm +x of the tcp at yaw 0
OUT = "/workspace/output"

T0 = time.time()


def log(msg):
    line = f"[{time.time() - T0:7.1f}s] {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(OUT, "controller_log.txt"), "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def perceive_cab1(rb, cab1, top_z, remaining, dx=0.0, dy=0.0):
    cx, cy = cab1["center"]
    move_fast(rb, [cx - CAM_DX + dx, cy + dy, HOVER_Z], grip=-1, yaw=0.0, tol=0.012, max_calls=3)
    o = rb.observe()
    save_img(o, f"perceive_{rb.steps:04d}")
    b = cab1["box"]
    box = (b[0] - 0.06, b[1] + 0.06, b[2] - 0.05, b[3] + 0.05)
    cl = segment(o, "wrist", box, top_z, expected=len(remaining))
    a = assign(cl, labels=tuple(remaining))
    desc = {l: (np.round(c["xy"], 3).tolist(), round(c["ztop"], 3), {k: round(v, 2) for k, v in c["scores"].items()}) for l, c in a.items()}
    log(f"perceive: {len(cl)} clusters, assignment {desc}")
    return cl, a


def save_img(o, name):
    try:
        from PIL import Image
        Image.fromarray(np.concatenate([o.rgb["agentview"], o.rgb["wrist"]], 1)).save(os.path.join(OUT, name + ".png"))
    except Exception as e:
        log(f"save_img failed {e!r}")


def check_cab(rb, cab, top_z, tag):
    o = rb.observe()
    save_img(o, tag)
    b = cab["box"]
    box = (b[0] - 0.03, b[1] + 0.03, b[2] - 0.03, b[3] + 0.03)
    cl = segment(o, "wrist", box, top_z)
    a = assign(cl)
    log(f"check {tag}: {len(cl)} clusters " + str({l: np.round(c["xy"], 3).tolist() for l, c in a.items()}))
    return cl, a


def grasp_yaw(label, c, cl):
    others = [d["pts"] for d in cl if d is not c]
    if label == "sauce":
        cands = list(np.radians(np.arange(-80, 81, 10)))
    else:
        b = box_yaw(c["top_pts"])
        cands = [((b + k * np.pi / 2 + np.pi / 2) % np.pi) - np.pi / 2 for k in range(2)]
    yw, s = choose_yaw(c["xy"], others, cands)
    return float(yw), float(s)


def run(ctx):
    rb = Robot(ctx, log=log)
    o = rb.observe()
    log(f"instruction: {o.meta.get('instruction')} remaining={rb.remaining}")
    top_z, cabs = find_cabinets(o)
    log(f"cabinets top_z={top_z:.3f} {[ (np.round(c['center'],3).tolist(), np.round(c['box'],3).tolist()) for c in cabs]}")
    if len(cabs) < 2:
        raise RuntimeError("need two cabinets")
    cab1, cab2 = cabs[0], cabs[-1]
    c2 = np.array(cab2["center"])
    for li, label in enumerate(ORDER):
        remaining = ORDER[li:]
        done = False
        for attempt in range(3):
            if rb.ended:
                return
            cl, a = perceive_cab1(rb, cab1, top_z, remaining, dx=0.03 * attempt, dy=0.0)
            if label not in a:
                log(f"{label}: not found, attempt {attempt}")
                continue
            c = a[label]
            yw, clr = grasp_yaw(label, c, cl)
            log(f"{label}: target {np.round(c['xy'],3)} ztop {c['ztop']:.3f} yaw {np.degrees(yw):.0f} clearance {clr:.3f}")
            st, ok, gz = pick(rb, c["xy"], c["ztop"], top_z, yaw=yw, log=log)
            if not ok:
                log(f"{label}: grasp failed (gap), retry")
                continue
            slot = c2 + np.array(SLOTS[label])
            place(rb, slot, gz - top_z, top_z, yaw=yw, log=log)
            cl2, a2 = check_cab(rb, cab2, top_z, f"after_{label}")
            done = True
            break
        log(f"{label}: done={done} steps={rb.steps} remaining={rb.remaining}")
    log("all done")


def main(ctx):
    try:
        os.makedirs(OUT, exist_ok=True)
        run(ctx)
    except EpisodeEnded:
        log("episode ended (task complete or step limit)")
    except Exception as e:
        log("ERROR " + repr(e) + "\n" + traceback.format_exc())
