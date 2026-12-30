"""VideoPlaceButton controller (v1, written blind: no live episode was available before rehearsal).

Pipeline (each phase logs; failures escalate to fallbacks, never crash):
  INIT     observe, parse instruction/state, save images
  VIDEO    find conditioning-video frames on disk (front camera), before any motion
  SCENE    front-camera height map (pixel_to_position grid) -> flat salient comps (targets),
           elevated comps (cube, button)
  DECIDE   video analysis: cube rest intervals on targets + button press time -> target order
  PROBE    touch the table at a free spot to calibrate fingertip z (and check xy frame)
  PICK     yaw-align, descend, close, lift, verify fingers
  PLACE    move over target, descend, open, lift, verify via perception; retry / next target
"""
import json, math, os, re, sys, time, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2

from mcpio import Robot, log, EpisodeEnded, strip_big, short
from geom import wrap90
import percept as P
import video as V
from arm import Arm

VERSION = "vpb-v1"
OUT = "/workspace/output"

CARRY_H = 0.15        # fingertip height above table while carrying
APPROACH_H = 0.07     # fingertip clearance above cube top before descending
PLACE_DROP = 0.012    # cube bottom height above target at release


def save_img(name, rgb):
    try:
        os.makedirs(OUT, exist_ok=True)
        cv2.imwrite(os.path.join(OUT, name), cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR))
    except Exception as e:
        log("save_img failed", e)


def save_json(name, obj):
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(obj, f, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x), indent=1)
    except Exception as e:
        log("save_json failed", e)


def parse_instruction(ins):
    s = (ins or "").lower()
    mode = "before"
    if re.search(r"\bafter\b", s) and not re.search(r"\bbefore\b", s):
        mode = "after"
    elif re.search(r"\bafter\b", s) and re.search(r"\bbefore\b", s):
        # whichever is closer to 'button'
        ib = s.find("button")
        ia, ibf = s.find("after"), s.find("before")
        mode = "after" if abs(ia - ib) < abs(ibf - ib) else "before"
    ordinal = 1
    for w, n in (("second", 2), ("third", 3), ("fourth", 4), ("2nd", 2), ("3rd", 3)):
        if re.search(r"\b%s\b" % w, s):
            ordinal = n
    press_first = bool(re.search(r"^\s*(first,?\s*)?press\b", s) or re.search(r"press the button (first|and then|then|,\s*then)", s))
    return mode, ordinal, press_first


def overlay(S, roles, name):
    try:
        im = S.rgb.copy()
        cols = {"cube": (255, 255, 0), "button": (0, 255, 255), "target": (255, 0, 255), "other": (128, 128, 128)}
        for c in S.ecomps + S.fcomps:
            role = roles.get(id(c), "other")
            cnts, _ = cv2.findContours(c["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cnts, -1, cols.get(role.split(":")[0], (128, 128, 128)), 1)
            cv2.putText(im, role[:9], (int(c["pc"][0]), int(c["pc"][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        im = cv2.resize(im, (im.shape[1] * 2, im.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        save_img(name, im)
    except Exception as e:
        log("overlay failed", e)


def moved_score(c, frames, cur):
    if not frames:
        return 0.0
    m = c["mask"]
    curf = cur.astype(np.float32)[m]
    cnt = 0
    for f in frames:
        d = float(np.mean(np.abs(f.astype(np.float32)[m] - curf)))
        if d > 25:
            cnt += 1
    return cnt / len(frames)


def similar(a, b):
    ra, rb = a["radius"], b["radius"]
    if abs(ra - rb) > 0.4 * max(ra, rb) + 0.01:
        return False
    d = a.get("lab_flat", a["lab"]) - b.get("lab_flat", b["lab"])
    return float(np.sqrt(0.25 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2)) < 22


COLOR_HUES = {"red": [0, 180], "orange": [15], "yellow": [30], "green": [60], "cyan": [90], "blue": [115],
              "purple": [140], "violet": [140], "magenta": [155], "pink": [165]}


def colour_word(ins):
    s = (ins or "").lower()
    m = re.search(r"\b(red|orange|yellow|green|cyan|blue|purple|violet|magenta|pink)\b\s+(cube|block|box)", s)
    return m.group(1) if m else None


def hue_match(c, word, rgb):
    try:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        px = hsv[c["mask"]]
        px = px[px[:, 1] > 60]
        if len(px) < 3:
            return 0.0
        h = float(np.median(px[:, 0]))
        d = min(min(abs(h - t), 180 - abs(h - t)) for t in COLOR_HUES[word])
        return 1.0 if d < 12 else (0.3 if d < 25 else 0.0)
    except Exception:
        return 0.0


def assign_roles(S, frames, cur, cword=None):
    """Return cube, button, targets (list), roles map."""
    roles = {}
    elev = [c for c in S.ecomps if c.get("ok") and c["radius"] < 0.09 and c["top_h"] < 0.13
            and (c["touch_robot"] == 0 or (c["radius"] < 0.06 and c["top_h"] < 0.08))]
    flat = [c for c in S.fcomps if c.get("ok") and c["flat_frac"] > 0.35 and 0.012 < c["radius"] < 0.16]
    for c in elev:
        c["moved"] = moved_score(c, frames, cur)
        c["cube_score"] = 2.0 * c["moved"] - abs(c["radius"] - 0.025) / 0.02 - abs(c["top_h"] - 0.04) / 0.03
        if cword:
            c["cube_score"] += 2.0 * hue_match(c, cword, S.rgb)
        log("  elev cand:", P.describe(c), "moved=%.2f score=%.2f" % (c["moved"], c["cube_score"]))
    for c in flat:
        log("  flat cand:", P.describe(c))
    cube = max(elev, key=lambda c: c["cube_score"]) if elev else None
    # targets: largest group of mutually similar flat comps
    groups = []
    for c in flat:
        placed = False
        for g in groups:
            if all(similar(c, x) for x in g):
                g.append(c); placed = True; break
        if not placed:
            groups.append([c])
    groups.sort(key=lambda g: -len(g))
    targets = groups[0] if groups and len(groups[0]) >= 2 else list(flat)
    # a target partly covered by the cube has shifted colour: re-admit flat comps containing the cube
    if cube is not None and groups and len(groups[0]) >= 2:
        rmean = float(np.mean([t["radius"] for t in targets]))
        for c in flat:
            if any(c is t for t in targets):
                continue
            if np.linalg.norm(c["xy"] - cube["xy"]) < max(0.035, 0.8 * c["radius"]) and abs(c["radius"] - rmean) < 0.4 * rmean + 0.01:
                log("  re-admitting flat comp under cube as target:", P.describe(c))
                targets = targets + [c]
    # remove a flat comp that is just the cube footprint (cube not on a target)
    if cube is not None:
        tt = []
        for t in targets:
            if np.linalg.norm(t["xy"] - cube["xy"]) < 0.03 and t["radius"] < cube["radius"] * 1.6 and len(targets) > 2:
                continue
            tt.append(t)
        targets = tt
    button = None
    others = [c for c in elev if c is not cube and c["moved"] < 0.6]
    if others:
        button = max(others, key=lambda c: c["area"])
    else:
        rest = [c for c in flat if all(c is not t for t in targets)]
        if rest:
            button = max(rest, key=lambda c: c["area"])
    if cube is not None:
        roles[id(cube)] = "cube"
    if button is not None:
        roles[id(button)] = "button"
    for i, t in enumerate(targets):
        roles[id(t)] = "target:%d" % i
    return cube, button, targets, roles


def cube_on_which(cube, targets):
    if cube is None:
        return -1
    best = (-1, 1e9)
    for i, t in enumerate(targets):
        d = float(np.linalg.norm(t["xy"] - cube["xy"]))
        if d < max(0.03, t["radius"]) and d < best[1]:
            best = (i, d)
    return best[0]


class Ctl:
    def __init__(self, ctx):
        self.robot = Robot(ctx)
        self.summary = {"version": VERSION}
        self.tip_off = None   # ee z minus table z when fingertips touch table
        self.zt = None

    # ---------------------------------------------------------------- phases
    def init(self):
        st = self.robot.status()
        log("plus_status:", short(strip_big(st), 3000))
        o = self.robot.observe()
        log("observe meta:", short(strip_big(o.meta), 4000))
        log("observe images:", short(o.images_info, 1500))
        log("step_id", o.step_id, "state", None if o.state is None else np.round(o.state, 4).tolist())
        ins = o.instruction or ""
        if not ins:
            from mcpio import find_first
            ins = find_first(st, ["instruction", "task_instruction"], str) or ""
        self.instruction = ins
        log("instruction:", ins)
        self.mode, self.ordinal, self.press_first = parse_instruction(ins)
        log("mode", self.mode, "ordinal", self.ordinal, "press_first", self.press_first)
        self.summary.update(instruction=ins, mode=self.mode, ordinal=self.ordinal, press_first=self.press_first)
        for cam, im in o.rgb.items():
            save_img("init_%s.png" % cam, im)
        if o.state is None:
            raise RuntimeError("no state parsed")
        self.metas = [st, o.meta]
        return o

    def perceive(self, stride=4, tag="scene"):
        o = self.robot.observe()
        S = P.perceive(self.robot, o, "front", stride=stride, prev_table=self.zt)
        if self.zt is None:
            self.zt = S.zt
        log("%s: table z=%.4f frac=%.2f cthr=%.1f ecomps=%d fcomps=%d" % (tag, S.zt, S.table_frac, S.cthr, len(S.ecomps), len(S.fcomps)))
        return o, S

    def z_for(self, fingertip_h):
        """ee-state z (world+off) that puts fingertips at the given height above the table."""
        return self.zt + (self.tip_off if self.tip_off is not None else 0.0) + fingertip_h

    def probe(self, S, arm):
        """Touch the table at a free spot; calibrate tip_off and check xy frame."""
        p = arm.pos()
        comps = [c for c in S.ecomps + S.fcomps if c.get("ok")]
        table_xy = np.array([q[:2] for q in S.samples.values() if abs(q[2] - S.zt) < 0.006])
        best = None
        for rad in (0.0, 0.06, 0.12, 0.18):
            for k in range(8 if rad > 0 else 1):
                a = k * math.pi / 4
                xy = p[:2] + rad * np.array([math.cos(a), math.sin(a)])
                if len(table_xy) and np.min(np.linalg.norm(table_xy - xy, axis=1)) > 0.02:
                    continue
                if any(np.linalg.norm(c["xy"] - xy) < c["radius"] + 0.07 for c in comps):
                    continue
                best = xy
                break
            if best is not None:
                break
        if best is None:
            log("probe: no free spot"); return False
        log("probe spot", np.round(best, 3))
        ok, why = arm.move([best[0], best[1], self.zt + 0.13], grip=-1, tol=0.01, max_iter=40, name="probe_above")
        log("probe above:", ok, why)
        contact, z = arm.descend_until_contact(z_stop=self.zt - 0.05, speed=0.2, max_steps=60, grip=-1)
        log("probe contact=%s z=%.4f table=%.4f" % (contact, z, self.zt))
        if contact:
            self.tip_off = z - self.zt
            if self.tip_off < -0.03 or self.tip_off > 0.16:
                log("tip_off out of range", self.tip_off, "-> ignore")
                self.tip_off = None
        # xy frame check using front camera height change around the gripper (fingertip zone)
        try:
            o2 = self.robot.observe()
            pix = [q for q, xyz in S.samples.items() if np.linalg.norm(xyz[:2] - best) < 0.12][:256]
            new = P.sample(self.robot, o2, "front", pix) if pix else {}
            moved = [new[q] for q in pix if q in new and new[q][2] - S.samples[q][2] > 0.008 and new[q][2] - S.zt < 0.05]
            log("probe: changed fingertip pts near spot:", len(moved))
            if len(moved) < 3 and contact:
                pix = sorted(S.samples.keys())[::2]
                new = P.sample(self.robot, o2, "front", pix)
                moved = [new[q] for q in pix if q in new and q in S.samples and new[q][2] - S.samples[q][2] > 0.008 and new[q][2] - S.zt < 0.08]
                log("probe: changed fingertip pts (full image):", len(moved))
            if len(moved) >= 2:
                gxy = np.median(np.array(moved)[:, :2], axis=0)
                dxy = gxy - arm.pos()[:2]
                log("probe: gripper xy from camera", np.round(gxy, 3), "state xy", np.round(arm.pos()[:2], 3), "diff", np.round(dxy, 3))
                self.summary["probe_dxy"] = dxy.tolist()
                if np.linalg.norm(dxy) > 0.12 and contact:
                    base = np.array([-0.615, 0.0])   # standard ManiSkill Panda base offset prior
                    if np.linalg.norm(dxy - base) < 0.10:
                        log("probe: offset close to robot-base prior; snapping", np.round(dxy, 3), "->", base)
                        dxy = base.copy()
                    arm.off[:2] += dxy
                    log("probe: FRAME OFFSET applied", np.round(arm.off, 3))
        except EpisodeEnded:
            raise
        except Exception as e:
            log("probe xy check failed", e)
        self.summary["tip_off"] = self.tip_off
        ok, why = arm.move([best[0], best[1], self.z_for(0.12)], grip=-1, tol=0.01, max_iter=30)
        log("probe lift:", ok, why)
        return contact

    def pick(self, arm, cube):
        cxy = cube["xy"]
        top = cube["top_h"]
        yaw = P.cube_yaw(cube)
        if yaw is not None:
            gy = arm.finger_yaw()
            dyaw = wrap90(yaw - gy)
            log("pick: cube yaw %.1f deg, finger yaw %.1f, dyaw %.1f" % (math.degrees(yaw), math.degrees(gy), math.degrees(dyaw)))
            if abs(dyaw) > math.radians(6) and arm.rot_ok:
                arm.set_yaw(dyaw)
        hf = float(np.clip(top - 0.03, 0.006, 0.02))
        z_above = self.z_for(top + APPROACH_H)
        ok, why = arm.move([cxy[0], cxy[1], max(z_above, self.z_for(0.08))], grip=-1, tol=0.006, max_iter=50, name="pre_grasp")
        log("pick: pre-grasp", ok, why, "pos", np.round(arm.pos(), 4))
        arm.hold(3, grip=-1)
        ok, why = arm.move([cxy[0], cxy[1], self.z_for(hf + 0.03)], grip=-1, tol=0.005, max_iter=30, vmax=0.4)
        ok, why = arm.move([cxy[0], cxy[1], self.z_for(hf)], grip=-1, tol=0.004, max_iter=30, vmax=0.2, stall_n=4)
        log("pick: descend", ok, why, "pos", np.round(arm.pos(), 4), "target z", round(self.z_for(hf), 4))
        arm.hold(10, grip=1)
        fs = arm.fingers()
        log("pick: fingers after close %.4f (open %.4f)" % (fs, arm.open_fs))
        ok, why = arm.move([cxy[0], cxy[1], self.z_for(CARRY_H)], grip=1, tol=0.01, max_iter=40, vmax=0.35)
        fs2 = arm.fingers()
        log("pick: lifted", ok, why, "fingers %.4f" % fs2)
        held = self.holding(arm)
        self.hf = hf
        return held

    def holding(self, arm):
        fs = arm.fingers()
        log("holding check: fingers %.4f open_fs %.4f" % (fs, arm.open_fs))
        if arm.open_fs > 0.02:
            return fs > 0.12 * arm.open_fs and fs < 0.97 * arm.open_fs
        return True

    def place(self, arm, txy):
        ok, why = arm.move([txy[0], txy[1], self.z_for(CARRY_H)], grip=1, tol=0.006, max_iter=80, vmax=0.4, name="carry")
        log("place: carry", ok, why, "pos", np.round(arm.pos(), 4))
        arm.hold(2, grip=1)
        hf = getattr(self, "hf", 0.01)
        ok, why = arm.move([txy[0], txy[1], self.z_for(hf + 0.05)], grip=1, tol=0.005, max_iter=30, vmax=0.4)
        ok, why = arm.move([txy[0], txy[1], self.z_for(hf + PLACE_DROP)], grip=1, tol=0.004, max_iter=30, vmax=0.2, stall_n=4)
        log("place: lowered", ok, why, "pos", np.round(arm.pos(), 4))
        arm.hold(8, grip=-1)
        ok, why = arm.move([txy[0], txy[1], self.z_for(CARRY_H)], grip=-1, tol=0.01, max_iter=30, vmax=0.4)
        log("place: retreat", ok, why)

    def press_button(self, arm, button):
        bxy = button["xy"]
        top = button["top_h"]
        arm.move([bxy[0], bxy[1], self.z_for(top + 0.06)], grip=1, tol=0.006, max_iter=50)
        arm.hold(5, grip=1)
        contact, z = arm.descend_until_contact(z_stop=self.z_for(max(0.0, top - 0.025)), speed=0.15, max_steps=40, grip=1)
        log("press: contact", contact, "z", round(z, 4))
        arm.hold(3, grip=1)
        arm.move([bxy[0], bxy[1], self.z_for(top + 0.08)], grip=1, tol=0.01, max_iter=30)
        arm.hold(3, grip=-1)

    def wait_complete(self, arm, n=10):
        for _ in range(n):
            if self.robot.complete or self.robot.ended:
                break
            arm.hold(2)
        return self.robot.complete

    def locate_cube_near(self, S, xy, rad=0.12):
        cands = [c for c in S.ecomps if c.get("ok") and c["top_h"] < 0.13 and c["radius"] < 0.09
                 and (c["touch_robot"] == 0 or (c["radius"] < 0.06 and c["top_h"] < 0.08))]
        cands = [c for c in cands if np.linalg.norm(c["xy"] - xy) < rad]
        if not cands:
            return None
        return min(cands, key=lambda c: np.linalg.norm(c["xy"] - xy))

    # ---------------------------------------------------------------- main
    def run(self, resume=False):
        if not resume:
            o = self.init()
            cur = o.rgb.get("front")
            self.cur0 = cur
            frames, src = [], "none"
            try:
                frames, src = V.discover(self.metas, cur)
            except Exception:
                log("video discover error", traceback.format_exc())
            self.frames, self.src = frames, src
        else:
            frames, src, cur = self.frames, self.src, self.cur0
            log("RESUME run")
        log("video frames:", len(frames), "from", src)
        self.summary["video_src"] = src
        self.summary["video_n"] = len(frames)
        if frames:
            n = len(frames)
            for i in sorted(set([0, n // 4, n // 2, 3 * n // 4, n - 1])):
                save_img("video_%03d.png" % i, frames[i])
        o, S = self.perceive(stride=4, tag="scene0")
        cword = colour_word(self.instruction)
        log("cube colour word:", cword)
        cube, button, targets, roles = assign_roles(S, frames, cur, cword)
        if len(targets) < 2:
            log("fewer than 2 targets; re-segmenting with a looser colour threshold")
            try:
                S2 = P.perceive(self.robot, o, "front", stride=4, prev_table=self.zt, cthr_scale=0.6, samples=S.samples)
                c2, b2, t2, r2 = assign_roles(S2, frames, cur, cword)
                if len(t2) > len(targets):
                    S, cube, button, targets, roles = S2, c2, b2, t2, r2
            except Exception:
                log("re-segment error", traceback.format_exc())
        overlay(S, roles, "scene0_roles.png")
        log("cube:", P.describe(cube) if cube else None)
        log("button:", P.describe(button) if button else None)
        for i, t in enumerate(targets):
            log("target %d:" % i, P.describe(t))
        self.summary["targets"] = [t["xy"].tolist() for t in targets]
        # decide
        order = list(range(len(targets)))
        why = "default"
        if frames and cube is not None and targets:
            try:
                res = V.analyze(frames, cur, cube, button, targets, P.lab_of, cube_on=cube_on_which(cube, targets))
                log("video: rests", res.get("rests"), "press", res.get("press"), "runs", res.get("press_runs"))
                log("video: assign", res.get("assign"))
                for k, row in enumerate(res.get("occ") or []):
                    log("video: occ[%d]" % k, row)
                log("video: btn_d", res.get("btn_d"))
                order, why = V.choose(res, self.mode, len(targets), self.ordinal)
                self.summary["video"] = {k: res.get(k) for k in ("rests", "press", "press_runs", "assign", "btn_d", "cube_tol", "cube_lab", "occ")}
            except Exception:
                log("video analyze error", traceback.format_exc())
        on = cube_on_which(cube, targets)
        if why in ("default",) and on >= 0 and len(order) > 1:
            order = [k for k in order if k != on] + [on]
        log("target order", order, "why:", why, "cube currently on", on)
        self.summary["order"] = order
        self.summary["why"] = why
        save_json("summary.json", self.summary)

        arm = Arm(self.robot)
        if getattr(self, "arm_off", None) is not None:
            arm.off = self.arm_off
            arm.home = self.arm_home
        self.arm_off, self.arm_home = arm.off, arm.home
        if self.tip_off is None and (self.robot.remaining is None or self.robot.remaining > 260):
            try:
                self.probe(S, arm)
            except EpisodeEnded:
                raise
            except Exception:
                log("probe error", traceback.format_exc())
        log("tip_off", self.tip_off, "steps used", self.robot.steps_used, "remaining", self.robot.remaining)

        if self.press_first and button is not None:
            try:
                self.press_button(arm, button)
            except EpisodeEnded:
                raise
            except Exception:
                log("press error", traceback.format_exc())

        if not targets:
            log("no targets found; nothing sensible to do")
            return
        tried = []
        attempts = 0
        held = False
        ti = 0
        while attempts < 6 and ti < len(order) and not self.robot.ended:
            attempts += 1
            if self.robot.remaining is not None and self.robot.remaining < 60:
                log("low steps; stop"); break
            # (re)locate cube
            if attempts > 1 or cube is None:
                try:
                    arm.move(arm.home + arm.off if arm.home[2] + arm.off[2] > self.z_for(0.1) else arm.pos() + np.array([0, 0, 0.1]), grip=arm.grip, tol=0.02, max_iter=30)
                    o, S2 = self.perceive(stride=4, tag="rescan%d" % attempts)
                    c2 = None
                    if cube is not None:
                        c2 = self.locate_cube_near(S2, cube["xy"], rad=0.25)
                    if c2 is None:
                        cand = [c for c in S2.ecomps if c.get("ok") and c["top_h"] < 0.13 and c["radius"] < 0.09 and (c["touch_robot"] == 0 or c["radius"] < 0.06)]
                        if cand:
                            c2 = min(cand, key=lambda c: abs(c["radius"] - 0.025) + abs(c["top_h"] - 0.04))
                    if c2 is not None:
                        cube = c2
                        log("relocated cube:", P.describe(cube))
                    overlay(S2, {id(cube): "cube"} if cube is not None else {}, "rescan%d.png" % attempts)
                except EpisodeEnded:
                    raise
                except Exception:
                    log("rescan error", traceback.format_exc())
            if cube is None:
                if self.holding(arm):
                    held = True
                else:
                    log("no cube found"); break
            k = order[ti]
            t = targets[k]
            log("ATTEMPT %d -> target %d xy=%s" % (attempts, k, np.round(t["xy"], 3)))
            if not held:
                try:
                    held = self.pick(arm, cube)
                except EpisodeEnded:
                    raise
                except Exception:
                    log("pick error", traceback.format_exc()); held = False
                log("held:", held)
                if not held:
                    arm.hold(3, grip=-1)
                    continue
            try:
                self.place(arm, t["xy"])
            except EpisodeEnded:
                raise
            except Exception:
                log("place error", traceback.format_exc())
            held = False
            done = self.wait_complete(arm, 6)
            log("after place: complete=%s has_field=%s ended=%s" % (done, self.robot.has_complete_field, self.robot.ended))
            if done or self.robot.ended:
                break
            # verify placement by perception (move arm out of the way first)
            try:
                arm.move(arm.home + arm.off if arm.home[2] + arm.off[2] > self.z_for(0.1) else arm.pos(), grip=-1, tol=0.02, max_iter=30)
                o, S3 = self.perceive(stride=4, tag="verify%d" % attempts)
                c3 = self.locate_cube_near(S3, t["xy"], rad=0.10)
                if c3 is not None:
                    dist = float(np.linalg.norm(c3["xy"] - t["xy"]))
                    log("verify: cube at %s dist to target %.3f (target r %.3f)" % (np.round(c3["xy"], 3), dist, t["radius"]))
                    cube = c3
                    if dist < max(0.02, 0.5 * t["radius"]):
                        if self.robot.has_complete_field and not self.robot.complete:
                            # placed well but not complete -> maybe wrong target: try next candidate
                            if self.wait_complete(arm, 5):
                                break
                            ti += 1
                            log("placed on target %d but no task_complete; next candidate" % k)
                        else:
                            break
                    # else: retry same target (re-pick)
                else:
                    log("verify: cube not found near target")
                    cube = None
                overlay(S3, {id(c3): "cube"} if c3 is not None else {}, "verify%d.png" % attempts)
            except EpisodeEnded:
                raise
            except Exception:
                log("verify error", traceback.format_exc())
                break
        # final: hold still
        try:
            if not self.robot.ended:
                arm.hold(4, grip=-1)
        except EpisodeEnded:
            pass
        log("END complete=%s ended=%s steps=%d calls=%d" % (self.robot.complete, self.robot.ended, self.robot.steps_used, self.robot.calls))
        self.summary.update(complete=self.robot.complete, steps=self.robot.steps_used)
        save_json("summary.json", self.summary)


def main(ctx):
    log("controller", VERSION, "start")
    c = Ctl(ctx)
    try:
        c.run()
    except EpisodeEnded:
        log("episode ended")
    except Exception:
        log("FATAL", traceback.format_exc())
        if hasattr(c, "frames") and not c.robot.ended and not c.robot.complete:
            try:
                c.run(resume=True)
            except EpisodeEnded:
                log("episode ended")
            except Exception:
                log("FATAL (resume)", traceback.format_exc())
    try:
        save_json("summary.json", c.summary)
    except Exception:
        pass
    log("main return")
