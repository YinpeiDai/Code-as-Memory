"""Instruction parsing into an ordered plan of ('press', colour|None) / ('pick', colour|None)."""
import re
from percept import COLOR_NAMES, SYN

PRESS_W = ["press", "push", "hit", "touch", "click", "tap", "activate", "trigger"]
PICK_W = ["pick", "lift", "grab", "raise", "take", "container", "bin", "cup", "box", "unmask", "reveal", "hid", "cover",
          "find", "uncover", "grasp", "hold"]
OBJ_W = ["cube", "block", "object", "box", "ball"]


def colors_in(text):
    out = []
    for m in re.finditer(r"[a-z]+", text):
        w = m.group(0)
        w2 = SYN.get(w, w)
        if w2 in COLOR_NAMES:
            out.append((m.start(), w2))
    return out


def parse_instruction(text):
    if not text:
        return [("press", None), ("pick", None)]
    t = text.lower()
    clauses = [c for c in re.split(r"\bthen\b|;|\bfinally\b|\bafter that\b|\bafterwards\b|\bnext\b|\.|,|\band\b(?= (?:then )?(?:press|push|pick|lift|grab|take|hit|touch))", t) if c and c.strip()]
    plan = []
    for cl in clauses:
        has_btn = "button" in cl and any(w in cl for w in PRESS_W)
        cols = colors_in(cl)
        btn_col = None
        if "button" in cl:
            bi = cl.find("button")
            pre = [c for p, c in cols if p < bi and bi - p < 12]
            if pre:
                btn_col = pre[-1]
        cube_cols = []
        if cols:
            for p, c in cols:
                if c == btn_col and "button" in cl[p:p + 20]:
                    continue
                cube_cols.append(c)
        is_pick = any(w in cl for w in PICK_W) and not (has_btn and not cube_cols)
        if has_btn:
            n = 2 if ("twice" in cl or "two times" in cl or "2 times" in cl) else 1
            pos_b = cl.find("button")
            for _ in range(n):
                plan.append((pos_b, ("press", btn_col)))
        if is_pick and cube_cols:
            # position-ordered picks for each cube colour
            for p, c in cols:
                if c in cube_cols:
                    plan.append((p + 0.5 if not has_btn or p > cl.find("button") else p - 1000, ("pick", c)))
        elif is_pick and not has_btn and any(w in cl for w in ["pick", "lift", "grab", "take", "grasp", "raise"]):
            plan.append((0, ("pick", None)))
        # keep clause order; inside a clause order by text position
    # flatten preserving clause order: entries were appended clause by clause; sort within clause groups only
    out = [a for _, a in plan]
    # dedupe consecutive duplicates of picks
    ded = []
    for a in out:
        if ded and a == ded[-1] and a[0] == "pick":
            continue
        ded.append(a)
    out = ded
    if "button" in t and not any(a[0] == "press" for a in out):
        out.insert(0, ("press", None))
    if not any(a[0] == "pick" for a in out):
        cols = [c for _, c in colors_in(t)]
        out.append(("pick", cols[-1] if cols else None))
    return out


if __name__ == "__main__":
    for s in ["Press the button, then pick up the container that hides the red cube.",
              "First press the button, then pick up the bin hiding the green cube, finally pick up the bin hiding the blue cube",
              "Pick up the container covering the yellow cube after pressing the button",
              "press the red button and pick up the cup under which the blue block is hidden",
              "Press the button twice then lift the container with the purple cube",
              "pick up the container hiding the red cube", None, "do the task"]:
        print(s, "->", parse_instruction(s))
