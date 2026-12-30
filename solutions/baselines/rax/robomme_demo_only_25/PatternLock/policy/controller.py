"""PatternLock controller: read the conditioning video, infer the touched-button path, retrace it.

Perception: buttons turn red while the stick touches them; the onset order of redness at the fixed,
calibrated grid node pixels in the front camera gives the path. Motion: closed-loop Cartesian moves
between grid nodes at constant height, relative to the start pose (robot starts on the first node).
"""
import json, os, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import perception as P
import video as V

OUT = '/workspace/output'
POS_SCALE = 0.05          # metres per unit action
MAX_ACT = 0.2             # 1 cm per step
TOL = 0.003               # arrival tolerance (m)
DWELL = 3                 # zero rows at each node
SEG_STEP_LIMIT = 60       # per segment step cap
T0 = time.time()
_log_f = None


def log(msg):
    global _log_f
    line = f'[{time.time() - T0:7.1f}s] {msg}'
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _log_f is None:
            os.makedirs(OUT, exist_ok=True)
            _log_f = open(os.path.join(OUT, 'controller_log.txt'), 'a')
        _log_f.write(line + '\n'); _log_f.flush()
    except Exception:
        pass


def first_json(reply):
    """JSON metadata of a reply: first parseable text block, merged over structuredContent."""
    out = {}
    sc = reply.get('structuredContent') if isinstance(reply, dict) else None
    if isinstance(sc, dict):
        out['_structured'] = sc
    tj = _text_json(reply)
    if isinstance(tj, dict):
        tj = dict(tj)
        if '_structured' in out:
            tj.setdefault('_structured', out['_structured'])
        return tj
    if isinstance(tj, list):
        out['_list'] = tj
    return out


def _text_json(reply):
    for b in reply.get('content', []) if isinstance(reply, dict) else []:
        if b.get('type') == 'text':
            try:
                return json.loads(b.get('text', ''))
            except Exception:
                continue
    return None


def text_of(reply, n=1500):
    for b in reply.get('content', []) if isinstance(reply, dict) else []:
        if b.get('type') == 'text':
            return b.get('text', '')[:n]
    return ''


STATE_KEYS = ('state', 'proprio', 'proprioception', 'robot_state', 'proprioceptive_state', 'proprioceptive')
EEF_KEYS = ('eef_pos', 'ee_pos', 'tcp_pos', 'end_effector_position', 'eef_position', 'tcp_position',
            'ee_position', 'eef_xyz', 'end_effector_pos')
BAD_PARENTS = ('camera', 'calib', 'extrinsic', 'intrinsic', 'front', 'wrist', 'target', 'action', 'delta', 'object')


def _numlist(v):
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def extract_state(js):
    """Find end-effector xyz in a reply JSON. Returns (pos3 or None, raw candidate or None).
    Priority: 8-D state vector under a state-like key > explicit eef position key > 'position' under a state-like parent."""
    cands = []

    def visit(o, path, depth=0):
        if depth > 10:
            return
        if isinstance(o, dict):
            for k, v in o.items():
                kl = str(k).lower()
                p2 = path + [kl]
                bad = any(any(bp in q for bp in BAD_PARENTS) for q in p2)
                nl = _numlist(v)
                if nl is not None:
                    if bad:
                        continue
                    if any(s in kl for s in STATE_KEYS) and len(nl) in (7, 8, 9):
                        cands.append((0, nl[:3], nl))
                    elif len(nl) == 8 and any(any(st in q for st in STATE_KEYS) for q in path):
                        cands.append((0.5, nl[:3], nl))
                    elif kl in EEF_KEYS and len(nl) >= 3:
                        cands.append((1, nl[:3], nl))
                    elif kl in ('position', 'pos', 'xyz') and len(nl) == 3 and any(any(s in q for s in STATE_KEYS + ('eef', 'tcp', 'end_effector', 'ee')) for q in path):
                        cands.append((2, nl[:3], nl))
                elif isinstance(v, (dict, list)):
                    visit(v, p2, depth + 1)
        elif isinstance(o, list):
            for v in o[:50]:
                if isinstance(v, (dict, list)):
                    visit(v, path, depth + 1)
    try:
        visit(js, [])
    except Exception:
        return None, None
    if not cands:
        return None, None
    cands.sort(key=lambda c: c[0])
    pos = np.array(cands[0][1], float)
    if not np.all(np.isfinite(pos)) or np.max(np.abs(pos)) > 3.0:
        return None, None
    return pos, cands[0][2]


def episode_ended(js):
    if not isinstance(js, dict):
        return False
    for d in (js, js.get('_structured') if isinstance(js.get('_structured'), dict) else {}):
        for k in ('episode_ended', 'done', 'terminated', 'truncated'):
            if d.get(k) is True:
                return True
    if js.get('task_complete') is True:
        return True
    return False


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.pos = None
        self.state_ok = False
        self.ended = False
        self.steps = 0
        self.open_loop_pos = None   # integrated commanded position (fallback)
        self.last_front = None
        self.complete = False

    def observe(self):
        r = self.ctx.call('robomme_observe')
        js = first_json(r)
        pos, st = extract_state(js)
        if pos is not None:
            self.pos = pos
            self.state_ok = True
        fr = V.frames_from_reply(r, lambda m: None)
        if fr:
            self.last_front = fr[-1]
        return r, js

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        r = self.ctx.call('robomme_step', actions=rows)
        self.steps += len(rows)
        js = first_json(r)
        pos, st = extract_state(js)
        if pos is not None:
            self.pos = pos
            self.state_ok = True
        if self.open_loop_pos is not None:
            for row in rows:
                self.open_loop_pos = self.open_loop_pos + np.array(row[:3]) * POS_SCALE
        if episode_ended(js):
            self.ended = True
        if isinstance(js, dict) and js.get('task_complete') is True:
            self.complete = True
        try:
            fr = V.frames_from_reply(r, lambda m: None)
            if fr:
                self.last_front = fr[-1]
        except Exception:
            pass
        return js

    def current(self):
        if self.state_ok and self.pos is not None:
            return self.pos
        return self.open_loop_pos


def row(d=(0, 0, 0), grip=-1.0):
    return [d[0], d[1], d[2], 0.0, 0.0, 0.0, grip]


def move_to(robot, target, label):
    """Closed-loop move to target xyz (state frame) with a progress check; open-loop integration otherwise."""
    n0 = robot.steps
    stalls = 0
    while not robot.ended and robot.steps - n0 < SEG_STEP_LIMIT:
        cur = robot.current()
        err = target - cur
        dist = float(np.linalg.norm(err))
        if dist < TOL:
            break
        a = err / POS_SCALE
        nsteps = int(np.ceil(np.max(np.abs(a)) / MAX_ACT))
        closed = robot.state_ok
        chunk = max(1, min(nsteps, 4 if closed else 100))
        per = a / max(nsteps, 1)
        before = cur.copy()
        robot.step([row(per) for _ in range(chunk)])
        if closed and robot.state_ok:
            moved = robot.pos - before
            cmd = per * POS_SCALE * chunk
            cn = float(np.linalg.norm(cmd))
            if cn > 0.004 and float(np.dot(moved, cmd)) < 0.3 * cn * cn:
                stalls += 1
                log(f'{label}: little progress (moved {moved}, cmd {cmd}); stalls={stalls}')
                if stalls >= 3:
                    log('state does not track commands: switching to open loop')
                    robot.state_ok = False
                    robot.open_loop_pos = robot.open_loop_pos  # integrated commands so far
            else:
                stalls = 0
        if not closed and chunk >= nsteps:
            break
    cur = robot.current()
    log(f'{label}: err={np.linalg.norm(target - cur) * 1000:.1f} mm steps={robot.steps - n0} state_ok={robot.state_ok}')


def red_at(img, grid, key):
    try:
        s = img.shape[1] / 256.0
        uv = P.node_pixels(grid, s)[key]
        return P.window(P.red_mask(img), uv, max(2, int(3 * s)))
    except Exception:
        return -1.0


def nudge_until_red(robot, grid, key, target, prev):
    """Open-loop fallback: the button turns red within ~8 mm of the stick; creep along the segment until it does."""
    if robot.last_front is None:
        return
    d = target[:2] - prev[:2]
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return
    u = d / n
    for i in range(8):
        r = red_at(robot.last_front, grid, key)
        if r > 0.12:
            if i:
                log(f'   nudge: red after {i} nudges; re-anchoring estimate')
                robot.open_loop_pos[:2] = target[:2]
            return
        if robot.ended:
            return
        robot.step([row((u[0] * 0.1, u[1] * 0.1, 0.0)), row()])
    log('   nudge: target never turned red')


def get_video(ctx, obs_reply):
    """Conditioning-video front frames: from the observe reply first, else from the run's frame files."""
    frames = []
    try:
        frames = V.frames_from_reply(obs_reply, log)
    except Exception as e:
        log(f'reply frames failed: {e}')
    if len(frames) >= 3:
        return frames, 'observe-reply'
    for tool in ('robomme_status',):
        try:
            r = ctx.call(tool)
            log(f'{tool}: {text_of(r, 2500)}')
            fr = V.frames_from_reply(r, log)
            if len(fr) >= 3:
                return fr, tool
        except Exception as e:
            log(f'{tool} failed: {e}')
    for attempt in range(3):
        try:
            fr, src = V.frames_from_files(log)
            if len(fr) >= 3:
                return fr, src
        except Exception as e:
            log(f'file frames failed: {e}\n{traceback.format_exc()}')
        time.sleep(2.0)
    return frames, None


def main(ctx):
    log('PatternLock controller start')
    robot = Robot(ctx)
    try:
        obs_reply, js = robot.observe()
        log(f'observe text: {text_of(obs_reply, 2500)}')
        n_img = sum(1 for b in obs_reply.get('content', []) if b.get('type') == 'image')
        log(f'observe: {n_img} image blocks; state_ok={robot.state_ok} pos={robot.pos}')
    except Exception as e:
        log(f'observe failed: {e}\n{traceback.format_exc()}')
        obs_reply, js = {}, {}

    frames, src = get_video(ctx, obs_reply)
    log(f'video source={src} frames={len(frames)}')
    cur_front = robot.last_front
    if not frames:
        log('NO VIDEO FRAMES FOUND; cannot infer pattern')
        frames = [cur_front] if cur_front is not None else []
        if not frames:
            return
    # do not let the current (reset) observation create a spurious late onset: append only for grid detection
    try:
        gframes = frames + ([cur_front] if cur_front is not None else [])
        grid, gscores = P.detect_grid(gframes)
        name, path, info = P.infer_path(frames, name=grid)
        info['grid_scores'] = gscores
        log(f'perception: grid={grid} path={path} info={json.dumps(info)}')
    except Exception as e:
        log(f'perception failed: {e}\n{traceback.format_exc()}')
        return

    # start node from proprioception when it lies on the grid (same world frame as the demos)
    start = path[0] if path else None
    if robot.pos is not None:
        snode, sd = P.nearest_node(grid, robot.pos[:2], tol=0.025)
        log(f'proprio start node={snode} d={sd:.3f} video start={start}')
        if snode is not None and snode != start:
            if snode in path:
                path = path[path.index(snode):]
            else:
                path = [snode] + path
                path = P.fill_gaps(path, grid)
            start = snode
            log(f'path adjusted to start at proprio node: {path}')
    if not path or len(path) < 2:
        log(f'path too short: {path}')
        if not path:
            return
    try:
        np.save(os.path.join(OUT, 'path.npy'), np.array(path))
    except Exception:
        pass

    if robot.pos is None:
        sx, sy = P.node_xy(grid, path[0])
        robot.open_loop_pos = np.array([sx, sy, 0.07])
        log('no proprio state parsed: open-loop from assumed start node pose')
    base = robot.current().copy()
    robot.open_loop_pos = base.copy()
    sxy = np.array(P.node_xy(grid, path[0]))
    # hold the start briefly
    try:
        robot.step([row() for _ in range(2)])
    except Exception as e:
        log(f'initial step failed: {e}')
        return
    for k, key in enumerate(path[1:], 1):
        if robot.ended:
            break
        nxy = np.array(P.node_xy(grid, key))
        target = base.copy()
        target[:2] = base[:2] + (nxy - sxy)
        for attempt in range(3):
            try:
                prev = robot.current().copy()
                move_to(robot, target, f'node {k}/{len(path) - 1} {key} try{attempt}')
                if not robot.ended:
                    robot.step([row() for _ in range(DWELL)])
                if not robot.state_ok and not robot.ended:
                    nudge_until_red(robot, grid, key, target, prev)
                if robot.last_front is not None:
                    log(f'   red at target {key}: {red_at(robot.last_front, grid, key):.2f}')
                break
            except Exception as e:
                log(f'move failed at node {key}: {e}\n{traceback.format_exc()}')
                try:
                    robot.observe()
                    st = ctx.call('robomme_status')
                    log(f'status: {text_of(st, 1500)}')
                    if episode_ended(first_json(st)):
                        robot.ended = True
                except Exception:
                    pass
                if robot.ended:
                    break
    log(f'done: steps={robot.steps} ended={robot.ended} complete={robot.complete} wall={time.time() - T0:.1f}s')
    # hold still a few steps so the final touch registers
    if not robot.ended:
        try:
            robot.step([row() for _ in range(5)])
        except Exception:
            pass
    log('controller end')
