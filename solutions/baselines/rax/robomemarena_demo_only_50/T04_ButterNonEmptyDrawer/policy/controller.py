"""T04_ButterNonEmptyDrawer controller.

Strategy (derived offline from 32 expert demos):
  1. Localize the cabinet from the frame-0 agentview image (dark-pixel centroid -> linear fit).
  2. Pick the demo whose cabinet offset is nearest, and track its measured TCP trajectory,
     shifted by the cabinet offset, with feedforward (demo action) + P feedback.
  3. While each drawer is pulled open, count blue pixels in the drawer region to decide which
     drawer holds an object (default: top, as in every demo).
  4. If a lower drawer is chosen, re-target the reopen/place z accordingly.
  5. After the demo trajectory, lower a bit and release the butter if the episode is still on.
"""
import base64
import json
import math
import os
import time

from pngutil import decode_png

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = '/workspace/output'

POS_SCALE = 0.05
ROT_SCALE = 0.5
POS_RESP = 0.23          # fraction of commanded delta realized per step (fit from demos)
ROT_RESP = 0.22
KP_POS = 0.25            # fraction of error corrected per step
KP_ROT = 0.25
FB_POS_CAP = 0.7
FB_ROT_CAP = 0.5

# demo-time windows (indices into the demo trajectory)
T_TOP_LOOK = (92, 100, 108)
T_MID_LOOK = (218, 226, 234)
T_BOT_LOOK = (338, 346, 354)
T_REOPEN0 = 380          # bottom drawer released; reopen segment begins
T_REOPEN1 = 512          # top drawer released and lifting starts
Z_TOP_REOPEN = 0.675
Z_BOTTOM = 0.533
Z_DRAWER = {'top': 0.675, 'middle': 0.609, 'bottom': 0.533}

_LOG = None


def log(*parts):
    global _LOG
    msg = ' '.join(str(p) for p in parts)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if _LOG is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            _LOG = open(os.path.join(OUT_DIR, 'controller_log.txt'), 'a')
        _LOG.write('%.2f %s\n' % (time.time(), msg))
        _LOG.flush()
    except Exception:
        pass


# ---------------------------------------------------------------- rotation math
def rotvec_to_mat(r):
    th = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
    if th < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z = r[0] / th, r[1] / th, r[2] / th
    c, s = math.cos(th), math.sin(th)
    C = 1 - c
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]


def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_T(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def mat_to_rotvec(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    c = max(-1.0, min(1.0, (tr - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return [0.0, 0.0, 0.0]
    if th > math.pi - 1e-4:
        # near pi: axis from diagonal
        xx = math.sqrt(max(0.0, (R[0][0] + 1) / 2))
        yy = math.sqrt(max(0.0, (R[1][1] + 1) / 2))
        zz = math.sqrt(max(0.0, (R[2][2] + 1) / 2))
        if xx >= yy and xx >= zz:
            ax = [xx, (R[0][1] + R[1][0]) / (4 * xx), (R[0][2] + R[2][0]) / (4 * xx)]
        elif yy >= zz:
            ax = [(R[0][1] + R[1][0]) / (4 * yy), yy, (R[1][2] + R[2][1]) / (4 * yy)]
        else:
            ax = [(R[0][2] + R[2][0]) / (4 * zz), (R[1][2] + R[2][1]) / (4 * zz), zz]
        n = math.sqrt(sum(a * a for a in ax))
        return [a / n * th for a in ax]
    s = 2 * math.sin(th)
    return [(R[2][1] - R[1][2]) / s * th, (R[0][2] - R[2][0]) / s * th, (R[1][0] - R[0][1]) / s * th]


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


# ---------------------------------------------------------------- reply parsing
def reply_json(reply):
    out = {}
    if not isinstance(reply, dict):
        return out
    sc = reply.get('structuredContent')
    if isinstance(sc, dict):
        out.update(sc)
    for b in reply.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'text':
            try:
                j = json.loads(b.get('text', ''))
                if isinstance(j, dict):
                    for k, v in j.items():
                        out.setdefault(k, v)
            except Exception:
                pass
    return out


def _is_num_list(v, n=None):
    return (isinstance(v, (list, tuple)) and (n is None or len(v) == n) and len(v) > 0
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))


def _walk(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k).lower(),))
    elif isinstance(obj, (list, tuple)) and not _is_num_list(obj):
        for i, v in enumerate(obj[:50]):
            yield from _walk(v, path + (str(i),))
    yield path, obj


def parse_state(j):
    """Return (pos[3], rotvec[3], fingers[2]) or None."""
    best = None
    best_score = -1
    for path, v in _walk(j):
        if not _is_num_list(v):
            continue
        key = '/'.join(path)
        last = path[-1] if path else ''
        if len(v) == 8 and ('state' in key or 'proprio' in key):
            score = 10 + (5 if last in ('state', 'proprio', 'proprioception', 'robot_state') else 0)
            if 'layout' in key or 'action' in last:
                score -= 20
            if score > best_score:
                best, best_score = list(v), score
    if best is not None:
        return best[0:3], best[3:6], best[6:8]
    # dict style
    pos = rot = fing = None
    for path, v in _walk(j):
        if not _is_num_list(v):
            continue
        last = path[-1] if path else ''
        if len(v) == 3 and pos is None and ('pos' in last) and 'quat' not in last and 'joint' not in last:
            pos = list(v)
        elif len(v) == 3 and rot is None and 'pos' not in last and ('axis' in last or 'rotvec' in last or 'orient' in last or last.endswith('rot')):
            rot = list(v)
        elif len(v) == 2 and fing is None and ('finger' in last or 'gripper' in last):
            fing = list(v)
        elif len(v) == 6 and pos is None and ('tcp' in last or 'eef' in last or 'pose' in last):
            pos, rot = list(v[:3]), list(v[3:6])
    if pos is not None and rot is not None:
        return pos, rot, fing or [0.04, -0.04]
    return None


def episode_over(j):
    for path, v in _walk(j):
        last = path[-1] if path else ''
        if last in ('episode_ended', 'task_complete', 'terminated') and v is True:
            return True
    return False


def reply_images(reply):
    """List of decoded RGB images (w, h, ch, pix) from image content blocks (order kept)."""
    out = []
    if not isinstance(reply, dict):
        return out
    for b in reply.get('content', []) or []:
        if not isinstance(b, dict) or b.get('type') != 'image':
            continue
        try:
            data = base64.b64decode(b.get('data', ''))
            w, h, ch, pix = decode_png(data)
            out.append((w, h, ch, pix))
        except Exception:
            out.append(None)
    return out


def file_images(j):
    """Fallback: agentview image file paths mentioned in the JSON."""
    out = []
    for path, v in _walk(j):
        if isinstance(v, str) and v.lower().endswith('.png') and 'agentview' in v.lower() and 'depth' not in v.lower():
            for base in ('', '/workspace'):
                p = os.path.join(base, v) if base else v
                if os.path.isfile(p):
                    try:
                        with open(p, 'rb') as fh:
                            out.append(decode_png(fh.read()))
                        break
                    except Exception:
                        pass
    return out


# ---------------------------------------------------------------- perception
def load_ref():
    try:
        with open(os.path.join(HERE, 'ref_agentview0.png'), 'rb') as fh:
            return decode_png(fh.read())
    except Exception as e:
        log('ref load failed', e)
        return None


def img_diff(a, b):
    if a is None or b is None or a[0] != b[0] or a[1] != b[1] or a[2] < 3 or b[2] < 3:
        return 1e9
    w, h = a[0], a[1]
    tot = 0
    n = 0
    for v in range(0, h, 8):
        for u in range(0, w, 8):
            ka = (v * w + u) * a[2]
            kb = (v * w + u) * b[2]
            tot += abs(a[3][ka] - b[3][kb]) + abs(a[3][ka + 1] - b[3][kb + 1]) + abs(a[3][ka + 2] - b[3][kb + 2])
            n += 1
    return tot / max(1, n)


def cabinet_features(img):
    w, h, ch, pix = img
    su = sv = n = 0
    for v in range(100, min(200, h)):
        row = v * w
        for u in range(160, min(256, w)):
            k = (row + u) * ch
            if max(pix[k], pix[k + 1], pix[k + 2]) < 70:
                su += u
                sv += v
                n += 1
    if n < 500:
        return None
    return su / n, sv / n, n


def blue_count(img):
    w, h, ch, pix = img
    n = 0
    for v in range(60, min(200, h)):
        row = v * w
        for u in range(140, min(256, w)):
            k = (row + u) * ch
            r, g, b = pix[k], pix[k + 1], pix[k + 2]
            if b > r + 40 and b > g + 20 and b > 80:
                n += 1
    return n


def save_png_copy(reply, idx, name):
    try:
        blocks = [b for b in reply.get('content', []) if isinstance(b, dict) and b.get('type') == 'image']
        if 0 <= idx < len(blocks):
            with open(os.path.join(OUT_DIR, name), 'wb') as fh:
                fh.write(base64.b64decode(blocks[idx].get('data', '')))
    except Exception:
        pass


# ---------------------------------------------------------------- controller
class Runner:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.ended = False
        self.steps = 0
        self.agent_idx = None
        self.call_times = []
        with open(os.path.join(HERE, 'demos.json')) as fh:
            self.data = json.load(fh)

    # -- tool wrappers
    def observe(self):
        r = self.ctx.call('arena_observe')
        j = reply_json(r)
        s = parse_state(j)
        if s is not None:
            self.state = s
        if episode_over(j):
            self.ended = True
        return r, j

    def step(self, rows):
        rows = [[float(clip(x)) for x in row] for row in rows]
        t0 = time.time()
        r = self.ctx.call('arena_step', actions=rows)
        self.call_times.append(time.time() - t0)
        j = reply_json(r)
        s = parse_state(j)
        self.steps += len(rows)
        if s is not None:
            self.state = s
        else:
            self.state = None
            if not self.ended and not episode_over(j):
                try:
                    self.observe()
                except Exception as ex:
                    log('observe after step failed', ex)
        if episode_over(j):
            self.ended = True
            log('episode over after', self.steps, 'steps; reply keys', list(j.keys())[:20])
            try:
                log('final reply json', json.dumps(j)[:1500])
            except Exception:
                pass
        return r, j

    def agentview(self, reply, j, first=False):
        imgs = reply_images(reply)
        if first:
            ref = load_ref()
            best, bi = 1e9, None
            for i, im in enumerate(imgs):
                d = img_diff(im, ref)
                log('image block', i, None if im is None else im[:3], 'diff', round(d, 1))
                if d < best:
                    best, bi = d, i
            if bi is not None and best < 60:
                self.agent_idx = bi
                return imgs[bi]
            fi = file_images(j)
            if fi:
                d = img_diff(fi[0], ref)
                log('file image diff', d)
                if d < 60:
                    self.agent_idx = 'file'
                    return fi[0]
            return None
        if self.agent_idx == 'file':
            fi = file_images(j)
            return fi[0] if fi else None
        if isinstance(self.agent_idx, int) and self.agent_idx < len(imgs):
            im = imgs[self.agent_idx]
            if im is not None and im[2] >= 3:
                return im
        return None

    # -- main
    def run(self):
        t_start = time.time()
        r, j = self.observe()
        try:
            log('observe keys', list(j.keys())[:30])
            log('observe json head', json.dumps(j)[:2000])
        except Exception:
            pass
        try:
            st = self.ctx.call('arena_status')
            log('arena_status', json.dumps(reply_json(st))[:2000])
        except Exception as e:
            log('arena_status failed', e)
        log('state', self.state)

        # 1. cabinet localization
        demos = self.data['demos']
        W = self.data['W']
        c_est = None
        img0 = self.agentview(r, j, first=True)
        if img0 is not None:
            f = cabinet_features(img0)
            log('cabinet features', f)
            if f is not None:
                cx = W[0][0] * f[0] + W[1][0] * f[1] + W[2][0]
                cy = W[0][1] * f[0] + W[1][1] * f[1] + W[2][1]
                if 0.08 < cx < 0.20 and 0.39 < cy < 0.52:
                    c_est = (cx, cy)
        if c_est is None:
            fm = self.data['feat_mean']
            c_est = (W[0][0] * fm[0] + W[1][0] * fm[1] + W[2][0], W[0][1] * fm[0] + W[1][1] * fm[1] + W[2][1])
            log('cabinet localization FAILED; using mean', c_est)
        log('cabinet estimate', c_est)
        save_png_copy(r, self.agent_idx if isinstance(self.agent_idx, int) else -1, 'agentview_t0.png')

        best = min(demos, key=lambda d: (d['c'][0] - c_est[0]) ** 2 + (d['c'][1] - c_est[1]) ** 2)
        shift = (c_est[0] - best['c'][0], c_est[1] - best['c'][1])
        log('nearest demo', best['name'], best['c'], 'shift', shift)
        self.off = [0.0, 0.0, 0.0]
        tcp = best['tcp']
        act = best['action']
        N = len(act)

        # live/demo frame offset (should be ~0)
        off = [0.0, 0.0, 0.0]
        if self.state is not None:
            off = [self.state[0][i] - tcp[0][i] for i in range(3)]
            self.off = off
            log('start offset vs demo', off, 'rot', self.state[1], 'demo rot', tcp[0][3:6])
            if max(abs(o) for o in off) > 0.05:
                log('WARNING large start offset')
        else:
            log('WARNING no state parsed; open-loop replay')

        def shift_w(t):
            # cabinet-relative until the butter transit, absolute for the butter pick,
            # cabinet-relative again for the placement.
            if t <= 530:
                return 1.0
            if t <= 565:
                return 1.0 - (t - 530) / 35.0
            if t <= 700:
                return 0.0
            if t <= 740:
                return (t - 700) / 40.0
            return 1.0

        target_drawer = 'top'
        blue = {'top': 0, 'middle': 0, 'bottom': 0}
        looks = {}
        for t in T_TOP_LOOK:
            looks[t] = 'top'
        for t in T_MID_LOOK:
            looks[t] = 'middle'
        for t in T_BOT_LOOK:
            looks[t] = 'bottom'

        def dz_alt(t):
            if target_drawer == 'top':
                return 0.0
            zt = Z_DRAWER[target_drawer]
            if T_REOPEN0 <= t < T_REOPEN1:
                zd = tcp[t][2]
                # linear map of the demo's z (bottom -> top) onto (bottom -> target)
                frac = (zd - Z_BOTTOM) / (Z_TOP_REOPEN - Z_BOTTOM)
                znew = Z_BOTTOM + frac * (zt - Z_BOTTOM)
                return znew - zd
            if t >= 745:
                return -(Z_TOP_REOPEN - zt) * min(1.0, (t - 745) / 25.0)
            return 0.0

        def target(t):
            t = min(t, N - 1)
            w = shift_w(t)
            p = [tcp[t][0] + w * shift[0] + off[0], tcp[t][1] + w * shift[1] + off[1],
                 tcp[t][2] + off[2] + dz_alt(t)]
            return p, tcp[t][3:6]

        fb_pos_on = self.state is not None
        fb_rot_on = self.state is not None
        if self.state is not None:
            R0 = mat_mul(rotvec_to_mat(tcp[0][3:6]), mat_T(rotvec_to_mat(self.state[1])))
            a0 = math.sqrt(sum(x * x for x in mat_to_rotvec(R0)))
            log('start rotation mismatch (rad)', round(a0, 4))
            if a0 > 0.3:
                fb_rot_on = False
                log('WARNING rotation frame mismatch; rotation feedback disabled')
        start_pos = list(self.state[0]) if self.state is not None else None
        dilate_budget = 60
        t = 0
        chunk = 1
        while t < N and not self.ended:
            if self.state is not None:
                p_tgt, r_tgt = target(t)
                pos, rv, fing = self.state
                e = [p_tgt[i] - pos[i] for i in range(3)]
                Rerr = mat_mul(rotvec_to_mat(r_tgt), mat_T(rotvec_to_mat(rv)))
                er = mat_to_rotvec(Rerr)
                enorm = math.sqrt(sum(x * x for x in e))
                if t == 20 and start_pos is not None:
                    dl = [pos[i] - start_pos[i] for i in range(3)]
                    dd = [tcp[20][i] - tcp[0][i] for i in range(3)]
                    mis = math.sqrt(sum((dl[i] - dd[i]) ** 2 for i in range(3)))
                    nd = math.sqrt(sum(x * x for x in dd))
                    log('frame check at t=20: live disp', [round(x, 4) for x in dl], 'demo disp', [round(x, 4) for x in dd])
                    if mis > 0.5 * nd:
                        fb_pos_on = False
                        fb_rot_on = False
                        log('WARNING position frame mismatch; feedback disabled (open loop)')
                fb = [clip(KP_POS * e[i] / (POS_RESP * POS_SCALE), -FB_POS_CAP, FB_POS_CAP) for i in range(3)]
                fr = [clip(KP_ROT * er[i] / (ROT_RESP * ROT_SCALE), -FB_ROT_CAP, FB_ROT_CAP) for i in range(3)]
                if not fb_pos_on:
                    fb = [0.0, 0.0, 0.0]
                    enorm = 0.0
                if not fb_rot_on:
                    fr = [0.0, 0.0, 0.0]
                    er = [0.0, 0.0, 0.0]
                # time dilation in free space when far behind
                grip_closed_on_handle = act[t][6] > 0 and t < T_REOPEN1
                if enorm > 0.03 and not grip_closed_on_handle and dilate_budget > 0 and t > 5:
                    dilate_budget -= 1
                    fbig = [clip(e[i] / (POS_RESP * POS_SCALE) * 0.6) for i in range(3)]
                    frbig = [clip(er[i] / (ROT_RESP * ROT_SCALE) * 0.5) for i in range(3)]
                    row = fbig + frbig + [act[max(0, t - 1)][6]]
                    self.step([row])
                    if dilate_budget % 20 == 0:
                        log('dilating at t', t, 'err', round(enorm, 4))
                    continue
                rows = []
                n = chunk
                # stop chunk at look points
                for k in range(n):
                    tt = t + k
                    if tt >= N:
                        break
                    a = act[tt]
                    if k == 0:
                        row = [a[i] + fb[i] for i in range(3)] + [a[3 + i] + fr[i] for i in range(3)] + [a[6]]
                    else:
                        row = list(a)
                    rows.append(row)
                    if (tt + 1) in looks:
                        break
            else:
                rows = [list(act[t])]
            if t % 50 == 0 and self.state is not None:
                log('t', t, 'steps', self.steps, 'err', [round(x, 4) for x in e], 'rot err', round(math.sqrt(sum(x * x for x in er)), 3),
                    'fing', [round(x, 4) for x in fing], 'avg call', round(sum(self.call_times[-20:]) / max(1, len(self.call_times[-20:])), 3))
            self.step(rows)
            t += len(rows)
            if self.call_times and len(self.call_times) % 25 == 10:
                recent = self.call_times[-25:]
                avg = sum(recent) / len(recent)
                remaining = max(1, N - t + 80)
                budget_s = 3900.0 - (time.time() - t_start)
                for chunk in (1, 2, 3, 5, 8):
                    if remaining / chunk * avg * 1.3 < budget_s:
                        break
                log('avg call time', round(avg, 3), 'chunk', chunk, 'budget_s', round(budget_s))
            if t in looks and not self.ended:
                try:
                    ro, jo = self.observe()
                    im = self.agentview(ro, jo)
                    if im is not None:
                        bc = blue_count(im)
                        name = looks[t]
                        blue[name] = max(blue[name], bc)
                        log('look', name, 't', t, 'blue', bc)
                        if t in (T_TOP_LOOK[1], T_MID_LOOK[1], T_BOT_LOOK[1]):
                            save_png_copy(ro, self.agent_idx, 'agentview_%s_open.png' % name)
                    else:
                        log('look: no agentview image at t', t)
                except Exception as ex:
                    log('look failed', ex)
                if t == T_BOT_LOOK[-1]:
                    mx = max(blue.values())
                    cand = max(blue, key=lambda k: blue[k])
                    if mx >= 5 and cand != 'top' and blue[cand] >= 2 * blue['top'] + 3:
                        target_drawer = cand
                    log('drawer decision', target_drawer, blue)
            if time.time() - t_start > 4000:
                log('wall time guard hit')
                break

        log('demo trajectory finished at t', t, 'steps', self.steps, 'ended', self.ended)
        # 6. fallback finishing: lower a bit, release, retreat
        if not self.ended:
            self.finish_place(target_drawer)
        log('done; steps', self.steps, 'ended', self.ended, 'wall', round(time.time() - t_start, 1))

    def move_to(self, p_goal, grip, max_steps=40, tol=0.004):
        for _ in range(max_steps):
            if self.ended or self.state is None:
                return
            pos = self.state[0]
            e = [p_goal[i] - pos[i] for i in range(3)]
            if math.sqrt(sum(x * x for x in e)) < tol:
                return
            row = [clip(e[i] / (POS_RESP * POS_SCALE) * 0.5, -0.6, 0.6) for i in range(3)] + [0.0, 0.0, 0.0, grip]
            self.step([row])

    def finish_place(self, drawer):
        if self.state is None:
            self.step([[0, 0, -0.2, 0, 0, 0, 1]] * 10)
            self.step([[0, 0, 0, 0, 0, 0, -1]] * 15)
            return
        pos = list(self.state[0])
        zt = Z_DRAWER[drawer] + 0.115 + self.off[2]
        log('finish_place from', pos, 'to z', zt)
        self.move_to([pos[0], pos[1], zt], 1.0, max_steps=40)
        if self.ended:
            return
        self.step([[0, 0, 0, 0, 0, 0, -1]] * 15)
        if self.ended:
            return
        pos = list(self.state[0]) if self.state else pos
        self.move_to([pos[0], pos[1], pos[2] + 0.12], -1.0, max_steps=30)
        if not self.ended:
            self.step([[0, 0, 0, 0, 0, 0, -1]] * 10)


def main(ctx):
    log('controller start')
    try:
        Runner(ctx).run()
    except Exception as e:
        import traceback
        log('controller exception', repr(e), traceback.format_exc())
