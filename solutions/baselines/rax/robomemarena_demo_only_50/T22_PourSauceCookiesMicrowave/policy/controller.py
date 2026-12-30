"""T22 PourSauceCookiesMicrowave controller.

Reproduces the scripted expert found in the 50 demonstrations: a fixed phase schedule of
P-controlled waypoints (plan.py) whose anchors come from depth perception (perception.py).
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import parse          # noqa: E402
import perception     # noqa: E402
import plan           # noqa: E402
from geom import clip, rot_error, ROTS, quat_from_rotvec, quat_mul, rotvec_from_quat  # noqa: E402

DEMO_START_POS = (-0.0585, 0.0, 0.6713)
DEMO_START_RV = (3.1403, 0.0008, -0.0892)


def step_limit_from(sj):
    for key in ('max_steps', 'step_limit', 'episode_step_limit', 'horizon', 'max_episode_steps',
                'native_step_limit', 'max_native_steps', 'step_budget', 'steps_limit'):
        v = parse.find_key(sj, [key])
        if isinstance(v, int) and not isinstance(v, bool) and v > 100:
            return v
    for _, k, v in parse.walk(sj):
        kl = str(k).lower()
        if isinstance(v, int) and not isinstance(v, bool) and 300 < v < 100000 and \
                'step' in kl and ('limit' in kl or 'max' in kl or 'remaining' in kl or 'budget' in kl):
            return v
    return None
WALL_LIMIT = 4500.0
WALL_MARGIN = 420.0
OUT_DIR = '/workspace/output'


class Log:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        self.trace = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, 't22_log.txt'), 'a')
            self.trace = open(os.path.join(OUT_DIR, 't22_trace.jsonl'), 'a')
        except Exception:
            pass

    def __call__(self, msg):
        line = '[%7.1fs] %s' % (time.time() - self.t0, msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(line + '\n'); self.f.flush()
            except Exception:
                pass

    def rec(self, d):
        if self.trace:
            try:
                self.trace.write(json.dumps(d) + '\n')
            except Exception:
                pass


class Robot:
    """Thin wrapper over the MCP robot tools with tolerant parsing."""

    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.path = None
        self.paths = {}
        self.offset = [0.0, 0.0, 0.0]
        self.pos = None
        self.rv = None
        self.fing = None
        self.sid = None
        self.ended = False
        self.success = False
        self.t = 0
        self.call_times = []
        self.prev_pos = None
        self.prev_rv = None
        self.last_u = [0.0] * 6
        self.step_errors = 0

    def _absorb(self, j, expect=None, src='obs'):
        known = self.paths.get(src)
        if expect is None and self.pos is not None:
            expect = [self.pos[i] + self.offset[i] for i in range(3)]
        s = parse.robot_state(j, prefer_path=known, expect_pos=expect, strict=known is not None)
        got = False
        if s is not None and known is None and self.pos is not None:
            d = math.sqrt(sum((s[0][i] - expect[i]) ** 2 for i in range(3)))
            if d > 0.08:
                self.log('reject %s state at %s (%.3f m from expected)' % (src, s[3], d))
                s = None
        if s is not None:
            pos, rv, fing, path = s
            if known is None:
                self.paths[src] = path
                if self.path is None:
                    self.path = path
                self.log('state path (%s): %s' % (src, path,))
            self.prev_pos, self.prev_rv = self.pos, self.rv
            self.pos = [pos[i] - self.offset[i] for i in range(3)]
            self.rv = list(rv)
            self.fing = fing
            got = True
        sid = parse.step_id(j)
        if sid is not None:
            self.sid = sid
        if parse.episode_over(j):
            self.ended = True
        if parse.task_complete(j):
            self.success = True
        return got

    def observe(self, expect=None):
        r = self.ctx.call('arena_observe')
        j = parse.text_json(r)
        ok = self._absorb(j, expect)
        return j, ok

    def step(self, rows):
        rows = [[float(clip(v, -1.0, 1.0)) for v in row] for row in rows]
        t0 = time.time()
        try:
            r = self.ctx.call('arena_step', actions=rows)
        except Exception as e:
            self.step_errors += 1
            self.log('arena_step error %r (count %d)' % (e, self.step_errors))
            if self.step_errors >= 5:
                raise
            time.sleep(min(5.0, 0.5 * self.step_errors))
            try:
                sj = parse.text_json(self.ctx.call('arena_status'))
                if parse.episode_over(sj):
                    self.ended = True
                    return None
            except Exception:
                pass
            self.observe()
            return None
        self.step_errors = 0
        self.call_times.append(time.time() - t0)
        j = parse.text_json(r)
        self.t += len(rows)
        self.last_u = rows[-1][:6]
        if not self._absorb(j, src='step'):
            if not self.ended:
                self.observe()
        return j

    def width(self):
        if not self.fing or len(self.fing) < 2:
            return None
        return abs(self.fing[0]) + abs(self.fing[1])


# simple per-step response model (fitted on the demos) used only for multi-row chunks
_PA, _PB, _PC = 0.82, 0.10, -0.054
_RA, _RB, _RC = 0.70, 0.094, -0.032


def predict_rows(phase, A, start_pos, rb, k):
    """Roll the expert law forward k steps on a crude response model."""
    pos = list(rb.pos); rv = list(rb.rv)
    v = [0.0] * 3; w = [0.0] * 3
    if rb.prev_pos is not None:
        v = [rb.pos[i] - rb.prev_pos[i] for i in range(3)]
    if rb.prev_rv is not None:
        w = rot_error(rb.rv, rb.prev_rv)
    u_prev = list(rb.last_u)
    rows = []
    for _ in range(k):
        a = plan.action_for(phase, A, pos, rv, start_pos)
        rows.append(a)
        nv = [_PA * v[i] + _PB * a[i] * 0.05 + _PC * u_prev[i] * 0.05 for i in range(3)]
        nw = [_RA * w[i] + _RB * a[3 + i] * 0.5 + _RC * u_prev[3 + i] * 0.5 for i in range(3)]
        pos = [pos[i] + nv[i] for i in range(3)]
        rv = rotvec_from_quat(quat_mul(quat_from_rotvec(nw), quat_from_rotvec(rv)))
        v, w, u_prev = nv, nw, a[:6]
    return rows


class Controller:
    def __init__(self, ctx):
        self.ctx = ctx
        self.log = Log()
        self.rb = Robot(ctx, self.log)
        self.scan = perception.Scanner(ctx, self.log)
        self.A = {}
        self.t_start = time.time()
        self.step_limit = None

    # ---------------- budget -----------------
    def remaining_wall(self):
        return WALL_LIMIT - WALL_MARGIN - (time.time() - self.t_start)

    def chunk_size(self, steps_left):
        ct = self.rb.call_times[-20:]
        if not ct:
            return 1
        per = sum(ct) / len(ct)
        rem = self.remaining_wall()
        if rem <= 0:
            return 10
        need = steps_left * per
        if need < 0.75 * rem:
            return 1
        k = int(math.ceil(need / (0.75 * rem)))
        return max(1, min(10, k))

    # ---------------- perception -------------
    def perceive_initial(self):
        A = {k: tuple(v) for k, v in perception.NOMINAL.items()}
        try:
            j, _ = self.rb.observe()
            sid = self.rb.sid
            if sid is None:
                self.log('no observation step id; using nominal anchors')
                self.A = A
                return
            self.scan.offset = list(self.rb.offset)
            ok = self.scan.check(sid)
            self.log('scan check ok=%s swap=%s' % (ok, self.scan.swap))
            if not ok:
                self.log('scan unreliable; using nominal anchors')
                self.A = A
                return
            sp = self.scan.object_points(sid, 'sauce')
            A['S'], okS = perception.sauce_anchor(sp, self.log)
            cp = self.scan.object_points(sid, 'cookie')
            cf = perception.cookie_feature(cp)
            if cf is not None:
                A['C'], _ = perception._bounded('C', (cf[0] + perception.OFF['C'][0], cf[1] + perception.OFF['C'][1]), self.log)
                A['K'], _ = perception._bounded('K', (cf[0] + perception.OFF['K'][0], cf[1] + perception.OFF['K'][1]), self.log)
                A['Kf'] = cf
            else:
                self.log('cookie not found; nominal C/K')
            mp = self.scan.object_points(sid, 'micro')
            A['H'], okH = perception.micro_anchor(mp, self.log)
            self.log('initial perception: n_s=%d n_c=%d n_m=%d calls=%d' % (len(sp), len(cp), len(mp), self.scan.calls))
        except Exception as e:
            self.log('perception error %r; using nominal where missing' % (e,))
        self.A = A
        self.log('anchors: %s' % ({k: [round(x, 4) for x in v] for k, v in A.items()},))

    def perceive_cookie_again(self):
        try:
            self.rb.observe()
            if self.rb.sid is None or not self.scan.ok:
                return
            cp = self.scan.object_points(self.rb.sid, 'cookie')
            cf = perception.cookie_feature(cp)
            if cf is None:
                self.log('cookie re-perception failed (n=%d); keeping K' % len(cp))
                return
            K, ok = perception._bounded('K', (cf[0] + perception.OFF['K'][0], cf[1] + perception.OFF['K'][1]), self.log)
            if ok:
                self.A['K'] = K
                self.A['Kf'] = cf
            self.log('cookie re-perceived n=%d K=%s' % (len(cp), [round(x, 4) for x in self.A['K']]))
        except Exception as e:
            self.log('cookie re-perception error %r' % (e,))

    # ---------------- motion ------------------
    def run_phase(self, phase, n=None):
        name, nn, kind, fn, rot, grip = phase
        n = nn if n is None else n
        start_pos = tuple(self.rb.pos)
        tp = plan.target_pos(phase, self.A, start_pos)
        self.log('phase %-9s t=%4d n=%3d target=%s rot=%s grip=%d pos=%s' % (
            name, self.rb.t, n, None if tp is None else [round(x, 4) for x in tp], rot, grip,
            [round(x, 4) for x in self.rb.pos]))
        done = 0
        while done < n and not self.rb.ended:
            if self.step_limit is not None and self.rb.t >= self.step_limit:
                self.log('step limit reached')
                self.rb.ended = True
                break
            if kind == 'zero':
                k = min(n - done, 50)
                rows = [plan.action_for(phase, self.A, self.rb.pos, self.rb.rv, start_pos)] * k
            else:
                k = min(n - done, self.chunk_size(plan.NOMINAL_LEN - self.rb.t))
                if k <= 1:
                    rows = [plan.action_for(phase, self.A, self.rb.pos, self.rb.rv, start_pos)]
                else:
                    rows = predict_rows(phase, self.A, start_pos, self.rb, k)
            if self.step_limit is not None:
                rows = rows[:max(1, self.step_limit - self.rb.t)]
            if self.rb.step(rows) is None:
                continue
            done += len(rows)
            self.log.rec({'t': self.rb.t, 'ph': name, 'a': [round(x, 4) for x in rows[-1]],
                          'pos': [round(x, 4) for x in self.rb.pos], 'rv': [round(x, 4) for x in self.rb.rv],
                          'f': self.rb.fing})
        return done

    def grasp_ok(self, label, lo=0.02):
        w = self.rb.width()
        self.log('%s gripper width=%s' % (label, None if w is None else round(w, 4)))
        return w is None or w > lo

    # ---------------- main --------------------
    def run(self):
        log = self.log
        try:
            st = self.ctx.call('arena_status')
            sj = parse.text_json(st)
            log('arena_status: %s' % json.dumps(sj)[:1500])
            self.step_limit = step_limit_from(sj)
        except Exception as e:
            log('arena_status failed %r' % (e,))
        log('step limit: %s' % self.step_limit)

        j, ok = self.rb.observe(expect=DEMO_START_POS)
        try:
            log('observe keys: %s' % (list(j.keys())[:40] if isinstance(j, dict) else type(j)))
            log('observe sample: %s' % json.dumps(j)[:2500])
        except Exception:
            pass
        if not ok:
            log('FATAL: no robot state parsed; running open-loop nominal replay')
            return self.open_loop()
        d = [self.rb.pos[i] - DEMO_START_POS[i] for i in range(3)]
        log('start pos %s rv %s fing %s (diff from demo %s)' % (self.rb.pos, self.rb.rv, self.rb.fing, [round(x, 4) for x in d]))
        if math.sqrt(sum(x * x for x in d)) > 0.02:
            self.rb.offset = d
            self.rb.pos = [self.rb.pos[i] - d[i] for i in range(3)]
            log('applying frame offset %s' % d)
        try:
            qd = quat_from_rotvec(DEMO_START_RV)
            ql = quat_from_rotvec(self.rb.rv)
            from geom import quat_inv
            C = quat_mul(quat_inv(qd), ql)
            ang = 2 * math.acos(min(1.0, abs(C[3])))
            log('start orientation differs from demo by %.3f rad' % ang)
            if ang > 0.3:
                plan.ROT_CORR = C
                log('applying body-frame rotation correction')
        except Exception as e:
            log('rotation check error %r' % (e,))
        self.perceive_initial()

        P = {p[0]: p for p in plan.PHASES}
        order = [p[0] for p in plan.PHASES]
        i = 0
        retries = {'sauce': 0, 'cookie': 0}
        while i < len(order) and not self.rb.ended:
            name = order[i]
            if name == 'k_above':
                self.perceive_cookie_again()
            if name == 'k_carry':
                kf = self.A.get('Kf')
                if kf is not None:
                    self.A['FX'] = self.A['H'][0] + (self.rb.pos[0] - kf[0]) + FX_CONST
                else:
                    self.A['FX'] = self.A['H'][0] + (self.rb.pos[0] - self.A['K'][0]) + FX_CONST - perception.OFF['K'][0]
                log('FX=%.4f' % self.A['FX'])
            self.run_phase(P[name])
            if name == 's_close' and not self.grasp_ok('sauce'):
                if retries['sauce'] < 1 and self.budget_ok(200):
                    retries['sauce'] += 1
                    log('sauce grasp missed; retrying')
                    self.retry_sauce(P)
                    self.grasp_ok('sauce retry')
                    i += 1
                    continue
            if name == 'k_close' and not self.grasp_ok('cookie'):
                if retries['cookie'] < 1 and self.budget_ok(260):
                    retries['cookie'] += 1
                    log('cookie grasp missed; retrying')
                    self.retry_cookie(P)
                    self.grasp_ok('cookie retry')
                    i += 1
                    continue
            i += 1
        if not self.rb.ended:
            log('insert finished without episode end; releasing')
            self.run_phase(('release', 20, 'zero', None, None, -1))
            if not self.rb.ended:
                self.run_phase(('backoff', 40, 'move', lambda A, s: (s[0], s[1] - 0.15, s[2] + 0.05), 'DOOR', -1))
        log('done: t=%d ended=%s success=%s scan_calls=%d wall=%.0fs' % (
            self.rb.t, self.rb.ended, self.rb.success, self.scan.calls, time.time() - self.t_start))
        try:
            ev = self.ctx.call('arena_status')
            log('final arena_status: %s' % json.dumps(parse.text_json(ev))[:800])
        except Exception:
            pass

    def budget_ok(self, extra):
        if self.step_limit is None:
            return False
        return self.step_limit - self.rb.t > (plan.NOMINAL_LEN - self.rb.t) + extra

    def retry_sauce(self, P):
        self.run_phase(('s_reopen', 15, 'zero', None, None, -1))
        self.run_phase(('s_up', 40, 'move', lambda A, s: (A['S'][0], A['S'][1] + 0.01, plan.Z_S_GRASP + 0.2), 'DOWN', -1))
        try:
            self.rb.observe()
            sp = self.scan.object_points(self.rb.sid, 'sauce')
            self.A['S'], _ = perception.sauce_anchor(sp, self.log)
        except Exception as e:
            self.log('sauce re-perception error %r' % (e,))
        self.run_phase(P['s_desc'])
        self.run_phase(P['s_close'])

    def retry_cookie(self, P):
        self.run_phase(('k_reopen', 15, 'zero', None, None, -1))
        self.run_phase(('k_up', 40, 'move', lambda A, s: (A['K'][0], A['K'][1], plan.Z_K_ABOVE), 'DOWN', -1))
        self.perceive_cookie_again()
        self.run_phase(P['k_desc'])
        self.run_phase(P['k_close'])

    def open_loop(self):
        """Fallback without state feedback: replay the median demonstration actions."""
        try:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'median_actions.json')
            rows = json.load(open(path))
        except Exception as e:
            self.log('no fallback actions %r' % (e,))
            return
        for i in range(0, len(rows), 50):
            if self.rb.ended:
                break
            self.rb.step(rows[i:i + 50])
        self.log('open-loop replay done t=%d ended=%s' % (self.rb.t, self.rb.ended))


FX_CONST = -0.0449


def main(ctx):
    c = Controller(ctx)
    try:
        c.run()
    except Exception as e:
        import traceback
        c.log('controller exception: %r\n%s' % (e, traceback.format_exc()))
        # keep going with the remaining plan is unsafe without state; stop cleanly
