"""T17: open middle drawer, put butter then chocolate into it."""
import json, os, time, traceback
import numpy as np
from robot import Robot, log, LOG, rot_err
import perception as pc

TOP = np.array([np.pi, 0.0, 0.0])          # gripper pointing down, fingers close along world y
SIDE = np.array([-np.pi / 2, 0.0, 0.0])    # gripper horizontal, approaching +y (handle grasp)
OPEN, CLOSE = -1.0, 1.0
PULL = 0.24
TRAVEL_Z = 0.92
OVER_Z = 0.85
PARK = np.array([-0.05, -0.05, 0.85])      # out of the agentview line of sight to objects? (re-perception)
BUTTER_DROP = np.array([-0.003, -0.096, 0.12])
CHOC_DROP = np.array([-0.043, -0.041, 0.13])
STEP_LIMIT_MARGIN = 40


class Task:
    def __init__(self, ctx):
        self.R = Robot(ctx)
        self.scene = {}
        self.events = []
        self.t0 = time.time()

    def ev(self, name, **kw):
        d = dict(name=name, step=self.R.steps, t=round(time.time() - self.t0, 1),
                 pos=np.round(self.R.pos, 4).tolist(), fingers=round(float(self.R.fingers), 4), **kw)
        self.events.append(d)
        log('EVENT', json.dumps(d))

    def done(self):
        R = self.R
        return R.ended or R.task_complete or (R.remaining is not None and R.remaining < STEP_LIMIT_MARGIN)

    def points(self):
        o = self.R.observe()
        return o.world_points('agentview')

    def perceive(self):
        P = self.points()
        cab = pc.cabinet(P)
        if cab is None:
            log('cabinet not found -> demo-mean handle fallback')
            self.scene['handle'] = np.array([0.137, 0.452, 0.6067])
        else:
            self.scene['handle'] = cab['handle']
        self.scene['butter'] = pc.butter(P)
        self.scene['choc'] = pc.chocolate(P)

    # ---------------- drawer ----------------
    def grasp_and_pull(self, h, pull):
        R = self.R
        R.move_to(h + [0, -0.07, 0], SIDE, grip=OPEN, tol=0.006, rtol=0.05, max_steps=150, tag='pre-handle')
        R.move_to(h, SIDE, grip=OPEN, tol=0.003, rtol=0.03, kp=0.8, vmax=0.5, max_steps=100, tag='handle')
        R.hold(14, CLOSE)
        self.ev('handle_grasp')
        R.move_to(h + [0, -pull, 0], SIDE, grip=CLOSE, tol=0.004, vmax=0.6, max_steps=160, tag='pull')
        self.ev('pulled')
        R.hold(12, OPEN)
        R.move_to(R.pos + [0, -0.10, 0], SIDE, grip=OPEN, tol=0.01, max_steps=60, tag='backoff')
        R.move_to(R.pos + [0, 0, 0.16], SIDE, grip=OPEN, tol=0.015, max_steps=60, tag='lift')

    def open_drawer(self):
        h = self.scene['handle']
        self.grasp_and_pull(h, PULL)
        op, n = pc.drawer_opening(self.points(), h)
        self.ev('drawer_check', opening=op, n=n)
        if op is not None and op < 0.10 and not self.done():
            # retry once: drawer barely moved -> re-grasp at the estimated current handle position
            log('drawer not open enough; retrying')
            est = h + [0, -max(0.0, op) * 1.5, 0]
            self.R.move_to(est + [0, -0.12, 0.05], SIDE, grip=OPEN, tol=0.01, rtol=0.05, max_steps=120, tag='retry-pre')
            self.grasp_and_pull(est, PULL - max(0.0, op) * 1.5)
            op, n = pc.drawer_opening(self.points(), h)
            self.ev('drawer_check2', opening=op, n=n)

    # ---------------- pick & place ----------------
    def pick(self, g, name):
        R = self.R
        R.move_to([g[0], g[1], 0.70], TOP, grip=OPEN, tol=0.012, rtol=0.05, max_steps=200, tag=name + '-above')
        R.move_to([g[0], g[1], g[2] + 0.06], TOP, grip=OPEN, tol=0.004, rtol=0.03, max_steps=100, tag=name + '-pre')
        R.move_to(g, TOP, grip=OPEN, tol=0.003, rtol=0.03, kp=0.8, vmax=0.6, max_steps=80, tag=name + '-grasp')
        R.hold(14, CLOSE)
        self.ev(name + '_closed')
        R.move_to([g[0], g[1], g[2] + 0.12], TOP, grip=CLOSE, tol=0.01, rtol=0.05, vmax=0.6, max_steps=60, tag=name + '-lift')
        ok = R.fingers > 0.012
        self.ev(name + '_lift_check', ok=bool(ok))
        return ok

    def place(self, p, name):
        R = self.R
        R.move_to([R.pos[0], R.pos[1], TRAVEL_Z], TOP, grip=CLOSE, tol=0.015, rtol=0.05, max_steps=100, tag=name + '-up')
        R.move_to([p[0], p[1], OVER_Z], TOP, grip=CLOSE, tol=0.015, rtol=0.06, max_steps=120, tag=name + '-over')
        R.move_to(p, TOP, grip=CLOSE, tol=0.010, rtol=0.08, vmax=0.6, max_steps=70, tag=name + '-down')
        R.hold(12, OPEN)
        self.ev(name + '_released')

    def transfer(self, key, drop, name, tries=3):
        h = self.scene['handle']
        g = self.scene[key]
        for i in range(tries):
            if self.done():
                return False
            if self.pick(g, name):
                self.place(h + drop, name)
                return True
            # missed: open, move away, re-perceive near nominal
            log(f'{name}: grasp failed (try {i}); re-perceiving')
            self.R.hold(8, OPEN)
            self.R.move_to([g[0], g[1], 0.75], TOP, grip=OPEN, tol=0.02, max_steps=60, tag='miss-up')
            self.R.move_to(PARK, TOP, grip=OPEN, tol=0.03, max_steps=100, tag='park')
            P = self.points()
            g2 = pc.butter(P) if key == 'butter' else pc.chocolate(P)
            g = g2
        return False

    def run(self, phases=('perceive', 'drawer', 'butter', 'choc')):
        if 'perceive' in phases:
            self.perceive()
            self.ev('perceived', scene={k: np.round(v, 4).tolist() for k, v in self.scene.items()})
        h = self.scene['handle']
        if 'drawer' in phases and not self.done():
            self.open_drawer()
        if 'butter' in phases and not self.done():
            self.transfer('butter', BUTTER_DROP, 'butter')
            self.R.move_to(self.R.pos + [0, 0, 0.12], TOP, grip=OPEN, tol=0.025, rtol=0.1, max_steps=30, tag='butter-retreat')
        if 'choc' in phases and not self.done():
            self.transfer('choc', CHOC_DROP, 'choc')
            if not self.done():
                self.R.hold(20, OPEN)
        self.ev('end', complete=self.R.task_complete, remaining=self.R.remaining)


def main(ctx):
    T = Task(ctx)
    try:
        T.run()
    except Exception as e:
        log('ERROR', repr(e), traceback.format_exc())
    finally:
        try:
            os.makedirs('/workspace/output', exist_ok=True)
            with open('/workspace/output/controller_log.json', 'w') as f:
                json.dump(dict(events=T.events, scene={k: np.asarray(v).tolist() for k, v in T.scene.items()},
                               log=LOG[-400:], wall=time.time() - T.t0, steps=T.R.steps), f)
        except Exception:
            pass
