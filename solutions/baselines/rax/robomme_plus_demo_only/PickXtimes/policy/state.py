"""Extract the robot TCP pose from an unknown-format observation."""
import re

import numpy as np

from fk import fk
from mcpio import walk, numlist, nested_num
from perception import FRONT_EXT, WRIST_IN_TCP_P, WRIST_IN_TCP_R

HOME_POS = np.array([-0.0605, 0.0, 0.5211])
HOME_Q = np.array([0.0, 0.0, 0.0, -1.5707964, 0.0, 1.5707964, 0.7853982])
Q_LO = np.array([-2.9, -1.77, -2.9, -3.08, -2.9, -0.02, -2.9])
Q_HI = np.array([2.9, 1.77, 2.9, -0.06, 2.9, 3.76, 2.9])

BAD = re.compile(r'action|target|vel|torque|force|command|delta|limit|layout|bound|scale|low|high|min|max|K$|intrinsic', re.I)


def rotx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_xyz_to_R(r, p, y):
    return rotz(y) @ roty(p) @ rotx(r)


def quat_wxyz_to_R(q):
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = float(np.linalg.norm(v))
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def rot3_to_R(v):
    """3 orientation numbers: axis-angle (documented) or xyz Euler; pick the one pointing down.

    The gripper always points (nearly) down in this task, so the hypothesis whose tool z-axis is
    closer to world -z wins; ties (yaw ~ 0, where both agree) go to axis-angle.
    """
    Ra = rotvec_to_R(v)
    Re = euler_xyz_to_R(*v[:3])
    da = float(Ra[2, 2] + 1.0)  # 0 when pointing straight down
    de = float(Re[2, 2] + 1.0)
    return Ra if da <= de + 1e-3 else Re


def yaw_of(R):
    """Yaw of a downward-pointing gripper: R = Rz(yaw) Rx(pi) (approximately)."""
    x = R[:, 0]
    return float(np.arctan2(x[1], x[0]))


def plausible_pos(p):
    return p is not None and len(p) >= 3 and -0.8 < p[0] < 0.6 and -0.7 < p[1] < 0.7 and -0.08 < p[2] < 0.95


def layout_segments(layout, n):
    """Return name->(start, end) for a state vector of length n given a layout description."""
    segs = {}
    try:
        if isinstance(layout, list) and layout and all(isinstance(s, str) for s in layout):
            if len(layout) == n:
                for i, s in enumerate(layout):
                    segs[s] = (i, i + 1)
                # group prefix names e.g. joint_0..joint_6
                groups = {}
                for i, s in enumerate(layout):
                    base = re.sub(r'[_\-\.\[]?\(?\d+\]?\)?$|[_\-\.](x|y|z|w|qx|qy|qz|qw|roll|pitch|yaw|rx|ry|rz)$', '', s, flags=re.I)
                    groups.setdefault(base, []).append(i)
                for g, idx in groups.items():
                    if len(idx) > 1 and idx == list(range(idx[0], idx[-1] + 1)):
                        segs[g] = (idx[0], idx[-1] + 1)
        elif isinstance(layout, list) and layout and all(isinstance(s, dict) for s in layout):
            pos = 0
            for s in layout:
                name = s.get('name') or s.get('key') or s.get('field') or str(len(segs))
                if 'start' in s and ('end' in s or 'stop' in s):
                    segs[name] = (int(s['start']), int(s.get('end', s.get('stop'))))
                elif 'slice' in s and isinstance(s['slice'], list):
                    segs[name] = (int(s['slice'][0]), int(s['slice'][1]))
                else:
                    size = s.get('size') or s.get('dim') or s.get('length') or s.get('shape') or 1
                    if isinstance(size, list):
                        size = int(np.prod(size))
                    segs[name] = (pos, pos + int(size))
                    pos += int(size)
        elif isinstance(layout, dict):
            pos = 0
            for name, v in layout.items():
                if isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) for x in v):
                    segs[name] = (v[0], v[1])
                elif isinstance(v, int):
                    segs[name] = (pos, pos + v)
                    pos += v
                elif isinstance(v, dict):
                    if 'start' in v:
                        segs[name] = (int(v['start']), int(v.get('end', v.get('stop', v['start'] + v.get('size', 1)))))
                    elif 'size' in v:
                        segs[name] = (pos, pos + int(v['size']))
                        pos += int(v['size'])
                elif isinstance(v, str):
                    m = re.match(r'\s*\[?(\d+)\s*[:\-,]\s*(\d+)', v)
                    if m:
                        segs[name] = (int(m.group(1)), int(m.group(2)))
    except Exception:
        pass
    return {k: v for k, v in segs.items() if 0 <= v[0] < v[1] <= n}


def named_vectors(meta, status_meta=None):
    """Collect name -> list of floats from the observation (and layouts)."""
    out = []
    layouts = []
    for src in (meta, status_meta or {}):
        for path, v in walk(src):
            if path and re.search(r'layout|names|fields|schema', path[-1], re.I) and isinstance(v, (list, dict)):
                layouts.append((path, v))
    for path, v in walk(meta):
        nl = numlist(v)
        if nl is None and isinstance(v, (int, float)) and not isinstance(v, bool):
            nl = [float(v)]
        if nl is None or not path:
            continue
        name = '/'.join(path)
        out.append((name, nl))
        # expand with layouts of matching length
        for lpath, lay in layouts:
            # prefer layouts whose key relates to this vector's key
            segs = layout_segments(lay, len(nl))
            if not segs:
                # layout might be dict of sub-layouts keyed by vector name
                if isinstance(lay, dict) and path[-1] in lay:
                    segs = layout_segments(lay[path[-1]], len(nl))
            for sname, (a, b) in segs.items():
                out.append((name + '#' + str(sname), nl[a:b]))
    return out


class PoseEstimator:
    def __init__(self, log=print):
        self.log = log
        self.mode = None
        self.quat_order = None
        self.offset = np.zeros(3)
        self.reported = False
        self.lock = None
        self.lock_tried = False
        self.blacklist = set()

    def kill_source(self, source):
        """A pose source that does not change while the robot is commanded to move is not live."""
        name = source.split(':', 1)[-1]
        self.blacklist.add(name)
        if self.lock is not None and self.lock[1] == name:
            self.lock = None
        self.reported = False
        self.log(f'[state] source {source} looks frozen -> blacklisted')

    def _joints(self, vecs):
        cands = []
        for name, v in vecs:
            if name in self.blacklist:
                continue
            if BAD.search(name.split('#')[-1]) and '#' in name:
                continue
            last = name.split('/')[-1]
            if BAD.search(last.split('#')[0]) and '#' not in name:
                continue
            if re.search(r'joint|qpos|q_pos|arm_q|^q$|/q$|angles', name, re.I) and not re.search(r'vel|qvel|dq|torque|target|action', name, re.I):
                if 7 <= len(v) <= 9:
                    q = np.array(v[:7])
                    if np.all(q > Q_LO - 0.2) and np.all(q < Q_HI + 0.2):
                        cands.append((name, q))
        return cands

    def _tcp(self, vecs):
        cands = []
        for name, v in vecs:
            if name in self.blacklist:
                continue
            if re.search(r'action|target|vel|delta|command|goal', name, re.I):
                continue
            if re.search(r'tcp|eef|ee_p|ee_pose|end_effector|ee$|/ee/|hand_pose|gripper_pose|ee_pos', name, re.I):
                if len(v) in (3, 6, 7, 8) and plausible_pos(v[:3]):
                    cands.append((name, np.array(v)))
        return cands

    def _fingers(self, vecs):
        cands = []
        for name, v in vecs:
            if re.search(r'action|target|command|vel', name, re.I):
                continue
            if re.search(r'finger|gripper|width', name, re.I) and 1 <= len(v) <= 2:
                cands.append((len(v) == 2, float(np.sum(v)) if len(v) == 2 else float(v[0])))
        if cands:
            cands.sort(key=lambda c: not c[0])
            return cands[0][1]
        for name, v in vecs:
            if re.search(r'joint|qpos', name, re.I) and len(v) == 9 and not re.search(r'vel|action|target', name, re.I):
                return float(v[7] + v[8])
        return None

    def _rot_from_tcp(self, v, name):
        if len(v) in (6, 8):
            return rot3_to_R(v[3:6])
        if len(v) == 7:
            q = v[3:7]
            if self.quat_order is None:
                if re.search(r'xyzw', name, re.I):
                    self.quat_order = 'xyzw'
                elif re.search(r'wxyz', name, re.I):
                    self.quat_order = 'wxyz'
                else:
                    # gripper pointing down: wxyz has w ~ 0, xyzw has last ~ 0 and first large near home
                    self.quat_order = 'wxyz' if abs(q[0]) < 0.35 else 'xyzw'
            if self.quat_order == 'xyzw':
                q = np.array([q[3], q[0], q[1], q[2]])
            return quat_wxyz_to_R(np.array(q))
        return None

    def _from_cameras(self, meta):
        """Wrist camera extrinsic -> TCP pose (convention calibrated on the fixed front camera)."""
        mats = {'front': [], 'wrist': []}
        for path, v in walk(meta):
            if not path:
                continue
            a = nested_num(v)
            if a is None:
                continue
            if a.size in (12, 16) and not re.search(r'K$|intrinsic', path[-1], re.I):
                p = '/'.join(path).lower()
                cam = 'front' if 'front' in p else ('wrist' if ('wrist' in p or 'hand' in p) else None)
                if cam:
                    M = np.eye(4)
                    M[:a.size // 4, :] = a.reshape(-1, 4)
                    mats[cam].append((p, M))
        if not mats['front'] or not mats['wrist']:
            return None
        E = np.eye(4); E[:3] = FRONT_EXT
        Ei = np.linalg.inv(E)
        gl = np.diag([1.0, -1.0, -1.0, 1.0])
        convs = {
            'w2c_cv': lambda M: M,
            'c2w_cv': lambda M: np.linalg.inv(M),
            'c2w_gl': lambda M: np.linalg.inv(M @ gl),
            'w2c_gl': lambda M: gl @ M,
        }
        for pf, Mf in mats['front']:
            for cname, conv in convs.items():
                try:
                    if np.abs(conv(Mf)[:3] - E[:3]).max() < 2e-3:
                        # same key pattern for wrist
                        suffix = pf.replace('front', '')
                        for pw, Mw in mats['wrist']:
                            if pw.replace('wrist', '').replace('hand', '') == suffix or len(mats['wrist']) == 1:
                                W = conv(Mw)  # world->cam cv
                                Rc = W[:3, :3].T
                                C = -Rc @ W[:3, 3]
                                Rt = Rc @ WRIST_IN_TCP_R.T
                                p = C - Rt @ WRIST_IN_TCP_P
                                return p, Rt
                except Exception:
                    continue
        return None

    def _signature_lock(self, vecs):
        """At the home pose, find joints/tcp by value (layout-free)."""
        for name, v in vecs:
            if re.search(r'home|init|default|reset|rest|target|goal|command|action|limit', name, re.I) or name in self.blacklist:
                continue
            a = np.array(v)
            for i in range(0, len(a) - 6):
                if np.abs(a[i:i + 7] - HOME_Q).max() < 0.03:
                    return ('joints', name, i)
        for name, v in vecs:
            if re.search(r'action|target|command|goal|home|init|default|reset|rest|limit', name, re.I) or name in self.blacklist:
                continue
            a = np.array(v)
            for i in range(0, len(a) - 2):
                for off in (np.zeros(3), np.array([0.615, 0.0, 0.0])):
                    if np.abs(a[i:i + 3] - (HOME_POS + off)).max() < 0.012:
                        rest = a[i + 3:i + 7]
                        ori = None
                        if len(rest) >= 4 and np.abs(np.abs(rest[:4]) - np.array([0, 1, 0, 0])).max() < 0.05:
                            ori = 'wxyz'
                        elif len(rest) >= 4 and np.abs(np.abs(rest[:4]) - np.array([1, 0, 0, 0])).max() < 0.05:
                            ori = 'xyzw'
                        elif len(rest) >= 3 and abs(abs(rest[0]) - np.pi) < 0.05 and np.abs(rest[1:3]).max() < 0.05:
                            ori = 'euler'
                        ori_name = None
                        if ori is None:
                            ori_name = self._find_ori_vec(vecs, name)
                        return ('tcp', name, i, -off, ori, ori_name)
        return None

    def _find_ori_vec(self, vecs, pos_name):
        best = None
        for n2, v2 in vecs:
            if n2 == pos_name or n2 in self.blacklist:
                continue
            if re.search(r'action|target|command|goal|home|init|default|reset|rest|limit|vel', n2, re.I):
                continue
            if re.search(r'rot|orient|axis|angle|quat|euler|rpy', n2, re.I) and len(v2) in (3, 4):
                a = np.array(v2)
                if len(a) == 3 and abs(np.linalg.norm(a) - np.pi) < 0.1:
                    best = n2
                    break
                if len(a) == 4 and abs(np.linalg.norm(a) - 1) < 0.02:
                    best = n2
                    break
        return best

    def _read_lock(self, vecs):
        L = self.lock
        d = dict(vecs)
        if L[1] not in d:
            return None
        a = np.array(d[L[1]])
        if L[0] == 'joints':
            if len(a) < L[2] + 7:
                return None
            T = fk(a[L[2]:L[2] + 7])
            return dict(pos=T[:3, 3].copy(), R=T[:3, :3].copy(), source='lock-fk:' + L[1])
        i, off, ori = L[2], L[3], L[4]
        if len(a) < i + 3:
            return None
        p = a[i:i + 3] + off
        R = None
        if ori is None and len(L) > 5 and L[5] and L[5] in d:
            try:
                o = np.array(d[L[5]], float)
                if len(o) == 3:
                    R = rot3_to_R(o)
                elif len(o) == 4:
                    if self.quat_order is None:
                        self.quat_order = 'wxyz' if abs(o[0]) < 0.35 else 'xyzw'
                    q = o if self.quat_order == 'wxyz' else np.array([o[3], o[0], o[1], o[2]])
                    R = quat_wxyz_to_R(q)
            except Exception:
                R = None
        try:
            if ori == 'wxyz':
                R = quat_wxyz_to_R(a[i + 3:i + 7])
            elif ori == 'xyzw':
                q = a[i + 3:i + 7]
                R = quat_wxyz_to_R(np.array([q[3], q[0], q[1], q[2]]))
            elif ori == 'euler':
                R = rot3_to_R(a[i + 3:i + 6])
        except Exception:
            R = None
        fing = None
        if ori == 'euler' and len(a) >= i + 8:
            f2 = a[i + 6:i + 8]
            if np.all(f2 > -0.005) and np.all(f2 < 0.06):
                fing = float(f2.sum())
        return dict(pos=p, R=R, source='lock-tcp:' + L[1], lock_fingers=fing)

    def estimate(self, meta, status_meta=None):
        """Return dict(pos, R, yaw, fingers, source) or None."""
        vecs = named_vectors(meta, status_meta)
        fingers = self._fingers(vecs)
        if self.lock is None and not self.lock_tried:
            self.lock_tried = True
            try:
                self.lock = self._signature_lock(vecs)
            except Exception:
                self.lock = None
            self.log(f'[state] signature lock: {self.lock}')
        if self.lock is not None:
            try:
                res = self._read_lock(vecs)
            except Exception:
                res = None
            if res is not None and plausible_pos(res['pos']):
                res['yaw'] = yaw_of(res['R']) if res.get('R') is not None else None
                res['fingers'] = fingers if fingers is not None else res.get('lock_fingers')
                if not self.reported:
                    self.reported = True
                    self.log(f"[state] source={res['source']} pos={np.round(res['pos'], 4)} yaw={res['yaw']} fingers={fingers}")
                return res
        res = None
        jc = self._joints(vecs)
        tc = self._tcp(vecs)
        if jc:
            name, q = jc[0]
            T = fk(q)
            if plausible_pos(T[:3, 3]):
                res = dict(pos=T[:3, 3].copy(), R=T[:3, :3].copy(), source='fk:' + name)
        if res is None and tc:
            name, v = tc[0]
            p = np.array(v[:3])
            if self.mode is None:
                # first reading: robot starts at the home pose in every demo; detect frame offset
                d = HOME_POS - p
                if np.linalg.norm(d) > 0.05 and abs(d[2]) < 0.05 and np.linalg.norm(d) < 1.0:
                    self.offset = d
                    self.log(f'[state] tcp frame offset applied {d}')
                self.mode = 'tcp'
            R = self._rot_from_tcp(v, name)
            res = dict(pos=p + self.offset, R=R, source='tcp:' + name)
        if res is None:
            try:
                cam = self._from_cameras(meta)
            except Exception:
                cam = None
            if cam is not None and plausible_pos(cam[0]) and 'wristcam' not in self.blacklist:
                res = dict(pos=cam[0], R=cam[1], source='wristcam')
        if res is None:
            return None
        res['yaw'] = yaw_of(res['R']) if res.get('R') is not None else None
        res['fingers'] = fingers
        if not self.reported:
            self.reported = True
            self.log(f"[state] source={res['source']} pos={np.round(res['pos'], 4)} yaw={res['yaw']} fingers={fingers}"
                     f" joints_cands={[n for n, _ in jc]} tcp_cands={[n for n, _ in tc]}")
        return res
