"""Public robot calibration, read once per episode.

ASPIRE solves kinematics in the robot's base frame with its own IK and planning
providers, so it needs the robot's mounting and its tool reference. Those are
public, task-independent facts about the embodiment -- the same kind of thing the
benchmarks already publish about their cameras -- and nothing here touches an
object pose, a success predicate, a subgoal or an oracle action.

RMBench is deliberately absent: that study uses the benchmark's own end-effector
planner, so no external IK needs its base frame.
"""

import numpy as np


def _pose_matrix(pose):
    """A SAPIEN/ManiSkill pose as a 4x4 matrix.

    Under GPU physics ManiSkill reports a pose as a batched tensor on the
    card -- one row per parallel environment -- rather than seven floats. An
    episode here always has exactly one environment, so the first row is the
    pose, but the tensor has to come back to host memory before NumPy will look
    at it. MIKASA-Robo's ShellGameTouch-VLA-v0 is always GPU-physics, so
    without this its calibration read raised and every episode of it was
    refused.
    """
    raw = getattr(pose, "raw_pose", pose)
    to_cpu = getattr(raw, "cpu", None)
    if callable(to_cpu):
        raw = to_cpu()
    raw = np.asarray(raw, dtype=np.float64).reshape(-1, 7)[0]
    position, quaternion = raw[:3], raw[3:7]
    return _transform(_quaternion_matrix(quaternion), position)


def _quaternion_matrix(q_wxyz):
    w, x, y, z = (float(v) for v in np.asarray(q_wxyz, dtype=np.float64).reshape(-1)[:4])
    norm = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _transform(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return matrix


def _maniskill(env, frame):
    """RoboMME and MIKASA: ManiSkill's Panda articulation."""
    inner = getattr(env, "env", env)
    robot = inner.unwrapped.agent.robot
    base = _pose_matrix(robot.pose)
    hand = next(
        (link for link in robot.get_links() if link.name == "panda_hand"), None
    )
    if hand is None:
        return {"robot_base_world": base.tolist()}
    hand_world = _pose_matrix(hand.pose)
    return {
        "robot_base_world": base.tolist(),
        "panda_hand_world": hand_world.tolist(),
        "native_tcp_to_hand": _tcp_to_hand(frame, hand_world, "euler_xyz").tolist(),
        "tcp_rotation": "euler_xyz",
    }


def _robosuite(env, frame):
    """RoboMemArena: LIBERO's robosuite scene under a MuJoCo simulation."""
    inner = env
    for attribute in ("env", "env"):
        inner = getattr(inner, attribute, inner)
    sim = getattr(inner, "sim", None)
    if sim is None:
        return {}
    def body(name):
        index = sim.model.body_name2id(name)
        return _transform(
            np.asarray(sim.data.body_xmat[index]).reshape(3, 3),
            np.asarray(sim.data.body_xpos[index]).reshape(3),
        )
    base = body("robot0_base")
    hand = body("robot0_right_hand")
    return {
        "robot_base_world": base.tolist(),
        "panda_hand_world": hand.tolist(),
        # robosuite reports the measured orientation as quat2axisangle(eef_quat),
        # a rotation vector -- not the roll/pitch/yaw that ManiSkill publishes.
        "native_tcp_to_hand": _tcp_to_hand(frame, hand, "rotvec").tolist(),
        "tcp_rotation": "rotvec",
    }


def _tcp_to_hand(frame, hand_world, rotation):
    """The fixed transform from the benchmark's reported TCP to the hand link."""
    from scipy.spatial.transform import Rotation

    tcp = np.asarray(frame["tcp"], dtype=np.float64).reshape(-1)
    if rotation == "euler_xyz":
        measured = Rotation.from_euler("xyz", tcp[3:6])
    elif rotation == "rotvec":
        measured = Rotation.from_rotvec(tcp[3:6])
    else:
        raise ValueError(f"Unknown TCP rotation convention {rotation!r}")
    native = _transform(measured.as_matrix(), tcp[:3])
    return np.linalg.inv(native) @ hand_world


READERS = {
    "robomme": _maniskill,
    "robomme_plus": _maniskill,
    "mikasa_robo": _maniskill,
    "mikasa_robo_v2": _maniskill,
    "robomemarena": _robosuite,
}


def read(benchmark, env, frame):
    """Public calibration for one episode, or ``{}`` when the study does not use it."""
    reader = READERS.get(benchmark)
    if reader is None:
        return {}
    try:
        return reader(env, frame)
    except Exception as exc:  # Calibration is optional; an episode still runs without it.
        return {"error": f"{type(exc).__name__}: {exc}"}
