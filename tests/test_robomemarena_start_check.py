"""RoboMemArena's host-side start check flags objects that fall or roll before the policy acts."""

import numpy as np

from cam.interface.robomemarena.adapter import object_positions, start_check


class Model:
    njnt = 3
    jnt_type = [0, 0, 3]  # two free joints (objects), one hinge (robot)
    jnt_bodyid = [1, 2, 3]
    jnt_qposadr = [0, 7, 14]
    jnt_dofadr = [0, 6, 12]

    def body_id2name(self, body):
        return {1: "cup", 2: "box", 3: "arm"}[body]


class Data:
    def __init__(self):
        self.qpos = np.zeros(15)
        self.qvel = np.zeros(13)


class Sim:
    def __init__(self):
        self.model, self.data = Model(), Data()


def test_normal_drop_onto_support_is_stable_and_a_fall_is_not():
    from cam.interface.robomemarena.adapter import free_objects

    sim = Sim()
    objects = free_objects(sim)
    assert [name for name, _, _ in objects] == ["cup", "box"]
    sim.data.qpos[[2, 9]] = 0.72
    before = object_positions(sim, objects)
    sim.data.qpos[[2, 9]] = 0.67  # both settle 5 cm onto their support
    check = start_check(sim, objects, before)
    assert check["stable"] and check["objects"]["cup"]["z_drop_m"] == 0.05
    sim.data.qpos[9] = 0.40  # the box fell off its support
    assert start_check(sim, objects, before)["unstable_objects"] == ["box"]
    sim.data.qpos[9] = 0.67
    sim.data.qvel[0] = 0.4  # the cup is still rolling after settling
    assert start_check(sim, objects, before)["unstable_objects"] == ["cup"]


def environment(stable_seeds):
    """A NativeEnvironment whose start is stable only for the given seeds."""
    from cam.interface.robomemarena.adapter import NativeEnvironment

    env = NativeEnvironment.__new__(NativeEnvironment)
    env.seed, env.task_id, env.modules, env.env, env.drawn = 57, 2, {}, None, []

    def draw_start(seed):
        env.drawn.append(seed)
        stable = seed in stable_seeds
        return {"seed": seed}, {"stable": stable, "unstable_objects": [] if stable else ["cup"]}

    env.draw_start = draw_start
    env.frame = lambda obs, step: obs["seed"]
    return env


def test_unstable_start_is_redrawn_until_stable(monkeypatch):
    from cam.interface.robomemarena import adapter

    monkeypatch.setattr(adapter, "StatefulScorer", lambda *args: "scorer")
    good = environment({57})
    assert good.reset() == [57] and good.start["redraws"] == 0 and good.start["assigned_start_stable"]

    third = adapter.redraw_seed(57, 3)
    env = environment({third})
    assert env.reset() == [third] and env.drawn == [57, *(adapter.redraw_seed(57, k) for k in (1, 2, 3))]
    assert env.start["stable"] and env.start["seed_used"] == third and env.start["redraws"] == 3
    assert not env.start["assigned_start_stable"] and env.start["assigned_start_unstable_objects"] == ["cup"]

    never = environment(set())
    assert never.reset() == [57] and never.start["seed_used"] == 57 and not never.start["stable"]
    assert never.start["redraws"] == adapter.MAX_REDRAWS


def test_redraw_seeds_never_meet_an_assigned_seed():
    from cam.interface.robomemarena.adapter import MAX_REDRAWS, RoboMemArena, redraw_seed

    adapter = RoboMemArena()
    for task in adapter.tasks():
        assigned = {int(row["seed"]) for split in ("train", "test") for row in adapter.records(task, split)}
        redrawn = [redraw_seed(seed, k) for seed in assigned for k in range(1, MAX_REDRAWS + 1)]
        assert len(redrawn) == len(set(redrawn)) and not assigned & set(redrawn)
