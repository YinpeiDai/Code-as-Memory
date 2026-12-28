"""The baseline settings, and the episode facts each benchmark fixes.

Twelve development studies run: {RAX, ASPIRE} x the six settings in SETTINGS,
plus the transfer studies in TRANSFERS, which develop nothing and re-run a
development setting's frozen programs on a split they never saw. Task lists, demonstration counts
and episode limits are read from the benchmark's own released configuration so
they cannot drift from the published setting.
"""

from pathlib import Path

from cam.io import read
from cam.interface.registry import checkout

#: Per-task development wall clock, seconds, both methods, every setting.
CLOCK_SECONDS = 6 * 60 * 60
#: Read-only wrap-up after the clock expires.
WRAP_UP_SECONDS = 120

SETTINGS = {
    "rmbench_demo_only_50": {
        "id": "S1",
        "benchmark": "rmbench",
        "experiment": "configs/rmbench/experiments/demo_only_50.json",
        "run_config": "configs/rmbench/demos.json",
        "demonstrations": 50,
        "attempts": 0,
        "test_episodes": 100,
        "episode_seconds": 7200,
    },
    "robomme_demo_only_25": {
        "id": "S2",
        "benchmark": "robomme",
        "experiment": "configs/robomme/experiments/demo_only_25.json",
        "run_config": "configs/robomme/demos.json",
        "demonstrations": 25,
        "attempts": 0,
        "test_episodes": 50,
        "episode_seconds": 1800,
    },
    "mikasa_demo_only_250": {
        "id": "S3",
        "benchmark": "mikasa_robo",
        "suite": "mikasa_robo_vla_suite_250",
        "experiment": "configs/mikasa_robo_vla_suite_250/experiments/demo_only_250.json",
        "run_config": "configs/mikasa_robo_vla_suite_250/demos.json",
        "demonstrations": 250,
        "attempts": 0,
        "test_episodes": 50,
        "episode_seconds": 1800,
    },
    "mikasa_demo_interaction_50": {
        "id": "S4",
        "benchmark": "mikasa_robo",
        "suite": "mikasa_robo_vla_suite",
        "experiment": "configs/mikasa_robo_vla_suite/experiments/demo_interaction_50.json",
        "run_config": "configs/mikasa_robo_vla_suite/both.json",
        "demonstrations": 50,
        "attempts": 50,
        "test_episodes": 50,
        "episode_seconds": 1800,
    },
    "robomemarena_demo_only_50": {
        "id": "S5",
        "benchmark": "robomemarena",
        "experiment": "configs/robomemarena/experiments/demo_only_50.json",
        "run_config": "configs/robomemarena/demos.json",
        "demonstrations": 50,
        "attempts": 0,
        "test_episodes": 50,
        "episode_seconds": 1800,
    },
    "robomemarena_demo_interaction_50": {
        "id": "S6",
        "benchmark": "robomemarena",
        "experiment": "configs/robomemarena/experiments/demo_interaction_50.json",
        "run_config": "configs/robomemarena/both.json",
        "demonstrations": 50,
        "attempts": 50,
        "test_episodes": 50,
        "episode_seconds": 1800,
    },
}

#: Transfer settings: the frozen programs of a development setting, run
#: unchanged on a held-out split they were never developed against. No
#: demonstrations, no attempts, no model calls -- only the sealed bytes.
TRANSFERS = {
    "robomme_ood_zeroshot": {
        "id": "T1",
        "benchmark": "robomme",
        "experiment": "configs/robomme/experiments/demo_only_25.json",
        "run_config": "configs/robomme/demos.json",
        "demonstrations": 0,
        "attempts": 0,
        #: Every episode the benchmark publishes in this split.
        "test_episodes": 0,
        "split": "ood_test",
        "episode_seconds": 1800,
        # RoboMME grants its out-of-distribution split 1,500 native steps where
        # the in-distribution test split gets 1,300 (interface adapter,
        # make_environment). The action spec does not vary by split, so the
        # host has to be told, or it would hold the program to the tighter
        # budget the benchmark does not impose here.
        "step_limit": 1500,
        "transfer_from": "robomme_demo_only_25",
    },
    "robomme_plus_zeroshot": {
        "id": "T2",
        "benchmark": "robomme_plus",
        "experiment": "configs/robomme_plus/experiments/demo_only_fewshot.json",
        "run_config": "configs/robomme_plus/demos.json",
        "demonstrations": 0,
        "attempts": 0,
        "test_episodes": 0,
        "split": "test",
        "episode_seconds": 1800,
        #: RoboMME-Plus publishes no native step limit of its own: it resolves
        #: an execution budget privately per episode. The host's own ceiling is
        #: what actually ends an episode here, so that is what the record
        #: carries and what a method is told, rather than a bare zero.
        "step_limit": 1500,
        #: RoboMME-Plus's run configuration captures every frame. These episodes
        #: only re-run frozen bytes, and 800 captured rollouts are media nobody
        #: reads, so the held-out episodes record results alone.
        "evaluation_recording": "results",
        "transfer_from": "robomme_demo_only_25",
    },
}

SETTINGS.update(TRANSFERS)

METHODS = ("rax", "aspire")

#: MIKASA physics: CPU everywhere except this task, which needs GPU physics/IK.
GPU_PHYSICS_TASKS = {"ShellGameTouch-VLA-v0"}


def root():
    path = checkout()
    if path is None:
        raise FileNotFoundError("The baseline settings require the CaM checkout")
    return path


def held_out_split(name):
    """The split a setting's held-out episodes are drawn from."""
    return SETTINGS[name].get("split", "test")


def is_transfer(name):
    """True where the setting runs frozen programs from another setting."""
    return name in TRANSFERS


def setting(name):
    if name not in SETTINGS:
        raise ValueError(f"Unknown setting: {name}; choose from {sorted(SETTINGS)}")
    base, entry = root(), dict(SETTINGS[name])
    experiment = read(base / entry["experiment"])
    benchmarks = experiment["benchmarks"]
    if list(benchmarks) != [entry["benchmark"]]:
        raise ValueError(f"{name}: expected a single-benchmark experiment")
    entry["tasks"] = list(benchmarks[entry["benchmark"]]["tasks"])
    entry["name"] = name
    return entry


def episode_config(name, task):
    """The benchmark's own run configuration for one episode of this setting."""
    entry = setting(name)
    config = dict(read(root() / entry["run_config"]))
    config.pop("coding", None)
    if config.get("physics_backend") is not None:
        config["physics_backend"] = "gpu" if task in GPU_PHYSICS_TASKS else "cpu"
    config["episode_seconds"] = entry["episode_seconds"]
    if entry.get("step_limit"):
        config["step_limit"] = int(entry["step_limit"])
    if entry.get("evaluation_recording"):
        #: A setting may decline the benchmark's frame capture for its held-out
        #: episodes. Nothing in the measurement reads those frames -- a method
        #: receives its observations through the episode packet, not from the
        #: capture directory -- so writing them is retained media, not evidence.
        config["evaluation_recording"] = entry["evaluation_recording"]
    #: Carried so an episode opened by a method's own path, which names no
    #: split, still draws its held-out episodes from the setting's split.
    config["held_out_split"] = held_out_split(name)
    return config


def study_name(method, setting_name):
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}; choose from {METHODS}")
    if setting_name not in SETTINGS:
        raise ValueError(f"Unknown setting: {setting_name}")
    return f"{method}_{setting_name}"


def expected_episodes(setting_name):
    entry = setting(setting_name)
    return len(entry["tasks"]) * entry["test_episodes"]


def studies():
    """The development studies: {RAX, ASPIRE} x the six settings they develop in."""
    return [
        (method, name) for method in METHODS for name in SETTINGS
        if name not in TRANSFERS
    ]


def transfers():
    """The transfer studies, which develop nothing and only re-run frozen bytes."""
    return [(method, name) for method in METHODS for name in TRANSFERS]
