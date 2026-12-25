"""The six baseline settings, and the episode facts each benchmark fixes.

Twelve studies run: {RAX, ASPIRE} x these six. Task lists, demonstration counts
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

METHODS = ("rax", "aspire")

#: MIKASA physics: CPU everywhere except this task, which needs GPU physics/IK.
GPU_PHYSICS_TASKS = {"ShellGameTouch-VLA-v0"}


def root():
    path = checkout()
    if path is None:
        raise FileNotFoundError("The baseline settings require the CaM checkout")
    return path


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
    return [
        (method, name) for method in METHODS for name in SETTINGS
    ]
