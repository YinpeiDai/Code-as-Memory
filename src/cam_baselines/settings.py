"""The baseline settings, and the episode facts each benchmark fixes.

Twelve development studies run: {RAX, ASPIRE} x the six settings in SETTINGS.
Beside them are the transfer studies in TRANSFERS, which develop nothing and
re-run a development setting's frozen programs on a split they never saw, and
the adaptation studies in ADAPTATIONS, which do develop, but start from the
method's own frozen program instead of from nothing. Task lists, demonstration
counts and episode limits are read from the benchmark's own released
configuration so they cannot drift from the published setting.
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
        #: Results alone, in development and in the held-out episodes: the
        #: frames RoboMME would capture are not read by anything that scores an
        #: episode, and 800 captured rollouts cost more disk than the rest of
        #: the study together. The ledger row and the episode log are the
        #: evidence.
        "development_recording": "results",
        "evaluation_recording": "results",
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
    #: RoboMemArena, re-tested on the redrawn starts. The adapter now draws a
    #: new start where an object falls or rolls off its support before the
    #: policy acts (docs/benchmarks/robomemarena.md). Only T18, T19 and T25
    #: have unstable test starts, so only those three are re-run, and they are
    #: a separate study rather than a second scoring of the official arms: the
    #: two kinds of start are not the same episode and their scores do not mix.
    "robomemarena_redrawn_demo_only": {
        "id": "T3",
        "benchmark": "robomemarena",
        "experiment": "configs/robomemarena/experiments/redrawn_starts_demo_only.json",
        "run_config": "configs/robomemarena/demos.json",
        "demonstrations": 0,
        "attempts": 0,
        "test_episodes": 50,
        "split": "test",
        "episode_seconds": 1800,
        "evaluation_recording": "results",
        "transfer_from": "robomemarena_demo_only_50",
    },
    "robomemarena_redrawn_demo_interaction": {
        "id": "T4",
        "benchmark": "robomemarena",
        "experiment": "configs/robomemarena/experiments/redrawn_starts_demo_interaction.json",
        "run_config": "configs/robomemarena/both.json",
        "demonstrations": 0,
        "attempts": 0,
        "test_episodes": 50,
        "split": "test",
        "episode_seconds": 1800,
        "evaluation_recording": "results",
        "transfer_from": "robomemarena_demo_interaction_50",
        #: ASPIRE's scored demo-plus-interaction arm is a revision rather than
        #: the base preparation, so the transfer has to name it; RAX's is the
        #: base one.
        "transfer_revision": {"aspire": "20261223T011831Z"},
    },
}

#: Adaptation settings: RoboMME-Plus, developed onward from each method's own
#: frozen regular-RoboMME program rather than from nothing. The zero-shot
#: transfer (T2) measures those programs unchanged; these measure what the same
#: method does when it is allowed to adapt them to the harder benchmark, under
#: RoboMME-Plus's own published protocol -- three assigned training identities
#: per task (five for MoveCube), at most ten counted attempts cycling them, and
#: MoveCube from a blank policy because regular RoboMME has no such task.
#:
#: ``initialize_from`` names the setting whose submission seeds the development.
#: It is each method's own program: RAX adapts RAX's, ASPIRE adapts ASPIRE's.
#: Nothing crosses between methods, and no program is chosen by held-out score.
ADAPTATIONS = {
    "robomme_plus_demo_only": {
        "id": "A1",
        "benchmark": "robomme_plus",
        "experiment": "configs/robomme_plus/experiments/demo_only_fewshot.json",
        "run_config": "configs/robomme_plus/demos.json",
        #: Nominal; the plan's own per-task counts override it (MoveCube's five).
        "demonstrations": 3,
        "attempts": 0,
        "test_episodes": 50,
        "split": "test",
        "episode_seconds": 1800,
        "step_limit": 1500,
        "initialize_from": "robomme_demo_only_25",
        #: Results only, on both sides. What an experiment needs from a
        #: development is the frozen policy, the attempt ledger and the logs
        #: that show how the policy was reached; the per-observation arrays and
        #: frames of a rollout are read by nothing afterwards and cost more than
        #: everything else in a study put together.
        "development_recording": "results",
        "evaluation_recording": "results",
    },
    "robomme_plus_interaction_10": {
        "id": "A2",
        "benchmark": "robomme_plus",
        "experiment": "configs/robomme_plus/experiments/interaction_only_10.json",
        "run_config": "configs/robomme_plus/interaction.json",
        "demonstrations": 3,
        #: The learner is assigned the same training identities, so its attempts
        #: land on the episodes the demonstrations describe, but it receives no
        #: recording of them: in this setting it may only interact.
        "demonstration_recordings": False,
        "attempts": 10,
        #: Ten attempts over three identities is the published protocol, so the
        #: ledger cycles the assignment instead of capping attempts at its size.
        "cycle_identities": True,
        "test_episodes": 50,
        "split": "test",
        "episode_seconds": 1800,
        "step_limit": 1500,
        "initialize_from": "robomme_demo_only_25",
        #: Results only, on both sides. What an experiment needs from a
        #: development is the frozen policy, the attempt ledger and the logs
        #: that show how the policy was reached; the per-observation arrays and
        #: frames of a rollout are read by nothing afterwards and cost more than
        #: everything else in a study put together.
        "development_recording": "results",
        "evaluation_recording": "results",
    },
    "robomme_plus_demo_interaction_10": {
        "id": "A3",
        "benchmark": "robomme_plus",
        "experiment": "configs/robomme_plus/experiments/demo_interaction_10.json",
        "run_config": "configs/robomme_plus/both.json",
        "demonstrations": 3,
        "attempts": 10,
        "cycle_identities": True,
        "test_episodes": 50,
        "split": "test",
        "episode_seconds": 1800,
        "step_limit": 1500,
        "initialize_from": "robomme_demo_only_25",
        #: Results only, on both sides. What an experiment needs from a
        #: development is the frozen policy, the attempt ledger and the logs
        #: that show how the policy was reached; the per-observation arrays and
        #: frames of a rollout are read by nothing afterwards and cost more than
        #: everything else in a study put together.
        "development_recording": "results",
        "evaluation_recording": "results",
    },
}


#: The RAX RoboMME preparation the budget arms continue. Named here rather than
#: discovered, so a study records which source it started from.
RAX_ROBOMME_SOURCE = "20261231T0130Z-source"


def _budgeted(name, budget):
    """The same adaptation setting under a smaller attempt budget.

    The benchmark's protocol caps simulator attempts per task at R1, R3, R5 or
    R10 and asks for each budget to be developed independently -- a lower budget
    is not a checkpoint of R10, because an agent that knows it has one attempt
    spends it differently. The published plan is the same plan: it declares the
    assignment and a maximum of ten, and a study of this setting takes fewer.
    """
    entry = dict(ADAPTATIONS[name])
    entry["id"] = f"{entry['id']}-R{budget}"
    entry["attempts"] = int(budget)
    #: Every budget continues the method's own RoboMME program, as R0 and R10
    #: do. The published rows already measure these budgets from nothing, so
    #: the question left is what a RoboMME program is worth when the simulator
    #: budget on Plus is short -- which only an initialized arm answers.
    #:
    #: RAX continues a RoboMME preparation developed again for the purpose. The
    #: base preparation's trials are the ones that scored S2, but their bundles
    #: no longer hold the array files they recorded, and RAX refuses to import a
    #: bundle whose file set changed, so nothing can start from them. ASPIRE's
    #: source is one program file per task and is unaffected.
    entry["initialize_revision"] = {"rax": RAX_ROBOMME_SOURCE}
    return entry


ADAPTATIONS.update({
    f"{name.rsplit('_', 1)[0]}_{budget}": _budgeted(name, budget)
    for name in ("robomme_plus_interaction_10", "robomme_plus_demo_interaction_10")
    for budget in (1, 3, 5)
})

SETTINGS.update(TRANSFERS)
SETTINGS.update(ADAPTATIONS)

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
    block = benchmarks[entry["benchmark"]]
    entry["tasks"] = list(block["tasks"])
    #: Per-task demonstration counts, where the plan varies them. Read from the
    #: plan rather than restated here, so the assignment cannot drift from the
    #: published setting (RoboMME-Plus gives MoveCube five and the rest three).
    if block.get("demo_counts"):
        entry["demo_counts"] = dict(block["demo_counts"])
    #: Tasks the plan starts from nothing, even where the setting adapts an
    #: existing program: RoboMME has no MoveCube to carry forward.
    if block.get("blank_policy_tasks"):
        entry["blank_policy_tasks"] = list(block["blank_policy_tasks"])
    if block.get("initial_solution"):
        entry["initial_solution"] = block["initial_solution"]
    entry["name"] = name
    return entry


def is_adaptation(name):
    """True where the setting develops onward from another setting's program."""
    return name in ADAPTATIONS


def initialize_from(name):
    """The setting whose frozen program seeds this one's development, if any."""
    return SETTINGS[name].get("initialize_from")


def blank_policy_tasks(name):
    """Tasks that start from nothing even in an adaptation setting."""
    return set(setting(name).get("blank_policy_tasks") or ())


def demonstration_count(name, task):
    """How many demonstrations this setting assigns for one task."""
    entry = setting(name)
    return int((entry.get("demo_counts") or {}).get(task, entry["demonstrations"]))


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
    if entry.get("development_recording"):
        #: The same, for the training episodes a method runs while developing.
        config["development_recording"] = entry["development_recording"]
    if entry.get("recording_sample"):
        #: Keep whole rollouts for the first few episodes of each task and
        #: results alone for the rest. One rollout per task is enough to look
        #: at; the per-observation arrays of all of them are not evidence.
        config["recording_sample"] = int(entry["recording_sample"])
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
    """Every study that develops: {RAX, ASPIRE} x the settings they develop in.

    That is the six that develop from nothing plus the three RoboMME-Plus
    adaptations, which develop onward from an existing program.
    """
    return [
        (method, name) for method in METHODS for name in SETTINGS
        if name not in TRANSFERS
    ]


def transfers():
    """The transfer studies, which develop nothing and only re-run frozen bytes."""
    return [(method, name) for method in METHODS for name in TRANSFERS]


def adaptations():
    """The adaptation studies, which develop onward from a frozen program."""
    return [(method, name) for method in METHODS for name in ADAPTATIONS]
