"""Resolve which demonstrations a setting assigns, from the published pools.

Each setting draws on exactly one published pool at one pinned revision. The
assignment is the pool's own record, not a fresh draw: RoboMME's 25-demo arm uses
the released ``selected_25.json``; the other settings take the pool's episodes for
the task, capped at the setting's count.

Nothing here reads the simulator or chooses a new identity, and the seeds that
sit beside the episode indices in a pool manifest stay on the host.
"""

import json
import os
from pathlib import Path

from cam.io import read

from cam_baselines.settings import demonstration_count, setting

#: Published pool per setting: the directory name under the pool root, and the
#: CaM release configuration that pins its revision.
POOLS = {
    "rmbench_demo_only_50": ("rmbench-50", "configs/rmbench/datasets/release.json"),
    "robomme_demo_only_25": ("robomme-25", "configs/robomme/datasets/release.json"),
    "mikasa_demo_only_250": (
        "mikasa-vla-250",
        "configs/mikasa_robo_vla_suite_250/datasets/release.json",
    ),
    "mikasa_demo_interaction_50": ("mikasa-50", "configs/mikasa_robo/datasets/release.json"),
    "robomemarena_demo_only_50": (
        "robomemarena-50",
        "configs/robomemarena/datasets/release.json",
    ),
    "robomemarena_demo_interaction_50": (
        "robomemarena-50",
        "configs/robomemarena/datasets/release.json",
    ),
    #: RoboMME-Plus's whole v2 training release is the assignment: it publishes
    #: three episodes per task and five for MoveCube, which is exactly what the
    #: setting assigns, so there is no subset to select. The interaction-only
    #: setting draws the same identities from it and receives no recording.
    "robomme_plus_demo_only": (
        "robomme-plus-50",
        "configs/robomme_plus/datasets/release.json",
    ),
    "robomme_plus_interaction_10": (
        "robomme-plus-50",
        "configs/robomme_plus/datasets/release.json",
    ),
    "robomme_plus_demo_interaction_10": (
        "robomme-plus-50",
        "configs/robomme_plus/datasets/release.json",
    ),
}

#: The lower attempt budgets draw the same release as their R10 setting: R caps
#: simulator attempts, never the demonstrations a setting grants.
POOLS.update({
    f"robomme_plus_{kind}_{budget}": (
        "robomme-plus-50",
        "configs/robomme_plus/datasets/release.json",
    )
    for kind in ("interaction", "demo_interaction")
    for budget in (1, 3, 5)
})

#: Settings whose assignment is the released 25-demo selection file.
SELECTION_FILE = {"robomme_demo_only_25": "selected_25.json"}


def pool_root():
    value = os.environ.get("CAM_BASELINES_POOLS")
    if not value:
        raise RuntimeError("Set CAM_BASELINES_POOLS to the demonstration pool root")
    return Path(value).resolve()


def pool(setting_name):
    """The pool directory for a setting, with its pinned release verified."""
    from cam.interface.registry import checkout

    if setting_name not in POOLS:
        raise ValueError(f"No pool is declared for {setting_name}")
    name, release = POOLS[setting_name]
    directory = pool_root() / name
    if not (directory / "manifest.json").is_file():
        raise FileNotFoundError(f"No demonstration pool at {directory}")
    manifest = read(directory / "manifest.json")
    pinned = read(Path(checkout()) / release)
    download = manifest.get("download") or {}
    if pinned.get("revision") and download.get("revision") \
            and download["revision"] != pinned["revision"]:
        raise ValueError(
            f"{name} is at revision {download['revision'][:12]}, "
            f"not the pinned {pinned['revision'][:12]}"
        )
    #: A package that publishes no revision of its own is pinned by the hash of
    #: its released manifest, which carries the hash of every file in it.
    if pinned.get("manifest_sha256") and download.get("manifest_sha256") \
            and download["manifest_sha256"] != pinned["manifest_sha256"]:
        raise ValueError(
            f"{name} was built from release manifest "
            f"{download['manifest_sha256'][:12]}, "
            f"not the pinned {pinned['manifest_sha256'][:12]}"
        )
    return directory, manifest


def h5_root(setting_name):
    directory, _ = pool(setting_name)
    return directory / "h5"


def assigned(setting_name, task):
    """The assigned episode indices for one task, in assigned order."""
    entry = setting(setting_name)
    directory, manifest = pool(setting_name)
    if task not in manifest["tasks"]:
        raise ValueError(f"{task} is not in the pool for {setting_name}")
    available = [int(row["episode"]) for row in manifest["tasks"][task]["episodes"]]
    chosen = SELECTION_FILE.get(setting_name)
    if chosen:
        selection = read(directory / chosen)
        episodes = _selected(selection, task)
        unknown = [e for e in episodes if e not in available]
        if unknown:
            raise ValueError(f"{task}: the selection names episodes outside the pool: {unknown}")
        if len(episodes) != entry["demonstrations"]:
            raise ValueError(
                f"{task}: the selection has {len(episodes)}, not {entry['demonstrations']}"
            )
        return episodes
    count = demonstration_count(setting_name, task)
    # Published shortfalls are real: a task with fewer demonstrations than the
    # nominal count keeps the ones it has, and the count is never padded.
    return available[:count]


def _selected(selection, task):
    """Episode indices from a released selection file, in its recorded order.

    The file records ``{"episode": i, "seed": s}`` per entry; only the index is
    taken, so no seed leaves the host through this path.
    """
    tasks = selection.get("tasks") or {}
    if task not in tasks:
        raise ValueError(f"{task} is absent from the released selection")
    value = tasks[task]
    if isinstance(value, dict):
        value = value.get("episodes", value.get("selected"))
    episodes = []
    for item in value:
        episodes.append(int(item["episode"]) if isinstance(item, dict) else int(item))
    return episodes


def assignment(setting_name, tasks=None):
    """``{task: [assigned episode indices]}`` for a whole setting."""
    entry = setting(setting_name)
    return {task: assigned(setting_name, task) for task in (tasks or entry["tasks"])}


def summary(setting_name):
    counts = {task: len(v) for task, v in assignment(setting_name).items()}
    entry = setting(setting_name)
    return {
        "setting": setting_name,
        "setting_id": entry["id"],
        "benchmark": entry["benchmark"],
        "pool": POOLS[setting_name][0],
        "tasks": len(counts),
        "nominal_per_task": entry.get("demo_counts") or entry["demonstrations"],
        "assigned": counts,
        "total": sum(counts.values()),
    }
