"""Export a task's assigned demonstrations for a method's workspace.

Both methods receive exactly the content CaM's learners received: the assigned
demonstration episodes of the published pool, and nothing else. This module is
the filter. It writes, per task:

* ``task.h5``  -- a read-only copy holding only the assigned episodes.
* ``frames/``  -- the episode frames as PNGs, in order, for a method that reads
  images rather than arrays.
* ``manifest.json`` -- what was exported and where.

It asserts the count and refuses to copy an unassigned episode, a seed, or any
held-out identity. Each method then builds its own native format on top; this
layer chooses nothing about how a method should use the data.
"""

import json
from pathlib import Path

import h5py
import numpy as np

from cam.io import sha256, write

#: Per-frame fields that may be exported. These are the benchmark's own public
#: observation fields; privileged recordings are not in the pool to begin with.
MAX_PNG_FRAMES = 4000
#: Frames rendered per demonstration. The H5 holds every step; these images are
#: a bounded preview of the same episodes, so a long-horizon benchmark does not
#: publish millions of small files onto network storage.
FRAMES_PER_EPISODE = 30


def assigned_episodes(study, task):
    entry = study.task(task)
    return [int(v) for v in entry["demonstrations"]]


def _rgb_fields(h5):
    """The pool's RGB camera fields.

    A pool may declare its fields; the regular few-shot packages do not, so the
    cameras are read from an episode's own datasets instead.
    """
    declared = h5.attrs.get("fields")
    if declared:
        frame = json.loads(declared)["frame"]
        return sorted(name for name in frame if name.endswith("_rgb"))
    for name in h5:
        if name.startswith("episode_"):
            return sorted(key for key in h5[name] if key.endswith("_rgb"))
    return []


def export_task(study, task, pool, target, *, images=True, stride=1,
                frames_per_episode=FRAMES_PER_EPISODE):
    """Copy the assigned episodes of ``pool`` into ``target``.

    ``pool`` is the published demonstration directory holding ``<task>.h5``.
    """
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError(f"Demonstration target must be empty: {target}")
    expected = assigned_episodes(study, task)
    source = Path(pool) / f"record_dataset_{task}.h5"
    if not source.is_file():
        source = Path(pool) / f"{task}.h5"
    if not source.is_file():
        raise FileNotFoundError(f"No demonstration file for {task} under {pool}")

    with h5py.File(source, "r") as probe:
        schema = str(probe.attrs.get("schema", ""))
    if schema.startswith("robomme-plus-training/"):
        return export_plus_task(study, task, source, target, expected,
                                images=images, stride=stride,
                                frames_per_episode=frames_per_episode)

    out_path = target / "task.h5"
    frame_root = target / "frames"
    exported, image_count = [], 0
    with h5py.File(source, "r") as src, h5py.File(out_path, "x") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        available = {
            int(src[name].attrs["episode"]): name
            for name in src
            if name.startswith("episode_")
        }
        missing = [e for e in expected if e not in available]
        if missing:
            raise ValueError(f"{task}: assigned demonstrations missing from the pool: {missing}")
        # The pool being the training split is what keeps a held-out episode out
        # of an export. The two splits number their episodes independently, so
        # comparing an index here against a held-out index would compare
        # different things; the host checks that separation on the native seeds
        # when it prepares the study (cam_baselines.service.Host.prepare).
        if str(src.attrs.get("split")) != "train":
            raise ValueError(f"{task}: the demonstration pool is not the training split")
        rgb = _rgb_fields(src)
        for episode in expected:
            name = available[episode]
            group = src[name]
            if any(k in group.attrs for k in ("seed", "initial_state", "xml")):
                raise ValueError(f"{task}: the pool carries privileged episode metadata")
            src.copy(group, dst, name=name)
            length = int(group["step"].shape[0])
            exported.append({"episode": episode, "frames": length})
            if not images:
                continue
            folder = frame_root / f"episode_{episode:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            image_count += _write_pngs(group, folder, rgb, stride, frames_per_episode)
    if len(exported) != len(expected):
        raise ValueError(f"{task}: exported {len(exported)} of {len(expected)} demonstrations")
    manifest = {
        "schema": "cam-baselines-demonstrations/1",
        "task": task,
        "benchmark": study.record()["benchmark"],
        "setting": study.record()["setting"],
        "demonstration_count": len(exported),
        "demonstrations": exported,
        "image_count": image_count,
        "frames_per_episode": frames_per_episode,
        "cameras": rgb,
        "h5": "task.h5",
        "h5_sha256": sha256(out_path),
        "frames": "frames" if images else None,
        "note": "Only the episodes assigned to this task are present.",
    }
    write(target / "manifest.json", manifest)
    out_path.chmod(0o444)
    return manifest


#: Per-episode values the published RoboMME-Plus training package carries that
#: this export does not pass on. The seed is the host's: a method names assigned
#: episode indices, and nothing it receives should let it reconstruct an
#: identity or search the benchmark's own generator for one.
PLUS_WITHHELD = ("seed",)


def export_plus_task(study, task, source, target, expected, *, images=True, stride=1,
                     frames_per_episode=FRAMES_PER_EPISODE):
    """Export one task of the published RoboMME-Plus v2 training package.

    That package stores an episode as a group of ``timestep_<i>`` records rather
    than as per-field arrays, so it is copied record by record here instead of
    through the regular path. The whole released file for a task is its assigned
    episodes -- the release publishes three per task, five for MoveCube, which
    is exactly what the setting assigns -- so this filters nothing by episode;
    what it does filter is the per-episode seed the package carries beside them.
    """
    target = Path(target)
    out_path = target / "task.h5"
    frame_root = target / "frames"
    exported, image_count = [], 0
    with h5py.File(source, "r") as src, h5py.File(out_path, "x") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        if str(src.attrs.get("split")) != "train":
            raise ValueError(f"{task}: the demonstration pool is not the training split")
        source_schema = str(src.attrs.get("schema"))
        available = {
            int(name.split("_")[1]): name for name in src if name.startswith("episode_")
        }
        missing = [e for e in expected if e not in available]
        if missing:
            raise ValueError(f"{task}: assigned demonstrations missing from the pool: {missing}")
        for episode in expected:
            group = src[available[episode]]
            src.copy(group, dst, name=available[episode])
            setup = dst[available[episode]]["setup"]
            for name in PLUS_WITHHELD:
                if name in setup:
                    del setup[name]
            if "episode_metadata" in setup:
                #: The same JSON, minus the seed it repeats.
                record = json.loads(bytes(setup["episode_metadata"][()]).decode())
                for name in PLUS_WITHHELD:
                    record.pop(name, None)
                del setup["episode_metadata"]
                setup.create_dataset("episode_metadata",
                                     data=json.dumps(record).encode())
            steps = sorted(
                (int(name.split("_")[1]) for name in group if name.startswith("timestep_")),
            )
            exported.append({"episode": episode, "frames": len(steps)})
            if not images:
                continue
            folder = frame_root / f"episode_{episode:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            image_count += _write_plus_pngs(group, steps, folder, stride, frames_per_episode)
    manifest = {
        "schema": "cam-baselines-demonstrations/1",
        "task": task,
        "benchmark": study.record()["benchmark"],
        "setting": study.record()["setting"],
        "demonstration_count": len(exported),
        "demonstrations": exported,
        "image_count": image_count,
        "frames_per_episode": frames_per_episode,
        "cameras": ["front_rgb", "wrist_rgb"],
        "h5": "task.h5",
        "h5_sha256": sha256(out_path),
        "frames": "frames" if images else None,
        "source_schema": source_schema,
        "withheld": list(PLUS_WITHHELD),
        "note": "The released training episodes of this task, without their seeds.",
    }
    write(target / "manifest.json", manifest)
    out_path.chmod(0o444)
    return manifest


def _write_plus_pngs(group, steps, folder, stride, frames_per_episode):
    """Preview frames for one episode of the RoboMME-Plus training package."""
    from PIL import Image

    if frames_per_episode:
        stride = max(int(stride), -(-len(steps) // int(frames_per_episode)))
    chosen = steps[:: max(1, int(stride))]
    written = 0
    for position, index in enumerate(chosen):
        record = group[f"timestep_{index}"]
        demo = bool(np.asarray(record["info"]["is_video_demo"]))
        for camera in ("front_rgb", "wrist_rgb"):
            image = np.asarray(record["obs"][camera], dtype=np.uint8)
            phase = "demo" if demo else "exec"
            name = f"frame_{position:05d}_step{index:05d}_{phase}_{camera}.png"
            Image.fromarray(image).save(folder / name)
            written += 1
    return written


def _write_pngs(group, folder, rgb, stride, frames_per_episode=FRAMES_PER_EPISODE):
    from PIL import Image

    length = int(group["step"].shape[0])
    # Whichever is coarser: the requested stride, or the one that keeps this
    # episode within its frame budget.
    if frames_per_episode:
        stride = max(int(stride), -(-length // int(frames_per_episode)))
    indices = list(range(0, length, max(1, int(stride))))
    if len(indices) * max(1, len(rgb)) > MAX_PNG_FRAMES:
        step = max(1, len(indices) * len(rgb) // MAX_PNG_FRAMES)
        indices = indices[::step]
    is_demo = np.asarray(group["is_demo"]) if "is_demo" in group else None
    written = 0
    for position, index in enumerate(indices):
        for camera in rgb:
            image = np.asarray(group[camera][index], dtype=np.uint8)
            phase = "demo" if is_demo is not None and bool(is_demo[index]) else "exec"
            name = f"frame_{position:05d}_step{index:05d}_{phase}_{camera}.png"
            Image.fromarray(image).save(folder / name)
            written += 1
    return written


def export_study(study, pool, target, *, tasks=None, **kwargs):
    """Export every task of a study into ``target/<task>/``."""
    target = Path(target)
    manifests = {}
    for task in tasks or sorted(study.record()["tasks"]):
        manifests[task] = export_task(study, task, pool, target / task, **kwargs)
    write(target / "manifest.json", {
        "schema": "cam-baselines-demonstrations-study/1",
        "setting": study.record()["setting"],
        "method": study.record()["method"],
        "tasks": {t: m["demonstration_count"] for t, m in manifests.items()},
    })
    return manifests
