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
