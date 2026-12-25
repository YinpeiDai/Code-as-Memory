"""Assemble an immutable runtime copy of a method.

A method tree holds ``core/`` (its upstream checkout at a pinned revision),
``patches/`` (the smallest change needed to register the benchmarks) and
``adapter/`` (the overlay this project adds). Assembly archives the clean core at
its pin, applies each patch, copies the overlay over it and records a manifest of
file hashes, so a run names exactly the bytes it executed.

Refuses to assemble from a dirty or wrongly-positioned checkout: a baseline whose
source cannot be named is not evidence.
"""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from cam.io import sha256, write


def _git(repository, *args):
    return subprocess.run(
        ["git", "-C", str(repository), *args],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def upstream(method_root):
    return json.loads((Path(method_root) / "upstream.json").read_text())


#: Derived artifacts an import or an editable install leaves behind. They are
#: products of running the runtime, not of assembling it, so hashing them would
#: report a runtime as modified the first time anything imported it.
DERIVED = ("__pycache__", ".pytest_cache", ".ruff_cache")


def _derived(path, root):
    parts = path.relative_to(root).parts
    return (
        any(part in DERIVED or part.endswith(".egg-info") for part in parts)
        or path.suffix in (".pyc", ".pyo")
    )


def hashes(root):
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".git" not in path.parts and not _derived(path, root)
    }


def assemble(method_root, destination, *, force=False):
    """Build ``destination`` from the method tree. Returns the manifest."""
    method_root, destination = Path(method_root).resolve(), Path(destination).resolve()
    record = upstream(method_root)
    core = method_root / record.get("core", "core")
    if not (core / ".git").exists():
        raise FileNotFoundError(f"{core} is not a git checkout")
    revision = _git(core, "rev-parse", "HEAD")
    if not revision.startswith(record["revision"]):
        raise ValueError(
            f"{core} is at {revision[:12]}, not the pinned {record['revision'][:12]}"
        )
    if _git(core, "status", "--porcelain"):
        raise ValueError(f"{core} has uncommitted changes; a runtime must be reproducible")
    if destination.exists():
        if not force:
            raise FileExistsError(f"{destination} already exists")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / "core.tar"
        subprocess.run(
            ["git", "-C", str(core), "archive", "--format=tar", "-o", str(archive), "HEAD"],
            check=True,
        )
        subprocess.run(["tar", "-xf", str(archive), "-C", str(destination)], check=True)
    applied = []
    for relative in record.get("patches", []):
        patch = method_root / relative
        for stage in (["--check"], []):
            subprocess.run(
                ["git", "apply", *stage, "--unsafe-paths", f"--directory={destination}",
                 str(patch)],
                cwd=destination, check=True,
            )
        applied.append({"patch": relative, "sha256": sha256(patch)})
    overlay = method_root / record.get("overlay", "adapter")
    if overlay.is_dir():
        shutil.copytree(
            overlay, destination, dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(*DERIVED, "*.pyc", "*.pyo"),
        )
    manifest = {
        "schema": "cam-baselines-runtime/1",
        "method": record["method"],
        "repository": record["repository"],
        "revision": revision,
        "patches": applied,
        "overlay": record.get("overlay", "adapter"),
        "files": hashes(destination),
    }
    write(destination / "runtime_source_manifest.json", manifest)
    return manifest


def verify(destination):
    """Re-hash an assembled runtime against its own manifest."""
    destination = Path(destination).resolve()
    manifest = json.loads((destination / "runtime_source_manifest.json").read_text())
    expected = manifest["files"]
    actual = hashes(destination)
    actual.pop("runtime_source_manifest.json", None)
    changed = sorted(
        name for name in set(expected) | set(actual)
        if name != "runtime_source_manifest.json" and expected.get(name) != actual.get(name)
    )
    return {"revision": manifest["revision"], "files": len(expected), "changed": changed}
