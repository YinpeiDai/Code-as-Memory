"""Condense each development into a log tree small enough to keep.

A study's development directory is mostly not a log. The agent's transcript,
its own notes, the trial state and the per-episode results are a few megabytes
a task; the rest is observation payloads -- camera frames inside the host/method
RPC log, cached wheels, model caches -- and on this host they run to ninety
gigabytes across the arms.

This writes, per task::

    <out>/<method>/<study>/<task>/
        agent.log.gz, trial.json, state.json, ... the text record, gzipped
        transcript/<session>.jsonl.gz      the agent's own conversation
        episodes/<identity>.log.gz         one line-log per held-out episode
        wire/<name>.jsonl.gz               the RPC log with payloads elided
        logs.json                          what was taken, and what was left

Images and arrays are never copied. A string longer than ``--elide`` bytes in
the RPC log is replaced by a note of its length, which is what turns a 460 MB
wire log into a few megabytes while keeping every call, action and result in it.

    python -m cam_baselines.export_logs --out /shared/CaM_baselines/logs
    python -m cam_baselines.export_logs --studies rax/rmbench_demo_only_50
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

#: Files taken whole, by name, wherever they sit in a task's development tree.
RECORDS = (
    "trial.json", "state.json", "configuration.json", "submission.json",
    "workspace.json", "evaluation.json", "formal.json", "formal-scores.json",
    "operator-input.json", "subagents.json", "agent-lifecycle.json",
    "agent-storage.json", "demonstration-context.json", "exploration-complete.json",
    "model-calls.json", "model-relay.json", "workspace-manifest.json",
    "adaptation.json", "initialization.json", "candidate.json", "progress.md",
    "formal-report.json", "PROMPT.md", "AGENTS.md", "TASK.md", "MCP_SESSION.md",
)
#: Logs taken whole: the agent's own output and the usage ledger beside it.
LOGS = ("agent.log", "evaluation.log", "frontend.log", "model-usage.jsonl")
#: Directories whose text files are the agent's workings, taken whole.
WORKINGS = ("notes", "docs", "operator-analysis", "candidates", "memory")
#: Suffixes allowed out of a workings directory. Anything else is data.
TEXT = (".md", ".txt", ".json", ".jsonl", ".log", ".py", ".sh", ".yaml", ".toml")
#: The RPC log between the host and the method. Stripped, never copied whole.
WIRE = "mcp.jsonl"


def digest(path, *, limit=1 << 22):
    """The file's sha256, so the record says what the copy came from."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(limit), b""):
            sha.update(block)
    return sha.hexdigest()


def elide(value, limit):
    """The same structure with its payload strings replaced by their length."""
    if isinstance(value, str):
        return f"<elided {len(value)} chars>" if len(value) > limit else value
    if isinstance(value, dict):
        return {key: elide(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        #: A long list of numbers is a trajectory or a point cloud, not a
        #: record of what happened. Keep its shape.
        if len(value) > 64 and all(isinstance(item, (int, float)) for item in value):
            return [f"<elided {len(value)} numbers>"]
        return [elide(item, limit) for item in value]
    return value


def strip_wire(source, target, limit):
    """Copy one RPC log with its payloads elided, gzipped.

    Returns the bytes read and written. A line that will not parse is kept as a
    truncated string rather than dropped: an unparseable line is usually the
    last one of an interrupted run, and that it was there is the fact.
    """
    read = written = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", errors="replace") as handle, \
            gzip.open(target, "wt", compresslevel=6) as out:
        for line in handle:
            read += len(line)
            try:
                record = json.loads(line)
            except ValueError:
                text = json.dumps({"unparsed": line[:512].rstrip()})
            else:
                text = json.dumps(elide(record, limit))
            written += out.write(text + "\n")
    return read, written


def copy_text(source, target):
    """Gzip a text file into the log tree, or copy a tiny one as it is.

    Returns where it landed and the bytes on each side: a small JSON record
    stays readable as it is, anything larger is worth compressing.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    size = source.stat().st_size
    if size < 4096 and source.suffix in (".json", ".md"):
        shutil.copy2(source, target)
        return target, size, target.stat().st_size
    target = target.with_name(target.name + ".gz")
    with source.open("rb") as handle, gzip.open(target, "wb", compresslevel=6) as out:
        shutil.copyfileobj(handle, out, length=1 << 20)
    return target, size, target.stat().st_size


def transcripts(task_dir):
    """The agent's own conversation files, wherever its home was mounted."""
    found = []
    for home in ("home/.claude", "agent-storage/claude-home"):
        for root in task_dir.glob(f"**/{home}/projects"):
            found.extend(sorted(root.glob("**/*.jsonl")))
    return found


def episode_logs(task_dir):
    """One line-log per held-out episode, without the rollout beside it."""
    return sorted(path for path in task_dir.glob("evaluation/*.log")
                  if path.is_file())


def live(task_dir):
    """Whether a development is still running in this directory."""
    record = task_dir / "trial.json"
    if not record.is_file():
        return False
    try:
        pid = int(json.loads(record.read_text()).get("pid") or 0)
    except (ValueError, OSError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def condense(task_dir, out_dir, *, limit, prune):
    """Write one task's log record. Returns what it took and what it left."""
    taken, left, seen = [], [], set()
    out_dir.mkdir(parents=True, exist_ok=True)

    def take(source, target):
        if source in seen:
            return
        seen.add(source)
        try:
            landed, source_bytes, target_bytes = copy_text(source, target)
        except OSError as exc:
            left.append({"file": str(source.relative_to(task_dir)),
                         "reason": f"{type(exc).__name__}: {exc}"})
            return
        taken.append({"file": str(source.relative_to(task_dir)),
                      "as": str(landed.relative_to(out_dir)),
                      "bytes": source_bytes, "stored": target_bytes})

    for name in RECORDS + LOGS:
        for source in sorted(task_dir.glob(f"**/{name}")):
            if source.is_file() and ".venv" not in source.parts:
                take(source, out_dir / "record" / source.relative_to(task_dir))
    for name in WORKINGS:
        for source in sorted(task_dir.glob(f"**/{name}/**/*")):
            if source.is_file() and source.suffix in TEXT:
                take(source, out_dir / "record" / source.relative_to(task_dir))
    for source in transcripts(task_dir):
        take(source, out_dir / "transcript" / source.name)
    for source in episode_logs(task_dir):
        take(source, out_dir / "episodes" / source.name)

    wire = []
    for source in sorted(task_dir.glob(f"**/{WIRE}")):
        if not source.is_file():
            continue
        name = "-".join(source.relative_to(task_dir).parts[:-1][-2:]) or "trial"
        target = out_dir / "wire" / f"{name}.jsonl.gz"
        try:
            read, written = strip_wire(source, target, limit)
        except OSError as exc:
            left.append({"file": str(source.relative_to(task_dir)),
                         "reason": f"{type(exc).__name__}: {exc}"})
            continue
        row = {"file": str(source.relative_to(task_dir)),
               "as": str(target.relative_to(out_dir)),
               "bytes": read, "stored": target.stat().st_size,
               "sha256": digest(source)}
        if prune and not live(task_dir):
            source.unlink()
            row["original"] = "deleted after the stripped copy was written"
        wire.append(row)

    record = {
        "schema": "cam-baselines-logs/1",
        "source": str(task_dir),
        "written": time.time(),
        "elide_chars": limit,
        "taken": taken,
        "wire": wire,
        "left": left,
    }
    (out_dir / "logs.json").write_text(json.dumps(record, indent=1, sort_keys=True))
    return record


def studies(root):
    for method in ("rax", "aspire"):
        for study in sorted((root / "studies" / method).glob("*")):
            if (study / "development").is_dir():
                yield f"{method}/{study.name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.environ.get(
        "CAM_BASELINES_DATA", "/shared/CaM_baselines"))
    parser.add_argument("--out", default=None,
                        help="default <data>/logs")
    parser.add_argument("--studies", default="",
                        help="comma-separated method/study, default every one")
    parser.add_argument("--elide", type=int, default=512,
                        help="strings longer than this are replaced by their length")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prune", action="store_true",
                        help="delete each original RPC log once stripped")
    args = parser.parse_args()

    root = Path(args.data)
    out_root = Path(args.out) if args.out else root / "logs"
    names = [name for name in (args.studies.split(",") if args.studies
                               else studies(root)) if name]

    jobs = []
    for name in names:
        method, study = name.split("/", 1)
        development = root / "studies" / method / study / "development"
        for task_dir in sorted(development.glob("*")):
            if task_dir.is_dir():
                jobs.append((task_dir, out_root / method / study / task_dir.name))
    print(f"{len(jobs)} task developments from {len(names)} studies", flush=True)

    totals = {"tasks": 0, "bytes": 0, "stored": 0, "wire_bytes": 0, "wire_stored": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(condense, task_dir, out_dir,
                               limit=args.elide, prune=args.prune): task_dir
                   for task_dir, out_dir in jobs}
        for future in futures:
            task_dir = futures[future]
            try:
                record = future.result()
            except Exception as exc:  # one task's failure is not the sweep's
                print(f"failed {task_dir}: {type(exc).__name__}: {exc}", flush=True)
                continue
            totals["tasks"] += 1
            totals["bytes"] += sum(row["bytes"] for row in record["taken"])
            totals["stored"] += sum(row["stored"] for row in record["taken"])
            totals["wire_bytes"] += sum(row["bytes"] for row in record["wire"])
            totals["wire_stored"] += sum(row["stored"] for row in record["wire"])
            if totals["tasks"] % 25 == 0:
                print(f"  {totals['tasks']} tasks", flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "index.json").write_text(json.dumps({
        "schema": "cam-baselines-logs-index/1",
        "written": time.time(),
        "studies": sorted(names),
        "totals": totals,
    }, indent=1))
    giga = 1 << 30
    print(json.dumps({
        "tasks": totals["tasks"],
        "record_gib": round(totals["bytes"] / giga, 2),
        "record_stored_gib": round(totals["stored"] / giga, 2),
        "wire_gib": round(totals["wire_bytes"] / giga, 2),
        "wire_stored_gib": round(totals["wire_stored"] / giga, 2),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
