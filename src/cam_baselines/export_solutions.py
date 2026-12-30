"""Copy each method's frozen policies out of its studies and into the repository.

A study is run artifacts: it lives on the run filesystem, it is large, and it is
pruned. The policies inside it are neither -- an ASPIRE policy is one Python
file and a RAX policy is a directory of a few hundred kilobytes -- and they are
the part of an experiment a reader needs to see. So they are copied here, under
``solutions/baselines/<method>/<setting>/<task>/``, with the digests and the
provenance that say which run produced them, in the shape the benchmark's own
published baselines use.

What a task directory holds:

* the policy as it was evaluated. ASPIRE submits ``program.py``; RAX submits a
  bundle, and what the next development would import from it is its
  ``transfer/`` tree of ``code/`` and ``memory/``.
* ``manifest.json``: every file's sha256, the submission digest the held-out
  episodes were admitted against, the trial that produced it, the attempts it
  spent, and the held-out result the ledger holds for it.

A policy whose recorded files are not all present is copied anyway and marked
``complete: false`` with the missing names. Saying a policy is short is the
point of a manifest; leaving it out would hide it.

    export_solutions.py [--method rax] [--setting NAME] [--output solutions]
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

from cam_baselines.settings import SETTINGS

#: Where the policies land, relative to the repository root.
DEFAULT_OUTPUT = "solutions/baselines"
#: The settings worth exporting, in reading order.
ARMS = (
    "robomme_demo_only_25",
    "rmbench_demo_only_50",
    "mikasa_demo_only_250",
    "mikasa_demo_interaction_50",
    "robomemarena_demo_only_50",
    "robomemarena_demo_interaction_50",
    "robomme_plus_demo_only",
    "robomme_plus_interaction_10",
    "robomme_plus_demo_interaction_10",
    "robomme_plus_interaction_1",
    "robomme_plus_interaction_3",
    "robomme_plus_interaction_5",
    "robomme_plus_demo_interaction_1",
    "robomme_plus_demo_interaction_3",
    "robomme_plus_demo_interaction_5",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def studies_root():
    from cam_baselines.launch import study_path

    return Path(study_path("rax", "robomme_demo_only_25")).parent.parent


def preparations(method, setting_name):
    """Every directory prepared for this arm, newest name last."""
    root = studies_root() / method
    return sorted(p for p in root.glob(f"{setting_name}*")
                  if p.is_dir() and p.name.split(".")[0] == setting_name)


def scored_rows(study, task=None):
    ledger = study / "attempts.sqlite3"
    if not ledger.is_file():
        return 0
    query = ("SELECT count(*) FROM attempts WHERE purpose='evaluation' "
             "AND outcome IN ('success','fail','timeout','error')")
    try:
        connection = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True, timeout=120)
        if task is None:
            return connection.execute(query).fetchone()[0]
        return connection.execute(query + " AND task=?", (task,)).fetchone()[0]
    except sqlite3.Error:
        return 0


def submitted_here(study, method, task):
    """True where this preparation holds a frozen policy for one task."""
    development = study / "development" / task
    if method == "aspire":
        return (development / "submission" / "program.py").is_file()
    for trial in (development / "auto-research").glob("*/"):
        state = trial / "state.json"
        if not state.is_file():
            continue
        try:
            if json.loads(state.read_text()).get("submission"):
                return True
        except (OSError, json.JSONDecodeError):
            continue
    return False


def resolve(method, setting_name, task, candidates):
    """Which preparation holds this task's policy, and which holds its score.

    Resolved per task rather than per arm, because a repair re-prepares one
    task rather than a whole setting: MIKASA's 50+50 arm re-developed
    ShellGameTouch alone under a fresh preparation, so four of its five
    policies are in the first directory and the fifth is in the second. Newest
    preparation wins, which is the one a repair wrote.
    """
    policies = next((study for study in reversed(candidates)
                     if submitted_here(study, method, task)), None)
    scores = max(candidates, key=lambda study: scored_rows(study, task))
    return policies, scores


def live_study(method, setting_name):
    """Every preparation of this arm, and the one that scored the most."""
    candidates = preparations(method, setting_name)
    if not candidates:
        return None, None, -1
    scores = max(candidates, key=lambda study: scored_rows(study))
    return candidates, scores, scored_rows(scores)


def held_out(study, task):
    """This task's held-out result, straight from the ledger."""
    ledger = study / "attempts.sqlite3"
    if not ledger.is_file():
        return None
    connection = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True, timeout=120)
    row = connection.execute(
        "SELECT sum(outcome='success'), count(*) FROM attempts "
        "WHERE purpose='evaluation' AND task=? "
        "AND outcome IN ('success','fail','timeout','error')", (task,)).fetchone()
    attempts = connection.execute(
        "SELECT count(*) FROM attempts WHERE purpose!='evaluation' AND task=?",
        (task,)).fetchone()[0]
    return {"successes": int(row[0] or 0), "episodes": int(row[1] or 0),
            "counted_attempts": int(attempts or 0)}


def copy_tree(source, target, *, skip=()):
    """Copy a directory, returning each file's digest by relative path."""
    files = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        name = str(path.relative_to(source))
        if any(part in skip for part in Path(name).parts):
            continue
        #: Compiled bytecode is a build artifact of running the policy, not a
        #: part of it, and it pins the interpreter that happened to run it.
        if path.suffix == ".pyc" or "__pycache__" in path.parts:
            continue
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        files[name] = digest(path)
    return files


def export_aspire(study, task, target):
    submission = study / "development" / task / "submission"
    program = submission / "program.py"
    if not program.is_file():
        return None
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(program, target / "program.py")
    record = {}
    if (submission / "submission.json").is_file():
        record = json.loads((submission / "submission.json").read_text())
    return {
        "runtime": "python",
        "files": {"program.py": digest(program)},
        "submission_digest": record.get("sha256") or digest(program),
        "frozen_at": record.get("at"),
        "complete": True,
        "missing": [],
    }


def export_rax(study, task, target):

    trial = None
    for candidate in sorted((study / "development" / task / "auto-research").glob("*/"),
                            reverse=True):
        if (candidate / "state.json").is_file():
            trial = candidate
            break
    if trial is None:
        return None
    state = json.loads((trial / "state.json").read_text())
    record = state.get("submission")
    if not record:
        return None
    identifier = record["bundle"]
    recorded = (state.get("bundles") or {}).get(identifier, {}).get("files") or {}
    source = trial / "bundles" / identifier
    if not source.is_dir():
        return None
    #: A submitted bundle holds its policy files flat; only the bundle an
    #: adaptation exports wraps them in ``transfer/`` beside its own memory. The
    #: conversation that produced either is development evidence and stays in
    #: the study rather than coming here.
    package = source / "transfer" if (source / "transfer").is_dir() else source
    target.mkdir(parents=True, exist_ok=True)
    files = copy_tree(package, target / "policy", skip=("session",))
    missing = [name for name in recorded if not (source / name).exists()]
    return {
        "runtime": "python",
        "files": files,
        "submission_digest": record["sha256"],
        "frozen_at": record.get("at"),
        "bundle": identifier,
        "trial": trial.name,
        "complete": not missing,
        "missing": missing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", action="append", default=None)
    parser.add_argument("--setting", action="append", default=None)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()

    methods = arguments.method or ["rax", "aspire"]
    arms = arguments.setting or [name for name in ARMS if name in SETTINGS]
    output = Path(arguments.output)
    index = []
    for method in methods:
        for setting_name in arms:
            candidates, newest, scored = live_study(method, setting_name)
            if candidates is None:
                print(f"{method}/{setting_name}: no study", flush=True)
                continue
            record = json.loads((newest / "study.json").read_text())
            exported, short = 0, []
            for task in sorted(record["tasks"]):
                study, scores = resolve(method, setting_name, task, candidates)
                if study is None:
                    continue
                target = output / method / setting_name / task
                entry = (export_aspire if method == "aspire" else export_rax)(
                    study, task, target)
                if entry is None:
                    continue
                entry.update(method=method, setting=setting_name, task=task,
                             study=str(study), scored_in=str(scores),
                             held_out=held_out(scores, task))
                (target / "manifest.json").write_text(
                    json.dumps(entry, indent=2, sort_keys=True) + "\n")
                exported += 1
                if not entry["complete"]:
                    short.append(task)
            if exported:
                index.append({"method": method, "setting": setting_name,
                              "tasks": exported,
                              "preparations": [p.name for p in candidates],
                              "scored_episodes": scored, "incomplete": short})
                print(f"{method}/{setting_name}: {exported} policies"
                      + (f", {len(short)} short: {short}" if short else ""), flush=True)
    if index:
        output.mkdir(parents=True, exist_ok=True)
        (output / "index.json").write_text(json.dumps(
            {"schema": "cam-baselines-solutions/1", "arms": index},
            indent=2, sort_keys=True) + "\n")
    print(json.dumps({"arms": len(index),
                      "policies": sum(row["tasks"] for row in index)}))


if __name__ == "__main__":
    main()
