"""Prepare a study, stage its demonstrations, and start one task's development.

One study is one (method, setting) pair. Its root holds the ledger, the pinned
simulator source, the per-task clocks and the rollouts; nothing under it is ever
mounted into a method's agent.

    <data>/studies/<method>/<setting>/                  the study
    <data>/studies/<method>/<setting>/development/<task>/  that task's private directory
    <data>/demonstrations/<setting>/<task>/             the assigned episodes, read-only

The demonstration export is keyed by setting rather than by method: a setting's
assignment is the published pool's own record, so both methods receive exactly
the same episodes, and staging them once avoids copying hundreds of gigabytes
twice. The export holds only the assigned episodes -- never the pool, and never a
held-out identity.

Each task development gets its own directory and no other storage. RAX reads
``RAX_ARTIFACT_ROOT`` for the agent's workspace, its home and its trial
artifacts, so one task's development cannot see another's.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from cam.io import write

from cam_baselines import preflight
from cam_baselines.demonstrations import export_task
from cam_baselines.pools import POOLS, assigned, h5_root, pool
from cam_baselines.ledger import Study
from cam_baselines.service import Host
from cam_baselines.settings import SETTINGS, TRANSFERS, setting

METHODS = ("rax", "aspire")
#: Where this workspace keeps baseline studies and their staged demonstrations.
DATA_ROOT = Path(os.environ.get("CAM_BASELINES_DATA") or "/shared/CaM_baselines")
#: The method runtimes the host assembles (cam_baselines.runtime).
METHOD_ROOT = Path(os.environ.get("CAM_BASELINES_METHODS") or "/scratch/CaM_baselines/methods")
#: This CaM checkout, which supplies the benchmark environments.
CHECKOUT = Path(os.environ.get("CAM_BASELINES_CHECKOUT") or Path(__file__).resolve().parents[2])
#: The host-side Anthropic-compatible endpoint (cam_baselines.bedrock_shim).
RELAY_URL = os.environ.get("CAM_BASELINES_RELAY") or "http://127.0.0.1:17900"
RELAY_TOKEN_FILE = Path(
    os.environ.get("CAM_BASELINES_RELAY_TOKEN") or "/scratch/CaM_baselines/secrets/relay-token"
)
#: RAX's registry name per benchmark.
RAX_BENCHMARKS = {
    "robomme": "cam_robomme",
    "robomme_plus": "cam_robomme_plus",
    "mikasa_robo": "cam_mikasa",
    "robomemarena": "cam_robomemarena",
    "rmbench": "cam_rmbench",
}
#: ASPIRE's own registry name per benchmark. Both methods now register
#: RoboMME-Plus under the same name, each in its own catalog: the adaptation
#: settings develop in it, so it needs a registry entry of its own rather than
#: the frozen RoboMME trial configuration the zero-shot arm reused.
ASPIRE_BENCHMARKS = {**RAX_BENCHMARKS, "robomme_plus": "cam_robomme_plus"}


#: A harness, prompt or configuration change needs a fresh preparation rather
#: than an edit to a prepared snapshot, and the arm it replaces has to stay
#: readable beside it. Setting this names the new preparation; the setting's own
#: identity, assignment and staged demonstrations are unchanged, so the two
#: studies differ only in the snapshot they froze.
REVISION = os.environ.get("CAM_BASELINES_REVISION", "")


def study_path(method, setting_name, *, revision=None):
    revision = REVISION if revision is None else revision
    directory = f"{setting_name}.{revision}" if revision else setting_name
    return DATA_ROOT / "studies" / method / directory


def staged_path(setting_name):
    """Where this setting's assigned demonstrations are staged.

    Keyed by the published pool, not by the setting: RoboMemArena's demo-only and
    demo-plus-interaction settings assign the same 50 episodes from the same
    pool, so they share one export of a quarter of a terabyte rather than each
    taking their own copy.
    """
    return DATA_ROOT / "demonstrations" / POOLS[setting_name][0]


def development_path(method, setting_name, task):
    return study_path(method, setting_name) / "development" / task


def frozen_source(setting_name):
    """The setting whose frozen programs this one runs.

    A development setting runs its own. A transfer setting runs another's,
    unchanged: the bytes, the digest and the runtime all come from there, while
    the ledger, the held-out split and the artifacts are this study's own.
    """
    return setting(setting_name).get("transfer_from") or setting_name


def frozen_source_study(setting_name, *, method):
    """The study a transfer setting takes its frozen programs from.

    Not simply ``study_path`` of the source setting: where a method's scored
    arm is a revision rather than the base preparation, the transfer has to
    name that revision, and it must not inherit the revision of the transfer
    study being prepared now.
    """
    source = frozen_source(setting_name)
    revision = (setting(setting_name).get("transfer_revision") or {}).get(method, "")
    return study_path(method, source, revision=revision)


def source_study(setting_name, *, method):
    """The study whose frozen programs this setting's development starts from.

    The base preparation of that setting by default, never a revision of it: a
    revision re-runs the same frozen programs on repaired infrastructure, and
    the development -- the workspace, the notes and the trial an adaptation
    continues -- lives in the preparation that did the developing.

    A setting may name a different preparation per method through
    ``initialize_revision``. One does: RAX's budget arms, whose source trials in
    the base preparation no longer carry the array files their bundles recorded
    (archive/infrastructure/20261230T1330Z_bundle-media-pruning-loss), so RAX
    cannot import them and they were developed again.
    """
    entry = setting(setting_name)
    source = entry.get("initialize_from")
    if not source:
        raise ValueError(f"{setting_name} initializes from nothing")
    revision = (entry.get("initialize_revision") or {}).get(method, "")
    return study_path(method, source, revision=revision)


def adaptation_source(setting_name, task, *, method="rax"):
    """RAX's source trial for one task of an adaptation setting, or ``None``.

    ``None`` where the setting develops from nothing, and where the plan starts
    this particular task from a blank policy: RoboMME has no MoveCube program
    to carry into RoboMME-Plus, so that task develops from nothing even here.
    """
    from cam_baselines.settings import blank_policy_tasks

    entry = setting(setting_name)
    if method != "rax" or not entry.get("initialize_from"):
        return None
    if task in blank_policy_tasks(setting_name):
        return None
    source = setting(setting_name)["initialize_from"]
    trials = sorted(
        (Path(source_study(setting_name, method=method)) / "development" / task
         / "auto-research").glob("*/")
    )
    if not trials:
        raise FileNotFoundError(f"{task}: {source} has no trial to continue")
    return trials[-1]


# -- preparation ---------------------------------------------------------


def prepare(method, setting_name, *, test_episodes=None, clock_seconds=None):
    """Create the study for one (method, setting), then check it."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    entry = setting(setting_name)
    root = study_path(method, setting_name)
    if (root / "study.json").exists():
        host = Host(root)
    else:
        demonstrations = {task: assigned(setting_name, task) for task in entry["tasks"]}
        host = Host.prepare(root, method=method, setting_name=setting_name,
                            demonstrations=demonstrations, test_episodes=test_episodes,
                            clock_seconds=clock_seconds)
    if entry.get("initialize_from"):
        record_initialization(method, setting_name)
    preflight.check(root, expected_setting=setting_name, expected_method=method)
    return host


def record_initialization(method, setting_name):
    """Write what each task's development starts from, before any of it runs.

    An adaptation setting starts from the method's own frozen program for the
    regular benchmark, and from nothing for the tasks the plan says start blank.
    Recording it here, at preparation, is what makes the starting point a fact
    of the study rather than a choice made later: a development that began from
    something else would disagree with this file.
    """
    from cam_baselines.settings import blank_policy_tasks

    entry = setting(setting_name)
    blank = blank_policy_tasks(setting_name)
    tasks = {}
    for task in entry["tasks"]:
        if task in blank:
            tasks[task] = {"initial": None,
                           "reason": "the plan starts this task from a blank policy"}
        elif method == "rax":
            trial = adaptation_source(setting_name, task, method=method)
            state = json.loads((Path(trial) / "state.json").read_text())
            submission = state.get("submission") or {}
            tasks[task] = {"initial": str(trial), "kind": "trial",
                           "bundle": submission.get("bundle"),
                           "sha256": submission.get("sha256")}
        else:
            program = initial_program(setting_name, task, method=method)
            tasks[task] = {"initial": program["program"], "kind": "program",
                           "sha256": program["sha256"]}
    write(study_path(method, setting_name) / "initialization.json", {
        "schema": "cam-baselines-initialization/1",
        "method": method,
        "setting": setting_name,
        "initialize_from": entry["initialize_from"],
        "source_study": str(source_study(setting_name, method=method)),
        "blank_policy_tasks": sorted(blank),
        "prepared": time.time(),
        "tasks": tasks,
    })


def transfer_prepare(method, setting_name):
    """Create a transfer study and seal every task at the source's frozen digest.

    A transfer study develops nothing. It assigns no demonstrations and no
    attempts, so the only thing it can do is re-run bytes that are already
    frozen somewhere else, on a held-out split those bytes never saw. Sealing
    here rather than on the first episode is deliberate: the digest is not this
    study's to choose, and a transfer whose source never froze must fail before
    an episode runs rather than seal itself at whatever arrives first.
    """
    entry = setting(setting_name)
    source_setting = frozen_source(setting_name)
    if source_setting == setting_name:
        raise ValueError(f"{setting_name} is not a transfer setting")
    root = study_path(method, setting_name)
    if (root / "study.json").exists():
        host = Host(root)
    else:
        host = Host.prepare(
            root, method=method, setting_name=setting_name,
            demonstrations={task: [] for task in entry["tasks"]},
        )
    frozen = {}
    source_root = frozen_source_study(setting_name, method=method)
    for task in entry["tasks"]:
        if method == "rax":
            record = submitted(source_setting, task, method=method, study=source_root)
            digest, where = record["sha256"], record.get("bundle")
        else:
            record = aspire_submission(source_setting, task, method=method, study=source_root)
            digest, where = record["sha256"], record.get("program")
        source_seal = Study(source_root).sealed(task)
        if not source_seal:
            raise RuntimeError(f"{task}: {source_setting} never froze; nothing to transfer")
        if str(source_seal["digest"]) != str(digest):
            raise RuntimeError(
                f"{task}: the submission's digest does not match {source_setting}'s seal"
            )
        here = host.study.sealed(task)
        if not here:
            host.study.seal(task, digest)
        elif str(here["digest"]) != str(digest):
            raise RuntimeError(f"{task}: already frozen at another digest")
        frozen[task] = {"digest": digest, "artifact": where,
                        "runtime": record.get("runtime")}
    write(root / "transfer.json", {
        "method": method,
        "setting": setting_name,
        "source_setting": source_setting,
        "source_study": str(source_root),
        "held_out_split": host.held_out_split,
        "prepared": time.time(),
        "tasks": frozen,
    })
    preflight.check(root, expected_setting=setting_name, expected_method=method)
    return host


def stage(setting_name, *, tasks=None, images=True, stride=1):
    """Export each task's assigned demonstrations once, for both methods.

    The export is read-only and recorded with the hash of every file, so a
    later study can be checked against it rather than copied again.
    """
    entry = setting(setting_name)
    target = staged_path(setting_name)
    target.mkdir(parents=True, exist_ok=True)
    # Any prepared study of this setting carries the assignment; they agree by
    # construction, and prepare() refuses one that does not.
    hosts = [Host(study_path(m, setting_name)) for m in METHODS
             if (study_path(m, setting_name) / "study.json").exists()]
    if not hosts:
        raise RuntimeError(f"Prepare a study for {setting_name} before staging it")
    directory, _ = pool(setting_name)
    source = h5_root(setting_name)
    staged = {}
    for task in tasks or entry["tasks"]:
        expected = [int(v) for v in assigned(setting_name, task)]
        for host in hosts:
            if [int(v) for v in host.study.task(task)["demonstrations"]] != expected:
                raise ValueError(f"{task}: studies disagree about the assignment")
        directory = target / task
        if (directory / "manifest.json").is_file():
            staged[task] = json.loads((directory / "manifest.json").read_text())
            continue
        if directory.exists():
            shutil.rmtree(directory)
        staged[task] = export_task(hosts[0].study, task, source, directory,
                                   images=images, stride=stride)
        for path in directory.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
    write(target / "manifest.json", {
        "schema": "cam-baselines-staged/1",
        "setting": setting_name,
        "pool": str(directory),
        "staged": time.time(),
        "tasks": {task: {"demonstrations": manifest["demonstration_count"],
                         "images": manifest["image_count"],
                         "h5_sha256": manifest["h5_sha256"]}
                  for task, manifest in staged.items()},
    })
    return staged


# -- RAX -----------------------------------------------------------------


def rax_runtime(setting_name, task, *, method="rax", runtime=None):
    """The assembled RAX tree one task runs against.

    The tree a development already started on, then an explicit choice, then the
    standing assembly. An overlay change needs a fresh assembly beside the old
    one, and a run that has begun must not move onto different bytes part way:
    its trial configuration, its bundles and its results all name this tree.
    """
    if runtime:
        return Path(runtime)
    record = development_path(method, setting_name, task) / "trial.json"
    if record.is_file():
        named = Path(json.loads(record.read_text()).get("runtime", ""))
        if (named / "runtime_source_manifest.json").is_file():
            return named
    named = os.environ.get("CAM_BASELINES_RAX_RUNTIME")
    return Path(named) if named else METHOD_ROOT / "rax/runtime"


def rax_environment(setting_name, task, *, method="rax", staged_setting=None, runtime=None):
    """The host environment one RAX task development runs in.

    ``staged_setting`` names where the demonstrations live, which is the setting
    itself except in a transfer run: there the frozen bundle was developed
    against another setting's pool, and a transfer study stages none of its own.
    """
    study = study_path(method, setting_name)
    artifacts = development_path(method, setting_name, task)
    artifacts.mkdir(parents=True, exist_ok=True)
    runtime = rax_runtime(setting_name, task, method=method, runtime=runtime)
    environment = dict(os.environ)
    environment.update(
        CAM_BASELINES_STUDY=str(study),
        CAM_BASELINES_STAGED=str(staged_path(staged_setting or setting_name)),
        CAM_BASELINES_CHECKOUT=str(CHECKOUT),
        RAX_ARTIFACT_ROOT=str(artifacts),
        # The host environment is assembled beside the runtime, and every cache
        # this task writes belongs in its own directory: the runtime tree is
        # hashed, so nothing may be written inside it.
        RAX_HOST_ENV_ROOT=str(METHOD_ROOT / "rax/hostenv"),
        RAX_RUNTIME_ROOT=str(artifacts),
        HF_HOME=str(artifacts / "huggingface-cache"),
        PIP_CACHE_DIR=str(artifacts / "pip-cache"),
        XDG_CACHE_HOME=str(artifacts / "xdg-cache"),
        XDG_RUNTIME_DIR=str(artifacts / "xdg-runtime"),
        PYTHONPATH=os.pathsep.join([str(runtime), str(CHECKOUT / "src")]),
        PYTHONDONTWRITEBYTECODE="1",
        # The standalone agent CLI binaries, which the container needs natively.
        PATH=os.pathsep.join([str(Path.home() / ".local/bin"),
                              os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")]),
    )
    if setting(setting_name).get("initialize_from"):
        # An adaptation continues a trial this method finished on the regular
        # benchmark, which is a separate run beside this one rather than inside
        # it. The harness reads a source only from a root the operator declares;
        # this method's own studies directory is the narrowest root holding both,
        # and it admits nothing outside this method's own work.
        environment["RAX_ADAPTATION_ROOT"] = str(study_path(method, setting_name).parent)
    for name in ("huggingface-cache", "pip-cache", "xdg-cache", "xdg-runtime"):
        (artifacts / name).mkdir(parents=True, exist_ok=True)
    (artifacts / "xdg-runtime").chmod(0o700)
    # The agent's own model never comes from the operator's shell.
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                "CLAUDE_CODE_USE_BEDROCK", "ANTHROPIC_MODEL"):
        environment.pop(key, None)
    return environment


def rax_configure(setting_name, task, *, gpu, method="rax", workspace_gib=256, runtime=None):
    """Write one trial configuration with RAX's own operator script."""
    host = Host(study_path(method, setting_name))
    entry = host.study.task(task)
    benchmark = RAX_BENCHMARKS[host.benchmark]
    runtime = rax_runtime(setting_name, task, method=method, runtime=runtime)
    argv = [
        str(METHOD_ROOT / "rax/hostenv/bin/python"), "scripts/configure_auto_research.py",
        "--benchmark", benchmark, "--task", task,
        "--agent-cli", "claude", "--agent-provider", "custom", "--agent-effort", "high",
        "--task-rules", "public", "--external-perception", "off",
        "--observation-profile", "rgbd",
        "--episodes", str(int(entry["attempts"])),
        "--exploration-collection", "0",
        "--expert-demonstrations", str(granted_demonstrations(host, task)),
        "--expert-content", "full",
        "--demonstration-context", "none",
        "--agent-formal", "off",
        "--formal-episodes", str(len(entry["test_episodes"])),
        "--formal-eval-seed", "1",
        "--formal-seed", "0",
        "--sim-gpu", str(gpu),
        "--workspace-gib", str(workspace_gib),
        "--episode-reviews", "off",
    ]
    source = adaptation_source(setting_name, task, method=method)
    if source:
        # RAX's own second stage: the agent continues in a new environment from
        # the trial it finished on the regular benchmark, carrying its code and
        # notes and a compacted summary of its earlier conversation. Nothing
        # from that trial's held-out evaluation is readable here, and the source
        # is this method's own work on the public regular benchmark.
        argv += ["--adaptation-source", str(source), "--adaptation-context", "compact"]
    environment = rax_environment(setting_name, task, method=method, runtime=runtime)
    result = subprocess.run(argv, cwd=runtime, env=environment, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"configure_auto_research failed:\n{result.stderr[-4000:]}")
    configuration = Path(result.stdout.strip().splitlines()[-1])
    assert_trial(configuration, host, task)
    return configuration


def assert_trial(configuration, host, task):
    """The trial really is this setting: demonstrations, budget and effort.

    The adapter's own hooks check what a benchmark can see. These are the
    operator's choices -- the ones a configuration could express differently
    and still be a valid RAX trial.
    """
    record = json.loads(Path(configuration).read_text())
    entry = host.study.task(task)
    expected = {
        "task": task,
        "agent_cli": "claude",
        "agent_effort": "high",
        "task_rules": "public",
        "agent_formal": False,
        "external_perception": False,
        "expert_demonstrations": granted_demonstrations(host, task),
        "expert_content": "full",
        "demonstration_context": "none",
        "formal_episodes": len(entry["test_episodes"]),
    }
    wrong = {key: (record.get(key), value) for key, value in expected.items()
             if record.get(key) != value}
    if wrong:
        raise ValueError(f"{task}: the trial configuration does not match the setting: {wrong}")
    if len(record["exploration_seeds"]) != int(entry["attempts"]):
        raise ValueError(f"{task}: the trial does not use the whole attempt budget")
    if list(record["exploration_seeds"]) != scheduled_identities(entry):
        raise ValueError(f"{task}: exploration does not follow the assigned identities")
    return record


def scheduled_identities(entry):
    """The identities this task's attempts play, in the order the ledger hands them out.

    One per assigned identity in assigned order, and where the setting grants
    more attempts than it assigns identities -- RoboMME-Plus's ten over three --
    the assignment cycles, which is that benchmark's published protocol.
    """
    from cam_baselines.ledger import next_identity

    assigned = [int(v) for v in entry["demonstrations"]]
    if not assigned:
        return []
    return [next_identity(assigned, used) for used in range(int(entry["attempts"]))]


def granted_demonstrations(host, task):
    """How many demonstration recordings this study hands the method for a task.

    The assignment and the grant are the same thing in every setting but one:
    an interaction-only setting assigns the identities its attempts play and
    grants no recording of them.
    """
    if not host.record.get("demonstration_recordings", True):
        return 0
    return len(host.study.task(task)["demonstrations"])


def rax_command(configuration, *, model=None):
    """The command that runs a configured trial against the pinned model."""
    from cam_baselines.service import _CODING

    return [
        str(METHOD_ROOT / "rax/hostenv/bin/python"), "-m", "harness.codex_cli.auto_research",
        "--config", str(configuration), "--non-interactive",
        "--claude-model", model or f"us.anthropic.{_CODING['model']}",
        "--claude-base-url", RELAY_URL,
        "--claude-key-file", str(RELAY_TOKEN_FILE),
    ]


def rax_development(setting_name, task, *, gpu, method="rax", wait=False, runtime=None):
    """Configure and start one task development; returns the running process."""
    runtime = rax_runtime(setting_name, task, method=method, runtime=runtime)
    configuration = rax_configure(setting_name, task, gpu=gpu, method=method, runtime=runtime)
    environment = rax_environment(setting_name, task, method=method, runtime=runtime)
    log = Path(configuration).parent / "agent.log"
    command = rax_command(configuration)
    with log.open("a") as stream:
        child = subprocess.Popen(command, cwd=runtime, env=environment,
                                 stdout=stream, stderr=subprocess.STDOUT)
    source = adaptation_source(setting_name, task, method=method)
    write(development_path(method, setting_name, task) / "trial.json", {
        "method": method, "setting": setting_name, "task": task, "gpu": gpu,
        "configuration": str(configuration), "log": str(log), "pid": child.pid,
        "runtime": str(runtime),
        "runtime_revision": json.loads(
            (runtime / "runtime_source_manifest.json").read_text())["revision"],
        "adaptation_source": str(source) if source else None,
        "command": command, "started": time.time(),
    })
    if wait:
        return child.wait()
    return child


def latest_trial(setting_name, task, *, method="rax", study=None):
    """The task's current trial directory (archived attempts are elsewhere).

    ``study`` names the study root explicitly, for a reader that must not take
    the ambient revision: a transfer study prepared under its own revision
    still reads its source's submission from where that source actually is.
    """
    root = Path(study) if study else study_path(method, setting_name)
    trials = sorted((root / "development" / task / "auto-research").glob("*/"))
    if not trials:
        raise FileNotFoundError(f"{task}: no trial has been configured")
    return trials[-1]


def submitted(setting_name, task, *, method="rax", study=None):
    """The frozen bundle this task submitted, with the digest it was frozen at."""
    state = json.loads(
        (latest_trial(setting_name, task, method=method, study=study) / "state.json").read_text())
    record = state.get("submission")
    if not record:
        raise RuntimeError(f"{task}: the development submitted no bundle")
    return record


def rax_fill(setting_name, task, *, method="rax", concurrency=8, episodes=None,
             runtime=None):
    """Run the held-out episodes a task still has no record of, one per process.

    Neither of the method's own collection paths can finish an interrupted one.
    Its in-trial batch marks a layout it could not start as resolved and never
    retries it, and a fresh operator batch refuses to reuse an output directory,
    so a collection that stopped part way stays part way. This drives the
    session's single-episode evaluator - the same worker both of those spawn -
    for exactly the identities the ledger has no attempt for, which makes the
    collection resumable and keeps it at one attempt per identity.

    No model is reachable, and the digest every episode carries is the one the
    submitted bundle was frozen at.
    """
    study = study_path(method, setting_name)
    host = Host(study)
    entry = host.study.task(task)
    source_setting = frozen_source(setting_name)
    submission = submitted(source_setting, task, method=method)
    digest = submission["sha256"]
    frozen = host.study.sealed(task)
    if not frozen:
        host.study.seal(task, digest)
    elif frozen["digest"] != digest:
        raise ValueError(f"{task} is frozen at {frozen['digest'][:12]}, not {digest[:12]}")
    wanted = [int(v) for v in entry["test_episodes"]]
    if episodes:
        wanted = wanted[:episodes]
    recorded = {int(row["identity"]) for row in host.study.attempts(task)
                if row["purpose"] == "evaluation"}
    missing = [identity for identity in wanted if identity not in recorded]
    trial = latest_trial(source_setting, task, method=method)
    root = development_path(method, setting_name, task) / "evaluation"
    root.mkdir(parents=True, exist_ok=True)
    runtime = rax_runtime(source_setting, task, method=method, runtime=runtime)
    environment = rax_environment(setting_name, task, method=method,
                                  staged_setting=source_setting, runtime=runtime)
    if source_setting != setting_name:
        # See rax_evaluation: a transfer reads a configuration written in
        # the source study and writes episodes into this one.
        environment["RAX_ARTIFACT_ROOT"] = str(study_path(method, setting_name).parent)
    environment.update(CAM_BASELINES_PURPOSE="evaluation", CAM_BASELINES_PROGRAM_DIGEST=digest)
    running, started = {}, []
    log = root.parent / "evaluation.log"
    with log.open("a") as stream:
        while missing or running:
            while missing and len(running) < concurrency:
                identity = missing.pop(0)
                output = root / f"layout-{identity:03d}"
                if output.exists():
                    # A directory with no ledger row is a launch that died before
                    # it reserved. Keep it; the episode goes beside it.
                    output = root / f"layout-{identity:03d}.{int(time.time())}"
                command = [
                    str(METHOD_ROOT / "rax/hostenv/bin/python"), "-m", "services.controller.batch",
                    "--source-session", str(trial), "--bundle", submission["bundle"],
                    "--output", str(output), "--episodes", "1",
                    "--eval-seed", "1", "--first-layout", str(identity),
                ]
                child = subprocess.Popen(command, cwd=runtime,
                                         env=environment, stdout=stream,
                                         stderr=subprocess.STDOUT)
                running[child] = identity
                started.append(identity)
            for child in list(running):
                if child.poll() is not None:
                    del running[child]
            if running:
                time.sleep(5)
    scored = {int(row["identity"]) for row in host.study.attempts(task)
              if row["purpose"] == "evaluation" and row["outcome"]}
    return {"task": task, "launched": len(started),
            "scored": len(scored & set(wanted)), "expected": len(wanted)}


def rax_evaluation(setting_name, task, *, method="rax", workers=5, episodes=None,
                   wait=False, runtime=None):
    """Freeze the task and run its held-out episodes. No model is reachable.

    RAX's own post-hoc operator batch does the running: it reuses the session's
    single-episode evaluator in worker processes and holds no provider
    credential. The ledger's seal is what makes the held-out collection openable
    at all, and it carries the digest the bundle was frozen at.
    """
    host = Host(study_path(method, setting_name))
    entry = host.study.task(task)
    source_setting = frozen_source(setting_name)
    submission = submitted(source_setting, task, method=method)
    digest = submission["sha256"]
    frozen = host.study.sealed(task)
    if not frozen:
        host.study.seal(task, digest)
    elif frozen["digest"] != digest:
        raise ValueError(f"{task} is frozen at {frozen['digest'][:12]}, not {digest[:12]}")
    trial = latest_trial(source_setting, task, method=method)
    output = development_path(method, setting_name, task) / "evaluation"
    runtime = rax_runtime(source_setting, task, method=method, runtime=runtime)
    environment = rax_environment(setting_name, task, method=method,
                                  staged_setting=source_setting, runtime=runtime)
    environment.update(CAM_BASELINES_PURPOSE="evaluation", CAM_BASELINES_PROGRAM_DIGEST=digest)
    if source_setting != setting_name:
        # A transfer run reads a trial configuration written in the source
        # study and writes its episodes into this one, so RAX's artifact root
        # has to span both. Widening it to this method's studies directory is
        # the narrowest root that contains the pair; it still admits nothing
        # outside the method's own data.
        environment["RAX_ARTIFACT_ROOT"] = str(study_path(method, setting_name).parent)
    command = [
        str(METHOD_ROOT / "rax/hostenv/bin/python"), "-m", "services.controller.parallel_batch",
        "--source-session", str(trial), "--bundle", submission["bundle"],
        "--episodes", str(episodes or len(entry["test_episodes"])),
        "--eval-seed", "1", "--output", str(output), "--workers", str(workers),
    ]
    log = output.parent / "evaluation.log"
    output.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        child = subprocess.Popen(command, cwd=runtime, env=environment,
                                 stdout=stream, stderr=subprocess.STDOUT)
    write(development_path(method, setting_name, task) / "evaluation.json", {
        "method": method, "setting": setting_name, "task": task,
        "bundle": submission["bundle"], "digest": digest, "workers": workers,
        "output": str(output), "log": str(log), "pid": child.pid,
        "command": command, "started": time.time(),
    })
    if wait:
        return child.wait()
    return child


# -- ASPIRE --------------------------------------------------------------
#
# ASPIRE ships no agent loop for a simulated benchmark. Upstream drives its
# Code-as-Policy campaigns from a coding agent working in a task directory: it
# reads the API reference and the method's shared skill library, writes a
# program, runs it with ``cap-harness run``, reads the run directory, writes the
# next version, and hands over the one it selected. These functions build that
# task directory against a Robot Memory study and start that agent on it.
#
# What differs from upstream's own campaign is the budget and the layouts. A
# counted attempt here spends from the setting's per-task budget and uses an
# assigned reset identity the host chooses; a setting with no attempts has no
# rollouts at all, and the program is written from the demonstrations. Upstream's
# curriculum, its cross-task skill promotion and its verifier stage are not run:
# each task develops alone, as each task did for the other method, so no task's
# result carries another task's work.


#: The description of the robot each benchmark publishes, for the task brief.
ASPIRE_ROBOTS = {
    "robomme": "a single arm with a parallel-jaw gripper",
    "robomme_plus": "a single arm with a parallel-jaw gripper",
    "mikasa_robo": "a single arm with a parallel-jaw gripper",
    "robomemarena": "a single arm with a parallel-jaw gripper",
    "rmbench": "two six-joint arms, each with a parallel-jaw gripper",
}
#: The provider services a program may reach, by port.
ASPIRE_PORTS = "8114 8115 8116 8118"

#: The brief's account of the assigned demonstrations, where there are any.
DEMONSTRATIONS_SECTION = """## The Demonstrations

`experts/` holds this task's {demonstrations} assigned episodes, read-only:

  - `manifest.json` — the episode indices and their lengths.
  - `frames/episode_<NNNN>/` — PNG frames in order, named
    `frame_<position>_step<index>_<phase>_<camera>.png`. `phase` is `demo` for a frame of
    the benchmark's own conditioning video and `exec` for an execution frame. Read them;
    they are images and you can look at them directly.
  - `task.h5` — the same episodes as arrays: every step's observation fields and the
    expert action. One group per episode, named `episode_<NNNN>`.

They are the only record of what a successful episode of this task looks like. Read them
before writing code, and read them again when a failure mode makes no sense. You may
analyse them with any tool in your workspace — this restriction is on the *program*, not on
your analysis. You may not copy a pose, a pixel or a dimension out of them into the
program; derive those at runtime through perception, as the provenance rule above requires.
"""

#: And where there are none: an interaction-only setting.
NO_DEMONSTRATIONS_SECTION = """## No Demonstrations

This setting provides no demonstrations: there is no `experts/` directory and no recording
of a successful episode. What you learn about the task comes from the episode instruction,
the observations and the attempts you spend.
"""

#: What the brief says about a program carried in from the regular benchmark.
INHERITANCE = """
## What You Start From

`code/v00_inherited.py` is the program you submitted for the regular {source} version of
this task (sha256 `{digest}`). This benchmark is the same task family with the benchmark's
own perceptual and mechanism variations, so parts of it will still hold and parts will not.
Start from it: read it first, decide what the variations break, and keep every version you
write as a new numbered file beside it. Submit whichever version you expect to generalize,
including `code/v00_inherited.py` unchanged if that is your judgement.
"""


def aspire_runtime():
    """The assembled ASPIRE tree these developments execute.

    A timestamped assembly, not the one the provider services were started from:
    an overlay change needs a fresh preparation, and the tree an arm ran against
    has to stay readable beside the next one.
    """
    root = METHOD_ROOT / "aspire"
    named = os.environ.get("CAM_BASELINES_ASPIRE_RUNTIME")
    if named:
        return Path(named)
    trees = sorted(root.glob("runtime_*"))
    if not trees:
        raise FileNotFoundError(f"No assembled ASPIRE runtime under {root}")
    return trees[-1]


def aspire_task_runtime(setting_name, task, *, method="aspire"):
    """The tree this task is already developing against, or the current one.

    A task keeps the runtime its workspace was built with. Assembling a newer
    tree beside it -- which an overlay change requires -- must not move a
    development that is already running onto different bytes, and a held-out
    batch must execute the tree its program was developed and frozen against.
    """
    for name in ("submission.json", "workspace.json"):
        record = development_path(method, setting_name, task) / name
        if record.is_file():
            named = Path(json.loads(record.read_text()).get("runtime", ""))
            if (named / "runtime_source_manifest.json").is_file():
                return named
    return aspire_runtime()


def aspire_spec(benchmark):
    runtime = str(aspire_runtime() / "src")
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    from cap_harness.cam_bench.catalog import spec

    return spec(ASPIRE_BENCHMARKS[benchmark])


def aspire_workspace_path(setting_name, task, *, method="aspire"):
    return development_path(method, setting_name, task) / "workspace"


def aspire_environment(setting_name, task, *, gpu, method="aspire", runtime=None):
    """The host environment one ASPIRE task development runs in."""
    artifacts = development_path(method, setting_name, task)
    artifacts.mkdir(parents=True, exist_ok=True)
    runtime = Path(runtime) if runtime else aspire_task_runtime(setting_name, task, method=method)
    environment = dict(os.environ)
    environment.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONPATH=os.pathsep.join([str(runtime / "src"), str(CHECKOUT / "src")]),
        PYTHONDONTWRITEBYTECODE="1",
        # Text this pipeline reads and writes is UTF-8, whatever locale the
        # shell that started the driver happened to carry. Inheriting it meant a
        # program whose first comment held an em dash could fail to decode on
        # one launch and load on the next.
        PYTHONUTF8="1",
        LANG="C.UTF-8",
        LC_ALL="C.UTF-8",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        CAM_BASELINES_POOLS=os.environ.get(
            "CAM_BASELINES_POOLS", "/scratch/hongzefu/cam_baselines/data/demos"),
        # Every cache this task writes belongs in its own directory; the runtime
        # tree is hashed, so nothing may be written inside it.
        HOME=str(artifacts / "home"),
        XDG_CACHE_HOME=str(artifacts / "xdg-cache"),
        XDG_CONFIG_HOME=str(artifacts / "xdg-config"),
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
        PATH=os.pathsep.join([str(Path.home() / ".local/bin"),
                              os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")]),
    )
    for name in ("home", "xdg-cache", "xdg-config"):
        (artifacts / name).mkdir(parents=True, exist_ok=True)
    # The agent's own model comes from the host relay, never the operator's shell.
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                "CLAUDE_CODE_USE_BEDROCK", "ANTHROPIC_MODEL", "AWS_PROFILE"):
        environment.pop(key, None)
    environment.update(
        ANTHROPIC_BASE_URL=RELAY_URL,
        ANTHROPIC_AUTH_TOKEN=RELAY_TOKEN_FILE.read_text().strip(),
    )
    return environment


def initial_program(setting_name, task, *, method="aspire"):
    """The frozen program this task's development starts from, or ``None``.

    ASPIRE's unit is one program file, so an adaptation starts from the file
    the method submitted for the regular benchmark. ``None`` where the setting
    develops from nothing, and where the plan starts this task from a blank
    policy: RoboMME has no MoveCube program to carry into RoboMME-Plus.
    """
    from cam_baselines.settings import blank_policy_tasks

    entry = setting(setting_name)
    if not entry.get("initialize_from") or task in blank_policy_tasks(setting_name):
        return None
    record = (Path(source_study(setting_name, method=method))
              / "development" / task / "submission.json")
    if not record.is_file():
        raise FileNotFoundError(
            f"{task}: {entry['initialize_from']} has no submitted program to start from"
        )
    return json.loads(record.read_text())


def aspire_inheritance(setting_name, task, *, method="aspire"):
    """The brief's paragraph about the program this development starts from."""
    record = initial_program(setting_name, task, method=method)
    if not record:
        return ""
    return INHERITANCE.format(
        source=aspire_spec(setting(record["setting"])["benchmark"]).label,
        digest=record["sha256"][:12],
    )


def aspire_brief(setting_name, task, *, gpu, method="aspire"):
    """Fill the shared task brief for one task.

    One template serves every benchmark: what changes is the published interface
    -- cameras, control rate, native command, extension tools -- and the
    setting's own budget. Nothing task-specific beyond the name is in it.
    """
    host = Host(study_path(method, setting_name))
    entry = host.study.task(task)
    specification = aspire_spec(host.benchmark)
    attempts = int(entry["attempts"])
    demonstrations = granted_demonstrations(host, task)
    profile = [
        f"- Arms: {', '.join(specification.arms)}; "
        f"{specification.joint_dimension} joints each, commanded as an absolute "
        "joint-position target with a normalized gripper.",
        f"- Cameras: {', '.join(specification.cameras)}; default "
        f"`{specification.default_camera}`; RGB with aligned depth and calibration.",
        f"- Control: {specification.control_hz:g} Hz; at most "
        f"{int(entry['step_limit'])} native control steps per episode.",
        f"- Native action: {specification.native}. The adapter converts the joint "
        "command you issue into that, through the same pinned kinematic model the "
        "IK provider solves against.",
        "- Gripper: 0 closed, 1 open. "
        + ("An intermediate width is a state the robot can hold."
           if specification.holds_intermediate
           else "The actuator holds only its two endpoints, so an intermediate "
                "width is not a state you can command."),
    ]
    if specification.command == "delta_normalized":
        profile.append(
            "- One native step covers only part of a commanded offset: repeat the "
            "command, or use trajectory execution, to converge."
        )
    if specification.dual:
        profile += [
            "- Two arms: `primary` is the station's left arm, `secondary` its right. "
            "An arm you do not name in an action holds its last commanded pose, which "
            "is also this benchmark's own starter action.",
            "- Poses are in the `world` frame, which is the frame this benchmark "
            "publishes its end-effector sensors and camera calibration in; there is no "
            "separate robot base frame to convert through.",
            "- IK and forward kinematics come from the robot model this benchmark "
            "publishes, because the harness's pinned Panda description cannot represent "
            "a six-joint arm. `solve_ik` reaches it by default. cuRobo has no "
            "configuration for this station, so `MotionStrategy(trajectory_planner="
            "\"curobo\")` and `pose_planner=\"curobo-integrated\"` report that the "
            "backend is not configured; plan transits with interpolation and staging.",
        ]
    conditioning = ""
    if specification.conditioning_video:
        conditioning = (
            "\nThis benchmark shows a conditioning video before execution: the reset "
            "sequence's frames come first and end with the first execution observation. "
            f"Read them in order, through `{specification.name}.get_conditioning_video()`.\n"
        )
    if attempts == 0:
        budget = (
            "This setting has zero simulator attempts. Develop the program from the "
            "demonstrations alone and submit it without a rehearsal; `bin/episode` will "
            "refuse every call."
        )
    else:
        budget = (
            "Every episode you run consumes the same per-task budget -- a probe, a "
            "sweep and a rehearsal all count the same -- and the attempts use the "
            "assigned episode identities in order."
        )
    if demonstrations:
        experts_line = (
            f"  experts/           the {demonstrations} assigned demonstrations, read-only")
        demonstrations_section = DEMONSTRATIONS_SECTION.format(
            demonstrations=demonstrations)
    else:
        #: An interaction-only setting hands over no recording, so the brief
        #: neither promises one nor describes a directory that is not there.
        experts_line = ""
        demonstrations_section = NO_DEMONSTRATIONS_SECTION
    template = (Path(__file__).parent / "prompts/aspire_task.md").read_text()
    return template.format(
        task=task,
        label=specification.label,
        robot=ASPIRE_ROBOTS[host.benchmark],
        camera_list=", ".join(specification.cameras),
        width=specification.image[1],
        height=specification.image[0],
        conditioning=conditioning,
        demonstrations=demonstrations,
        attempts=attempts,
        budget_note=budget,
        gpu=gpu,
        workspace=aspire_workspace_path(setting_name, task, method=method),
        extension_tools=", ".join(sorted(specification.public_tools)),
        service_ports=ASPIRE_PORTS,
        control_profile="\n".join(profile),
        embodiment=specification.name,
        workspace_experts=experts_line,
        demonstrations_section=demonstrations_section,
        inheritance=aspire_inheritance(setting_name, task, method=method),
    )


def aspire_workspace(setting_name, task, *, gpu, method="aspire"):
    """Build one task's development directory. Returns its path."""
    host = Host(study_path(method, setting_name))
    workspace = aspire_workspace_path(setting_name, task, method=method)
    runtime = aspire_task_runtime(setting_name, task, method=method)
    study = study_path(method, setting_name)
    benchmark = ASPIRE_BENCHMARKS[host.benchmark]
    for name in ("code", "debug", "notes", "archive", "bin"):
        (workspace / name).mkdir(parents=True, exist_ok=True)
    for name in ("api-reference.md", "run-artifacts.md"):
        target = workspace / "docs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(METHOD_ROOT / "aspire/core/docs" / name, target)
    skills = METHOD_ROOT / "aspire/core/.claude/skills/iterative-debugging/skills"
    if (workspace / "skills").exists():
        shutil.rmtree(workspace / "skills")
    shutil.copytree(skills, workspace / "skills")
    experts = workspace / "experts"
    if granted_demonstrations(host, task) and not experts.exists():
        # The same read-only export the other method mounts, and the only
        # episode data in the workspace: exactly the assigned demonstrations.
        # An interaction-only setting grants none, and gets no directory.
        experts.symlink_to(staged_path(setting_name) / task)
    inherited = initial_program(setting_name, task, method=method)
    if inherited:
        # The program this method submitted for the regular benchmark, as
        # version zero of this development. Its own bytes, unchanged, under a
        # name that says where it came from; the brief explains the rest.
        start = workspace / "code/v00_inherited.py"
        if not start.exists():
            shutil.copyfile(inherited["program"], start)
    interpreter = CHECKOUT / "envs" / host.benchmark / ".venv/bin/python"
    pools = os.environ.get(
        "CAM_BASELINES_POOLS", "/scratch/hongzefu/cam_baselines/data/demos")
    write_script(workspace / "bin/episode", f"""\
#!/usr/bin/env bash
# One episode of {task}: bin/episode <program.py> <sweep-name>
# The host chooses the reset identity; the ledger spends the attempt before any
# simulator exists, and never refunds it.
set -uo pipefail
if [ "$#" -ne 2 ]; then echo "usage: bin/episode <program.py> <sweep-name>" >&2; exit 2; fi
# Named here rather than inherited: an episode must execute the runtime this
# development was prepared against, whatever the calling shell carries.
export PYTHONPATH="{runtime}/src:{CHECKOUT}/src"
export CUDA_VISIBLE_DEVICES="{gpu}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONUTF8=1 LANG=C.UTF-8 LC_ALL=C.UTF-8
export CAM_BASELINES_POOLS="{pools}"
exec {interpreter} -m cam_baselines.aspire_episode \\
  --benchmark {benchmark} --study {study} --task '{task}' \\
  --program "$1" --output "{workspace}/debug/$2" --purpose exploration
""")
    write_script(workspace / "bin/submit", f"""\
#!/usr/bin/env bash
# Freeze one program as this task's submission: bin/submit <program.py>
set -uo pipefail
if [ "$#" -ne 1 ]; then echo "usage: bin/submit <program.py>" >&2; exit 2; fi
export PYTHONPATH="{CHECKOUT}/src" CAM_BASELINES_DATA="{DATA_ROOT}" CAM_BASELINES_POOLS="{pools}"
export CAM_BASELINES_ASPIRE_RUNTIME="{runtime}"
exec {CHECKOUT}/.venv/bin/python -m cam_baselines.launch aspire-submit \\
  --setting {setting_name} --task '{task}' --program "$1"
""")
    (workspace / "PROMPT.md").write_text(
        aspire_brief(setting_name, task, gpu=gpu, method=method))
    write(development_path(method, setting_name, task) / "workspace.json", {
        "schema": "cam-baselines-aspire-workspace/1",
        "method": method, "setting": setting_name, "task": task, "gpu": gpu,
        "runtime": str(runtime),
        "runtime_revision": json.loads(
            (runtime / "runtime_source_manifest.json").read_text())["revision"],
        "workspace": str(workspace),
        "demonstrations": (str(staged_path(setting_name) / task)
                           if granted_demonstrations(host, task) else None),
        "attempts": int(host.study.task(task)["attempts"]),
        "initial_program": inherited,
        "built": time.time(),
    })
    return workspace


def write_script(path, text):
    path.write_text(text)
    path.chmod(0o755)


def aspire_command(workspace, *, model=None):
    """The coding agent, on the one task directory, against the pinned model."""
    from cam_baselines.service import _CODING

    return [
        "claude", "--print", "--verbose", "--output-format", "stream-json",
        "--model", model or f"us.anthropic.{_CODING['model']}",
        "--effort", _CODING["reasoning_effort"],
        "--permission-mode", "bypassPermissions",
        *(["--add-dir", str(Path(workspace, "experts").resolve())]
          if Path(workspace, "experts").exists() else []),
        "--",
        "Read PROMPT.md and follow it. Work until you have submitted a program.",
    ]


def aspire_development(setting_name, task, *, gpu, method="aspire", wait=False, model=None):
    """Build the workspace and start one task development; returns the process."""
    workspace = aspire_workspace(setting_name, task, gpu=gpu, method=method)
    environment = aspire_environment(setting_name, task, gpu=gpu, method=method)
    command = aspire_command(workspace, model=model)
    log = development_path(method, setting_name, task) / "agent.log"
    with log.open("a") as stream:
        child = subprocess.Popen(command, cwd=workspace, env=environment,
                                 stdout=stream, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
    write(development_path(method, setting_name, task) / "trial.json", {
        "method": method, "setting": setting_name, "task": task, "gpu": gpu,
        "workspace": str(workspace), "log": str(log), "pid": child.pid,
        "command": command, "started": time.time(),
    })
    if wait:
        return child.wait()
    return child


def aspire_submit(setting_name, task, program, *, method="aspire"):
    """Freeze one program as the task's submission. Development ends here."""
    import hashlib

    host = Host(study_path(method, setting_name))
    host.study.task(task)
    program = Path(program).resolve()
    if not program.is_file():
        raise FileNotFoundError(f"No program at {program}")
    source = program.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    root = development_path(method, setting_name, task) / "submission"
    record = root.parent / "submission.json"
    if record.is_file():
        existing = json.loads(record.read_text())
        raise ValueError(
            f"{task} already submitted {existing['sha256'][:12]}; a submission is final"
        )
    root.mkdir(parents=True, exist_ok=True)
    frozen = root / "program.py"
    frozen.write_bytes(source)
    frozen.chmod(0o444)
    runtime = aspire_task_runtime(setting_name, task, method=method)
    submission = {
        "schema": "cam-baselines-aspire-submission/1",
        "method": method, "setting": setting_name, "task": task,
        "program": str(frozen), "source": str(program), "sha256": digest,
        "bytes": len(source),
        "runtime": str(runtime),
        "runtime_revision": json.loads(
            (runtime / "runtime_source_manifest.json").read_text())["revision"],
        "attempts_used": host.study.used(task),
        "submitted": time.time(),
    }
    write(record, submission)
    return submission


def aspire_submission(setting_name, task, *, method="aspire", study=None):
    root = Path(study) if study else study_path(method, setting_name)
    record = root / "development" / task / "submission.json"
    if not record.is_file():
        raise RuntimeError(f"{task}: the development submitted no program")
    return json.loads(record.read_text())


def aspire_evaluation(setting_name, task, *, method="aspire", gpu=0, concurrency=5,
                      episodes=None, runtime=None, shard=None):
    """Run the held-out episodes this task has no record of, one per process.

    Freezing is the ledger's own doing: the first held-out episode seals the task
    at the digest it names, and every later one is admitted only against that
    digest. This drives the episodes; it decides nothing about the program.
    """
    host = Host(study_path(method, setting_name))
    entry = host.study.task(task)
    submission = aspire_submission(frozen_source(setting_name), task, method=method)
    wanted = [int(v) for v in entry["test_episodes"]][: episodes or None]
    recorded = {int(row["identity"]) for row in host.study.attempts(task)
                if row["purpose"] == "evaluation"}
    missing = [identity for identity in wanted if identity not in recorded]
    if shard is not None:
        # One task's remaining episodes, spread over several cards without two
        # processes racing for the same identity: each takes a disjoint slice of
        # the identity space, so neither can book an episode the other is
        # already running. One attempt per identity holds either way.
        index, count = (int(part) for part in str(shard).split("/"))
        missing = [identity for identity in missing if identity % count == index]
    output = development_path(method, setting_name, task) / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    # Held-out episodes run the runtime the program was frozen against. A host
    # defect repaired after a task was scored is the one reason to override it,
    # and then the runtime the repair ran under belongs in the artifacts rather
    # than in a note, so the override is explicit and recorded per run.
    environment = aspire_environment(setting_name, task, gpu=gpu, method=method,
                                     runtime=runtime or submission["runtime"])
    interpreter = CHECKOUT / "envs" / host.benchmark / ".venv/bin/python"
    running, started = {}, []
    while missing or running:
        while missing and len(running) < concurrency:
            identity = missing.pop(0)
            command = [
                str(interpreter), "-m", "cam_baselines.aspire_episode",
                "--benchmark", ASPIRE_BENCHMARKS[host.benchmark],
                "--study", str(study_path(method, setting_name)), "--task", task,
                "--program", submission["program"],
                "--output", str(output), "--purpose", "evaluation",
                "--identity", str(identity),
            ]
            stream = (output / f"identity-{identity:04d}.log").open("a")
            child = subprocess.Popen(command, cwd=CHECKOUT, env=environment,
                                     stdout=stream, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
            running[child] = stream
            started.append(identity)
        for child in list(running):
            if child.poll() is not None:
                running.pop(child).close()
        if running:
            time.sleep(5)
    scored = {int(row["identity"]) for row in host.study.attempts(task)
              if row["purpose"] == "evaluation" and row["outcome"]}
    return {"task": task, "launched": len(started),
            "scored": len(scored & set(wanted)), "expected": len(wanted)}


# -- command line --------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    prepared = sub.add_parser("prepare", help="Create a study for one method and setting")
    prepared.add_argument("--method", required=True, choices=METHODS)
    prepared.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    prepared.add_argument("--test-episodes", type=int)
    prepared.add_argument("--clock-seconds", type=int)

    transfer = sub.add_parser(
        "transfer-prepare",
        help="Create a transfer study sealed at another setting's frozen programs")
    transfer.add_argument("--method", required=True, choices=METHODS)
    transfer.add_argument("--setting", required=True, choices=sorted(TRANSFERS))

    staging = sub.add_parser("stage", help="Export a setting's assigned demonstrations")
    staging.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    staging.add_argument("--task", action="append")
    staging.add_argument("--stride", type=int, default=1)

    configure = sub.add_parser("rax-configure", help="Write one RAX trial configuration")
    configure.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    configure.add_argument("--task", required=True)
    configure.add_argument("--gpu", required=True)
    configure.add_argument("--runtime", help="Assembled RAX tree to configure against.")

    develop = sub.add_parser("rax-develop", help="Configure and run one RAX task development")
    develop.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    develop.add_argument("--task", required=True)
    develop.add_argument("--gpu", required=True)
    develop.add_argument("--wait", action="store_true")
    develop.add_argument("--runtime",
                         help="Assembled RAX tree to develop against; the standing one by default.")

    evaluate = sub.add_parser("rax-evaluate", help="Freeze a task and run its held-out episodes")
    evaluate.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    evaluate.add_argument("--task", required=True)
    evaluate.add_argument("--workers", type=int, default=5)
    evaluate.add_argument("--wait", action="store_true")
    evaluate.add_argument("--runtime", help="Override the tree the bundle was frozen against.")

    fill = sub.add_parser("rax-fill", help="Run the held-out episodes a task is missing")
    fill.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    fill.add_argument("--task", required=True)
    fill.add_argument("--concurrency", type=int, default=8)
    fill.add_argument("--episodes", type=int)
    fill.add_argument("--runtime", help="Override the tree the bundle was frozen against.")

    workspace = sub.add_parser("aspire-workspace", help="Build one ASPIRE task directory")
    workspace.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    workspace.add_argument("--task", required=True)
    workspace.add_argument("--gpu", required=True)

    aspire = sub.add_parser("aspire-develop", help="Run one ASPIRE task development")
    aspire.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    aspire.add_argument("--task", required=True)
    aspire.add_argument("--gpu", required=True)
    aspire.add_argument("--wait", action="store_true")

    freeze = sub.add_parser("aspire-submit", help="Freeze one program as a task's submission")
    freeze.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    freeze.add_argument("--task", required=True)
    freeze.add_argument("--program", required=True)

    held_out = sub.add_parser("aspire-evaluate", help="Run an ASPIRE task's held-out episodes")
    held_out.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    held_out.add_argument("--task", required=True)
    held_out.add_argument("--gpu", default="0")
    held_out.add_argument("--concurrency", type=int, default=5)
    held_out.add_argument("--episodes", type=int)
    held_out.add_argument("--shard", help="i/n: run only identities where id %% n == i.")
    held_out.add_argument("--runtime",
                          help="Override the frozen runtime; for repair runs only.")

    status = sub.add_parser("status", help="A study's ledger summary")
    status.add_argument("--method", required=True, choices=METHODS)
    status.add_argument("--setting", required=True, choices=sorted(SETTINGS))

    args = parser.parse_args(argv)
    if args.command == "prepare":
        host = prepare(args.method, args.setting, test_episodes=args.test_episodes,
                       clock_seconds=args.clock_seconds)
        print(json.dumps({"study": str(host.root), "tasks": sorted(host.record["tasks"])}))
    elif args.command == "transfer-prepare":
        host = transfer_prepare(args.method, args.setting)
        print(json.dumps({"study": str(host.root), "split": host.held_out_split,
                          "tasks": sorted(host.record["tasks"])}))
    elif args.command == "stage":
        staged = stage(args.setting, tasks=args.task, stride=args.stride)
        print(json.dumps({task: m["demonstration_count"] for task, m in staged.items()}))
    elif args.command == "rax-configure":
        print(rax_configure(args.setting, args.task, gpu=args.gpu, runtime=args.runtime))
    elif args.command == "rax-develop":
        result = rax_development(args.setting, args.task, gpu=args.gpu, wait=args.wait,
                                 runtime=args.runtime)
        print(json.dumps({"result": result if args.wait else result.pid}))
    elif args.command == "rax-evaluate":
        result = rax_evaluation(args.setting, args.task, workers=args.workers, wait=args.wait,
                                runtime=args.runtime)
        print(json.dumps({"result": result if args.wait else result.pid}))
    elif args.command == "rax-fill":
        print(json.dumps(rax_fill(args.setting, args.task, concurrency=args.concurrency,
                                  episodes=args.episodes, runtime=args.runtime)))
    elif args.command == "aspire-workspace":
        print(str(aspire_workspace(args.setting, args.task, gpu=args.gpu)))
    elif args.command == "aspire-develop":
        result = aspire_development(args.setting, args.task, gpu=args.gpu, wait=args.wait)
        print(json.dumps({"result": result if args.wait else result.pid}))
    elif args.command == "aspire-submit":
        record = aspire_submit(args.setting, args.task, args.program)
        print(json.dumps({"task": record["task"], "sha256": record["sha256"],
                          "bytes": record["bytes"],
                          "attempts_used": record["attempts_used"],
                          "frozen": "Development is closed for this task."}))
    elif args.command == "aspire-evaluate":
        print(json.dumps(aspire_evaluation(
            args.setting, args.task, gpu=args.gpu,
            concurrency=args.concurrency, episodes=args.episodes,
            runtime=args.runtime, shard=args.shard)))
    elif args.command == "status":
        print(json.dumps(Host(study_path(args.method, args.setting)).summary(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
