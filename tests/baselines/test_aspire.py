"""The ASPIRE development driver: identity schedule, submission, task brief."""

import json
from pathlib import Path

import pytest

from cam_baselines import aspire_episode, launch
from cam_baselines.ledger import Study


def record(**overrides):
    tasks = overrides.pop(
        "tasks",
        {
            "TaskA": {
                "demonstrations": [7, 2, 9],
                "attempts": 2,
                "test_episodes": [0, 1],
                "clock_seconds": 600,
                "step_limit": 25,
            }
        },
    )
    return {
        "schema": "cam-baselines-study/1",
        "method": "aspire",
        "benchmark": "mikasa_robo",
        "benchmark_package": "mikasa_robo",
        "setting": "mikasa_demo_interaction_50",
        "tasks": tasks,
        **overrides,
    }


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A study where ``launch``'s aspire helpers can find it, and a fake runtime."""
    runtime = tmp_path / "runtime_20260101T000000Z"
    runtime.mkdir()
    (runtime / "runtime_source_manifest.json").write_text(
        json.dumps({"revision": "f" * 40, "files": {}})
    )
    monkeypatch.setattr(launch, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setenv("CAM_BASELINES_ASPIRE_RUNTIME", str(runtime))
    root = launch.study_path("aspire", "mikasa_demo_interaction_50")
    return Study.create(root, record()), runtime


def test_a_counted_attempt_takes_the_next_assigned_identity(workspace):
    study, _ = workspace
    assert aspire_episode.resolve(study.root, "TaskA", "exploration") == 7
    study.reserve("TaskA", purpose="exploration", program_digest="")
    assert aspire_episode.resolve(study.root, "TaskA", "exploration") == 2


def test_a_spent_budget_ends_development(workspace):
    study, _ = workspace
    for _ in range(2):
        attempt = study.reserve("TaskA", purpose="exploration", program_digest="")
        study.finish(attempt["id"], outcome="fail", steps=1)
    with pytest.raises(SystemExit) as refusal:
        aspire_episode.resolve(study.root, "TaskA", "exploration")
    assert "budget is spent" in str(refusal.value)


def test_a_held_out_episode_names_its_own_identity(workspace):
    study, _ = workspace
    with pytest.raises(ValueError):
        aspire_episode.resolve(study.root, "TaskA", "evaluation")


def test_submission_freezes_the_bytes_it_was_given(workspace, tmp_path):
    import hashlib

    program = tmp_path / "v03.py"
    program.write_text("result = {'ok': True}\n")
    submission = launch.aspire_submit("mikasa_demo_interaction_50", "TaskA", program)
    expected = hashlib.sha256(program.read_bytes()).hexdigest()
    assert submission["sha256"] == expected
    frozen = launch.aspire_submission("mikasa_demo_interaction_50", "TaskA")
    assert frozen == submission
    # The frozen copy is what a held-out episode runs, not the working file.
    program.write_text("result = {'ok': False}\n")
    assert hashlib.sha256(
        open(frozen["program"], "rb").read()
    ).hexdigest() == expected


def test_a_submission_is_final(workspace, tmp_path):
    program = tmp_path / "v03.py"
    program.write_text("result = 1\n")
    launch.aspire_submit("mikasa_demo_interaction_50", "TaskA", program)
    with pytest.raises(ValueError, match="already submitted"):
        launch.aspire_submit("mikasa_demo_interaction_50", "TaskA", program)


def test_a_development_keeps_the_runtime_it_was_built_against(workspace, tmp_path):
    _, runtime = workspace
    development = launch.development_path("aspire", "mikasa_demo_interaction_50", "TaskA")
    development.mkdir(parents=True, exist_ok=True)
    (development / "workspace.json").write_text(json.dumps({"runtime": str(runtime)}))
    newer = tmp_path / "runtime_20270101T000000Z"
    newer.mkdir()
    (newer / "runtime_source_manifest.json").write_text(json.dumps({"revision": "a" * 40}))
    # A newer tree exists, but this task is already developing against the old one.
    assert launch.aspire_task_runtime(
        "mikasa_demo_interaction_50", "TaskA"
    ) == runtime


def test_the_task_brief_is_filled_in(workspace):
    pytest.importorskip("cap_harness.cam_bench.catalog")
    brief = launch.aspire_brief("mikasa_demo_interaction_50", "TaskA", gpu=3)
    assert "# Task: TaskA" in brief
    assert "50 assigned demonstrations, 2 simulator attempts" not in brief
    assert "3 assigned demonstrations, 2 simulator attempts" in brief
    assert "budget of 2" in brief
    assert "GPU 3" in brief
    # Nothing in the template may reach a worker unfilled. The one brace that
    # survives on purpose is curl's own `%{http_code}` in the service check.
    import re

    assert [
        token for token in re.findall(r"\{[a-z_]+\}", brief) if token != "{http_code}"
    ] == []


def test_a_setting_without_attempts_says_so(tmp_path, monkeypatch):
    pytest.importorskip("cap_harness.cam_bench.catalog")
    runtime = tmp_path / "runtime_20260101T000000Z"
    runtime.mkdir()
    (runtime / "runtime_source_manifest.json").write_text(json.dumps({"revision": "f" * 40}))
    monkeypatch.setattr(launch, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setenv("CAM_BASELINES_ASPIRE_RUNTIME", str(runtime))
    Study.create(
        launch.study_path("aspire", "mikasa_demo_only_250"),
        record(
            setting="mikasa_demo_only_250",
            tasks={
                "TaskA": {
                    "demonstrations": list(range(250)),
                    "attempts": 0,
                    "test_episodes": [0, 1],
                    "clock_seconds": 600,
                    "step_limit": 25,
                }
            },
        ),
    )
    brief = launch.aspire_brief("mikasa_demo_only_250", "TaskA", gpu=0)
    assert "zero simulator attempts" in brief
    assert "will refuse every call" in brief


def test_assembled_runtime_allows_the_one_permitted_import():
    """A program may ``import math``, on every benchmark's Python.

    ``ProgramExecutor`` built the program namespace with ``__builtins__`` as a
    mapping proxy. CPython 3.10's ``IMPORT_NAME`` reads that slot as a real
    dict, so the single import the contract allows raised ``SystemError``
    before the program's first statement on the two 3.10 benchmarks. The patch
    hands over a fresh copy of the same restricted mapping; this guards an
    assembly that drops it.
    """
    runtime = launch.aspire_runtime()
    source = Path(runtime, "src", "cap_harness", "runtime.py").read_text()
    assert '"__builtins__": dict(_SAFE_BUILTINS),' in source
    assert '"__builtins__": _SAFE_BUILTINS,' not in source
