"""The attempt ledger, identity schedule and development clock."""

import time

import pytest

from cam_baselines.ledger import BudgetError, ClockError, Study, next_identity


def record(**overrides):
    tasks = overrides.pop(
        "tasks",
        {
            "TaskA": {
                "demonstrations": [3, 1, 4, 1, 5][:3],
                "attempts": 3,
                "test_episodes": [0, 1, 2],
                "clock_seconds": 60,
            }
        },
    )
    return {
        "schema": "cam-baselines-study/1",
        "method": "rax",
        "benchmark": "mikasa_robo",
        "setting": "mikasa_demo_only_250",
        "tasks": tasks,
        **overrides,
    }


def study(tmp_path, **overrides):
    return Study.create(tmp_path / "study", record(**overrides))


def test_create_refuses_a_second_study(tmp_path):
    study(tmp_path)
    with pytest.raises(FileExistsError):
        study(tmp_path)


def test_create_rejects_repeated_assigned_identities(tmp_path):
    tasks = {
        "TaskA": {
            "demonstrations": [1, 1, 2],
            "attempts": 3,
            "test_episodes": [0],
            "clock_seconds": 60,
        }
    }
    with pytest.raises(ValueError, match="repeats an assigned identity"):
        study(tmp_path, tasks=tasks)


def test_create_rejects_attempts_without_demonstrations(tmp_path):
    tasks = {
        "TaskA": {
            "demonstrations": [],
            "attempts": 5,
            "test_episodes": [0],
            "clock_seconds": 60,
        }
    }
    with pytest.raises(ValueError, match="attempts but no assigned identity"):
        study(tmp_path, tasks=tasks)


def test_identity_schedule_is_the_assigned_order():
    assigned = [7, 2, 9]
    assert [next_identity(assigned, i) for i in range(3)] == [7, 2, 9]
    # Only a budget larger than the pool cycles, which no published setting does.
    assert next_identity(assigned, 3) == 7


def test_attempts_follow_the_assigned_order_and_exhaust(tmp_path):
    s = study(tmp_path)
    assigned = s.task("TaskA")["demonstrations"]
    for expected in assigned:
        attempt = s.reserve("TaskA", purpose="exploration", program_digest="d")
        assert attempt["identity"] == expected
        s.finish(attempt["id"], "fail")
    with pytest.raises(BudgetError, match="budget exhausted"):
        s.reserve("TaskA", purpose="exploration", program_digest="d")


def test_a_method_cannot_choose_its_training_identity(tmp_path):
    s = study(tmp_path)
    assigned = s.task("TaskA")["demonstrations"]
    other = next(v for v in range(100) if v not in assigned)
    with pytest.raises(BudgetError, match="next assigned training identity"):
        s.reserve("TaskA", other, purpose="exploration", program_digest="d")
    # The refusal spent nothing.
    assert s.used("TaskA") == 0
    attempt = s.reserve("TaskA", assigned[0], purpose="exploration", program_digest="d")
    assert attempt["identity"] == assigned[0]


def test_a_failed_attempt_is_still_spent(tmp_path):
    s = study(tmp_path)
    attempt = s.reserve("TaskA", purpose="exploration", program_digest="d")
    s.finish(attempt["id"], "harness_error", error="setup exploded")
    assert s.used("TaskA") == 1
    assert s.status("TaskA")["attempts_remaining"] == 2


def test_only_one_counted_attempt_runs_at_a_time(tmp_path):
    s = study(tmp_path)
    s.reserve("TaskA", purpose="exploration", program_digest="d")
    with pytest.raises(BudgetError, match="already running"):
        s.reserve("TaskA", purpose="exploration", program_digest="d")


def test_rehearsal_and_verification_are_counted(tmp_path):
    s = study(tmp_path)
    for purpose in ("rehearsal", "verification"):
        attempt = s.reserve("TaskA", purpose=purpose, program_digest="d")
        assert attempt["counted"] is True
        s.finish(attempt["id"], "fail")
    assert s.used("TaskA") == 2


def test_demo_only_settings_allow_no_simulator_start(tmp_path):
    tasks = {
        "TaskA": {
            "demonstrations": [0, 1, 2],
            "attempts": 0,
            "test_episodes": [0, 1],
            "clock_seconds": 60,
        }
    }
    s = study(tmp_path, tasks=tasks)
    with pytest.raises(BudgetError, match="budget exhausted"):
        s.reserve("TaskA", purpose="exploration", program_digest="d")


def test_freeze_precedes_testing(tmp_path):
    s = study(tmp_path)
    with pytest.raises(BudgetError, match="needs the frozen program"):
        s.reserve("TaskA", 0, purpose="evaluation", program_digest="")
    assert s.sealed("TaskA") is None
    attempt = s.reserve("TaskA", 0, purpose="evaluation", program_digest="frozen-digest")
    assert attempt["counted"] is False
    assert s.used("TaskA") == 0
    # The first held-out episode is the freeze, whichever batch ran it.
    assert s.sealed("TaskA")["digest"] == "frozen-digest"


def test_a_held_out_episode_runs_only_the_sealed_program(tmp_path):
    s = study(tmp_path)
    s.seal("TaskA", "frozen-digest")
    with pytest.raises(BudgetError, match="frozen at a different program"):
        s.reserve("TaskA", 0, purpose="evaluation", program_digest="other")


def test_an_open_attempt_defers_the_freeze(tmp_path):
    s = study(tmp_path)
    s.reserve("TaskA", purpose="exploration", program_digest="d")
    with pytest.raises(BudgetError, match="not frozen"):
        s.reserve("TaskA", 0, purpose="evaluation", program_digest="frozen-digest")


def test_development_closes_at_the_freeze(tmp_path):
    s = study(tmp_path)
    s.seal("TaskA", "frozen-digest")
    with pytest.raises(BudgetError, match="frozen"):
        s.reserve("TaskA", purpose="exploration", program_digest="d")


def test_held_out_episodes_run_in_parallel(tmp_path):
    s = study(tmp_path)
    s.seal("TaskA", "frozen-digest")
    first = s.reserve("TaskA", 0, purpose="evaluation", program_digest="frozen-digest")
    second = s.reserve("TaskA", 1, purpose="evaluation", program_digest="frozen-digest")
    assert first["id"] != second["id"]


def test_unassigned_held_out_episode_is_refused(tmp_path):
    s = study(tmp_path)
    s.seal("TaskA", "frozen-digest")
    with pytest.raises(BudgetError, match="Unassigned held-out episode"):
        s.reserve("TaskA", 99, purpose="evaluation", program_digest="frozen-digest")


def test_unassigned_task_is_refused(tmp_path):
    s = study(tmp_path)
    with pytest.raises(BudgetError, match="Unassigned task"):
        s.reserve("TaskB", purpose="exploration", program_digest="d")


def test_clock_accumulates_across_sessions(tmp_path):
    s = study(tmp_path)
    s.open_clock("TaskA")
    time.sleep(0.05)
    s.close_clock("TaskA")
    first = s.remaining("TaskA")
    assert first < 60
    s.open_clock("TaskA")
    time.sleep(0.05)
    s.close_clock("TaskA")
    assert s.remaining("TaskA") < first


def test_one_development_session_at_a_time(tmp_path):
    s = study(tmp_path)
    s.open_clock("TaskA")
    with pytest.raises(ClockError, match="already open"):
        s.open_clock("TaskA")


def test_an_expired_clock_refuses_rollouts(tmp_path):
    s = study(tmp_path)
    s.expire("TaskA")
    with pytest.raises(ClockError, match="clock for TaskA is exhausted"):
        s.reserve("TaskA", purpose="exploration", program_digest="d")
    # Held-out evaluation after the freeze is unaffected by the clock.
    s.seal("TaskA", "frozen-digest")
    assert s.reserve("TaskA", 0, purpose="evaluation", program_digest="frozen-digest")


def test_status_is_the_only_development_state_a_method_sees(tmp_path):
    s = study(tmp_path)
    assert set(s.status("TaskA")) == {
        "task", "attempts_used", "attempts_total", "attempts_remaining",
        "demonstrations", "seconds_remaining", "frozen",
    }


def test_a_busy_write_lock_is_waited_out_not_lost(tmp_path, monkeypatch):
    """A held-out episode must not be lost because a peer held the lock.

    The ledger sits on a shared filesystem where a dozen workers commit at
    once; before this, the loser of that race raised "database is locked" and
    the host scored its own failure as the method's.
    """
    import sqlite3

    import cam_baselines.ledger as ledger

    monkeypatch.setattr(ledger.time, "sleep", lambda seconds: None)
    collisions = iter([sqlite3.OperationalError("database is locked")])
    real_connect = sqlite3.connect

    def flaky(*arguments, **keywords):
        collision = next(collisions, None)
        if collision is not None:
            raise collision
        return real_connect(*arguments, **keywords)

    kept = study(tmp_path)
    monkeypatch.setattr(ledger.sqlite3, "connect", flaky)
    attempt = kept.reserve("TaskA", purpose="exploration", program_digest="d")
    assert attempt["identity"] == 3
    assert len(kept.attempts("TaskA")) == 1


def test_a_lock_that_never_clears_is_still_reported(tmp_path, monkeypatch):
    import sqlite3

    import cam_baselines.ledger as ledger

    monkeypatch.setattr(ledger.time, "sleep", lambda seconds: None)
    kept = study(tmp_path)

    def busy(*arguments, **keywords):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ledger.sqlite3, "connect", busy)
    with pytest.raises(sqlite3.OperationalError):
        kept.used("TaskA")
