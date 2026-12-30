"""The settings' own shape: what each one assigns, grants and records."""

import json
import time
import types

import pytest

from cam_baselines.episode import Episode
from cam_baselines.launch import scheduled_identities
from cam_baselines.settings import (
    ADAPTATIONS,
    demonstration_count,
    episode_config,
    held_out_split,
    is_adaptation,
    setting,
)


def test_the_adaptation_settings_follow_the_published_plan():
    for name in ADAPTATIONS:
        entry = setting(name)
        assert is_adaptation(name)
        assert entry["benchmark"] == "robomme_plus"
        #: CaM's own plan continues the method's RoboMME program at R0 and R10.
        #: The lower budgets replicate the benchmark's published baselines
        #: instead, which develop each budget on RoboMME-Plus from nothing.
        budget = entry["attempts"]
        assert entry.get("initialize_from") == (
            "robomme_demo_only_25" if budget in (0, 10) else None
        )
        #: RoboMME has no MoveCube program to carry forward.
        assert entry["blank_policy_tasks"] == ["MoveCube"]
        assert len(entry["tasks"]) == 16
        assert held_out_split(name) == "test"


def test_demonstration_counts_come_from_the_plan():
    name = "robomme_plus_demo_only"
    assert demonstration_count(name, "MoveCube") == 5
    assert demonstration_count(name, "StopCube") == 3
    #: A setting whose plan varies nothing keeps its nominal count.
    assert demonstration_count("robomme_demo_only_25", "StopCube") == 25


def test_ten_attempts_cycle_three_assigned_identities():
    entry = {"demonstrations": [0, 1, 2], "attempts": 10}
    assert scheduled_identities(entry) == [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
    #: One per identity where the budget does not exceed the assignment.
    assert scheduled_identities({"demonstrations": [4, 7], "attempts": 2}) == [4, 7]
    assert scheduled_identities({"demonstrations": [], "attempts": 0}) == []


def test_the_adaptation_episode_configuration_records_results_only():
    config = episode_config("robomme_plus_demo_interaction_10", "StopCube")
    assert config["step_limit"] == 1500
    #: Neither side keeps a rollout. The experiment needs the frozen policy,
    #: the ledger and the development logs; the frames and per-observation
    #: arrays are read by nothing once the episode is scored.
    assert config["development_recording"] == "results"
    assert config["evaluation_recording"] == "results"
    assert "recording_sample" not in config
    assert config["held_out_split"] == "test"


def test_a_setting_without_a_sample_is_unchanged():
    config = episode_config("robomme_demo_only_25", "StopCube")
    assert "recording_sample" not in config
    assert "development_recording" not in config


def sampler(split, identity, attempt, **config):
    """``Episode._sampled`` over the few attributes it reads."""
    stub = types.SimpleNamespace(
        split=split, identity=identity, attempt=attempt, config=config
    )
    return Episode._sampled(stub, config.get("recording", "full"))


@pytest.mark.parametrize(
    "split,identity,attempt,expected",
    [
        # The first counted attempt of a task keeps its whole rollout.
        ("train", 0, {"index": 1}, "full"),
        ("train", 0, {"index": 2}, "results"),
        # An uncounted training episode is not part of the sample.
        ("train", 0, {"index": None}, "results"),
        # Held-out episodes sample on the identity, so the subset is fixed
        # rather than whichever episode happened to run first.
        ("test", 0, None, "full"),
        ("test", 1, None, "results"),
    ],
)
def test_a_full_recording_is_kept_only_inside_the_sample(split, identity, attempt, expected):
    assert sampler(split, identity, attempt, recording="full", recording_sample=1) == expected


def test_without_a_sample_a_full_recording_stays_full():
    assert sampler("train", 9, {"index": 7}, recording="full") == "full"
    assert sampler("test", 9, None, recording="full") == "full"


def test_a_results_recording_is_never_promoted():
    assert sampler("train", 0, {"index": 1}, recording="results", recording_sample=5) == "results"


def watched(status, *, seconds=0.0, steps=0, path=None):
    """``Episode._watch`` over the few attributes it reads, run to expiry."""
    stub = types.SimpleNamespace(
        _closed=False, status=status, error=None, seconds=seconds,
        started=time.time(), steps=steps, calls=steps, output=path,
    )
    Episode._watch(stub)
    stub._clock.join(5)
    return stub


def test_the_wall_clock_ends_an_episode_that_never_steps(tmp_path):
    stub = watched("running", path=tmp_path)
    assert stub.status == "timeout"
    assert stub.error == "Episode wall-clock limit exceeded"
    record = json.loads((tmp_path / "private_wall_clock.json").read_text())
    assert record["step_calls"] == 0


def test_the_wall_clock_leaves_a_decided_episode_alone(tmp_path):
    for status in ("success", "fail", "harness_error"):
        stub = watched(status, path=tmp_path)
        assert stub.status == status
    assert not (tmp_path / "private_wall_clock.json").exists()
