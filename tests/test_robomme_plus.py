"""Plus preserves native episode identity while reusing the public RoboMME API."""

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from cam.config import RunConfig
from cam.interface.robomme_plus.adapter import PlusEnvironment, RoboMMEPlus, default_source
from cam.io import write


@pytest.mark.parametrize("benchmark,enabled", [("robomme", False), ("robomme_plus", True)])
def test_variation_defaults_are_benchmark_specific(benchmark, enabled):
    config = RunConfig(benchmark, "demos")
    assert config.perceptual_variations is enabled
    assert config.mechanism_variations is enabled
    assert RunConfig.from_dict(config.to_dict()) == config


def test_variations_can_be_disabled_independently():
    config = RunConfig("robomme_plus", "demos", perceptual_variations=False)
    assert not config.perceptual_variations and config.mechanism_variations
    config = RunConfig("robomme_plus", "demos", mechanism_variations=False)
    assert config.perceptual_variations and not config.mechanism_variations
    with pytest.raises(ValueError, match="require RoboMME-Plus"):
        RunConfig("robomme", "demos", mechanism_variations=True)


def test_native_trial_reset_keeps_cumulative_step_accounting():
    native = SimpleNamespace(get_wrapper_attr=lambda name: 3)
    wrapped = PlusEnvironment(native)
    assert wrapped.decorate({"execution_control_steps": 3, "execution_total_control_steps": 103}) == {
        "execution_control_steps": 3, "execution_total_control_steps": 103}


@pytest.mark.parametrize("perceptual,mechanism", [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("split", ["train", "test"])
def test_sparse_episode_ids_map_to_builder_indices(tmp_path, monkeypatch, perceptual, mechanism, split):
    source = tmp_path / "robomme_plus"
    records = [{"episode": 17, "seed": 400, "difficulty": "easy"},
               {"episode": 93, "seed": 500, "difficulty": "hard"}]
    for name in ("train", "test"):
        write(source / f"env_metadata/{name}/record_dataset_BinFill_metadata.json", {"records": records})
    captured = {}

    class Environment:
        reset_limit = 3

        def get_wrapper_attr(self, name):
            assert name == "limit_reset_attempts"
            return lambda attempts: setattr(self, "reset_limit", attempts)

    native = Environment()

    class Builder:
        def __init__(self, task, **kwargs):
            captured.update(task=task, **kwargs)

        def resolve_episode(self, index):
            return records[index]["seed"], records[index]["difficulty"]

        def make_env_for_episode(self, index, **kwargs):
            captured.update(index=index, observations=kwargs)
            return native

    monkeypatch.setitem(sys.modules, "robomme_plus", SimpleNamespace(
        __file__=str(source / "__init__.py"), BenchmarkEnvBuilder=Builder))
    adapter = RoboMMEPlus(source)
    env = adapter.make_environment(source / f"env_metadata/{split}", "BinFill", 93, split, True,
                                   perceptual_variations=perceptual, mechanism_variations=mechanism)
    assert env.env is native and captured["index"] == 1
    assert native.reset_limit == (1 if split == "train" else 3)
    assert captured["metadata_path"] == source / f"env_metadata/{split}/record_dataset_BinFill_metadata.json"
    assert captured["perceptual_variations"] is perceptual
    assert captured["mechanism_variations"] is mechanism
    assert "max_steps" not in captured and all(captured["observations"].values())
    assert "native_max_steps_argument" not in adapter.action_spec("BinFill")
    with pytest.raises(ValueError, match="exactly once"):
        adapter.make_environment(source / "env_metadata/test", "BinFill", 1, "test", True)
    monkeypatch.setitem(sys.modules, "robomme_plus", SimpleNamespace(__file__="/another/robomme_plus/__init__.py"))
    with pytest.raises(ValueError, match="different RoboMME-Plus"):
        adapter.make_environment(source / "env_metadata/test", "BinFill", 93, "test", True)


def test_plus_release_keeps_train_test_disjoint_and_all_variations():
    source = Path(__file__).resolve().parents[1] / "third_party/robomme_benchmark/src/robomme_plus"
    if not source.exists():
        pytest.skip("RoboMME benchmark submodule is not initialized")
    assert default_source() == source
    adapter = RoboMMEPlus(source)
    assert len(adapter.tasks()) == 16
    variations = [0, 0]
    for task in adapter.tasks():
        train, test = adapter.records(task, "train"), adapter.records(task, "test")
        assert len(test) == 50
        assert {r["seed"] for r in train}.isdisjoint(r["seed"] for r in test)
        for row in test:
            visual, mechanical = bool(row.get("perceptual_variation")), bool(row.get("mechanism_variation"))
            assert not (visual and mechanical)
            variations[0] += visual
            variations[1] += mechanical
    assert variations == [182, 104]
