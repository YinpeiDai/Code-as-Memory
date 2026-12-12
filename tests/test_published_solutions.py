"""Final policies can enter the existing evaluator without demos or learning."""

from pathlib import Path
import shutil
from copy import deepcopy

import pytest

from cam.interface.base import source_hash
from cam.interface.registry import get_adapter
from cam.core.budget import Ledger
from cam.core.history import freeze, select_checkpoint
from cam.harness.jobs import learn_task
from cam.harness.prepare import validate_run
from cam.harness.solutions import load_solutions, prepare_solutions, record_hash
from cam.io import read, sha256, write
from cam.config import COMPARISON_SUITES


def test_plus_transfer_preserves_code_and_separates_target_provenance(published, tmp_path, monkeypatch):
    from cam.harness import prepare, solutions
    from cam.interface.robomme_plus.adapter import RoboMMEPlus

    solution, native, catalog = published
    source = tmp_path / "plus/robomme_plus"
    shutil.copytree(native, source)
    metadata = source / "env_metadata/test/record_dataset_BinFill_metadata.json"
    data = read(metadata)
    for record in data["records"]:
        record["seed"] += 5000
    write(metadata, data)
    original_get = solutions.get_adapter
    monkeypatch.setattr(solutions, "get_adapter", lambda name, path=None:
                        RoboMMEPlus(path or source) if name == "robomme_plus" else original_get(name, native))
    monkeypatch.setattr(prepare, "simulator_python", lambda adapter: None)
    result = prepare_solutions(tmp_path / "target", solution, catalog=catalog,
                               target_benchmark="robomme_plus", recording="results")
    root = Path(result["runs"][0]["root"])
    plan = validate_run(root)
    assert plan["config"]["benchmark"] == "robomme_plus"
    assert plan["config"]["perceptual_variations"] and plan["config"]["mechanism_variations"]
    assert plan["evaluation_only"] and plan["evaluation_api_calls"] == 0
    assert plan["dataset_reference"] is None
    target_catalog = read(root / "inputs/published_solution.json")
    assert target_catalog["transfer"]["source_catalog_sha256"] == sha256(catalog)
    assert target_catalog["transfer"]["source_solution"]["benchmark"] == "robomme"
    assert "archived_result" not in target_catalog
    assert read(root / "inputs/metadata/test/record_dataset_BinFill_metadata.json")["records"] == data["records"]
    checkpoint, _ = select_checkpoint(root / "tasks/BinFill", 0)
    assert (checkpoint / "tools/policy.py").read_bytes() == (solution / "BinFill/policy.py").read_bytes()
    assert read(checkpoint / "task.json") == read(catalog)["tasks"]["BinFill"]["task_spec"]
    assert not list(root.rglob("*.h5"))
    with pytest.raises(ValueError, match="Only explicit"):
        prepare_solutions(tmp_path / "bad", solution, catalog=catalog, target_benchmark="rmbench")
    original_interface = RoboMMEPlus.interface

    def changed_interface(self, task, depth):
        interface = original_interface(self, task, depth)
        interface["sensors"].pop("tcp")
        return interface

    monkeypatch.setattr(RoboMMEPlus, "interface", changed_interface)
    with pytest.raises(ValueError, match="compatible observations and actions"):
        prepare_solutions(tmp_path / "incompatible", solution, catalog=catalog, target_benchmark="robomme_plus")


@pytest.fixture
def published(run_factory, dataset, tmp_path):
    source = run_factory()
    task = source / "tasks/BinFill"
    freeze(read(task / "state/config.json"))
    data, native = dataset
    adapter = get_adapter("robomme", native)
    solution = tmp_path / "solutions/robomme/demo_only_3"
    target = solution / "BinFill/policy.py"
    target.parent.mkdir(parents=True)
    target.write_bytes((task / "policy/tools/policy.py").read_bytes())
    plan = read(source / "run.json")
    spec = {
        "schema": "cam-solutions/1", "benchmark": "robomme", "experiment": "demo_only_3",
        "benchmark_source_sha256": source_hash(adapter), "evaluation_config": plan["config"],
        "tasks": {"BinFill": {
            "task_spec": read(task / "policy/task.json"), "code_sha256": {"policy.py": sha256(target)},
            "test_records_sha256": record_hash(adapter.records("BinFill", "test")),
            "interface_sha256": record_hash(adapter.interface("BinFill", True)),
        }},
    }
    catalog = tmp_path / "configs/solutions/robomme/demo_only_3.json"
    write(catalog, spec)
    # Published evaluation must work with no historical run or demo H5 remaining.
    shutil.rmtree(source)
    shutil.rmtree(data)
    return solution, native, catalog


@pytest.mark.parametrize("mode", ["demos", "interaction", "both"])
def test_plus_adaptation_imports_only_matching_code_and_remains_learnable(published, raw, tmp_path, monkeypatch, mode):
    from cam.config import RunConfig
    from cam.data.extract import extract
    from cam.harness import prepare

    solution, native, catalog = published
    spec = read(catalog)
    spec["archived_result"] = {"private_feedback": "NEVER_EXPOSE_HISTORY"}
    write(catalog, spec)
    demos = tmp_path / "plus_demos"
    extract(raw[0], demos, benchmark="robomme_plus", benchmark_source=native,
            count=3, workers=1, videos=False)
    monkeypatch.setattr(prepare, "simulator_python", lambda adapter: None)
    config = RunConfig("robomme_plus", mode, budget=0 if mode == "demos" else 10,
                       training_seed_count=None, both_protocol="v2" if mode == "both" else None)
    result = prepare.prepare_runs(tmp_path / "adaptation", demos, config,
                                  benchmark_source=native, initial_solution=solution)
    root = Path(result["runs"][0]["root"])
    manifest = validate_run(root)
    folder = root / "tasks/BinFill"
    assert not manifest["fresh_policy"] and not manifest.get("evaluation_only")
    assert manifest["demonstrations_per_task"] == {"BinFill": 0 if mode == "interaction" else 3}
    assert (folder / "demonstrations").exists() == (mode != "interaction")
    assert manifest["initial_policy"]["kind"] == "user_requested_solution_adaptation"
    assert not manifest["initial_policy"]["test_feedback_imported"]
    assert "NEVER_EXPOSE_HISTORY" not in str(manifest)
    prompt = (folder / "prompt.md").read_text()
    assert "Adapt the supplied regular RoboMME" in prompt
    assert ("Zero simulator attempts are allowed" in prompt) == (mode == "demos")
    if mode == "interaction":
        assert "Assigned expert demonstrations: 0; demonstration IDs: []" in prompt
        assert "counted training-rollout feedback" in prompt
    assert "keeping its task strategy" not in prompt and "NEVER_EXPOSE_HISTORY" not in prompt
    original = (solution / "BinFill/policy.py").read_bytes()
    assert (folder / "workspace/tools/policy.py").read_bytes() == original
    cfg = read(folder / "state/config.json")
    ledger = Ledger(cfg["ledger"])
    assert not ledger.config().get("sealed", False) and ledger.rows() == []
    assert not (folder / "policy/freeze.json").exists()
    assert not (folder / "logs/completion.json").exists()
    assert "few-shot adaptation" in (root / "README.md").read_text()
    (folder / "workspace/tools/policy.py").write_text("# learner edit\n")
    assert (solution / "BinFill/policy.py").read_bytes() == original
    (root / "inputs/initial_policy/tools/policy.py").write_text("# tampered\n")
    with pytest.raises(ValueError, match="changed"):
        validate_run(root)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_versioned_solution_discovers_matching_catalog(published, version):
    solution, _, catalog = published
    target = solution.parent / version / solution.name
    target.parent.mkdir()
    solution.rename(target)
    target_catalog = catalog.parent / version / catalog.name
    target_catalog.parent.mkdir()
    catalog.rename(target_catalog)
    spec, tasks, imported = load_solutions(target)
    assert tasks == ["BinFill"]
    assert imported["provenance"]["catalog_sha256"] == sha256(target_catalog)
    assert imported["files"]["BinFill"]["tools/policy.py"] == (target / "BinFill/policy.py").read_bytes()
    assert spec["benchmark"] == "robomme"


@pytest.mark.parametrize("benchmark,mode,budget", [("robomme", "demos", 0), ("robomme", "both", 3)])
def test_solution_adaptation_rejects_other_protocols(published, benchmark, mode, budget):
    from cam.config import RunConfig
    from cam.harness.solutions import initial_solutions

    solution, native, _ = published
    with pytest.raises(ValueError, match="RoboMME-Plus"):
        initial_solutions(solution, RunConfig(benchmark, mode, budget=budget,
                                             both_protocol="v2" if mode == "both" else None),
                          ["BinFill"], get_adapter("robomme_plus", native))


def test_prepare_frozen_evaluation_without_data_or_model(published, tmp_path, monkeypatch):
    from cam.harness import prepare

    solution, native, _ = published

    def forbidden(*args, **kwargs):
        raise AssertionError("Published evaluation cannot load demos or select training seeds")

    monkeypatch.setattr(prepare, "validate_dataset", forbidden)
    monkeypatch.setattr(prepare, "training_schedule", forbidden)
    monkeypatch.setattr(prepare, "render", forbidden)
    result = prepare_solutions(tmp_path / "eval", solution, benchmark_source=native, timetag="test")
    root = Path(result["runs"][0]["root"])
    plan = validate_run(root, full_data=True)
    assert plan["evaluation_only"] and not plan["fresh_policy"]
    assert plan["dataset_reference"] is None
    assert plan["raw_data_reference"] is None
    assert plan["demonstrations_per_task"] == {"BinFill": 0}
    assert plan["test_episodes"] == {"BinFill": [0, 1, 2]}
    task = root / "tasks/BinFill"
    assert not (task / "demonstrations").exists()
    assert not list(root.rglob("*.h5"))
    cfg = read(task / "state/config.json")
    ledger = Ledger(cfg["ledger"])
    assert ledger.config()["sealed"] and ledger.rows() == []
    assert cfg["train_episodes"] == []
    checkpoint, frozen = select_checkpoint(task, 0)
    assert frozen["training"]["attempts"] == 0
    assert (checkpoint / "tools/policy.py").read_bytes() == (solution / "BinFill/policy.py").read_bytes()
    assert "no model calls" in (root / "README.md").read_text()
    with pytest.raises(ValueError, match="already frozen"):
        learn_task(root, "BinFill", 0)
    with pytest.raises(ValueError, match="sealed"):
        ledger.reserve(cfg, 0)
    with pytest.raises(FileExistsError):
        prepare_solutions(tmp_path / "eval", solution, benchmark_source=native, timetag="test")
    (checkpoint / "tools/policy.py").write_text("changed")
    with pytest.raises(ValueError, match="integrity"):
        select_checkpoint(task, 0)


def test_ood_evaluation_pins_new_identities_and_routes_native_split(published, tmp_path, monkeypatch):
    from cam.harness import broker
    from cam.interface.robomme.adapter import RoboMME

    solution, native, catalog = published
    rows = [{"episode": i, "seed": 9000 + i, "difficulty": "ood"} for i in range(2)]
    write(native / "env_metadata/ood_test/record_dataset_BinFill_metadata.json", {"records": rows})
    result = prepare_solutions(tmp_path / "ood", solution, benchmark_source=native,
                               recording="results", evaluation_split="ood_test")
    root = Path(result["runs"][0]["root"])
    plan = validate_run(root)
    assert plan["evaluation_split"] == "ood_test"
    assert plan["test_episodes"] == {"BinFill": [0, 1]}
    assert plan["evaluation_only"] and plan["evaluation_api_calls"] == 0
    assert read(root / "inputs/metadata/test/record_dataset_BinFill_metadata.json")["records"] == rows
    provenance = read(root / "inputs/published_solution.json")
    assert provenance['native_max_steps_argument'] == 1500
    assert provenance["transfer"]["source_catalog_sha256"] == sha256(catalog)
    assert provenance["transfer"]["source_solution"]["benchmark_source_sha256"] != plan["benchmark_hash"]
    checkpoint, frozen = select_checkpoint(root / "tasks/BinFill", 0)
    assert frozen["training"]["attempts"] == 0
    assert (checkpoint / "tools/policy.py").read_bytes() == (solution / "BinFill/policy.py").read_bytes()
    assert read(checkpoint / "task.json") == read(catalog)["tasks"]["BinFill"]["task_spec"]
    assert not list(root.rglob("*.h5"))
    calls = []

    def native_probe(self, metadata, task, episode, split, depth):
        calls.append((split, read(metadata / f"record_dataset_{task}_metadata.json")["records"]))
        raise RuntimeError("Stop before simulator creation")

    monkeypatch.setattr(RoboMME, "make_environment", native_probe)
    episode = broker.run_episode(root, "BinFill", 0, "test")
    assert calls == [("ood_test", rows)]
    assert episode["native_split"] == "ood_test" and episode["difficulty"] == "ood"
    assert not episode["scorable"]


@pytest.mark.parametrize("fault", ["overlap", "difficulty", "interface", "regular_test"])
def test_ood_evaluation_rejects_incompatible_or_leaked_inputs(published, tmp_path, fault):
    solution, native, catalog = published
    row = {"episode": 0, "seed": 9000, "difficulty": "ood"}
    if fault == "overlap":
        row["seed"] = read(native / "env_metadata/train/record_dataset_BinFill_metadata.json")["records"][0]["seed"]
    elif fault == "difficulty":
        row["difficulty"] = "hard"
    elif fault == "interface":
        spec = read(catalog)
        spec["tasks"]["BinFill"]["interface_sha256"] = "changed"
        write(catalog, spec)
    else:
        path = native / "env_metadata/test/record_dataset_BinFill_metadata.json"
        data = read(path)
        data["records"][0]["seed"] += 1
        write(path, data)
    write(native / "env_metadata/ood_test/record_dataset_BinFill_metadata.json", {"records": [row]})
    with pytest.raises(ValueError):
        prepare_solutions(tmp_path / "ood", solution, benchmark_source=native, evaluation_split="ood_test")
    assert not (tmp_path / "ood").exists()


@pytest.mark.parametrize("fault", ["code", "extra", "symlink", "memory", "metadata", "interface", "benchmark"])
def test_reject_changed_published_inputs(published, tmp_path, fault):
    solution, native, catalog = published
    spec = read(catalog)
    item = spec["tasks"]["BinFill"]
    path = solution / "BinFill/policy.py"
    if fault == "code":
        path.write_text("raise RuntimeError('never execute on host')")
    elif fault == "extra":
        (path.parent / "scratch.py").write_text("# intermediate code is not published")
    elif fault == "symlink":
        external = tmp_path / "external.py"
        path.rename(external)
        path.symlink_to(external)
    elif fault == "memory":
        item["task_spec"]["task"] = "OtherTask"
    elif fault == "metadata":
        item["test_records_sha256"] = "wrong"
    elif fault == "interface":
        item["interface_sha256"] = "wrong"
    else:
        spec["benchmark_source_sha256"] = "wrong"
    write(catalog, spec)
    with pytest.raises(ValueError):
        prepare_solutions(tmp_path / "eval", solution, benchmark_source=native)
    assert not (tmp_path / "eval").exists()


def test_shipped_rmbench_final_policies_are_complete_code_only():
    repo = Path(__file__).resolve().parents[1]
    for experiment, count in [("demo_only_25", 250), ("demo_only_50", 496)]:
        solution = repo / "solutions/rmbench" / experiment
        spec, tasks, loaded = load_solutions(solution)
        assert len(tasks) == 10
        assert sum(row["assigned_demos"] for row in spec["tasks"].values()) == count
        assert all(path.suffix == ".py" for path in solution.rglob("*") if path.is_file() and path != solution / "README.md")
        for task in tasks:
            assert loaded["files"][task]["task.json"]
            assert spec["tasks"][task]["training_attempts"] == 0
        if experiment == "demo_only_50":
            assert spec["tasks"]["swap_blocks"]["source_run_tag"] == "20261108T150726_925267Z_swap_blocks_fresh"


def test_shipped_robomme_25_demo_policies_match_the_795_of_800_release():
    repo = Path(__file__).resolve().parents[1]
    solution = repo / "solutions/robomme/demo_only_25"
    spec, tasks, loaded = load_solutions(solution)
    assert len(tasks) == 16
    assert spec["archived_result"] == {
        "expected": 800, "scored": 800, "successes": 795, "success_rate": 795 / 800
    }
    assert sum(row["assigned_demos"] for row in spec["tasks"].values()) == 400
    assert sum(row["archived_result"]["successes"] for row in spec["tasks"].values()) == 795
    assert all(p.suffix == ".py" for p in solution.rglob("*") if p.is_file() and p != solution / "README.md")
    assert spec["evaluation_config"]["depth"] is True
    assert spec["evaluation_config"]["budget"] == 0
    for task in tasks:
        item = spec["tasks"][task]
        assert item["training_attempts"] == item["source_checkpoint"] == 0
        assert item["source_run_tag"] == "regular_demo_v2_restart_20261105_040321"
        assert loaded["files"][task]["task.json"]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_shipped_plus_policies_match_complete_results_and_shared_benchmark(version):
    from cam.interface.base import source_hash

    repo = Path(__file__).resolve().parents[1]
    report = read(repo / "docs/results/robomme_plus.json")
    assert set(report["versions"]) == {"v1", "v2"}
    settings = report["versions"][version]["settings"]
    expected = {"demo_only"} | {
        f"{mode}_R{cap}" for mode in ("interaction_only", "demo_interaction")
        for cap in (1, 3, 5, 10)
    }
    assert set(settings) == expected
    adapter = get_adapter("robomme_plus")
    assert adapter.source == repo / "third_party/robomme_benchmark/src/robomme_plus"
    benchmark_hash = source_hash(adapter)
    for setting, result in settings.items():
        spec, tasks, loaded = load_solutions(repo / "solutions/robomme_plus" / version / setting)
        assert set(tasks) == set(report["tasks"]) and len(tasks) == 16
        assert spec["training_data_version"] == version
        assert spec["training_data_revision"] == report["versions"][version]["training_data_revision"]
        assert spec["benchmark_source_sha256"] == benchmark_hash
        assert spec["evaluation_config"]["budget"] == 0
        assert spec["evaluation_config"]["perceptual_variations"] is True
        assert spec["evaluation_config"]["mechanism_variations"] is True
        assert loaded["provenance"]["learning_performed"] is False
        assert result["complete"] and result["scored"] == result["expected"] == 800
        assert spec["archived_result"] == {k: result[k] for k in ("expected", "scored", "successes")}
        assert sum(r["successes"] for r in result["tasks"].values()) == result["successes"]
        cap = 0 if setting == "demo_only" else int(setting.rsplit("R", 1)[1])
        for task in tasks:
            item = spec["tasks"][task]
            assert item["requested_checkpoint"] == cap
            assert 0 <= item["training_attempts"] <= cap
            assert item["test_records_sha256"] == record_hash(adapter.records(task, "test"))
            assert item["interface_sha256"] == record_hash(adapter.interface(task, True))
            stats = result["tasks"][task]
            assert stats["complete"] and stats["scored"] == stats["expected"] == 50
            assert item["archived_result"] == {k: stats[k] for k in ("expected", "scored", "successes")}


def test_cli_solution_path_does_not_require_dataset_or_config(monkeypatch, capsys):
    from cam import cli
    from cam.harness import solutions

    calls = []
    monkeypatch.setattr(solutions, "prepare_solutions", lambda *args: calls.append(args) or {"runs": []})
    assert cli.main(["prepare", "out", "--solution", "solutions/rmbench/demo_only_50", "--tasks", "swap_blocks"]) == 0
    assert calls[0][2] == ["swap_blocks"]
    assert calls[0][-1] is None
    assert '"runs"' in capsys.readouterr().out


def test_rmbench_observed_motion_catalogs_preserve_code_and_historical_provenance():
    repo = Path(__file__).resolve().parents[1]
    adapter = get_adapter("rmbench")
    for experiment in ("demo_only_25", "demo_only_50"):
        solution = repo / "solutions/rmbench" / experiment
        old_path = repo / "configs/solutions/rmbench" / (experiment + ".json")
        old = read(old_path)
        catalog = old_path.with_name(experiment + "_observed_motion.json")
        new, tasks, loaded = load_solutions(solution, catalog=catalog)
        assert new["interface_revision"]["source_catalog_sha256"] == sha256(old_path)
        assert new["experiment"] == experiment + "_observed_motion"
        assert new["evaluation_config"] == old["evaluation_config"]
        assert new["benchmark_source_sha256"] == old["benchmark_source_sha256"]
        for task in tasks:
            item = new["tasks"][task]
            interface = adapter.interface(task, new["evaluation_config"]["depth"])
            assert item["interface_sha256"] == record_hash(interface)
            assert item["source_interface_sha256"] == old["tasks"][task]["interface_sha256"]
            assert {k: v for k, v in item.items() if k not in ("interface_sha256", "source_interface_sha256")} == {
                k: v for k, v in old["tasks"][task].items() if k != "interface_sha256"
            }
            assert loaded["files"][task]["tools/policy.py"] == (solution / task / "policy.py").read_bytes()


@pytest.mark.parametrize("arm,demos,attempts,successes", [
    ("demo_only_25", 25, 0, [10, 44, 50, 48, 1]),
    ("demo_only_50", 50, 0, [43, 41, 45, 31, 15]),
    ("demo_interaction_50", 50, 50, [50] * 5),
])
def test_shipped_mikasa_comparison_policies(arm, demos, attempts, successes):
    repo = Path(__file__).resolve().parents[1]
    name = "mikasa_robo_vla_suite"
    spec, tasks, loaded = load_solutions(repo / "solutions" / name / arm)
    assert tasks == list(COMPARISON_SUITES[name]["tasks"])
    assert spec["suite"] == spec["evaluation_config"]["suite"] == name
    assert spec["benchmark"] == spec["evaluation_config"]["benchmark"] == "mikasa_robo"
    assert spec["evaluation_config"]["budget"] == 0 and loaded["provenance"]["learning_performed"] is False
    for task, successes in zip(tasks, successes):
        row = spec["tasks"][task]
        assert row["assigned_demos"] == demos
        assert row["training_attempts"] == row["source_checkpoint"] == attempts
        assert row["archived_result"] == {"successes": successes, "scored": 50, "expected": 50, "success_rate": successes / 50}
        assert row["physics_backend"] == ("gpu" if task == "ShellGameTouch-VLA-v0" else "cpu")
        assert all(len(row[k]) == 64 for k in ("source_harness_sha256", "source_prompt_sha256", "source_program_hash"))


@pytest.mark.parametrize("fault", ["missing_suite", "missing_config_suite", "extra_task", "wrong_benchmark"])
def test_reject_comparison_catalog_namespace_mismatch(tmp_path, fault):
    repo = Path(__file__).resolve().parents[1]
    solution = repo / "solutions/mikasa_robo_vla_suite/demo_only_25"
    spec = read(repo / "configs/solutions/mikasa_robo_vla_suite/demo_only_25.json")
    if fault == "missing_suite":
        spec.pop("suite")
    elif fault == "missing_config_suite":
        spec["evaluation_config"].pop("suite")
    elif fault == "extra_task":
        spec["tasks"]["TakeItBack-VLA-v0"] = deepcopy(next(iter(spec["tasks"].values())))
    else:
        spec["evaluation_config"]["benchmark"] = "robomme"
    catalog = tmp_path / "catalog.json"
    write(catalog, spec)
    with pytest.raises(ValueError, match="suite"):
        load_solutions(solution, catalog, tasks=["ShellGameTouch-VLA-v0"])
