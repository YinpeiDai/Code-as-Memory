"""A live comparison must keep experiments and incomplete scores distinct."""

import csv

import pytest

from cam.io import read, write
from cam.reporting.comparison import prepare_sources
from cam.reporting.dashboard import build_dashboard


def make_run(root, task, fresh=False, budget=0):
    write(root / "run.json", {"config": {"benchmark": "robomme_plus", "budget": budget},
                              "tasks": [task], "test_episodes": {task: [0, 1]}, "fresh_policy": fresh})
    return root


def batch(root, runs, published=False):
    write(root / "plan.json", {"runs": [{"task": task, "root": str(run)} for task, run in runs.items()]
                              if published else str(root.parent)})
    write(root / "status.json", {"tasks": {task: {"task": task, "run": str(run), "evaluation_status": "queued"}
                                           for task, run in runs.items()}})
    return str(root)


def test_comparison_excludes_canceled_initialization_and_pins_sources(tmp_path):
    old = make_run(tmp_path / "old", "MoveCube")
    new = make_run(tmp_path / "new", "MoveCube", fresh=True)
    other = make_run(tmp_path / "other", "BinFill")
    main = batch(tmp_path / "main_batch", {"MoveCube": old, "BinFill": other})
    scratch = batch(tmp_path / "scratch_batch", {"MoveCube": new}, published=True)
    spec = {"benchmark": "robomme_plus", "tasks": ["MoveCube", "BinFill"], "settings": [{"id": "demo_only",
            "sources": [{"batch": main, "exclude_tasks": ["MoveCube"]},
                        {"batch": scratch, "tasks": ["MoveCube"], "require_fresh": True}]}]}
    root = tmp_path / "site_data"
    selected = prepare_sources(root, spec)
    assert len(selected) == 2
    assert (root / "sources/demo_only/MoveCube").resolve() == new
    assert selected["sources/demo_only/MoveCube"]["initialization"] == "blank"
    assert selected["sources/demo_only/BinFill"]["initialization"] == "released code"
    assert prepare_sources(root, spec) == selected
    replacement = make_run(tmp_path / "replacement", "MoveCube", fresh=True)
    batch(tmp_path / "scratch_batch", {"MoveCube": replacement}, published=True)
    with pytest.raises(ValueError, match="run changed"):
        prepare_sources(root, spec)


def test_comparison_never_substitutes_an_initialized_run_for_a_fresh_one(tmp_path):
    run = make_run(tmp_path / "run", "MoveCube")
    source = batch(tmp_path / "batch", {"MoveCube": run})
    spec = {"benchmark": "robomme_plus", "tasks": ["MoveCube"], "settings": [{"id": "demo_only",
            "sources": [{"batch": source, "require_fresh": True}]}]}
    with pytest.raises(ValueError, match="requires a fresh policy"):
        prepare_sources(tmp_path / "site_data", spec)


def test_partial_final_budget_results_and_unstarted_arms(tmp_path):
    runs = {task: make_run(tmp_path / task, task, budget=1) for task in ("A", "B")}
    source = batch(tmp_path / "batch", runs)
    root, site = tmp_path / "comparison", tmp_path / "website"
    spec = {"title": "Test comparison", "benchmark": "robomme_plus", "tasks": ["A", "B"],
            "episodes_per_task": 2, "settings": [
                {"id": "demo_only", "label": "Demo-only", "color": "#33866b", "sources": [{"batch": source}]},
                {"id": "interaction_only", "label": "Interaction-only", "color": "#c29a52", "sources": []}]}
    write(root / "comparison.json", spec)

    def episode(task, budget, number, success, scorable=True):
        write(runs[task] / f"tasks/{task}/rollouts/test/R{budget:03}/ep{number:03}/result.json",
              {"episode": number, "maximum_rollouts": budget, "success": success, "scorable": scorable,
               "status": "success" if success else "timeout" if scorable else "harness_error"})

    episode("A", 0, 0, True)  # A previous checkpoint cannot fill missing final coverage.
    episode("A", 1, 0, True)
    episode("A", 1, 1, False, scorable=False)
    build_dashboard(root, site)
    data = read(site / "data.json")
    active, pending = data["comparison"]["settings"]
    assert active["summary"] == {"expected": 4, "recorded": 2, "scored": 1, "successes": 1,
                                  "infrastructure_errors": 1, "complete": False,
                                  "success_rate": None, "observed_success_rate": 1.0}
    assert pending["phase"] == "Not started" and pending["api_cost_usd"] is None
    assert pending["summary"]["observed_success_rate"] is None
    assert len(data["episodes"]) == 3  # Earlier evidence remains inspectable.
    assert (site / "comparison.png").is_file() and (site / "comparison.svg").is_file()
    rows = list(csv.DictReader((site / "comparison.csv").open()))
    assert rows[0]["successes"] == "1" and rows[0]["evaluated"] == "1"
    assert rows[2]["evaluated"] == ""  # No run is not a scored zero.

    episode("A", 1, 1, False)
    episode("B", 1, 0, True)
    episode("B", 1, 1, True)
    build_dashboard(root, site)
    active = read(site / "comparison.json")["settings"][0]
    assert active["phase"] == "Complete" and active["summary"]["success_rate"] == .75
