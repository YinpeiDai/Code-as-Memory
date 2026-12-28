"""Launch-time assertions on a prepared study.

These are the study's own policy, not a method's configuration shape, so they are
checked once by the host before an agent starts rather than inside either
method's harness: the model and effort both methods use, the absence of any
external model, the demonstration and attempt counts, and the split separation.

Every check returns a named result so the record of what was verified is part of
the run, not a claim in a commit message.
"""

from pathlib import Path

from cam.io import read, write

from cam_baselines.ledger import Study
from cam_baselines.settings import CLOCK_SECONDS, demonstration_count, setting

#: The coding agent both methods use, so the comparison is of methods, not models.
CODING = {
    "agent": "claude_code",
    "model": "claude-opus-5-5",
    "reasoning_effort": "high",
    "external_models": [],
}


def check(root, *, expected_setting=None, expected_method=None):
    """Audit a prepared study. Returns a report; ``ok`` is false if anything failed."""
    root = Path(root).resolve()
    study = Study(root)
    record = study.record()
    entry = setting(record["setting"])
    results = []

    def assert_(name, condition, detail=""):
        results.append({"check": name, "ok": bool(condition), "detail": detail})

    assert_("study_schema", record.get("schema") == "cam-baselines-study/1", record.get("schema"))
    assert_("method", record["method"] in ("rax", "aspire"), record["method"])
    if expected_method:
        assert_("method_matches", record["method"] == expected_method, record["method"])
    if expected_setting:
        assert_("setting_matches", record["setting"] == expected_setting, record["setting"])
    assert_("benchmark_matches_setting", record["benchmark"] == entry["benchmark"],
            f"{record['benchmark']} vs {entry['benchmark']}")
    assert_("coding_pinned", record.get("coding") == CODING, str(record.get("coding")))
    assert_("source_pinned", bool(record.get("benchmark_source_sha256")))

    tasks = record["tasks"]
    assert_("task_list_matches_setting", sorted(tasks) == sorted(entry["tasks"]),
            f"{len(tasks)} of {len(entry['tasks'])}")

    for task, item in sorted(tasks.items()):
        demos = [int(v) for v in item["demonstrations"]]
        held = [int(v) for v in item["test_episodes"]]
        assert_(f"{task}:demonstrations_unique", len(set(demos)) == len(demos))
        #: The nominal count, or this task's own where the plan varies it:
        #: RoboMME-Plus assigns MoveCube five demonstrations and the rest three.
        nominal = demonstration_count(record["setting"], task)
        assert_(f"{task}:demonstrations_within_setting",
                len(demos) <= nominal,
                f"{len(demos)} of at most {nominal}")
        #: One attempt per assigned identity, except where the published
        #: protocol cycles the assignment -- RoboMME-Plus's ten over three.
        expected_attempts = (
            entry["attempts"] if entry.get("cycle_identities")
            else min(entry["attempts"], len(demos)) if entry["attempts"] else 0
        )
        assert_(f"{task}:attempts_match_setting",
                int(item["attempts"]) == expected_attempts,
                str(item["attempts"]))
        assert_(f"{task}:held_out_count", len(held) == entry["test_episodes"],
                f"{len(held)} of {entry['test_episodes']}")
        assert_(f"{task}:held_out_unique", len(set(held)) == len(held))
        assert_(f"{task}:clock", float(item["clock_seconds"]) == float(CLOCK_SECONDS),
                str(item["clock_seconds"]))
        assert_(f"{task}:seeds_disjoint", *_seeds_disjoint(root, task, demos, held))
        assert_(f"{task}:not_frozen_before_launch", study.sealed(task) is None)
        assert_(f"{task}:no_attempts_yet", study.used(task) == 0)

    report = {
        "schema": "cam-baselines-preflight/1",
        "root": str(root),
        "method": record["method"],
        "setting": record["setting"],
        "setting_id": record["setting_id"],
        "benchmark": record["benchmark"],
        "benchmark_source_sha256": record.get("benchmark_source_sha256"),
        "checks": results,
        "failed": [r["check"] for r in results if not r["ok"]],
        "ok": all(r["ok"] for r in results),
    }
    write(root / "preflight.json", report)
    return report


def _seeds_disjoint(root, task, demos, held):
    """No assigned training identity may share a seed with a held-out episode."""
    try:
        train = {
            int(r["episode"]): int(r["seed"])
            for r in read(root / "inputs/metadata/train"
                          / f"record_dataset_{task}_metadata.json")["records"]
        }
        test = {
            int(r["seed"])
            for r in read(root / "inputs/metadata/test"
                          / f"record_dataset_{task}_metadata.json")["records"]
        }
    except (OSError, KeyError) as exc:
        return False, f"metadata unreadable: {exc}"
    shared = sorted(e for e in demos if train.get(e) in test)
    return not shared, f"shared seeds for episodes {shared}" if shared else ""
