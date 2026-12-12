"""Explicit experiment comparisons over existing runs; never combine revisions."""

import csv
import io
import json
from pathlib import Path
import time

from cam.io import read, write
from cam.reporting.catalog import aggregate


def prepare_sources(root, spec):
    """Materialize only run links selected by the comparison manifest."""
    selected = {}
    for arm in spec["settings"]:
        key = arm["id"]
        if not key or Path(key).name != key or key in (".", ".."):
            raise ValueError("Comparison settings require a single path component")
        chosen = {}
        for source in arm.get("sources", []):
            path = source.get("batch")
            if source.get("pointer"):
                pointer = read(source["pointer"])
                path = pointer.get(source["batch_key"])
            if not path:
                continue  # A queued replacement has not been prepared yet.
            batch = Path(path)
            plan, status = read(batch / "plan.json"), read(batch / "status.json")
            rows = plan.get("runs")
            if not isinstance(rows, list):
                rows = [dict(row, root=row.get("run")) for row in status.get("tasks", {}).values()]
            for row in rows:
                task = row["task"]
                if (task not in spec["tasks"] or task in source.get("exclude_tasks", [])
                        or (source.get("tasks") and task not in source["tasks"])):
                    continue
                if not row.get("root"):
                    continue
                run = Path(row["root"]).resolve()
                if not (run / "run.json").is_file():
                    continue
                manifest = read(run / "run.json")
                if manifest["config"]["benchmark"] != spec["benchmark"] or manifest["tasks"] != [task]:
                    raise ValueError("Comparison source benchmark/task mismatch")
                if source.get("require_fresh") and not manifest.get("fresh_policy"):
                    raise ValueError(f"Comparison requires a fresh policy for {task}")
                if task in chosen and chosen[task]["root"] != run:
                    raise ValueError(f"Choose exactly one run for {key}/{task}")
                state = status.get("tasks", {}).get(task) or next(
                    (r for r in status.get("tasks", {}).values() if r.get("task") == task), {})
                imported = manifest.get("published_solution", {})
                initialization = (f"checkpoint R{imported['selected_checkpoint']}"
                                  if imported.get("schema") == "cam-checkpoint-evaluation/1" else
                                  "blank" if manifest.get("fresh_policy") else "released code")
                chosen[task] = {"root": run, "state": state, "initialization": initialization}
        folder = root / "sources" / key
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            if old.name not in chosen:
                if not old.is_symlink():
                    raise ValueError(f"Comparison source must be a generated link: {old}")
                old.unlink()
        for task, row in chosen.items():
            link = folder / task
            if link.is_symlink() and link.resolve() == row["root"]:
                pass
            elif link.exists() or link.is_symlink():
                raise ValueError(f"Comparison run changed; create a new comparison: {link}")
            else:
                link.symlink_to(row["root"], target_is_directory=True)
            selected[link.relative_to(root).as_posix()] = {**row, "setting": key}
    return selected


def apply_comparison(content, spec, selected):
    """Headline scores use final-budget episodes and explicit full coverage."""
    lookup = {}
    for run in content["runs"]:
        choice = selected[run["path"]]
        run.update(setting=choice["setting"], latest=True, initialization=choice["initialization"])
        state = choice["state"]
        run["evaluation_status"] = state.get("evaluation_status", state.get("status")
                                               if run["evaluation_only"] else run["evaluation_status"])
        rows = [e for e in content["episodes"] if e["run_id"] == run["id"]
                and e["kind"] == "test" and e["checkpoint"] == run["budget"]]
        run["summary"] = aggregate(rows, run["expected"])
        lookup[run["id"]] = run
    for row in content["episodes"] + content["demos"]:
        if row.get("run_id") in lookup:
            row["setting"] = lookup[row["run_id"]]["setting"]
    arms, groups = [], []
    for setting in spec["settings"]:
        runs = [r for r in content["runs"] if r["setting"] == setting["id"]]
        ids = {r["id"] for r in runs}
        rows = [e for e in content["episodes"] if e["run_id"] in ids
                and e["kind"] == "test" and e["checkpoint"] == lookup[e["run_id"]]["budget"]]
        summary = aggregate(rows, len(spec["tasks"]) * spec["episodes_per_task"])
        developing = sum(r["development_status"] in ("running", "starting") for r in runs)
        frozen = sum(r["frozen"] for r in runs)
        started = bool(setting.get("sources"))
        if summary["complete"]:
            phase = "Complete"
        elif summary["scored"]:
            phase = "Evaluating"
        elif any(r["development_status"] in ("failed", "interrupted") for r in runs):
            phase = "Needs attention"
        elif developing:
            phase = "Developing"
        elif frozen:
            phase = "Evaluation queued"
        else:
            phase = "Queued" if started else "Not started"
        metrics = [r["development"] for r in runs if r.get("development")]
        costs = [m["api_cost_usd"] for m in metrics if m["api_cost_usd"] is not None]
        cost = sum(costs) if costs else 0 if runs and all(r["evaluation_only"] for r in runs) else None
        arm = {k: v for k, v in setting.items() if k != "sources"}
        arm.update(summary=summary, phase=phase, started=started, developing=developing, frozen=frozen,
                   task_count=len(spec["tasks"]), run_count=len(runs), api_cost_usd=cost,
                   cost_estimated=any(m.get("cost_estimated") or not m.get("cost_complete") for m in metrics),
                   videos=sum(bool(e.get("video")) for e in rows), run_ids=sorted(ids))
        arms.append(arm)
        groups.append({"id": setting["id"], "benchmark": spec["benchmark"], "setting": setting["id"],
                       "scope": "evaluation", "tag": setting["label"], "tasks": sorted(ids), "summary": summary})
    content.update(name=spec["title"], default_settings={}, groups=groups,
                   comparison={"title": spec["title"], "benchmark": spec["benchmark"],
                               "tasks": spec["tasks"], "episodes_per_task": spec["episodes_per_task"],
                               "note": spec.get("note", ""), "settings": arms,
                               "figure": spec.get("figure", "bars"), "curve_series": spec.get("curve_series", [])})
    return content


def draw_rollout_curve(comparison):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(11.4, 6.6), facecolor="#fbfcf8")
    FigureCanvasAgg(figure)
    ax = figure.add_axes((.11, .16, .84, .61))
    ax.set_facecolor("#fbfcf8")
    settings = {a["id"]: a for a in comparison["settings"]}
    partial = False
    for definition, marker in zip(comparison["curve_series"], ("D", "s", "o", "^")):
        arm = settings[definition["setting"]]
        points = [(p["budget"], settings[p["setting"]]["summary"]) for p in definition["points"]]
        complete = [(x, 100*s["success_rate"]) for x, s in points if s["complete"]]
        line = "-" if len(points) > 1 else "None"
        ax.plot([p[0] for p in complete], [p[1] for p in complete], label=arm["label"],
                color=arm["color"], marker=marker, markersize=8.5, linewidth=2.5, linestyle=line, zorder=3)
        for x, summary in points:
            if not summary["scored"]:
                continue
            y = 100 * summary["observed_success_rate"]
            if not summary["complete"]:
                partial = True
                ax.plot(x, y, marker=marker, markersize=9, markerfacecolor="#fbfcf8",
                        markeredgecolor=arm["color"], markeredgewidth=2, linestyle="None", zorder=4)
            ax.annotate(f"{y:.1f}%" + ("*" if not summary["complete"] else ""), (x, y),
                        xytext=(11, 8) if x == 0 else (0, 12), textcoords="offset points",
                        ha="left" if x == 0 else "center", fontsize=12, color=arm["color"])
    ax.set_xlim(-.45, 10.8)
    ax.set_ylim(0, 105)
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="both", labelsize=13, colors="#617168", length=0, pad=9)
    ax.set_xlabel("Training rollouts (maximum)", fontsize=16, labelpad=14, color="#30453c")
    ax.set_ylabel("Success rate (%)", fontsize=16, labelpad=12, color="#30453c")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3dc", linewidth=.8)
    for name, spine in ax.spines.items():
        spine.set_visible(name in ("left", "bottom"))
        spine.set_color("#c8d2c9")
    figure.text(.04, .95, comparison["title"], fontsize=23, weight="bold", color="#183f33")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.025), ncol=2, frameon=False,
              fontsize=14, columnspacing=2.5, handlelength=2.2, labelspacing=.6)
    if partial:
        figure.text(.11, .025, "* Hollow markers show partial evaluations. Curves connect completed results only.",
                    fontsize=11, color="#617168")
    return figure


def write_exports(content, output):
    comparison = content["comparison"]
    write(output / "comparison.json", {"updated": content["updated"], **comparison})
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["setting", "task", "successes", "evaluated", "expected", "status", "initialization"])
    for arm in comparison["settings"]:
        for task in comparison["tasks"]:
            run = next((r for r in content["runs"] if r["setting"] == arm["id"] and r["task"] == task), None)
            s = run["summary"] if run else {}
            writer.writerow([arm["label"], task, s.get("successes", ""), s.get("scored", ""),
                             comparison["episodes_per_task"], run["development_status"] if run else arm["phase"],
                             run["initialization"] if run else ""])
    csv_path = output / ".comparison.csv.partial"
    csv_path.write_text(stream.getvalue())
    csv_path.replace(output / "comparison.csv")
    progress = [f"# {comparison['title']}", "", "Successful / evaluated episodes; partial coverage is not a final score.", ""]
    for arm in comparison["settings"]:
        s = arm["summary"]
        result = f"{s['successes']}/{s['scored']} successful; {s['scored']}/{s['expected']} evaluated" if s["scored"] else "no evaluated episodes"
        progress.append(f"- {arm['label']}: {arm['phase']} — {result}.")
    progress.extend(["", comparison["note"], ""])
    (output / "PROGRESS.md").write_text("\n".join(progress))
    signature = json.dumps(comparison, sort_keys=True)
    cache = output / ".comparison_figure.json"
    if cache.is_file() and read(cache).get("signature") == signature:
        return
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import rc_context

    with rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none"}):
        if comparison["figure"] == "rollout_curve":
            figure = draw_rollout_curve(comparison)
            for extension in ("svg", "png"):
                temporary = output / f".comparison-{time.time_ns()}.{extension}"
                figure.savefig(temporary, format=extension, dpi=160)
                temporary.replace(output / ("comparison." + extension))
            write(cache, {"signature": signature})
            return
        figure = Figure(figsize=(13, 5.2), facecolor="#fbfcf8")
        FigureCanvasAgg(figure)
        ax = figure.add_axes((.23, .19, .52, .62))
        ax.set_facecolor("#fbfcf8")
        settings = [s for s in comparison["settings"] if not s.get("checkpoint_only")]
        for y, arm in enumerate(settings):
            s = arm["summary"]
            ax.barh(y, 100, height=.44, color="#edf0e8", zorder=1)
            if s["scored"]:
                rate = 100 * s["observed_success_rate"]
                ax.barh(y, rate, height=.44, color=arm["color"], hatch=None if s["complete"] else "///",
                        edgecolor=arm["color"], linewidth=0, alpha=1 if s["complete"] else .75, zorder=2)
                label = f"{rate:.1f}%  ·  {s['successes']}/{s['scored']}"
                if not s["complete"]:
                    label += "\nPartial evaluation"
            else:
                label = "Awaiting evaluation" if arm["started"] else "Not started"
            ax.text(1.03, y, label, transform=ax.get_yaxis_transform(), va="center", fontsize=12, color="#30453c")
        ax.set_yticks(range(len(settings)), [a["label"] for a in settings], fontsize=15)
        ax.tick_params(axis="y", length=0, pad=18)
        ax.set_xlim(0, 100)
        ax.set_ylim(len(settings)-.5, -.5)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", labelsize=11, colors="#718077", length=0, pad=10)
        ax.set_xlabel("Success rate (%)", fontsize=12, labelpad=12, color="#53665b")
        for spine in ax.spines.values():
            spine.set_visible(False)
        figure.text(.04, .92, comparison["title"], fontsize=24, weight="bold", color="#183f33")
        figure.text(.04, .85, "Held-out task success · successful / evaluated episodes", fontsize=12, color="#617168")
        figure.text(.04, .035, f"{comparison['episodes_per_task']} episodes per task. Hatched bars show partial evaluations; unrun episodes are excluded.", fontsize=11, color="#617168")
        for extension in ("svg", "png"):
            temporary = output / f".comparison-{time.time_ns()}.{extension}"
            figure.savefig(temporary, format=extension, dpi=160)
            temporary.replace(output / ("comparison." + extension))
    write(cache, {"signature": signature})
