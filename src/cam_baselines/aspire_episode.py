"""Run one ASPIRE program on one budgeted episode of a task.

ASPIRE ships no agent loop for a simulated benchmark: upstream drives its
Code-as-Policy campaigns from a coding agent that writes a program, runs it with
``cap-harness run``, reads the run directory and writes the next version. This is
the ``cap-harness run`` of that loop for the Robot Memory studies -- the one
command a task's development workspace may call.

It exists rather than the workspace calling ``cap_harness.cam_bench.run``
directly because of the identity protocol. A counted attempt must use the next
assigned reset identity, and the ledger refuses any other, so something has to
resolve it. Resolving it here keeps the study out of the development workspace:
the method names a program and a purpose, never an episode.
"""

import argparse
import json
import os
from pathlib import Path
import sys


def held_out_collection(study_root):
    """The metadata collection this study's held-out episodes are drawn from."""
    from cam_baselines.ledger import Study
    from cam_baselines.settings import held_out_split

    return held_out_split(Study(study_root).record()["setting"])


def resolve(study_root, task, purpose):
    """The reset identity this episode must use, from the ledger's own schedule."""
    from cam_baselines.ledger import Study, next_identity

    study = Study(Path(study_root))
    entry = study.task(task)
    if purpose == "evaluation":
        raise ValueError("A held-out episode names its own identity")
    assigned = [int(value) for value in entry["demonstrations"]]
    budget = int(entry["attempts"])
    used = study.used(task)
    if used >= budget:
        raise SystemExit(
            f"{task}: the development attempt budget is spent ({used}/{budget}). "
            "No further rollouts; submit the program you have."
        )
    return next_identity(assigned, used)


class Overran(BaseException):
    """The episode outlived its wall clock, so this process must stop."""


def bound(study_root, task, *, margin=300.0):
    """Stop this process once the episode's own limit is well past.

    ``Episode`` marks an expired episode ``timeout`` from its own timer, which
    is what the ledger records, but marking it cannot make a spinning program
    return: the episode is scored and the process keeps burning a card. So the
    limit is enforced here too, late enough that the episode has already
    recorded its own outcome, and repeating so that a program catching broad
    exceptions only delays it. ``BaseException`` is deliberate -- ``except
    Exception`` in program code must not swallow the stop.
    """
    import signal

    from cam_baselines.ledger import Study
    from cam_baselines.settings import episode_config

    setting = Study(Path(study_root)).record()["setting"]
    limit = float(episode_config(setting, task).get("episode_seconds", 1800))

    def stop(signum, frame):
        raise Overran(
            f"the episode passed its {limit:.0f}s wall clock and did not return"
        )

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, limit + margin, 60.0)
    return limit + margin


def snapshot(study_root, task, program, *, attempt):
    """Keep the program this counted attempt ran, by the attempt it stood at.

    An adaptation development is a sequence of candidates, and what the k-shot
    reading needs is the one that stood before attempt k+1 -- chosen by its
    position in the sequence, never by what it scores on held-out episodes. The
    program is a single file of a few kilobytes, so keeping every version costs
    nothing beside the rest of a run.
    """
    import hashlib
    import shutil
    import time

    source = Path(program).read_bytes()
    folder = Path(study_root) / "development" / task / "candidates" / f"attempt-{attempt:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(program, folder / "program.py")
    (folder / "candidate.json").write_text(json.dumps({
        "task": task, "attempt": int(attempt), "source": str(program),
        "sha256": hashlib.sha256(source).hexdigest(), "bytes": len(source),
        "recorded": time.time(),
    }, indent=2) + "\n")
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--program", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--purpose", default="exploration")
    parser.add_argument("--identity", type=int, default=None,
                        help="Held-out episodes only; a counted attempt takes the next assigned.")
    args = parser.parse_args(argv)

    from cap_harness.cam_bench.run import run

    identity = args.identity
    attempt = None
    if args.purpose != "evaluation":
        identity = resolve(args.study, args.task, args.purpose)
        from cam_baselines.ledger import Study

        #: The ordinal this attempt will be once it is reserved.
        attempt = Study(Path(args.study)).used(args.task) + 1
    elif identity is None:
        raise SystemExit("A held-out episode must name its identity")
    program = Path(args.program)
    if not program.is_file():
        raise SystemExit(f"No program at {program}")
    if attempt is not None:
        snapshot(args.study, args.task, program, attempt=attempt)
    bound(args.study, args.task)
    try:
        outcome = run(
            benchmark=args.benchmark,
            study_root=args.study,
            output_root=args.output,
            task=args.task,
            identity=int(identity),
            program=str(program),
            purpose=args.purpose,
            collection=held_out_collection(args.study) if args.purpose == "evaluation"
            else "train",
        )
    except BaseException as exc:
        # The attempt is spent either way -- the ledger reserves it before any
        # simulator exists -- so report the failure as the episode's outcome
        # rather than only as a traceback, and keep the exit status non-zero.
        print(json.dumps({
            "task": args.task,
            "identity": int(identity),
            "purpose": args.purpose,
            "error": f"{type(exc).__name__}: {exc}",
        }))
        raise
    outcome.update(task=args.task, identity=int(identity), purpose=args.purpose,
                   program=str(program))
    print(json.dumps(outcome))
    return 0


if __name__ == "__main__":
    sys.exit(main())
