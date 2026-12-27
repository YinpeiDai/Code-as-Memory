"""The study record, attempt ledger and per-task development clock.

One :class:`Study` is one (method, benchmark, setting) triple: its own root, its
own ledger, its own clock. No evidence is pooled across studies.

Three rules this module exists to enforce, all of them CaM's:

1. An attempt is committed *before* the simulator is constructed, so a failed
   setup still spends it. There are no refunds.
2. The identity schedule is CaM's ``demo_cycle``: the N counted attempts use
   exactly the N assigned demonstration reset identities, each once, in assigned
   order, across every code revision, worker and resumed session. No other
   training identity is ever offered, and held-out identities are not reachable.
3. The per-task development wall clock is cumulative and survives resumes.

The ledger stores a method-supplied opaque program digest. It deliberately knows
nothing about either method's program format -- RAX bundles and ASPIRE skill
libraries are not CaM checkpoints, and the host does not model them.
"""

from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path
import random
import sqlite3
import time

#: Counted purposes. Every one of these consumes an attempt, including a failed
#: setup, a preview, a rehearsal and a verifier run -- as in CaM.
PURPOSES = ("exploration", "rehearsal", "verification", "evaluation")
#: Development purposes draw on the task's attempt budget; evaluation does not.
COUNTED = ("exploration", "rehearsal", "verification")
OUTCOMES = ("success", "fail", "timeout", "error", "harness_error")
#: Read-only grace after the clock expires: submit an existing eligible program,
#: no edits and no rollouts (plan Section 2, decision 2).
WRAP_UP_SECONDS = 120
#: How long a worker waits for the ledger's write lock. The ledger lives on the
#: shared filesystem, where a held-out batch commits from a dozen workers at
#: once and a single metadata round trip can take seconds, so a short wait loses
#: episodes to the host rather than to the method.
LOCK_WAIT_SECONDS = 600
#: Retries of a whole transaction after the wait above still times out.
LOCK_RETRIES = 6


def _patient(method):
    """Retry a whole ledger transaction when the write lock stays busy.

    Retrying the transaction, rather than the statement, is what makes this
    safe: :meth:`Study.connect` commits through ``with db``, so a transaction
    that raises is rolled back whole and nothing it inserted survives to be
    inserted twice. A caller that loses the race therefore sees a slower
    ledger, never a double-counted attempt.
    """

    @wraps(method)
    def patiently(*arguments, **keywords):
        for remaining in reversed(range(LOCK_RETRIES + 1)):
            try:
                return method(*arguments, **keywords)
            except sqlite3.OperationalError as error:
                if not remaining or "locked" not in str(error).lower():
                    raise
                # Spread the retries, so workers that collided once do not
                # collide again in step.
                time.sleep(random.uniform(1.0, 5.0))

    return patiently


class BudgetError(RuntimeError):
    """The request is refused by the protocol; the caller must not retry it."""


class ClockError(RuntimeError):
    """The task's development clock has expired."""


def next_identity(assigned, used):
    """CaM's ``demo_cycle``: assigned order, cycling only if attempts exceed demos."""
    if not assigned:
        raise BudgetError("No training identities are assigned to this task")
    return assigned[used % len(assigned)]


class Study:
    """The host-owned record of one study. Methods reach it only through tools."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / "attempts.sqlite3"

    # -- construction ----------------------------------------------------

    @classmethod
    def create(cls, root, record):
        """Write ``study.json`` and an empty ledger. Refuses to overwrite either."""
        study = cls(root)
        if study.path.exists() or (study.root / "study.json").exists():
            raise FileExistsError(f"A study already exists at {study.root}")
        for key in ("method", "benchmark", "setting", "tasks"):
            if key not in record:
                raise ValueError(f"Study record is missing {key}")
        tasks = record["tasks"]
        for task, entry in tasks.items():
            for key in ("demonstrations", "attempts", "test_episodes", "clock_seconds"):
                if key not in entry:
                    raise ValueError(f"Task {task} is missing {key}")
            assigned = [int(v) for v in entry["demonstrations"]]
            if len(set(assigned)) != len(assigned):
                raise ValueError(f"Task {task} repeats an assigned identity")
            # Train and held-out episodes are numbered within their own split, so
            # the two index sets legitimately overlap. Seed disjointness is the
            # property that matters and it is checked where the splits are pinned.
            if int(entry["attempts"]) and not assigned:
                raise ValueError(f"Task {task} has attempts but no assigned identity")
        study.root.mkdir(parents=True, exist_ok=True)
        with study.connect(create=True) as db:
            db.executescript("""
                CREATE TABLE protocol (record TEXT NOT NULL);
                CREATE TABLE attempts (
                    id INTEGER PRIMARY KEY,
                    task TEXT NOT NULL,
                    identity INTEGER NOT NULL,
                    purpose TEXT NOT NULL,
                    counted INTEGER NOT NULL,
                    program_digest TEXT NOT NULL,
                    started REAL NOT NULL,
                    updated REAL NOT NULL,
                    state TEXT NOT NULL,
                    outcome TEXT,
                    steps INTEGER NOT NULL DEFAULT 0,
                    step_calls INTEGER NOT NULL DEFAULT 0,
                    error TEXT);
                CREATE TABLE clock (
                    task TEXT PRIMARY KEY,
                    budget REAL NOT NULL,
                    elapsed REAL NOT NULL DEFAULT 0,
                    opened REAL,
                    sessions INTEGER NOT NULL DEFAULT 0,
                    expired INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE seal (task TEXT PRIMARY KEY, sealed REAL NOT NULL, digest TEXT);
            """)
            db.execute("INSERT INTO protocol VALUES (?)", (json.dumps(record, sort_keys=True),))
            for task, entry in tasks.items():
                db.execute(
                    "INSERT INTO clock (task, budget) VALUES (?,?)",
                    (task, float(entry["clock_seconds"])),
                )
        (study.root / "study.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        return study

    @contextmanager
    def connect(self, create=False):
        if not create and not self.path.exists():
            raise FileNotFoundError(f"No ledger at {self.path}")
        db = sqlite3.connect(self.path, timeout=LOCK_WAIT_SECONDS)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @_patient
    def record(self):
        with self.connect() as db:
            return json.loads(db.execute("SELECT record FROM protocol").fetchone()[0])

    def task(self, name):
        entry = self.record()["tasks"].get(name)
        if entry is None:
            raise BudgetError(f"Unassigned task: {name}")
        return entry

    # -- clock -----------------------------------------------------------

    @_patient
    def open_clock(self, task):
        """Begin or resume the task's development session. Returns seconds left."""
        self.task(task)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM clock WHERE task=?", (task,)).fetchone()
            if row["opened"] is not None:
                raise ClockError(f"A development session is already open for {task}")
            remaining = row["budget"] - row["elapsed"]
            if remaining <= 0 or row["expired"]:
                raise ClockError(f"The development clock for {task} is exhausted")
            db.execute(
                "UPDATE clock SET opened=?, sessions=sessions+1 WHERE task=?",
                (time.time(), task),
            )
        return remaining

    @_patient
    def close_clock(self, task):
        """Accumulate the open session. Idempotent if no session is open."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM clock WHERE task=?", (task,)).fetchone()
            if row is None:
                raise BudgetError(f"Unassigned task: {task}")
            if row["opened"] is None:
                return row["budget"] - row["elapsed"]
            elapsed = row["elapsed"] + max(0.0, time.time() - row["opened"])
            remaining = row["budget"] - elapsed
            db.execute(
                "UPDATE clock SET elapsed=?, opened=NULL, expired=? WHERE task=?",
                (elapsed, int(remaining <= 0), task),
            )
        return remaining

    @_patient
    def remaining(self, task):
        """Seconds of development left, counting any session currently open."""
        with self.connect() as db:
            row = db.execute("SELECT * FROM clock WHERE task=?", (task,)).fetchone()
        if row is None:
            raise BudgetError(f"Unassigned task: {task}")
        elapsed = row["elapsed"]
        if row["opened"] is not None:
            elapsed += max(0.0, time.time() - row["opened"])
        return row["budget"] - elapsed

    @_patient
    def expire(self, task):
        """Mark the clock spent; the read-only wrap-up window stays available."""
        self.close_clock(task)
        with self.connect() as db:
            db.execute("UPDATE clock SET expired=1 WHERE task=?", (task,))

    # -- attempts --------------------------------------------------------

    @_patient
    def used(self, task):
        with self.connect() as db:
            return db.execute(
                "SELECT COUNT(*) FROM attempts WHERE task=? AND counted=1", (task,)
            ).fetchone()[0]

    @_patient
    def reserve(self, task, identity=None, *, purpose, program_digest):
        """Commit one attempt before any simulator is constructed. No refunds.

        ``identity`` may be omitted to take the next assigned one. Passing an
        identity that is not the next assigned one is refused, so a method cannot
        choose its training distribution.
        """
        if purpose not in PURPOSES:
            raise BudgetError(f"Unknown attempt purpose: {purpose}")
        entry = self.task(task)
        counted = purpose in COUNTED
        if purpose == "evaluation" and not self.sealed(task):
            # A method freezes by submitting: the bundle is immutable and hashed,
            # and its first held-out episode is the moment development ends. Seal
            # at that digest here rather than in one host entry point, because a
            # method may run its own held-out batch from its own session, and
            # which batch happens to arrive first must not decide whether the
            # episode is allowed. A held-out episode with nothing to pin it to is
            # still refused.
            if not program_digest:
                raise BudgetError(
                    f"{task}: a held-out episode needs the frozen program's digest"
                )
            try:
                self.seal(task, program_digest)
            except BudgetError:
                # Either a concurrent held-out episode sealed it first, or an
                # attempt is still running and the task cannot freeze yet. The
                # frozen check below is what decides between those.
                pass
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            frozen = db.execute(
                "SELECT * FROM seal WHERE task=?", (task,)
            ).fetchone()
            if counted and frozen:
                raise BudgetError(f"{task} is frozen; development attempts are closed")
            if purpose == "evaluation":
                # Freeze before testing: a held-out episode requires a sealed program.
                if not frozen:
                    raise BudgetError(f"{task} is not frozen; held-out episodes are closed")
                if str(program_digest) != str(frozen["digest"]):
                    raise BudgetError(
                        f"{task} is frozen at a different program; held-out episodes "
                        "run only the sealed bundle"
                    )
            if counted:
                # One learning simulator at a time per task, so attempts stay
                # ordered. Held-out episodes are independent and run in parallel.
                if db.execute(
                    "SELECT COUNT(*) FROM attempts WHERE task=? AND counted=1 "
                    "AND state='running'",
                    (task,),
                ).fetchone()[0]:
                    raise BudgetError(f"An attempt is already running for {task}")
                row = db.execute("SELECT * FROM clock WHERE task=?", (task,)).fetchone()
                elapsed = row["elapsed"] + (
                    max(0.0, time.time() - row["opened"]) if row["opened"] is not None else 0.0
                )
                if row["expired"] or elapsed >= row["budget"]:
                    raise ClockError(
                        f"The development clock for {task} is exhausted; no further rollouts"
                    )
                used = db.execute(
                    "SELECT COUNT(*) FROM attempts WHERE task=? AND counted=1", (task,)
                ).fetchone()[0]
                budget = int(entry["attempts"])
                if used >= budget:
                    raise BudgetError(
                        f"Attempt budget exhausted for {task} ({used}/{budget}); "
                        "simulator reset denied"
                    )
                expected = next_identity([int(v) for v in entry["demonstrations"]], used)
                if identity is None:
                    identity = expected
                elif int(identity) != expected:
                    raise BudgetError(
                        "Only the next assigned training identity is allowed"
                    )
            else:
                if identity is None:
                    raise BudgetError("An evaluation episode must name its identity")
                if int(identity) not in {int(v) for v in entry["test_episodes"]}:
                    raise BudgetError("Unassigned held-out episode")
            now = time.time()
            attempt = db.execute(
                "INSERT INTO attempts (task,identity,purpose,counted,program_digest,"
                "started,updated,state) VALUES (?,?,?,?,?,?,?,'running')",
                (task, int(identity), purpose, int(counted), str(program_digest), now, now),
            ).lastrowid
        return {
            "id": attempt,
            "task": task,
            "identity": int(identity),
            "purpose": purpose,
            "counted": counted,
            "index": self.used(task) if counted else None,
        }

    @_patient
    def progress(self, attempt, *, steps, step_calls):
        with self.connect() as db:
            db.execute(
                "UPDATE attempts SET steps=MAX(steps,?), step_calls=MAX(step_calls,?), "
                "updated=? WHERE id=?",
                (int(steps), int(step_calls), time.time(), attempt),
            )

    @_patient
    def finish(self, attempt, outcome, *, steps=0, step_calls=0, error=None):
        if outcome not in OUTCOMES:
            raise BudgetError(f"Unknown outcome: {outcome}")
        with self.connect() as db:
            db.execute(
                "UPDATE attempts SET state='finished', outcome=?, steps=MAX(steps,?), "
                "step_calls=MAX(step_calls,?), error=COALESCE(?,error), updated=? WHERE id=?",
                (outcome, int(steps), int(step_calls), error, time.time(), attempt),
            )

    @_patient
    def attempts(self, task=None, *, counted_only=False):
        query = "SELECT * FROM attempts"
        clauses, values = [], []
        if task is not None:
            clauses.append("task=?")
            values.append(task)
        if counted_only:
            clauses.append("counted=1")
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        with self.connect() as db:
            return [dict(row) for row in db.execute(query + " ORDER BY id", values)]

    # -- freeze ----------------------------------------------------------

    @_patient
    def seal(self, task, digest):
        """Freeze the task before any held-out episode. Evaluation makes no model calls."""
        self.task(task)
        self.close_clock(task)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM seal WHERE task=?", (task,)).fetchone()[0]:
                raise BudgetError(f"{task} is already frozen")
            if db.execute(
                "SELECT COUNT(*) FROM attempts WHERE task=? AND state='running'", (task,)
            ).fetchone()[0]:
                raise BudgetError(f"An attempt is still running for {task}")
            db.execute(
                "INSERT INTO seal (task, sealed, digest) VALUES (?,?,?)",
                (task, time.time(), str(digest)),
            )

    @_patient
    def sealed(self, task):
        with self.connect() as db:
            row = db.execute("SELECT * FROM seal WHERE task=?", (task,)).fetchone()
        return dict(row) if row else None

    def status(self, task):
        """The only development state a method may read, and the only one it needs."""
        entry = self.task(task)
        used = self.used(task)
        frozen = self.sealed(task)
        return {
            "task": task,
            "attempts_used": used,
            "attempts_total": int(entry["attempts"]),
            "attempts_remaining": max(0, int(entry["attempts"]) - used),
            "demonstrations": len(entry["demonstrations"]),
            "seconds_remaining": max(0.0, round(self.remaining(task), 1)),
            "frozen": bool(frozen),
        }
