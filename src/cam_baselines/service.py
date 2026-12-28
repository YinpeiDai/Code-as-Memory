"""The host simulator service a method talks to.

The method's own adapter calls :class:`Host`. Everything privileged stays on this
side of the call: the ledger, the clock, the identity schedule, the seeds, the
pinned simulator source and the native scoring. What comes back is the benchmark
adapter's declared observation fields and the documented public scalars.

Deliberately not provided: anything resembling a controller, a perception helper
or a policy format. Each method brings its own; the host only starts episodes,
validates commands, advances the simulator and records the outcome.
"""

import json
import os
from pathlib import Path
import subprocess
import time

from cam.interface.base import pin_source, source_hash
from cam.interface.registry import checkout, get_adapter, simulator_python
from cam.io import read, write

from cam_baselines import ledger as ledger_module
from cam_baselines.episode import identity_metadata
from cam_baselines.gpu import Admission
from cam_baselines.ledger import BudgetError, ClockError, Study
from cam_baselines.packet import decode_frames, public_error
from cam_baselines.settings import episode_config, held_out_split, setting

#: The coding agent both methods use. Checked at launch by cam_baselines.preflight.
_CODING = {
    "agent": "claude_code",
    "model": "claude-opus-5-5",
    "reasoning_effort": "high",
    "external_models": [],
}
#: Seconds to wait for a worker to report its first observation.
READY_TIMEOUT = 900
#: Seconds to wait for one step reply.
STEP_TIMEOUT = 600


class SimulatorError(RuntimeError):
    pass


class Simulator:
    """One running episode in the benchmark's own interpreter."""

    def __init__(self, argv, python, log, gpu, cwd=None):
        self.log = open(log, "wb")
        environment = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": os.environ.get("HOME", "/tmp"),
            "PYTHONPATH": str(Path(checkout()) / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
        }
        for key in ("CAM_MIKASA_ROBO_ASSETS", "LD_LIBRARY_PATH", "CUDA_HOME"):
            if key in os.environ:
                environment[key] = os.environ[key]
        self.process = subprocess.Popen(
            [str(python), "-m", "cam_baselines.worker", *argv],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            cwd=cwd,
            env=environment,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.closed = False

    def _send(self, message):
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, ValueError) as exc:
            raise SimulatorError("The simulator closed its channel") from exc

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise SimulatorError("The simulator closed its channel")
        return json.loads(line)

    def ready(self):
        message = self._receive()
        if message.get("kind") == "error":
            raise SimulatorError(message.get("error", "The episode failed to start"))
        if message.get("kind") != "ready":
            raise SimulatorError("Unexpected simulator reply")
        message["frames"] = decode_frames(message["frames"])
        return message

    def step(self, action):
        self._send({"kind": "step", "action": list(action)})
        message = self._receive()
        if message.get("kind") == "error":
            return message
        message["frames"] = decode_frames(message["frames"])
        return message

    def close(self):
        """Stop the episode and return its scored result."""
        if self.closed:
            return getattr(self, "result", None)
        self.closed = True
        result = None
        try:
            self._send({"kind": "close"})
            deadline = time.time() + 300
            while time.time() < deadline:
                message = self._receive()
                if message.get("kind") == "result":
                    result = message["result"]
                    break
        except (SimulatorError, json.JSONDecodeError):
            pass
        finally:
            for stream in (self.process.stdin, self.process.stdout):
                try:
                    stream.close()
                except Exception:
                    pass
            try:
                self.process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=60)
            self.log.close()
        self.result = result
        return result


class Host:
    """The study's host side. One instance per study root."""

    #: Episodes per GPU. Development keeps one, because a learning method's
    #: attempts are sequential and its own timing is part of what it decides.
    #: Held-out episodes are independent and nothing is learning, so the only
    #: limit is the hardware; on this workspace's 80 GiB cards an episode is a
    #: fraction of a card and the operator raises this to fill them.
    EVALUATION_SLOTS = int(os.environ.get("CAM_BASELINES_EVAL_SLOTS") or 5)
    DEVELOPMENT_SLOTS = int(os.environ.get("CAM_BASELINES_DEV_SLOTS") or 1)

    def __init__(self, root, *, evaluation_slots=None, development_slots=None, gpus=None):
        evaluation_slots = self.EVALUATION_SLOTS if evaluation_slots is None else evaluation_slots
        development_slots = (self.DEVELOPMENT_SLOTS if development_slots is None
                             else development_slots)
        self.root = Path(root).resolve()
        self.study = Study(self.root)
        self.record = self.study.record()
        self.setting = setting(self.record["setting"])
        #: Held-out episodes come from this split. A transfer study points it at
        #: a split the frozen program was never developed against.
        self.held_out_split = held_out_split(self.record["setting"])
        self.benchmark = self.setting["benchmark"]
        self.source = self.root / "inputs/benchmark" / self.record["benchmark_package"]
        self.metadata = self.root / "inputs/metadata"
        self.rollouts = self.root / "rollouts"
        self.admission = {
            "development": Admission(self.root / "gpu_locks/development", development_slots, gpus),
            "evaluation": Admission(self.root / "gpu_locks/evaluation", evaluation_slots, gpus),
        }
        self.open = {}

    # -- preparation -----------------------------------------------------

    @classmethod
    def prepare(cls, root, *, method, setting_name, demonstrations, test_episodes=None,
                clock_seconds=None, **kwargs):
        """Pin the simulator source and metadata, then create the study.

        ``demonstrations`` maps task to the assigned identities -- exactly the
        identities whose demonstrations the method receives, in assigned order.
        """
        from cam_baselines.settings import CLOCK_SECONDS

        root = Path(root).resolve()
        entry = setting(setting_name)
        adapter = get_adapter(entry["benchmark"])
        if set(demonstrations) != set(entry["tasks"]):
            missing = sorted(set(entry["tasks"]) - set(demonstrations))
            raise ValueError(f"Assigned demonstrations are missing tasks: {missing}")
        root.mkdir(parents=True, exist_ok=True)
        # Same layout as a CaM run: inputs/benchmark/<package> is the immutable
        # snapshot, with the bulky asset trees linked rather than copied.
        source = root / "inputs/benchmark" / adapter.package
        assets = pin_source(adapter, source) if not source.exists() else {}
        pinned = get_adapter(entry["benchmark"], source)
        tasks = {}
        split = held_out_split(setting_name)
        for task in entry["tasks"]:
            test_rows = pinned.records(task, split)
            train_rows = {int(r["episode"]): r for r in pinned.records(task, "train")}
            held_out = [int(r["episode"]) for r in test_rows]
            if test_episodes is not None:
                held_out = held_out[:test_episodes]
            elif entry["test_episodes"]:
                held_out = held_out[: entry["test_episodes"]]
            assigned = [int(v) for v in demonstrations[task]]
            unknown = [e for e in assigned if e not in train_rows]
            if unknown:
                raise ValueError(f"{task}: assigned identities are not training episodes: {unknown}")
            # The splits are numbered independently, so disjointness is checked on
            # the native seeds: no assigned training identity may be a test seed.
            test_seeds = {int(r["seed"]) for r in test_rows}
            shared = sorted(
                e for e in assigned if int(train_rows[e]["seed"]) in test_seeds
            )
            if shared:
                raise ValueError(f"{task}: assigned identities reuse held-out seeds: {shared}")
            spec = pinned.action_spec(task)
            tasks[task] = {
                "demonstrations": assigned,
                # Most settings give one attempt per assigned identity, so the
                # budget cannot exceed the assignment. RoboMME-Plus publishes
                # the opposite protocol -- ten counted attempts cycling three
                # assigned identities -- and says so in its plan, so a setting
                # that declares the cycle keeps its whole budget and the ledger
                # hands out the identities in assigned order, repeating them.
                "attempts": (
                    entry["attempts"] if entry.get("cycle_identities")
                    else min(entry["attempts"], len(assigned)) if entry["attempts"] else 0
                ),
                "test_episodes": held_out,
                "clock_seconds": clock_seconds or CLOCK_SECONDS,
                # The benchmark's own native step limit, so a method can size a
                # recording before it builds the first episode.
                "step_limit": int(
                    entry.get("step_limit")
                    or spec.get("native_max_steps")
                    or spec.get("native_max_steps_argument")
                    or entry.get("max_action_steps", 0)
                ),
            }
        for split in dict.fromkeys(("train", "test", split)):
            destination = root / "inputs/metadata" / split
            destination.mkdir(parents=True, exist_ok=True)
            for task in entry["tasks"]:
                records = pinned.records(task, split)
                write(
                    destination / f"record_dataset_{task}_metadata.json",
                    {"benchmark": entry["benchmark"], "task": task, "split": split,
                     "records": records},
                )
        study = Study.create(root, {
            "schema": "cam-baselines-study/1",
            "method": method,
            "benchmark": entry["benchmark"],
            "setting": setting_name,
            "setting_id": entry["id"],
            "suite": entry.get("suite"),
            # The setting whose frozen program this development starts from, if
            # any, and whether the assigned identities come with a recording.
            # Both are facts a method's own adapter has to honour, so they sit
            # in the record the adapter reads rather than only in the launcher.
            "initialize_from": entry.get("initialize_from"),
            "demonstration_recordings": bool(entry.get("demonstration_recordings", True)),
            "blank_policy_tasks": sorted(entry.get("blank_policy_tasks") or ()),
            "created": time.time(),
            "benchmark_package": adapter.package,
            # Both methods use the same coding agent, so the comparison is of
            # methods rather than of models. Enforced by cam_baselines.preflight.
            "coding": dict(_CODING),
            "benchmark_source_sha256": source_hash(pinned),
            "assets": assets,
            "tasks": tasks,
        })
        return cls(study.root, **kwargs)

    # -- the method-facing calls -----------------------------------------

    def status(self, task):
        return self.study.status(task)

    def start(self, task, *, purpose="exploration", identity=None, program_digest="",
              timeout=None):
        """Reserve an attempt, then construct the episode. No refunds."""
        if task in self.open:
            raise SimulatorError(f"An episode is already open for {task}")
        # The first held-out episode is what freezes the task, at the digest it
        # names; :meth:`Study.reserve` does that for every method's path, not
        # only this one.
        attempt = self.study.reserve(
            task, identity, purpose=purpose, program_digest=program_digest
        )
        kind = "evaluation" if purpose == "evaluation" else "development"
        lease = self.admission[kind].acquire(timeout=timeout)
        split = self.held_out_split if purpose == "evaluation" else "train"
        folder = self._folder(task, attempt, split)
        config = episode_config(self.record["setting"], task)
        config["recording"] = self.record.get("recording", "results")
        argv = [
            "--benchmark", self.benchmark,
            "--task", task,
            "--identity", str(attempt["identity"]),
            "--split", split,
            "--metadata", str(self.metadata / split),
            "--output", str(folder),
            "--config", json.dumps(config),
            "--program-digest", str(program_digest),
            "--attempt", str(attempt["id"]),
            "--benchmark-source", str(self.source),
        ]
        try:
            simulator = Simulator(
                argv,
                simulator_python(get_adapter(self.benchmark)),
                folder.parent / f"{folder.name}.worker.log",
                lease.gpu,
                cwd=str(self.source) if self.benchmark == "rmbench" else None,
            )
            ready = simulator.ready()
        except BaseException as exc:
            lease.close()
            self.study.finish(attempt["id"], "harness_error", error=str(exc)[:500])
            raise
        self.open[task] = {
            "simulator": simulator, "lease": lease, "attempt": attempt,
            "folder": folder, "split": split, "steps": 0, "calls": 0,
        }
        identity_row = identity_metadata(
            self.metadata / split, self.benchmark, task, attempt["identity"]
        )
        if identity_row:
            # Privileged seed metadata: host evidence only, never method feedback.
            write(folder / "private_metadata.json", identity_row)
        return {"attempt": attempt, **ready}

    def observe(self, task):
        state = self._state(task)
        state["simulator"]._send({"kind": "describe"})
        return state["simulator"]._receive()

    def step(self, task, action):
        state = self._state(task)
        packet = state["simulator"].step(action)
        if packet.get("kind") != "error":
            state["steps"] = packet.get("steps", state["steps"])
            state["calls"] += 1
            if state["calls"] % 25 == 0:
                self.study.progress(
                    state["attempt"]["id"], steps=state["steps"], step_calls=state["calls"]
                )
        return packet

    def close(self, task):
        """End the episode, score it and release the GPU."""
        state = self.open.pop(task, None)
        if state is None:
            return None
        try:
            result = state["simulator"].close()
        finally:
            state["lease"].close()
        outcome = (result or {}).get("status", "harness_error")
        if outcome not in ledger_module.OUTCOMES:
            outcome = "harness_error"
        self.study.finish(
            state["attempt"]["id"],
            outcome,
            steps=(result or {}).get("steps", state["steps"]),
            step_calls=(result or {}).get("step_calls", state["calls"]),
            error=(result or {}).get("error"),
        )
        if result is not None:
            result.update(
                method=self.record["method"],
                setting=self.record["setting"],
                benchmark_source_sha256=self.record["benchmark_source_sha256"],
            )
            write(state["folder"] / "result.json", result)
        return result

    def _state(self, task):
        state = self.open.get(task)
        if state is None:
            raise SimulatorError(f"No episode is open for {task}")
        return state

    def _folder(self, task, attempt, split):
        if split != "train":
            folder = self.rollouts / task / split / f"ep{attempt['identity']:04d}"
        else:
            folder = self.rollouts / task / "train" / f"A{attempt['id']:04d}"
        folder.parent.mkdir(parents=True, exist_ok=True)
        return folder

    # -- freeze ----------------------------------------------------------

    def seal(self, task, digest):
        self.study.seal(task, digest)

    def summary(self, task=None):
        tasks = [task] if task else list(self.record["tasks"])
        rows, settings = [], {}
        for name in tasks:
            scored = successes = recorded = errors = 0
            for path in sorted((self.rollouts / name / "test").glob("ep*/result.json")):
                result = read(path)
                recorded += 1
                if result["scorable"]:
                    scored += 1
                    successes += bool(result["success"])
                else:
                    errors += 1
            expected = len(self.record["tasks"][name]["test_episodes"])
            settings[name] = {
                "expected": expected, "recorded": recorded, "scored": scored,
                "successes": successes, "infrastructure_errors": errors,
                "complete": scored == expected,
                "success_rate": successes / scored if scored else None,
            }
            rows.append(settings[name])
        return {
            "schema": "cam-baselines-result/1",
            "method": self.record["method"],
            "benchmark": self.benchmark,
            "setting": self.record["setting"],
            "setting_id": self.record["setting_id"],
            "expected": sum(r["expected"] for r in rows),
            "scored": sum(r["scored"] for r in rows),
            "successes": sum(r["successes"] for r in rows),
            "infrastructure_errors": sum(r["infrastructure_errors"] for r in rows),
            "complete": all(r["complete"] for r in rows),
            "tasks": settings,
        }


#: Errors a method may see verbatim; everything else is sanitized.
PUBLIC_ERRORS = (BudgetError, ClockError, SimulatorError)


def reply(callable_, *args, **kwargs):
    """Call a host method and turn any failure into a public reply."""
    try:
        return {"ok": True, "result": callable_(*args, **kwargs)}
    except PUBLIC_ERRORS as exc:
        return {"ok": False, "error": str(exc), "error_type": exc.__class__.__name__}
    except BaseException as exc:
        return {"ok": False, **public_error(exc)}
