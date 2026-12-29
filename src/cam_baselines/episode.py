"""One benchmark episode, driven step by step by the method.

CaM's own policy runtime pulls actions out of a sandboxed program it owns. A
baseline is the other way round: the method's controller decides when to step and
what to command, and the host only constructs the episode, validates the command,
advances the simulator and scores the outcome. So this class deliberately does
not reuse that runtime -- it uses the benchmark adapter underneath it, which is
where the public contract and the native scoring actually live.

The episode is created by a host worker inside the benchmark's own environment.
The attempt it belongs to is already committed by the time this runs: the caller
reserves it first, so a failed construction still spends it.
"""

from pathlib import Path
import time
import traceback

import numpy as np

from cam.interface.base import check_frames, normalize_action
from cam.interface.registry import get_adapter
from cam.harness.capture import Capture, ResultsCapture
from cam.io import read, write

from cam_baselines.calibration import read as read_calibration
from cam_baselines.gpu import resolve_egl_device
from cam_baselines.ledger import OUTCOMES
from cam_baselines.packet import public_step

TERMINAL = ("success", "fail", "timeout", "error")


class EpisodeError(RuntimeError):
    """The episode cannot continue; the attempt is already spent."""


class Episode:
    """A single episode. Construct, read :attr:`frames`, then :meth:`step`."""

    def __init__(
        self,
        benchmark,
        task,
        identity=None,
        *,
        metadata,
        output,
        config,
        split=None,
        study=None,
        purpose="evaluation",
        benchmark_source=None,
        program_digest="",
        attempt=None,
    ):
        self.study, self.purpose = study, purpose
        if study is not None:
            # Reserve first: a refused request must not leave a rollout directory
            # that looks like an unrecorded attempt, and a construction that then
            # fails must still spend the attempt.
            attempt = study.reserve(
                task, identity, purpose=purpose, program_digest=program_digest
            )
            identity = attempt["identity"]
            if split is None:
                # A caller that does not name the split gets the setting's own:
                # a transfer study's held-out episodes are drawn from a split
                # the program never developed against, and defaulting to "test"
                # here would quietly run the in-distribution episodes instead.
                split = (config.get("held_out_split") or "test") \
                    if purpose == "evaluation" else "train"
        if identity is None or split is None:
            raise ValueError("An episode needs an identity and a split")
        self.benchmark, self.task, self.identity = benchmark, task, int(identity)
        self.split = split
        self.metadata_path = Path(metadata)
        self.config = dict(config)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.program_digest, self.attempt = program_digest, attempt
        self.attempt_id = attempt["id"] if isinstance(attempt, dict) else attempt
        self.started = time.time()
        self.depth = bool(self.config.get("depth", True))

        # Everything that can fail belongs inside the guard below: the attempt is
        # already spent, so every failure must still be scored and recorded.
        self.status, self.steps, self.calls = "created", 0, 0
        self.metrics = self.error = self.goal = None
        self.adapter = self.sensors = self.action_spec = None
        self.limit, self.frequency = 0, None
        self.frames, self.current = [], None
        self.calibration = {}
        self.video_fields, self.recording = [], "results"
        self.seconds = float(self.config.get("episode_seconds", 1800))
        self.stage = "interface_declaration"
        self._actions = []
        self._env = self._capture = None
        self._context = {}
        self._closed = False
        self._clock = None

        try:
            self.adapter = get_adapter(benchmark, benchmark_source)
            interface = self.adapter.interface(task, self.depth)
            self.sensors = interface["sensors"]
            self.action_spec = interface["action"]
            self.video_fields = interface.get("video", [])
            #: Native control-step ceiling. Each adapter declares its own native
            #: limit (per task for MIKASA and RMBench); the run configuration's
            #: action ceiling is only the fallback.
            self.limit = int(
                self.config.get("step_limit")
                or self.action_spec.get("native_max_steps")
                or self.action_spec.get("native_max_steps_argument")
                or self.config["max_action_steps"]
            )
            self.frequency = self.action_spec.get("control_frequency")
            self.recording = self.config.get("recording", "results")
            if split == "train":
                self.recording = (
                    self.config.get("development_recording") or self.recording
                )
            else:
                self.recording = (
                    self.config.get("evaluation_recording") or self.recording
                )
            self.recording = self._sampled(self.recording)
            self.stage = "environment_creation"
            # A method names the card it leased however it likes, and one
            # benchmark renders through EGL, which cannot read a UUID. Settle
            # that here, where every method's episode passes, and before the
            # simulator opens its display.
            resolve_egl_device()
            options = {}
            if self.config.get("physics_backend") is not None:
                options["physics_backend"] = self.config["physics_backend"]
            if benchmark == "robomme_plus":
                options.update(
                    perceptual_variations=self.config.get("perceptual_variations", False),
                    mechanism_variations=self.config.get("mechanism_variations", False),
                )
            self._env = self.adapter.make_environment(
                Path(metadata), task, self.identity, split, self.depth, **options
            )
            self.stage = "environment_reset"
            start = self.adapter.begin(
                self._env,
                builtin_demo=bool(self.config.get("builtin_demo", False)),
                depth=self.depth,
            )
            check_frames(start.frames, self.sensors)
            if not start.frames:
                raise EpisodeError("The benchmark returned no initial observation")
            self.goal, self._context = start.goal, start.context
            self._capture = (
                Capture(self.output, self.sensors, self.video_fields)
                if self.recording == "full"
                else ResultsCapture()
            )
            self._capture.append(start.frames)
            self.frames = public_step(
                _Result(start.frames, "running", 0), self.sensors
            )["frames"]
            #: The most recent public frame, for drivers that track one pose.
            self.current = self.frames[-1]
            #: Public robot mounting and tool reference, for a method that solves
            #: its own kinematics. Empty where the study uses native planning.
            self.calibration = read_calibration(benchmark, self._env, self.current)
            write(self.output / "calibration.json", self.calibration)
            self.status, self.stage = "running", "ready"
            self._watch()
        except BaseException as exc:
            self.status = "error" if isinstance(exc, EpisodeError) else "harness_error"
            self.error = traceback.format_exc()
            (self.output / "private_episode_error.txt").write_text(self.error)
            self.close()
            raise

    def _watch(self):
        """End the episode at its wall-clock limit even if nothing steps.

        The limit was only read inside :meth:`step`, which bounds a method that
        drives slowly but not one that never drives at all: a program that spins
        in its own perception, or waits on a provider that never answers, holds
        the episode open for as long as its process lives. One ASPIRE episode ran
        10.2 hours at full CPU without a single step, which blocked its identity
        and stalled the arm behind it.

        Marking the episode here rather than raising keeps the outcome the one
        the limit has always meant. A ``timeout`` is what :meth:`close` already
        records for a method that stopped driving, and the status it sets makes
        :meth:`host_fault` a no-op, so an interrupt that reaches the runner
        afterwards cannot turn the method's overrun into an unscored host fault.
        Nothing scored changes: a step taken after the deadline was already
        answered with ``timeout``, so only an episode that would otherwise never
        end is affected.
        """
        import threading

        def expire():
            if self._closed or self.status not in ("created", "running"):
                return
            self.status = "timeout"
            self.error = "Episode wall-clock limit exceeded"
            write(self.output / "private_wall_clock.json", {
                "seconds": round(time.time() - self.started, 3),
                "limit": self.seconds,
                "steps": self.steps,
                "step_calls": self.calls,
            })

        remaining = self.seconds - (time.time() - self.started)
        self._clock = threading.Timer(max(remaining, 0.0), expire)
        self._clock.daemon = True
        self._clock.start()

    def _sampled(self, recording):
        """Demote a full capture outside this setting's recorded sample.

        A full capture writes every observation of the episode -- the depth and
        RGB arrays, not just the result -- which over hundreds of episodes is
        far more storage than anyone reads. ``recording_sample`` keeps whole
        rollouts for the first few episodes of each task, enough to look at one,
        and records results alone for the rest. Nothing in the measurement
        depends on it: a method receives its observations through the episode
        packet, never from the capture directory.
        """
        sample = self.config.get("recording_sample")
        if recording != "full" or not sample:
            return recording
        if self.split == "train":
            #: The ledger numbers counted attempts from one as it reserves them.
            index = self.attempt.get("index") if isinstance(self.attempt, dict) else None
            return "full" if index is not None and int(index) <= int(sample) else "results"
        #: Held-out identities are the split's own numbering, so the first few
        #: of them are a fixed subset rather than whichever ran first.
        return "full" if self.identity < int(sample) else "results"

    # -- public contract -------------------------------------------------

    def describe(self):
        """Everything the method may know about the episode before it acts."""
        return {
            "benchmark": self.benchmark,
            "task": self.task,
            "goal": self.goal,
            "action": self.action_spec,
            "sensors": {
                name: {k: v for k, v in spec.items()}
                for name, spec in self.sensors.items()
            },
            "control_frequency": self.frequency,
            "step_limit": self.limit,
            "episode_seconds": self.seconds,
            "status": self.status,
            "steps": self.steps,
        }

    @property
    def remaining(self):
        return max(0, self.limit - self.steps)

    @property
    def instruction(self):
        return self.goal

    @property
    def terminated(self):
        """A native terminal outcome: success, failure or a simulator error."""
        return self.status in ("success", "fail", "error")

    @property
    def truncated(self):
        """The step limit or the episode wall clock ended it."""
        return self.status == "timeout"

    @property
    def finished(self):
        return self.status in TERMINAL

    @property
    def success(self):
        return self.status == "success"

    def step(self, action):
        """Advance one native control step. Returns the public step packet."""
        if self._closed:
            raise EpisodeError("The episode is closed")
        if self.finished:
            raise EpisodeError(f"The episode already ended: {self.status}")
        if time.time() - self.started > self.seconds:
            self.status, self.error = "timeout", "Episode wall-clock limit exceeded"
            return self._packet(_Result([], "timeout", self.steps))
        if self.steps >= self.limit:
            self.status = "timeout"
            return self._packet(_Result([], "timeout", self.steps))
        try:
            command = normalize_action(self.action_spec, action)
        except (TypeError, ValueError) as exc:
            raise EpisodeError(f"Invalid action: {exc}") from None
        self.calls += 1
        self._actions.append(command.tolist())
        self.stage = "simulator_step"
        try:
            result = self.adapter.advance(
                self._env, command, self._context, depth=self.depth
            )
            check_frames(result.frames, self.sensors)
        except BaseException:
            self.status, self.error = "harness_error", traceback.format_exc()
            (self.output / "private_step_error.txt").write_text(self.error)
            raise EpisodeError("The simulator failed to advance") from None
        self.steps = max(self.steps, int(result.steps))
        self.status = result.status
        if result.private_error:
            write(self.output / "private_native_error.json", result.private_error)
        if result.metrics is not None:
            self.metrics = result.metrics
        if self._capture is not None:
            self._capture.append(result.frames)
        if self.status == "running" and self.steps >= self.limit:
            self.status = "timeout"
        self.stage = "ready"
        return self._packet(result)

    def _packet(self, result):
        packet = public_step(result, self.sensors)
        packet["status"] = self.status
        packet["steps"] = self.steps
        packet["terminated"] = self.terminated
        packet["truncated"] = self.truncated
        packet["steps_remaining"] = self.remaining
        if packet["frames"]:
            self.current = packet["frames"][-1]
        return packet

    # -- teardown --------------------------------------------------------

    def host_fault(self, detail):
        """Record that the host, not the method, ended this episode.

        An episode that reached its first observation and then stopped is
        scored as a timeout, because that is what a method which stops driving
        looks like. When the runner itself failed -- a provider that would not
        answer, a program file the host could not read -- the same silence is
        the host's. Saying so before ``close`` keeps the episode unscored
        instead of counting a host fault against the method. A terminal outcome
        the simulator already reported stands: this only speaks for an episode
        that has none.
        """
        if self._closed or self.status not in ("created", "running"):
            return
        self.status = "harness_error"
        self.error = str(detail)
        write(self.output / "private_host_fault.json", {"error": self.error})

    def close(self):
        """Score, record and release. Safe to call twice; returns the result."""
        if self._closed:
            return self.result
        self._closed = True
        if self._clock is not None:
            self._clock.cancel()
        for resource in (self._env, self._capture):
            if resource is not None:
                try:
                    resource.close()
                except BaseException:
                    self.status = "harness_error"
                    self.error = traceback.format_exc()
                    (self.output / "private_cleanup_error.txt").write_text(self.error)
        if self.status == "running":
            # The method stopped driving without a native terminal outcome.
            self.status = "timeout"
        elif self.status == "created":
            # The episode never reached its first observation.
            self.status = "harness_error"
        self.result = {
            "schema": "cam-baselines-episode/1",
            "benchmark": self.benchmark,
            "task": self.task,
            "episode": self.identity,
            "split": self.split,
            # Which pinned record set the episode was built from. A transfer
            # study draws from a different split of the same benchmark, so the
            # directory is the thing that proves which episodes ran.
            "metadata": str(self.metadata_path),
            "status": self.status,
            "success": self.status == "success",
            "scorable": self.status != "harness_error",
            "steps": self.steps,
            "step_calls": self.calls,
            "step_limit": self.limit,
            "goal": self.goal,
            "seconds": round(time.time() - self.started, 3),
            "stage": self.stage,
            "recording": self.recording,
            "program_digest": self.program_digest,
            "attempt": self.attempt_id,
            "purpose": self.purpose,
            "error": "Infrastructure error; details retained privately."
            if self.status == "harness_error"
            else self.error,
            "observation_fields": list(self.sensors or ()),
            "api_calls": 0,
            "api_cost_usd": 0,
        }
        if self.metrics is not None:
            # Native partial scores are evidence, never method feedback.
            if self.split != "train":
                self.result["native_metrics"] = self.metrics
            else:
                write(self.output / "private_native_metrics.json", self.metrics)
        if self.benchmark.startswith("mikasa"):
            self.result["physics_backend"] = getattr(self._env, "physics_backend", None)
        if self._actions and self.action_spec:
            np.save(
                self.output / "actions.npy",
                np.asarray(self._actions, dtype=float).reshape(
                    -1, len(self.action_spec["names"])
                ),
            )
        write(self.output / "result.json", self.result)
        if self.study is not None and self.attempt_id is not None:
            outcome = self.status if self.status in OUTCOMES else "harness_error"
            self.study.finish(
                self.attempt_id,
                outcome,
                steps=self.steps,
                step_calls=self.calls,
                error=self.result["error"],
            )
        return self.result


class _Result:
    """A minimal adapter step result, for the initial observation and timeouts."""

    def __init__(self, frames, status, steps):
        self.frames, self.status, self.steps = frames, status, steps
        self.motion_error = self.private_error = self.metrics = None


def identity_metadata(metadata, benchmark, task, episode):
    """Privileged seed metadata, for host-side evidence only."""
    path = Path(metadata) / f"record_dataset_{task}_metadata.json"
    if not path.is_file():
        return None
    for row in read(path)["records"]:
        if int(row["episode"]) == int(episode):
            return row
    return None
