# Baseline implementation

How RAX and ASPIRE are wired to the four Robot Memory benchmarks, and to
RoboMME-Plus, which the transfer and adaptation settings use. Status and
host provisioning are in [setup.md](setup.md); the study design is in
[plan.md](plan.md).

## The split

Each method keeps its own harness, agent workflow, program format and prompts.
The host owns only what a fair comparison requires.

| Host (`src/cam_baselines/`) | Each method |
|---|---|
| Episode construction and native scoring, through CaM's benchmark adapters at CaM's simulator pins | Its entire development loop and agent workflow |
| The public observation and action contract, and the native step limit | How it perceives, plans and controls |
| Attempt ledger, identity schedule, development clock, freeze | Its own program format and revision model |
| Demonstration export (assigned episodes only) | The native format it builds on top |
| Held-out episodes and their execution | Nothing: outcomes never return to development |

Nothing in `cam_baselines` adds perception, planning or policy selection, and no
part of CaM's design is carried into either method.

## Host modules

| Module | Role |
|---|---|
| `settings.py` | The settings -- six that develop from nothing (S1-S6), two zero-shot transfers (T1-T2) and three RoboMME-Plus adaptations (A1-A3) -- read from the benchmarks' own released configurations so they cannot drift |
| `pools.py` | Which demonstrations a setting assigns, from the published pool at its pinned revision |
| `ledger.py` | `Study`: attempt ledger, identity schedule, per-task clock, freeze |
| `episode.py` | One episode over a CaM benchmark adapter, driven step by step by the method |
| `packet.py` | The public-field whitelist, and array transport between host processes |
| `calibration.py` | Public robot mounting and tool reference, for a method that solves its own kinematics |
| `demonstrations.py` | Export of a task's assigned episodes, with the count asserted; a second exporter for the RoboMME-Plus training package, whose episodes are `timestep_<i>` records and which carries seeds the export withholds |
| `gpu.py` | GPU admission: one simulator per GPU in development, more in evaluation |
| `service.py` | `Host`: reserves, starts, relays, scores and records; also the generic driver used by tests |
| `worker.py` | An episode process inside the benchmark's own environment |
| `runtime.py` | Immutable runtime assembly from a method's pinned core, patches and overlay; the manifest covers source, not the caches an import leaves behind |
| `preflight.py` | Launch-time assertions on a prepared study |

Three rules the ledger exists to enforce, all of them the published protocol's:

1. The attempt is committed *before* the simulator is constructed, so a failed
   setup still spends it. There are no refunds.
2. The N counted attempts use exactly the N assigned demonstration identities,
   each once, in assigned order, across every revision, worker and resumed
   session. A request for any other identity is refused.
3. Freeze precedes testing. Development attempts close at the freeze, and a
   held-out episode is refused until it.

## Per-benchmark episode facts

Taken from each benchmark's own adapter and released run configuration.

| Benchmark | Action | Cameras | Step limit |
|---|---|---|---|
| RoboMME | 7-D absolute world TCP (xyz, rpy, gripper); gripper -1 closes | front, wrist at 256x256 | 1,300, after a conditioning video |
| MIKASA-Robo | 7-D normalized `pd_ee_delta_pose`; 0.1 m / 0.1 rad | front, wrist at 256x256 | 25-60 per task |
| RoboMemArena | 7-D OSC_POSE delta; 0.05 m / 0.5 rad, gripper +1 closes | agentview, wrist at 256x256 | 2,500 |
| RMBench | 16-D absolute end-effector pose per arm (xyz + quaternion wxyz + gripper) | head, left wrist, right wrist at 240x320 | 250-3,500 per task |

## RAX

Tree: `/scratch/CaM_baselines/methods/rax/` -- `core/` at `d49c8ad6`,
`patches/`, `adapter/`, assembled into `runtime/` with a hash manifest.

Five patches, each one concern, applied in this order:

| Patch | What it changes | Why |
|---|---|---|
| `cam-baselines.patch` (17 lines) | Registers the four benchmarks in RAX's own benchmark registry | Its documented extension point |
| `session-directory.patch` (365 lines) | A private directory per task development under `RAX_ARTIFACT_ROOT`, in place of a per-trial loop-mounted ext4 image, for both the agent workspace and the controller sandbox's output; lets that selection reach the host MCP frontend | A loop-mounted image per concurrent trial publishes an extra filesystem per trial into the host mount table, needs privileged Docker, and is the wrong thing to put on network storage |
| `setting-expressiveness.patch` (63 lines) | Accepts `high` reasoning effort; accepts a setting that grants no interaction, where a rehearsal is impossible by the setting rather than by the agent; accepts the hyphens a published benchmark's task names carry | Three things the published settings and task names require and the harness could not express |
| `boundary-observation.patch` (27 lines) | The supervisor's own read-only boundary observation may take 300 s rather than 30 | A benchmark whose first observation after reset is large -- a conditioning video, a two-camera RGB-D scene -- costs tens of seconds to publish, and the fixed limit aborted the episode before the controller started. See the defect table |
| `adaptation-source-root.patch` (69 lines) | A trial's `adaptation_source` may also name a finished trial under a separately declared `RAX_ADAPTATION_ROOT`, and that root reaches the host MCP frontend, which re-reads the configuration | RAX's own second stage continues a finished trial, and required it under *this* trial's artifact root. Here that root is one directory per task development, and the trial an adaptation continues is a separate run beside it. The path is still absolute and still under a root the operator declared |

Everything else is an overlay under `services/cam_bench/`:

| Module | Role |
|---|---|
| `catalog.py` | Per-benchmark facts: tool names, cameras, arms, native scales, gripper sign |
| `registry.py` | The `Benchmark` registry entries, built from the catalog |
| `tasks.py` | Task catalog, timeouts, and resolution of an identity the agent may name |
| `tools.py` | MCP schemas, request validation and depth-pixel geometry |
| `session.py` | RAX's simulator RPC session over one episode |
| `server.py`, `process.py` | The simulator subprocess and its host-side owner |
| `backend.py` | The controller backend: packets, frame sequences, lifecycle, native evaluation |
| `hooks.py` + four modules | The registry hooks RAX's harness calls |

RAX's robot interface is unchanged: `<prefix>_status`, `<prefix>_observe`,
`<prefix>_step` with rows of a normalized delta command in [-1, 1], and
`<prefix>_pixel_to_position`. What differs per benchmark is the scale those
normalized numbers carry and how the host turns a row into the native action --
both of which belong to the benchmark, not to RAX. RMBench's rows carry one
seven-value block per arm.

One fidelity fault in the overlay was found from the results and fixed on
2026-12-18. RAX's own `observe` description names the proprioceptive state's
contents -- "the 8-D proprioceptive state (end-effector position and axis-angle
orientation, gripper finger positions)" -- and the first port dropped that
parenthetical, leaving only "the proprioceptive state". The `state_layout` the
`status` tool returns still named the field
`end_effector_orientation_axis_angle_rad`, but every agent-written RoboMME
controller ignored the declared layout and sniffed the reply instead; at reset a
straight-down gripper's axis-angle is `(pi, 0, 0)`, which also reads as a valid
Euler triple, so the sniffers decoded the orientation as Euler angles. The
belief is exact at reset and diverges with yaw -- measured at a median 76-90
degrees on the failing episodes -- and the controllers that closed an
orientation loop on it wound the wrist monotonically off straight-down until the
pose left the arm's reachable set and RoboMME ended the episode. The fix
restores upstream's wording, parameterised for the dual-arm benchmark; it adds
nothing RAX does not say about its own benchmark. The affected arm is re-run as
a fresh preparation (`CAM_BASELINES_REVISION`) beside the first, which is kept
and reported.

The assigned demonstrations arrive through RAX's own channel for complete expert
episodes: `Configuration.expert_demonstrations` with `expert_content: full`,
which the harness mounts read-only at `runtime/experts`. The adapter's
`reference_mounts` hook returns the host's staged export for that task and
refuses a trial that asks for a different number than the setting assigns, and
`validate_config` refuses one that asks for fewer. This is what makes a setting
of 50 or 250 demonstrations usable at all: the agent reads them with its own
code rather than through its context window. RAX's other demonstration channel,
keyframe images under `runtime/demonstrations`, stays off
(`demonstration_context: none`) -- it exists for a benchmark that has no complete
episodes, which is not the case here.

## ASPIRE

Tree: `/scratch/CaM_baselines/methods/aspire/` -- `core/` at `fa00f0ef`,
`patches/cam-baselines.patch`, `adapter/`, assembled into `runtime/` with a hash
manifest. `cap_harness` installs client-only into each benchmark environment, as
upstream intends, so the adapter and the episode share one process.

The upstream changes only declare the new embodiments and give the pinned Panda
service the one operation these benchmarks need:

| File | Change |
|---|---|
| `contracts.py` | Four entries in `JOINT_DIMENSIONS` |
| `registry.py` | `CAM_BENCH_PUBLIC_TOOL_NAMES` and four approved tool prefixes |
| `api.py` | `get_conditioning_video` as an observation extension |
| `providers/pyroki/client.py` | The three Panda embodiments, and `forward_kinematics` |
| `providers/pyroki/{wire,service}.py` | A `/fk` endpoint on the pinned model |
| `providers/curobo/client.py` | The three Panda embodiments |
| `providers/sam3/service.py` | `--checkpoint`, so the gated download is not repeated |

Everything else is an overlay under `cap_harness/cam_bench/`:

| Module | Role |
|---|---|
| `catalog.py` | Per-benchmark facts: cameras, image size, measured-orientation and command conventions, gripper encoding |
| `adapter.py` | `CamBenchAdapter(LiberoAdapter)`: typed observations, and one `ArmCommand` as one native action |
| `dual.py` | `CamBenchDualArmAdapter(CamBenchAdapter)`: the same, for RMBench's two arms |
| `kinematics.py` | `RmbenchKinematics`: ASPIRE's IK provider contract over RMBench's published robot model |
| `run.py` | One budgeted episode: providers, tool registry, program execution, recording |

ASPIRE's typed API is unchanged. Its one control primitive stays an absolute
seven-joint `ArmCommand` with a normalized gripper, and upstream keeps its
trajectory execution, gripper feedback loop, perception, IK, planning and
program runtime. These four benchmarks all command the tool rather than the
joints, so the adapter runs the commanded configuration through the same pinned
PyRoki model ASPIRE's own IK solves against -- making pose, IK, joints, FK, pose
a round trip within the solver's residual -- and then expresses the resulting
tool pose the way the benchmark wants it: an absolute world TCP for RoboMME, a
normalized delta for MIKASA-Robo and RoboMemArena.

The whole chain is checked against the benchmark instead of being assumed:
forward kinematics of the *measured* joints must land on the tool pose the
adapter derives from the benchmark's own measured TCP and published calibration.

| Benchmark | FK vs calibration | Hold drift | Reach 3 cm along +x |
|---|---|---|---|
| RoboMME `MoveCube` | 2.9e-7 m, 3.9e-7 rad | 2.2e-7 m | 0.030 -> 0.00002 m in 15 steps |
| MIKASA `RememberColor3-VLA-v0` | 2.8e-7 m, 6.0e-7 rad | 1.1e-8 m | 0.030 -> 0.00043 m in 12 steps |
| RoboMemArena `T01_CookiesTomatoBasket` | 5.0e-4 m, 4.9e-4 rad | 1.2e-4 m | 0.030 -> 0.0006 m, settling at 0.003 m |

RoboMemArena's half-millimetre agreement and its overshoot are the simulator's
own: robosuite publishes the measured orientation as `quat2axisangle` and its
OSC controller is driven toward a constant target here, which one trajectory
waypoint per control period would not do.

Upstream's own suite is unaffected: against the patched runtime and against the
unpatched core, in matched environments, both are 654 passed / 17 failed /
2 skipped, and the 17 failing names are the same set. Every one of them needs
BEHAVIOR-1K assets, the YAM station or release documentation that is not
installed here.

`ToolRegistry` confirms the public surface: 27 tools on RoboMME, including
`cam_robomme.get_conditioning_video`, and 26 on the other two, which publish no
reset video.

### RMBench, the two-arm station

RMBench is the one benchmark of the four whose station has two arms, each with
six joints. Upstream already supports a second arm -- its Robosuite adapter
publishes `primary` and `secondary` chains, plans synchronized trajectories and
drives each gripper separately -- so `dual.py` supplies this station's own
arithmetic and nothing else: both arms in one typed `RobotState`; one native
action per control step, which this benchmark expresses as an absolute world
pose and a gripper opening per arm, submitted to its own planner; and the
arm-indexed forms of upstream's trajectory and gripper loops, whose algorithms
are unchanged. An arm the program does not name holds its last commanded pose,
which is exactly what the benchmark's own starter action does. Poses are in the
world frame, because that is the frame this benchmark publishes its end-effector
sensors and camera calibration in, so no calibration stands between a commanded
pose and the pose the planner receives.

What the pinned Panda description cannot do is solve a six-joint arm: the PyRoki
client rejects the embodiment rather than answering wrongly. Upstream met this
same problem on its own YAM station and answered it with `yam_real/kinematics.py`,
a local solver over that robot's own model, and `kinematics.py` follows that
precedent. The model is the one RMBench publishes -- `cam.runtime.rmbench`, a
frozen, task-independent record of joint geometry, released limits and the fixed
base and action-frame calibration, with source checksums, which every method on
this benchmark reads and which carries no task, object, contact or scoring
information. It answers `solve_ik` and `forward_kinematics` in ASPIRE's own typed
records, is registered under both its own name and the API's documented default
so an unmodified `MotionStrategy()` reaches it, and names itself in the
controller metadata, the IK diagnostics and the trace span. cuRobo has no
configuration for this station, so no trajectory or pose planner is offered and
an explicit request for one reports that the backend is not configured.

Checked against the benchmark rather than assumed, on `press_button` and
`put_back_block`:

| Check | Result |
|---|---|
| Recomputed FK vs the published `forward_kinematics` | 0.0, bit for bit, on both arms over a recorded episode |
| Published FK vs the benchmark's own `*_ee_pose` | <= 1.9e-3 m, 6.2e-3 rad over a recorded episode |
| IK of the measured pose | 1.4e-6 m, 4.8e-6 rad; joint error 0.0 |
| `move_to_joints` holding the measured configuration | converged, joint error 0.0 |
| Commanded +5 cm in world z | measured tool moved +4.97 cm |
| `set_gripper(0.5, arm="secondary")` | reached 0.5, the second arm alone |

The one repair this needed is in the host's own glue: the published model
formats its answer with `Rotation.as_quat(canonical=True)`, which is newer than
the SciPy this benchmark's pinned environment carries, so `kinematics.py`
recomputes the same transform from the model's published origins, axes and
calibration instead. Upgrading a recorded benchmark's environment for a
baseline's convenience is not a trade this project makes.

### The development loop

ASPIRE ships no agent loop for a simulated benchmark: upstream drives its
Code-as-Policy campaigns from a coding agent working in a task directory, which
reads the API reference and the method's shared skill library, writes a program,
runs it with `cap-harness run`, reads the run directory and writes the next
version. The host builds that directory and starts that agent.

| Piece | Where |
|---|---|
| Task directory, task brief, agent launch, submission, held-out batch | `cam_baselines.launch` (`aspire_*`) |
| The one command the directory may call to run an episode | `cam_baselines.aspire_episode` |
| The brief itself, one template for all four benchmarks | `cam_baselines/prompts/aspire_task.md` |

The directory holds the API reference, the run-artifact contract, the method's
shipped skill library, the assigned demonstrations read-only at `experts/`, and
two scripts. `bin/episode` runs one episode on the next assigned reset identity
-- the ledger chooses it, so the method names a program and a purpose but never
an episode -- and `bin/submit` freezes a program by hashing its bytes. Upstream's
curriculum, its cross-task skill promotion and its verifier stage are not run:
each task develops alone, as each task did for RAX, so no task's result carries
another task's work.

## RoboMME-Plus: zero-shot transfer and adaptation

RoboMME-Plus is the same tasks, embodiment and action family as regular RoboMME
-- its CaM interface subclasses RoboMME's -- with the benchmark's own perceptual
and mechanism variations and an execution budget it resolves privately per
episode. Two different questions are asked of it, and they are separate studies.

**Zero-shot (T2).** The RoboMME programs, unchanged, on RoboMME-Plus's held-out
split. No development, no model call, no demonstration: the bytes, the digest
and the runtime all come from the RoboMME study, while the ledger, the split and
the artifacts are the transfer study's own. `transfer_prepare` seals every task
at the source's digest before an episode runs, so a transfer whose source never
froze fails at preparation rather than sealing itself at whatever arrives first.

**Adaptation (A1-A3).** The same programs, developed onward under RoboMME-Plus's
own published protocol: three assigned training identities per task and five for
MoveCube, at most ten counted attempts cycling them, held-out seeds excluded,
and MoveCube from a blank policy because regular RoboMME has no program for it.
Three settings, following the benchmark's three published plans:

| Setting | Demonstrations | Attempts | Starts from |
|---|---|---|---|
| A1 `robomme_plus_demo_only` | 3 (5 for MoveCube) | 0 | its own frozen RoboMME program |
| A2 `robomme_plus_interaction_10` | none; the same identities are assigned, with no recording | 10 | its own frozen RoboMME program |
| A3 `robomme_plus_demo_interaction_10` | 3 (5 for MoveCube) | 10 | its own frozen RoboMME program |

Each method adapts its *own* program: RAX adapts RAX's, ASPIRE adapts ASPIRE's,
and nothing crosses between them. The starting point is written into the study
at preparation (`initialization.json`, with the source trial or program and its
digest), so a development that began from something else would disagree with the
study's own record.

Two facts about the protocol needed host changes, both of them the published
setting's rather than a method's. The attempt budget exceeds the assignment here
-- ten attempts over three identities -- where every other setting grants one
attempt per identity, so a setting may declare `cycle_identities` and the ledger
hands the assignment out in order, repeating it; `next_identity` already did
this. And the demonstrations come from the benchmark's own v2 training release
rather than a CaM pool, so `pools.py` carries that release as a pool pinned by
the sha256 of its released manifest, which holds the hash of every file in it.
The release stores an episode as a group of `timestep_<i>` records rather than
as per-field arrays, so `demonstrations.export_plus_task` copies it record by
record; the whole released file for a task *is* its assigned episodes, so that
export filters nothing by episode, and what it does withhold is the per-episode
seed the package carries beside them.

How each method starts from its program is each method's own mechanism:

- **RAX** has a second stage of its own. `adaptation_source` names the finished
  trial, and the harness carries that trial's registered code and memory, plus a
  compacted summary of its conversation, into the new environment and writes an
  `ADAPTATION.md` saying what changed. Nothing from the source's held-out
  evaluation is readable: the import reads the *exploration checkpoint*, the
  source as it stood when its exploration ended, and verifies it against the
  hash the source recorded.
- **ASPIRE**'s unit is one program file, so the submitted program is placed in
  the workspace as `code/v00_inherited.py` and the brief says where it came
  from, that the variations may break parts of it, and that submitting it
  unchanged is a legitimate answer.

The k-shot reading the settings are built for is **attempts, not
demonstrations**: all demonstrations are staged before the first edit, so the
only axis that grows during a development is how many counted attempts have been
spent. Each method records its candidates against that axis -- RAX's `state.json`
already registers every bundle with its hash, and `aspire_episode` snapshots the
program each counted attempt runs under `candidates/attempt-NN/` -- so a 1-, 3-,
5- or 10-attempt policy is read off by **position**, the candidate that stood
before attempt k+1, and never by which candidate scores best on held-out
episodes. Only the endpoints are scored for now.

Development recordings are sampled rather than complete. RoboMME-Plus's run
configuration captures every frame of every episode, which over hundreds of
episodes is tens of gigabytes of per-observation arrays nobody reads; a setting
may declare `development_recording` and `recording_sample`, and the host then
keeps a whole rollout for the first counted attempt of each task and results
alone for the rest. Nothing in the measurement depends on it -- a method receives
its observations through the episode packet, never from the capture directory.

### Host defects found while scoring, and their repairs

Eight faults in the host's own code voided whole tasks or arms. Each was found
because a result looked like a method failure and was not: a program that
executes no steps is not a program that drives badly. All eight are repaired in
the overlay, in a patch, or in `cam_baselines`; the affected arms were archived
with their evidence and prepared fresh or re-run, and their episodes are
retained unscored.

| Defect | Reached | Looked like | Repair |
|---|---|---|---|
| `ProgramExecutor` passed `__builtins__` as a `MappingProxyType`; CPython 3.10's `IMPORT_NAME` reads that slot as a real dict, so `import math` -- the one import the program contract allows -- raised `SystemError` before the first statement | RMBench and RoboMemArena, the two Python 3.10 environments | `program_ok: false`, `steps_executed: 0`, scored as a timeout | `dict(_SAFE_BUILTINS)`, a fresh copy of the same restricted mapping per execution, in `patches/cam-baselines.patch` |
| `CamBenchAdapter._camera` labelled every camera pose `robot_base`, while the two-arm adapter publishes state in `world`. The frames are numerically identical here, so only the label disagreed -- and `mask_to_point_cloud(..., target_frame="world")` refuses to convert between frames it was not given | RMBench, all ten tasks | four tasks raising from their own localization guard, six catching it and returning without commanding the robot | `base_frame` property on the adapter, overridden to `world` by the two-arm subclass, used by `_camera` and `_state` |
| The runner read the frozen program with `Path(program).read_text()`, no encoding. Under an episode whose locale resolved to ASCII, a program opening with an em dash died decoding | one task per arm carried a non-ASCII byte; it only struck RMBench's `press_button` | 100 episodes scored `timeout` having executed no steps | explicit `encoding="utf-8"`, plus `PYTHONUTF8`/`LANG` pinned in every episode environment |
| `calibration._pose_matrix` read a pose as seven floats. Under GPU physics ManiSkill reports it as a batched tensor on the card, which NumPy will not convert, so the read returned `{"error": "TypeError: can't convert cuda:0 device type tensor..."}` and the adapter refused the episode for having no calibration | MIKASA-Robo's `ShellGameTouch-VLA-v0`, the only GPU-physics task in the suite, in both its arms. RAX was untouched: it drives the native action space and never asks for calibration | 0/50 in each MIKASA arm, read as a task the method could not do at all | bring the tensor back to host memory and take the single environment's row; verified by reporting calibration identical to CPU-physics `RememberColor3` |
| RAX's supervisor takes a read-only boundary observation at episode start, for its own recording, under a fixed 30 s limit. On a benchmark whose first observation after reset is large -- RoboMME prepends a conditioning video of several hundred frames, RoboMemArena publishes a two-camera RGB-D scene -- that read costs tens of seconds, and `propagate_timeout=True` turns the overrun into the episode's own execution deadline. Because the stage label has not advanced, the supervisor files it as `reason=timeout, timeout_stage=environment_setup` | every RAX arm with an expensive first observation: RoboMME's `VideoPlaceButton` (49/50) and `VideoPlaceOrder` (45/50), ten RoboMemArena tasks (106 episodes), and both transfer arms | episodes scored `timeout` with no container created, no stdout, no model call and no step: the program never loaded. Re-running them at a quarter of the concurrency reproduced it, so it is a limit, not contention | `patches/boundary-observation.patch`: the boundary read's limit is 300 s. It cannot favour the method -- the boundary frame is never shown to the controller, and the episode's own 4,500 s wall limit still bounds it. One traced episode spent 28.0 s of 30 on that read, which is how close to the edge every conditioning-video episode sat |
| `CamBenchAdapter._camera` converts the benchmark's integer depth to metres by dividing by 1,000 and then asserts the result is non-negative, which held on every camera of the first four benchmarks. RoboMME-Plus's `MoveCube` wrist camera looks past the scene, and the benchmark reports those 2,415 unmeasurable pixels as the `int16` floor `-32768` rather than as the documented 0, so the assertion fired before the program saw its first frame | the ASPIRE RoboMME-Plus transfer arm, `MoveCube` only; the same episodes' front camera is clean (min 220, max 2,939, no negatives) | `program_ok: false` with no step executed, scored as a timeout, in 10 of 50 episodes | the sentinel reads as unknown: `depth_m[depth_m < 0.0] = 0.0`, the same value the benchmark documents for a pixel it cannot measure. CaM passes the raw `int16` through untouched, so the repair belongs to ASPIRE's adapter and not to the benchmark |
| The episode's wall clock was read only inside `Episode.step`, which bounds a method that drives slowly but not one that never drives: a program spinning in its own perception, or waiting on a provider that never answers, holds the episode open for as long as its process lives | one ASPIRE episode of the RoboMME-Plus transfer arm, `VideoUnmaskSwap` identity 22 | nothing: the row sat `running` for 10.2 hours at full CPU with 0 steps and a 48-byte partial video, which blocked that identity and left the arm one episode short | `Episode._watch` starts a timer at construction and marks an expired episode `timeout` -- the outcome `close` already records for a method that stopped driving, and a status that makes `host_fault` a no-op, so a late interrupt cannot recast the overrun as an unscored host fault. `aspire_episode.bound` then stops the process itself, 300 s later and repeating, because marking an episode cannot make a spinning program return. No scored outcome changes: a step taken after the deadline was already answered `timeout` |
| The attempt ledger is a SQLite file on the shared filesystem, where five held-out workers commit at once and one metadata round trip can take seconds. A worker that lost the write lock raised `OperationalError: database is locked` | any arm scored at concurrency; it surfaced on the ShellGameTouch re-score, costing 25 of 50 episodes | 21 episodes with no row at all (the loss was inside `reserve`) and 4 rows stuck `running`, which then blocked their identities | the lock wait is 600 s and `_patient` retries the whole transaction six times. Retrying the transaction rather than the statement is what makes it safe: `connect()` commits through `with db`, so a timed-out transaction rolls back whole and no attempt can be counted twice |

The third defect exposed a scoring bug worth its own note. An episode that
reaches its first observation and then stops is scored `timeout`, because that
is what a method which stops driving looks like. When the *host* fails around
the program, the same silence was being charged to the method. `Episode` now has
`host_fault()`, which the runner calls when a failure escapes to it, so such an
episode is recorded `harness_error` and left unscored.

Two operational faults in the same period were not defects in the harness but
did cost episodes, and are archived the same way. A task cannot seal while a
counted attempt is open, so three attempts left `running` when the host killed
their processes blocked their held-out batches for two days. And placing every
batch on one card drove it to 81.1 of 81.9 GB, at which point the benchmark's
own renderer returned `RuntimeError: cannot create buffer` at the first
observation of 40 consecutive episodes; `aspire-evaluate` gained a `--shard i/n`
option so one task's identities spread across cards without two collections
racing for the same episode.

One of these repairs reached further than a re-score. The calibration fault
refused the episode at construction, so in MIKASA's 50+50 arm it also consumed
all fifty of `ShellGameTouch-VLA-v0`'s *counted* attempts: that program was
written against fifty rollouts that never happened. A re-score would only have
measured a policy developed blind, so the task was prepared fresh under
`mikasa_demo_interaction_50.20261226T221205Z` -- same assigned demonstrations,
same attempt budget, same clock, same held-out identities, verified equal to
the original record -- and re-developed from a blank program. Its demo-only arm
needed only the re-score, because a demo-only study never reaches the
simulator during development and the fault could not touch it.

## Known deviations

- Three of RAX's own tests fail against the patched runtime, each a test of
  something a patch deliberately changes. Measured like for like in one
  environment, the benchmark-registry patch alone gives 44 failed / 775 passed /
  44 skipped, and all three patches give the same 44 plus these:
  `test_controller_backend.py::test_repeated_exploration_layouts_are_accepted_but_formal_stays_held_out`
  asserts the old "1..1000" message for a setting that may now grant zero
  attempts; `test_claude_relay.py::test_the_frontend_runs_in_its_own_session_without_operator_variables`
  asserts that no `RAX_` variable reaches the host MCP frontend, which is exactly
  the selection a per-task artifact root, and the root an adaptation source is
  read from, have to pass through; and
  `test_controller_docker.py::test_evaluation_output_filesystem_enforces_byte_cap`
  asserts a kernel quota on the bundle's output filesystem, which is now an
  operator budget. Of the other container tests in that file, 10 of 11 pass
  against real containers. Two further tests of the deleted privileged helper
  (`test_auto_research_codex.py::test_mkfs_is_found_in_sbin_when_path_omits_it`,
  `test_workspace_storage.py::test_the_helper_waits_out_a_busy_docker_daemon`)
  are removed along with it.
- The controller sandbox's output cap is advisory. `snapshot` still refuses a
  bundle whose files exceed `artifact_bytes`, so nothing oversized is ever
  registered, but a runaway controller can fill its own task directory before
  that check runs.
- `msgpack` is installed into each benchmark environment and into the host
  environment, because RAX's simulator RPC needs it in the simulator process.
  The reference integration adds it the same way. This is provisioning, not
  code, so a benchmark environment added later needs it added too:
  `envs/robomme_plus/.venv` had none, and because RoboMME-Plus's zero-shot arm
  had borrowed RoboMME's registry entry -- and so RoboMME's environment -- the
  gap only appeared when the adaptation settings gave it a registry entry of its
  own. Every held-out launch of the first task then died in about two seconds
  with `ModuleNotFoundError`. No attempt was counted and no episode recorded, so
  there was nothing to archive; the arm was simply re-run once the environment
  carried `msgpack==1.2.4`.
- ASPIRE's IK on RMBench is not ASPIRE's own solver. The pinned Panda
  description cannot represent a six-joint arm, so the benchmark's published
  robot model answers `solve_ik` and `forward_kinematics` behind the unchanged
  typed tools, following upstream's own `yam_real/kinematics.py` precedent. Both
  are bounded least-squares pose solvers and the numbers above show the
  round trip is exact, but the solver behind that one tool differs from the one
  the other three benchmarks use, and a program's experience of a failed solve
  differs with it. cuRobo is unavailable on that station for the same reason, so
  RMBench programs plan transits with interpolation and staging only.
- `requests` is installed into the RoboMemArena environment; the other three
  already carried it. It is a core `cap-harness` dependency, and the provider
  clients are HTTP clients.

## RoboMemArena starts

Since 2027-01-02 the RoboMemArena adapter redraws a start whose objects fall or roll before the policy acts
([rule](../benchmarks/robomemarena.md#unstable-starts-are-redrawn)). RAX and ASPIRE start episodes through the same adapter, so they get the same starts as CaM,
in training and in testing. Runs prepared earlier keep their pinned runtime and the official starts: prepare again to use the redraw, and keep
the two kinds of score apart. Only T18, T19 and T25 have unstable test starts, so the frozen policies need to be tested again on these three tasks only.
