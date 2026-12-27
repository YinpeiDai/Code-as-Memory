# RAX and ASPIRE coding-agent baselines: detailed plan

Status: executed. All six settings are developed, frozen and scored for both
methods as of 2026-12-27; the numbers are in [results.md](results.md) and the
harness repairs made while scoring are in [implementation.md](implementation.md).
This document remains the protocol of record — what was planned and why — and is
not rewritten to match the outcome.

Branch `baselines/rax-aspire` from `a1e94c2`. Data, development logs and
evaluation live under the run root configured for the workspace
(`/shared/CaM_baselines` here).

## 1. Purpose

Measure two published coding-agent methods, **RAX** and **ASPIRE**, under the
same data, model, interaction budget, development wall clock and held-out
evaluation as CaM, so the comparison isolates the method. Both methods are
borrowed from their RoboMME-Plus integrations and keep their native workflows.

| Method | Upstream core | Integration source | Native workflow kept |
|---|---|---|---|
| RAX | `robot-agent-exploration/rax` `d49c8ad6` (`libero-pro/container`; offline `upstream.bundle`, sha256 `66577843…`) | `RoboMME/robomme_benchmark` `main` `4acae703`, `scripts/plus_eval/agentic_methods/rax` | one Claude Code session per task in an offline container; MCP robot tools; explore → compile `controller.py` → register bundle → clean rehearsal → submit; frozen bundle evaluated alone |
| ASPIRE | `NVlabs/ASPIRE` `fa00f0ef` | same commit, `agentic_methods/aspire` | one campaign per (benchmark, setting): coordinator, per-task workers, verifier, shared skill library; robot API with SAM3, Contact-GraspNet, PyRoki/cuRobo; frozen programs + library evaluated |

Shared accounting comes from the same commit's `scripts/plus_eval/benchmark_io`
(ledger, demo export, freeze, deadline, Bedrock relay, queue).

Each method keeps its own harness and its own design. Nothing is carried over
from CaM: not its tool service or `perceive_*`/`act_*` contract, not its policy
runtime, memory declaration or revision model, and not its prompts. CaM supplies
only the shared boundary — episode construction and native scoring, the public
observation/action contract and step limits, the ledger, identity schedule,
clock, freeze and held-out evaluation. The host-side glue is accounting and
transport; it adds no perception, planning or policy selection to either method.
A baseline that borrowed CaM's design would stop measuring the published method.
See [setup.md](setup.md) for the provisioned host.

## 2. Fixed decisions (user, 2026-12-12)

1. MIKASA demo-only matches CaM's **up-to-250/task** arm.
2. Per-task development wall clock: **6 h** (CaM coding timeout 21,600 s), both
   methods, all settings. Includes API time, offline work and rollouts; resumes
   preserve the clock. After expiry: ≤ 120 s read-only wrap-up/submission of an
   existing eligible program, no edits or rollouts.
3. Demonstrations: **the same assigned H5 content CaM received**, exported to each
   method's native demo format, plus the read-only per-task H5.
4. ASPIRE on RMBench uses RMBench's **native EE-pose planner** (`take_action`,
   the same action interface as CaM); SAM3 and Contact-GraspNet stay; PyRoki and
   cuRobo are not used for this embodiment.

## 3. Experiments

Twelve independent studies: {RAX, ASPIRE} × six settings. Each study has its own
prepared root, ledger and clock; no evidence is pooled across studies.

| ID | Benchmark | Setting | Tasks | Demos/task | Simulator attempts/task | Test eps/task | Test eps |
|---|---|---|---:|---:|---:|---:|---:|
| S1 | RMBench | demo-only 50 | 10 | 50 (`battery_try` 49, `blocks_ranking_try` 49, `observe_and_pickup` 48) | 0 | 100 | 1,000 |
| S2 | RoboMME | demo-only 25 | 16 | 25 (9 easy / 8 medium / 8 hard) | 0 | 50 | 800 |
| S3 | MIKASA VLA suite | demo-only up to 250 | 5 | ShellGameTouch 237, InterceptMedium 56, RememberColor3 250, RememberColor5 250, RememberColor9 246 | 0 | 50 | 250 |
| S4 | MIKASA VLA suite | 50 demos + 50 interactions | 5 | 50 | 50 | 50 | 250 |
| S5 | RoboMemArena | demo-only 50 | 26 | 50 (T04 32) | 0 | 50 | 1,300 |
| S6 | RoboMemArena | 50 demos + 50 interactions | 26 | 50 (T04 32) | 50 (T04 32) | 50 | 1,300 |

Per method: 88 task developments, 5,100 test episodes. Total: 176 task
developments, 10,200 test episodes.

Matching CaM definitions:

- Tasks are CaM's plan task lists:
  `configs/rmbench/experiments/demo_only_50.json`,
  `configs/robomme/experiments/demo_only_25.json`,
  `configs/mikasa_robo_vla_suite_250/experiments/demo_only_250.json`,
  `configs/mikasa_robo_vla_suite/experiments/demo_interaction_50.json`,
  `configs/robomemarena/experiments/demo_only_50.json`,
  `configs/robomemarena/experiments/demo_interaction_50.json`.
- Interaction attempts follow CaM's `demo_cycle`: the N attempts use exactly the
  N assigned demo reset identities, each once, in assigned order, across all code
  revisions, workers and sessions. Failed setup, previews, rehearsals and verifier
  runs consume attempts. No other training seeds are offered.
- MIKASA physics: CPU except `ShellGameTouch-VLA-v0` (GPU physics/IK), as CaM.

## 4. Data

### Sources and pins

Copy the H5 files once from the existing CaM pools (`public_runs/demos/…`, NFS)
to `/data/daiyp/CaM_baselines/data/demos/<pool>/h5/`. Verify every file against
the pinned manifest before use; do not regenerate or replay demonstrations.

| Pool | HF repo @ revision | Manifest sha256 | Used by | H5 size |
|---|---|---|---|---:|
| `rmbench-50` | `Yinpei/rmbench-50-demos` @ `08991668` | `8d849c33…` | S1 | 162 GB |
| `robomme-25` | `Yinpei/robomme-25-demos` @ `6c0d4404` | `11b6ef4a…` | S2 | 71 GB |
| `mikasa-vla-250` | `Yinpei/mikasa_robo-vla-suite-250-demos` @ `186b9552` | `c205bc01…` | S3 | 6.4 GB |
| `mikasa-50` (5 task files only) | `Yinpei/mikasa_robo-50-demos` @ `e3b881ce` | `3330366b…` | S4 | 1.8 GB |
| `robomemarena-50` | `Yinpei/robomemarena-50-demos` @ `b204d825` | `e0277fcc…` | S5, S6 | 291 GB |

About 532 GB of H5 copies (2.0 TB free on `/data`, 86 % used). Rollout previews,
jobs and subset directories are not copied.

### What each task receives

- **Demo content:** the task's assigned episodes only, identical to CaM's
  assignment (`data_assignment` in `scripts/develop_batch.py`; the full pools
  already equal the plan counts here, so no subset is drawn). Fields, per frame:
  - RMBench: head/front/left_wrist/right_wrist 240×320 RGB + int16 depth (mm),
    K and extrinsics, per-arm `ee_pose` (7), joints (6), gripper; frames about
    every 15 simulator steps, no commands.
  - RoboMME: front/wrist 256×256 RGB + int16 depth, K/extrinsics, TCP pose,
    joints (7), fingers (2), `eef_action`, `joint_action`, `waypoint_action`,
    `is_demo` (conditioning-video frames).
  - MIKASA: base/hand 256×256 RGB + int16 depth, extrinsics, static K, TCP (6),
    joints (7), fingers (2), recorded `action`.
  - RoboMemArena: agentview/wrist 256×256 RGB + int16 depth, extrinsics, static
    K, TCP (XYZ + axis-angle), joints (7), fingers (2), replayed `action`.
  - Goal/instruction text as in the H5. Episode IDs remain; simulator seeds are
    not part of the export.
- **Export formats** (generated by `cam_baselines.demos`, hashes recorded; one
  export per (pool, task) shared read-only by both methods' studies):
  - RAX `completion_sequence`: ordered per-camera frame sequences with
    timestamps, plus a `manifest.json` per demo with proprio and action arrays.
  - ASPIRE demonstration directory: per-demo `observations` (RGB-D in metres,
    intrinsics, camera poses in robot base, robot state) and `actions`.
  - Plus the raw per-task H5, read-only, so neither method loses information
    that CaM had.
- **Interaction settings (S4, S6):** the ordered list of assigned training reset
  identities is held by the host. Agents see opaque indices `0..N-1`; reset
  inputs (seeds, XML, initial state) never enter the agent workspace.
- **Held-out data:** never exported, mounted or listed for agents.

## 5. Settings

### Common to both methods

| Item | Value |
|---|---|
| Coding agent | Claude Code (host CLI, version recorded), Opus 5.5 `us.anthropic.claude-opus-5-5` via AWS Bedrock relay, high reasoning effort |
| Credentials | held by the host relay; never inside agent containers |
| Optional external models | none (RAX's Gemini service disabled) |
| Development wall clock | 6 h per task (Section 2) |
| Attempts | Section 3; ledger commits before simulator construction; no refunds |
| Prompts | each method's upstream prompts + one benchmark interface sheet per benchmark (Section 6.4) + the setting statement (demos available? attempt budget? deadline?). No CaM prompts, no task-specific hints |
| Evaluation | frozen programs; local providers only; no frontier-model calls |

### RAX

- One session per task; per-task exploration seeds = the assigned identities
  (S4/S6), none in demo-only. Demo-only uses RAX's offline submission exception
  (zero simulator starts); interaction settings require the clean rehearsal of the
  submitted bundle, charged to the same budget.
- Container limits from the RoboMME-Plus integration (wall per command 1 h,
  8 GB RAM, 2 CPUs, 4 GB workspace), observation profile `rgbd`.
- Changes to the borrowed integration: budget/test-count/seed checks become
  study-configured (today hard-coded to ≤ 10 attempts and 50 test episodes);
  per-benchmark backends replace `services/robomme_plus`.

### ASPIRE

- One campaign per study, with the upstream coordinator choosing the curriculum;
  per-task budget and clock enforced by the campaign wrapper; `k = 4` task workers
  per campaign (RoboMME-Plus value), adjusted after smoke.
- Providers per GPU: SAM3 (local checkpoint), Contact-GraspNet; PyRoki/cuRobo for
  the Panda benchmarks (RoboMME, MIKASA, RoboMemArena). SAM3 transient HTTP
  retries (≤ 3, 1 s/2 s backoff) as in the integration.
- Demo-only: no simulator verification (skills remain unverified, as natively).

### Per-benchmark episode interface (identical to CaM's)

Episodes are constructed and scored only by CaM's interface code
(`src/cam/interface/<bench>/`) at CaM's simulator pins, each in its own env.

| Benchmark | Robot / native action | Control | Test step limit | Sim env |
|---|---|---|---|---|
| RMBench | dual arm; 16-D absolute EE pose + gripper per arm, one native `take_action(ee)` (planned) per step; MotionError beyond 0.02 m / 0.1 rad | planned macro step | per task: 250–3,500 (`_eval_step_limit.yml`) | `envs/rmbench/.venv` (3.10) |
| RoboMME | Panda; absolute world TCP `(x,y,z,roll,pitch,yaw,gripper)`, −1 close / +1 open; conditioning video before execution | 20 Hz | 1,300 | `envs/robomme/.venv` (3.11) |
| MIKASA | Panda; normalized `pd_ee_delta_pose` in [−1,1] | 20 Hz | ShellGameTouch 30, InterceptMedium 60, RememberColor3/5/9 25 | `envs/mikasa_robo/.venv` (3.11) |
| RoboMemArena | Panda; OSC_POSE delta in [−1,1] (0.05 m / 0.5 rad), gripper +1 close / −1 open; 10 uncounted settle steps | 20 Hz | 2,500 | `envs/robomemarena/.venv` (3.10) |

Method mappings onto these actions:

- RAX: tools `<bench>.status`, `<bench>.observe`, `<bench>.step(actions[k])`
  (chunked native actions), `<bench>.pixel_to_position` (from public depth and
  calibration). RMBench tools address both arms.
- ASPIRE: `native_step` maps the API's arm command to the native action:
  RoboMME absolute TCP (via FK of the joint target, or joint control if CaM's
  interface exposes it — use exactly CaM's controller); MIKASA and RoboMemArena
  per-tick EE delta from FK(target) − current pose, clipped to the native range;
  RMBench two arms, `plan_motion`/`execute_trajectory` routed to native
  `take_action`.

## 6. Harness isolation (no privileged information)

### 6.1 Threat model

The coding agent (and every child/resumed session) may read anything reachable
from its container and may write code that runs on the host simulator service.
Leaks happen through mounts, installed packages, the network, tool replies,
error messages, demo exports, prompts and the frozen-run environment.

### 6.2 Forbidden to agents (all studies)

| Category | Items |
|---|---|
| Simulator/task source | `third_party/{rmbench,robomme_benchmark,mikasa_robo,robomemarena}` and any installed copy (RoboTwin task classes, expert `play_once`, BDDL/stage definitions, ManiSkill task code, RoboMME task code), simulator envs `envs/*/.venv`, assets |
| Hidden state | object poses, contacts, privileged task state, oracle/expert actions at run time, subgoals, success predicates, RoboMemArena CSR stage progress |
| Split data | test metadata (`metadata/test`, `env_metadata/test`, `ood_test`), test seeds, train metadata beyond the opaque assigned indices, reset XML/initial states, unassigned demos (e.g. the other 50 of RoboMME's 100, MIKASA's full 250 for S4, RoboMemArena's 100) |
| Prior solutions | CaM repo (`solutions/`, `configs/solutions/`, `src/cam/prompts`, docs/results, `public_runs`, `runs`), CaM dev-log datasets, RoboMME-Plus ASPIRE/RAX `solutions/` and runs (overlapping RoboMME tasks), other method studies in this campaign |
| Results | any held-out outcome, of this or any study, including for choosing a program |
| Network | everything except the model relay endpoint |

Allowed: method upstream source and native skills, the benchmark interface sheet
(6.4), assigned demonstrations, public episode observations (RGB-D, calibration,
proprio, goal, RoboMME conditioning video), public terminal outcome (task success
or failure, step-limit/timeout, public error text) of counted training attempts.

### 6.3 Enforcement

1. **Process separation.** Simulators run only in host processes started by the
   `cam_baselines` simulator service in the benchmark's env. The agent container
   has no GPU, no simulator packages and no host filesystem beyond its mounts.
   The existing image `robomme-plus-rax-agent:smoke` (`d143d08a`) contains only
   torch/torchvision; rebuild a pinned `cam-baselines-agent` image from RAX's
   `agent_runtime.Dockerfile` and record the digest.
2. **Mount allowlist.** RAX: `/workspace` (capped), `runtime/demonstrations`
   (read-only export of the task), method skills. ASPIRE: campaign workspace,
   per-task demo exports, upstream source copy. Nothing from the CaM repo, the
   data root or other studies is mounted.
3. **Network.** Containers on `--network none` with the relay reached over a Unix
   socket (RAX) or the operator bridge (ASPIRE). Probe both at launch.
4. **RPC allowlist and packet filter.** Only the documented tools cross the
   boundary. Replies are assembled from a public-field whitelist
   (cameras, depth, intrinsics, extrinsics, robot state, goal, step id,
   terminated/truncated, public success, sanitized error). Exceptions from the
   simulator are reduced to a type and a short public message (no tracebacks or
   file paths). RoboMemArena `native_metrics.csr` never leaves the host.
5. **Opaque identities.** Agents request `episode=i` (assigned index) or the next
   identity; seeds/XML stay host-side.
6. **Ledger outside reach.** `study.json`, `attempts.sqlite3`, clocks and the
   queue live in the host-owned study root; agents query them only via `status`.
7. **Frozen runs.** Rehearsal and evaluation run the frozen program in a fresh
   container with only the policy, its library and the public runtime; no demo
   mount, no write-back, no model relay, network none.
8. **Demo export filter.** Exports contain only the fields in Section 4; the
   exporter asserts no seeds, no test identities and the assigned count.

### 6.4 Benchmark interface sheet

One short public document per benchmark, written for this study and reviewed
before launch: robot, cameras and resolutions, depth units, frames, action vector
layout and limits, gripper sign, control rate, step limit semantics, terminal
outcome semantics, conditioning video (RoboMME). It is derived from CaM's public
interface facts only, without CaM's method guidance, task strategies or
thresholds. Its hash is pinned in each study.

### 6.5 Pre-launch harness audit (automated + manual)

- Container canaries: attempt to read each forbidden path, import each simulator
  package, resolve/connect an external host, read the ledger; all must fail and
  be logged.
- Packet-schema tests per benchmark: replies contain only whitelisted keys.
- Ledger tests: attempt reserved before construction; exhausted budget blocks
  construction; demo-only has zero starts; identity order equals CaM's assignment.
- Export tests: field set and counts per task.
- Manual review of the interface sheets and the assembled prompts.
Run with the RoboMME-Plus audit skill's three checks in mind
(no forbidden information, rollout budget, no test-time optimization).

## 7. Development logs to save

Study root: `/data/daiyp/CaM_baselines/runs/<UTC timestamp>/<method>/<benchmark>/<setting>/`

| Path | Content |
|---|---|
| `study/` | `study.json` (pinned plan, tasks, budgets, demo manifest hashes, identity list hash), `attempts.sqlite3`, `benchmark_source.json`, interface-sheet and prompt hashes, image digest, runtime source manifest (upstream commits, patch hashes), Claude CLI version |
| `development/<task or campaign>/prompts/` | every prompt and installed instruction file as the agent received it (CLAUDE.md/AGENTS.md/TASK.md, setting statement, resume prompts) |
| `development/…/transcripts/` | Claude Code stream-json for every session, child agent and resume, with timestamps; stderr; launch commands; never edited (credentials redacted only in publication copies) |
| `development/…/tools.jsonl` | every tool/RPC call: time, name, arguments, text reply, attempt id; rejected calls included |
| `development/…/history/` | content-addressed snapshots of all code and notes at every API turn and before every simulator request; registered bundles/skill-library versions with sha256 |
| `development/…/rollouts/<attempt>/` | `attempt.json`, `outcome.json`, `events.jsonl`, `actions.jsonl`, public observation log, `rollout.mp4` |
| `development/…/clock.json` | start, pauses/resumes, expiry and wrap-up events |
| `development/…/report.md` | the agent's own development report and submitted program id |
| `development_api/` | relay request/response records with provider usage (input, output, cache read/write tokens), latency and the pinned rate card |
| `freeze/<task>/` | frozen policy copy, `frozen_evaluation.json` (policy sha256, attempt count at freeze, freeze time) |
| `evaluation/` | Section 8 |
| `audit/` | pre-launch audit, post-run audit report (three checks) |

Large raw media stays here; a public archive later uses a redacted, unpacked
copy (RoboMME-Plus `privacy.py`), never the originals.

## 8. Held-out evaluation

- **Trigger:** queued as soon as a task's program freezes (CaM rule), running
  alongside development.
- **Episodes:** every test record of CaM's metadata for the task — RMBench 100
  (seeds from 100000, official search), RoboMME 50 (`env_metadata/test`),
  MIKASA 50 (seeds `4242424242 + i`), RoboMemArena 50 (seeds 50–99).
- **Execution:** one fresh simulator process and one fresh program process per
  episode; frozen policy hash checked at the start and end of each episode; no
  state carried between episodes; same step limits and scoring as CaM; native
  success only (RoboMemArena CSR recorded for reporting, not returned anywhere).
- **Limits:** RoboMME-Plus runtime policy — controller wall 20 min/episode,
  setup 10 min, no-progress 3 min, provider request 60 s, simulator RPC 180 s,
  outer worker 35 min. Timeouts and policy errors are failures.
- **Infrastructure failures** (simulator crash before the first policy step,
  provider service exhaustion, host OOM): archive the attempt, retry the same
  frozen policy on the same episode, up to 3 setup attempts; report the count.
  Never retry policy outcomes.
- **Artifacts:** per episode `result.json` (success, steps, wall time, errors,
  infrastructure errors, policy hash), logs; video for the first 5 episodes per
  task; summary per task and study.
- **Isolation:** evaluation outcomes are written to `evaluation/` only, outside
  every development mount, and are never shown to agents.

## 9. Scheduler

Extends `benchmark_io/unified_study.py` into `src/cam_baselines/scheduler/`.
One monitor process per campaign root with `queue.sqlite3`, `schedule_policy.json`,
`progress.json`, `STOP`.

**Jobs**

| Kind | Unit | Resources |
|---|---|---|
| `prepare` | study | CPU only; pins everything in `study/`; no API, no simulator |
| `develop` | RAX: task; ASPIRE: campaign (`k` workers) | coding slots (1 or `k`); simulator lease per training rollout; ASPIRE provider set on its GPU |
| `freeze` | task | CPU |
| `evaluate` | episode batch for one frozen task | one simulator slot per running episode |

**Admission**

- Coding slots: 8 total (CaM default), fair-shared between methods by remaining
  task developments; dispatch alternates benchmarks.
- Simulator slots: GPU list from `schedule_policy.json` (re-read every cycle, so
  released GPUs can be added while running); launch only if live free memory ≥
  benchmark estimate + 4 GiB headroom (estimates measured in smoke); ≤ 5 test
  simulators per GPU; 5 s spacing between launches on a GPU; MIKASA ShellGameTouch
  counted as a GPU-physics job.
- ASPIRE providers: one set per GPU in use, health-checked, restarted on failure.
- Host guard: no new job when free RAM < 32 GiB or load is saturated.

**Ordering**

1. Demo-only studies first (no simulator load during development): S2, S1, S3, S5.
2. Interaction studies S4, S6 as coding slots free.
3. Within a study, tasks in plan order; evaluation of frozen tasks interleaved.

**Reliability**

- Heartbeats per job; idle watchdog 30 min for development, per-episode limits
  for evaluation; development clocks are independent of the watchdog.
- `STOP` stops dispatching; running jobs finish. `resume` restarts the monitor
  with ledgers, clocks, identities and queued state unchanged.
- Crash recovery: a lost development job resumes the same session and clock;
  a lost evaluation episode is an infrastructure failure (Section 8).
- `cam-baselines status`: per study tasks prepared/developing/frozen/evaluated,
  attempts used, test episodes done, successes, API cost so far.

## 10. Phases and exit checks

| # | Phase | Exit check |
|---|---|---|
| 0 | Setup: submodules at `a1e94c2` pins; borrow upstream into `baselines/upstream/` with `PROVENANCE.json`; copy and verify H5 pools; agent image; ASPIRE providers and SAM3 checkpoint; relay | hashes verify; runtime assembly reproducible; provider health OK |
| 1 | Simulator service, ledger, demo export | unit tests (`tests/baselines/`); per benchmark, a scripted hold episode on a train identity and a test identity reproduces CaM's step limit and terminal outcome |
| 2 | Adapters: RoboMME → RoboMemArena → MIKASA → RMBench (RAX + ASPIRE each) | tool/schema tests; commanded motion moves the robot as specified; replaying one demo's recorded actions reaches success where the benchmark is deterministic |
| 3 | Scheduler | unit tests for admission, fair share, STOP/resume, retry rules; dry run with fake jobs |
| 4 | Harness audit + smoke | Section 6.5 passes; smoke: one task per benchmark per method in a throwaway root (never reported); measure simulator memory and episode time |
| 5 | Launch | 12 studies prepared in one fresh root; monitored to completion |
| 6 | Results | [results.md](results.md) filled from `result.json`; costs; post-run audits; README/CLAUDE.md updated |

## 11. Estimates

- API: RoboMME-Plus ASPIRE/RAX cost about $5–13 per task at ≤ 10 attempts and
  150 min. With 6 h and 50 attempts in S4/S6, expect roughly $1.5–4k total.
- Wall clock: about 3 days of development with 8 coding slots; evaluation of
  10,200 episodes mostly overlaps and adds 1–2 days.
- Disk: ~532 GB demos + exports + development media, kept under ~1 TB.

## 12. Risks and open items

- RMBench's CaM reference has three recorded values (998, 1,000, 994 /1,000);
  results.md uses the documented 998/1,000 until resolved.
- ASPIRE on RMBench lacks its IK/planner stack; capability loss is reported.
- MIKASA's 25–60-step limits and EE-delta control may penalize trajectory-style
  programs; reported, not tuned.
- ASPIRE providers (~24 GiB/GPU estimate) compete with simulators; smoke decides
  worker counts.
- RoboMME-Plus baseline policies cover regular RoboMME's tasks; they are
  excluded from every agent's reach (Section 6.2).
