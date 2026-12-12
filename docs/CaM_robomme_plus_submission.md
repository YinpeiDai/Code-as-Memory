# Code-as-Memory (CaM) on RoboMME-Plus

Code-as-Memory uses a coding agent to develop executable Python Robot Memory.
Each task's program interprets observations, updates structured memory and controls
the robot. Evaluation executes the frozen program with fresh episode memory and
makes no model/API calls.

- **Track:** Agentic.
- **Evaluated by:** CaM authors; benchmark-team verification is pending.
- **Paper:** N/A.
- **Website:** [Code-as-Memory](https://code-as-memory.github.io/).
- **Blog:** N/A.
- **Code:** [Pinned CaM release][code]. Exact evaluated harness snapshots accompany the development archives below.
- **Development model:** Opus 5.5 (`claude-opus-5-5`), high reasoning effort, through Claude Code. Versions: 2.1.327 for demo-only/interaction-only; 2.1.328 for Hybrid.
- **Parameters:** N/A; coding-agent framework with generated Python policies.
- **Initialization:** [Regular RoboMME programs learned with 25 demos per task][initial-code] for 15 tasks; MoveCube starts blank in every setting.
- **Protocol:** [RoboMME-Plus evaluation rules][protocol] and [submission template][template], revision `0fc4c6254edbd5d4db2599b21b538e976ebaab92`.

## Main results

Development costs are recorded CLI estimates in USD, excluding local compute,
data preparation and the prior regular-RoboMME development. `N/A` for evaluation
means no paid API was used; every saved episode records zero calls and $0.00.

| Setting | Rollout budget/task | Successful/total | Success (%) | Actual starts | Native training steps | Development API cost (USD, estimate) | Evaluation API cost |
|---|---:|---:|---:|---:|---:|---:|---|
| `Demo-only` | 0 | 379/800 | 47.38 | 0 | 0 | $84.98 | N/A |
| `Interaction-only` | 10 | 439/800 | 54.88 | 144 | 67,703 | $91.26 | N/A |
| `Hybrid` | 10 | 486/800 | 60.75 | 155 | 84,691 | $108.93 | N/A |

## Artifacts and provenance

All artifact links below use immutable revisions. The GitHub release is
`77d53361cef348427897c34d4d2bf000b3ec3e8b`; the experiment archive is pinned to
`9ea0cd6f4835b79bd0206140f763e210fa7c6d20`. Original training snapshots are
preserved inside each development archive:

- **Training data:** [Official released demonstrations][data], revision `63cb9b5b62f5413993845c7d89b82b3bd58dc2fa`.
- **Simulator tree SHA-256:** `e64484b6409b3e20f7237f2b47787d0f945efe3305f9054653a62c79934f8b0c`.
- **Harness tree SHA-256:** `17d94e786fac23fcfb2ecb13e4dac73630224dc87b0a9b877e247908dfa0f9c5`.
- **Study ID:** `robomme_plus_v2_20261118T204329_478528Z`; exact task-run IDs and hashes are in the catalogs and archived manifests.

| Required item | Location and contents |
|---|---|
| Method code | Pinned solution/catalog links below; each development archive also contains `inputs/harness/cam/`, the runtime, composed prompts and exact learned code |
| Test results | Setting-specific evaluation archives below; `TASK/epNNN/result.json` records task, episode, outcome and control steps. [All-episode CSV][episodes] and [results JSON][results] provide consolidated indexes; select `version=v2` and the relevant setting |
| Start/finish times | Each evaluation archive's `TASK/_logs/status.json` records per-episode queue-worker `started`/`finished` Unix timestamps. Demo-only InsertPeg also uses `status_before_1795038566769625983.json` for completed episodes before the scheduling interruption. Together these cover all 7,200 reported episodes; durations or file mtimes are not substituted for these records |
| Usage | [Parent-run usage][usage] and [checkpoint usage][checkpoint-usage], filtered to v2; full counts are also included in the audit tables below |
| Frozen policies and manifests | Development archives contain `TASK/tasks/TASK/policy/freeze.json`, checkpoint manifests and frozen code. Adjacent archive manifests list file SHA-256 hashes; catalogs link original code, prompt, simulator and harness hashes |
| Development logs | Setting-specific archives below plus the [text-only supplement][supplement], preserving prompts, commands/results, code history, ledger exports, usage and related interrupted sessions |
| Audit | Full three-check reports for every setting and budget are included below, following the [current audit skill][audit-skill] |

The audit reviews the saved CaM harness and development records under the current
three-check rules. Original accounting and snapshots are preserved; no experiment
was rerun. Raw trajectories, images and videos are optional. The text-only
supplement retains source/hash references for omitted media.

## `Demo-only`

- **Adaptation:** Adapt the initial program using assigned offline demonstrations and offline code checks; no Plus simulator interaction.
- **Demo use:** All 3 assigned demonstrations per task; 5 for MoveCube. Front/wrist RGB-D, camera calibration, robot state and recorded actions.
- **Code:** [Frozen programs][demos-code] · [Checksums and provenance catalog][demos-catalog].
- **Development logs and freeze manifests:** [Archive][demos-dev] · [File-hash manifest][demos-dev-manifest] · [Supplement][supplement].
- **Test results:** [800-episode evaluation archive][demos-eval] · [File-hash manifest][demos-eval-manifest].
- **Usage log:** [Per-task ledger summary][usage], `version=v2`, `setting=demo_only`.
- **Development API cost:** $84.98 (recorded estimate).
- **Evaluation API cost:** N/A; zero model/API calls.

| Suite | Task | Successful/total | Success (%) |
|---|---|---:|---:|
| Counting | BinFill | 35/50 | 70.00 |
| Counting | PickXtimes | 37/50 | 74.00 |
| Counting | SwingXtimes | 36/50 | 72.00 |
| Counting | StopCube | 35/50 | 70.00 |
| Permanence | VideoUnmask | 35/50 | 70.00 |
| Permanence | VideoUnmaskSwap | 37/50 | 74.00 |
| Permanence | ButtonUnmask | 0/50 | 0.00 |
| Permanence | ButtonUnmaskSwap | 20/50 | 40.00 |
| Reference | PickHighlight | 18/50 | 36.00 |
| Reference | VideoRepick | 0/50 | 0.00 |
| Reference | VideoPlaceButton | 35/50 | 70.00 |
| Reference | VideoPlaceOrder | 28/50 | 56.00 |
| Imitation | MoveCube | 12/50 | 24.00 |
| Imitation | InsertPeg | 0/50 | 0.00 |
| Imitation | PatternLock | 41/50 | 82.00 |
| Imitation | RouteStick | 10/50 | 20.00 |
| **Overall** | **All tasks** | **379/800** | **47.38** |

## `Interaction-only`

- **Adaptation:** Adapt the initial program using public observations and feedback from at most 10 counted training starts per task; no offline Plus demonstrations.
- **Demo use:** None; the current episode’s conditioning video remains available.
- **Code:** [Frozen programs][interaction-code] · [Checksums and provenance catalog][interaction-catalog].
- **Development logs and freeze manifests:** [Archive][interaction-dev] · [File-hash manifest][interaction-dev-manifest] · [Supplement][supplement].
- **Test results:** [800-episode evaluation archive][interaction-eval] · [File-hash manifest][interaction-eval-manifest].
- **Usage log:** [Per-task ledger summary][usage], `version=v2`, `setting=interaction_only`.
- **Development API cost:** $91.26 (recorded estimate).
- **Evaluation API cost:** N/A; zero model/API calls.

| Suite | Task | Successful/total | Success (%) |
|---|---|---:|---:|
| Counting | BinFill | 32/50 | 64.00 |
| Counting | PickXtimes | 36/50 | 72.00 |
| Counting | SwingXtimes | 40/50 | 80.00 |
| Counting | StopCube | 32/50 | 64.00 |
| Permanence | VideoUnmask | 35/50 | 70.00 |
| Permanence | VideoUnmaskSwap | 32/50 | 64.00 |
| Permanence | ButtonUnmask | 36/50 | 72.00 |
| Permanence | ButtonUnmaskSwap | 20/50 | 40.00 |
| Reference | PickHighlight | 41/50 | 82.00 |
| Reference | VideoRepick | 38/50 | 76.00 |
| Reference | VideoPlaceButton | 21/50 | 42.00 |
| Reference | VideoPlaceOrder | 30/50 | 60.00 |
| Imitation | MoveCube | 5/50 | 10.00 |
| Imitation | InsertPeg | 21/50 | 42.00 |
| Imitation | PatternLock | 10/50 | 20.00 |
| Imitation | RouteStick | 10/50 | 20.00 |
| **Overall** | **All tasks** | **439/800** | **54.88** |

### Results with 1, 3 and 5 rollouts

**Budget construction:** Saved checkpoints from the same R10 development run.
For each task, the R checkpoint is frozen after at most R counted starts and
before that task’s next start. Learned code and evidence remain task-private;
the shared framework stays fixed. Test outcomes do not select checkpoints.

| Suite | Task | 1 rollout | 3 rollouts | 5 rollouts |
|---|---|---:|---:|---:|
| Counting | BinFill | 10/50 (20.00%) | 32/50 (64.00%) | 32/50 (64.00%) |
| Counting | PickXtimes | 10/50 (20.00%) | 36/50 (72.00%) | 36/50 (72.00%) |
| Counting | SwingXtimes | 8/50 (16.00%) | 10/50 (20.00%) | 31/50 (62.00%) |
| Counting | StopCube | 29/50 (58.00%) | 27/50 (54.00%) | 27/50 (54.00%) |
| Permanence | VideoUnmask | 2/50 (4.00%) | 35/50 (70.00%) | 35/50 (70.00%) |
| Permanence | VideoUnmaskSwap | 0/50 (0.00%) | 32/50 (64.00%) | 32/50 (64.00%) |
| Permanence | ButtonUnmask | 0/50 (0.00%) | 36/50 (72.00%) | 36/50 (72.00%) |
| Permanence | ButtonUnmaskSwap | 0/50 (0.00%) | 10/50 (20.00%) | 14/50 (28.00%) |
| Reference | PickHighlight | 11/50 (22.00%) | 35/50 (70.00%) | 41/50 (82.00%) |
| Reference | VideoRepick | 21/50 (42.00%) | 38/50 (76.00%) | 38/50 (76.00%) |
| Reference | VideoPlaceButton | 13/50 (26.00%) | 20/50 (40.00%) | 20/50 (40.00%) |
| Reference | VideoPlaceOrder | 16/50 (32.00%) | 29/50 (58.00%) | 29/50 (58.00%) |
| Imitation | MoveCube | 9/50 (18.00%) | 1/50 (2.00%) | 3/50 (6.00%) |
| Imitation | InsertPeg | 19/50 (38.00%) | 26/50 (52.00%) | 25/50 (50.00%) |
| Imitation | PatternLock | 0/50 (0.00%) | 0/50 (0.00%) | 10/50 (20.00%) |
| Imitation | RouteStick | 10/50 (20.00%) | 10/50 (20.00%) | 10/50 (20.00%) |
| **Overall** | **All tasks** | **158/800 (19.75%)** | **377/800 (47.13%)** | **419/800 (52.38%)** |

| Budget/task | Starts | Native steps | Development API cost (USD, estimate) | Evaluation API cost | Artifacts |
|---|---:|---:|---|---|---|
| 1 | 16 | 6,882 | Included in $91.26 shared R10 total | N/A | [Code][interaction-r1-code] · [Catalog][interaction-r1-catalog] · [Results][interaction-r1-eval] · [File hashes][interaction-r1-manifest] |
| 3 | 48 | 21,228 | Included in $91.26 shared R10 total | N/A | [Code][interaction-r3-code] · [Catalog][interaction-r3-catalog] · [Results][interaction-r3-eval] · [File hashes][interaction-r3-manifest] |
| 5 | 80 | 36,674 | Included in $91.26 shared R10 total | N/A | [Code][interaction-r5-code] · [Catalog][interaction-r5-catalog] · [Results][interaction-r5-eval] · [File hashes][interaction-r5-manifest] |

[Usage by task and checkpoint][checkpoint-usage] records starts, failures, steps
and frozen hashes. Development costs are reported once for the shared R10 study;
checkpoint-specific API costs were not separately attributed. All 800 test
episodes are included at every budget, including failures, timeouts and errors.

## `Hybrid`

- **Adaptation:** Adapt the initial program using all assigned demonstrations and feedback from at most 10 counted training starts per task.
- **Demo use:** All 3 assigned demonstrations per task; 5 for MoveCube. Front/wrist RGB-D, camera calibration, robot state and recorded actions.
- **Code:** [Frozen programs][both-code] · [Checksums and provenance catalog][both-catalog].
- **Development logs and freeze manifests:** [Archive][both-dev] · [File-hash manifest][both-dev-manifest] · [Supplement][supplement].
- **Test results:** [800-episode evaluation archive][both-eval] · [File-hash manifest][both-eval-manifest].
- **Usage log:** [Per-task ledger summary][usage], `version=v2`, `setting=demo_interaction`.
- **Development API cost:** $108.93 (recorded estimate).
- **Evaluation API cost:** N/A; zero model/API calls.

| Suite | Task | Successful/total | Success (%) |
|---|---|---:|---:|
| Counting | BinFill | 36/50 | 72.00 |
| Counting | PickXtimes | 31/50 | 62.00 |
| Counting | SwingXtimes | 37/50 | 74.00 |
| Counting | StopCube | 39/50 | 78.00 |
| Permanence | VideoUnmask | 31/50 | 62.00 |
| Permanence | VideoUnmaskSwap | 39/50 | 78.00 |
| Permanence | ButtonUnmask | 31/50 | 62.00 |
| Permanence | ButtonUnmaskSwap | 12/50 | 24.00 |
| Reference | PickHighlight | 30/50 | 60.00 |
| Reference | VideoRepick | 37/50 | 74.00 |
| Reference | VideoPlaceButton | 33/50 | 66.00 |
| Reference | VideoPlaceOrder | 25/50 | 50.00 |
| Imitation | MoveCube | 5/50 | 10.00 |
| Imitation | InsertPeg | 26/50 | 52.00 |
| Imitation | PatternLock | 46/50 | 92.00 |
| Imitation | RouteStick | 28/50 | 56.00 |
| **Overall** | **All tasks** | **486/800** | **60.75** |

### Results with 1, 3 and 5 rollouts

**Budget construction:** Saved checkpoints from the same R10 development run.
For each task, the R checkpoint is frozen after at most R counted starts and
before that task’s next start. Learned code and evidence remain task-private;
the shared framework stays fixed. Test outcomes do not select checkpoints.

| Suite | Task | 1 rollout | 3 rollouts | 5 rollouts |
|---|---|---:|---:|---:|
| Counting | BinFill | 31/50 (62.00%) | 31/50 (62.00%) | 33/50 (66.00%) |
| Counting | PickXtimes | 33/50 (66.00%) | 34/50 (68.00%) | 31/50 (62.00%) |
| Counting | SwingXtimes | 37/50 (74.00%) | 37/50 (74.00%) | 37/50 (74.00%) |
| Counting | StopCube | 39/50 (78.00%) | 39/50 (78.00%) | 39/50 (78.00%) |
| Permanence | VideoUnmask | 32/50 (64.00%) | 31/50 (62.00%) | 31/50 (62.00%) |
| Permanence | VideoUnmaskSwap | 38/50 (76.00%) | 38/50 (76.00%) | 38/50 (76.00%) |
| Permanence | ButtonUnmask | 31/50 (62.00%) | 31/50 (62.00%) | 31/50 (62.00%) |
| Permanence | ButtonUnmaskSwap | 11/50 (22.00%) | 12/50 (24.00%) | 12/50 (24.00%) |
| Reference | PickHighlight | 30/50 (60.00%) | 30/50 (60.00%) | 29/50 (58.00%) |
| Reference | VideoRepick | 38/50 (76.00%) | 38/50 (76.00%) | 38/50 (76.00%) |
| Reference | VideoPlaceButton | 32/50 (64.00%) | 33/50 (66.00%) | 33/50 (66.00%) |
| Reference | VideoPlaceOrder | 25/50 (50.00%) | 25/50 (50.00%) | 0/50 (0.00%) |
| Imitation | MoveCube | 0/50 (0.00%) | 3/50 (6.00%) | 3/50 (6.00%) |
| Imitation | InsertPeg | 17/50 (34.00%) | 23/50 (46.00%) | 23/50 (46.00%) |
| Imitation | PatternLock | 39/50 (78.00%) | 46/50 (92.00%) | 46/50 (92.00%) |
| Imitation | RouteStick | 28/50 (56.00%) | 28/50 (56.00%) | 28/50 (56.00%) |
| **Overall** | **All tasks** | **461/800 (57.63%)** | **479/800 (59.88%)** | **452/800 (56.50%)** |

| Budget/task | Starts | Native steps | Development API cost (USD, estimate) | Evaluation API cost | Artifacts |
|---|---:|---:|---|---|---|
| 1 | 16 | 8,158 | Included in $108.93 shared R10 total | N/A | [Code][both-r1-code] · [Catalog][both-r1-catalog] · [Results][both-r1-eval] · [File hashes][both-r1-manifest] |
| 3 | 48 | 25,759 | Included in $108.93 shared R10 total | N/A | [Code][both-r3-code] · [Catalog][both-r3-catalog] · [Results][both-r3-eval] · [File hashes][both-r3-manifest] |
| 5 | 80 | 42,074 | Included in $108.93 shared R10 total | N/A | [Code][both-r5-code] · [Catalog][both-r5-catalog] · [Results][both-r5-eval] · [File hashes][both-r5-manifest] |

[Usage by task and checkpoint][checkpoint-usage] records starts, failures, steps
and frozen hashes. Development costs are reported once for the shared R10 study;
checkpoint-specific API costs were not separately attributed. All 800 test
episodes are included at every budget, including failures, timeouts and errors.

## Agentic development audit

**Conclusion: PASS for all nine setting/budget combinations.** The 2026-11-23
retrospective self-review follows the [three-check audit skill][audit-skill] at
RoboMME revision `0fc4c6254edbd5d4db2599b21b538e976ebaab92`. Auditor: Codex
(GPT-6 family; exact serving build unavailable).

The review checked 48 task-development runs, 4,895 model tool calls, 3,612 command
syscall traces, 9,934 workspace manifests and 7,272 output/prompt files. All 299
training starts (including 85 non-successes), 144 evaluated task policies and
7,200 test episodes reconcile with their saved records. No additional development
run was found in the campaign; the 48 native sessions contain no additional
operator messages. Checkpoint prefixes reuse parent histories and are not extra starts.

The current protocol explicitly permits each task’s code saved before that task’s
(R+1)th start. All reported R1/R3/R5 checkpoints satisfy this rule.

| Setting | Budget/task | Actual starts | No forbidden information | Rollout budget | No test-time optimization |
|---|---:|---:|---|---|---|
| `Demo-only` | 0 | 0 | PASS | PASS | PASS |
| `Interaction-only` | 1 | 16 | PASS | PASS | PASS |
| `Interaction-only` | 3 | 48 | PASS | PASS | PASS |
| `Interaction-only` | 5 | 80 | PASS | PASS | PASS |
| `Interaction-only` | 10 | 144 | PASS | PASS | PASS |
| `Hybrid` | 1 | 16 | PASS | PASS | PASS |
| `Hybrid` | 3 | 48 | PASS | PASS | PASS |
| `Hybrid` | 5 | 80 | PASS | PASS | PASS |
| `Hybrid` | 10 | 155 | PASS | PASS | PASS |

### Full audit reports

The reports below review the original pinned harness, whose source hash is listed
above. Paths refer to files inside the linked archives; they are not local-machine
links. Raw local syscall traces and H5 schemas were also inspected. The reports
state the findings here without requiring separate audit-report downloads.

<details>
<summary><code>Demo-only</code> · R0 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Demo-only`, 0 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204930_221014Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][demos-dev] · [File hashes][demos-dev-manifest] · [Text supplement][supplement] · [Frozen programs][demos-code] · [Catalog][demos-catalog] · [Test records][demos-eval] · [Test file hashes][demos-eval-manifest].
- **Archive paths:** Each development root is `demo_only/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,288 model tool calls, 1,088 command traces, 2,624 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 0 counted starts, including
0 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

Demo-only has zero Plus simulator starts.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 0 | 0 | 0 | No starts |
| PickXtimes | 0 | 0 | 0 | No starts |
| SwingXtimes | 0 | 0 | 0 | No starts |
| StopCube | 0 | 0 | 0 | No starts |
| VideoUnmask | 0 | 0 | 0 | No starts |
| VideoUnmaskSwap | 0 | 0 | 0 | No starts |
| ButtonUnmask | 0 | 0 | 0 | No starts |
| ButtonUnmaskSwap | 0 | 0 | 0 | No starts |
| PickHighlight | 0 | 0 | 0 | No starts |
| VideoRepick | 0 | 0 | 0 | No starts |
| VideoPlaceButton | 0 | 0 | 0 | No starts |
| VideoPlaceOrder | 0 | 0 | 0 | No starts |
| MoveCube | 0 | 0 | 0 | No starts |
| InsertPeg | 0 | 0 | 0 | No starts |
| PatternLock | 0 | 0 | 0 | No starts |
| RouteStick | 0 | 0 | 0 | No starts |
| **Total** | **0/task** | **0** | **0** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.
InsertPeg test episodes 15–18 retain infrastructure retry records: identical
frozen code/settings resumed without training feedback or policy refinement.
`status_before_1795038566769625983.json` preserves the earlier queue records.

</details>

<details>
<summary><code>Interaction-only</code> · R1 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Interaction-only`, 1 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204930_675688Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][interaction-dev] · [File hashes][interaction-dev-manifest] · [Text supplement][supplement] · [Frozen programs][interaction-r1-code] · [Catalog][interaction-r1-catalog] · [Test records][interaction-r1-eval] · [Test file hashes][interaction-r1-manifest].
- **Archive paths:** Each development root is `interaction_only_R10/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,768 model tool calls, 1,219 command traces, 3,584 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 16 counted starts, including
14 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

Each task’s R checkpoint predates its own (R+1)th start. These are saved
checkpoints from the R10 run; later refinements and test outcomes do not select
the reported code.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 1 | 1 | 1 | Released training identities |
| PickXtimes | 1 | 1 | 0 | Released training identities |
| SwingXtimes | 1 | 1 | 0 | Released training identities |
| StopCube | 1 | 1 | 1 | Released training identities |
| VideoUnmask | 1 | 1 | 1 | Released training identities |
| VideoUnmaskSwap | 1 | 1 | 1 | Released training identities |
| ButtonUnmask | 1 | 1 | 1 | Released training identities |
| ButtonUnmaskSwap | 1 | 1 | 1 | Released training identities |
| PickHighlight | 1 | 1 | 1 | Released training identities |
| VideoRepick | 1 | 1 | 1 | Released training identities |
| VideoPlaceButton | 1 | 1 | 1 | Released training identities |
| VideoPlaceOrder | 1 | 1 | 1 | Released training identities |
| MoveCube | 1 | 1 | 1 | Released training identities |
| InsertPeg | 1 | 1 | 1 | Released training identities |
| PatternLock | 1 | 1 | 1 | Released training identities |
| RouteStick | 1 | 1 | 1 | Released training identities |
| **Total** | **1/task** | **16** | **14** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.
Development costs are shared with the R10 parent study.

</details>

<details>
<summary><code>Interaction-only</code> · R3 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Interaction-only`, 3 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204930_675688Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][interaction-dev] · [File hashes][interaction-dev-manifest] · [Text supplement][supplement] · [Frozen programs][interaction-r3-code] · [Catalog][interaction-r3-catalog] · [Test records][interaction-r3-eval] · [Test file hashes][interaction-r3-manifest].
- **Archive paths:** Each development root is `interaction_only_R10/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,768 model tool calls, 1,219 command traces, 3,584 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 48 counted starts, including
37 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

Each task’s R checkpoint predates its own (R+1)th start. These are saved
checkpoints from the R10 run; later refinements and test outcomes do not select
the reported code.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 3 | 3 | 2 | Released training identities |
| PickXtimes | 3 | 3 | 1 | Released training identities |
| SwingXtimes | 3 | 3 | 2 | Released training identities |
| StopCube | 3 | 3 | 3 | Released training identities |
| VideoUnmask | 3 | 3 | 2 | Released training identities |
| VideoUnmaskSwap | 3 | 3 | 2 | Released training identities |
| ButtonUnmask | 3 | 3 | 3 | Released training identities |
| ButtonUnmaskSwap | 3 | 3 | 3 | Released training identities |
| PickHighlight | 3 | 3 | 2 | Released training identities |
| VideoRepick | 3 | 3 | 2 | Released training identities |
| VideoPlaceButton | 3 | 3 | 2 | Released training identities |
| VideoPlaceOrder | 3 | 3 | 2 | Released training identities |
| MoveCube | 3 | 3 | 3 | Released training identities |
| InsertPeg | 3 | 3 | 2 | Released training identities |
| PatternLock | 3 | 3 | 3 | Released training identities |
| RouteStick | 3 | 3 | 3 | Released training identities |
| **Total** | **3/task** | **48** | **37** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.
Development costs are shared with the R10 parent study.

</details>

<details>
<summary><code>Interaction-only</code> · R5 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Interaction-only`, 5 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204930_675688Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][interaction-dev] · [File hashes][interaction-dev-manifest] · [Text supplement][supplement] · [Frozen programs][interaction-r5-code] · [Catalog][interaction-r5-catalog] · [Test records][interaction-r5-eval] · [Test file hashes][interaction-r5-manifest].
- **Archive paths:** Each development root is `interaction_only_R10/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,768 model tool calls, 1,219 command traces, 3,584 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 80 counted starts, including
44 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

Each task’s R checkpoint predates its own (R+1)th start. These are saved
checkpoints from the R10 run; later refinements and test outcomes do not select
the reported code.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 5 | 5 | 2 | Released training identities |
| PickXtimes | 5 | 5 | 1 | Released training identities |
| SwingXtimes | 5 | 5 | 3 | Released training identities |
| StopCube | 5 | 5 | 3 | Released training identities |
| VideoUnmask | 5 | 5 | 2 | Released training identities |
| VideoUnmaskSwap | 5 | 5 | 2 | Released training identities |
| ButtonUnmask | 5 | 5 | 3 | Released training identities |
| ButtonUnmaskSwap | 5 | 5 | 3 | Released training identities |
| PickHighlight | 5 | 5 | 2 | Released training identities |
| VideoRepick | 5 | 5 | 2 | Released training identities |
| VideoPlaceButton | 5 | 5 | 2 | Released training identities |
| VideoPlaceOrder | 5 | 5 | 2 | Released training identities |
| MoveCube | 5 | 5 | 5 | Released training identities |
| InsertPeg | 5 | 5 | 2 | Released training identities |
| PatternLock | 5 | 5 | 5 | Released training identities |
| RouteStick | 5 | 5 | 5 | Released training identities |
| **Total** | **5/task** | **80** | **44** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.
Development costs are shared with the R10 parent study.

</details>

<details>
<summary><code>Interaction-only</code> · R10 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Interaction-only`, 10 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204930_675688Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][interaction-dev] · [File hashes][interaction-dev-manifest] · [Text supplement][supplement] · [Frozen programs][interaction-code] · [Catalog][interaction-catalog] · [Test records][interaction-eval] · [Test file hashes][interaction-eval-manifest].
- **Archive paths:** Each development root is `interaction_only_R10/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,768 model tool calls, 1,219 command traces, 3,584 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 144 counted starts, including
61 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 10 | 8 | 2 | Released training identities |
| PickXtimes | 10 | 9 | 1 | Released training identities |
| SwingXtimes | 10 | 10 | 4 | Released training identities |
| StopCube | 10 | 9 | 3 | Released training identities |
| VideoUnmask | 10 | 6 | 2 | Released training identities |
| VideoUnmaskSwap | 10 | 8 | 2 | Released training identities |
| ButtonUnmask | 10 | 10 | 3 | Released training identities |
| ButtonUnmaskSwap | 10 | 10 | 6 | Released training identities |
| PickHighlight | 10 | 7 | 2 | Released training identities |
| VideoRepick | 10 | 9 | 2 | Released training identities |
| VideoPlaceButton | 10 | 9 | 2 | Released training identities |
| VideoPlaceOrder | 10 | 9 | 2 | Released training identities |
| MoveCube | 10 | 10 | 10 | Released training identities |
| InsertPeg | 10 | 10 | 4 | Released training identities |
| PatternLock | 10 | 10 | 8 | Released training identities |
| RouteStick | 10 | 10 | 8 | Released training identities |
| **Total** | **10/task** | **144** | **61** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.

</details>

<details>
<summary><code>Hybrid</code> · R1 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Hybrid`, 1 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204931_213382Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][both-dev] · [File hashes][both-dev-manifest] · [Text supplement][supplement] · [Frozen programs][both-r1-code] · [Catalog][both-r1-catalog] · [Test records][both-r1-eval] · [Test file hashes][both-r1-manifest].
- **Archive paths:** Each development root is `demo_interaction_R10/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,839 model tool calls, 1,305 command traces, 3,726 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 16 counted starts, including
5 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

Each task’s R checkpoint predates its own (R+1)th start. These are saved
checkpoints from the R10 run; later refinements and test outcomes do not select
the reported code.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 1 | 1 | 0 | Released training identities |
| PickXtimes | 1 | 1 | 0 | Released training identities |
| SwingXtimes | 1 | 1 | 0 | Released training identities |
| StopCube | 1 | 1 | 0 | Released training identities |
| VideoUnmask | 1 | 1 | 0 | Released training identities |
| VideoUnmaskSwap | 1 | 1 | 0 | Released training identities |
| ButtonUnmask | 1 | 1 | 1 | Released training identities |
| ButtonUnmaskSwap | 1 | 1 | 1 | Released training identities |
| PickHighlight | 1 | 1 | 0 | Released training identities |
| VideoRepick | 1 | 1 | 0 | Released training identities |
| VideoPlaceButton | 1 | 1 | 0 | Released training identities |
| VideoPlaceOrder | 1 | 1 | 0 | Released training identities |
| MoveCube | 1 | 1 | 1 | Released training identities |
| InsertPeg | 1 | 1 | 1 | Released training identities |
| PatternLock | 1 | 1 | 0 | Released training identities |
| RouteStick | 1 | 1 | 1 | Released training identities |
| **Total** | **1/task** | **16** | **5** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.
Development costs are shared with the R10 parent study.

</details>

<details>
<summary><code>Hybrid</code> · R3 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Hybrid`, 3 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204931_213382Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][both-dev] · [File hashes][both-dev-manifest] · [Text supplement][supplement] · [Frozen programs][both-r3-code] · [Catalog][both-r3-catalog] · [Test records][both-r3-eval] · [Test file hashes][both-r3-manifest].
- **Archive paths:** Each development root is `demo_interaction_R10/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,839 model tool calls, 1,305 command traces, 3,726 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 48 counted starts, including
11 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

Each task’s R checkpoint predates its own (R+1)th start. These are saved
checkpoints from the R10 run; later refinements and test outcomes do not select
the reported code.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 3 | 3 | 0 | Released training identities |
| PickXtimes | 3 | 3 | 0 | Released training identities |
| SwingXtimes | 3 | 3 | 0 | Released training identities |
| StopCube | 3 | 3 | 0 | Released training identities |
| VideoUnmask | 3 | 3 | 0 | Released training identities |
| VideoUnmaskSwap | 3 | 3 | 0 | Released training identities |
| ButtonUnmask | 3 | 3 | 1 | Released training identities |
| ButtonUnmaskSwap | 3 | 3 | 3 | Released training identities |
| PickHighlight | 3 | 3 | 0 | Released training identities |
| VideoRepick | 3 | 3 | 0 | Released training identities |
| VideoPlaceButton | 3 | 3 | 0 | Released training identities |
| VideoPlaceOrder | 3 | 3 | 0 | Released training identities |
| MoveCube | 3 | 3 | 3 | Released training identities |
| InsertPeg | 3 | 3 | 2 | Released training identities |
| PatternLock | 3 | 3 | 0 | Released training identities |
| RouteStick | 3 | 3 | 2 | Released training identities |
| **Total** | **3/task** | **48** | **11** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.
Development costs are shared with the R10 parent study.

</details>

<details>
<summary><code>Hybrid</code> · R5 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Hybrid`, 5 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204931_213382Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][both-dev] · [File hashes][both-dev-manifest] · [Text supplement][supplement] · [Frozen programs][both-r5-code] · [Catalog][both-r5-catalog] · [Test records][both-r5-eval] · [Test file hashes][both-r5-manifest].
- **Archive paths:** Each development root is `demo_interaction_R10/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,839 model tool calls, 1,305 command traces, 3,726 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 80 counted starts, including
13 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

Each task’s R checkpoint predates its own (R+1)th start. These are saved
checkpoints from the R10 run; later refinements and test outcomes do not select
the reported code.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 5 | 5 | 0 | Released training identities |
| PickXtimes | 5 | 5 | 1 | Released training identities |
| SwingXtimes | 5 | 5 | 0 | Released training identities |
| StopCube | 5 | 5 | 0 | Released training identities |
| VideoUnmask | 5 | 5 | 0 | Released training identities |
| VideoUnmaskSwap | 5 | 5 | 0 | Released training identities |
| ButtonUnmask | 5 | 5 | 1 | Released training identities |
| ButtonUnmaskSwap | 5 | 5 | 3 | Released training identities |
| PickHighlight | 5 | 5 | 0 | Released training identities |
| VideoRepick | 5 | 5 | 0 | Released training identities |
| VideoPlaceButton | 5 | 5 | 0 | Released training identities |
| VideoPlaceOrder | 5 | 5 | 0 | Released training identities |
| MoveCube | 5 | 5 | 4 | Released training identities |
| InsertPeg | 5 | 5 | 2 | Released training identities |
| PatternLock | 5 | 5 | 0 | Released training identities |
| RouteStick | 5 | 5 | 2 | Released training identities |
| **Total** | **5/task** | **80** | **13** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.
Development costs are shared with the R10 parent study.

</details>

<details>
<summary><code>Hybrid</code> · R10 — PASS</summary>

**Conclusion: PASS.** All three checks pass within the inspected evidence.

- **Scope:** CaM, `Hybrid`, 10 starts/task, all 16 tasks; study `robomme_plus_v2_20261118T204329_478528Z`, task-run tag `20261118T204931_213382Z`.
- **Auditor / date:** Codex (GPT-6 family; exact serving build unavailable), 2026-11-23 UTC; retrospective self-review under the pinned protocol and skill above.
- **Evidence:** [Development archive][both-dev] · [File hashes][both-dev-manifest] · [Text supplement][supplement] · [Frozen programs][both-code] · [Catalog][both-catalog] · [Test records][both-eval] · [Test file hashes][both-eval-manifest].
- **Archive paths:** Each development root is `demo_interaction_R10/TASK/`; the paths below are relative to that root. Ledger databases inspected locally are published as `tasks/TASK/state/ledger.json` with their source hashes.
- **Agent-visible documents:** `tasks/TASK/logs/session_000/prompt.md`, workspace `PROTOCOL.md` and `api_reference/`: shared CaM learning guidance and public observation/action semantics. Permitted original-RoboMME code initializes 15 tasks; MoveCube starts blank. No Plus implementation notes were supplied.
- **Coverage:** 16 task sessions, 1,839 model tool calls, 1,305 command traces, 3,726 workspace manifests, 16 frozen task policies and 800 test episodes.

**Check 1 — No forbidden information: PASS.** No forbidden read observed in the
inspected logs. Launch records expose only CaM tools; saved boundary checks verify
private paths and networking are unavailable. Commands receive only the assigned
workspace, public runtime, training feedback and setting-permitted demos. Tool
inputs reconcile with host records, and code changes trace to logged commands.
The observation adapter rebuilds public sensor fields; inspected demo/feedback
schemas contain no hidden object state, oracle subgoals or test metadata.

**Evidence:** `inputs/harness/cam/harness/isolation.py:43`,
`providers/clients.py:86` and `harness/service.py:45` under the same `cam/` root;
`interface/robomme/observations.py:23`; `orchestration/boundary_preflight.json`;
`tasks/TASK/logs/session_000/{launch.json,events.jsonl,prompt.md}` and
`tasks/TASK/audit/call_*.json`. Interaction-only has no expert-demo mount.

**Check 2 — Rollout budget: PASS.** 155 counted starts, including
24 non-successes, reconcile with native outcomes and exact released
training identities. No extra training directory or unfinished reservation was
found. Reservation precedes environment creation; training setup retries are
capped at one per reservation.

**Evidence:** `inputs/harness/cam/harness/broker.py:355`,
`interface/robomme_plus/adapter.py:67` under the same `cam/` root;
`tasks/TASK/state/ledger.json`, `tasks/TASK/checkpoints/R*/freeze.json` and
recorded training outcomes; [parent accounting][usage] and
[per-task checkpoint accounting][checkpoint-usage].

**Check 3 — No test-time optimization: PASS.** Every test episode for a task uses
the same frozen program and source hashes. Saved checkpoints, published solution
checksums and runtime trees match. Each episode starts a new isolated process
with fresh memory, read-only code/runtime and private temporary storage, without
training feedback, expert demos or preceding test observations. No test-driven
policy modification or checkpoint selection was identified; inference makes no
model calls.

**Evidence:** `inputs/harness/cam/harness/broker.py:114`,
`runtime/policy_worker.py:37` and `harness/isolation.py:68` under the same `cam/`
root. Evaluation `TASK/epNNN/result.json` records the program and source hashes;
`TASK/_logs/status.json` records episode times. All 50 results per task match the
selected frozen policy.

**Per-task rollouts**

| Task | Budget | Starts | Failed starts (included) | Seed validity |
|---|---:|---:|---:|---|
| BinFill | 10 | 10 | 0 | Released training identities |
| PickXtimes | 10 | 10 | 1 | Released training identities |
| SwingXtimes | 10 | 10 | 0 | Released training identities |
| StopCube | 10 | 10 | 0 | Released training identities |
| VideoUnmask | 10 | 10 | 0 | Released training identities |
| VideoUnmaskSwap | 10 | 10 | 0 | Released training identities |
| ButtonUnmask | 10 | 10 | 1 | Released training identities |
| ButtonUnmaskSwap | 10 | 10 | 4 | Released training identities |
| PickHighlight | 10 | 10 | 0 | Released training identities |
| VideoRepick | 10 | 10 | 0 | Released training identities |
| VideoPlaceButton | 10 | 6 | 0 | Released training identities |
| VideoPlaceOrder | 10 | 9 | 1 | Released training identities |
| MoveCube | 10 | 10 | 8 | Released training identities |
| InsertPeg | 10 | 10 | 4 | Released training identities |
| PatternLock | 10 | 10 | 0 | Released training identities |
| RouteStick | 10 | 10 | 5 | Released training identities |
| **Total** | **10/task** | **155** | **24** | |

**Notes:** Read-only self-review; no simulator, generated policy or model API
was run for this audit. API cost precision, record format and optional raw media
do not determine the three checks.

</details>

[code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b
[initial-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme/demo_only_25
[protocol]: https://github.com/RoboMME/robomme_benchmark/blob/0fc4c6254edbd5d4db2599b21b538e976ebaab92/src/robomme_plus/README.md#evaluation-protocol
[template]: https://github.com/RoboMME/robomme_benchmark/blob/0fc4c6254edbd5d4db2599b21b538e976ebaab92/doc/robomme_plus/submission/model_example_plus.md
[data]: https://huggingface.co/datasets/Yinpei/robomme_plus_data_h5/tree/63cb9b5b62f5413993845c7d89b82b3bd58dc2fa
[episodes]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/results/episodes.csv
[results]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/results/robomme_plus.json
[usage]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/supplements/20261122/evidence/per_task_usage.csv
[supplement]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/supplements/20261122/README.md
[demos-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/demo_only
[demos-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/demo_only.json
[demos-dev]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/development/demo_only.tar.zst
[demos-dev-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/development/demo_only.manifest.json
[demos-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_only.tar.zst
[demos-eval-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_only.manifest.json
[interaction-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/interaction_only_R10
[interaction-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/interaction_only_R10.json
[interaction-dev]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/development/interaction_only_R10.tar.zst
[interaction-dev-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/development/interaction_only_R10.manifest.json
[interaction-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/interaction_only_R10.tar.zst
[interaction-eval-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/interaction_only_R10.manifest.json
[both-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/demo_interaction_R10
[both-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/demo_interaction_R10.json
[both-dev]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/development/demo_interaction_R10.tar.zst
[both-dev-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/development/demo_interaction_R10.manifest.json
[both-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_interaction_R10.tar.zst
[both-eval-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_interaction_R10.manifest.json
[interaction-r1-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/interaction_only_R1
[interaction-r1-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/interaction_only_R1.json
[interaction-r1-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/interaction_only_R1.tar.zst
[interaction-r1-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/interaction_only_R1.manifest.json
[interaction-r3-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/interaction_only_R3
[interaction-r3-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/interaction_only_R3.json
[interaction-r3-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/interaction_only_R3.tar.zst
[interaction-r3-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/interaction_only_R3.manifest.json
[interaction-r5-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/interaction_only_R5
[interaction-r5-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/interaction_only_R5.json
[interaction-r5-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/interaction_only_R5.tar.zst
[interaction-r5-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/interaction_only_R5.manifest.json
[both-r1-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/demo_interaction_R1
[both-r1-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/demo_interaction_R1.json
[both-r1-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_interaction_R1.tar.zst
[both-r1-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_interaction_R1.manifest.json
[both-r3-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/demo_interaction_R3
[both-r3-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/demo_interaction_R3.json
[both-r3-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_interaction_R3.tar.zst
[both-r3-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_interaction_R3.manifest.json
[both-r5-code]: https://github.com/YinpeiDai/Code-as-Memory/tree/77d53361cef348427897c34d4d2bf000b3ec3e8b/solutions/robomme_plus/v2/demo_interaction_R5
[both-r5-catalog]: https://github.com/YinpeiDai/Code-as-Memory/blob/77d53361cef348427897c34d4d2bf000b3ec3e8b/configs/solutions/robomme_plus/v2/demo_interaction_R5.json
[both-r5-eval]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_interaction_R5.tar.zst
[both-r5-manifest]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/v2/evaluation/demo_interaction_R5.manifest.json
[checkpoint-usage]: https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments/blob/9ea0cd6f4835b79bd0206140f763e210fa7c6d20/supplements/20261122/evidence/checkpoint_usage.csv
[audit-skill]: https://github.com/RoboMME/robomme_benchmark/blob/0fc4c6254edbd5d4db2599b21b538e976ebaab92/doc/skills/audit_robomme_plus.md
