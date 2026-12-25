# RAX and ASPIRE baselines: host provisioning

Status, 2026-12-15: the adapters are built and sanity-checked — RAX on all four
benchmarks, ASPIRE on the three Panda ones — and RAX development runs through
the whole loop: workspace, offline container, episodes, rehearsal, submission.
The first task development (MIKASA `RememberColor3-VLA-v0`, 50 demonstrations
plus 50 attempts) is running. See
[implementation.md](implementation.md) for how each adapter is wired,
[plan.md](plan.md) for the protocol and [results.md](results.md) for the result
tables.

This host is an 8×A100-SXM4-80GB node (96 CPUs, 1.1 TiB RAM, driver 595.71.05),
not the machine the plan was written against. Paths below replace the plan's
`/data/daiyp/CaM_baselines`.

## Layout

| Purpose | Path |
|---|---|
| Demonstration pools (read-only) | `/scratch/hongzefu/cam_baselines/data/demos/<pool>/` |
| Studies, development and evaluation | `/shared/CaM_baselines/studies/<method>/<setting>/` |
| Assigned demonstrations, staged per pool | `/shared/CaM_baselines/demonstrations/<pool>/` |
| Retired infrastructure attempts | `/shared/CaM_baselines/archive/infrastructure/` |
| Rollout review site and its encoded videos | `/shared/CaM_baselines/website/` |
| Method runtimes, host environments, sanity artifacts | `/scratch/CaM_baselines/methods/`, `/scratch/CaM_baselines/sanity/` |
| Host-side model endpoint for RAX | `/scratch/CaM_baselines/tools/shim/` |
| Immutable RAX/ASPIRE runtime snapshot | `/shared/cam_baselines/runtime/agentic-tools/` |
| ASPIRE provider root (venvs, `third_party`) | `/scratch/hongzefu/cam_baselines/providers/aspire/` |
| SAM3 checkpoint | `/scratch/hongzefu/cam_baselines/models/sam3/sam3.pt` |
| Host tooling environment | `/scratch/hongzefu/cam_baselines/tools/hostenv/` |
| Provisioning record (actual pins and hashes) | `/scratch/CaM_baselines/provisioning.json` |

`/scratch` is local RAID SSD; `/shared` is Lustre. The pools, the assembled
method runtimes and their host environments stay on `/scratch`; every study — the
ledger, the staged demonstrations, each task's development directory and the
rollouts — lives on `/shared`, which has the room for them (5.2 TiB free against
about 440 GB of staged demonstrations). `/shared` has no reflink support, so a
staged export is a real copy; it is taken once per pool and shared by both
methods and, for RoboMemArena, by both of its settings.

## What each side owns

Each baseline keeps **its own harness and its own design**. Nothing is ported
from CaM into them — not CaM's six-tool MCP service, not its
`perceive_*`/`act_*` tool contract, not its policy runtime, memory declaration,
checkpoint or revision model, and not its prompts. RAX keeps its per-task
offline container, MCP robot tools and explore → compile → register bundle →
rehearse → submit workflow. ASPIRE keeps its coordinator, task workers,
verifier, shared skill library and robot API. A baseline that borrowed CaM's
design would stop measuring the published method.

CaM contributes only the shared accounting boundary that makes the comparison
fair, and nothing above it:

| CaM owns | Each method owns |
|---|---|
| Episode construction and native scoring (`src/cam/interface/<bench>/`) at CaM's simulator pins | Its entire development harness, agent workflow and prompts |
| The public observation/action contract and step limits | How it perceives, plans and writes code |
| Attempt ledger, identity schedule, development clock, freeze | Its own skill library, bundle or program format |
| Held-out episodes and their execution | Nothing — evaluation outcomes never reach development |

The host-side glue (`cam_baselines`: simulator service, demo export, scheduler)
is accounting and transport. It must not add perception, planning or
policy-selection help to either method.

## Why CuRobo appears twice

Two unrelated installs, neither of them CaM design leaking into a baseline.

1. **RMBench's own motion planner.** `third_party/rmbench/envs/robot/planner.py`
   defines `CuroboPlanner`, `envs/robot/robot.py` selects it per embodiment, and
   RMBench's own `scripts/_install.sh` installs CuRobo v0.7.8. It sits behind the
   native `take_action(action, action_type="ee")` call that is RMBench's action
   interface. CaM already depends on it, and so does every method evaluated on
   RMBench. This is a benchmark dependency, built into
   `envs/rmbench/.venv`.
2. **ASPIRE's cuRobo provider.** Part of ASPIRE's native robot API alongside
   SAM3, Contact-GraspNet and PyRoki; it listens on port 8118, which ASPIRE's
   `configs/environments.json` lists in `required_provider_ports`. Keeping it
   *is* keeping ASPIRE's design. Per plan decision 4 it is used for the Panda
   benchmarks (RoboMME, MIKASA, RoboMemArena) and **not** for RMBench, whose
   dual-arm embodiment uses RMBench's own planner as the action interface, the
   same interface CaM uses. The resulting capability loss on RMBench is reported,
   not patched.

RAX needs neither: its programs run CPU-only in its offline container and reach
the robot through its own MCP tools.

## Demonstration pools

Fetched at the revisions pinned in `configs/<benchmark>/datasets/release.json`
(the plan's Section 4 pins), not at repository HEAD — three of the four pools
have since received commits that leave `manifest.json` unchanged. Every pool
passes `cam validate-data`, which rehashes each H5 against its pinned manifest.

| Pool | Revision | Tasks | Episodes | Size |
|---|---|---:|---:|---:|
| `mikasa-vla-250` | `186b9552` | 5 | 1,039 | 5.6 GB |
| `robomme-25` | `6c0d4404` | 16 | 400 | 62 GB |
| `rmbench-50` | `08991668` | 10 | 496 | 141 GB |
| `robomemarena-50` | `b204d825` | 26 | 1,282 | 260 GB |

Per-task episode counts match the plan, including the recorded shortfalls
(RMBench 49/49/48, RoboMemArena T04 32, MIKASA 237/56/250/250/246).

Each `manifest.json` carries the `download: {repo_id, revision}` block that
`cam prepare` requires as the acquisition source. Pools downloaded with the
`hf` CLI rather than `cam download-demos` do not get this block automatically.

## Environments

All five CaM simulator environments and the shared harness are built and pass
`cam doctor --benchmark <name>`:
`robomme`, `robomme_plus`, `mikasa_robo` (3.11), `rmbench`, `robomemarena` (3.10).
RMBench's CuRobo v0.7.8 is compiled for `sm_80`.

RAX uses the offline agent image `rax-auto-research:dev` (7.47 GB, Python 3.12,
CPU torch, verified to run with `--network none`). It is built through the
RoboMME-Plus flow (host Python plus `RAX_ARTIFACT_ROOT`) rather than RAX's own
Miniforge bootstrap, because the LIBERO backend is being replaced and no LIBERO
simulator environment is installed.

ASPIRE's four providers are provisioned in its own root: `sam3` (local
checkpoint), `contact_graspnet`, `pyroki` and the source-built `curobo`.

## Upstream pins

| Component | Revision |
|---|---|
| `robot-agent-exploration/rax` (`libero-pro/container`) | `d49c8ad6` |
| `NVlabs/ASPIRE` | `fa00f0ef` |
| `RoboMME/robomme_benchmark` integration | `4acae703` |
| ASPIRE `third_party/sam3` | `6fe87d64` |
| ASPIRE `third_party/contact_graspnet_pytorch` | `da3dcfb2` |
| ASPIRE `third_party/curobo` | `a35a708e` |

The runtime snapshot was assembled by `benchmark_io.runtime_source`, which
verifies both pins, refuses a dirty submodule, applies the integration patches
to a copy only, and records 725 file hashes in
`runtime_source_manifest.json`. RAX's core was restored offline from the
checksum-pinned `upstream.bundle`.

## Host adaptations

Infrastructure only; no method, prompt or protocol change.

- Installed `bubblewrap` 0.10.0 (CaM's isolation requires it), `git-lfs` 3.7.1
  and the CUDA 12.8 toolkit. Amazon Linux 2023 has no `ffmpeg` package, so
  `imageio-ffmpeg`'s bundled binary is exposed at `/usr/local/bin/ffmpeg`.
- Added an `a100` ASPIRE hardware profile and registered `sm_80` in ASPIRE's
  `configs/dependency-lock.json` under `gpu_runtime.arches`; upstream ships only
  `sm_89` and `sm_120`. The original lock is kept as `dependency-lock.json.orig`.
- Set `CAP_HARNESS_PYTHON` to a 3.11 interpreter: ASPIRE's bootstrap defaults to
  `python3`, which is 3.9 here and cannot import `cap_harness.environments`.
- Linked `envs/mikasa_robo/assets` and `envs/rmbench/assets` to their pinned
  asset roots on `/scratch`.
- Run a host-side Anthropic-compatible endpoint for RAX
  (`cam_baselines.bedrock_shim`, started by
  `/scratch/CaM_baselines/tools/shim/start.sh`). RAX's relay holds the provider
  credential on the host and speaks the Messages API to a published endpoint;
  Bedrock answers SigV4-signed per-model paths in the AWS event-stream framing
  instead, so the shim is that endpoint. It serves only
  `us.anthropic.claude-opus-5-5` and refuses any other model with Anthropic's own
  error shape, which is how "one model, one effort" is enforced for subagents too.
  The shim environment pins `anthropic[bedrock] 2.21.0`; the host authenticates
  with the `sagemaker` SSO profile in `us-east-1`.
- Added `cam_baselines.pth` to RAX's host environment. The launcher starts the
  host MCP frontend with `PYTHONPATH` rewritten to the project root alone, so the
  path file is what keeps the adapter's host package importable there.

## Verification performed

| Check | Result |
|---|---|
| CaM test suite (`-m "not gpu"`) | 412 passed, 1 skipped |
| RoboMME-Plus integration tests (`benchmark_io`, `aspire`) | 186 passed |
| RAX `local_tests` | 784 passed, 52 failed, 18 skipped — every failure needs the LIBERO-PRO task data that is deliberately not installed |
| Pool integrity (`cam validate-data`) | all four pools validated |
| SAM3 provider | local checkpoint loaded on GPU 7; a real MIKASA RGB-D frame returned five segmentations |
| RAX agent image | runs offline; `git`, `rg`, NumPy, SciPy, h5py, OpenCV, CPU torch present |
| Frozen-solution evaluation (RoboMemArena T01, 3 settings) | 15/15 episodes, 0 execution errors |
| Frozen-solution evaluation (MIKASA, 2 tasks × 4 settings) | 40/40 episodes, 0 execution errors |
| Frozen-solution evaluation (RMBench `press_button`, 2 settings) | 10/10 episodes, 0 execution errors |
| CaM development path (one throwaway MIKASA task) | prepare → MCP service → Bedrock Opus 5.5 → audited tool calls → freeze → evaluation, all green |
| Held-out evaluation of that development run | 50/50 episodes scored, 50 successes, 0 infrastructure errors, 0 API calls |
| RAX adapter: registry, session over its own RPC, one MIKASA and one RoboMemArena episode | reset, observe, `chunk_step`, pixel geometry and native scoring all green |
| RAX `local_tests/unit`, patched vs unpatched core in one environment | 782/37 vs 770/36; the one extra failure is recorded in implementation.md |
| ASPIRE adapter: one episode each on RoboMME, MIKASA and RoboMemArena | forward kinematics of the measured joints agrees with the published calibration to 3e-7 m on the ManiSkill pair and 5e-4 m on robosuite |
| ASPIRE `tests/`, patched runtime vs unpatched core in matched environments | 654 passed / 17 failed on both, identical failure sets |
| Bedrock shim (single, streaming, tool use, keep-alive, allowlist, token counting) | Opus 5.5 answered through it; `claude-haiku-4-5` refused 403; `count_tokens` 404, which Bedrock does not serve |
| RAX benchmark backend driven directly (MIKASA, no agent, no container) | status, reset, observe, `chunk_step`, published frame sequence, native scoring, close — all green |
| RAX `local_tests/unit/test_controller_docker.py` (real containers) | 10 passed, 1 failed: the kernel byte-cap test the session-directory patch makes advisory |
| First RAX task development, end to end | workspace, offline container, episodes, registration and rehearsal all reached; see the archived first attempt for the two harness faults it found |
| Rollout review site (`cam_baselines.website`) | 1,026 held-out episodes encoded, 0 failures, 0 missing videos; range requests answered 206 so a video can be scrubbed |

Sanity artifacts are under `/scratch/CaM_baselines/sanity/`. They are
infrastructure diagnostics and are never reported as results.

## Reviewing rollouts

Neither method records video. Both keep the frames their controller actually
observed — RGB and depth per camera, one manifest per requested sequence, with
the step, state and camera pose of every frame — under each episode's
`native/workspace/runtime/frames/`. `cam_baselines.website` orders those frames
by step, stacks the cameras, encodes one MP4 per episode and writes a static
site beside the studies:

    python -m cam_baselines.website build --workers 32
    python -m cam_baselines.website serve --port 8900

An episode's outcome on the site is the native `result.json` the simulator
wrote, so the site reports scores rather than producing them. Re-running `build`
keeps existing videos and only encodes episodes that finished since the last
run; `--force` re-encodes.

## Known issues

- ASPIRE has no RMBench adapter yet. RMBench is dual-arm ALOHA-AgileX with six
  joints per arm, and ASPIRE's pinned PyRoki service is Panda-only and rejects a
  six-joint seed, so S1 needs the local mink solver upstream already uses for
  its own six-joint YAM station. RAX covers all six settings.
- The held-out evaluation runner is not written yet. RAX's own formal path can
  carry the 50 held-out episodes with `agent_formal off` under the ledger's seal;
  which of that and a separate host runner to use is still open.
- The controller sandbox's output cap is advisory. The snapshot still refuses a
  bundle whose files exceed `artifact_bytes`, but a runaway controller can fill
  its task directory before that check runs.
