# Results and provenance

Results are reported separately for each benchmark, setting and evaluation scope.
Tables report **successful/total** held-out episodes; every listed evaluation is complete. Per-task
tables, solution links and evidence limitations are on each benchmark's result page.
Original records are preserved; benchmark pages identify any newer evaluations used here.
API costs are recorded **Opus 5.5 development estimates in USD**, summed across
all tasks in each setting. They exclude compute and data preparation; evaluation
makes zero API calls. **—** means complete development-cost records are unavailable.

## RoboMME

The original release provides [**100 training demos/task**](https://github.com/RoboMME/robomme_benchmark).
CaM uses only **25/task** with zero interaction.

| Setting | Successful/total | Success rate | API cost (Opus 5.5) |
|---|---:|---:|---:|
| 25 demos only | 795/800 | 99.38% | $29.44 |

On the separate `ood_test` probe, the unchanged CaM solutions achieve
**305/320 (95.3%)**, compared with **106/320 (33.1%)** for SimpleMemVLA,
**96/320 (30.0%)** for PonderPounce and **26/320 (8.1%)** for FrameSamp+Modul.
See the [per-task OOD comparison](results/robomme.md#ood-test-results).

[All 16 tasks and provenance](results/robomme.md).

## RoboMME-Plus

CaM uses **3 demonstrations/task, or 5 for MoveCube** (50 total): the original
archived recordings in **v1**, and the current official training recordings in
**v2**. Interaction-only receives no demonstrations; interactive settings allow
up to 10 training attempts/task. Each setting adapts regular RoboMME programs,
except MoveCube, which starts blank. The shared zero-shot reference is
**67/800 (8.4%)**.

| Training data | Setting | Successful/total | Success rate | API cost (Opus 5.5) |
|---|---|---:|---:|---:|
| v1 | Demo-only | 407/800 | 50.9% | $83.76 |
| v1 | Interaction-only, R10 | 414/800 | 51.8% | $91.82 |
| v1 | Demo + interaction, R10 | 443/800 | 55.4% | $103.32 |
| v2 | Demo-only | 379/800 | 47.4% | $84.98 |
| v2 | Interaction-only, R10 | 439/800 | 54.9% | $91.26 |
| v2 | Demo + interaction, R10 | 486/800 | 60.8% | $108.93 |

All nine settings per version have complete 800-episode evaluations.
[All tasks, R1/R3/R5/R10 results and provenance](results/robomme_plus.md).

## MIKASA-Robo

Our primary comparison uses the five-task selection from prior VLA publications;
we also retain full 90-task results for broad coverage.
The subset follows [SimpleMemVLA, Table 3](https://arxiv.org/pdf/2609.05533v2)
and is named `mikasa_robo_vla_suite` in code. It uses the same simulator and public
interface; the separate namespace keeps its policies and scores distinct.

The original VLA release provides [**250 training demos/task**](https://mikasarobo.github.io/datasets.html).
CaM uses **25, 50 or 250/task**, with interaction budgets shown below.

| Scope | Setting | Successful/total | Success rate | API cost (Opus 5.5) |
|---|---|---:|---:|---:|
| Five publication tasks | 25 demos only | 153/250 | 61.2% | $22.26 |
| Five publication tasks | 50 demos only | 175/250 | 70.0% | $20.96 |
| Five publication tasks | 250 demos only | 197/250 | 78.8% | $20.01 |
| Five publication tasks | 50 demos + 50 interactions | 250/250 | 100% | $33.81 |
| Full 90 tasks | 50 demos + 50 interactions | 4,469/4,500 | 99.31% | — |

[Both scopes, per-task results, code and provenance](results/mikasa_robo.md).

## RMBench

The original simulation protocol uses [**50 training demos/task**](https://arxiv.org/html/2603.01229v1#S5.SS1).
CaM uses **25 or 50/task** with zero interaction; the larger assignment has
48–50 successful demos per task.

| Setting | Successful/total | Success rate | API cost (Opus 5.5) |
|---|---:|---:|---:|
| 25 demos only | 927/1,000 | 92.70% | $20.59 |
| 50 demos only | 998/1,000 | 99.80% | $22.72 |

[All ten tasks, exact demo counts and interface provenance](results/rmbench.md).

## RoboMemArena

The original dataset provides [**100 full-task training demos/task**](https://arxiv.org/html/2605.10921v1#S3.SS3).
CaM uses **25 or 50/task**; T04 has 32 in the larger assignment. Interaction
uses one attempt per assigned demo (50/task, or 32 for T04).

| Setting | Successful/total | Whole-task success (TSR) | Cumulative success (CSR) | API cost (Opus 5.5) |
|---|---:|---:|---:|---:|
| 25 demos only | 1,070/1,300 | 82.31% | 91.69% | $72.25 |
| 50 demos only | 1,179/1,300 | 90.69% | 94.34% | $77.85 |
| 50 demos + 50 interactions | 1,271/1,300 | 97.77% | 98.15% | $278.57 |

CSR averages the native completed-stage percentage across episodes, giving
partial credit for progress within a task.

[All 26 tasks, budgets and prompt differences](results/robomemarena.md).

## Figures and comparison scope

The [comparison figure](figures/benchmark_comparison.webp) uses all 16 RoboMME tasks,
nine RMBench tasks (excluding `place_block_mat`), the five-task MIKASA VLA suite,
and all 26 RoboMemArena tasks. Sources are the
[RoboMME leaderboard](https://robomme.github.io/leaderboard.html),
[SimpleMemVLA, Figure 3 and Tables 1/3](https://arxiv.org/pdf/2609.05533v2), and the
[RoboMemArena leaderboard](https://robomemarena.github.io/leaderboard.html).
Training budgets, sensing, simulator versions and evaluation protocols differ.
RoboMemArena baseline entries are literature-reported/unverified by its maintainers.

The figure separates demo-only learning (25 demos for RoboMME, 250 for
MIKASA and 50 for RMBench/RoboMemArena) from demos + interaction on MIKASA
and RoboMemArena. Each setting shows its own success and development API cost.
MIKASA's interaction arm uses 50 demos + 50 attempts.
See [exact budgets, costs and sources](figures/README.md). Evaluation makes zero
API calls; development costs exclude compute and data preparation.

The [RoboMME computation study](figures/robomme_efficiency.png) measures **1.413 ms
mean policy computation per control step**, including action helpers and excluding
simulation, IPC, H5 decoding and startup. See [measurements and figure reproduction](figures/README.md).

## Evidence and reproduction

[Published code](../solutions/README.md) and [immutable catalogs](../configs/solutions/)
retain policy bytes, schemas, checksums and source provenance. Download
[development logs](getting_started.md#development-logs) and
[demonstrations](getting_started.md#download-demonstrations) separately.

Each benchmark's result page records exact demo counts and material prompt or
interface differences. Published scores use their pinned runs; current-interface
reruns are separate evidence. Historical prompts and available logs remain intact,
and current compatibility checks do not establish missing historical provenance.
