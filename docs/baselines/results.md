# Baseline results

Held-out results for the coding-agent baselines on the four Robot Memory
benchmarks, beside Code-as-Memory's published scores for the same settings.
Tables report **successful/scored** episodes. Evaluation makes no model calls.

Both methods develop with Claude Opus 5.5 at high effort, read the same assigned
demonstrations through the same `src/cam/interface/<benchmark>/` adapters, and
are scored by the same ledger, which seals each task at its submitted program's
digest before any held-out episode runs.

## RAX

[`robot-agent-exploration`](https://github.com/RAX-robotics/robot-agent-exploration)
at `d49c8ad`, developed through its own offline container harness.

| Setting | Benchmark | Training budget | RAX | CaM |
|---|---|---|---:|---:|
| S1 | RMBench | 50 demos | 720/996 (72.3%) | 998/1,000 (99.8%) |
| S2 | RoboMME | 25 demos | 704/800 (88.0%) | 795/800 (99.4%) |
| S3 | MIKASA-Robo | 250 demos | 145/250 (58.0%) | 197/250 (78.8%) |
| S4 | MIKASA-Robo | 50 demos + 50 rollouts | 248/250 (99.2%) | 250/250 (100%) |
| S5 | RoboMemArena | 50 demos | 1,040/1,300 (80.0%) | 1,179/1,300 (90.7%) |
| S6 | RoboMemArena | 50 demos + 50 rollouts | 1,232/1,300 (94.8%) | 1,271/1,300 (97.8%) |
| | **All six** | | **4,089/4,896 (83.5%)** | **4,690/4,900 (95.7%)** |

The gap is widest where a method must work from demonstrations alone
(S1 −27.5, S3 −20.8 points) and nearly closes where it may act in the simulator
(S4 −0.8, S6 −3.0). Interaction raises RAX by 41.2 points on MIKASA-Robo and
14.8 on RoboMemArena, against CaM's 21.2 and 7.1 from the same budgets.

### Where the difference sits

RMBench, per task, 50 demonstrations:

| Task | RAX | CaM |
|---|---:|---:|
| `press_button` | 100/100 | 100/100 |
| `put_back_block` | 100/100 | 100/100 |
| `blocks_ranking_try` | 60/100 | 100/100 |
| `swap_T` | 93/99 | 100/100 |
| `rearrange_blocks` | 92/100 | 100/100 |
| `swap_blocks` | 90/100 | 100/100 |
| `observe_and_pickup` | 85/96 | 98/100 |
| `battery_try` | 74/96 | 100/100 |
| `place_block_mat` | 17/100 | 100/100 |
| `cover_blocks` | 7/100 | 100/100 |

`place_block_mat` and `cover_blocks` account for 176 of RAX's 276 RMBench
failures, and almost all of them are timeouts rather than wrong behaviour.

MIKASA-Robo, per task, 250 demonstrations:

| Task | RAX | CaM |
|---|---:|---:|
| `InterceptMedium-VLA-v0` | 50/50 | 30/50 |
| `RememberColor3-VLA-v0` | 46/50 | 50/50 |
| `RememberColor9-VLA-v0` | 43/50 | 18/50 |
| `ShellGameTouch-VLA-v0` | 6/50 | 50/50 |
| `RememberColor5-VLA-v0` | 0/50 | 49/50 |

The per-task picture is not a uniform ordering: RAX is ahead on
`InterceptMedium` and `RememberColor9` and loses the setting on
`RememberColor5` and `ShellGameTouch`.

## Reading these together

Three things qualify the comparison, and none of them are small.

**Different vintages of evidence.** CaM's column is its published scores from
their pinned runs; both baseline columns were collected on the current
interface. A current-interface rerun of CaM is separate evidence and has not
been made, so the columns are not the same experiment run twice.

**Different denominators on RMBench.** Both baselines are scored over 996
episodes: `observe_and_pickup` loses four seeds that RMBench's own setup
refuses to build (`UnStableError`), which upstream skips rather than counts.
RAX and ASPIRE independently lost the same four — identities 56, 63, 77 and 80 —
which is as direct a confirmation as this gives that the seeds, not the methods,
are at fault. CaM's published column reports 1,000.

**RAX's S6 developed under a host fault.** 89 of its 449 counted interaction
attempts ended in an infrastructure error before the policy acted, so RAX spent
a fifth of its interaction budget on resets that never happened. The direction
of that error is known: it can only have understated S6.

**ASPIRE's affected arms were re-prepared, not patched.** Three host defects
were found while it was scoring, each voiding whole tasks or arms: a program
executor that could not run the one import its own contract allows on Python
3.10, a camera pose labelled with a frame the two-arm adapter does not use, and
a program file decoded with the episode's locale rather than as UTF-8. Each is
described in [implementation.md](implementation.md). The arms whose counted
attempts or scores were touched were archived with their evidence and prepared
fresh against a repaired runtime; the voided episodes are retained, unscored,
beside the results that replaced them.

RoboMemArena numbers above are whole-task success. CaM also reports a
cumulative stage-completion rate (94.3% and 98.2% for these two settings); no
equivalent has been computed for RAX, so the two measures should not be mixed.

## Provenance

One seal and one program digest per task, each matching its seal, across all
104 RAX and 88 ASPIRE task-settings; no duplicate held-out identity, and no
held-out episode on an unsealed or mismatched program. Every ASPIRE arm covers
its full held-out set. Unscorable host attempts are archived with per-row
reasons under `archive/infrastructure/` in the data root.

ASPIRE's runtime is pinned per task in its `submission.json` and differs between
arms, because the repairs above landed while other arms were developing:
RMBench on `runtime_20261223T060951Z`, both RoboMemArena arms on
`runtime_20261223T011831Z` (every one of their 52 tasks, so all of them carry
the Python 3.10 executor fix their environment needs), RoboMME split 14/2 and
MIKASA-Robo on the two earlier trees, whose differences do not reach a
single-arm benchmark on Python 3.11. Each tree is assembled from the pinned
upstream revision plus a declared patch and hashed file by file, and each
re-verified with no file changed.

An earlier RoboMME port of the observation description scored 339/800 (42.4%)
before the fidelity fault described in [implementation.md](implementation.md)
was corrected; it is retained beside the corrected study rather than replaced.

## ASPIRE

[NVlabs/ASPIRE](https://github.com/NVlabs/ASPIRE) at `fa00f0e` ships no agent
loop for a simulated benchmark, so the host builds the task directory its
Code-as-Policy campaigns assume and starts the coding agent on it; RMBench's
two-arm station and its six-joint arms needed an adapter and a kinematics
provider of their own. Both are described in
[implementation.md](implementation.md), with the checks they were verified by.

Developed 2026-12-23, scored 2026-12-23 to 2026-12-25.

| Setting | Benchmark | Training budget | ASPIRE | RAX | CaM |
|---|---|---|---:|---:|---:|
| S1 | RMBench | 50 demos | 771/996 (77.4%) | 720/996 (72.3%) | 998/1,000 (99.8%) |
| S2 | RoboMME | 25 demos | 733/800 (91.6%) | 704/800 (88.0%) | 795/800 (99.4%) |
| S3 | MIKASA-Robo | 250 demos | 181/250 (72.4%) | 145/250 (58.0%) | 197/250 (78.8%) |
| S4 | MIKASA-Robo | 50 demos + 50 rollouts | 199/250 (79.6%) | 248/250 (99.2%) | 250/250 (100%) |
| S5 | RoboMemArena | 50 demos | 537/1,300 (41.3%) | 1,040/1,300 (80.0%) | 1,179/1,300 (90.7%) |
| S6 | RoboMemArena | 50 demos + 50 rollouts | 1,234/1,300 (94.9%) | 1,232/1,300 (94.8%) | 1,271/1,300 (97.8%) |
| | **All six** | | **3,655/4,896 (74.7%)** | **4,089/4,896 (83.5%)** | **4,690/4,900 (95.7%)** |

ASPIRE leads RAX on the three demonstration-only settings where a program can
be written analytically from what the demonstrations show (S1 +5.1, S2 +3.6,
S3 +14.4 points) and loses badly where the benchmark rewards driving a policy
it never got to test: S5, 11 of 26 tasks at 0/50.

Interaction is worth far more to ASPIRE than to either comparison: +53.6 points
on RoboMemArena, against RAX's +14.8 and CaM's +7.1 from the same 50 rollouts.
A Code-as-Policy program is a perception-and-geometry pipeline whose thresholds
are guesses until something runs it; given attempts, ASPIRE converges on
RoboMemArena (94.9%, within 2.9 points of CaM) while adding only 7.2 points on
MIKASA-Robo, where its remaining failure is categorical rather than numeric.

### Where the difference sits

RMBench, per task, 50 demonstrations:

| Task | ASPIRE | RAX | CaM |
|---|---:|---:|---:|
| `battery_try` | 100/100 | 74/96 | 100/100 |
| `cover_blocks` | 100/100 | 7/100 | 100/100 |
| `place_block_mat` | 100/100 | 17/100 | 100/100 |
| `put_back_block` | 100/100 | 100/100 | 100/100 |
| `rearrange_blocks` | 100/100 | 92/100 | 100/100 |
| `observe_and_pickup` | 92/96 | 85/96 | 98/100 |
| `blocks_ranking_try` | 85/100 | 60/100 | 100/100 |
| `swap_T` | 53/100 | 93/99 | 100/100 |
| `swap_blocks` | 41/100 | 90/100 | 100/100 |
| `press_button` | 0/100 | 100/100 | 100/100 |

The two methods fail on disjoint tasks. ASPIRE solves outright the two that
cost RAX 176 of its 276 failures, and gives away `press_button` entirely: its
program localizes the buttons, drives the arms for 83 to 299 steps of a
1,000-step budget, and returns without pressing them. Nothing stops a
demonstration-only program from being wrong in a way one rollout would have
exposed, and RMBench assigns no rollouts.

MIKASA-Robo, per task:

| Task | ASPIRE, 250 demos | ASPIRE, 50 + 50 | RAX, 250 demos | CaM, 250 demos |
|---|---:|---:|---:|---:|
| `RememberColor3-VLA-v0` | 50/50 | 49/50 | 46/50 | 50/50 |
| `RememberColor5-VLA-v0` | 50/50 | 50/50 | 0/50 | 49/50 |
| `RememberColor9-VLA-v0` | 50/50 | 50/50 | 43/50 | 18/50 |
| `InterceptMedium-VLA-v0` | 31/50 | 50/50 | 50/50 | 30/50 |
| `ShellGameTouch-VLA-v0` | 0/50 | 0/50 | 6/50 | 50/50 |

ASPIRE reads the colour-memory tasks perfectly from demonstrations alone —
150/150 where CaM scores 117/150 — and never solves `ShellGameTouch` in either
setting, including with 50 rollouts to debug against. That one task is the whole
of its MIKASA-Robo shortfall; without it the two settings read 181/200 and
199/200.

RoboMemArena, the settings that diverge most, per task:

| Group | Tasks | ASPIRE, 50 demos | ASPIRE, 50 + 50 |
|---|---|---:|---:|
| Solved from demonstrations | T03, T07, T10, T15 | 200/200 | 195/200 |
| Partly solved | T02, T06, T08, T09, T13, T18, T25, T26 | 319/400 | 374/400 |
| Zero from demonstrations | T01, T05, T11, T12, T14, T16, T20–T24 | 0/550 | 543/550 |
| Near zero | T04, T17, T19 | 18/150 | 122/150 |

Eleven of 26 tasks score 0/50 from demonstrations and 543/550 with rollouts.
Every demonstration-only failure in this benchmark is a timeout, and the cause
is visible in the programs' own returned reports: `T01` picks a
0.124-confidence basket detection over two at 0.738 and then reports
`could not localize tomato sauce`. The thresholds are plausible and untested.
