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
| S5 | RoboMemArena | 50 demos | 1,067/1,300 (82.1%) | 1,179/1,300 (90.7%) |
| S6 | RoboMemArena | 50 demos + 50 rollouts | 1,235/1,300 (95.0%) | 1,271/1,300 (97.8%) |
| | **All six** | | **4,119/4,896 (84.1%)** | **4,690/4,900 (95.7%)** |

The gap is widest where a method must work from demonstrations alone
(S1 −27.5, S3 −20.8 points) and nearly closes where it may act in the simulator
(S4 −0.8, S6 −2.8). Interaction raises RAX by 41.2 points on MIKASA-Robo and
12.9 on RoboMemArena, against CaM's 21.2 and 7.1 from the same budgets.

### Where the difference sits

RMBench, per task, 50 demonstrations:

| Task | RAX | CaM |
|---|---:|---:|
| `press_button` | 100/100 | 100/100 |
| `put_back_block` | 100/100 | 100/100 |
| `swap_T` | 93/100 | 100/100 |
| `rearrange_blocks` | 92/100 | 100/100 |
| `swap_blocks` | 90/100 | 100/100 |
| `observe_and_pickup` | 85/96 | 98/100 |
| `battery_try` | 74/100 | 100/100 |
| `blocks_ranking_try` | 62/100 | 100/100 |
| `place_block_mat` | 17/100 | 100/100 |
| `cover_blocks` | 7/100 | 100/100 |

`place_block_mat` and `cover_blocks` account for 176 of RAX's 276 RMBench
failures, and almost all of them are timeouts rather than wrong behaviour.
Eight episodes across three tasks ended in a benchmark error rather than a
timeout; those are scored as failures, not excluded.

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

**ASPIRE's affected arms were re-prepared, not patched.** Five host defects
were found while it was scoring, each voiding whole tasks or arms: a program
executor that could not run the one import its own contract allows on Python
3.10, a camera pose labelled with a frame the two-arm adapter does not use, a
program file decoded with the episode's locale rather than as UTF-8, a
calibration read that could not handle a pose reported on the GPU, and an
attempt ledger whose write lock was too impatient for the shared filesystem.
Each is described in [implementation.md](implementation.md). The arms whose
counted attempts or scores were touched were archived with their evidence and
prepared fresh against a repaired runtime; the voided episodes are retained,
unscored, beside the results that replaced them. One of them,
`ShellGameTouch-VLA-v0` in S4, was re-developed rather than re-scored, because
the fault had consumed all fifty of its counted rollouts.

**Episodes terminated on wall clock were re-run where the host was the cause.**
180 episodes across four arms were killed at their per-episode limit while the
machine was oversubscribed, which is a measurement of the host and not of the
method: the killed RoboMME episodes were advancing at 0.10 simulator steps per
second against 4.19 for their peers, the killed RoboMemArena ones at 0.36
against 1.00. Those rows are archived and the identities re-run thinly.
RMBench's 66 are not in that set and stand as results: those episodes executed
*more* steps than the survivors (1,030 against 138) at 1.4× the latency, which
is a program that is slow by construction rather than a host that was busy.

RoboMemArena numbers above are whole-task success. CaM also reports a
cumulative stage-completion rate (94.3% and 98.2% for these two settings); no
equivalent has been computed for RAX, so the two measures should not be mixed.

### One draw is not a capability

S3 was re-developed twice more per method, from blank, under fresh timestamped
preparations with the identical protocol -- same assigned demonstrations, same
zero attempt budget, same clock, same held-out identities, nothing carried over.
Every task was re-rolled for both methods, because re-rolling only the draws
that scored badly would be selection by cherry-pick.

| Task | RAX A | RAX B | RAX C | ASPIRE A | ASPIRE B | ASPIRE C |
|---|---:|---:|---:|---:|---:|---:|
| RememberColor3 | 46/50 | 49/50 | 50/50 | 50/50 | 50/50 | 49/50 |
| RememberColor5 | 0/50 | 50/50 | 50/50 | 50/50 | 50/50 | 5/50 |
| RememberColor9 | 43/50 | 3/50 | 1/50 | 50/50 | 49/50 | 49/50 |
| InterceptMedium | 50/50 | 11/50 | 8/50 | 31/50 | 19/50 | 38/50 |
| ShellGameTouch | 6/50 | 4/50 | 0/50 | 0/50 | 39/50 | 47/50 |
| **Total** | **145** | **117** | **109** | **181** | **207** | **188** |

RAX averages 123.7/250 (49.5%) over the three, range 109-145; ASPIRE averages
192.0/250 (76.8%), range 181-207. Draw A -- the one the table above reports --
is RAX's best of three and ASPIRE's worst, so the published S3 gap understates
the difference rather than inventing it.

Only two of the five tasks are settled. `RememberColor3` is solved by both in
every draw, and `ShellGameTouch-VLA-v0` is reached by neither from
demonstrations alone, though both solve it outright once they may interact (S4).
The other three swing between 1/50 and 50/50 across draws of the *same* method:
RAX's `RememberColor5` 0/50 is a bad draw of a task it otherwise solves
perfectly, and its `RememberColor9` 43/50 and `InterceptMedium` 50/50 are lucky
draws of tasks it otherwise fails. A per-task reading of a single MIKASA draw is
therefore not evidence about the task, and the seed table should be cited
instead.

## Provenance

Audited over the 176 task-settings these tables are taken from — 88 per method,
each the newest preparation that scored its task. Every one carries a seal and
exactly one program digest matching it; no duplicate held-out identity, no
episode outside the held-out set, no counted attempt over budget, and full
held-out coverage everywhere but `observe_and_pickup`, whose four unstable
seeds are the documented exclusion. 30 further task-settings are superseded
preparations, retained as evidence and not read as results. Unscorable host
attempts are archived with per-row reasons under `archive/infrastructure/` in
the data root.

ASPIRE's runtime is pinned per task in its `submission.json` and differs between
arms, because the repairs above landed while other arms were developing:
RMBench on `runtime_20261223T060951Z`, both RoboMemArena arms on
`runtime_20261223T011831Z` (every one of their 52 tasks, so all of them carry
the Python 3.10 executor fix their environment needs), RoboMME split 14/2 and
MIKASA-Robo on the two earlier trees, whose differences do not reach a
single-arm benchmark on Python 3.11 — except S4's `ShellGameTouch-VLA-v0`,
re-developed under `mikasa_demo_interaction_50.20261226T221205Z` against a
record verified identical to the original in assigned demonstrations, attempt
budget, clock and held-out identities. Each tree is assembled from the pinned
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

Developed 2026-12-23, scored 2026-12-23 to 2026-12-27.

| Setting | Benchmark | Training budget | ASPIRE | RAX | CaM |
|---|---|---|---:|---:|---:|
| S1 | RMBench | 50 demos | 771/996 (77.4%) | 720/996 (72.3%) | 998/1,000 (99.8%) |
| S2 | RoboMME | 25 demos | 733/800 (91.6%) | 704/800 (88.0%) | 795/800 (99.4%) |
| S3 | MIKASA-Robo | 250 demos | 181/250 (72.4%) | 145/250 (58.0%) | 197/250 (78.8%) |
| S4 | MIKASA-Robo | 50 demos + 50 rollouts | 249/250 (99.6%) | 248/250 (99.2%) | 250/250 (100%) |
| S5 | RoboMemArena | 50 demos | 537/1,300 (41.3%) | 1,067/1,300 (82.1%) | 1,179/1,300 (90.7%) |
| S6 | RoboMemArena | 50 demos + 50 rollouts | 1,237/1,300 (95.2%) | 1,235/1,300 (95.0%) | 1,271/1,300 (97.8%) |
| | **All six** | | **3,708/4,896 (75.7%)** | **4,119/4,896 (84.1%)** | **4,690/4,900 (95.7%)** |

ASPIRE leads RAX on the three demonstration-only settings where a program can
be written analytically from what the demonstrations show (S1 +5.1, S2 +3.6,
S3 +14.4 points) and loses badly where the benchmark rewards driving a policy
it never got to test: S5, 11 of 26 tasks at 0/50.

Interaction is worth far more to ASPIRE than to either comparison: +53.9 points
on RoboMemArena and +27.2 on MIKASA-Robo, against RAX's +12.9 and +41.2 and
CaM's +7.1 and +21.2 from the same budgets. A Code-as-Policy program is a
perception-and-geometry pipeline whose thresholds are guesses until something
runs it, and both interaction arms land within 3 points of CaM (95.2% and
99.6%). The two methods arrive there from opposite directions: ASPIRE's
demonstration-only programs are precise where the geometry is readable and
blind where it is not, while RAX's drive adequately almost everywhere and
rarely perfectly.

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
cost RAX 176 of its 276 failures, and gives away `press_button` entirely — but
not by driving badly. That program localizes all three buttons and does press
them; it is simply profligate, issuing a median 1,022 planned steps where its
siblings need 21 to 705. At the 5 to 7 seconds a planned step costs on this
benchmark, that is a median episode wall of 7,219 s against a 7,200 s limit, so
all 100 episodes are cut off mid-sequence, 61 of them with the adapter refusing
further control. The binding constraint on RMBench is therefore wall clock at
roughly a thousand planned steps, well inside the 1,500-step budget the tasks
advertise, and nothing in a demonstration tells a method where that line is.

MIKASA-Robo, per task:

| Task | ASPIRE, 250 demos | ASPIRE, 50 + 50 | RAX, 250 demos | CaM, 250 demos |
|---|---:|---:|---:|---:|
| `RememberColor3-VLA-v0` | 50/50 | 49/50 | 46/50 | 50/50 |
| `RememberColor5-VLA-v0` | 50/50 | 50/50 | 0/50 | 49/50 |
| `RememberColor9-VLA-v0` | 50/50 | 50/50 | 43/50 | 18/50 |
| `InterceptMedium-VLA-v0` | 31/50 | 50/50 | 50/50 | 30/50 |
| `ShellGameTouch-VLA-v0` | 0/50 | 50/50 | 6/50 | 50/50 |

ASPIRE reads the colour-memory tasks perfectly from demonstrations alone —
150/150 where CaM scores 117/150 — and is the whole of its MIKASA-Robo
shortfall on `ShellGameTouch`, the one task where the answer is hidden under a
cup and only motion reveals it. Twenty-three rollouts settle it: the
re-developed program scores 50/50 held-out, having succeeded on 20 of those 23
attempts. The demonstration-only program is not close, and not for want of
driving — it executes 24 to 30 steps of a 30-step budget in every episode and
touches the wrong cup.

RoboMemArena, the settings that diverge most, per task:

| Group | Tasks | ASPIRE, 50 demos | ASPIRE, 50 + 50 |
|---|---|---:|---:|
| Solved from demonstrations | T03, T07, T10, T15 | 200/200 | 195/200 |
| Partly solved | T02, T06, T08, T09, T13, T18, T25, T26 | 319/400 | 376/400 |
| Zero from demonstrations | T01, T05, T11, T12, T14, T16, T20–T24 | 0/550 | 544/550 |
| Near zero | T04, T17, T19 | 18/150 | 122/150 |

Eleven of 26 tasks score 0/50 from demonstrations and 544/550 with rollouts.
Every demonstration-only failure in this benchmark is a timeout, and the cause
is visible in the programs' own returned reports: `T01` picks a
0.124-confidence basket detection over two at 0.738 and then reports
`could not localize tomato sauce`. The thresholds are plausible and untested.
Twenty-two of those episodes stop without commanding the robot at all, every
one of them on the program's own localization guard rather than on anything the
host did.
