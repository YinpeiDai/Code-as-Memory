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
| S1 | RMBench | 50 demos | 723/996 (72.6%) | 998/1,000 (99.8%) |
| S2 | RoboMME | 25 demos | 782/800 (97.8%) | 795/800 (99.4%) |
| S3 | MIKASA-Robo | 250 demos | 146/250 (58.4%) | 197/250 (78.8%) |
| S4 | MIKASA-Robo | 50 demos + 50 rollouts | 248/250 (99.2%) | 250/250 (100%) |
| S5 | RoboMemArena | 50 demos | 1,135/1,300 (87.3%) | 1,179/1,300 (90.7%) |
| S6 | RoboMemArena | 50 demos + 50 rollouts | 1,244/1,300 (95.7%) | 1,271/1,300 (97.8%) |
| | **All six** | | **4,278/4,896 (87.4%)** | **4,690/4,900 (95.7%)** |

The gap is widest where a method must work from demonstrations alone
(S1 −27.2, S3 −20.4 points) and nearly closes where it may act in the simulator
(S4 −0.8, S6 −2.1). Interaction raises RAX by 40.8 points on MIKASA-Robo and
8.4 on RoboMemArena, against CaM's 21.2 and 7.1 from the same budgets.

These are the scores after the boundary-observation repair described in
[implementation.md](implementation.md). Before it, RAX's RoboMME arm read
704/800 (88.0%) and its RoboMemArena demo-only arm 1,067/1,300 (82.1%), with 90
and 106 episodes in which the supervisor's own first read aborted the episode
before the controller loaded. Those episodes are archived unscored and their
identities re-run.

### Where the difference sits

RMBench, per task, 50 demonstrations:

| Task | RAX | CaM |
|---|---:|---:|
| `press_button` | 100/100 | 100/100 |
| `put_back_block` | 100/100 | 100/100 |
| `swap_T` | 93/100 | 100/100 |
| `rearrange_blocks` | 92/100 | 100/100 |
| `swap_blocks` | 90/100 | 100/100 |
| `observe_and_pickup` | 86/96 | 98/100 |
| `battery_try` | 75/100 | 100/100 |
| `blocks_ranking_try` | 62/100 | 100/100 |
| `place_block_mat` | 18/100 | 100/100 |
| `cover_blocks` | 7/100 | 100/100 |

`place_block_mat` and `cover_blocks` account for 175 of RAX's 273 RMBench
failures, and almost all of them are timeouts rather than wrong behaviour.
Eight episodes across three tasks ended in a benchmark error rather than a
timeout; those are scored as failures, not excluded.

MIKASA-Robo, per task, 250 demonstrations:

| Task | RAX | CaM |
|---|---:|---:|
| `InterceptMedium-VLA-v0` | 50/50 | 30/50 |
| `RememberColor3-VLA-v0` | 47/50 | 50/50 |
| `RememberColor9-VLA-v0` | 43/50 | 18/50 |
| `ShellGameTouch-VLA-v0` | 6/50 | 50/50 |
| `RememberColor5-VLA-v0` | 0/50 | 49/50 |

The per-task picture is not a uniform ordering: RAX is ahead on
`InterceptMedium` and `RememberColor9` and loses the setting on
`RememberColor5` and `ShellGameTouch`.

## Transfer: the RoboMME programs on harder splits

The RoboMME programs each method froze for S2, re-run unchanged on splits they
never developed against. No model call, no demonstration, no attempt: the same
bytes at the same digest, on another split.

| Setting | Split | Episodes | ASPIRE | RAX |
|---|---|---|---:|---:|
| T1 | RoboMME `ood_test` | 20/task | 224/318 (70.4%) | 125/318 (39.3%) |
| T2 | RoboMME-Plus `test` | 50/task | 46/795 (5.8%) | 36/795 (4.5%) |

Both splits are complete: T1 published 320 episodes (20 for each of 16 tasks) and
all 320 were launched for each method; T2 published 800 and all 800 were
launched.

T1 is scored over 318 rather than 320 because both methods independently failed
to *build* identities 2 and 18 of `VideoPlaceOrder`. The cause is now known. The
scene sampler gives up on those two OOD layouts --
`spawn_random_target: Region crowded or constraints too tight, no feasible
position found` -- and the benchmark's own handling of that is broken:
`robomme_env/VideoPlaceOrder.py` imports the `SceneGenerationError` class at line
28 and then rebinds the same name to its submodule at line 29's
`from .utils import *`, so the retryable scene error is re-raised as
`TypeError: catching classes that do not inherit from BaseException`. No commit on
any upstream branch touches that file or `robomme_env/utils/` (checked
2027-01-02), so the shadowing stands. Both attempts were archived and retried
once on 2027-01-02: ASPIRE reproduced the identical `TypeError` at 0 steps, and
RAX could not re-open its frozen collection at all, because that task's source
bundle lost its array files to the host's retention sweep. The two identities
therefore leave the denominator, as RMBench's four `UnStableError` seeds do, and
are recorded in each study's `excluded_identities.json`. Counted as failures
instead, T1 reads 224/320 (70.0%) and 125/320 (39.1%) -- the exclusion is worth
0.4 and 0.2 points, and changes nothing else.

Neither refusal is something a restarted simulator recovers. Both were replayed
outside the harness on 2027-01-02. `VideoPlaceOrder` identity 2 refused
identically on three consecutive fresh processes and again on two more under
`sim_backend="physx_cuda"`: the failing step is geometric rejection sampling
(`spawn_random_target`, 256 trials against a `torch.Generator` seeded from the
episode seed) that runs *before* any physics, so the layout is simply
infeasible and the backend is irrelevant. MoveCube identity 7 reproduced its
exact missing-requirement set outside the harness too, and cannot be moved to
GPU physics at all -- on `physx_cuda` the task crashes in `_park_phase` with
`Index put requires the source and destination dtypes match` from
`set_linear_velocity([0, 0, 0])`, an integer triple that only works on the CPU
path. PhysX here runs single-threaded (`cpu_workers=0`), so the divergence is
not thread scheduling: identical code and seeds land differently on this host
than on the one that recorded the demonstrations, which for a chaotic contact
sequence is a floating-point difference no retry can undo.

The two methods degrade differently. RAX goes 0/20 on seven of the sixteen tasks
(`ButtonUnmask`, `ButtonUnmaskSwap`, `PatternLock`, `PickHighlight`,
`RouteStick`, `VideoUnmask`, `VideoPlaceOrder`) while holding 20/20 on `BinFill`
and `SwingXtimes`; ASPIRE's losses are spread across tasks rather than
concentrated. A program that scores 97.8% in distribution losing three fifths of
its episodes out of it is the finding, not the ranking between the two.

## Adaptation: developing onward on RoboMME-Plus

Zero-shot transfer asks what a frozen program does on a harder benchmark.
Adaptation asks what the same method does when it may work on it, starting from
that program rather than from nothing -- which is the comparison CaM's own
RoboMME-Plus arms make. Three settings under the benchmark's published
protocol: three assigned training identities per task (five for MoveCube), at
most ten counted attempts cycling them, MoveCube from a blank policy.

| Setting | Demonstrations | Attempts | ASPIRE | RAX |
|---|---|---|---:|---:|
| A1 `robomme_plus_demo_only` | 3 (5 for MoveCube) | 0 | 149/795 (18.7%) | 215/795 (27.0%) |
| A2 `robomme_plus_interaction_10` | none | 10 | 353/795 (44.4%) | 349/794 (44.0%) |
| A3 `robomme_plus_demo_interaction_10` | 3 (5 for MoveCube) | 10 | 402/786 (51.1%) | 430/791 (54.4%) |

Ten counted attempts roughly double what three demonstrations alone bought, and
both methods land in the same place: 44% on interaction alone, 51-54% with
demonstrations beside it. Demonstrations and attempts are not interchangeable --
A1 against A2 says attempts are worth more here than demonstrations, and A3
against A2 says they still add on top. The denominators under 795 are episodes
a driver has not closed yet, counted honestly rather than assumed.

A1 is the same programs as T2, three demonstrations and a development loop
later, and it is worth reading against that row rather than against each other:
RAX goes 36/795 to 215/795 and ASPIRE 46/794 to 149/795. Both still lose most
episodes, so adaptation does not make either method competent on this benchmark;
it does mean the T2 rows measure the transfer, not a ceiling.

| Task | ASPIRE T2 | ASPIRE A1 | RAX T2 | RAX A1 |
|---|---:|---:|---:|---:|
| BinFill | 10 | 28 | 10 | 17 |
| ButtonUnmask | 0 | 0 | 0 | 0 |
| ButtonUnmaskSwap | 0 | 0 | 0 | 0 |
| InsertPeg | 0 | 0 | 0 | 14 |
| MoveCube | 0/45 | 4/45 | 0/45 | 3/45 |
| PatternLock | 10 | 11 | 0 | 10 |
| PickHighlight | 0 | 10 | 0 | 23 |
| PickXtimes | 7 | 0 | 7 | 28 |
| RouteStick | 10 | 10 | 0 | 0 |
| StopCube | 1 | 43 | 4 | 25 |
| SwingXtimes | 1 | 1 | 10 | 26 |
| VideoPlaceButton | 5 | 15 | 4 | 7 |
| VideoPlaceOrder | 0 | 0 | 0 | 23 |
| VideoRepick | 2 | 6 | 1 | 9 |
| VideoUnmask | 0 | 21 | 0 | 30 |
| VideoUnmaskSwap | 0 | 0 | 0 | 0 |

Out of 50 per task except MoveCube, whose five refused identities are excluded
in every RoboMME-Plus arm. The refusal comes from the benchmark's own code, not
from the method or the host: on identities 7, 21, 22, 27 and 42 its scripted
reference solution fails (`tasks/imitation/move_cube.py::_solve_reference_once`
raising "MoveCube recorded demonstration failed"), so the episode is never
built. Re-tested on 2026-12-31 on the current harness with ASPIRE, whose policy
files are intact: all five refused again at 0 steps in all three of its Plus
arms. Each arm records the exclusion in its own `excluded_identities.json`,
which is also what stops a fill driver from relaunching the task forever.

What the replay does is open-loop: `_solve_reference_once` steps the packaged
15-D controls straight through live physics with no state restoration, then
applies the strict criteria. For these five the criteria come back with the whole
pan-carry group unmet *and* `on_table` false, while `robot_not_static` and
`cube_not_released` hold and nothing latches a violation -- i.e. the cube ends up
off the table rather than carried, so the replay diverges at first contact. Four
of the five are the `scoop` variant and one is `poke`, the two contact-carry
methods; `ball` and `cue` never fail. The packaged controls themselves are sound
(15-D, finite, no zero rows, magnitudes in line with the 45 that replay cleanly,
and all checksum- and scene-digest-verified by the loader), and the records
declare `criteria_version: three-method-behavior-v7` while the shipped checker is
`v11`.

Upstream was checked again on 2027-01-02, across `origin/main` and all 26 remote
branches. No branch changes `move_cube_support/criteria.py`, the packaged
demonstration controls, the test metadata, `evaluation/demonstration_actions.py`
or `evaluation/reset.py`, and the replay block is byte-identical on every branch
that has it; the two commits that touch MoveCube at all add language subgoals and
a `method=` keyword to the *synthesized* oracle, which these episodes never
reach. So the defect is unfixed upstream, and fixing it here would mean editing
the recorded controls, the criteria or the replay -- benchmark content these runs
must not touch.

It is specific to the snapshot these studies pinned, though, rather than
universal: the published leaderboard's own runs complete all 800 episodes with
at most six infrastructure errors and score MoveCube above zero, so its
configuration builds the layouts that this one refuses. Treat the five as a
local exclusion, and the 795 denominators as 800 minus a snapshot defect.

Adaptation is not uniformly an improvement:
ASPIRE's `PickXtimes` falls 7 to 0, and its `RouteStick` and `SwingXtimes` do
not move at all, which is what three demonstrations and no simulator attempt
buys on a task whose failure is not a missing demonstration. `ButtonUnmask`,
`ButtonUnmaskSwap` and `VideoUnmaskSwap` are 0 for both methods in both
settings, and RAX's `RouteStick` 0 is 50 timeouts rather than 50 failures.

Each method adapts its own frozen RoboMME program and nothing crosses between
them; the starting point is recorded per task in the study's own
`initialization.json` before any development runs.

### The attempt budget, developed independently

The benchmark asks for each budget to be its own run rather than a checkpoint of
a longer one, because an agent told it has one attempt spends it differently.
R1, R3 and R5 are therefore twelve more studies -- six per method -- each
initialized from the same RoboMME program A1, A2 and A3 start from, each
developing to its own cap:

| Budget | ASPIRE interaction | ASPIRE hybrid | RAX interaction | RAX hybrid |
|---|---:|---:|---:|---:|
| R1 | 76/795 (9.6%) | 145/795 (18.2%) | 49/745 *(partial)* | 164/518 *(partial)* |
| R3 | 208/795 (26.2%) | 359/795 (45.2%) | 239/750 *(partial)* | 241/604 *(partial)* |
| R5 | 312/795 (39.2%) | 281/795 (35.3%) | 341/795 (42.9%) | 393/795 (49.4%) |
| R10 | 353/795 (44.4%) | 407/795 (51.2%) | 349/794 (44.0%) | 432/794 (54.4%) |

ASPIRE's hybrid column is not monotone: R5 scores 78 episodes *below* R3. One run
cannot separate that from noise, so both arms are being drawn a second time --
`robomme_plus_demo_interaction_{3,5}.20270102T1900Z-redraw`, prepared 2027-01-02
from byte-identical starting programs (all fifteen sha256s match the first draw,
MoveCube blank as the plan requires), so only the adaptation is redrawn. Both
draws will be reported; neither is chosen by its score.

Read against the benchmark's own published runs of the same two methods, which
develop each budget on RoboMME-Plus **from nothing** rather than continuing a
RoboMME program (the leaderboard's agentic reference rows, 800 episodes each,
Opus 5.5):

| Budget | ASPIRE interaction | ASPIRE hybrid | RAX interaction | RAX hybrid |
|---|---:|---:|---:|---:|
| R1 | 117/800 (14.6%) | 155/800 (19.4%) | 26/800 (3.3%) | 156/800 (19.5%) |
| R3 | 142/800 (17.8%) | 274/800 (34.3%) | 282/800 (35.3%) | 302/800 (37.8%) |
| R5 | 193/800 (24.1%) | 304/800 (38.0%) | 295/800 (36.9%) | 298/800 (37.3%) |
| R10 | 302/800 (37.8%) | 342/800 (42.8%) | 372/800 (46.5%) | 327/800 (40.9%) |

Demo-only there is 140/800 for ASPIRE and 139/800 for RAX, against 149/795 and
215/795 here. The two grids agree on the shape -- more attempts help, neither
method gets past about half the episodes, and the hybrid setting beats
interaction alone at most budgets -- while disagreeing on particular cells, in
both directions and by as much as 15 points. Starting from a RoboMME program is
no free lunch: it helps ASPIRE from R3 on and hurts it at R1, and RAX's R10
interaction arm is 2.5 points *below* its published from-scratch run. What a
prior program buys on this benchmark is smaller than the run-to-run spread, and
these cells are single runs, not means.

Every candidate is also kept with the attempt count it stood at, so the policy
that stood before attempt k+1 can be read off a R10 study **by position** and
never by which candidate scores best on held-out episodes. Those positional
reads and these independent runs answer different questions and are not mixed.

RAX's budget arms continue a RoboMME preparation developed a second time, for a
reason that is a host defect rather than a finding: the trials that scored S2
no longer carry the array files their bundles recorded, so RAX cannot import
them (`archive/infrastructure/20261230T1330Z_bundle-media-pruning-loss`). That
second preparation scored 645/800 where the first scored 782/800, so RAX's
budget arms start from a weaker program than its own R0 and R10 arms did, and
the two series are reported as what they are rather than as one curve.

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
| RememberColor3 | 47/50 | 49/50 | 50/50 | 50/50 | 50/50 | 49/50 |
| RememberColor5 | 0/50 | 50/50 | 50/50 | 50/50 | 50/50 | 5/50 |
| RememberColor9 | 43/50 | 3/50 | 1/50 | 50/50 | 49/50 | 49/50 |
| InterceptMedium | 50/50 | 11/50 | 8/50 | 31/50 | 19/50 | 38/50 |
| ShellGameTouch | 6/50 | 4/50 | 0/50 | 0/50 | 39/50 | 47/50 |
| **Total** | **146** | **117** | **109** | **181** | **207** | **188** |

RAX averages 124.0/250 (49.6%) over the three, range 109-146; ASPIRE averages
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

**Twelve RAX studies hold policies that can no longer be re-run exactly.** A
retention sweep that deletes episode media by extension matched `.npy`, `.npz`
and `.png` files inside RAX's bundle store, where a policy may keep a reference
array beside its code: 273 recorded files over 11 studies, none recoverable. No
score is affected -- every episode had already run and was admitted against the
digest in its ledger row -- and ASPIRE, whose policy is one Python file, lost
nothing. What it costs is reproduction and continuation: those policies may fail
to load, and RAX refuses to initialize a new study from a bundle whose file set
changed, which is why the budget arms above start from a second preparation. The
affected files are listed per study, task and bundle under
`archive/infrastructure/20261230T1330Z_bundle-media-pruning-loss/`, and the
policies published in `solutions/baselines/` say `complete: false` with the
missing names. The sweep now protects bundle, submission and workspace trees by
path rather than trusting an extension.

It also costs those arms their last few episodes. RAX's held-out collections are
re-opened by importing the frozen bundle, so an episode that was never scored
cannot be scored now: `robomme_plus_interaction_10` ends at 794 scored with
`VideoUnmask` 15 unfillable, and `robomme_plus_demo_interaction_10` at 791 with
`PickXtimes` 28 unfillable. Those are final numbers, not pending ones. ASPIRE's
arms have no such hole.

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
| S1 | RMBench | 50 demos | 771/996 (77.4%) | 723/996 (72.6%) | 998/1,000 (99.8%) |
| S2 | RoboMME | 25 demos | 733/800 (91.6%) | 782/800 (97.8%) | 795/800 (99.4%) |
| S3 | MIKASA-Robo | 250 demos | 181/250 (72.4%) | 146/250 (58.4%) | 197/250 (78.8%) |
| S4 | MIKASA-Robo | 50 demos + 50 rollouts | 249/250 (99.6%) | 248/250 (99.2%) | 250/250 (100%) |
| S5 | RoboMemArena | 50 demos | 537/1,300 (41.3%) | 1,135/1,300 (87.3%) | 1,179/1,300 (90.7%) |
| S6 | RoboMemArena | 50 demos + 50 rollouts | 1,237/1,300 (95.2%) | 1,244/1,300 (95.7%) | 1,271/1,300 (97.8%) |
| | **All six** | | **3,708/4,896 (75.7%)** | **4,278/4,896 (87.4%)** | **4,690/4,900 (95.7%)** |

ASPIRE leads RAX on two of the four demonstration-only settings, both of them
ones where a program can be written analytically from what the demonstrations
show (S1 +4.8, S3 +14.0 points), and loses the other two: RoboMME by 6.2 points
and RoboMemArena by 46.0, the latter because 11 of its 26 tasks score 0/50 with
a policy it never got to test.

Interaction is worth far more to ASPIRE than to either comparison: +53.9 points
on RoboMemArena and +27.2 on MIKASA-Robo, against RAX's +8.4 and +40.8 and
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
| `battery_try` | 100/100 | 75/100 | 100/100 |
| `cover_blocks` | 100/100 | 7/100 | 100/100 |
| `place_block_mat` | 100/100 | 18/100 | 100/100 |
| `put_back_block` | 100/100 | 100/100 | 100/100 |
| `rearrange_blocks` | 100/100 | 92/100 | 100/100 |
| `observe_and_pickup` | 92/96 | 86/96 | 98/100 |
| `blocks_ranking_try` | 85/100 | 62/100 | 100/100 |
| `swap_T` | 53/100 | 93/100 | 100/100 |
| `swap_blocks` | 41/100 | 90/100 | 100/100 |
| `press_button` | 0/100 | 100/100 | 100/100 |

The two methods fail on disjoint tasks. ASPIRE solves outright the two that
cost RAX 175 of its 273 failures, and gives away `press_button` entirely — but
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
| `RememberColor3-VLA-v0` | 50/50 | 49/50 | 47/50 | 50/50 |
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
