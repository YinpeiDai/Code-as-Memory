# RoboMemArena

The [original benchmark dataset](https://arxiv.org/html/2605.10921v1#S3.SS3)
provides **100 successful full-task demonstrations per task**, or **2,600 across
26 tasks**. Its subtask segments belong to those trajectories and are not extra
independent demonstrations.

CaM's larger assignment has **50 demos/task**, except **T04, which has 32**.
Demo + interaction permits **50 simulator training attempts total per task**,
one reset using each of the 50 training-demo seeds. T04 instead gets 32 attempts,
one per assigned demo seed. The budget spans all code revisions; failed attempts
count and consumed seeds are not reused. Held-out evaluation seeds are separate.
See the shared [experiment budget protocol](../reproducing.md#demonstration-and-interaction-budgets).

The demo-only alternatives use 25 or up to 50 demos. All settings evaluate 50
held-out episodes per policy. [Results](../results/robomemarena.md) also document
prompt differences between the published settings.

## Run a published policy

Install the [dedicated environment](../../envs/robomemarena/README.md), then:

```bash
cam prepare runs --solution solutions/robomemarena/demo_interaction_50 --tasks T01_CookiesTomatoBasket
# RUN is the printed task run path.
cam evaluate "$RUN" --budgets 0 --gpus 0 1 --workers-per-gpu 5
```

For every policy in this setting and all of its held-out episodes:

```bash
python scripts/evaluate_solutions.py solutions/robomemarena/demo_interaction_50 \
  --output runs/robomemarena_full --gpus 0 1 --workers-per-gpu 5
```

## Develop from demonstrations

```bash
python scripts/develop_batch.py start configs/robomemarena/experiments/demo_interaction_50.json \
  --dataset /path/to/downloaded/demos/robomemarena --output runs/robomemarena \
  --workers 8 --gpus 0 1 --evaluate-on-freeze --evaluation-workers-per-gpu 5
```

Omit `--tasks` for the full benchmark, or append `--tasks T01_CookiesTomatoBasket` for a single task.
Full evaluation starts as each policy freezes. For the 25-demo setting, use
`demo_only_25.json` with the same downloaded pool; preparation extracts its exact `selected_25.json` assignment.

## Prompt and interface

Shared core + learning-mode instructions + the RoboMemArena public interface.
Interaction adds [`both.md`](../../src/cam/prompts/robomemarena/both.md).

[Public interface](../../src/cam/interface/robomemarena/guide.md) ·
[Solutions](../../solutions/robomemarena/) · [Per-task results and provenance](../results/robomemarena.md) ·
[Reproduction rules](../reproducing.md)

## Unstable starts are redrawn

In a few official starts an object falls or rolls off its support before the policy acts. A start is unstable when an object moves more than 10 cm
during the ten settling steps, or is still faster than 5 cm/s afterwards. `NativeEnvironment.reset` then draws it again, with seeds derived from the assigned one
(100000 + 100 x seed + n, never a demonstration, training or test seed), until the objects rest; after 20 failed redraws the assigned start is used. A reset is
deterministic, so repeating the same seed would repeat the same broken start, and every method gets the same redrawn start.

This holds for test episodes and training attempts of every method that starts episodes through the adapter: CaM, and RAX and ASPIRE through `cam_baselines`. Replaying a
demonstration keeps its recorded seed. Each result records `native_metrics.start_check`: the seed used, the number of redraws and whether the assigned start was stable. It is host-only
and never reaches a learner. Of the test starts, T19 (26 of 50), T18 (2) and T25 (2) are redrawn; the other 23 tasks are unchanged.

It differs from the official protocol. Report which starts were used. Scores published before this change, here and in
[the baseline results](../baselines/results.md), are on the official starts; to compare on the redrawn ones, test the frozen programs again on T18, T19 and T25.
