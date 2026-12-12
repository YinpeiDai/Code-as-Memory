# RoboMME-Plus results

**v1** uses the original, archived training recordings. **v2** uses the regenerated
recordings in the **current official RoboMME-Plus training release**. Both contain
**50 training identities**: 3 per task and 5 for MoveCube. Interaction-only receives
no demonstrations; interactive settings allow up to 10 training attempts per task.

Each setting adapts released regular RoboMME programs, except MoveCube, which
starts blank. These are separate development runs, not a controlled data-only
ablation: training trajectories and some metadata-derived training limits differ.
The **800 held-out test identities** are the same. The shared historical zero-shot
reference is **67/800 (8.4%)**.

All nine settings in each version are complete. Failures, timeouts and policy
errors remain in the denominator. Frozen evaluation makes no model calls.

## Results by setting

R is the maximum training-attempt budget. R1/R3/R5 are checkpoints from the same
development run, not independent runs; early-finished policies retain their final
checkpoint at larger caps.

| Setting | R | v1 successful/total (rate) | v2 successful/total (rate) |
|---|---:|---:|---:|
| Demo-only | 0 | 407/800 (50.9%) | 379/800 (47.4%) |
| Interaction-only | 1 | 114/800 (14.3%) | 158/800 (19.8%) |
| Interaction-only | 3 | 387/800 (48.4%) | 377/800 (47.1%) |
| Interaction-only | 5 | 363/800 (45.4%) | 419/800 (52.4%) |
| Interaction-only | 10 | 414/800 (51.8%) | 439/800 (54.9%) |
| Demo + interaction | 1 | 408/800 (51.0%) | 461/800 (57.6%) |
| Demo + interaction | 3 | 427/800 (53.4%) | 479/800 (59.9%) |
| Demo + interaction | 5 | 430/800 (53.8%) | 452/800 (56.5%) |
| Demo + interaction | 10 | 443/800 (55.4%) | 486/800 (60.8%) |

## Development API cost

Recorded Opus 5.5 estimates in USD, summed over the 16 selected development
sessions per setting, excluding compute and data preparation. R1/R3/R5 reuse
checkpoints and have no separate development bill. Abandoned sessions are excluded;
incomplete usage is not treated as zero.

| Development run | v1 | v2 |
|---|---:|---:|
| Demo-only | $83.76 | $84.98 |
| Interaction-only, R10 | $91.82 | $91.26 |
| Demo + interaction, R10 | $103.32 | $108.93 |

## Per-task results

Every cell reports successful/total episodes. **I** means interaction-only;
**D+I** means demo + interaction. The Demos column is demo-only (R0).

### v1: original training data

| Task | Demos | I R1 | I R3 | I R5 | I R10 | D+I R1 | D+I R3 | D+I R5 | D+I R10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BinFill` | 38/50 | 10/50 | 36/50 | 36/50 | 34/50 | 35/50 | 33/50 | 33/50 | 33/50 |
| `ButtonUnmask` | 0/50 | 0/50 | 37/50 | 37/50 | 35/50 | 31/50 | 35/50 | 35/50 | 35/50 |
| `ButtonUnmaskSwap` | 11/50 | 0/50 | 11/50 | 11/50 | 15/50 | 3/50 | 11/50 | 9/50 | 7/50 |
| `InsertPeg` | 23/50 | 8/50 | 22/50 | 20/50 | 23/50 | 15/50 | 16/50 | 16/50 | 19/50 |
| `MoveCube` | 10/50 | 4/50 | 4/50 | 4/50 | 5/50 | 6/50 | 5/50 | 5/50 | 5/50 |
| `PatternLock` | 43/50 | 0/50 | 0/50 | 10/50 | 10/50 | 19/50 | 23/50 | 10/50 | 23/50 |
| `PickHighlight` | 19/50 | 1/50 | 37/50 | 2/50 | 31/50 | 25/50 | 27/50 | 31/50 | 31/50 |
| `PickXtimes` | 15/50 | 10/50 | 25/50 | 27/50 | 30/50 | 35/50 | 31/50 | 32/50 | 32/50 |
| `RouteStick` | 0/50 | 10/50 | 10/50 | 10/50 | 10/50 | 10/50 | 18/50 | 28/50 | 27/50 |
| `StopCube` | 34/50 | 26/50 | 26/50 | 26/50 | 34/50 | 30/50 | 27/50 | 30/50 | 30/50 |
| `SwingXtimes` | 40/50 | 8/50 | 35/50 | 36/50 | 36/50 | 44/50 | 45/50 | 45/50 | 45/50 |
| `VideoPlaceButton` | 33/50 | 16/50 | 25/50 | 25/50 | 30/50 | 30/50 | 34/50 | 34/50 | 34/50 |
| `VideoPlaceOrder` | 28/50 | 0/50 | 27/50 | 27/50 | 27/50 | 26/50 | 26/50 | 26/50 | 26/50 |
| `VideoRepick` | 38/50 | 19/50 | 31/50 | 31/50 | 30/50 | 34/50 | 29/50 | 29/50 | 29/50 |
| `VideoUnmask` | 39/50 | 2/50 | 41/50 | 41/50 | 41/50 | 37/50 | 39/50 | 39/50 | 39/50 |
| `VideoUnmaskSwap` | 36/50 | 0/50 | 20/50 | 20/50 | 23/50 | 28/50 | 28/50 | 28/50 | 28/50 |
| **Overall** | 407/800 | 114/800 | 387/800 | 363/800 | 414/800 | 408/800 | 427/800 | 430/800 | 443/800 |

### v2: current official training data

| Task | Demos | I R1 | I R3 | I R5 | I R10 | D+I R1 | D+I R3 | D+I R5 | D+I R10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BinFill` | 35/50 | 10/50 | 32/50 | 32/50 | 32/50 | 31/50 | 31/50 | 33/50 | 36/50 |
| `ButtonUnmask` | 0/50 | 0/50 | 36/50 | 36/50 | 36/50 | 31/50 | 31/50 | 31/50 | 31/50 |
| `ButtonUnmaskSwap` | 20/50 | 0/50 | 10/50 | 14/50 | 20/50 | 11/50 | 12/50 | 12/50 | 12/50 |
| `InsertPeg` | 0/50 | 19/50 | 26/50 | 25/50 | 21/50 | 17/50 | 23/50 | 23/50 | 26/50 |
| `MoveCube` | 12/50 | 9/50 | 1/50 | 3/50 | 5/50 | 0/50 | 3/50 | 3/50 | 5/50 |
| `PatternLock` | 41/50 | 0/50 | 0/50 | 10/50 | 10/50 | 39/50 | 46/50 | 46/50 | 46/50 |
| `PickHighlight` | 18/50 | 11/50 | 35/50 | 41/50 | 41/50 | 30/50 | 30/50 | 29/50 | 30/50 |
| `PickXtimes` | 37/50 | 10/50 | 36/50 | 36/50 | 36/50 | 33/50 | 34/50 | 31/50 | 31/50 |
| `RouteStick` | 10/50 | 10/50 | 10/50 | 10/50 | 10/50 | 28/50 | 28/50 | 28/50 | 28/50 |
| `StopCube` | 35/50 | 29/50 | 27/50 | 27/50 | 32/50 | 39/50 | 39/50 | 39/50 | 39/50 |
| `SwingXtimes` | 36/50 | 8/50 | 10/50 | 31/50 | 40/50 | 37/50 | 37/50 | 37/50 | 37/50 |
| `VideoPlaceButton` | 35/50 | 13/50 | 20/50 | 20/50 | 21/50 | 32/50 | 33/50 | 33/50 | 33/50 |
| `VideoPlaceOrder` | 28/50 | 16/50 | 29/50 | 29/50 | 30/50 | 25/50 | 25/50 | 0/50 | 25/50 |
| `VideoRepick` | 0/50 | 21/50 | 38/50 | 38/50 | 38/50 | 38/50 | 38/50 | 38/50 | 37/50 |
| `VideoUnmask` | 35/50 | 2/50 | 35/50 | 35/50 | 35/50 | 32/50 | 31/50 | 31/50 | 31/50 |
| `VideoUnmaskSwap` | 37/50 | 0/50 | 32/50 | 32/50 | 32/50 | 38/50 | 38/50 | 38/50 | 39/50 |
| **Overall** | 379/800 | 158/800 | 377/800 | 419/800 | 439/800 | 461/800 | 479/800 | 452/800 | 486/800 |

## Evidence and reproduction

[JSON](robomme_plus.json) and [CSV](robomme_plus.csv) contain all task/checkpoint
counts; JSON also records policy errors and timeouts. The v2 setting evaluations
include 59 policy errors and 17 policy timeouts, all counted as failures; 50 of
those errors are MoveCube at demo + interaction R1.

[Frozen solutions](../../solutions/robomme_plus/README.md) and the
[v1](../../configs/solutions/robomme_plus/v1/) /
[v2](../../configs/solutions/robomme_plus/v2/) catalogs pin executable code, memory
schemas, data revisions, prompts and simulator/harness provenance. New evaluations
use `third_party/robomme_benchmark` and remain separate from these archived scores.

The v2 development logs and evaluation records are published in
[Yinpei/CaM_robomme_plus_experiments](https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments); the
[submission](../CaM_robomme_plus_submission.md) links each setting's pinned archive.
Main settings retain available videos and RGB-D rollouts. R1/R3/R5 retain logs
and results only.

[Training data and reproduction](../benchmarks/robomme_plus.md) ·
[All results](../results.md)
