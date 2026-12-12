# RoboMME-Plus Robot Memory programs

The solutions come from separate development runs using two training-data releases:

- [v1](v1/): the original, archived RoboMME-Plus training recordings.
- [v2](v2/): the regenerated recordings used by the current official RoboMME-Plus training release.

Both releases contain the same **50 training identities**: 3 per task and 5 for
MoveCube. Demo-only and demo + interaction use the recordings; interaction-only
uses the assigned training identities without receiving demonstrations. Exact
data revisions are pinned in the catalogs.

Each version contains nine settings: `demo_only`,
`interaction_only_R1/R3/R5/R10` and `demo_interaction_R1/R3/R5/R10`.
Each has 16 frozen task programs. Python files match the saved development
checkpoints; memory schemas, checksums and provenance are in
the [v1 catalogs](../../configs/solutions/robomme_plus/v1/) and
[v2 catalogs](../../configs/solutions/robomme_plus/v2/).

All settings adapt [regular RoboMME programs](../robomme/demo_only_25/), except
MoveCube, which starts blank. Zero-shot uses those regular programs directly.

```bash
python scripts/evaluate_solutions.py solutions/robomme_plus/v2/demo_only \
  --output runs/robomme_plus/v2/demo_only --gpus 0 1 --workers-per-gpu 5
```

Evaluation uses no demonstrations or model calls. The current interface uses
`third_party/robomme_benchmark`; fresh evaluations are separate from archived scores.

[Results](../../docs/results/robomme_plus.md) ·
[Development and evaluation](../../docs/benchmarks/robomme_plus.md)
