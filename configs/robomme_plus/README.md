# RoboMME-Plus configurations

| Plan under `experiments/` | Development |
|---|---|
| `demo_only_fewshot.json` | 3 demos/task, 5 for MoveCube; no training attempts |
| `interaction_only_10.json` | No demos; up to 10 attempts/task |
| `demo_interaction_10.json` | 3 demos/task, 5 for MoveCube; up to 10 attempts/task |

Plans adapt released regular RoboMME code, except MoveCube, which starts blank.
Attempts cycle through the assigned 3 training identities, or 5 for MoveCube.
Held-out identities remain separate. Use the current official v2 data in the
[benchmark guide](../../docs/benchmarks/robomme_plus.md).

Mode configs are `demos.json`, `interaction.json` and `both.json`. The latter's
`both_protocol: "v2"` selects the shared interaction protocol, not a data release.
Client/model settings live in each config. Frozen-policy catalogs are under
`configs/solutions/robomme_plus/{v1,v2}/`; the
[solution guide](../../solutions/robomme_plus/README.md) explains the training-data versions.

[Results](../../docs/results/robomme_plus.md)
