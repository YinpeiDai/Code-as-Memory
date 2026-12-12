# RoboMME-Plus

RoboMME-Plus evaluates adaptation to perceptual and mechanism variations across
16 tasks and 800 held-out episodes. It uses `third_party/robomme_benchmark` and
the separate `robomme_plus` interface. Regular RoboMME's `ood_test` split is a
different evaluation.

## Training data and settings

The current official [v2 training release](https://huggingface.co/datasets/Yinpei/robomme_plus_data_h5/tree/63cb9b5b62f5413993845c7d89b82b3bd58dc2fa)
provides 3 demonstrations per task, or 5 for MoveCube (**50 total**).
We retain results and frozen solutions for both v2 and the original
[v1 recordings](https://huggingface.co/datasets/Yinpei/robomme_plus_data_h5/tree/dc3b14019363baa7f869dd2f91245674922de1d8).
Both use the same training identities. Each setting adapts
the released regular RoboMME programs; **MoveCube starts blank**.

| Setting | Offline demos | Simulator training |
|---|---|---|
| Demo-only (AfD) | 3/task; 5 for MoveCube | None |
| Interaction-only (AfI) | None | Up to 10 attempts/task |
| Demo + interaction (AfD+I) | 3/task; 5 for MoveCube | Up to 10 attempts/task |

Training cycles through the assigned 3 identities, or 5 for MoveCube. Failed
attempts count. Learners cannot access held-out feedback, simulator source or
privileged state. R1/R3/R5/R10 select saved checkpoints from one development run;
early-finished policies retain their final checkpoint at larger caps. Development
uses Claude Code / Opus 5.5 with high reasoning effort. Evaluation freezes code
and memory schemas and makes no model calls.

## Evaluate frozen solutions

Install the [Plus environment](../../envs/robomme_plus/README.md), then run:

```bash
python scripts/evaluate_solutions.py solutions/robomme_plus/v2/demo_only \
  --output runs/robomme_plus/v2/demo_only --gpus 0 1 --workers-per-gpu 5
```

Replace `demo_only` with `interaction_only_R1`, `interaction_only_R3`,
`interaction_only_R5`, `interaction_only_R10`, or the corresponding
`demo_interaction_R*` setting. Replace `v2` with `v1` for the earlier solutions.
Add `--recording results` to omit rollout media.
Policy hashes, interfaces and test identities are checked before evaluation.
New runs use the pinned shared benchmark; [archived results](../results/robomme_plus.md)
retain their original source hashes and are not overwritten.

## Prepare demonstrations and develop

Download the pinned v2 release and convert its RGB-D recordings into the CaM
trajectory schema. Conversion does not replay demonstrations in the simulator.

```bash
hf download Yinpei/robomme_plus_data_h5 --repo-type dataset \
  --revision 63cb9b5b62f5413993845c7d89b82b3bd58dc2fa \
  --include 'h5/**' 'manifest.json' --local-dir data/raw/robomme_plus/v2
cam extract --benchmark robomme_plus --raw-data data/raw/robomme_plus/v2/h5 \
  --output public_runs/demos/robomme_plus/v2 --count all --workers 4 --no-videos

python scripts/develop_batch.py start configs/robomme_plus/experiments/demo_only_fewshot.json \
  --dataset public_runs/demos/robomme_plus/v2 --output runs/robomme_plus/v2/demo_only \
  --workers 8 --gpus 0 1 --evaluate-on-freeze --evaluation-workers-per-gpu 5
```

Use `interaction_only_10.json` or `demo_interaction_10.json` for the other modes.
Interaction-only preparation uses the dataset manifest to assign training
identities; recordings are not exposed to its learner. Plans initialize regular
RoboMME code for 15 tasks and leave MoveCube blank. Historical reproduction also
requires the run's pinned simulator, harness and prompt; changing only the data
revision does not recreate an older run.

## Prompts and evidence

[Prompt composition](../../src/cam/prompts/robomme_plus/README.md) combines shared
learning instructions with the public RoboMME/Plus interface. Each run preserves
the composed prompt, source snapshot, API usage, commands, code revisions and
training feedback.

Original development and evaluation evidence remains in its run directories.
Local exports separate `public_runs/dev_logs/robomme_plus/{v1,v2}/` and
`public_runs/eval/robomme_plus/{v1,v2}/`. Main evaluations include available videos
and RGB-D rollouts; R1/R3/R5 retain results and logs. Evidence and datasets are
excluded from Git; v2 archives are in [Yinpei/CaM_robomme_plus_experiments](https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments).

[Results](../results/robomme_plus.md) · [Solutions](../../solutions/robomme_plus/README.md) ·
[Configurations](../../configs/robomme_plus/README.md)
