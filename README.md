# 🧠 Code-as-Memory: Self-improving Robot Memory via Coding Agents

<h3><strong><em>Can robot memory just be an executable Python program?</em></strong></h3>

🌐 [Website](https://code-as-memory.github.io/) · 🤗 [Hugging Face collection](https://huggingface.co/collections/Yinpei/code-as-memory)<br>
📦 **Demos:** [RoboMME](https://huggingface.co/datasets/Yinpei/robomme-25-demos) · [RoboMME-Plus](https://huggingface.co/datasets/Yinpei/robomme_plus_data_h5) · [MIKASA-Robo](https://huggingface.co/datasets/Yinpei/mikasa_robo-50-demos) · [MIKASA-Robo five-task](https://huggingface.co/datasets/Yinpei/mikasa_robo-vla-suite-250-demos) · [RMBench](https://huggingface.co/datasets/Yinpei/rmbench-50-demos) · [RoboMemArena](https://huggingface.co/datasets/Yinpei/robomemarena-50-demos)<br>
📜 **Logs:** [Development](https://huggingface.co/datasets/Yinpei/CaM_development_logs) · [Evaluation](https://huggingface.co/datasets/Yinpei/CaM_evaluation_logs) · [RoboMME-Plus](https://huggingface.co/datasets/Yinpei/CaM_robomme_plus_experiments)

**Code-as-Memory (CaM)** introduces **executable code as explicit, persistent robot memory**. A coding agent distills demonstrations into a Python program that maintains and updates memory through structured variables (e.g., `dict`, `list`), enabling robots to **perceive, remember, reason and act** entirely through Python execution, without relying on any external models during inference.

⚡ **No Training. No Model Calls. Near-Zero Latency.**

- **No model training** during development
- **Zero model/API calls** during inference
- **<5 ms average policy computation per control step**

## 🔥 News

- **[2026-12] RoboMME-Plus.** On this harder variant with perceptual and mechanism changes, CaM adapts its released RoboMME programs using only **3 demos/task** (5 for MoveCube) and up to **10 rollouts/task**, raising success from a zero-shot **8.4%** to **60.8% (486/800)**. [Results →](docs/results/robomme_plus.md)
- **[2026-11] RoboMME OOD test.** Without any retraining, the 25-demo RoboMME programs reach **95.3% (305/320)** on the out-of-distribution split, ahead of Embodied Astra (84.1%), SimpleMemVLA (33.1%), PonderPounce (30.0%) and FrameSamp+Modul (8.1%). [Results →](docs/results/robomme.md#ood-test-results)
- **[2026-10] Initial release.** Code, development logs and evaluation logs for four Robot Memory benchmarks, where CaM’s best settings reach **97.8–100%** success (see [Main Results](#-main-results)).

## 📊 Main Results

On four established Robot Memory benchmarks (RoboMME, MIKASA-Robo, RMBench and RoboMemArena), CaM achieves **near-perfect performance**, significantly outperforming prior approaches with much lower **computational cost, financial expense and inference latency**.

![CaM offline-demo and demo-plus-interaction settings: budgets, success rates and development API costs across four Robot Memory benchmarks](docs/figures/benchmark_comparison.webp)

**Settings.** The benchmarks release 100 (RoboMME), 250 (MIKASA-Robo), 50 (RMBench) and 100 (RoboMemArena) training demos per task. **CaM** learns from offline demos only: 25/task for RoboMME, 250 for MIKASA-Robo, and 50 for RMBench and RoboMemArena. **CaM w/ rollouts** uses 50 demos/task plus up to 50 simulator rollouts per task, started from the same demo seeds. Costs cover development-time API usage only (Opus 5.5); evaluation makes no API calls.

[All results, including RoboMME-Plus and RoboMME OOD →](docs/results.md)


## Rollout Examples

### RMBench

**Task: swap_blocks**

> **Task Goal:** There are three traies on the table, and two blocks are placed in two different traies. You may move only one block at a time, and each tray can hold at most one block. Swap the positions of the two blocks. Finally press the button.

https://github.com/user-attachments/assets/02ce7f4e-5902-4bbe-9a5f-9abf006fd6e2

**Task: cover_blocks**

> **Task Goal:** On the table, red, green, and blue blocks are arranged randomly along with three lids. From the current viewpoint, cover the blocks from left to right using the lids, and then uncover them again in the sequence red, green, and blue.

https://github.com/user-attachments/assets/8bc49f75-d240-40cf-b217-41bd53b903b4

### MIKASA-Robo

**Task: BatteriesCheckerEasy-3-VLA-v0**

> **Task Goal:** Find all working batteries by inserting each one into the socket, observing the lamp result, and then pressing the button to confirm.

https://github.com/user-attachments/assets/fa3f70b0-4bc0-47fa-a284-8898e2bf3766

**Task: SeqOfColors3-VLA-v0**

> **Task Goal:** Observe which colored cubes appear during the cue, wait, then touch all of them in any order and press the center button.

https://github.com/user-attachments/assets/92a7bc82-3ee9-4226-a126-daa0627414f2

### RoboMME

**Task: PatternLock**

> **Task Goal:** watch the video carefully, then use the stick attached to the robot to retrace the same pattern

https://github.com/user-attachments/assets/ab737c73-8a91-4fd8-9b0d-ee3d25897a04

**Task: VideoUnmaskSwap**

> **Task Goal:** watch the video carefully, then pick up the container hiding the green cube, finally pick up another container hiding the blue cube

https://github.com/user-attachments/assets/549ebd0c-9a4d-4802-b2fb-8c66f9871807

### RoboMemArena

**Task: T04_ButterNonEmptyDrawer**

> **Task Goal:** Open and close each drawer to check it, in this order: top, middle, bottom. Put butter into the drawer that already contains an object.

https://github.com/user-attachments/assets/145fa12c-932b-417a-b427-e35c7bcfc10f

**Task: T07_PourSauceFrypanTwice**

> **Task Goal:** Pour tomato sauce over the frypan twice and place the sauce bottle into the bowl drainer.

https://github.com/user-attachments/assets/f1019d46-e3c0-4bfb-9147-c4ff4dbbe232

## Try it directly

[Install the shared harness and a benchmark environment](docs/getting_started.md),
then evaluate our published memory programs. No demonstrations or model credentials
are needed for this step.

| Benchmark | Published memory programs | Run and reproduce |
|---|---|---|
| RoboMME | [Learning from 25 demos](solutions/robomme/demo_only_25/) | [Guide](docs/benchmarks/robomme.md) |
| RoboMME-Plus | [Adaptation with v1/v2 training data](solutions/robomme_plus/) | [Guide](docs/benchmarks/robomme_plus.md) |
| RMBench | [Learning from  50 demos](solutions/rmbench/demo_only_50/) | [Guide](docs/benchmarks/rmbench.md) |
| MIKASA-Robo | [Learning from 50 demos + 50 rollouts](solutions/mikasa_robo_vla_suite/demo_interaction_50/) | [Guide](docs/benchmarks/mikasa_robo.md) |
| RoboMemArena | [Learning from 50 demos + 50 rollouts](solutions/robomemarena/demo_interaction_50/) | [Guide](docs/benchmarks/robomemarena.md) |

## Reproduce development

[Download the development logs and code solutions](https://huggingface.co/datasets/Yinpei/CaM_development_logs).

The prepared packages include successful relayed trajectoris, and memory-based code polices development for different settings. Final evaluation uses separate, unseen seeds after the policy is frozen.

**Development access:** The coding agent uses assigned demonstrations, public task/interface documentation, and budgeted training-rollout feedback when interaction is enabled. It has no access to privileged simulator state (ground-truth object poses or hidden task state), simulator source code, or held-out evaluation data/results. Primary benchmarks start from blank programs; RoboMME-Plus explicitly adapts released regular RoboMME code, except MoveCube, which starts blank. See the [development protocol](docs/reproducing.md#prompts-and-isolation).

[Download the demonstrations and configure your coding client](docs/getting_started.md),
then choose a data path and a directory for development logs:

```bash
python scripts/develop_batch.py start configs/robomme/experiments/demo_only_25.json \
  --dataset /path/to/demos/robomme --output runs/robomme_development \
  --workers 8 --gpus 0 1
```

[Benchmark guides](docs/benchmarks/README.md) · [Architecture](docs/architecture.md)

## Citation

```bibtex
@misc{dai2026cam,
  title        = {Code-as-Memory: Self-improving Robot Memory via Coding Agents},
  author       = {Dai, Yinpei and Ryu, Sooyoung and Du, Yilun and Finn, Chelsea and Fazeli, Nima and Chai, Joyce and Liu, Yuejiang},
  year         = {2026},
  url          = {https://code-as-memory.github.io/}
}
```
Apache-2.0. Benchmark code and assets retain their upstream licenses; see [NOTICE](NOTICE).
