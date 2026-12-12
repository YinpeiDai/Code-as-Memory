# RoboMME-Plus environment

RoboMME-Plus uses `third_party/robomme_benchmark/src/robomme_plus` from the shared
RoboMME repository, with a separate CaM environment and results namespace.

From the CaM repository root:

```bash
git submodule update --init third_party/robomme_benchmark
uv sync --locked --project envs/robomme_plus --python 3.11
cam doctor --simulator --benchmark robomme_plus
```

Use the GPU/Vulkan system dependencies described in the
[RoboMME environment guide](../robomme/README.md). The interpreter is
`envs/robomme_plus/.venv/bin/python`; `CAM_ROBOMME_PLUS_PYTHON` can select a
compatible external installation.

The native builder chooses task variations, seeds and per-episode execution
limits. CaM retains its scoring and cumulative control-step accounting, including
MoveCube trials. Training reset retries are disabled so every attempted reset is
counted; evaluation retains the benchmark's reset handling.

[Data, adaptation and evaluation](../../docs/benchmarks/robomme_plus.md)
