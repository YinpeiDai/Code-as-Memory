# Robot Memory solutions

Final Python programs, grouped by benchmark and setting. Follow the links below
for results, evaluation commands and development-prompt provenance.

- [RoboMME](robomme/demo_only_25/README.md)
- [RoboMME-Plus](robomme_plus/README.md): v1 and v2 policies for demo-only,
  interaction-only, and demo + interaction, including R1/R3/R5/R10 checkpoints
- MIKASA-Robo five-task VLA suite: [25 demos](mikasa_robo_vla_suite/demo_only_25/README.md),
  [50 demos](mikasa_robo_vla_suite/demo_only_50/README.md),
  [up to 250 demos](mikasa_robo_vla_suite/demo_only_250/README.md), or
  [50 demos + interaction](mikasa_robo_vla_suite/demo_interaction_50/README.md);
  also [all 90 tasks](mikasa_robo/demo_interaction_50/README.md)
- RMBench: [25 demos](rmbench/demo_only_25/README.md), [50 demos](rmbench/demo_only_50/README.md)
- RoboMemArena: [25 demos](robomemarena/demo_only_25/README.md), [50 demos](robomemarena/demo_only_50/README.md), [interaction](robomemarena/demo_interaction_50/README.md)

Required memory declarations and integrity/provenance metadata are in
[configs/solutions](../configs/solutions/). `cam prepare --solution` imports and
freezes unchanged final code without demonstrations, learning, or model calls.
See [running solutions](../docs/getting_started.md#run-published-robot-memory-solutions).
