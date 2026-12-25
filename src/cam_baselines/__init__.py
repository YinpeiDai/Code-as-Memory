"""Host-side glue for the RAX and ASPIRE baselines.

Each method keeps its own harness, agent workflow, program format and prompts.
This package supplies only what the host must own so the comparison is fair:

* :mod:`cam_baselines.ledger` -- the study record, attempt ledger and per-task
  development clock.
* :mod:`cam_baselines.episode` -- one episode over CaM's own benchmark adapter,
  driven step by step by the method rather than by CaM's policy runtime.
* :mod:`cam_baselines.packet` -- the public-field whitelist that every reply to a
  method crosses.
* :mod:`cam_baselines.worker` -- an episode process inside the benchmark's own
  environment.
* :mod:`cam_baselines.service` -- the host simulator service the method talks to.

Nothing here adds perception, planning or policy selection to either method.
"""

SCHEMA = "cam-baselines/1"
