# routestick v1 checklist
- probe: plus_status, plus_observe; dumps to /workspace/output. No state -> one zero step (+1 grip) -> else exit.
- discover: replies, json/jsonl/npy under runs/*/ ; choose sequence whose last state ~ current.
- plan: subsample 4 mm / 0.05 rad; gripper from finger changes (midpoint), initial = current fingers.
- replay: pure pursuit 10 mm lookahead, 15 mm/step, stall skip 25 steps, z floor = video zmin-4mm,
  rotation control auto-off if diverging; up to 2 passes; wall budget 3600 s; 6 consecutive errors -> stop.
- fallback: track gripper template backward over front frames; plane z=current; DLT (100 pts) or metadata calib.
