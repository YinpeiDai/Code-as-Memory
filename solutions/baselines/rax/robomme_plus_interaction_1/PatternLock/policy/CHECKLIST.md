# patternlock-v1 checklist
- INIT: plus_status (layout) + plus_observe; no state -> return (log). Gripper cmd = -1 only if fingers clearly wide open, else +1 (never drop the stick).
- VIDEO (video.find_video): glob runs/**/manifest.json + per-frame json + reply JSON; score by states, last-frame match, path length.
- MODE A (controller.plan_from_states): >=5 states, path>3 cm, last frame within 5 cm OR any demo state within 25 cm of current.
  Start index = after the last demo frame whose gripper state differs from the current one. Rotation targets from demo if any demo rot is within 0.15 rad of the current one.
- MODE B (tipvision.demo_ee_path): >=5 front depth frames; linear pixel*depth->world fit via plus_pixel_to_position (rms<1 cm, u/v swap tested);
  tip = lowest foreground point (>6 mm closer than the per-pixel max depth); offset = ee_now - tip_now; low points pressed 6 mm.
- REPLAY (motion.replay): lift to z_safe, traverse, descend to the first waypoint; per waypoint goto (1 row/call, row = (wp-pos)/0.05 scaled to |.|<=1),
  tol 4 mm low / 10 mm transit, max 6/4 steps; per-waypoint exceptions logged, >5 errors -> abort trace.
- Rotation safeguard: error grows in 3 of 4 commanded steps -> toggle convention, 3rd switch -> off.
- Stop: task_complete / episode_ended flags, step refused, deadline 3900 s, remaining steps <= 0.
