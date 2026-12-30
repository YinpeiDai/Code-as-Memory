# ButtonUnmask controller (v1-blind)

Written without any manual exploration (only 1 exploration episode existed; it is used by the rehearsal).
Assumed task: colored cubes + a button; pressing the button covers the cubes with containers; lift the
container hiding the instruction's target-colored cube.

Pipeline / transition table (controller.py docstring):
INIT -> PERCEIVE0 -> PROBE -> CALIB -> PRESS(x<=3, verify scene change) -> LOCATE -> GRASP/LIFT(x<=4) -> HOLD

| Step | Precondition | Progress measure | Timeout/escalation |
|---|---|---|---|
| PERCEIVE0 | state + front images | comps, target colour score | fallbacks: colour clusters, reply images, disk frames, guess |
| PROBE | state | measured displacement per axis | identity cmd_map if inconsistent |
| CALIB | free table spot | stall of z while descending | default tip_off 0 |
| PRESS | button candidate | contact stall, scene change (height at cube xy, area) | deeper re-press, next candidate |
| GRASP | container rect at cube xy | finger sum after close vs open/closed refs | ±6/11 mm finger-axis search, yaw offsets, deeper grasp |
| HOLD | — | episode_ended | wall guard 3900 s |

Perception: X = C + d*M[u,v,1] fitted to plus_pixel_to_position samples (depth image any units);
fallback coarse/fine tool-query grid. Top-down 5 mm height grid -> components.
