# basket controller (T01 cookies + tomato sauce -> same basket)

## Transition table (controller.main loop, <=30 iterations, wall guard 3900 s)
| step | precondition (fresh obs) | progress measure | exits |
|---|---|---|---|
| full_scene | arm at HOME (go_home if >6 cm away; fallback via low midpoint) | agentview height-map clusters | no basket -> go_home & retry; target missing -> go_home (cookies missing twice -> assume done -> can) |
| pick(kind) | target cluster on table, not inside a basket | EE pos/rot error (move_to), wrist-refined center, finger gap | align fail / descent blocked -> alt yaw next time; empty gap -> open, back to full_scene; ok -> place |
| place(kind) | holding (gap > 0.012) | EE error over basket; gap during transport | over-basket stall -> go_home & retry once; lost object -> full_scene; episode_ended (success) -> stop |
| verify cookies | after cookie place | cookies cluster still on table? | yes -> retry cookies; no -> can |

## Irreversible actions
- release over basket: only after move_to over basket center at carry height (err checked; retry via home).
- close gripper: only after descent err < 1.5 cm and hover alignment rerr < 0.06.

## Tunables (tested range / evidence)
- COOKIE_GRASP_DZ 0.004 (ep1-ep11, 8/8 grasps), CAN_GRASP_DZ 0.037 (8/8), HOVER_DZ 0.17, PLACE_*_DZ 0.045/0.065 (6/6).
- CAN_CLEAR_M 0.12 (ep7: 5 cm from basket blocked with yaw 0; rotated grasp ok).
- yaw: gripper-equivalent closest to neutral atan2(y, x+0.62) (ep7).
- Exploration-only fault switch: env BASKET_FAULT=miss_cookies|miss_can (unset in rehearsal/formal).
