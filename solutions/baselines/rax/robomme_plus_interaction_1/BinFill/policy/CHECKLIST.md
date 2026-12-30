# binfill-v1 checklist (blind-written; only one real episode = the rehearsal)
| step | precondition | progress / verification | stall/timeout | escalation |
|---|---|---|---|---|
| init | observe gives state | instruction parsed -> spec | 3 retries | default spec [[None,1]] |
| first_scan | front rgb+depth | table_z, bin, cubes | - | photo pose rescan, wrist scan, table_z=0 |
| calib_rotation | state | measured response to +z yaw | - | local frame / rotation off |
| calib_frame | wrist depth fit | cam centre vs EE dist<0.25 | - | yaw circle fit -> offset |
| probe_table | free spot | stall on table -> tip_off | stall detector | tip_off=0 |
| pick | cube outside bin | descent z, grip_sum>0.12*open after close & lift | move_to stall, max_iter | blacklist after 3, alt yaw 90deg |
| place | holding | grip held over bin before release | - | retry on error; release flag |
| press | buttons list | task_complete / episode_ended | stall on press | next candidate, survey(for_button) |
Irreversible: release over bin (checked: over bin centre, held); button press (only after placement loop).
