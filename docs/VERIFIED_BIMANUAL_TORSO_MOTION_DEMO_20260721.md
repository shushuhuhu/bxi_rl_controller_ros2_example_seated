# Verified bimanual torso-response demo (2026-07-21)

## Purpose

This experiment makes the seated whole-body response easier to see without
artificially pushing the robot.  A 0.5 kg payload is attached to each wrist and
both hands move 0.08 m forward together.  The extra gravity and inertial load
shifts the contact-pressure distribution, so the tactile QP adjusts the waist,
hips, knees and ankles while the arm trajectory runs.

The controller still targets an upright torso.  Therefore a successful result
should show visible lower-body compensation, but should not let the torso make
a large uncontrolled lean.

## Reproduction

Terminal 1:

```bash
cd ~/robot/bxi_rl_controller_ros2_example
source /opt/ros/humble/setup.bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
source install/setup.bash

ros2 launch bxi_example_py_elf3 example_launch_seated.py \
  support_mode:=contact \
  balance_controller:=tactile_qp \
  workcell_enabled:=false \
  hand_payload_mass_kg:=0.5 \
  arm_kp_scale:=4.5 \
  arm_kd_scale:=1.8
```

The orange and purple boxes attached to the wrists are dynamic 0.5 kg
payloads, not visual-only markers.

Terminal 2:

```bash
cd ~/robot/bxi_rl_controller_ros2_example
source /opt/ros/humble/setup.bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
source install/setup.bash

ros2 run bxi_example_py_elf3 seated_bimanual_demo \
  --delta-x 0.08 \
  --duration 4.0 \
  --baseline 3.0 \
  --preview-pause 2.0 \
  --hold 5.0 \
  --output-dir experiment_results/bimanual_torso_motion_repeat
```

The sequence is baseline, target preview, synchronized dual-arm motion, hold,
checked Cartesian return and full seated reset.  The target preview does not
move the robot.

## Verified result

Recorded data:

```text
experiment_results/verified_bimanual_torso_motion_20260721/
  summary.json
  samples.csv
```

Result from the verified run:

| Metric | Result |
|---|---:|
| Task result | success |
| Payload | 0.5 kg per hand |
| Hand displacement | +0.08 m along torso X |
| Left/right position error | 9.88 / 9.88 mm |
| Left/right orientation error | 1.67 / 1.67 deg |
| Baseline pitch | 1.87 deg |
| Peak pitch change from baseline | 0.91 deg |
| Peak base displacement | 7.61 mm |
| Maximum tactile-QP lower-body correction | 0.0511 rad (2.93 deg) |
| Minimum support margin | 69.7 mm |
| Seat normal-force range | 204.5--249.2 N |
| Left foot normal-force range | 48.6--59.6 N |
| Right foot normal-force range | 48.5--59.6 N |
| Stable samples | 100% |
| Recorded fault codes | none |

This is a useful distinction: the whole-body controller moved lower-body
joints by nearly 3 degrees while limiting the additional torso pitch to under
1 degree.  The experiment demonstrates active compensation, not a large loss
of balance.

## More aggressive calibration point

A 0.10 m reach produced a larger 1.10 deg torso response and a 0.0558 rad
(3.20 deg) QP correction, while all contacts remained valid.  It is not the
default verified example because the final hand-position error was 10.16 mm,
slightly outside the 10 mm acceptance limit.

For a deliberately large torso-reaching motion, the next controller stage must
add a commanded torso/CoM task to a unified 29-joint whole-body QP.  Increasing
payload alone should not be used to force large torso angles, because that
tests disturbance rejection rather than coordinated whole-body reaching.
