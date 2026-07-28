# ELF3 seated distributed-tactile balance

The tactile controller is opt-in. The original walking launch and the seated
`welded` baseline do not load the tactile plugin.

The verified 10 N torso-push A/B result, raw-data location, and exact
reproduction commands are recorded in
[`VERIFIED_TACTILE_QP_EXPERIMENT_20260721.md`](VERIFIED_TACTILE_QP_EXPERIMENT_20260721.md).

## Build

```bash
cd ~/robot/bxi_rl_controller_ros2_example
bash scripts/install_tactile_dependencies.sh
source /opt/ros/humble/setup.bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
colcon build --merge-install --symlink-install \
  --packages-up-to bxi_example_py_elf3
source install/setup.bash
```

The plugin build copies `libBxiTactileSensorPlugin.so` into the directory
scanned by the BXI MuJoCo executable. MuJoCo headers come from the official
3.5.0 release; the plugin links against the BXI MuJoCo 3.5.0 library.

## Run

Safe welded regression baseline:

```bash
ros2 launch bxi_example_py_elf3 example_launch_seated.py \
  support_mode:=welded balance_controller:=none
```

Distributed-tactile contact mode:

```bash
ros2 launch bxi_example_py_elf3 example_launch_seated.py \
  support_mode:=contact balance_controller:=tactile_qp
```

In this mode `workcell_enabled:=auto` omits the table, buttons and central
zone so Cartesian target-preview experiments run with less MuJoCo GUI load.
The chair, tactile arrays, target markers and balance controller remain
enabled. Restore the complete table/button scene explicitly with:

```bash
ros2 launch bxi_example_py_elf3 example_launch_seated.py \
  support_mode:=contact balance_controller:=tactile_qp \
  workcell_enabled:=true
```

The MuJoCo view draws all 176 taxels at their physical sensor locations:

- orange/yellow: left/right seat arrays (`8 x 6` each);
- cyan/blue: left/right sole arrays (`10 x 4` each).

The colored boxes have collision disabled. They only expose the location and
topology of the underlying plugin grid; the force values still come from the
contacts at those same grid cells. The arrays are between the robot and the
support surface, so an oblique or underside camera angle shows the individual
cells more clearly than a straight side view.

Useful diagnostics:

```bash
ros2 topic hz /simulation/tactile/seat_left
ros2 topic echo --once /elf3/seated/contact_state
ros2 topic echo --once /elf3/seated/status
ros2 service call /elf3/seated/reset std_srvs/srv/Trigger '{}'
ros2 service call /elf3/seated/balance/enable std_srvs/srv/SetBool \
  "{data: false}"
```

The four raw topics contain per-cell normal forces and local positions. The
contact estimator publishes force, CoP and the rectangle enclosing active
cells. The controller computes the ELF3 CoM and contact polygon from the MJCF,
then solves a box-constrained velocity QP for the 15 waist/leg joints. Arm
states continue to supply their trajectories while the lower-body target is
updated by the balance controller.

If any tactile stream is older than 200 ms, the QP freezes its last safe
offset. The existing seated safety path cancels an active bimanual motion and
reports `tactile_timeout` or `tactile_contact_lost`; it never enables or
disables a MuJoCo weld at runtime.

The reset service first retracts non-home arms through a checked Cartesian
path, blends into the exact seated arm posture, and only then resets the
floating base and lower body. During a runtime reset the measured arm joint
state is preserved in the MuJoCo state write, avoiding a final visual arm snap.
The legacy table-clearance path remains available when the workcell is enabled.
At initial startup all 29 configured joint values are written. The vendor
`robot_reset(step=1)` lock is used only during initial startup because the
vendor simulator rejects a second lock request; runtime reset keeps the
already-active seated PD hold while applying `sim_reset`.

## Preview-and-confirm Cartesian arm control

Keep the contact launch running and open a second terminal:

```bash
cd ~/robot/bxi_rl_controller_ros2_example
source /opt/ros/humble/setup.bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
source install/setup.bash
ros2 run bxi_example_py_elf3 seated_arm_cli
```

Typical session:

```text
1
l 0.03 0.00 0.02 3
r 0.03 0.00 0.02 3
b 0.02 0.00 0.01  0.02 0.00 0.01 3
go
```

`l`, `r`, and `b` interpret displacement in the request-time `torso_link`
frame. They only create a plan; they never command an actuator. During the
isolated IK/collision calculation the requested point appears red. A valid
left target changes to cyan and a valid right target to purple. `go` changes
the marker to green and executes only the newest plan ID. Re-entering a target
invalidates the previous plan.

Use `clear` to hide a preview, `!` to cancel and hold the current arm pose, and
`2` to return the arms home and perform a complete seated reset. A transient
stale tactile packet freezes the reset-return trajectory and its clock; fresh
data must remain valid for 0.10 s before the same smooth path resumes. A tactile
timeout that outlasts the pause window holds the measured arm pose and retries
from a freshly planned path instead of jumping the MuJoCo state. Atomic reset
is reserved for physical support failures such as lost contact or support
margin. The CLI prints each asynchronous reset phase, waits for `reset_count`
to increase and `stable=true`, and retries one recoverable reset. `quit` only
closes the CLI.

The controller exposes the following public ROS 2 interfaces:

```text
/elf3/seated/cartesian/plan_relative   bxi_seated_interfaces/srv/PlanArmsRelative
/elf3/seated/cartesian/execute_plan   bxi_seated_interfaces/action/ExecuteArmPlan
/elf3/seated/target_preview           bxi_seated_interfaces/msg/ArmTargetPreview
/elf3/seated/cartesian/ready          std_srvs/srv/Trigger
/elf3/seated/cartesian/stop           std_srvs/srv/Trigger
/elf3/seated/cartesian/clear          std_srvs/srv/Trigger
```

The 6D damped-least-squares IK holds the request-time hand orientation. Paths
are sampled at 5 mm, checked against the inflated table geometry and arm-arm
separation, and use a safe-height fallback when the direct route fails. The
CPU-heavy planner runs in a spawned process, so it cannot starve the 50 Hz
tactile QP loop. During execution the lower 15 joints remain owned by tactile
balance and the upper 14 joints follow synchronized minimum-jerk waypoints.
