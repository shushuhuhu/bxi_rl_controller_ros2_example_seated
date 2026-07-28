import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from types import SimpleNamespace

import numpy as np
import pytest

from bxi_example_py_elf3.seated.arms.kinematics import Elf3ArmKinematics
from bxi_example_py_elf3.seated.arms.planner import (
    CartesianArmPlanner,
    CartesianPlanningError,
    initialize_planner_worker,
    plan_in_worker,
)
from bxi_example_py_elf3.seated.config import load_seated_config

try:
    from bxi_example_py_elf3.robot_states import BimanualButtonPreposeState
    from bxi_example_py_elf3.seated.arms.cli import SeatedArmCli
except ModuleNotFoundError as error:
    if error.name not in ("ament_index_python", "rclpy"):
        raise
    BimanualButtonPreposeState = None
    SeatedArmCli = None


PACKAGE_ROOT = os.path.dirname(os.path.dirname(__file__))
BASE_MODEL = os.path.join(
    PACKAGE_ROOT,
    "data",
    "mujoco_simulation",
    "elf3_hand.xml",
)
CONFIG = os.path.join(PACKAGE_ROOT, "config", "seated_environment.yaml")


@pytest.fixture(scope="module")
def kinematics():
    return Elf3ArmKinematics(BASE_MODEL)


@pytest.fixture(scope="module")
def planner(kinematics):
    return CartesianArmPlanner(kinematics, load_seated_config(CONFIG))


@pytest.mark.parametrize("side", ("left", "right"))
def test_pose_ik_tracks_translation_and_holds_orientation(kinematics, side):
    seed = np.zeros(7)
    start_position, start_rotation = kinematics.forward_pose(side, seed)
    result = kinematics.solve_pose(
        side,
        start_position + np.array([0.01, 0.0, 0.0]),
        start_rotation,
        seed,
        reference=seed,
    )

    assert result.converged
    assert result.position_error <= 0.01
    assert result.orientation_error <= np.deg2rad(5.0)
    assert result.achieved_rotation @ result.achieved_rotation.T == pytest.approx(
        np.eye(3), abs=1e-8
    )


def test_preview_planning_does_not_mutate_current_state(planner):
    current = np.zeros(29)
    original = current.copy()
    targets, rotations = planner.relative_targets(
        current,
        True,
        np.array([0.01, 0.0, 0.0]),
        False,
        np.zeros(3),
    )
    plan = planner.plan_to_targets(
        7,
        current,
        np.array([0.0, 0.0, 0.7495]),
        np.eye(3),
        targets,
        rotations,
        2.0,
    )

    assert current == pytest.approx(original)
    assert plan.plan_id == 7
    assert plan.move_left and not plan.move_right
    assert plan.path_type in ("direct", "clearance")
    assert plan.duration == pytest.approx(2.0)
    assert plan.joint_waypoints.shape[1] == 29
    assert plan.joint_waypoints[0] == pytest.approx(original)
    assert not np.allclose(plan.joint_waypoints[-1, 15:22], original[15:22])
    assert plan.joint_waypoints[:, :15] == pytest.approx(
        np.repeat(original[None, :15], plan.joint_waypoints.shape[0], axis=0)
    )


def test_acceptance_both_arms_forward_eight_centimeters(kinematics):
    config = load_seated_config(CONFIG)
    config["workcell"]["enabled"] = False
    planner = CartesianArmPlanner(kinematics, config)
    current = np.zeros(29)
    targets, rotations = planner.relative_targets(
        current,
        True,
        np.array([0.08, 0.0, 0.0]),
        True,
        np.array([0.08, 0.0, 0.0]),
    )

    plan = planner.plan_to_targets(
        8,
        current,
        np.array([0.0, 0.0, 0.7495]),
        np.eye(3),
        targets,
        rotations,
        4.0,
    )

    assert plan.move_left and plan.move_right
    assert plan.duration == pytest.approx(4.0)
    assert plan.path_type in ("direct", "clearance")
    for side, arm_slice in (
        ("left", slice(15, 22)),
        ("right", slice(22, 29)),
    ):
        position, rotation = kinematics.forward_pose(
            side, plan.joint_waypoints[-1, arm_slice]
        )
        assert np.linalg.norm(position - targets[side]) <= 0.01
        angle = np.arccos(
            np.clip(
                (np.trace(rotations[side] @ rotation.T) - 1.0) / 2.0,
                -1.0,
                1.0,
            )
        )
        assert np.degrees(angle) <= 5.0


def test_direct_collision_falls_back_to_clearance(planner, monkeypatch):
    calls = []
    current = np.zeros(29)
    targets, rotations = planner.relative_targets(
        current, True, np.array([0.01, 0.0, 0.0]), False, np.zeros(3)
    )

    def candidate(*_args, clearance, **_kwargs):
        calls.append(clearance)
        if not clearance:
            raise CartesianPlanningError(
                "direct_path_collision", "synthetic direct collision"
            )
        return np.repeat(current[None, :], 2, axis=0)

    monkeypatch.setattr(planner, "_candidate_path", candidate)
    plan = planner.plan_to_targets(
        13,
        current,
        np.array([0.0, 0.0, 0.7495]),
        np.eye(3),
        targets,
        rotations,
        2.0,
    )

    assert calls == [False, True]
    assert plan.path_type == "clearance"


def test_final_planning_error_preserves_specific_category(planner, monkeypatch):
    current = np.zeros(29)
    targets, rotations = planner.relative_targets(
        current, True, np.array([0.01, 0.0, 0.0]), False, np.zeros(3)
    )

    def candidate(*_args, clearance, **_kwargs):
        if not clearance:
            raise CartesianPlanningError(
                "direct_path_collision", "synthetic direct collision"
            )
        raise CartesianPlanningError("ik_failed", "synthetic IK failure")

    monkeypatch.setattr(planner, "_candidate_path", candidate)
    with pytest.raises(CartesianPlanningError) as raised:
        planner.plan_to_targets(
            14,
            current,
            np.array([0.0, 0.0, 0.7495]),
            np.eye(3),
            targets,
            rotations,
            2.0,
        )

    assert raised.value.code == "ik_failed"
    assert "[direct_path_collision]" in str(raised.value)
    assert "[ik_failed]" in str(raised.value)


def test_disabled_workcell_skips_table_collision_but_keeps_arm_checks(
    kinematics,
):
    config = load_seated_config(CONFIG)
    config["workcell"]["enabled"] = False
    planner = CartesianArmPlanner(kinematics, config)
    planner.table.update(
        center_x=0.0,
        depth=10.0,
        width=10.0,
        surface_height=0.75,
        thickness=10.0,
    )

    # This synthetic table encloses the robot.  With the workcell disabled it
    # must not participate in planning; arm-arm checks still run as usual.
    planner._validate_collision(
        np.zeros(29), np.array([0.0, 0.0, 0.7495]), np.eye(3)
    )


def test_oversized_delta_preserves_invalid_target_for_red_preview(planner):
    current = np.zeros(29)
    start, _ = planner.kinematics.forward_pose("left", current[15:22])
    with pytest.raises(CartesianPlanningError) as raised:
        planner.relative_targets(
            current,
            True,
            np.array([0.20, 0.0, 0.0]),
            False,
            np.zeros(3),
        )

    assert raised.value.code == "delta_too_large"
    assert raised.value.targets["left"] == pytest.approx(
        start + np.array([0.20, 0.0, 0.0])
    )
    assert raised.value.rotations["left"].shape == (3, 3)


@pytest.mark.parametrize("duration", (-1.0, 0.5, 10.1))
def test_manual_duration_outside_one_to_ten_seconds_is_rejected(
    planner, duration
):
    current = np.zeros(29)
    targets, rotations = planner.relative_targets(
        current, True, np.array([0.005, 0.0, 0.0]), False, np.zeros(3)
    )
    with pytest.raises(CartesianPlanningError) as raised:
        planner.plan_to_targets(
            1,
            current,
            np.array([0.0, 0.0, 0.7495]),
            np.eye(3),
            targets,
            rotations,
            duration,
        )
    assert raised.value.code == "non_finite_input"


def test_cleared_target_cannot_be_planned(planner):
    with pytest.raises(CartesianPlanningError) as raised:
        planner.plan_to_targets(
            9,
            np.zeros(29),
            np.array([0.0, 0.0, 0.7495]),
            np.eye(3),
            {},
            {},
            0.0,
        )
    assert raised.value.code == "not_ready"


def test_non_finite_duration_is_rejected(planner):
    current = np.zeros(29)
    targets, rotations = planner.relative_targets(
        current, True, np.array([0.01, 0.0, 0.0]), False, np.zeros(3)
    )
    with pytest.raises(CartesianPlanningError) as raised:
        planner.plan_to_targets(
            10,
            current,
            np.array([0.0, 0.0, 0.7495]),
            np.eye(3),
            targets,
            rotations,
            float("nan"),
        )
    assert raised.value.code == "non_finite_input"


def test_spawned_planner_worker_returns_picklable_plan(kinematics):
    config = load_seated_config(CONFIG)
    current = np.zeros(29)
    planner = CartesianArmPlanner(kinematics, config)
    targets, rotations = planner.relative_targets(
        current, True, np.array([0.01, 0.0, 0.0]), False, np.zeros(3)
    )
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_planner_worker,
        initargs=(BASE_MODEL, kinematics.joint_margin_rad, config),
    ) as pool:
        valid, plan, error_code, message = pool.submit(
            plan_in_worker,
            12,
            current,
            np.array([0.0, 0.0, 0.7495]),
            np.eye(3),
            targets,
            rotations,
            2.0,
        ).result(timeout=10.0)

    assert valid, (error_code, message)
    assert plan.plan_id == 12
    assert plan.joint_waypoints.shape[1] == 29


@pytest.mark.skipif(
    BimanualButtonPreposeState is None,
    reason="ROS 2 ament_index_python is unavailable",
)
def test_return_home_waypoints_use_smooth_global_timing():
    state = BimanualButtonPreposeState("return_test", 99)
    state.plan = {
        "joint_waypoints": np.stack((np.zeros(29), np.ones(29))),
        "goal": np.full(29, 2.0),
        "return_path_duration": 3.0,
        "home_align_duration": 1.5,
    }
    context = SimpleNamespace(bimanual_task_phase="")

    state.elapsed = 0.0
    assert state._return_waypoint_target(context) == pytest.approx(
        np.zeros(29)
    )
    state.elapsed = 1.5
    assert state._return_waypoint_target(context) == pytest.approx(
        np.full(29, 0.5)
    )
    state.elapsed = 3.75
    assert state._return_waypoint_target(context) == pytest.approx(
        np.full(29, 1.5)
    )
    assert state._total_motion_duration() == pytest.approx(4.5)


@pytest.mark.skipif(
    BimanualButtonPreposeState is None,
    reason="ROS 2 ament_index_python is unavailable",
)
def test_reset_return_contact_loss_continues_with_atomic_reset():
    state = BimanualButtonPreposeState("return_test", 99)
    state.plan = {
        "task": "return_home",
        "request_full_reset": True,
        "goal": np.zeros(29),
    }
    messages = []
    context = SimpleNamespace(
        current_q=np.ones(29),
        seated_arm_target=np.zeros(14),
        seated_model_joint_pos=np.arange(29, dtype=np.float64),
        seated_preserve_arms_on_reset=True,
        seated_reset_requested=False,
        seated_fault_code="tactile_contact_lost",
        bimanual_task_status="running",
        bimanual_task_phase="cartesian_return",
        bimanual_plan_summary={"task": "return_home"},
        get_logger=lambda: SimpleNamespace(
            warning=lambda message: messages.append(message),
            info=lambda message: messages.append(message),
        ),
        request_state=lambda target, trigger: messages.append(
            (target, trigger)
        ),
    )

    state._finish(context, "safety_aborted", hold_current=True)

    assert context.seated_reset_requested
    assert not context.seated_preserve_arms_on_reset
    assert context.bimanual_task_status == "emergency_reset_pending"
    assert context.seated_arm_target == pytest.approx(
        context.seated_model_joint_pos[15:]
    )
    assert context.bimanual_plan_summary["bypassed_arm_motion"]
    assert context.bimanual_plan_summary["reason"] == "tactile_contact_lost"
    assert ("seated_hold", "return_home_safety_aborted") in messages


@pytest.mark.skipif(
    BimanualButtonPreposeState is None,
    reason="ROS 2 ament_index_python is unavailable",
)
def test_reset_return_tactile_timeout_holds_without_atomic_jump():
    state = BimanualButtonPreposeState("return_test", 99)
    state.plan = {
        "task": "return_home",
        "request_full_reset": True,
        "goal": np.zeros(29),
    }
    messages = []
    current = np.arange(29, dtype=np.float64) + 0.5
    context = SimpleNamespace(
        current_q=current,
        seated_arm_target=np.zeros(14),
        seated_model_joint_pos=np.zeros(29),
        seated_preserve_arms_on_reset=True,
        seated_reset_requested=False,
        seated_fault_code="tactile_timeout",
        bimanual_task_status="running",
        bimanual_task_phase="cartesian_return",
        bimanual_plan_summary={"task": "return_home"},
        get_logger=lambda: SimpleNamespace(
            warning=lambda message: messages.append(message),
            info=lambda message: messages.append(message),
        ),
        request_state=lambda target, trigger: messages.append(
            (target, trigger)
        ),
    )

    state._finish(context, "safety_aborted", hold_current=True)

    assert not context.seated_reset_requested
    assert not context.seated_preserve_arms_on_reset
    assert context.bimanual_task_status == "safety_aborted"
    assert context.seated_arm_target == pytest.approx(current[15:])
    assert not context.bimanual_plan_summary["atomic_reset_started"]
    assert ("seated_hold", "return_home_safety_aborted") in messages


@pytest.mark.skipif(
    BimanualButtonPreposeState is None,
    reason="ROS 2 ament_index_python is unavailable",
)
def test_soft_return_completion_preserves_base_without_atomic_reset():
    state = BimanualButtonPreposeState("return_test", 99)
    goal = np.linspace(0.0, 0.28, 29)
    state.plan = {
        "task": "return_home",
        "request_full_reset": False,
        "goal": goal,
    }
    messages = []
    context = SimpleNamespace(
        current_q=np.ones(29),
        seated_arm_target=np.zeros(14),
        seated_model_joint_pos=np.zeros(29),
        seated_preserve_arms_on_reset=False,
        seated_reset_requested=False,
        seated_fault_code="",
        bimanual_task_status="running",
        bimanual_task_phase="cartesian_return",
        bimanual_plan_summary={
            "task": "return_home",
            "reset_mode": "soft",
        },
        get_logger=lambda: SimpleNamespace(
            warning=lambda message: messages.append(message),
            info=lambda message: messages.append(message),
        ),
        request_state=lambda target, trigger: messages.append(
            (target, trigger)
        ),
    )

    state._finish(context, "completed", hold_current=False)

    assert not context.seated_reset_requested
    assert not context.seated_preserve_arms_on_reset
    assert context.seated_arm_target == pytest.approx(goal[15:])
    assert context.bimanual_task_status == "completed"
    assert context.bimanual_plan_summary["reset_mode"] == "soft"
    assert not context.bimanual_plan_summary["base_state_written"]
    assert context.bimanual_plan_summary["return_status"] == "completed"
    assert ("seated_hold", "return_home_completed") in messages


@pytest.mark.skipif(
    SeatedArmCli is None,
    reason="ROS 2 Python interfaces are unavailable",
)
def test_soft_reset_cli_ignores_stale_previous_completion():
    def status(state, task_status, phase="idle"):
        return {
            "reset_count": 1,
            "fault_code": "",
            "cartesian": {"state": state},
            "workcell": {
                "bimanual_task": {
                    "status": task_status,
                    "phase": phase,
                }
            },
        }

    statuses = [
        status("seated_hold", "completed"),
        status("seated_hold", "planned", "waiting"),
        status("bimanual_button_prepose", "running", "cartesian_return"),
        status("seated_hold", "completed"),
    ]
    calls = []

    def decoded_status():
        calls.append(len(calls))
        index = min(len(calls) - 1, len(statuses) - 1)
        return statuses[index]

    response = SimpleNamespace(
        success=True,
        message=(
            "soft reset accepted; arms will return home while the current "
            "base and tactile-balanced lower body are preserved"
        ),
    )
    client = SimpleNamespace(
        wait_for_service=lambda timeout_sec: True,
        call_async=lambda request: object(),
    )
    fake_cli = SimpleNamespace(
        decoded_status=decoded_status,
        soft_reset_client=client,
        _wait=lambda future: response,
    )

    assert SeatedArmCli.soft_reset_and_wait(fake_cli, timeout=1.0)
    assert len(calls) >= 4
