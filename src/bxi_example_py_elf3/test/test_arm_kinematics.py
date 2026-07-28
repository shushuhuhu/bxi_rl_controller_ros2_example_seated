import os

import numpy as np
import pytest

from bxi_example_py_elf3.seated.arms.kinematics import (
    Elf3ArmKinematics,
    minimum_jerk_position,
)


PACKAGE_ROOT = os.path.dirname(os.path.dirname(__file__))
BASE_MODEL = os.path.join(
    PACKAGE_ROOT,
    "data",
    "mujoco_simulation",
    "elf3_hand.xml",
)
BASE_POSITION = np.array([0.0, 0.0, 0.7555])
TABLE_FRONT_X = 0.44
TABLE_SURFACE_Z = 0.70
HAND_RADIUS = 0.05
TABLE_CLEARANCE = 0.03


def test_button_prepose_ik_is_symmetric_and_within_tolerance():
    kinematics = Elf3ArmKinematics(BASE_MODEL)
    results = {}
    for side, y_sign in (("left", 1.0), ("right", -1.0)):
        lift_target = np.array([0.36, y_sign * 0.20, 0.85]) - BASE_POSITION
        goal_target = np.array([0.58, y_sign * 0.28, 0.862]) - BASE_POSITION
        lift = kinematics.solve_position(side, lift_target, np.zeros(7))
        goal = kinematics.solve_position(
            side,
            goal_target,
            lift.joint_positions,
            reference=lift.joint_positions,
        )
        assert lift.converged
        assert goal.converged
        assert lift.position_error <= 0.005
        assert goal.position_error <= 0.005
        low, high = kinematics.joint_limits[side]
        assert np.all(goal.joint_positions >= low)
        assert np.all(goal.joint_positions <= high)
        results[side] = (lift, goal)

    left_goal = results["left"][1].joint_positions
    right_goal = results["right"][1].joint_positions
    assert right_goal[[0, 3, 5]] == pytest.approx(left_goal[[0, 3, 5]])
    assert right_goal[[1, 2, 4, 6]] == pytest.approx(
        -left_goal[[1, 2, 4, 6]]
    )


def test_two_stage_button_path_clears_table():
    kinematics = Elf3ArmKinematics(BASE_MODEL)
    for side, y_sign in (("left", 1.0), ("right", -1.0)):
        start = np.zeros(7)
        lift = kinematics.solve_position(
            side,
            np.array([0.36, y_sign * 0.20, 0.85]) - BASE_POSITION,
            start,
        )
        goal = kinematics.solve_position(
            side,
            np.array([0.58, y_sign * 0.28, 0.862]) - BASE_POSITION,
            lift.joint_positions,
            reference=lift.joint_positions,
        )
        for segment_start, segment_goal in (
            (start, lift.joint_positions),
            (lift.joint_positions, goal.joint_positions),
        ):
            for elapsed in np.linspace(0.0, 1.0, 101):
                q = minimum_jerk_position(
                    segment_start,
                    segment_goal,
                    elapsed,
                    1.0,
                )
                world_position = (
                    kinematics.forward_position(side, q) + BASE_POSITION
                )
                reaches_table = (
                    world_position[0] + HAND_RADIUS >= TABLE_FRONT_X
                )
                clears_table = (
                    world_position[2] - HAND_RADIUS
                    >= TABLE_SURFACE_Z + TABLE_CLEARANCE
                )
                assert not reaches_table or clears_table


def test_minimum_jerk_has_exact_endpoints_and_midpoint():
    start = np.array([-1.0, 2.0])
    goal = np.array([3.0, -2.0])
    assert minimum_jerk_position(start, goal, 0.0, 2.0) == pytest.approx(start)
    assert minimum_jerk_position(start, goal, 1.0, 2.0) == pytest.approx(
        (start + goal) / 2.0
    )
    assert minimum_jerk_position(start, goal, 2.0, 2.0) == pytest.approx(goal)
    assert minimum_jerk_position(start, goal, 3.0, 2.0) == pytest.approx(goal)
