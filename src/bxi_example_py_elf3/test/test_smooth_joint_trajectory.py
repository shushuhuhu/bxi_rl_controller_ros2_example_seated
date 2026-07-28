import numpy as np
import pytest

from bxi_example_py_elf3.seated.arms.trajectory import (
    SmoothJointTrajectory,
)


def _elapsed_for_path_position(trajectory, target):
    """Invert the monotonic minimum-jerk clock by bisection."""

    low = 0.0
    high = trajectory.duration
    for _ in range(60):
        middle = 0.5 * (low + high)
        if trajectory.sample(middle).path_position < target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def test_global_trajectory_has_exact_stationary_endpoints():
    waypoints = np.column_stack(
        (
            np.linspace(0.0, 0.8, 9),
            np.linspace(0.0, -0.4, 9),
        )
    )
    trajectory = SmoothJointTrajectory(waypoints, 4.0)

    start = trajectory.sample(0.0)
    finish = trajectory.sample(4.0)
    assert start.position == pytest.approx(waypoints[0])
    assert finish.position == pytest.approx(waypoints[-1])
    assert start.velocity == pytest.approx(np.zeros(2), abs=1e-12)
    assert finish.velocity == pytest.approx(np.zeros(2), abs=1e-12)
    assert start.acceleration == pytest.approx(np.zeros(2), abs=1e-12)
    assert finish.acceleration == pytest.approx(np.zeros(2), abs=1e-12)


def test_global_trajectory_does_not_stop_at_cartesian_ik_waypoints():
    waypoints = np.column_stack(
        (
            np.linspace(0.0, 0.8, 9),
            np.linspace(0.0, -0.4, 9),
        )
    )
    trajectory = SmoothJointTrajectory(waypoints, 4.0)

    for path_position in trajectory.path_waypoints[1:-1]:
        elapsed = _elapsed_for_path_position(trajectory, path_position)
        sample = trajectory.sample(elapsed)
        assert sample.position == pytest.approx(
            trajectory.sample_path(path_position), abs=1e-10
        )
        assert np.linalg.norm(sample.velocity) > 0.05


def test_global_trajectory_position_velocity_and_acceleration_are_continuous():
    path = np.linspace(0.0, 1.0, 11)
    waypoints = np.column_stack(
        (
            0.4 * path,
            -0.25 * path + 0.02 * np.sin(np.pi * path),
            0.08 * np.sin(0.5 * np.pi * path),
        )
    )
    trajectory = SmoothJointTrajectory(waypoints, 4.0)
    times = np.linspace(0.0, 4.0, 4001)
    samples = [trajectory.sample(value) for value in times]
    position = np.asarray([sample.position for sample in samples])
    velocity = np.asarray([sample.velocity for sample in samples])
    acceleration = np.asarray([sample.acceleration for sample in samples])
    dt = times[1] - times[0]

    assert np.max(
        np.abs(np.diff(position, axis=0) / dt - velocity[:-1])
    ) < 5e-3
    assert np.max(
        np.abs(np.diff(velocity, axis=0) / dt - acceleration[:-1])
    ) < 2e-2
