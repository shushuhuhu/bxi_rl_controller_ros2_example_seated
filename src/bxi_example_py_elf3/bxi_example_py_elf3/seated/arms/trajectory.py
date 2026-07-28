"""Globally smooth interpolation of collision-checked arm joint waypoints."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.interpolate import make_interp_spline


@dataclass(frozen=True)
class JointTrajectorySample:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    path_position: float


class SmoothJointTrajectory:
    """Fifth-order B-spline path with one global minimum-jerk clock.

    The old controller restarted a minimum-jerk profile between every pair of
    5 mm Cartesian waypoints.  That forced velocity and acceleration to zero
    repeatedly.  This class first constructs one continuous geometric path
    through all joint waypoints, then applies the time law once over the whole
    motion.
    """

    def __init__(self, waypoints: Sequence[Sequence[float]], duration: float):
        values = np.asarray(waypoints, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
            raise ValueError("joint trajectory requires at least two waypoints")
        if not np.all(np.isfinite(values)):
            raise ValueError("joint trajectory waypoints must be finite")
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("joint trajectory duration must be positive")

        self.waypoints = values.copy()
        self.duration = float(duration)
        self.path_waypoints = np.linspace(0.0, 1.0, values.shape[0])
        if values.shape[0] >= 6:
            self.degree = 5
        elif values.shape[0] >= 4:
            self.degree = 3
        else:
            self.degree = values.shape[0] - 1
        self._spline = make_interp_spline(
            self.path_waypoints,
            self.waypoints,
            k=self.degree,
            axis=0,
        )
        self._first_derivative = self._spline.derivative(1)
        self._second_derivative = (
            self._spline.derivative(2) if self.degree >= 2 else None
        )

    def sample(self, elapsed: float) -> JointTrajectorySample:
        if not math.isfinite(elapsed):
            raise ValueError("trajectory sample time must be finite")
        normalized = float(np.clip(elapsed / self.duration, 0.0, 1.0))
        path_position, path_velocity, path_acceleration = self._time_law(
            normalized
        )
        position = np.asarray(self._spline(path_position), dtype=np.float64)
        path_first = np.asarray(
            self._first_derivative(path_position), dtype=np.float64
        )
        if self._second_derivative is None:
            path_second = np.zeros_like(position)
        else:
            path_second = np.asarray(
                self._second_derivative(path_position), dtype=np.float64
            )
        velocity = path_first * path_velocity
        acceleration = (
            path_second * path_velocity * path_velocity
            + path_first * path_acceleration
        )

        if normalized <= 0.0:
            position = self.waypoints[0].copy()
            velocity.fill(0.0)
            acceleration.fill(0.0)
        elif normalized >= 1.0:
            position = self.waypoints[-1].copy()
            velocity.fill(0.0)
            acceleration.fill(0.0)
        return JointTrajectorySample(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            path_position=path_position,
        )

    def sample_path(self, path_position: float) -> np.ndarray:
        if not math.isfinite(path_position):
            raise ValueError("path position must be finite")
        clipped = float(np.clip(path_position, 0.0, 1.0))
        if clipped <= 0.0:
            return self.waypoints[0].copy()
        if clipped >= 1.0:
            return self.waypoints[-1].copy()
        return np.asarray(self._spline(clipped), dtype=np.float64)

    def _time_law(self, normalized: float) -> tuple[float, float, float]:
        u = float(np.clip(normalized, 0.0, 1.0))
        path_position = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        path_velocity = (
            30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4
        ) / self.duration
        path_acceleration = (
            60.0 * u - 180.0 * u**2 + 120.0 * u**3
        ) / (self.duration * self.duration)
        return path_position, path_velocity, path_acceleration
