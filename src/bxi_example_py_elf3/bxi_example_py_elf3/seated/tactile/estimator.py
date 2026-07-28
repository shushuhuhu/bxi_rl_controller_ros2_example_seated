"""Distributed tactile filtering and contact-patch estimation."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Mapping, Sequence

import numpy as np


PATCH_NAMES = ("seat_left", "seat_right", "left_foot", "right_foot")


@dataclass
class ContactPatchState:
    name: str
    frame_id: str
    normal_force_n: float
    cop_xyz: np.ndarray
    polygon_xy: np.ndarray
    force_xyz: np.ndarray
    moment_xyz: np.ndarray
    active_cells: int
    cell_count: int
    active: bool
    age_sec: float

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "frame_id": self.frame_id,
            "normal_force_n": float(self.normal_force_n),
            "cop_xyz": self.cop_xyz.tolist(),
            "polygon_xy": self.polygon_xy.tolist(),
            "force_xyz": self.force_xyz.tolist(),
            "moment_xyz": self.moment_xyz.tolist(),
            "active_cells": int(self.active_cells),
            "cell_count": int(self.cell_count),
            "active": bool(self.active),
            "age_sec": float(self.age_sec),
        }


class TactileContactEstimator:
    """Estimate force, CoP and active rectangles from tactile cell arrays."""

    def __init__(self, tactile_config: Mapping):
        self.alpha = float(tactile_config["lowpass_alpha"])
        self.cell_threshold = float(
            tactile_config["cell_force_threshold_n"]
        )
        self.contact_threshold = float(
            tactile_config["contact_force_threshold_n"]
        )
        self.timeout = float(tactile_config["timeout_sec"])
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("tactile.lowpass_alpha must be in (0, 1]")
        if min(self.cell_threshold, self.contact_threshold, self.timeout) <= 0.0:
            raise ValueError("tactile thresholds and timeout must be positive")

        patches = tactile_config["patches"]
        self.patch_config = {name: dict(patches[name]) for name in PATCH_NAMES}
        self.filtered_forces: dict[str, np.ndarray] = {}
        self.latest: dict[str, ContactPatchState] = {}
        self.received_monotonic: dict[str, float] = {}

    def update(
        self,
        name: str,
        forces: Sequence[float],
        positions: Sequence[Sequence[float]],
        normals: Sequence[Sequence[float]],
        frame_id: str,
        *,
        received_monotonic: float | None = None,
    ) -> ContactPatchState:
        if name not in self.patch_config:
            raise ValueError(f"unknown tactile patch: {name}")
        raw = np.asarray(forces, dtype=np.float64)
        position_array = np.asarray(positions, dtype=np.float64)
        normal_array = np.asarray(normals, dtype=np.float64)
        if raw.ndim != 1 or position_array.shape != (raw.size, 3):
            raise ValueError(f"invalid tactile positions for {name}")
        if normal_array.shape != (raw.size, 3):
            raise ValueError(f"invalid tactile normals for {name}")
        if raw.size == 0 or not (
            np.all(np.isfinite(raw))
            and np.all(np.isfinite(position_array))
            and np.all(np.isfinite(normal_array))
        ):
            raise ValueError(f"non-finite or empty tactile data for {name}")

        positive = np.maximum(raw, 0.0)
        previous = self.filtered_forces.get(name)
        if previous is None or previous.shape != positive.shape:
            filtered = positive
        else:
            filtered = self.alpha * positive + (1.0 - self.alpha) * previous
        self.filtered_forces[name] = filtered

        active_mask = filtered >= self.cell_threshold
        active_forces = np.where(active_mask, filtered, 0.0)
        total_force = float(np.sum(active_forces))
        active_count = int(np.count_nonzero(active_mask))
        if total_force > 1e-9:
            cop = np.sum(position_array * active_forces[:, None], axis=0) / total_force
            force_vectors = normal_array * active_forces[:, None]
            resultant_force = np.sum(force_vectors, axis=0)
            resultant_moment = np.sum(
                np.cross(position_array, force_vectors), axis=0
            )
        else:
            cop = np.zeros(3, dtype=np.float64)
            resultant_force = np.zeros(3, dtype=np.float64)
            resultant_moment = np.zeros(3, dtype=np.float64)

        interval = float(self.patch_config[name]["sensor_interval"])
        if active_count:
            active_xy = position_array[active_mask, :2]
            lower = np.min(active_xy, axis=0) - 0.5 * interval
            upper = np.max(active_xy, axis=0) + 0.5 * interval
            polygon = np.asarray(
                [
                    [lower[0], lower[1]],
                    [upper[0], lower[1]],
                    [upper[0], upper[1]],
                    [lower[0], upper[1]],
                ],
                dtype=np.float64,
            )
        else:
            polygon = np.empty((0, 2), dtype=np.float64)

        now = time.monotonic() if received_monotonic is None else float(
            received_monotonic
        )
        state = ContactPatchState(
            name=name,
            frame_id=str(frame_id),
            normal_force_n=total_force,
            cop_xyz=cop,
            polygon_xy=polygon,
            force_xyz=resultant_force,
            moment_xyz=resultant_moment,
            active_cells=active_count,
            cell_count=int(raw.size),
            active=total_force >= self.contact_threshold and active_count > 0,
            age_sec=0.0,
        )
        self.latest[name] = state
        self.received_monotonic[name] = now
        return state

    def snapshot(self, now_monotonic: float | None = None) -> dict:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        patches = {}
        ages = []
        contacts_valid = True
        for name in PATCH_NAMES:
            state = self.latest.get(name)
            if state is None:
                contacts_valid = False
                patches[name] = {
                    "name": name,
                    "active": False,
                    "received": False,
                    "age_sec": float("inf"),
                }
                continue
            age = max(0.0, now - self.received_monotonic[name])
            state.age_sec = age
            patch_dict = state.as_dict()
            patch_dict["received"] = True
            patch_dict["stale"] = age > self.timeout
            patches[name] = patch_dict
            ages.append(age)
            contacts_valid = contacts_valid and state.active and age <= self.timeout

        seat_force = sum(
            float(patches[name].get("normal_force_n", 0.0))
            for name in ("seat_left", "seat_right")
        )
        seat_cop = np.zeros(2, dtype=np.float64)
        if seat_force > 1e-9:
            for name in ("seat_left", "seat_right"):
                patch = patches[name]
                force = float(patch.get("normal_force_n", 0.0))
                local_cop = np.asarray(patch.get("cop_xyz", [0.0, 0.0, 0.0]))[:2]
                origin = np.asarray(
                    self.patch_config[name]["site_position"], dtype=np.float64
                )[:2]
                seat_cop += force * (origin + local_cop) / seat_force

        left_force = float(patches["seat_left"].get("normal_force_n", 0.0))
        left_ratio = left_force / seat_force if seat_force > 1e-9 else 0.5
        margins = []
        for name, patch in patches.items():
            polygon = np.asarray(patch.get("polygon_xy", []), dtype=np.float64)
            cop = np.asarray(patch.get("cop_xyz", [0.0, 0.0, 0.0]))[:2]
            if polygon.shape == (4, 2) and bool(patch.get("active", False)):
                lower = np.min(polygon, axis=0)
                upper = np.max(polygon, axis=0)
                margins.append(float(np.min(np.r_[cop - lower, upper - cop])))

        return {
            "stamp_monotonic": now,
            "contacts_valid": bool(contacts_valid),
            "sensor_age_sec": max(ages) if ages else float("inf"),
            "seat_cop_xy": seat_cop.tolist(),
            "seat_left_load_ratio": float(left_ratio),
            "support_margin_m": min(margins) if margins else float("-inf"),
            "patches": patches,
        }
