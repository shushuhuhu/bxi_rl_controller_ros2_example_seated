"""Pure seated reset-gating helpers shared by the controller and unit tests."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping


LATCHED_SUPPORT_FAULTS = frozenset(
    {
        "tactile_timeout",
        "tactile_contact_lost",
        "support_margin",
        "reset_contact_timeout",
    }
)


def reset_contact_ready(
    balance: Mapping,
    lower_body_error: float,
    lower_body_error_limit: float,
    tilt_rad: float,
    tilt_limit_rad: float,
) -> bool:
    """Return true only when every reset release condition is satisfied."""

    values = (
        float(lower_body_error),
        float(lower_body_error_limit),
        float(tilt_rad),
        float(tilt_limit_rad),
    )
    return bool(
        all(math.isfinite(value) for value in values)
        and bool(balance.get("contacts_valid", False))
        and str(balance.get("qp_status", ""))
        in ("solved", "solved_inaccurate")
        and values[0] <= values[1]
        and abs(values[2]) <= values[3]
    )


@dataclass
class ResetContactGate:
    """Track continuous readiness and an absolute contact-establishment timeout."""

    stable_sec: float
    timeout_sec: float
    started_at: float
    valid_since: float | None = None

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.stable_sec)
            or not math.isfinite(self.timeout_sec)
            or self.stable_sec <= 0.0
            or self.timeout_sec <= self.stable_sec
        ):
            raise ValueError(
                "reset contact gate requires 0 < stable_sec < timeout_sec"
            )

    def update(self, now: float, ready: bool) -> str:
        if not math.isfinite(now) or now < self.started_at:
            raise ValueError("reset contact gate received invalid time")
        if ready:
            if self.valid_since is None:
                self.valid_since = now
            if now - self.valid_since >= self.stable_sec:
                return "ready"
        else:
            self.valid_since = None
        if now - self.started_at >= self.timeout_sec:
            return "timeout"
        return "waiting"


def qp_ramp_scale(now: float, started_at: float | None, duration: float) -> float:
    """Clamp a reset QP output ramp to [0, 1]."""

    if started_at is None:
        return 0.0
    if not all(math.isfinite(value) for value in (now, started_at, duration)):
        raise ValueError("QP ramp received a non-finite value")
    if duration <= 0.0:
        return 1.0
    return min(1.0, max(0.0, (now - started_at) / duration))
