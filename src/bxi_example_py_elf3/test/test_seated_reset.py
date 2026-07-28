import math

import pytest

from bxi_example_py_elf3.seated.reset import (
    LATCHED_SUPPORT_FAULTS,
    ResetContactGate,
    qp_ramp_scale,
    reset_contact_ready,
)


def test_reset_contact_ready_requires_all_release_conditions():
    solved = {"contacts_valid": True, "qp_status": "solved"}
    assert reset_contact_ready(solved, 0.01, 0.08, 0.02, 0.10)
    assert not reset_contact_ready(
        {"contacts_valid": False, "qp_status": "solved"},
        0.01,
        0.08,
        0.02,
        0.10,
    )
    assert not reset_contact_ready(
        {"contacts_valid": True, "qp_status": "contacts_invalid"},
        0.01,
        0.08,
        0.02,
        0.10,
    )
    assert not reset_contact_ready(solved, 0.09, 0.08, 0.02, 0.10)
    assert not reset_contact_ready(solved, 0.01, 0.08, 0.11, 0.10)
    assert not reset_contact_ready(
        solved, float("nan"), 0.08, 0.02, 0.10
    )


def test_reset_gate_requires_half_second_continuous_readiness():
    gate = ResetContactGate(0.5, 10.0, started_at=5.0)
    assert gate.update(5.0, True) == "waiting"
    assert gate.update(5.3, True) == "waiting"
    assert gate.update(5.4, False) == "waiting"
    assert gate.update(5.5, True) == "waiting"
    assert gate.update(6.0, True) == "ready"


def test_reset_gate_times_out_instead_of_releasing_pd_hold():
    gate = ResetContactGate(0.5, 10.0, started_at=20.0)
    assert gate.update(29.99, False) == "waiting"
    assert gate.update(30.0, False) == "timeout"


def test_qp_ramp_is_frozen_then_smoothly_clamped():
    assert qp_ramp_scale(10.0, None, 0.5) == 0.0
    assert qp_ramp_scale(10.0, 10.0, 0.5) == 0.0
    assert qp_ramp_scale(10.25, 10.0, 0.5) == pytest.approx(0.5)
    assert qp_ramp_scale(10.5, 10.0, 0.5) == 1.0
    assert qp_ramp_scale(12.0, 10.0, 0.5) == 1.0
    with pytest.raises(ValueError):
        qp_ramp_scale(math.inf, 10.0, 0.5)


def test_support_contact_faults_remain_latched_until_reset():
    assert {
        "tactile_timeout",
        "tactile_contact_lost",
        "support_margin",
        "reset_contact_timeout",
    }.issubset(LATCHED_SUPPORT_FAULTS)
