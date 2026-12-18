"""Tests for Gate Taxonomy (A-G) structural blocking enforcement."""

from __future__ import annotations

import pytest

from option_kernel.core.gates import GateClass, GateEngine, GateOutcome, GateStage, GateVerdict


@pytest.mark.parametrize(
    "gate_class",
    [GateClass.D, GateClass.E, GateClass.F, GateClass.G],
)
def test_non_blocking_classes_cannot_synchronously_block_orders(gate_class: GateClass) -> None:
    engine = GateEngine()
    verdict = GateVerdict(
        gate_name="misbehaving_gate",
        gate_class=gate_class,
        outcome=GateOutcome.BLOCK,
        reason="attempted unauthorized synchronous reject",
    )

    summary = engine.evaluate([verdict])

    assert summary.approved is True
    assert summary.blocking_reasons == ()
    assert len(summary.contract_violations) == 1
    assert summary.verdicts[0].outcome == GateOutcome.WARN
    assert summary.verdicts[0].contract_violation is True


def test_class_c_only_blocks_when_broker_does_not_enforce() -> None:
    engine = GateEngine()
    broker_enforced = GateVerdict(
        gate_name="broker_option_level",
        gate_class=GateClass.C,
        outcome=GateOutcome.BLOCK,
        reason="broker already rejects level 1 short spreads",
        broker_enforced=True,
    )
    broker_unenforced = GateVerdict(
        gate_name="local_pdt_guard",
        gate_class=GateClass.C,
        outcome=GateOutcome.BLOCK,
        reason="would trigger PDT flag",
        broker_enforced=False,
    )

    summary_enforced = engine.evaluate([broker_enforced])
    assert summary_enforced.approved is True
    assert len(summary_enforced.contract_violations) == 1

    summary_unenforced = engine.evaluate([broker_unenforced])
    assert summary_unenforced.approved is False
    assert len(summary_unenforced.blocking_reasons) == 1


@pytest.mark.parametrize("gate_class", [GateClass.A, GateClass.B])
def test_class_a_and_b_hard_block_orders(gate_class: GateClass) -> None:
    engine = GateEngine()
    verdict = GateVerdict(
        gate_name="hard_invariant",
        gate_class=gate_class,
        outcome=GateOutcome.BLOCK,
        reason="safety invariant violated",
    )

    summary = engine.evaluate([verdict])

    assert summary.approved is False
    assert summary.contract_violations == ()
    assert len(summary.blocking_reasons) == 1


def test_stage_ownership_does_not_confer_blocking_authority() -> None:
    assert {gate: gate.stage for gate in GateClass} == {
        GateClass.A: GateStage.ACCOUNT_RISK,
        GateClass.B: GateStage.EXECUTION_SAFETY,
        GateClass.C: GateStage.EXECUTION_SAFETY,
        GateClass.D: GateStage.DATA_READY,
        GateClass.E: GateStage.STRATEGY_SELECT,
        GateClass.F: GateStage.STRATEGY_SELECT,
        GateClass.G: None,
    }
    for enforced in (False, True):
        allowed = (
            {GateClass.A, GateClass.B} if enforced else {GateClass.A, GateClass.B, GateClass.C}
        )
        assert {
            gate for gate in GateClass if gate.may_synchronously_block(broker_enforced=enforced)
        } == allowed
