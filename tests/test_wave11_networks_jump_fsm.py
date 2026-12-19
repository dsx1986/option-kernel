"""Synthetic unit tests for Wave 11: spot_jump, inventory_fsm, clustering, correlation_network."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

import option_kernel
from option_kernel.core.clustering import (
    ClusteringStatus,
    build_correlation_tree,
    correlation_distance,
)
from option_kernel.core.correlation_network import (
    CorrelationNetworkStatus,
    NetworkEdge,
    betweenness_centrality,
    book_correlation_network,
    canonical_edge_key,
    closeness_centrality,
    degree_centrality,
    minimum_spanning_tree,
    price_contagion,
    shock_diffusion,
)
from option_kernel.core.inventory_fsm import (
    InvalidInventoryFsmTransition,
    InventoryFsmEvent,
    InventoryFsmState,
    allowed_transitions,
    apply_transition,
    is_auto_merge_due,
    is_escalated,
)
from option_kernel.core.spot_jump import (
    SpotJumpDirection,
    SpotJumpSeverity,
    SpotJumpStatus,
    SpotJumpThresholds,
    SpotPriceSample,
    evaluate_intraday_spot_jump,
    evaluate_intraday_spot_jump_batch,
)


@dataclass(frozen=True, slots=True)
class _StubModel:
    is_ok: bool
    symbols: tuple[str, ...]
    pairwise: dict[tuple[str, str], float]
    source_hash: str | None = "stub-hash"
    fit_cutoff_exclusive: str | None = "2025-06-01"


def test_spot_jump_single_and_batch_triggers() -> None:
    now = datetime(2025, 5, 1, 15, 0, tzinfo=UTC)
    strong = evaluate_intraday_spot_jump(
        sample=SpotPriceSample(
            symbol="AAA", price=102.5, reference_price=100.0, observed_at_utc=now
        )
    )
    assert strong.status is SpotJumpStatus.OK
    assert strong.severity is SpotJumpSeverity.STRONG
    assert strong.direction is SpotJumpDirection.UP

    batch = evaluate_intraday_spot_jump_batch(
        samples=[
            SpotPriceSample(symbol="AAA", price=100.5, reference_price=100.0, observed_at_utc=now),
            SpotPriceSample(symbol="BBB", price=94.0, reference_price=100.0, observed_at_utc=now),
            SpotPriceSample(symbol="BAD", price=-1.0, reference_price=100.0, observed_at_utc=now),
        ]
    )
    assert batch.status is SpotJumpStatus.OK
    assert batch.should_recompute_stress is True
    assert batch.worst_severity is SpotJumpSeverity.CRITICAL
    assert batch.worst_symbol == "BBB"
    assert batch.invalid_count == 1

    disabled = evaluate_intraday_spot_jump_batch(
        samples=[
            SpotPriceSample(symbol="AAA", price=120.0, reference_price=100.0, observed_at_utc=now)
        ],
        thresholds=SpotJumpThresholds(enabled=False),
    )
    assert disabled.status is SpotJumpStatus.DISABLED
    assert disabled.should_recompute_stress is False


def test_inventory_fsm_lifecycle_and_timeouts() -> None:
    t0 = datetime(2025, 5, 1, 14, 0, tzinfo=UTC)
    tr1 = apply_transition(
        InventoryFsmState.PENDING_DELIVERY,
        InventoryFsmEvent(action="delivery_observed", actor="broker", occurred_at=t0),
    )
    assert tr1.to_state is InventoryFsmState.DELIVERED_AWAITING_ACK
    assert "ack_keep" in allowed_transitions(tr1.to_state)
    assert is_escalated(
        state=tr1.to_state,
        entered_at=t0,
        timeout_seconds=600,
        now=t0 + timedelta(seconds=601),
    )

    tr2 = apply_transition(
        tr1.to_state,
        InventoryFsmEvent(action="ack_keep", actor="ops", occurred_at=t0),
    )
    assert is_auto_merge_due(
        state=tr2.to_state,
        entered_at=t0,
        auto_merge_seconds=300,
        now=t0 + timedelta(seconds=300),
    )
    tr3 = apply_transition(
        tr2.to_state,
        InventoryFsmEvent(action="auto_merge", occurred_at=t0),
    )
    assert tr3.to_state is InventoryFsmState.MERGED_INTO_INVENTORY
    assert tr3.as_dict()["to_state"] == "MERGED_INTO_INVENTORY"
    with pytest.raises(InvalidInventoryFsmTransition):
        apply_transition(tr3.to_state, InventoryFsmEvent(action="ack_exit"))


def test_clustering_and_correlation_network_centralities() -> None:
    symbols = ("AAA", "BBB", "CCC", "DDD")
    matrix = (
        (1.0, 0.9, 0.2, 0.1),
        (0.9, 1.0, 0.2, 0.1),
        (0.2, 0.2, 1.0, 0.85),
        (0.1, 0.1, 0.85, 1.0),
    )
    assert math.isclose(correlation_distance(1.0), 0.0)
    assert math.isclose(correlation_distance(1.05), 0.0)
    tree = build_correlation_tree(symbols, matrix)
    assert tree.status is ClusteringStatus.OK
    assert len(tree.quasi_diagonal_order()) == 4
    groups = tree.groups_at_count(2)
    assert len(groups) == 2
    assert set(groups[0]) | set(groups[1]) == {0, 1, 2, 3}
    assert tree.to_payload()["status"] == "ok"

    # Closed-form check: path A-B-C-D has betweenness (0, 2/3, 2/3, 0).
    path_edges = (
        NetworkEdge("A", "B", 0.8, 0.316),
        NetworkEdge("B", "C", 0.7, 0.387),
        NetworkEdge("C", "D", 0.8, 0.316),
    )
    bw = betweenness_centrality(("A", "B", "C", "D"), path_edges)
    assert math.isclose(bw["A"], 0.0)
    assert math.isclose(bw["B"], 2.0 / 3.0)
    assert math.isclose(bw["C"], 2.0 / 3.0)
    assert math.isclose(bw["D"], 0.0)
    cl = closeness_centrality(("A", "B", "C", "D"), path_edges)
    assert cl["B"] > cl["A"]
    assert canonical_edge_key("Z", "A") == "A|Z"

    pairwise = {
        ("AAA", "BBB"): 0.85,
        ("AAA", "CCC"): 0.70,
        ("BBB", "DDD"): 0.65,
    }
    mst = minimum_spanning_tree(symbols, pairwise)
    assert len(mst) == 3
    deg = degree_centrality(symbols, mst)
    assert deg["AAA"] > 0.0

    diff = shock_diffusion(symbols, pairwise, source="AAA")
    assert diff.n_impacted >= 2
    contagion = price_contagion(diff, {"AAA": 100_000.0, "BBB": 80_000.0, "CCC": 50_000.0})
    assert contagion.total_pnl < contagion.direct_pnl < 0.0

    reading = book_correlation_network(
        _StubModel(is_ok=True, symbols=symbols, pairwise=pairwise),
        {"AAA": 100_000.0, "BBB": 80_000.0, "CCC": 50_000.0, "DDD": 20_000.0},
    )
    assert reading.status is CorrelationNetworkStatus.OK
    assert reading.worst is not None and reading.worst.total_pnl < 0.0
    assert reading.to_payload()["edge_count"] == 3
    assert option_kernel.__version__
