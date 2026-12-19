"""Correlation-network topology and synchronous shock-diffusion contagion risk.

Pure Python (zero graph-library dependency):
- Prim's minimum spanning tree (MST) over ``core.clustering.correlation_distance``
- Degree, Brandes hop-unweighted betweenness, and Wasserman-Faust closeness
- Bounded synchronous shock diffusion across edges above ``contagion_threshold``
- First-order dollar-delta contagion P&L attribution per shock source
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol

from option_kernel.core.clustering import correlation_distance

MIN_NETWORK_SYMBOLS: Final[int] = 3
DEFAULT_SHOCK_MAGNITUDE: Final[float] = -0.10
DEFAULT_CONTAGION_THRESHOLD: Final[float] = 0.5
DEFAULT_ATTENUATION: Final[float] = 0.5
DEFAULT_MAX_ROUNDS: Final[int] = 5
PAYLOAD_EDGE_LIMIT: Final[int] = 12
EDGE_KEY_SEPARATOR: Final[str] = "|"


def canonical_edge_key(symbol_a: str, symbol_b: str) -> str:
    """Order-independent canonical string key for an undirected MST edge."""
    first, second = sorted((symbol_a, symbol_b))
    return f"{first}{EDGE_KEY_SEPARATOR}{second}"


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


class CorrelationModelLike(Protocol):
    """Minimal correlation-model interface required for network diagnostics."""

    @property
    def is_ok(self) -> bool: ...

    @property
    def symbols(self) -> tuple[str, ...]: ...

    @property
    def pairwise(self) -> Mapping[tuple[str, str], float]: ...

    @property
    def source_hash(self) -> str | None: ...

    @property
    def fit_cutoff_exclusive(self) -> str | None: ...


class CorrelationNetworkStatus(StrEnum):
    """Typed outcome for correlation-network analysis."""

    OK = "ok"
    MODEL_UNAVAILABLE = "model_unavailable"
    INSUFFICIENT_SYMBOLS = "insufficient_symbols"
    EXPOSURES_MISSING = "exposures_missing"


@dataclass(frozen=True, slots=True)
class NetworkEdge:
    """One minimum-spanning-tree edge carrying correlation and metric distance."""

    symbol_a: str
    symbol_b: str
    correlation: float
    distance: float


@dataclass(frozen=True, slots=True)
class DiffusionParams:
    """Parameters governing bounded synchronous shock diffusion."""

    shock_magnitude: float = DEFAULT_SHOCK_MAGNITUDE
    contagion_threshold: float = DEFAULT_CONTAGION_THRESHOLD
    attenuation: float = DEFAULT_ATTENUATION
    max_rounds: int = DEFAULT_MAX_ROUNDS

    def to_payload(self) -> dict[str, object]:
        return {
            "shock_magnitude": self.shock_magnitude,
            "contagion_threshold": self.contagion_threshold,
            "attenuation": self.attenuation,
            "max_rounds": self.max_rounds,
        }


DEFAULT_DIFFUSION_PARAMS: Final[DiffusionParams] = DiffusionParams()


@dataclass(frozen=True, slots=True)
class ShockDiffusion:
    """Fractional shock impacts per symbol after bounded synchronous diffusion."""

    source: str
    impacts: Mapping[str, float]
    rounds: int

    @property
    def n_impacted(self) -> int:
        return sum(1 for value in self.impacts.values() if value != 0.0)


@dataclass(frozen=True, slots=True)
class ContagionReading:
    """Single-name shock priced through portfolio first-order dollar deltas."""

    source: str
    direct_pnl: float
    total_pnl: float
    n_impacted: int
    rounds: int

    @property
    def contagion_ratio(self) -> float | None:
        if self.direct_pnl == 0.0:
            return None
        return (self.direct_pnl - self.total_pnl) / abs(self.direct_pnl)


@dataclass(frozen=True, slots=True)
class CorrelationNetworkReading:
    """MST topology, centralities, and worst single-name contagion reading."""

    status: CorrelationNetworkStatus
    symbols: tuple[str, ...]
    edges: tuple[NetworkEdge, ...]
    centrality: Mapping[str, float]
    hub_symbol: str | None
    hub_centrality: float | None
    betweenness: Mapping[str, float]
    closeness: Mapping[str, float]
    bridge_symbol: str | None
    bridge_betweenness: float | None
    worst: ContagionReading | None
    per_source: tuple[ContagionReading, ...]
    params: DiffusionParams
    source_hash: str | None
    fit_cutoff_exclusive: str | None

    def to_payload(self) -> dict[str, object]:
        edges = sorted(self.edges, key=lambda e: (-e.correlation, e.symbol_a))
        return {
            "status": str(self.status),
            "symbols": list(self.symbols),
            "edge_count": len(self.edges),
            "edges": [
                {"a": edge.symbol_a, "b": edge.symbol_b, "rho": round(edge.correlation, 6)}
                for edge in edges[:PAYLOAD_EDGE_LIMIT]
            ],
            "centrality": {k: round(v, 6) for k, v in sorted(self.centrality.items())},
            "betweenness": {k: round(v, 6) for k, v in sorted(self.betweenness.items())},
            "closeness": {k: round(v, 6) for k, v in sorted(self.closeness.items())},
            "tree_edges": [
                canonical_edge_key(edge.symbol_a, edge.symbol_b)
                for edge in sorted(
                    self.edges, key=lambda e: canonical_edge_key(e.symbol_a, e.symbol_b)
                )
            ],
            "hub_symbol": self.hub_symbol,
            "hub_centrality": (
                round(self.hub_centrality, 6) if self.hub_centrality is not None else None
            ),
            "worst_source": self.worst.source if self.worst else None,
            "worst_direct_pnl": round(self.worst.direct_pnl, 4) if self.worst else None,
            "worst_total_pnl": round(self.worst.total_pnl, 4) if self.worst else None,
            "worst_contagion_ratio": (
                round(self.worst.contagion_ratio, 6)
                if self.worst and self.worst.contagion_ratio is not None
                else None
            ),
            "worst_n_impacted": self.worst.n_impacted if self.worst else None,
            "worst_rounds": self.worst.rounds if self.worst else None,
            "bridge_symbol": self.bridge_symbol,
            "bridge_betweenness": (
                round(self.bridge_betweenness, 6) if self.bridge_betweenness is not None else None
            ),
            "params": self.params.to_payload(),
            "source_hash": self.source_hash,
            "fit_cutoff_exclusive": self.fit_cutoff_exclusive,
        }


def _unavailable(
    status: CorrelationNetworkStatus,
    *,
    symbols: Sequence[str],
    params: DiffusionParams,
    model: CorrelationModelLike | None,
) -> CorrelationNetworkReading:
    return CorrelationNetworkReading(
        status=status,
        symbols=tuple(symbols),
        edges=(),
        centrality={},
        betweenness={},
        closeness={},
        hub_symbol=None,
        hub_centrality=None,
        bridge_symbol=None,
        bridge_betweenness=None,
        worst=None,
        per_source=(),
        params=params,
        source_hash=model.source_hash if model is not None else None,
        fit_cutoff_exclusive=model.fit_cutoff_exclusive if model is not None else None,
    )


def minimum_spanning_tree(
    symbols: Sequence[str],
    correlation: Mapping[tuple[str, str], float],
) -> tuple[NetworkEdge, ...]:
    """Prim's algorithm over correlation distance with deterministic tie-breaks."""
    names = list(symbols)
    if len(names) < 2:
        return ()

    def rho(a: str, b: str) -> float:
        value = correlation.get((a, b))
        if value is None:
            value = correlation.get((b, a), 0.0)
        return max(-1.0, min(1.0, value))

    in_tree = {names[0]}
    edges: list[NetworkEdge] = []
    while len(in_tree) < len(names):
        best: tuple[float, str, str] | None = None
        for a in sorted(in_tree):
            for b in names:
                if b in in_tree:
                    continue
                candidate = (correlation_distance(rho(a, b)), a, b)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            break
        distance, a, b = best
        in_tree.add(b)
        edges.append(NetworkEdge(symbol_a=a, symbol_b=b, correlation=rho(a, b), distance=distance))
    return tuple(edges)


def degree_centrality(
    symbols: Sequence[str],
    edges: Sequence[NetworkEdge],
) -> dict[str, float]:
    """Normalized MST degree centrality over ``n - 1``."""
    degree = dict.fromkeys(symbols, 0)
    for edge in edges:
        degree[edge.symbol_a] += 1
        degree[edge.symbol_b] += 1
    denominator = max(1, len(symbols) - 1)
    return {symbol: degree[symbol] / denominator for symbol in symbols}


def _tree_adjacency(
    symbols: Sequence[str],
    edges: Sequence[NetworkEdge],
) -> dict[str, list[str]]:
    known = set(symbols)
    adjacency: dict[str, list[str]] = {symbol: [] for symbol in symbols}
    for edge in edges:
        if edge.symbol_a not in known or edge.symbol_b not in known:
            continue
        if edge.symbol_b not in adjacency[edge.symbol_a]:
            adjacency[edge.symbol_a].append(edge.symbol_b)
        if edge.symbol_a not in adjacency[edge.symbol_b]:
            adjacency[edge.symbol_b].append(edge.symbol_a)
    return adjacency


def _shortest_paths(
    source: str,
    names: Sequence[str],
    adjacency: Mapping[str, Sequence[str]],
) -> tuple[list[str], dict[str, list[str]], dict[str, float], dict[str, int]]:
    order: list[str] = []
    predecessors: dict[str, list[str]] = {name: [] for name in names}
    counts = dict.fromkeys(names, 0.0)
    counts[source] = 1.0
    distance: dict[str, int] = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbour in adjacency[node]:
            if neighbour not in distance:
                distance[neighbour] = distance[node] + 1
                queue.append(neighbour)
            if distance[neighbour] == distance[node] + 1:
                counts[neighbour] += counts[node]
                predecessors[neighbour].append(node)
    return order, predecessors, counts, distance


def betweenness_centrality(
    symbols: Sequence[str],
    edges: Sequence[NetworkEdge],
) -> dict[str, float]:
    """Brandes hop-unweighted betweenness centrality normalized by ``(n-1)(n-2)/2``."""
    names = list(symbols)
    count = len(names)
    adjacency = _tree_adjacency(names, edges)
    score = dict.fromkeys(names, 0.0)
    for source in names:
        order, predecessors, paths, _ = _shortest_paths(source, names, adjacency)
        dependency = dict.fromkeys(names, 0.0)
        while order:
            node = order.pop()
            for predecessor in predecessors[node]:
                dependency[predecessor] += (
                    paths[predecessor] / paths[node] * (1.0 + dependency[node])
                )
            if node != source:
                score[node] += dependency[node]
    if count <= 2:
        return dict.fromkeys(names, 0.0)
    scale = 1.0 / ((count - 1) * (count - 2))
    return {name: score[name] * scale for name in names}


def closeness_centrality(
    symbols: Sequence[str],
    edges: Sequence[NetworkEdge],
) -> dict[str, float]:
    """Wasserman-Faust normalized inverse mean hop distance in ``(0, 1]``."""
    names = list(symbols)
    count = len(names)
    adjacency = _tree_adjacency(names, edges)
    result: dict[str, float] = {}
    for source in names:
        distance = _shortest_paths(source, names, adjacency)[3]
        total = sum(distance.values())
        reachable = len(distance) - 1
        if total <= 0 or count <= 1:
            result[source] = 0.0
            continue
        result[source] = (reachable / total) * (reachable / (count - 1))
    return result


def shock_diffusion(
    symbols: Sequence[str],
    correlation: Mapping[tuple[str, str], float],
    *,
    source: str,
    params: DiffusionParams = DEFAULT_DIFFUSION_PARAMS,
) -> ShockDiffusion:
    """Propagate a fractional shock synchronously across correlated edges."""

    def rho(a: str, b: str) -> float:
        value = correlation.get((a, b))
        if value is None:
            value = correlation.get((b, a), 0.0)
        return value

    impacts = dict.fromkeys(symbols, 0.0)
    impacted = {source}
    impacts[source] = params.shock_magnitude
    frontier = [source]
    rounds = 0
    while frontier and rounds < params.max_rounds:
        proposals: dict[str, float] = {}
        for origin in frontier:
            for target in symbols:
                if target in impacted:
                    continue
                link = rho(origin, target)
                if link <= params.contagion_threshold:
                    continue
                propagated = impacts[origin] * link * params.attenuation
                proposals[target] = min(proposals.get(target, 0.0), propagated)
        frontier = sorted(name for name, value in proposals.items() if value < 0.0)
        for name in frontier:
            impacts[name] = proposals[name]
            impacted.add(name)
        rounds += 1
    return ShockDiffusion(source=source, impacts=impacts, rounds=rounds)


def price_contagion(
    diffusion: ShockDiffusion,
    delta_dollar: Mapping[str, float],
) -> ContagionReading:
    """Map diffused fractional shocks to portfolio P&L via dollar deltas."""
    total = math.fsum(
        delta_dollar.get(symbol, 0.0) * impact for symbol, impact in diffusion.impacts.items()
    )
    direct = delta_dollar.get(diffusion.source, 0.0) * diffusion.impacts[diffusion.source]
    return ContagionReading(
        source=diffusion.source,
        direct_pnl=direct,
        total_pnl=total,
        n_impacted=diffusion.n_impacted,
        rounds=diffusion.rounds,
    )


def book_correlation_network(
    model: CorrelationModelLike | None,
    delta_dollar: Mapping[str, float],
    *,
    params: DiffusionParams = DEFAULT_DIFFUSION_PARAMS,
) -> CorrelationNetworkReading:
    """Build MST, centralities, and worst single-name contagion for held exposures."""
    if model is None or not model.is_ok:
        return _unavailable(
            CorrelationNetworkStatus.MODEL_UNAVAILABLE,
            symbols=(),
            params=params,
            model=model,
        )
    held = {
        symbol: value
        for symbol, raw in delta_dollar.items()
        if (value := _finite_float(raw)) is not None
    }
    symbols = tuple(sorted(symbol for symbol in model.symbols if symbol in held))
    if not held:
        return _unavailable(
            CorrelationNetworkStatus.EXPOSURES_MISSING,
            symbols=symbols,
            params=params,
            model=model,
        )
    if len(symbols) < MIN_NETWORK_SYMBOLS:
        return _unavailable(
            CorrelationNetworkStatus.INSUFFICIENT_SYMBOLS,
            symbols=symbols,
            params=params,
            model=model,
        )
    edges = minimum_spanning_tree(symbols, model.pairwise)
    centrality = degree_centrality(symbols, edges)
    betweenness = betweenness_centrality(symbols, edges)
    closeness = closeness_centrality(symbols, edges)
    hub = max(symbols, key=lambda s: (centrality[s], -symbols.index(s)))
    bridge = max(symbols, key=lambda s: (betweenness[s], -symbols.index(s)))
    readings = tuple(
        price_contagion(
            shock_diffusion(symbols, model.pairwise, source=source, params=params),
            held,
        )
        for source in symbols
    )
    worst = min(readings, key=lambda r: (r.total_pnl, r.source))
    return CorrelationNetworkReading(
        status=CorrelationNetworkStatus.OK,
        symbols=symbols,
        edges=edges,
        centrality=centrality,
        betweenness=betweenness,
        closeness=closeness,
        hub_symbol=hub,
        hub_centrality=centrality[hub],
        bridge_symbol=bridge,
        bridge_betweenness=betweenness[bridge],
        worst=worst,
        per_source=readings,
        params=params,
        source_hash=model.source_hash,
        fit_cutoff_exclusive=model.fit_cutoff_exclusive,
    )


__all__ = [
    "DEFAULT_ATTENUATION",
    "DEFAULT_CONTAGION_THRESHOLD",
    "DEFAULT_DIFFUSION_PARAMS",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_SHOCK_MAGNITUDE",
    "EDGE_KEY_SEPARATOR",
    "MIN_NETWORK_SYMBOLS",
    "ContagionReading",
    "CorrelationModelLike",
    "CorrelationNetworkReading",
    "CorrelationNetworkStatus",
    "DiffusionParams",
    "NetworkEdge",
    "ShockDiffusion",
    "betweenness_centrality",
    "book_correlation_network",
    "canonical_edge_key",
    "closeness_centrality",
    "degree_centrality",
    "minimum_spanning_tree",
    "price_contagion",
    "shock_diffusion",
]
