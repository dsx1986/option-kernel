"""VaR/ES backtesting: Kupiec POF, Christoffersen independence & Fissler-Ziegel scoring.

Two complementary checks on realized tail forecasts:
- **Coverage (`coverage_report`):** Kupiec proportion-of-failures test plus
  Christoffersen Markov independence and conditional-coverage tests using
  exact closed-form chi-square survival probabilities (df=1, df=2).
- **Joint Elicitable Scoring (`joint_var_es_score`, `rank_joint_var_es_scores`):**
  0-homogeneous Fissler-Ziegel (``FZ0``, Nolde & Ziegel 2017) scoring rule for
  ``(VaR, ES)`` pairs plus the quadratic ``S_quant`` variant (requiring an
  explicit weight ``W`` because its VaR condition inverts unless ``W*V > E``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from option_kernel.core.statistics import all_squarable

MIN_COVERAGE_OBSERVATIONS: Final[int] = 100
MIN_TAIL_CONFIDENCE_LEVEL: Final[float] = 0.5
MAX_TAIL_CONFIDENCE_LEVEL: Final[float] = 1.0
MIN_JOINT_SCORE_OBSERVATIONS: Final[int] = 100
MIN_SOURCE_FLOOR: Final[str] = "floor"


class TailSide(StrEnum):
    """Which distribution tail is evaluated."""

    DOWNSIDE = "downside"
    UPSIDE = "upside"


class CoverageStatus(StrEnum):
    """Typed outcome for VaR coverage backtests."""

    OK = "ok"
    EMPTY_INPUT = "empty_input"
    LENGTH_MISMATCH = "length_mismatch"
    NON_FINITE_INPUT = "non_finite_input"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    INVALID_LEVEL = "invalid_level"
    DEGENERATE_BREACHES = "degenerate_breaches"


def chi_square_survival(statistic: float, *, degrees_of_freedom: int) -> float | None:
    """Closed-form upper-tail probability of chi-square for ``df`` in ``{1, 2}``."""
    if not math.isfinite(statistic) or statistic < 0.0:
        return None
    if degrees_of_freedom == 1:
        return math.erfc(math.sqrt(statistic / 2.0))
    if degrees_of_freedom == 2:
        return math.exp(-statistic / 2.0)
    return None


def _x_log_x(count: float, probability: float) -> float:
    if count <= 0.0:
        return 0.0
    if probability <= 0.0:
        return float("-inf")
    return count * math.log(probability)


@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Kupiec POF + Christoffersen independence/conditional-coverage result."""

    status: CoverageStatus
    nominal_rate: float
    observed_rate: float | None
    n_observations: int
    n_breaches: int
    kupiec_statistic: float | None
    kupiec_p_value: float | None
    independence_statistic: float | None
    independence_p_value: float | None
    conditional_p_value: float | None
    transition_counts: tuple[int, int, int, int]
    longest_breach_run: int

    @property
    def n_breach_runs(self) -> int:
        _, _, _, n11 = self.transition_counts
        return max(0, self.n_breaches - n11)

    @property
    def rate_ratio(self) -> float | None:
        if self.nominal_rate <= 0.0 or self.observed_rate is None:
            return None
        return self.observed_rate / self.nominal_rate

    def to_payload(self) -> dict[str, object]:
        def _opt(val: float | None) -> float | None:
            return None if val is None or not math.isfinite(val) else float(val)

        return {
            "status": str(self.status),
            "nominal_rate": float(self.nominal_rate),
            "observed_rate": _opt(self.observed_rate),
            "rate_ratio": _opt(self.rate_ratio),
            "n_observations": int(self.n_observations),
            "n_breaches": int(self.n_breaches),
            "kupiec_statistic": _opt(self.kupiec_statistic),
            "kupiec_p_value": _opt(self.kupiec_p_value),
            "independence_statistic": _opt(self.independence_statistic),
            "independence_p_value": _opt(self.independence_p_value),
            "conditional_p_value": _opt(self.conditional_p_value),
            "transition_counts": [int(value) for value in self.transition_counts],
            "longest_breach_run": int(self.longest_breach_run),
            "n_breach_runs": int(self.n_breach_runs),
        }


def _kupiec_statistic(*, n: int, breaches: int, nominal: float) -> float | None:
    if breaches <= 0 or breaches >= n:
        return None
    observed = breaches / n
    restricted = _x_log_x(n - breaches, 1.0 - nominal) + _x_log_x(breaches, nominal)
    unrestricted = _x_log_x(n - breaches, 1.0 - observed) + _x_log_x(breaches, observed)
    statistic = -2.0 * (restricted - unrestricted)
    return statistic if math.isfinite(statistic) else None


def _transitions(indicators: Sequence[int]) -> tuple[int, int, int, int]:
    counts = [0, 0, 0, 0]
    for index in range(1, len(indicators)):
        counts[indicators[index - 1] * 2 + indicators[index]] += 1
    return counts[0], counts[1], counts[2], counts[3]


def _longest_run(indicators: Sequence[int]) -> int:
    longest = 0
    current = 0
    for value in indicators:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def _independence_statistic(counts: tuple[int, int, int, int]) -> float | None:
    n00, n01, n10, n11 = counts
    total = n00 + n01 + n10 + n11
    if total <= 0 or (n00 + n01) <= 0 or (n10 + n11) <= 0:
        return None
    pi = (n01 + n11) / total
    if not 0.0 < pi < 1.0:
        return None
    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11)
    restricted = _x_log_x(n00 + n10, 1.0 - pi) + _x_log_x(n01 + n11, pi)
    unrestricted = (
        _x_log_x(n00, 1.0 - pi01)
        + _x_log_x(n01, pi01)
        + _x_log_x(n10, 1.0 - pi11)
        + _x_log_x(n11, pi11)
    )
    statistic = -2.0 * (restricted - unrestricted)
    return statistic if math.isfinite(statistic) else None


def _empty_coverage(
    status: CoverageStatus,
    *,
    nominal: float,
    n_observations: int,
    breaches: int = 0,
    observed: float | None = None,
    counts: tuple[int, int, int, int] = (0, 0, 0, 0),
    longest: int = 0,
) -> CoverageReport:
    return CoverageReport(
        status=status,
        nominal_rate=nominal,
        observed_rate=observed,
        n_observations=n_observations,
        n_breaches=breaches,
        kupiec_statistic=None,
        kupiec_p_value=None,
        independence_statistic=None,
        independence_p_value=None,
        conditional_p_value=None,
        transition_counts=counts,
        longest_breach_run=longest,
    )


def coverage_report(
    *,
    losses: Sequence[float],
    var_forecasts: Sequence[float],
    nominal_rate: float,
    min_observations: int = MIN_COVERAGE_OBSERVATIONS,
) -> CoverageReport:
    """Backtest positive losses against aligned pre-period positive VaR forecasts."""
    if not losses or not var_forecasts:
        return _empty_coverage(
            CoverageStatus.EMPTY_INPUT, nominal=nominal_rate, n_observations=len(losses)
        )
    if len(losses) != len(var_forecasts):
        return _empty_coverage(
            CoverageStatus.LENGTH_MISMATCH, nominal=nominal_rate, n_observations=len(losses)
        )
    if not 0.0 < nominal_rate < 1.0:
        return _empty_coverage(
            CoverageStatus.INVALID_LEVEL, nominal=nominal_rate, n_observations=len(losses)
        )
    if not all_squarable([*losses, *var_forecasts]):
        return _empty_coverage(
            CoverageStatus.NON_FINITE_INPUT, nominal=nominal_rate, n_observations=len(losses)
        )
    if len(losses) < max(2, min_observations):
        return _empty_coverage(
            CoverageStatus.INSUFFICIENT_OBSERVATIONS,
            nominal=nominal_rate,
            n_observations=len(losses),
        )

    indicators = [
        1 if float(loss) > float(forecast) else 0
        for loss, forecast in zip(losses, var_forecasts, strict=True)
    ]
    count = len(indicators)
    breaches = sum(indicators)
    observed = breaches / count
    counts = _transitions(indicators)
    longest = _longest_run(indicators)
    kupiec = _kupiec_statistic(n=count, breaches=breaches, nominal=nominal_rate)
    if kupiec is None:
        return _empty_coverage(
            CoverageStatus.DEGENERATE_BREACHES,
            nominal=nominal_rate,
            n_observations=count,
            breaches=breaches,
            observed=observed,
            counts=counts,
            longest=longest,
        )
    independence = _independence_statistic(counts)
    conditional = kupiec + independence if independence is not None else None
    return CoverageReport(
        status=CoverageStatus.OK,
        nominal_rate=nominal_rate,
        observed_rate=observed,
        n_observations=count,
        n_breaches=breaches,
        kupiec_statistic=kupiec,
        kupiec_p_value=chi_square_survival(kupiec, degrees_of_freedom=1),
        independence_statistic=independence,
        independence_p_value=(
            chi_square_survival(independence, degrees_of_freedom=1)
            if independence is not None
            else None
        ),
        conditional_p_value=(
            chi_square_survival(conditional, degrees_of_freedom=2)
            if conditional is not None
            else None
        ),
        transition_counts=counts,
        longest_breach_run=longest,
    )


class ScoringRule(StrEnum):
    """Jointly elicitable ``(VaR, ES)`` scoring rule family member."""

    FZ0 = "fz0"
    TAILGAN_S_QUANT = "tailgan_s_quant"


class JointScoreStatus(StrEnum):
    """Typed outcome for joint ``(VaR, ES)`` scoring."""

    OK = "ok"
    NO_OBSERVATIONS = "no_observations"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"
    ES_FORECAST_MISSING = "es_forecast_missing"
    INVALID_LEVEL = "invalid_level"
    INVALID_WEIGHT = "invalid_weight"
    NON_FINITE_INPUT = "non_finite_input"
    NON_POSITIVE_FORECAST = "non_positive_forecast"
    ES_INSIDE_VAR = "es_inside_var"
    MIXED_GROUP = "mixed_group"


class JointRankStatus(StrEnum):
    """Typed outcome for cross-method joint score ranking."""

    OK = "ok"
    NO_SCORED_METHOD = "no_scored_method"
    SINGLE_SCORED_METHOD = "single_scored_method"
    INCOMPARABLE_SAMPLES = "incomparable_samples"


@dataclass(frozen=True, slots=True)
class JointScoreObservation:
    """One observation's positive ``(VaR, ES)`` forecast pair and realized magnitude."""

    var_amount: float
    es_amount: float | None
    realized: float


@dataclass(frozen=True, slots=True)
class JointVarEsScore:
    """Mean joint ``(VaR, ES)`` score for one ``(method, level)`` group; lower is better."""

    status: JointScoreStatus
    score: float | None
    rule: ScoringRule
    tail: TailSide
    confidence_level: float | None
    alpha: float | None
    weight: float | None
    method: str | None
    n_observations: int
    n_exceedances: int | None
    expected_exceedances: float | None
    min_observations_required: int
    min_observations_source: str

    @property
    def is_ok(self) -> bool:
        return self.status is JointScoreStatus.OK

    @property
    def exceedance_rate(self) -> float | None:
        if self.n_observations <= 0 or self.n_exceedances is None:
            return None
        return self.n_exceedances / self.n_observations


@dataclass(frozen=True, slots=True)
class JointScoreTotal:
    """Sum of one method's per-level scores; OK only when every level scored."""

    status: JointScoreStatus
    total: float | None
    method: str | None
    rule: ScoringRule
    per_level: tuple[JointVarEsScore, ...]
    levels_scored: int
    levels_unknown: int
    n_observations: int | None

    @property
    def is_ok(self) -> bool:
        return self.status is JointScoreStatus.OK


@dataclass(frozen=True, slots=True)
class JointScoreRanking:
    """Cross-method ordering by joint score total (lowest first)."""

    status: JointRankStatus
    ranked: tuple[tuple[str, float], ...]
    best_method: str | None
    margin: float | None
    methods_seen: int
    methods_scored: int


def fz0_term(*, var_amount: float, es_amount: float, realized: float, alpha: float) -> float:
    """One 0-homogeneous Fissler-Ziegel ``FZ0`` term; lower is better."""
    exceeded = 1.0 if realized >= var_amount else 0.0
    return (
        exceeded * (realized - var_amount) / (alpha * es_amount)
        + var_amount / es_amount
        + math.log(es_amount)
        - 1.0
    )


def tail_gan_s_quant_term(
    *,
    var_amount: float,
    es_amount: float,
    realized: float,
    alpha: float,
    weight: float,
) -> float:
    """One ``S_quant`` term in magnitude convention (strictly consistent when ``W*V > E``)."""
    exceeded = 1.0 if realized >= var_amount else 0.0
    quadratic = (exceeded - alpha) * weight * (realized * realized - var_amount * var_amount) / 2.0
    breach = -es_amount * exceeded * (realized - var_amount)
    shortfall = alpha * es_amount * es_amount / 2.0 - alpha * es_amount * var_amount
    return quadratic + breach + shortfall


def required_observations(*, alpha: float, min_observations: int) -> tuple[int, str]:
    """Effective minimum sample count for tail probability ``alpha``."""
    by_level = math.ceil(1.0 / alpha)
    if min_observations >= by_level:
        return min_observations, MIN_SOURCE_FLOOR
    return by_level, f"level:{alpha:g}"


def _weight_fault(*, rule: ScoringRule, weight: float | None) -> bool:
    if rule is ScoringRule.FZ0:
        return weight is not None
    return weight is None or not math.isfinite(weight) or weight <= 0.0


def _observation_fault(observations: Sequence[JointScoreObservation]) -> JointScoreStatus | None:
    if any(item.es_amount is None for item in observations):
        return JointScoreStatus.ES_FORECAST_MISSING
    triples = tuple(
        (item.var_amount, item.es_amount, item.realized)
        for item in observations
        if item.es_amount is not None
    )
    if any(not (math.isfinite(v) and math.isfinite(e) and math.isfinite(r)) for v, e, r in triples):
        return JointScoreStatus.NON_FINITE_INPUT
    if any(v <= 0.0 or e <= 0.0 for v, e, _ in triples):
        return JointScoreStatus.NON_POSITIVE_FORECAST
    if any(e < v for v, e, _ in triples):
        return JointScoreStatus.ES_INSIDE_VAR
    return None


def _blank_score(
    *,
    rule: ScoringRule,
    tail: TailSide,
    confidence_level: float,
    weight: float | None,
    method: str | None,
    n_observations: int,
    min_observations: int,
) -> JointVarEsScore:
    level = (
        confidence_level
        if math.isfinite(confidence_level)
        and MIN_TAIL_CONFIDENCE_LEVEL < confidence_level < MAX_TAIL_CONFIDENCE_LEVEL
        else None
    )
    return JointVarEsScore(
        status=JointScoreStatus.NO_OBSERVATIONS,
        score=None,
        rule=rule,
        tail=tail,
        confidence_level=level,
        alpha=None if level is None else 1.0 - level,
        weight=None if rule is ScoringRule.FZ0 else weight,
        method=method,
        n_observations=n_observations,
        n_exceedances=None,
        expected_exceedances=None,
        min_observations_required=min_observations,
        min_observations_source=MIN_SOURCE_FLOOR,
    )


def _with_status(
    base: JointVarEsScore,
    status: JointScoreStatus,
    *,
    score: float | None = None,
) -> JointVarEsScore:
    return JointVarEsScore(
        status=status,
        score=score,
        rule=base.rule,
        tail=base.tail,
        confidence_level=base.confidence_level,
        alpha=base.alpha,
        weight=base.weight,
        method=base.method,
        n_observations=base.n_observations,
        n_exceedances=base.n_exceedances,
        expected_exceedances=base.expected_exceedances,
        min_observations_required=base.min_observations_required,
        min_observations_source=base.min_observations_source,
    )


def joint_var_es_score(
    observations: Sequence[JointScoreObservation],
    *,
    confidence_level: float,
    tail: TailSide = TailSide.DOWNSIDE,
    rule: ScoringRule = ScoringRule.FZ0,
    weight: float | None = None,
    method: str | None = None,
    min_observations: int = MIN_JOINT_SCORE_OBSERVATIONS,
) -> JointVarEsScore:
    """Score one ``(method, level)`` group using ``FZ0`` or ``TAILGAN_S_QUANT``."""
    blank = _blank_score(
        rule=rule,
        tail=tail,
        confidence_level=confidence_level,
        weight=weight,
        method=method,
        n_observations=len(observations),
        min_observations=min_observations,
    )
    if _weight_fault(rule=rule, weight=weight):
        return _with_status(blank, JointScoreStatus.INVALID_WEIGHT)
    if not observations:
        return _with_status(blank, JointScoreStatus.NO_OBSERVATIONS)
    if not math.isfinite(confidence_level) or not (
        MIN_TAIL_CONFIDENCE_LEVEL < confidence_level < MAX_TAIL_CONFIDENCE_LEVEL
    ):
        return _with_status(blank, JointScoreStatus.INVALID_LEVEL)
    fault = _observation_fault(observations)
    if fault is not None:
        return _with_status(blank, fault)

    alpha = 1.0 - confidence_level
    required, source = required_observations(alpha=alpha, min_observations=min_observations)
    counted = JointVarEsScore(
        status=blank.status,
        score=None,
        rule=blank.rule,
        tail=blank.tail,
        confidence_level=blank.confidence_level,
        alpha=alpha,
        weight=blank.weight,
        method=blank.method,
        n_observations=len(observations),
        n_exceedances=sum(1 for item in observations if item.realized >= item.var_amount),
        expected_exceedances=len(observations) * alpha,
        min_observations_required=required,
        min_observations_source=source,
    )
    if counted.n_observations < counted.min_observations_required:
        return _with_status(counted, JointScoreStatus.INSUFFICIENT_OBSERVATIONS)

    total = (
        math.fsum(
            fz0_term(
                var_amount=item.var_amount,
                es_amount=item.es_amount if item.es_amount is not None else 0.0,
                realized=item.realized,
                alpha=alpha,
            )
            for item in observations
        )
        if rule is ScoringRule.FZ0
        else math.fsum(
            tail_gan_s_quant_term(
                var_amount=item.var_amount,
                es_amount=item.es_amount if item.es_amount is not None else 0.0,
                realized=item.realized,
                alpha=alpha,
                weight=weight if weight is not None else 0.0,
            )
            for item in observations
        )
    )
    mean = total / len(observations)
    if not math.isfinite(mean):
        return _with_status(counted, JointScoreStatus.NON_FINITE_INPUT)
    return _with_status(counted, JointScoreStatus.OK, score=mean)


def joint_var_es_score_total(
    per_level: Sequence[JointVarEsScore],
    *,
    method: str | None = None,
    rule: ScoringRule = ScoringRule.FZ0,
) -> JointScoreTotal:
    """Sum one method's per-level scores; non-OK unless every level scored."""
    levels = tuple(per_level)
    if not levels:
        return JointScoreTotal(
            status=JointScoreStatus.NO_OBSERVATIONS,
            total=None,
            method=method,
            rule=rule,
            per_level=levels,
            levels_scored=0,
            levels_unknown=0,
            n_observations=None,
        )
    unknown = tuple(item for item in levels if not item.is_ok)
    if unknown:
        return JointScoreTotal(
            status=unknown[0].status,
            total=None,
            method=method,
            rule=rule,
            per_level=levels,
            levels_scored=len(levels) - len(unknown),
            levels_unknown=len(unknown),
            n_observations=None,
        )
    if (
        len({item.rule for item in levels}) != 1
        or len({item.n_observations for item in levels}) != 1
    ):
        return JointScoreTotal(
            status=JointScoreStatus.MIXED_GROUP,
            total=None,
            method=method,
            rule=rule,
            per_level=levels,
            levels_scored=len(levels),
            levels_unknown=0,
            n_observations=None,
        )
    return JointScoreTotal(
        status=JointScoreStatus.OK,
        total=math.fsum(item.score or 0.0 for item in levels),
        method=method,
        rule=levels[0].rule,
        per_level=levels,
        levels_scored=len(levels),
        levels_unknown=0,
        n_observations=levels[0].n_observations,
    )


def rank_joint_var_es_scores(totals: Sequence[JointScoreTotal]) -> JointScoreRanking:
    """Order methods by total score (lowest first) across matching rule/sample/levels."""
    seen = len(totals)
    scored = [
        item for item in totals if item.is_ok and item.total is not None and item.method is not None
    ]
    if not scored:
        return JointScoreRanking(
            status=JointRankStatus.NO_SCORED_METHOD,
            ranked=(),
            best_method=None,
            margin=None,
            methods_seen=seen,
            methods_scored=0,
        )
    if len(scored) == 1:
        return JointScoreRanking(
            status=JointRankStatus.SINGLE_SCORED_METHOD,
            ranked=(),
            best_method=None,
            margin=None,
            methods_seen=seen,
            methods_scored=1,
        )
    if (
        len({item.n_observations for item in scored}) != 1
        or len({item.rule for item in scored}) != 1
        or len({item.levels_scored for item in scored}) != 1
    ):
        return JointScoreRanking(
            status=JointRankStatus.INCOMPARABLE_SAMPLES,
            ranked=(),
            best_method=None,
            margin=None,
            methods_seen=seen,
            methods_scored=len(scored),
        )
    ordered = sorted(
        ((str(item.method), float(item.total or 0.0)) for item in scored),
        key=lambda entry: (entry[1], entry[0]),
    )
    return JointScoreRanking(
        status=JointRankStatus.OK,
        ranked=tuple(ordered),
        best_method=ordered[0][0],
        margin=ordered[1][1] - ordered[0][1],
        methods_seen=seen,
        methods_scored=len(scored),
    )


__all__ = [
    "MAX_TAIL_CONFIDENCE_LEVEL",
    "MIN_COVERAGE_OBSERVATIONS",
    "MIN_JOINT_SCORE_OBSERVATIONS",
    "MIN_SOURCE_FLOOR",
    "MIN_TAIL_CONFIDENCE_LEVEL",
    "CoverageReport",
    "CoverageStatus",
    "JointRankStatus",
    "JointScoreObservation",
    "JointScoreRanking",
    "JointScoreStatus",
    "JointScoreTotal",
    "JointVarEsScore",
    "ScoringRule",
    "TailSide",
    "chi_square_survival",
    "coverage_report",
    "fz0_term",
    "joint_var_es_score",
    "joint_var_es_score_total",
    "rank_joint_var_es_scores",
    "required_observations",
    "tail_gan_s_quant_term",
]
