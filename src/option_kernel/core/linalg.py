"""Pure-Python symmetric linear algebra, correlation, OLS, and standardized ridge.

Avoids mandatory NumPy/SciPy runtime dependencies while remaining unconditionally
stable on correlation and regression matrices over tens to low hundreds of assets:
- ``correlation_matrix`` returns ``None`` for any constant column (never 0.0).
- ``symmetric_eigendecomposition`` runs cyclic Jacobi rotations and returns
  descending eigenpairs or ``None`` if malformed/asymmetric/non-convergent.
- ``solve_with_inverse_diagonal`` and ``invert_matrix`` share one partial-pivot
  Gauss-Jordan pass.
- ``ridge_regression`` standardizes columns by default so L2 penalization is
  scale-invariant across heterogeneous features, leaving the intercept unpenalized.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

_JACOBI_MAX_SWEEPS: Final[int] = 100
_JACOBI_TOLERANCE: Final[float] = 1e-12
_SYMMETRY_TOLERANCE: Final[float] = 1e-10
_SOLVE_PIVOT_TOLERANCE: Final[float] = 1e-10


@dataclass(frozen=True, slots=True)
class SymmetricEigendecomposition:
    """Descending eigenpairs of a real symmetric matrix.

    ``eigenvectors[i]`` is the unit eigenvector associated with ``eigenvalues[i]``.
    """

    eigenvalues: tuple[float, ...]
    eigenvectors: tuple[tuple[float, ...], ...]


def correlation_matrix(
    columns: Sequence[Sequence[float]],
) -> list[list[float]] | None:
    """Return the Pearson correlation matrix of equal-length ``columns``.

    Returns ``None`` if empty, ragged, shorter than 2 observations, or if any
    column is constant (undefined correlation).
    """
    n_columns = len(columns)
    if n_columns == 0:
        return None
    n_rows = len(columns[0])
    if n_rows < 2 or any(len(column) != n_rows for column in columns):
        return None

    means = [math.fsum(column) / n_rows for column in columns]
    deviations: list[list[float]] = [
        [value - mean for value in column] for column, mean in zip(columns, means, strict=True)
    ]
    norms: list[float] = []
    for column in deviations:
        norm = math.sqrt(math.fsum(value * value for value in column))
        if norm <= 0.0:
            return None
        norms.append(norm)

    matrix: list[list[float]] = [[0.0] * n_columns for _ in range(n_columns)]
    for i in range(n_columns):
        matrix[i][i] = 1.0
        for j in range(i + 1, n_columns):
            dot = math.fsum(deviations[i][k] * deviations[j][k] for k in range(n_rows))
            value = max(-1.0, min(1.0, dot / (norms[i] * norms[j])))
            matrix[i][j] = value
            matrix[j][i] = value
    return matrix


def symmetric_eigendecomposition(
    matrix: Sequence[Sequence[float]],
) -> SymmetricEigendecomposition | None:
    """Return descending eigenpairs of a finite real symmetric matrix via Jacobi."""
    size = len(matrix)
    if size == 0 or any(len(row) != size for row in matrix):
        return None
    if any(not math.isfinite(value) for row in matrix for value in row):
        return None
    for row_index in range(size):
        for column_index in range(row_index + 1, size):
            left = matrix[row_index][column_index]
            right = matrix[column_index][row_index]
            scale = max(1.0, abs(left), abs(right))
            if abs(left - right) > _SYMMETRY_TOLERANCE * scale:
                return None
    if size == 1:
        return SymmetricEigendecomposition(
            eigenvalues=(float(matrix[0][0]),),
            eigenvectors=((1.0,),),
        )

    work = [list(map(float, row)) for row in matrix]
    eigenvector_columns = [
        [1.0 if row_index == column_index else 0.0 for column_index in range(size)]
        for row_index in range(size)
    ]

    for _ in range(_JACOBI_MAX_SWEEPS):
        largest_off_diagonal = max(abs(work[i][j]) for i in range(size) for j in range(i + 1, size))
        if largest_off_diagonal <= _JACOBI_TOLERANCE:
            break
        for p in range(size - 1):
            for q in range(p + 1, size):
                apq = work[p][q]
                if abs(apq) <= _JACOBI_TOLERANCE:
                    continue
                theta = (work[q][q] - work[p][p]) / (2.0 * apq)
                sign = 1.0 if theta >= 0.0 else -1.0
                t = sign / (abs(theta) + math.sqrt(theta * theta + 1.0))
                cos = 1.0 / math.sqrt(t * t + 1.0)
                sin = t * cos
                app = work[p][p]
                aqq = work[q][q]
                for k in range(size):
                    if k in (p, q):
                        continue
                    akp = work[k][p]
                    akq = work[k][q]
                    rotated_p = cos * akp - sin * akq
                    rotated_q = sin * akp + cos * akq
                    work[k][p] = rotated_p
                    work[p][k] = rotated_p
                    work[k][q] = rotated_q
                    work[q][k] = rotated_q
                work[p][p] = cos * cos * app - 2.0 * sin * cos * apq + sin * sin * aqq
                work[q][q] = sin * sin * app + 2.0 * sin * cos * apq + cos * cos * aqq
                work[p][q] = 0.0
                work[q][p] = 0.0
                for k in range(size):
                    vector_p = eigenvector_columns[k][p]
                    vector_q = eigenvector_columns[k][q]
                    eigenvector_columns[k][p] = cos * vector_p - sin * vector_q
                    eigenvector_columns[k][q] = sin * vector_p + cos * vector_q
    else:
        return None

    descending_indices = sorted(range(size), key=lambda index: work[index][index], reverse=True)
    return SymmetricEigendecomposition(
        eigenvalues=tuple(work[index][index] for index in descending_indices),
        eigenvectors=tuple(
            tuple(eigenvector_columns[row][index] for row in range(size))
            for index in descending_indices
        ),
    )


def symmetric_eigenvalues(matrix: Sequence[Sequence[float]]) -> list[float] | None:
    """Return descending eigenvalues of a finite real symmetric matrix."""
    decomposition = symmetric_eigendecomposition(matrix)
    return None if decomposition is None else list(decomposition.eigenvalues)


def _gauss_jordan(
    matrix: Sequence[Sequence[float]],
    rhs: Sequence[float],
) -> tuple[tuple[float, ...], list[list[float]]] | None:
    size = len(matrix)
    if size == 0 or len(rhs) != size or any(len(row) != size for row in matrix):
        return None

    width = 2 * size + 1
    work: list[list[float]] = []
    for index in range(size):
        identity = [1.0 if column == index else 0.0 for column in range(size)]
        work.append([*matrix[index], *identity, rhs[index]])

    for column in range(size):
        pivot_row = column
        for candidate in range(column + 1, size):
            if abs(work[candidate][column]) > abs(work[pivot_row][column]):
                pivot_row = candidate
        if abs(work[pivot_row][column]) < _SOLVE_PIVOT_TOLERANCE:
            return None
        work[column], work[pivot_row] = work[pivot_row], work[column]
        pivot = work[column][column]
        work[column] = [value / pivot for value in work[column]]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column]
            if factor == 0.0:
                continue
            work[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(work[row], work[column], strict=True)
            ]

    solution = tuple(work[index][width - 1] for index in range(size))
    inverse = [work[index][size : 2 * size] for index in range(size)]
    if not all(math.isfinite(value) for value in solution):
        return None
    if not all(math.isfinite(value) for row in inverse for value in row):
        return None
    return solution, inverse


def solve_with_inverse_diagonal(
    matrix: Sequence[Sequence[float]],
    rhs: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    """Solve ``matrix @ x = rhs`` and return ``(x, diag(matrix^-1))``."""
    solved = _gauss_jordan(matrix, rhs)
    if solved is None:
        return None
    solution, inverse = solved
    return solution, tuple(inverse[index][index] for index in range(len(matrix)))


def invert_matrix(matrix: Sequence[Sequence[float]]) -> list[list[float]] | None:
    """Return the full inverse of ``matrix``, or ``None`` if singular/non-square."""
    solved = _gauss_jordan(matrix, [0.0] * len(matrix))
    return None if solved is None else solved[1]


def ordinary_least_squares(
    response: Sequence[float],
    columns: Sequence[Sequence[float]],
    *,
    intercept: bool = True,
) -> tuple[tuple[float, ...], list[float]] | None:
    """Return ``(coefficients, residuals)``, or ``None`` for a singular design."""
    count = len(response)
    if count == 0 or any(len(column) != count for column in columns):
        return None
    width = len(columns) + (1 if intercept else 0)
    if width == 0 or count <= width:
        return None

    design = [
        ([1.0] if intercept else []) + [float(column[row]) for column in columns]
        for row in range(count)
    ]
    gram = [
        [math.fsum(design[row][i] * design[row][j] for row in range(count)) for j in range(width)]
        for i in range(width)
    ]
    moment = [
        math.fsum(design[row][i] * float(response[row]) for row in range(count))
        for i in range(width)
    ]
    solved = solve_with_inverse_diagonal(gram, moment)
    if solved is None:
        return None
    coefficients, _ = solved
    residuals = [
        float(response[row]) - math.fsum(design[row][i] * coefficients[i] for i in range(width))
        for row in range(count)
    ]
    return coefficients, residuals


def _normal_equations(
    rows: Sequence[Sequence[float]],
    response: Sequence[float],
) -> tuple[list[list[float]], list[float]]:
    width = len(rows[0])
    lhs = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for row, target in zip(rows, response, strict=True):
        for i, left in enumerate(row):
            rhs[i] += left * target
            for j, right in enumerate(row):
                lhs[i][j] += left * right
    return lhs, rhs


def _standardized(
    columns: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[float], list[float]] | None:
    count = len(columns[0])
    scaled: list[list[float]] = []
    means: list[float] = []
    scales: list[float] = []
    for column in columns:
        mean = math.fsum(column) / count
        variance = math.fsum((value - mean) ** 2 for value in column) / count
        scale = math.sqrt(variance)
        if scale <= 0.0 or not math.isfinite(scale):
            return None
        means.append(mean)
        scales.append(scale)
        scaled.append([(value - mean) / scale for value in column])
    return scaled, means, scales


def _design_rows(
    columns: Sequence[Sequence[float]],
    *,
    count: int,
    intercept: bool,
) -> list[list[float]]:
    return [
        [1.0, *(column[index] for column in columns)]
        if intercept
        else [column[index] for column in columns]
        for index in range(count)
    ]


def _unscaled(
    weights: tuple[float, ...],
    *,
    transform: tuple[list[float], list[float]] | None,
    intercept: bool,
) -> tuple[float, ...]:
    if transform is None:
        return weights
    means, scales = transform
    offset = 1 if intercept else 0
    original = [weights[offset + index] / scales[index] for index in range(len(scales))]
    if not intercept:
        return tuple(original)
    shifted = weights[0] - math.fsum(
        coefficient * mean for coefficient, mean in zip(original, means, strict=True)
    )
    return (shifted, *original)


def ridge_regression(
    response: Sequence[float],
    columns: Sequence[Sequence[float]],
    *,
    l2: float,
    intercept: bool = True,
    standardize: bool = True,
) -> tuple[float, ...] | None:
    """Return ridge coefficients in input units, or ``None`` if degenerate.

    Columns are centered and unit-variance standardized by default so ``l2``
    penalizes every predictor equally regardless of unit scale. The intercept
    is never penalized.
    """
    count = len(response)
    if count == 0 or l2 < 0.0 or not columns or any(len(column) != count for column in columns):
        return None
    scaled = _standardized(columns) if standardize else None
    if standardize and scaled is None:
        return None
    prepared = scaled[0] if scaled is not None else columns
    transform = (scaled[1], scaled[2]) if scaled is not None else None
    rows = _design_rows(prepared, count=count, intercept=intercept)
    width = len(rows[0])
    if width == 0 or count < width:
        return None
    lhs, rhs = _normal_equations(rows, response)
    for index in range(1 if intercept else 0, width):
        lhs[index][index] += l2
    solved = _gauss_jordan(lhs, rhs)
    if solved is None:
        return None
    return _unscaled(solved[0], transform=transform, intercept=intercept)


def coefficient_of_determination(
    predictions: Sequence[float],
    actual: Sequence[float],
) -> float | None:
    """Return ``R^2`` of ``predictions`` against ``actual``, or ``None`` if undefined."""
    if len(predictions) != len(actual) or not actual:
        return None
    mean = math.fsum(actual) / len(actual)
    total = math.fsum((value - mean) ** 2 for value in actual)
    if total <= 0.0:
        return None
    residual = math.fsum(
        (value - prediction) ** 2 for value, prediction in zip(actual, predictions, strict=True)
    )
    return 1.0 - residual / total


__all__ = [
    "SymmetricEigendecomposition",
    "coefficient_of_determination",
    "correlation_matrix",
    "invert_matrix",
    "ordinary_least_squares",
    "ridge_regression",
    "solve_with_inverse_diagonal",
    "symmetric_eigendecomposition",
    "symmetric_eigenvalues",
]
