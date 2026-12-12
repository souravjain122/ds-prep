"""Sampling distributions and confidence-interval coverage for the mean.

Public API:
    simulate_sample_means: means of repeated with-replacement samples (CLT demos).
    ci_mean: two-sided, equal-tailed z or t confidence interval for one sample's mean.
    coverage: Monte Carlo check of how often that interval contains the true mean.
"""

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from ds_prep.errors import DegenerateTestError, InvalidInputError, StatsError

CIMethod = Literal["z", "t"]

logger = logging.getLogger(__name__)


def _draw_samples(
    pop: npt.NDArray[np.float64], n: int, reps: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Draw ``reps`` samples of size ``n`` from ``pop`` with replacement.

    Args:
        pop: 1-D float array, already converted by the caller.
        n: Size of each sample (>= 1).
        reps: Number of samples (>= 1).
        rng: Random generator; pass a seeded one for reproducible results.

    Returns:
        Array of shape (reps, n): one sample per row.

    Raises:
        InvalidInputError: If ``pop`` is not 1-D, has fewer than 2 values, or
            ``n`` / ``reps`` is below 1.
    """

    # Ensure population is one-dimensional
    pop_ndim = pop.ndim
    if pop_ndim != 1:
        raise InvalidInputError(
            f"Input must be one-dimensional, got {pop_ndim}D", pop_ndim=pop_ndim
        )

    # Ensure population size is at least 2
    pop_size = pop.size
    if pop_size < 2:
        raise InvalidInputError("Input needs at least two values to draw sample")

    # Ensure required sample size has valid input
    if n <= 0:
        raise InvalidInputError(f"Sample size cannot be less than 1, got {n}", n=n)

    # Ensure repeated samples has valid input
    if reps <= 0:
        raise InvalidInputError(f"Number of samples must be at least one, got {reps}", reps=reps)

    return rng.choice(pop, size=(reps, n), replace=True)


def simulate_sample_means(
    population: npt.ArrayLike, n: int, reps: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Return the mean of each of ``reps`` samples of size ``n``.

    The histogram of the result is the sampling distribution of the mean: centred
    on the population mean, with spread about SD / sqrt(n), and approximately
    normal for large ``n`` (CLT) even when the population is skewed.

    Args:
        population: 1-D array-like of values to sample from (with replacement).
        n: Size of each sample.
        reps: Number of samples.
        rng: Random generator.

    Returns:
        Array of shape (reps,) with one sample mean per sample.

    Raises:
        InvalidInputError: On invalid ``population``, ``n`` or ``reps``.
    """

    pop = np.asarray(population, dtype=np.float64)
    samples = _draw_samples(pop, n, reps, rng)
    return np.mean(samples, axis=1)


@dataclass(frozen=True, slots=True)
class MeanCI:
    """Two-sided confidence interval for a mean (see ``ci_mean``).

    Attributes:
        estimate: Sample mean.
        se: Standard error, SD (ddof=1) / sqrt(n).
        ci_low: Lower bound.
        ci_high: Upper bound.
        method: "z" or "t".
        confidence_level: Nominal level, e.g. 0.95.
    """

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    method: CIMethod
    confidence_level: float

    def __post_init__(self) -> None:
        if not self.ci_low <= self.estimate <= self.ci_high:
            raise StatsError(
                f"estimate {self.estimate:.4f} must lie in confidence interval "
                f"[{self.ci_low:.4f}, {self.ci_high:.4f}]"
            )


def _multiplier(n: int, level: float, method: CIMethod) -> float:
    """Return the two-sided critical value for ``level``.

    z: the standard normal quantile at 1 - alpha/2 (1.96 at 95%).
    t: the Student t quantile at 1 - alpha/2 with n - 1 degrees of freedom.

    Args:
        n: Sample size; t uses df = n - 1, so n must be >= 2.
        level: Confidence level, strictly between 0 and 1.
        method: "z" or "t".

    Returns:
        The multiplier m such that the interval is estimate +/- m * SE.

    Raises:
        InvalidInputError: If ``level`` is outside (0, 1), ``method`` is unknown,
            or ``n`` < 2.
    """

    # Ensure Confidence Interval lies between 0 to 1
    if not 0 < level < 1:
        raise InvalidInputError(
            f"Confidence Interval must lie between 0 to 1, got {level}", level=level
        )

    # Method input validation
    if method not in ("z", "t"):
        raise InvalidInputError(
            f"Invalid method: {method}",
            method=method,
        )

    # Ensure n is at least 2, because dof should be at least 1
    if n < 2:
        raise InvalidInputError(f"Size of array cannot be less than 2, got {n}", n=n)

    # Statistics
    alpha = 1 - level
    if method == "z":
        return float(stats.norm.ppf(1 - alpha / 2))
    else:
        return float(stats.t.ppf(1 - alpha / 2, df=n - 1))


def ci_mean(x: npt.ArrayLike, level: float = 0.95, method: CIMethod = "t") -> MeanCI:
    """Two-sided, equal-tailed confidence interval for the mean of one sample.

    SE = SD (ddof=1) / sqrt(n); interval = mean +/- multiplier * SE. Use "t" for
    small samples (the SD is estimated from the data); "z" only for large n.

    Args:
        x: 1-D array-like with at least 2 finite values.
        level: Confidence level, strictly between 0 and 1. Defaults to 0.95.
        method: "t" (default) or "z".

    Returns:
        MeanCI with estimate, se, ci_low, ci_high, method and confidence_level.

    Raises:
        InvalidInputError: If ``x`` is not 1-D, has fewer than 2 values, contains
            NaN/inf, or ``level`` / ``method`` is invalid.
        DegenerateTestError: If all values are identical (zero spread), so the
            interval would have zero width.
    """

    arr = np.asarray(x, dtype=np.float64)

    # Ensure array is one-dimensional
    arr_ndim = arr.ndim
    if arr_ndim != 1:
        raise InvalidInputError(
            f"Sample must be one-dimensional, got {arr_ndim}D", arr_ndim=arr_ndim
        )

    # Ensure size of input array is at least 2
    n = arr.size
    if n < 2:
        raise InvalidInputError(
            "standard deviation is undefined for single value, need at least two values"
        )

    # Ensure only finite values
    if not np.isfinite(arr).all():
        raise InvalidInputError(
            "Input array must contain only finite values (NaN and Inf are not supported)."
        )

    # Mean
    estimate = float(np.mean(arr))

    # Stats
    stat_crit = _multiplier(n, level, method)

    # Standard Error
    arr_std = float(np.std(arr, ddof=1))
    ## Ensure non-zero variance before computing the confidence interval
    if np.ptp(arr) == 0:  # max - min of the raw values: exactly 0 iff all identical
        raise DegenerateTestError(
            "Cannot compute confidence interval: all sample values are identical.",
            arr_std=arr_std,
        )
    se = float(arr_std / np.sqrt(n))

    # Confidence Interval
    ci_low = estimate - stat_crit * se
    ci_high = estimate + stat_crit * se

    # DEBUG logging
    logger.debug(
        "Mean CI: n=%d method=%s level=%.4f estimate=%.4f "
        "std=%.4f se=%.4f critical_value=%.4f low=%.4f high=%.4f",
        n,
        method,
        level,
        estimate,
        arr_std,
        se,
        stat_crit,
        ci_low,
        ci_high,
    )

    # Return
    return MeanCI(
        estimate=estimate,
        se=se,
        ci_low=ci_low,
        ci_high=ci_high,
        method=method,
        confidence_level=level,
    )


@dataclass(frozen=True, slots=True)
class CoverageResult:
    """Result of a ``coverage`` simulation.

    Attributes:
        n: Size of each simulated sample.
        method: "z" or "t".
        coverage: Fraction of intervals containing the true mean.
        mc_se: Monte Carlo standard error of ``coverage``.
        mean_width: Average of ci_high - ci_low.
        miss_low: Intervals entirely below the truth (ci_high < mu).
        miss_high: Intervals entirely above the truth (ci_low > mu).
        n_degenerate: Samples with all values identical (zero-width interval).
        confidence_level: Target level the coverage should be compared with.
        reps: Number of simulated samples.
    """

    n: int
    method: CIMethod
    coverage: float
    mc_se: float
    mean_width: float
    miss_low: int
    miss_high: int
    n_degenerate: int
    confidence_level: float
    reps: int


def coverage(
    population: npt.ArrayLike,
    n: int,
    reps: int,
    method: CIMethod,
    *,
    rng: np.random.Generator,
    level: float = 0.95,
) -> CoverageResult:
    """Estimate by simulation how often the CI for the mean contains the true mean.

    Draws ``reps`` samples of size ``n`` from ``population`` with replacement,
    builds a CI for each (vectorised, no Python loop), and compares it with the
    population mean, which is treated as the truth.

    Samples whose values are all identical get a zero-width interval and almost
    always count as misses. They are kept (dropping them would overstate
    coverage) and counted in ``n_degenerate``.

    Args:
        population: 1-D array-like of finite values; its mean is the truth.
        n: Size of each sample (>= 2).
        reps: Number of simulated samples.
        method: "z" or "t".
        rng: Random generator (keyword-only).
        level: Target confidence level (keyword-only). Defaults to 0.95.

    Returns:
        CoverageResult. ``coverage`` is a fraction; ``mc_se`` is its Monte Carlo
        standard error, sqrt(c(1 - c) / reps); miss_low + miss_high = reps - hits.

    Raises:
        InvalidInputError: On invalid population, ``n``, ``reps``, ``level`` or
            ``method``.
    """

    pop = np.asarray(population, dtype=np.float64)

    # Ensure only finite values are present in population
    if not np.isfinite(pop).all():
        raise InvalidInputError(
            "Input array must contain only finite values (NaN and Inf are not supported)."
        )

    samples = _draw_samples(pop, n, reps, rng)

    # Means
    sample_means = np.mean(samples, axis=1)

    # Stats
    stat_crit = _multiplier(n, level, method)

    # Standard Errors
    sample_stds = np.std(samples, ddof=1, axis=1)
    ## Zero standard deviation in samples
    # one range per sample (row); exactly 0 iff that sample's values are all identical
    zero_std_count = int(np.sum(np.ptp(samples, axis=1) == 0))
    if zero_std_count > 0:
        logger.warning("%d/%d samples had zero spread; counted as misses", zero_std_count, reps)
    sample_ses = sample_stds / np.sqrt(n)

    # Confidence Intervals
    ci_lows = sample_means - stat_crit * sample_ses
    ci_highs = sample_means + stat_crit * sample_ses

    # Population mean / hits / misses
    pop_mean = float(np.mean(pop))

    hits = int(np.sum((ci_lows <= pop_mean) & (pop_mean <= ci_highs)))
    miss_high = int(np.sum(pop_mean < ci_lows))
    miss_low = int(np.sum(ci_highs < pop_mean))

    # Coverage
    coverage = hits / reps
    mc_se = float(np.sqrt(coverage * (1 - coverage) / reps))
    ## WARNING if coverage < level - 3 * mc_se
    if coverage < level - 3 * mc_se:
        logger.warning(
            "Undercoverage: coverage=%.4f is below level - 3*mc_se=%.4f (level=%.4f, mc_se=%.4f)",
            coverage,
            level - 3 * mc_se,
            level,
            mc_se,
        )

    # Mean Width
    mean_width = float(np.mean(ci_highs - ci_lows))

    logger.info(
        "coverage n=%d method=%s level=%.3f reps=%d coverage=%.4f mc_se=%.4f "
        "miss_low=%d miss_high=%d degenerate=%d",
        n,
        method,
        level,
        reps,
        coverage,
        mc_se,
        miss_low,
        miss_high,
        zero_std_count,
    )
    return CoverageResult(
        n=n,
        method=method,
        coverage=coverage,
        mc_se=mc_se,
        mean_width=mean_width,
        miss_low=miss_low,
        miss_high=miss_high,
        n_degenerate=zero_std_count,
        confidence_level=level,
        reps=reps,
    )
