import logging
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

from ds_prep.errors import DegenerateTestError, InvalidInputError

Alternative = Literal["two-sided", "greater", "less"]
CIMethod = Literal["normal"]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ZTestResult:
    """Two-proportion z-test results; difference (diff) is treatment - control.

    Confidence interval is always two-sided, regardless of alternative.
    """

    p_control: float
    p_treatment: float
    diff: float
    z_statistic: float
    p_value: float
    test_standard_error: float
    ci_standard_error: float
    ci_low: float
    ci_high: float
    confidence_level: float
    alternative: Alternative


@dataclass(frozen=True, slots=True)
class TTestResult:
    """Two-sample t-test results; difference (diff) is treatment - control.

    Confidence interval is always two-sided, regardless of alternative.
    """

    mean_control: float
    mean_treatment: float
    diff: float
    t_statistic: float
    p_value: float
    degrees_of_freedom: float
    standard_error: float
    ci_low: float
    ci_high: float
    confidence_level: float
    alternative: Alternative


@dataclass(frozen=True, slots=True)
class ProportionCI:
    """Normal-approximation CI for a sample proportion."""

    proportion: float
    ci_low: float
    ci_high: float
    confidence_level: float
    method: CIMethod


def _validate_arm(
    successes: int,
    trials: int,
    *,
    arm: str,
) -> None:
    if trials <= 0 or not 0 <= successes <= trials:
        raise InvalidInputError(
            f"{arm}: need 0 <= successes <= trials and trials > 0, got {successes}/{trials}",
            arm=arm,
            successes=successes,
            trials=trials,
        )


def two_prop_ztest(  # noqa: PLR0913 - standard 4-count interface
    x_c: int,
    n_c: int,
    x_t: int,
    n_t: int,
    *,
    alternative: Alternative = "two-sided",
    confidence_level: float = 0.95,
) -> ZTestResult:
    """Compare treatment and control proportions using a z-test.

    Returns rates, treatment-minus-control difference, test statistics,
    p-value, and a two-sided Wald confidence interval.

    Raises:
        InvalidInputError: If counts or configuration are invalid.
        DegenerateTestError: If pooled variance or CI standard error is zero.
    """
    # 1. Validate inputs
    _validate_arm(x_c, n_c, arm="control")
    _validate_arm(x_t, n_t, arm="treatment")

    if alternative not in ("two-sided", "greater", "less"):
        raise InvalidInputError(
            f"Invalid alternative: {alternative}",
            alternative=alternative,
        )

    if not 0 < confidence_level < 1:
        raise InvalidInputError(
            f"confidence_level must be between 0 and 1, got {confidence_level}",
            confidence_level=confidence_level,
        )

    # 2. Compute proportions and difference
    p_c = x_c / n_c
    p_t = x_t / n_t
    diff = p_t - p_c

    # 3. Pooled standard error
    pooled = (x_c + x_t) / (n_c + n_t)
    pooled_variance = pooled * (1 - pooled)

    # Exactly zero when pooled is exactly 0 or 1.
    if pooled_variance == 0:
        raise DegenerateTestError(
            f"pooled rate is {pooled} ({x_c}/{n_c} vs {x_t}/{n_t}); z-test undefined",
            pooled_rate=pooled,
            x_c=x_c,
            n_c=n_c,
            x_t=x_t,
            n_t=n_t,
        )

    test_se = math.sqrt(pooled_variance * (1 / n_c + 1 / n_t))

    # 4. Z-statistic
    z = diff / test_se

    # 5. P-value
    normal = NormalDist()

    if alternative == "two-sided":
        p_value = 2 * normal.cdf(-abs(z))
    elif alternative == "greater":
        p_value = normal.cdf(-z)
    else:
        p_value = normal.cdf(z)

    # 6. Unpooled standard error and two-sided CI
    ci_se = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)

    # Exactly zero when each rate is exactly 0 or 1.
    if ci_se == 0:
        raise DegenerateTestError(
            f"unpooled SE is 0 (control {x_c}/{n_c}, treatment {x_t}/{n_t}); Wald CI undefined",
            ci_standard_error=ci_se,
            p_control=p_c,
            p_treatment=p_t,
            x_c=x_c,
            n_c=n_c,
            x_t=x_t,
            n_t=n_t,
        )

    alpha = 1 - confidence_level
    z_critical = normal.inv_cdf(1 - alpha / 2)

    ci_low = diff - z_critical * ci_se
    ci_high = diff + z_critical * ci_se

    # 7. DEBUG logging
    log.debug(
        "Two-proportion z-test: control=%.4f treatment=%.4f diff=%.4f z=%.4f p=%.6f alternative=%s",
        p_c,
        p_t,
        diff,
        z,
        p_value,
        alternative,
    )

    return ZTestResult(
        p_control=p_c,
        p_treatment=p_t,
        diff=diff,
        z_statistic=z,
        p_value=p_value,
        test_standard_error=test_se,
        ci_standard_error=ci_se,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        alternative=alternative,
    )
