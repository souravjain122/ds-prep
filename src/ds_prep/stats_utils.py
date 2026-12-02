from dataclasses import dataclass
from typing import Literal

Alternative = Literal["two-sided", "greater", "less"]
CIMethod = Literal["normal"]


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
