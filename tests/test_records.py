from dataclasses import FrozenInstanceError

import pytest

from ds_prep.records import (
    ConfigError,
    ExperimentKey,
    Metric,
    MetricHistory,
    MetricPlain,
    PowerConfig,
)


def test_metric_plain_repr_is_identical_but_instances_are_not_equal() -> None:
    mp1 = MetricPlain("ctr", 0.12)
    mp2 = MetricPlain("ctr", 0.12)

    assert repr(mp1) == "MetricPlain(name='ctr', value=0.12)"
    assert repr(mp1) == repr(mp2)
    assert mp1 != mp2


def test_metric_plain_instance_attribute_does_not_mutate_class_attribute() -> None:
    mp = MetricPlain("ctr", 0.12)
    mp.unit = "pct"

    assert mp.unit == "pct"
    assert MetricPlain.unit == "ratio"


def test_metric_generates_repr_and_instances_are_equal() -> None:
    m1 = Metric("metric", 5)
    m2 = Metric("metric", 5)

    assert repr(m1) == "Metric(name='metric', value=5)"
    assert m1 == m2


def test_experiment_key_is_hashable() -> None:
    key1 = ExperimentKey("exp1", "control")
    key2 = ExperimentKey("exp1", "control")

    data = {key1: 100}
    assert data[key2] == 100


def test_experiment_key_is_immutable() -> None:
    key = ExperimentKey("exp1", "control")

    with pytest.raises(FrozenInstanceError):
        key.variant = "exp2"  # type: ignore[misc]


def test_metric_history_instances_share_no_list() -> None:
    mh1 = MetricHistory("metrics")
    mh2 = MetricHistory("metrics")

    assert mh1.values == mh2.values

    mh1.add(4.0)
    assert mh1.values != mh2.values
    assert mh2.values == []


@pytest.mark.parametrize("x", [0, 1, 5, -0.1])
def test_power_config_raises_config_error(x: float) -> None:
    with pytest.raises(ConfigError) as exc:
        PowerConfig(alpha=x)

    assert exc.value.field_name == "alpha"

    with pytest.raises(ConfigError) as exc:
        PowerConfig(power=x)

    assert exc.value.field_name == "power"


def test_value_error_catches_config_error() -> None:
    with pytest.raises(ValueError, match="invalid alpha"):
        PowerConfig(alpha=5)

    with pytest.raises(ValueError, match="invalid power"):
        PowerConfig(power=5)
