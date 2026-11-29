from dataclasses import dataclass, field
from typing import ClassVar


class MetricPlain:
    unit = "ratio"

    def __init__(self, name: str, value: float) -> None:
        self.name = name
        self.value = value

    def scaled(self, factor: float) -> float:
        return self.value * factor

    def __repr__(self) -> str:
        return f"MetricPlain(name={self.name!r}, value={self.value!r})"


@dataclass
class Metric:
    unit: ClassVar[str] = "ratio"
    name: str
    value: float

    def scaled(self, factor: float) -> float:
        return self.value * factor


@dataclass(frozen=True)
class ExperimentKey:
    experiment: str
    variant: str


@dataclass
class MetricHistory:
    name: str
    values: list[float] = field(default_factory=list)

    def add(self, v: float) -> None:
        self.values.append(v)


class ConfigError(ValueError):
    def __init__(self, field_name: str, value: object) -> None:
        super().__init__(f"invalid {field_name}: {value!r}")
        self.field_name = field_name
        self.value = value


@dataclass
class PowerConfig:
    alpha: float = 0.05
    power: float = 0.8

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ConfigError("alpha", self.alpha)
        if not 0 < self.power < 1:
            raise ConfigError("power", self.power)
