from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import math
from typing import Literal

import yaml


@dataclass(frozen=True, slots=True)
class ArcMarkConfig:
    """Configuration parameters for the ArcMark watermarking scheme."""

    message_bits: int = 4
    p: int = 16
    r: int = 64
    phi: float = 0.0
    context_width: int = 3
    device: Literal["auto", "cuda", "cpu"] = "auto"
    decoder_batch_size: int = 4096

    def __post_init__(self) -> None:
        """Validate configuration parameters."""

        for name in ("message_bits", "r", "context_width"):
            value = getattr(self, name)

            if type(value) is not int:
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if (
            isinstance(self.phi, bool)
            or not isinstance(self.phi, (int, float))
        ):
            raise TypeError("phi must be a real number.")

        if not math.isfinite(self.phi):
            raise ValueError("phi must be finite.")

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        **overrides: Any,
    ) -> "ArcMarkConfig":
        """Load configuration from YAML with optional overrides."""

        with Path(path).open("r", encoding="utf-8") as file:
            params = yaml.safe_load(file)

        if params is None:
            params = {}

        if not isinstance(params, dict):
            raise ValueError("YAML configuration must be a mapping.")

        if not all(isinstance(key, str) for key in params):
            raise ValueError("Configuration keys must be strings.")

        params.update(overrides)

        return cls(**params)

    def to_yaml(self, path: str | Path) -> None:
        """Save the effective configuration to a YAML file."""

        with Path(path).open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                asdict(self),
                file,
                sort_keys=False,
            )