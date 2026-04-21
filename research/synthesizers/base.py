"""Base class for all synthesizer benchmarks."""

from abc import ABC, abstractmethod
import pandas as pd


class BaseSynthesizer(ABC):
    """Abstract base for benchmarking a synthesis method."""

    name: str = "base"

    @abstractmethod
    def fit_single_table(self, data: pd.DataFrame, metadata: dict) -> None:
        """Train on a single table."""
        pass

    @abstractmethod
    def sample_single_table(self, n_rows: int) -> pd.DataFrame:
        """Generate n_rows of synthetic data for a single table."""
        pass

    def fit_multi_table(self, tables: dict[str, pd.DataFrame], metadata: dict, relationships: list[dict]) -> None:
        """Train on a multi-table dataset. Override if supported."""
        raise NotImplementedError(f"{self.name} does not support multi-table synthesis")

    def sample_multi_table(self) -> dict[str, pd.DataFrame]:
        """Generate synthetic multi-table dataset. Override if supported."""
        raise NotImplementedError(f"{self.name} does not support multi-table synthesis")

    @property
    def supports_multi_table(self) -> bool:
        return False
