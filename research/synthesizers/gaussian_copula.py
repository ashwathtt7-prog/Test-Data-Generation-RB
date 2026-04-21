"""Gaussian Copula synthesizer benchmark using SDV."""

import pandas as pd
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.multi_table import HMASynthesizer
from sdv.metadata import Metadata, SingleTableMetadata
from synthesizers.base import BaseSynthesizer


class GaussianCopulaBenchmark(BaseSynthesizer):
    name = "Gaussian Copula"

    def __init__(self):
        self._single_model = None
        self._multi_model = None
        self._metadata = None

    def _build_single_metadata(self, data: pd.DataFrame, metadata: dict) -> SingleTableMetadata:
        """Build SDV SingleTableMetadata from our metadata dict."""
        sdv_meta = SingleTableMetadata()
        sdv_meta.detect_from_dataframe(data)

        # Set primary key if available
        if metadata.get("primary_keys"):
            pk = metadata["primary_keys"][0]
            sdv_meta.update_column(pk, sdtype="id")
            sdv_meta.set_primary_key(pk)

        return sdv_meta

    def fit_single_table(self, data: pd.DataFrame, metadata: dict) -> None:
        sdv_meta = self._build_single_metadata(data, metadata)
        self._single_model = GaussianCopulaSynthesizer(sdv_meta)
        self._single_model.fit(data)

    def sample_single_table(self, n_rows: int) -> pd.DataFrame:
        return self._single_model.sample(num_rows=n_rows)

    @property
    def supports_multi_table(self) -> bool:
        return True

    def fit_multi_table(self, tables: dict[str, pd.DataFrame], metadata_dict: dict, relationships: list[dict]) -> None:
        """Fit HMA synthesizer with Gaussian Copula per table."""
        md = Metadata.detect_from_dataframes(tables)
        self._multi_model = HMASynthesizer(md)
        self._multi_model.fit(tables)
        self._metadata = md

    def sample_multi_table(self) -> dict[str, pd.DataFrame]:
        return self._multi_model.sample()
