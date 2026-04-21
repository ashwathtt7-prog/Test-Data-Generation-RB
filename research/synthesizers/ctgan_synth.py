"""CTGAN synthesizer benchmark using SDV."""

import pandas as pd
from sdv.single_table import CTGANSynthesizer
from sdv.multi_table import HMASynthesizer
from sdv.metadata import Metadata, SingleTableMetadata
from synthesizers.base import BaseSynthesizer


class CTGANBenchmark(BaseSynthesizer):
    name = "CTGAN"

    def __init__(self, epochs: int = 150, batch_size: int = 500):
        self._single_model = None
        self._multi_model = None
        self._epochs = epochs
        self._batch_size = batch_size

    def _build_single_metadata(self, data: pd.DataFrame, metadata: dict) -> SingleTableMetadata:
        sdv_meta = SingleTableMetadata()
        sdv_meta.detect_from_dataframe(data)
        if metadata.get("primary_keys"):
            pk = metadata["primary_keys"][0]
            sdv_meta.update_column(pk, sdtype="id")
            sdv_meta.set_primary_key(pk)
        return sdv_meta

    def fit_single_table(self, data: pd.DataFrame, metadata: dict) -> None:
        sdv_meta = self._build_single_metadata(data, metadata)
        self._single_model = CTGANSynthesizer(
            sdv_meta,
            epochs=self._epochs,
            batch_size=self._batch_size,
            verbose=False,
        )
        self._single_model.fit(data)

    def sample_single_table(self, n_rows: int) -> pd.DataFrame:
        return self._single_model.sample(num_rows=n_rows)

    @property
    def supports_multi_table(self) -> bool:
        return True

    def fit_multi_table(self, tables: dict[str, pd.DataFrame], metadata_dict: dict, relationships: list[dict]) -> None:
        md = Metadata.detect_from_dataframes(tables)
        self._multi_model = HMASynthesizer(
            md,
            synthesizer_kwargs={"epochs": self._epochs, "batch_size": self._batch_size, "verbose": False},
        )
        self._multi_model.fit(tables)

    def sample_multi_table(self) -> dict[str, pd.DataFrame]:
        return self._multi_model.sample()
