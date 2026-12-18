# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from data_designer.engine.resources.person_reader import LocalPersonReader, PersonReader
from data_designer.engine.sampling_gen.errors import ManagedDatasetGeneratorError

if TYPE_CHECKING:
    import pandas as pd

    from data_designer.config.persona_datasets import PersonaDataset


# Published source labels mapped to the person sampler's canonical filter and output values.
_LOCALIZED_SEX_LABELS = {
    "de_DE": {"Weiblich": "Female", "Männlich": "Male"},
    "es_SV": {"Femenino": "Female", "Masculino": "Male"},
    "ja_JP": {"女": "Female", "女性": "Female", "男": "Male", "男性": "Male"},
    "pt_BR": {"Feminino": "Female", "Masculino": "Male"},
    "vi_VN": {"Nữ": "Female", "Nam": "Male"},
}


class ManagedDatasetGenerator:
    def __init__(self, reader: PersonReader, locale: str, *, dataset: PersonaDataset | None = None) -> None:
        self._person_reader = reader
        self._locale = locale
        self._dataset = dataset

    def generate_samples(
        self,
        size: int = 1,
        evidence: dict[str, Any | list[Any]] | None = None,
        *,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Sample matching rows, optionally returning only the requested source columns.

        Column names are matched case-insensitively and returned with their source spelling.
        A projection must match at least one source column. Evidence may reference omitted columns.
        """
        parameters = []
        identifier = self._dataset.identifier if self._dataset else self._locale
        uri = self._person_reader.get_dataset_uri(identifier)
        if type(self._person_reader) is LocalPersonReader and self._dataset and not Path(uri).exists():
            command = f"data-designer download personas --locale {self._locale}"
            if self._dataset.domain:
                command += f" --domain {self._dataset.domain}"
            raise ManagedDatasetGeneratorError(f"Person dataset {identifier!r} is missing at {uri}. Run `{command}`.")
        source = "'" + uri.replace("'", "''") + "'"
        if labels := _LOCALIZED_SEX_LABELS.get(self._locale):
            source_columns = self._person_reader.execute(f"describe select * from {source}", [])["column_name"]
            if source_columns.str.lower().eq("sex").any():
                cases = " ".join(f"when '{label}' then '{canonical}'" for label, canonical in labels.items())
                source = f"(select * replace (case sex {cases} else sex end as sex) from {source})"
        projection = "*"
        if columns is not None:
            # Locale datasets can have different subsets of the requested fields.
            projection = "columns(lambda c: list_contains(list_transform(?, lambda name: lower(name)), lower(c)))"
            parameters.append(columns)
        query = f"select {projection} from {source}"
        if evidence:
            where_conditions = []
            for column, values in evidence.items():
                if values:
                    values = values if isinstance(values, list) else [values]
                    formatted_values = ["?"] * len(values)
                    condition = f"{column} IN ({', '.join(formatted_values)})"
                    where_conditions.append(condition)
                    parameters.extend(values)
            if where_conditions:
                query += " where " + " and ".join(where_conditions)
        query += f" order by random() limit {size}"

        return self._person_reader.execute(query, parameters)
