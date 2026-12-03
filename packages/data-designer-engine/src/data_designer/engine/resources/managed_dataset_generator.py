# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from data_designer.engine.resources.person_reader import PersonReader

if TYPE_CHECKING:
    import pandas as pd


# Localized labels in the published datasets, ordered as Female, Male.
_LOCALIZED_SEX_LABELS = {
    "de_DE": ("Weiblich", "Männlich"),
    "es_SV": ("Femenino", "Masculino"),
    "ja_JP": ("女", "男"),
    "pt_BR": ("Feminino", "Masculino"),
    "vi_VN": ("Nữ", "Nam"),
}


class ManagedDatasetGenerator:
    def __init__(self, reader: PersonReader, locale: str) -> None:
        self._person_reader = reader
        self._locale = locale

    def generate_samples(
        self,
        size: int = 1,
        evidence: dict[str, Any | list[Any]] | None = None,
    ) -> pd.DataFrame:
        parameters = []
        uri = self._person_reader.get_dataset_uri(self._locale)
        source = f"'{uri}'"
        if labels := _LOCALIZED_SEX_LABELS.get(self._locale):
            columns = self._person_reader.execute(f"describe select * from {source}", [])["column_name"]
            if columns.str.lower().eq("sex").any():
                female, male = labels
                source = (
                    f"(select * replace (case sex when '{female}' then 'Female' "
                    f"when '{male}' then 'Male' else sex end as sex) from {source})"
                )
        query = f"select * from {source}"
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
