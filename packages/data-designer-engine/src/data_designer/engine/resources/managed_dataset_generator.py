# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from data_designer.engine.resources.person_reader import PersonReader

if TYPE_CHECKING:
    import pandas as pd


class ManagedDatasetGenerator:
    def __init__(self, reader: PersonReader, locale: str) -> None:
        self._person_reader = reader
        self._locale = locale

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
        uri = self._person_reader.get_dataset_uri(self._locale)
        source = f"'{uri}'"
        if self._locale == "de_DE":
            source = (
                "(select * replace (case sex when 'Weiblich' then 'Female' "
                f"when 'Männlich' then 'Male' else sex end as sex) from {source})"
            )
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
