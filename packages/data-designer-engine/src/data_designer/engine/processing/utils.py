# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import copy
import json
import logging
import re
import threading
from typing import TYPE_CHECKING, Any, TypeVar, overload

import data_designer.lazy_heavy_imports as lazy

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pandas as pd

logger = logging.getLogger(__name__)

T = TypeVar("T")
K = TypeVar("K")
V = TypeVar("V")


def concat_datasets(datasets: list[pd.DataFrame]) -> pd.DataFrame:
    _verify_columns_are_unique(datasets)
    _verify_dataset_lengths_are_equal(datasets)
    emoji = " + ".join(["💾"] * len(datasets))
    logger.info(f"({emoji}) Concatenating {len(datasets)} datasets")
    return lazy.pd.concat([df for df in datasets], axis=1)


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame to one dict per row, with None for each missing text value.

    pandas 3 holds a missing value in a text column as NaN (``pd.NA`` for the ``string`` dtypes). Both are
    truthy and fail Jinja's ``is none`` test, so a missing value in a text or object column becomes None.
    Values in numeric, datetime and other columns, and values nested inside a cell, are left unchanged.

    Args:
        df: DataFrame to convert.

    Returns:
        The rows of ``df`` as dicts keyed by column name.
    """
    # Columns are addressed by position, so a repeated column name converts like any other.
    text_positions_with_missing = [
        position
        for position, dtype in enumerate(df.dtypes)
        if lazy.pd.api.types.is_string_dtype(dtype) and df.iloc[:, position].hasnans
    ]
    if text_positions_with_missing:
        df = df.copy(deep=False)
        for position in text_positions_with_missing:
            column = df.iloc[:, position]
            df.isetitem(position, column.astype(object).where(column.notna(), None))
    return df.to_dict(orient="records")


# Overloads to help static type checker better understand
# the input/output types of the deserialize_json_values function.
@overload
def deserialize_json_values(data: str) -> dict[str, Any] | list[Any] | Any: ...


@overload
def deserialize_json_values(data: list[T]) -> list[Any]: ...


@overload
def deserialize_json_values(data: dict[K, V]) -> dict[K, Any]: ...


@overload
def deserialize_json_values(data: T) -> T: ...


def deserialize_json_values(data):
    """De-serialize JSON strings in various input formats.

    This function creates a deep copy of the input data and does not mutate the original.

    Args:
        data: Input data in one of four formats:
            - Single string (JSON string to deserialize)
            - List of strings (list of JSON strings to deserialize)
            - Dictionary (potentially with nested JSON strings to deserialize)
            - Some other object that can't be deserialized.

    Returns:
        Deserialized data in the corresponding format:
            - Dictionary (when input is a single string)
            - List of dictionaries (when input is a list of strings)
            - Dictionary (when input is a dictionary, with nested JSON strings deserialized)
            - The original object (if there is no deserialization to perform)

    """
    # Create a deep copy to avoid mutating the original data
    data_copy = copy.deepcopy(data)

    # Case 1: Single string input
    if isinstance(data_copy, str):
        try:
            return json.loads(data_copy)
        except json.JSONDecodeError:
            return data_copy

    # Case 2: List of strings input
    elif isinstance(data_copy, list):
        result = []
        for item in data_copy:
            if isinstance(item, str):
                try:
                    result.append(json.loads(item))
                except json.JSONDecodeError:
                    result.append(item)
            else:
                # If list contains non-string items, recursively process them
                result.append(deserialize_json_values(item))
        return result

    # Case 3: Dictionary input with potential nested JSON strings
    elif isinstance(data_copy, dict):
        result = {}
        for key, value in data_copy.items():
            if isinstance(value, str):
                try:
                    result[key] = json.loads(value)
                except json.JSONDecodeError:
                    result[key] = value
            elif isinstance(value, (dict, list)):
                # Recursively process nested dictionaries and lists
                result[key] = deserialize_json_values(value)
            else:
                result[key] = value
        return result

    # Fallback for other data types
    else:
        return data_copy


def prepare_template_context(data: Any) -> Any:
    """Decode JSON objects and arrays stored as strings, keeping scalar strings as text.

    This is the template preparation used when ``RunConfig.keep_template_scalar_strings`` is enabled. Native
    dictionaries and lists are processed recursively. A string is replaced only when it holds a JSON object or
    array, so ``{{ column.key }}`` works on a column that stored a JSON object, while strings like "1.10",
    "true" or "null" stay text. The input is not mutated.

    Args:
        data: A record, a list, a string, or any other value.

    Returns:
        A copy of ``data`` with embedded JSON objects and arrays decoded.
    """
    if isinstance(data, str):
        try:
            loaded = json.loads(data)
        except json.JSONDecodeError:
            return data
        return loaded if isinstance(loaded, (dict, list)) else data

    if isinstance(data, list):
        return [prepare_template_context(item) for item in data]

    if isinstance(data, dict):
        return {key: prepare_template_context(value) for key, value in data.items()}

    return copy.deepcopy(data)


class TemplateContextPreparer:
    """Prepare records for template rendering according to ``RunConfig.keep_template_scalar_strings``.

    With the default coercion, records go through ``deserialize_json_values`` as before, and the first time a
    text value in one of ``columns`` is changed by it (``"1.10"`` becoming ``1.1``, ``"false"`` becoming
    ``False``), a warning names that column. Each column is reported once per preparer.

    Args:
        keep_scalar_strings: If True, use ``prepare_template_context`` instead of ``deserialize_json_values``.
        consumer: What renders the templates, used in the warning (for example "column 'summary'").
        columns: Columns the templates reference. None checks every column in the record.
    """

    def __init__(self, *, keep_scalar_strings: bool, consumer: str, columns: Iterable[str] | None = None) -> None:
        self._keep_scalar_strings = keep_scalar_strings
        self._consumer = consumer
        self._columns = None if columns is None else set(columns)
        self._warned_columns: set[str] = set()
        self._lock = threading.Lock()

    def prepare(self, record: dict[str, Any]) -> dict[str, Any]:
        if self._keep_scalar_strings:
            return prepare_template_context(record)
        prepared = deserialize_json_values(record)
        self._warn_about_coerced_columns(record, prepared)
        return prepared

    def _warn_about_coerced_columns(self, record: dict[str, Any], prepared: dict[str, Any]) -> None:
        for column, value in record.items():
            if column in self._warned_columns or (self._columns is not None and column not in self._columns):
                continue
            change = _find_coerced_scalar_string(value, prepared.get(column))
            if change is None:
                continue
            with self._lock:
                if column in self._warned_columns:
                    continue
                self._warned_columns.add(column)
            original, coerced = change
            logger.warning(
                f"⚠️ Column {column!r} has text values that are converted before rendering the templates of "
                f"{self._consumer}, for example {original!r} becomes {coerced!r}. Set "
                "RunConfig(keep_template_scalar_strings=True) to render text values as written."
            )


def _find_coerced_scalar_string(original: Any, prepared: Any) -> tuple[str, Any] | None:
    """Return the first ``(text, converted)`` pair where JSON decoding changed a scalar string."""
    if isinstance(original, str):
        if isinstance(prepared, (dict, list)) or prepared == original:
            return None
        return original, prepared
    if isinstance(original, dict) and isinstance(prepared, dict):
        for key, value in original.items():
            change = _find_coerced_scalar_string(value, prepared.get(key))
            if change is not None:
                return change
    elif isinstance(original, list) and isinstance(prepared, list):
        for value, prepared_value in zip(original, prepared):
            change = _find_coerced_scalar_string(value, prepared_value)
            if change is not None:
                return change
    return None


def parse_list_string(text: str) -> list[str]:
    """Parse a list from a string, handling JSON arrays, Python lists, and trailing commas."""
    text = text.strip()

    # Try JSON first
    try:
        list_obj = json.loads(text)
        if isinstance(list_obj, list):
            return _clean_whitespace(list_obj)
    except json.JSONDecodeError:
        pass

    # Remove trailing commas before closing brackets (common in JSON-like strings)
    text_cleaned = re.sub(r",\s*]", "]", text)
    text_cleaned = re.sub(r",\s*}", "}", text_cleaned)

    # Try JSON again with cleaned text
    try:
        return _clean_whitespace(json.loads(text_cleaned))
    except json.JSONDecodeError:
        pass

    # Try Python literal eval (handles single quotes)
    try:
        return _clean_whitespace(ast.literal_eval(text_cleaned))
    except (ValueError, SyntaxError):
        pass

    # If all else fails, return the original text
    return [text.strip()]


def _clean_whitespace(texts: list[str]) -> list[str]:
    return [text.strip() for text in texts]


def _verify_columns_are_unique(datasets: list[pd.DataFrame]) -> None:
    joined_columns = set()
    for df in datasets:
        columns = set(df.columns)
        overlapping_columns = joined_columns & columns
        if len(overlapping_columns) > 0:
            raise ValueError(
                f"🛑 Input datasets have overlapping columns: {overlapping_columns} "
                "Please ensure that the column names are unique."
            )
        joined_columns.update(columns)


def _verify_dataset_lengths_are_equal(datasets: list[pd.DataFrame]) -> None:
    if len(set([len(df) for df in datasets])) > 1:
        raise ValueError(
            "🛑 Input datasets have different lengths. Please ensure that the datasets have the same number of rows."
        )
