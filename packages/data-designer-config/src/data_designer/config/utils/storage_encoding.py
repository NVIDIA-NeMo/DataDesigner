# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.errors import InvalidFileFormatError
from data_designer.config.utils.storage_schema import (
    JSON_SEED_FIELD_TYPES_ATTR,
    JSON_STORAGE_METADATA_KEY,
    JSON_STORAGE_RUN_KEY,
    JsonStoragePlan,
)

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa


def read_storage_plan(schema: pa.Schema) -> JsonStoragePlan:
    """Read and validate the versioned contract embedded in a Parquet schema."""
    payload = (schema.metadata or {}).get(JSON_STORAGE_METADATA_KEY)
    if payload is None:
        return JsonStoragePlan()
    try:
        data = json.loads(payload)
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("Unsupported JSON storage contract version")
        plan = JsonStoragePlan.model_validate(data)
        if len(schema.names) != len(set(schema.names)):
            raise ValueError("JSON storage metadata requires unique column names")
        if set(plan.columns) - set(schema.names):
            raise ValueError("JSON storage metadata references missing columns")
        for name, paths in plan.columns.items():
            for path in paths:
                _validate_storage_path(schema.field(name).type, path)
        return plan
    except (ValueError, TypeError, ValidationError, RecursionError) as exc:
        raise InvalidFileFormatError("Invalid or unsupported DD JSON storage metadata") from exc


def read_dataframe_storage_plan(dataframe: pd.DataFrame) -> JsonStoragePlan:
    """Validate a logical DataFrame's carried contract and keep its present columns.

    Raises:
        InvalidFileFormatError: If the carried JSON storage contract is malformed.
    """
    try:
        plan = JsonStoragePlan.model_validate(dataframe.attrs.get(JSON_STORAGE_RUN_KEY, {}))
    except (ValueError, TypeError) as exc:
        raise InvalidFileFormatError("Invalid or unsupported DD JSON storage metadata in DataFrame") from exc
    return plan.restrict_to_columns(list(dataframe.columns))


def validate_storage_plans(schemas: list[pa.Schema]) -> JsonStoragePlan:
    """Require matching encoding contracts before combining files."""
    expected: JsonStoragePlan | None = None
    for schema in schemas:
        plan = read_storage_plan(schema)
        if expected is not None and plan != expected:
            raise InvalidFileFormatError("Incompatible JSON storage contracts across Parquet files")
        expected = plan
    return expected or JsonStoragePlan()


def create_logical_dataframe(
    records: list[dict[str, Any]],
    json_columns: list[str],
    *,
    index: list[int] | None = None,
    column_dtypes: Mapping[str, pd.ArrowDtype | str] | None = None,
    exact_integers: bool = True,
) -> pd.DataFrame:
    """Build rows with their declared dtypes and object dtype for logical JSON values.

    pandas infers float64 for integers beside a missing value, which rounds those
    beyond 2**53. Unless ``exact_integers`` is False, such columns use an Arrow integer dtype.
    """
    dtypes = {**(column_dtypes or {}), **dict.fromkeys(json_columns, object)}
    protected = [name for name in dtypes if any(name in row for row in records)]
    if not protected:
        frame = lazy.pd.DataFrame(records, index=index)
        return _restore_exact_integers(frame, records) if exact_integers else frame
    column_names = list(dict.fromkeys(name for row in records for name in row))
    native_records = [{name: value for name, value in row.items() if name not in protected} for row in records]
    frame = lazy.pd.DataFrame(native_records, index=index)
    if exact_integers:
        frame = _restore_exact_integers(frame, native_records)
    for name in protected:
        frame[name] = lazy.pd.Series([row.get(name) for row in records], index=frame.index, dtype=dtypes[name])
    return frame.loc[:, column_names]


def _restore_exact_integers(frame: pd.DataFrame, records: list[dict[str, Any]]) -> pd.DataFrame:
    for name in frame.columns[frame.dtypes == "float64"]:
        values = [row.get(name) for row in records]
        if (dtype := _nullable_integer_dtype(values)) is not None:
            values = [None if lazy.pd.isna(value) else value for value in values]
            frame[name] = lazy.pd.Series(values, index=frame.index, dtype=dtype)
    return frame


def _nullable_integer_dtype(values: list[Any]) -> pd.ArrowDtype | None:
    """Return the Arrow dtype that holds every value, or None unless all present values are integers."""
    if not all(isinstance(value, Integral) or lazy.pd.isna(value) for value in values):
        return None
    integers = [int(value) for value in values if isinstance(value, Integral)]
    if not integers:
        return None
    for dtype in (lazy.np.int64, lazy.np.uint64):
        limits = lazy.np.iinfo(dtype)
        if limits.min <= min(integers) and max(integers) <= limits.max:
            return lazy.pd.ArrowDtype(lazy.pa.from_numpy_dtype(dtype))
    return None


def encode_storage_table(dataframe: pd.DataFrame, plan: JsonStoragePlan) -> pa.Table:
    """Encode a storage copy, fixing leaf types even for empty/null-only batches."""
    active = plan.restrict_to_columns(list(dataframe.columns))
    frame = dataframe.copy(deep=False)
    source_types = frame.attrs.pop(JSON_SEED_FIELD_TYPES_ATTR, {})
    leaf_types = {}
    for name, paths in active.columns.items():
        types = {tuple(path): lazy.pa.string() for path in paths}
        values = []
        for row, value in enumerate(dataframe[name]):
            try:
                for path in paths:
                    value = _transform_value(value, path, _encode_json_leaf)
                values.append(value)
            except (ValueError, TypeError, RecursionError) as exc:
                raise InvalidFileFormatError(f"Cannot encode JSON storage column {name!r}, row {row}: {exc}") from exc
        source = None
        if name in source_types:
            source = lazy.pa.ipc.read_schema(lazy.pa.BufferReader(bytes.fromhex(source_types[name]))).field(0).type
            for path, dtype in integer_leaves(source):
                if any(path[: len(json_path)] == json_path for json_path in paths):
                    continue
                as_integer = partial(_integer_scalar, dtype=dtype)
                try:
                    typed = [_transform_value(value, path, as_integer) for value in values]
                except (TypeError, ValueError, OverflowError):
                    # A processor can replace a native field with values of a different type.
                    continue
                values = typed
                types[tuple(path)] = dtype
        leaf_types[name] = (types, source)
        frame[name] = lazy.pd.Series(values, index=frame.index, dtype=object)
    table = lazy.pa.Table.from_pandas(frame, preserve_index=False)
    for name, (types, source) in leaf_types.items():
        index = table.schema.get_field_index(name)
        field = table.schema.field(index)
        dtype = _build_storage_type(field.type, types, source)
        table = table.set_column(
            index, field.with_type(dtype), lazy.pa.array(frame[name].tolist(), type=dtype, from_pandas=True)
        )
    nested = [i for i, field in enumerate(table.schema) if lazy.pa.types.is_nested(field.type)]
    for index in nested:
        column = table.column(index)
        dtype = _parquet_list_type(column.type)
        if dtype != column.type:
            chunks = [_normalize_parquet_lists(chunk, dtype) for chunk in column.chunks]
            compacted = lazy.pa.chunked_array(chunks, type=dtype)
            table = table.set_column(index, table.field(index).with_type(dtype), compacted)
    if nested:
        table = _prepare_table_for_pandas(table)
    if active.columns:
        table = table.replace_schema_metadata(
            {
                **(table.schema.metadata or {}),
                JSON_STORAGE_METADATA_KEY: active.model_dump_json().encode(),
            }
        )
    return table


def _parquet_list_type(dtype: pa.DataType) -> pa.DataType:
    """Keep list types consistent across batches regardless of where nulls occur."""
    if lazy.pa.types.is_struct(dtype):
        return lazy.pa.struct([field.with_type(_parquet_list_type(field.type)) for field in dtype])
    if lazy.pa.types.is_list(dtype) or lazy.pa.types.is_large_list(dtype) or lazy.pa.types.is_fixed_size_list(dtype):
        field = dtype.value_field.with_type(_parquet_list_type(dtype.value_type))
        return lazy.pa.large_list(field) if lazy.pa.types.is_large_list(dtype) else lazy.pa.list_(field)
    return dtype


def _normalize_parquet_lists(array: pa.Array, dtype: pa.DataType) -> pa.Array:
    if array.type == dtype:
        return array
    if lazy.pa.types.is_struct(dtype):
        # Lists need the parent mask to compact hidden values. Applying it to
        # unchanged siblings can introduce nulls into required fields.
        flattened = array.flatten()
        children = [
            array.field(i) if flattened[i].type == field.type else _normalize_parquet_lists(flattened[i], field.type)
            for i, field in enumerate(dtype)
        ]
        return lazy.pa.StructArray.from_arrays(children, type=dtype, mask=array.is_null())

    # Parquet requires null lists to occupy zero slots. A cast alone keeps the
    # fixed-width offsets, so rebuild them from the lengths of the visible lists.
    lengths = array.value_lengths().fill_null(0).to_numpy()
    offsets = lazy.np.cumsum(lazy.np.insert(lengths, 0, 0))
    values = _normalize_parquet_lists(array.flatten(), dtype.value_type)
    list_array = lazy.pa.LargeListArray if lazy.pa.types.is_large_list(dtype) else lazy.pa.ListArray
    return list_array.from_arrays(offsets, values, type=dtype, mask=array.is_null())


def create_seed_dataframe(table: pa.Table) -> pd.DataFrame:
    """Preserve Arrow integers in seed rows, leaving other types to pandas."""
    frame, _ = _convert_arrow_table(table, types_mapper=_seed_arrow_dtype)
    return frame


def _seed_arrow_dtype(dtype: pa.DataType) -> pd.ArrowDtype | None:
    return lazy.pd.ArrowDtype(dtype) if next(integer_leaves(dtype), None) is not None else None


def _convert_arrow_table(
    table: pa.Table, *, types_mapper: Callable[[pa.DataType], pd.ArrowDtype | None]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    # pandas' ArrowDtype conversion casts even identical types, which can corrupt
    # nested null children in Arrow. Wrap nested arrays directly without a cast.
    nested_columns = [
        field.name
        for field in table.schema
        if lazy.pa.types.is_nested(field.type) and types_mapper(field.type) is not None
    ]
    frame = _prepare_table_for_pandas(table.drop(nested_columns)).to_pandas(types_mapper=types_mapper)
    column_labels: dict[str, Any] = {}
    if nested_columns:
        # An empty schema-only conversion restores pandas labels without touching
        # real nested buffers. Physical Arrow names need not be pandas labels.
        template = _prepare_table_for_pandas(table.schema.empty_table()).to_pandas(types_mapper=lazy.pd.ArrowDtype)
        index_fields = [
            name
            for name in (table.schema.pandas_metadata or {}).get("index_columns", [])
            if isinstance(name, str) and name in table.column_names
        ]
        data_fields = [name for name in table.column_names if name not in index_fields]
        column_labels = dict(zip(data_fields, template.columns, strict=True))
        if any(name in nested_columns for name in index_fields):
            index_arrays = [lazy.pd.arrays.ArrowExtensionArray(table[name]) for name in index_fields]
            frame.index = (
                lazy.pd.Index(index_arrays[0], name=template.index.name)
                if len(index_arrays) == 1
                else lazy.pd.MultiIndex.from_arrays(index_arrays, names=template.index.names)
            )
        for name in nested_columns:
            if name not in index_fields:
                frame[column_labels[name]] = lazy.pd.Series(
                    lazy.pd.arrays.ArrowExtensionArray(table[name]), index=frame.index
                )
        frame = frame.reindex(columns=template.columns)
    return frame, column_labels


def decode_storage_table(table: pa.Table) -> pd.DataFrame:
    """Restore logical JSON values without guessing from ordinary string contents."""
    plan = read_storage_plan(table.schema)
    frame, column_labels = _convert_arrow_table(table, types_mapper=lazy.pd.ArrowDtype)
    seed_field_types = {}
    for name, paths in plan.columns.items():
        dtype = table.schema.field(name).type
        if next(integer_leaves(dtype), None) is not None:
            seed_field_types[name] = _field_type_hint(dtype)
        values = []
        for row, value in enumerate(table[name].to_pylist()):
            try:
                for path in paths:
                    value = _transform_value(value, path, _decode_json_leaf, decode=True)
                values.append(value)
            except (ValueError, TypeError, RecursionError) as exc:
                raise InvalidFileFormatError(f"Cannot decode JSON storage column {name!r}, row {row}: {exc}") from exc
        frame[column_labels.get(name, name)] = lazy.pd.Series(values, index=frame.index, dtype=object)
    if seed_field_types:
        frame.attrs[JSON_SEED_FIELD_TYPES_ATTR] = seed_field_types
    if plan.columns:
        frame.attrs[JSON_STORAGE_RUN_KEY] = plan.model_dump()
    return frame


def decode_storage_dataframe(dataframe: pd.DataFrame, plan: JsonStoragePlan) -> pd.DataFrame:
    """Decode query-engine batches after their file metadata has been discovered."""
    frame = dataframe.copy(deep=False)
    seed_field_types = {}
    for name, paths in plan.restrict_to_columns(list(frame.columns)).columns.items():
        dtype = frame[name].dtype
        if isinstance(dtype, lazy.pd.ArrowDtype) and next(integer_leaves(dtype.pyarrow_dtype), None) is not None:
            seed_field_types[name] = _field_type_hint(dtype.pyarrow_dtype)
        values = []
        for value in frame[name]:
            for path in paths:
                value = _transform_value(value, path, _decode_json_leaf, decode=True)
            values.append(value)
        frame[name] = lazy.pd.Series(values, index=frame.index, dtype=object)
    if seed_field_types:
        frame.attrs[JSON_SEED_FIELD_TYPES_ATTR] = seed_field_types
    if plan.columns:
        frame.attrs[JSON_STORAGE_RUN_KEY] = plan.model_dump()
    return frame


def read_encoded_parquet(path: Path, schemas: list[pa.Schema]) -> pd.DataFrame:
    """Read annotated files individually to retain and validate each file's metadata."""
    plan = validate_storage_plans(schemas)
    dataset = lazy.pq.ParquetDataset(path)
    frames = []
    for fragment in sorted(dataset.fragments, key=lambda item: item.path):
        schema = fragment.physical_schema
        for field in dataset.schema:
            if field.name not in schema.names:
                schema = schema.append(field)
        frames.append(decode_storage_table(fragment.to_table(schema=schema)))
    frame = lazy.pd.concat(frames, ignore_index=True)
    frame.attrs[JSON_STORAGE_RUN_KEY] = plan.model_dump()
    return frame


def _prepare_table_for_pandas(table: pa.Table) -> pa.Table:
    metadata = table.schema.pandas_metadata
    if metadata is None:
        return table
    fields = set(table.column_names)
    metadata["columns"] = [
        column for column in metadata["columns"] if column.get("field_name", column["name"]) in fields
    ]
    metadata["index_columns"] = [
        index for index in metadata["index_columns"] if not isinstance(index, str) or index in fields
    ]
    # pandas cannot parse nested dtype strings like "list<item: int64>[pyarrow]".
    # Keep the Arrow schema intact and use a portable pandas hint for default readers.
    nested = {field.name for field in table.schema if lazy.pa.types.is_nested(field.type)}
    for column in metadata["columns"]:
        name = column.get("field_name", column["name"])
        if (name in nested or name in metadata["index_columns"]) and column["numpy_type"].endswith("[pyarrow]"):
            column["numpy_type"] = "object"
    updated = {**table.schema.metadata, b"pandas": json.dumps(metadata).encode()}
    if not table.num_columns:
        # Arrow loses the row count when replacing metadata on a zero-column
        # table. A temporary null column retains it without materializing cells.
        return table.append_column("", lazy.pa.nulls(table.num_rows)).replace_schema_metadata(updated).drop([""])
    return table.replace_schema_metadata(updated)


def integer_leaves(dtype: pa.DataType) -> Iterator[tuple[list[str | None], pa.DataType]]:
    """Yield each native integer's path and Arrow type; None traverses list elements."""
    if lazy.pa.types.is_integer(dtype):
        yield [], dtype
    elif lazy.pa.types.is_struct(dtype):
        for field in dtype:
            for path, leaf_type in integer_leaves(field.type):
                yield [field.name, *path], leaf_type
    elif lazy.pa.types.is_list(dtype) or lazy.pa.types.is_large_list(dtype) or lazy.pa.types.is_fixed_size_list(dtype):
        for path, leaf_type in integer_leaves(dtype.value_type):
            yield [None, *path], leaf_type


def _field_type_hint(dtype: pa.DataType) -> str:
    # pandas can serialize DataFrame attrs. Store the physical type as a JSON-safe
    # hint while decoding the JSON sibling forces the logical column to object dtype.
    return lazy.pa.schema([("", dtype)]).serialize().to_pybytes().hex()


def _integer_scalar(value: Any, *, dtype: pa.DataType) -> pa.Scalar:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Value no longer matches the seed integer type")
    return lazy.pa.scalar(value, type=dtype)


def _encode_json_leaf(value: Any) -> str:
    _validate_json_value(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _decode_json_leaf(value: Any) -> Any:
    if not isinstance(value, str):
        raise TypeError("Expected JSON text at an encoded leaf")
    decoded = json.loads(value)
    _validate_json_value(decoded)
    return decoded


def _transform_value(
    value: Any, path: list[str | None], transform: Callable[[Any], Any], *, decode: bool = False
) -> Any:
    if value is None or value is lazy.pd.NA or (decode and isinstance(value, float) and math.isnan(value)):
        return None
    if not path:
        return transform(value)
    head, *tail = path
    if head is None:
        if not isinstance(value, list):
            # DuckDB/pandas can expose list columns as NumPy arrays.
            if decode and isinstance(value, lazy.np.ndarray):
                value = value.tolist()
            else:
                raise TypeError("Expected a list on a JSON storage traversal path")
        return [_transform_value(item, tail, transform, decode=decode) for item in value]
    if not isinstance(value, dict):
        raise TypeError("Expected an object on a JSON storage traversal path")
    result = value.copy()
    if head in result:
        result[head] = _transform_value(result[head], tail, transform, decode=decode)
    return result


def _validate_storage_path(dtype: pa.DataType, path: list[str | None]) -> None:
    if not path:
        if not (lazy.pa.types.is_string(dtype) or lazy.pa.types.is_large_string(dtype)):
            raise ValueError("JSON storage leaves must have an Arrow UTF-8 string type")
        return
    head, *tail = path
    if head is None:
        if not (lazy.pa.types.is_list(dtype) or lazy.pa.types.is_large_list(dtype)):
            raise ValueError("JSON storage traversal requires an Arrow list")
        _validate_storage_path(dtype.value_type, tail)
        return
    if not lazy.pa.types.is_struct(dtype):
        raise ValueError("JSON storage traversal requires an Arrow struct")
    indices = [index for index, field in enumerate(dtype) if field.name == head]
    if len(indices) != 1:
        raise ValueError("JSON storage traversal references a missing or duplicate struct field")
    _validate_storage_path(dtype.field(indices[0]).type, tail)


def _validate_json_value(value: Any) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_value(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _validate_json_value(item)
        return
    raise TypeError("JSON storage requires string-keyed objects, lists, and finite JSON scalar values")


def _build_storage_type(
    dtype: pa.DataType, paths: dict[tuple[str | None, ...], pa.DataType], source: pa.DataType | None = None
) -> pa.DataType:
    if source is not None and lazy.pa.types.is_null(dtype):
        dtype = source
    if () in paths:
        return paths[()]
    if any(path[0] is None for path in paths):
        if not all(path[0] is None for path in paths):
            raise InvalidFileFormatError("Conflicting list/object storage paths")
        if lazy.pa.types.is_null(dtype):
            child = lazy.pa.null()
        elif (
            lazy.pa.types.is_list(dtype)
            or lazy.pa.types.is_large_list(dtype)
            or lazy.pa.types.is_fixed_size_list(dtype)
        ):
            child = dtype.value_type
        else:
            raise InvalidFileFormatError("JSON storage path expects an Arrow list")
        child = _build_storage_type(child, {p[1:]: t for p, t in paths.items()}, getattr(source, "value_type", None))
        if lazy.pa.types.is_large_list(dtype):
            return lazy.pa.large_list(child)
        if lazy.pa.types.is_fixed_size_list(dtype):
            return lazy.pa.list_(child, dtype.list_size)
        return lazy.pa.list_(child)
    if lazy.pa.types.is_null(dtype):
        fields: dict[str, Any] = {}
    elif lazy.pa.types.is_struct(dtype):
        fields = {field.name: field for field in dtype}
    else:
        raise InvalidFileFormatError("JSON storage path expects an Arrow struct")
    source_fields = {f.name: f for f in source} if source is not None and lazy.pa.types.is_struct(source) else {}
    if source_fields:
        # All-null structs already use the source above. For populated structs,
        # keep the order of surviving fields without undoing a removal or rename.
        retained = {}
        for name, field in source_fields.items():
            if name in fields:
                inferred = fields.pop(name)
                retained[name] = field if lazy.pa.types.is_null(inferred.type) else inferred
        fields = retained | fields
    for name in dict.fromkeys(path[0] for path in paths):
        children = {p[1:]: t for p, t in paths.items() if p[0] == name}
        # JSON paths are required by the storage contract. Native integer paths are hints only.
        if name not in fields and all(lazy.pa.types.is_integer(t) for t in children.values()):
            continue
        field = fields.get(name, lazy.pa.field(name, lazy.pa.null()))
        fields[name] = field.with_type(
            _build_storage_type(
                field.type,
                children,
                source_fields[name].type if name in source_fields else None,
            )
        )
    return lazy.pa.struct(list(fields.values()))
