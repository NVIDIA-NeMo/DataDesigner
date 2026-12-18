# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify collection schemas and resolve null-only fields across shards."""

from __future__ import annotations

from pathlib import Path

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.errors import InvalidFileFormatError
from data_designer.config.utils.storage_encoding import read_storage_plan
from data_designer.config.utils.storage_schema import JSON_STORAGE_METADATA_KEY, JsonStoragePlan
from data_designer.slurm.state.artifacts import CandidateArtifactVerifier, compute_candidate_schema_digest
from data_designer.slurm.state.errors import StateCorruptionError
from data_designer.slurm.state.outputs import CandidateOutputManifest


def require_compatible_candidate_schemas(
    candidates: tuple[CandidateOutputManifest, ...],
    verifier: CandidateArtifactVerifier,
) -> object:
    """Return a compatible schema with the shared JSON storage contract."""
    reference: object | None = None
    expected_plan: JsonStoragePlan | None = None
    for candidate in candidates:
        if not candidate.files:
            raise StateCorruptionError("collection candidate has no Parquet files")
        for output_file in candidate.files:
            try:
                with verifier.open_output(candidate, output_file) as source:
                    schema = lazy.pq.ParquetFile(source).schema_arrow
                plan = read_storage_plan(schema)
            except (OSError, lazy.pa.ArrowException, InvalidFileFormatError) as error:
                raise StateCorruptionError("collection candidate Parquet schema cannot be verified") from error
            if compute_candidate_schema_digest(schema) != candidate.dataset_schema_digest:
                raise StateCorruptionError("collection candidate Parquet schema does not match its manifest")
            if expected_plan is not None and plan != expected_plan:
                raise StateCorruptionError("collection candidates have incompatible JSON storage contracts")
            expected_plan = plan
            schema = schema.with_metadata(
                {JSON_STORAGE_METADATA_KEY: plan.model_dump_json().encode()} if plan.columns else None
            )
            reference = schema if reference is None else merge_candidate_schemas(reference, schema)

    if reference is None:
        raise StateCorruptionError("collection has no candidates")
    return reference


def merge_candidate_schemas(reference: object, actual: object) -> object:
    """Keep the first concrete type for nullable fields and list elements."""
    if len(reference) != len(actual):
        raise StateCorruptionError("collection candidates have incompatible schemas")
    for index, (left, right) in enumerate(zip(reference, actual, strict=True)):
        if _fields_match(left, right):
            continue
        if _can_adopt_type(left, right):
            reference = reference.set(index, right)
        elif not _can_adopt_type(right, left):
            raise StateCorruptionError("collection candidates have incompatible schemas")
    return reference


def _can_adopt_type(source: object, target: object) -> bool:
    if not _same_field_attributes(source, target):
        return False
    # A batch containing only empty lists infers a null element type.
    if source.type.id == target.type.id and (
        lazy.pa.types.is_list(source.type) or lazy.pa.types.is_large_list(source.type)
    ):
        source, target = source.type.value_field, target.type.value_field
        if not _same_field_attributes(source, target):
            return False
    return source.nullable and lazy.pa.types.is_null(source.type) and not _contains_fixed_size_list(target.type)


def _contains_fixed_size_list(dtype: object) -> bool:
    # Parquet can write null fixed-size lists that Arrow cannot read back, even inside a struct.
    return lazy.pa.types.is_fixed_size_list(dtype) or any(
        _contains_fixed_size_list(dtype.field(i).type) for i in range(dtype.num_fields)
    )


def verify_fixed_size_list_export(path: Path) -> None:
    """Check for unreadable null lists introduced when unifying batches within a shard."""
    with lazy.pq.ParquetFile(path) as parquet:
        columns = [field.name for field in parquet.schema_arrow if _contains_fixed_size_list(field.type)]
        if columns:
            for _ in parquet.iter_batches(columns=columns):
                pass


def _same_field_attributes(left: object, right: object) -> bool:
    return left.name == right.name and left.nullable == right.nullable and left.metadata == right.metadata


def _fields_match(left: object, right: object) -> bool:
    return _same_field_attributes(left, right) and _types_match(left.type, right.type)


def _types_match(left: object, right: object) -> bool:
    if left.id != right.id:
        return False
    if lazy.pa.types.is_struct(left):
        left_children = {field.name: field for field in left}
        right_children = {field.name: field for field in right}
        return (
            len(left_children) == len(left)
            and len(right_children) == len(right)
            and left_children.keys() == right_children.keys()
            and all(_fields_match(left_children[name], right_children[name]) for name in left_children)
        )
    if lazy.pa.types.is_list(left) or lazy.pa.types.is_large_list(left):
        return _fields_match(left.value_field, right.value_field)
    if lazy.pa.types.is_fixed_size_list(left):
        return left.list_size == right.list_size and _fields_match(left.value_field, right.value_field)
    if lazy.pa.types.is_map(left):
        return (
            left.keys_sorted == right.keys_sorted
            and _fields_match(left.key_field, right.key_field)
            and _fields_match(left.item_field, right.item_field)
        )
    return left.equals(right)


__all__ = ["merge_candidate_schemas", "require_compatible_candidate_schemas", "verify_fixed_size_list_export"]
