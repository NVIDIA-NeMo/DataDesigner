# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.storage_encoding import create_logical_dataframe
from data_designer.config.utils.storage_schema import JSON_SEED_FIELD_TYPES_ATTR
from data_designer.engine.dataset_builders.utils.skip_tracker import strip_skip_metadata_from_records
from data_designer.engine.processing.utils import dataframe_to_records

if TYPE_CHECKING:
    import pandas as pd

    from data_designer.engine.storage.artifact_storage import ArtifactStorage

logger = logging.getLogger(__name__)


class RowGroupBufferManager:
    """Per-row-group buffer manager for the async dataset builder.

    Each active row group gets its own ``list[dict]`` buffer. Cell-level
    writes (``update_cell``) are the only write path — whole-record replacement
    is unsafe under parallel column execution.

    This class is used by the async scheduler.
    """

    def __init__(
        self,
        artifact_storage: ArtifactStorage,
        initial_actual_num_records: int = 0,
        initial_total_num_batches: int = 0,
        plugin_columns: tuple[tuple[str, ...], ...] = (),
    ) -> None:
        self._buffers: dict[int, list[dict]] = {}
        self._column_dtypes: dict[int, dict[str, pd.ArrowDtype]] = {}
        self._json_seed_field_types: dict[int, dict[str, str]] = {}
        self._row_group_sizes: dict[int, int] = {}
        self._dropped: dict[int, set[int]] = {}
        self._artifact_storage = artifact_storage
        self._plugin_columns = plugin_columns
        self._actual_num_records: int = initial_actual_num_records
        self._total_num_batches: int = initial_total_num_batches

    def init_row_group(self, row_group: int, size: int) -> None:
        """Allocate a buffer for *row_group* with *size* empty rows."""
        self._buffers[row_group] = [{} for _ in range(size)]
        self._row_group_sizes[row_group] = size
        self._column_dtypes[row_group] = {}
        self._json_seed_field_types[row_group] = {}
        self._dropped.setdefault(row_group, set())

    def update_cell(self, row_group: int, row_index: int, column: str, value: Any) -> None:
        """Write a single cell value. Thread-safe within the asyncio event loop."""
        self._buffers[row_group][row_index][column] = value

    def update_batch(
        self,
        row_group: int,
        column: str,
        values: list[Any],
        *,
        dtype: object = None,
        json_seed_field_type: str | None = None,
    ) -> None:
        """Write a full column for all rows in a row group."""
        buf = self._buffers[row_group]
        if len(values) != len(buf):
            raise ValueError(
                f"update_batch received {len(values)} values but row group {row_group} has {len(buf)} rows."
            )
        if isinstance(dtype, lazy.pd.ArrowDtype):
            self._column_dtypes[row_group][column] = dtype
        else:
            self._column_dtypes[row_group].pop(column, None)
        if json_seed_field_type:
            self._json_seed_field_types[row_group][column] = json_seed_field_type
        else:
            self._json_seed_field_types[row_group].pop(column, None)
        for ri, val in enumerate(values):
            buf[ri][column] = val

    def get_row(self, row_group: int, row_index: int) -> dict[str, Any]:
        return self._buffers[row_group][row_index]

    def has_row_group(self, row_group: int) -> bool:
        return row_group in self._buffers

    def get_dataframe(
        self, row_group: int, *, row_indices: list[int] | None = None, plugin_columns: tuple[tuple[str, ...], ...] = ()
    ) -> pd.DataFrame:
        """Materialize logical rows, stripping skip metadata and preserving JSON cell types.

        By default, exclude dropped rows and use a fresh index. Explicit row indices
        select the requested slots and retain their indices for batch generators.
        """
        buffer = self._buffers[row_group]
        if row_indices is None:
            dropped = self._dropped.get(row_group, set())
            rows = [row for i, row in enumerate(buffer) if i not in dropped]
        else:
            rows = [buffer[i] for i in row_indices]
        frame = create_logical_dataframe(
            strip_skip_metadata_from_records(rows),
            list(self._artifact_storage.json_storage.columns),
            index=row_indices,
            column_dtypes=self._column_dtypes[row_group],
        )
        if plugin_columns and len(frame):
            # A plugin may omit an optional side effect on every row in a shard.
            outputs = dict.fromkeys(
                name for group in plugin_columns for name in group if name != group[0] or name in frame
            )
            other = [name for name in frame if name not in outputs]
            frame = frame.reindex(columns=[*other, *outputs])
            for name in outputs:
                if frame[name].dtype.kind == "f" and frame[name].isna().all():
                    frame[name] = None
        if field_types := self._json_seed_field_types[row_group]:
            frame.attrs[JSON_SEED_FIELD_TYPES_ATTR] = field_types.copy()
        return frame

    def replace_dataframe(self, row_group: int, df: pd.DataFrame) -> None:
        """Replace the buffer for a row group from a DataFrame (non-dropped rows only).

        If *df* has fewer rows than active slots, trailing slots are marked as dropped.
        """
        dropped = self._dropped.get(row_group, set())
        records = dataframe_to_records(df)
        self._json_seed_field_types[row_group] = {
            name: fields for name, fields in df.attrs.get(JSON_SEED_FIELD_TYPES_ATTR, {}).items() if name in df
        }
        self._column_dtypes[row_group] = {
            col: dtype for col, dtype in df.dtypes.items() if isinstance(dtype, lazy.pd.ArrowDtype)
        }
        buf_idx = 0
        for ri in range(self._row_group_sizes[row_group]):
            if ri in dropped:
                continue
            if buf_idx < len(records):
                self._buffers[row_group][ri] = records[buf_idx]
            else:
                self._dropped.setdefault(row_group, set()).add(ri)
            buf_idx += 1

    def drop_row(self, row_group: int, row_index: int) -> None:
        self._dropped.setdefault(row_group, set()).add(row_index)

    def is_dropped(self, row_group: int, row_index: int) -> bool:
        return row_index in self._dropped.get(row_group, set())

    def free_row_group(self, row_group: int) -> None:
        """Release buffer memory for a row group without writing to disk."""
        self._buffers.pop(row_group, None)
        self._dropped.pop(row_group, None)
        self._row_group_sizes.pop(row_group, None)
        self._column_dtypes.pop(row_group, None)
        self._json_seed_field_types.pop(row_group, None)

    def checkpoint_row_group(
        self,
        row_group: int,
        on_complete: Callable[[str | None], None] | None = None,
    ) -> None:
        """Write the row group to parquet and free memory."""
        df = self.get_dataframe(row_group, plugin_columns=self._plugin_columns)
        final_path = None
        if len(df) > 0:
            # Runtime import: needed at call site; module-level would cause circular import
            from data_designer.engine.storage.artifact_storage import BatchStage

            self._artifact_storage.write_batch_to_parquet_file(
                batch_number=row_group,
                dataframe=df,
                batch_stage=BatchStage.PARTIAL_RESULT,
            )
            final_path = self._artifact_storage.move_partial_result_to_final_file_path(row_group)
            self._actual_num_records += len(df)
            self._total_num_batches += 1
        else:
            logger.warning(f"Row group {row_group} has no records to write after drops.")

        if on_complete:
            on_complete(final_path)

        self.free_row_group(row_group)

    def write_metadata(
        self, target_num_records: int, buffer_size: int, original_target_num_records: int | None = None
    ) -> None:
        """Write final metadata after all row groups are checkpointed."""
        self._artifact_storage.write_metadata(
            {
                "target_num_records": target_num_records,
                "original_target_num_records": original_target_num_records or target_num_records,
                "actual_num_records": self._actual_num_records,
                "total_num_batches": self._total_num_batches,
                "buffer_size": buffer_size,
                "dataset_name": self._artifact_storage.dataset_name,
                "file_paths": self._artifact_storage.get_file_paths(),
                "num_completed_batches": self._total_num_batches,
            }
        )

    @property
    def actual_num_records(self) -> int:
        return self._actual_num_records
