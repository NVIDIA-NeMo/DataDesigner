# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.seed import IndexRange, PartitionBlock, SamplingStrategy
from data_designer.engine.column_generators.generators.base import FromScratchColumnGenerator, GenerationStrategy
from data_designer.engine.column_generators.utils.errors import SeedDatasetError
from data_designer.engine.context import current_row_group_start_offset, format_row_group_tag
from data_designer.engine.dataset_builders.multi_column_configs import SeedDatasetMultiColumnConfig
from data_designer.engine.processing.utils import concat_datasets
from data_designer.engine.resources.seed_reader import seed_batch_to_dataframe
from data_designer.logging import LOG_INDENT

if TYPE_CHECKING:
    import pandas as pd

MAX_ZERO_RECORD_RESPONSE_FACTOR = 2

logger = logging.getLogger(__name__)


class SeedDatasetColumnGenerator(FromScratchColumnGenerator[SeedDatasetMultiColumnConfig]):
    @staticmethod
    def get_generation_strategy() -> GenerationStrategy:
        return GenerationStrategy.FULL_COLUMN

    @property
    def is_order_dependent(self) -> bool:
        return True

    @property
    def num_records_sampled(self) -> int:
        return self._num_records_sampled

    def generate(self, data: pd.DataFrame) -> pd.DataFrame:
        return concat_datasets([self.generate_from_scratch(len(data)), data])

    def generate_from_scratch(self, num_records: int) -> pd.DataFrame:
        if num_records <= 0:
            raise ValueError("🛑 `num_records` must be positive.")

        row_group_start_offset = current_row_group_start_offset.get()
        if self.config.sampling_strategy == SamplingStrategy.ORDERED and row_group_start_offset is not None:
            self._df_remaining = None
            self._reset_batch_reader(num_records, record_offset=self.config.start_offset + row_group_start_offset)
        elif self._batch_reader is None:
            self._reset_batch_reader(num_records, record_offset=self.config.start_offset)

        return self._sample_records(num_records)

    def _initialize(self) -> None:
        self._num_records_sampled = 0
        self._batch_reader = None
        self._df_remaining = None
        self._seed_dataset_size = self.resource_provider.seed_reader.get_seed_dataset_size()
        self._index_range = self._resolve_index_range()

    def _validate_selection_strategy(self) -> None:
        err_msg = None
        if self.config.selection_strategy is not None:
            if (
                isinstance(self.config.selection_strategy, IndexRange)
                and self.config.selection_strategy.end >= self._seed_dataset_size
            ):
                err_msg = f"Selection strategy 'end' index {self.config.selection_strategy.end} is out of bounds for dataset size {self._seed_dataset_size}"
            elif (
                isinstance(self.config.selection_strategy, PartitionBlock)
                and self.config.selection_strategy.num_partitions > self._seed_dataset_size
            ):
                err_msg = f"Selection strategy 'num_partitions' {self.config.selection_strategy.num_partitions} is out of bounds for dataset size {self._seed_dataset_size}"
            if err_msg is not None:
                raise SeedDatasetError(err_msg)

    def _resolve_index_range(self) -> IndexRange | None:
        self._validate_selection_strategy()
        index_range = None
        if self.config.selection_strategy is not None:
            if isinstance(self.config.selection_strategy, IndexRange):
                index_range = self.config.selection_strategy
            elif isinstance(self.config.selection_strategy, PartitionBlock):
                index_range = self.config.selection_strategy.to_index_range(self._seed_dataset_size)
        return index_range

    def _reset_batch_reader(self, num_records: int, *, record_offset: int = 0) -> None:
        shuffle = self.config.sampling_strategy == SamplingStrategy.SHUFFLE
        self._batch_reader = self.resource_provider.seed_reader.create_batch_reader(
            batch_size=num_records,
            index_range=self._index_range_at_offset(record_offset),
            shuffle=shuffle,
        )

    def _index_range_at_offset(self, record_offset: int) -> IndexRange | None:
        # ORDERED sampling cycles through the index range when more records are
        # requested than the selection contains. ``record_offset`` is the count
        # of records already produced for prior row groups, so it may exceed
        # ``selected_size`` after one or more full cycles. Modulo by selection
        # size gives the next read position within the current cycle; when it
        # lands at 0 we fall back to the original range so the next read starts
        # at ``selected_start`` like a fresh cycle.
        if record_offset <= 0:
            return self._index_range

        selected_start = self._index_range.start if self._index_range is not None else 0
        selected_end = self._index_range.end if self._index_range is not None else self._seed_dataset_size - 1
        selected_size = selected_end - selected_start + 1
        if selected_size <= 0:
            return self._index_range

        relative_offset = record_offset % selected_size
        if relative_offset == 0:
            return self._index_range
        return IndexRange(start=selected_start + relative_offset, end=selected_end)

    def _sample_records(self, num_records: int) -> pd.DataFrame:
        logger.info(f"🌱 {format_row_group_tag()}Sampling {num_records} records from seed dataset")
        logger.info(f"{LOG_INDENT}seed dataset size: {self._seed_dataset_size} records")
        logger.info(f"{LOG_INDENT}sampling strategy: {self.config.sampling_strategy}")
        if self._index_range is not None:
            if isinstance(self.config.selection_strategy, IndexRange):
                logger.info(
                    f"{LOG_INDENT}selection: rows [{self._index_range.start} to {self._index_range.end}] inclusive"
                )
            else:
                logger.info(
                    f"{LOG_INDENT}selection: partition {self.config.selection_strategy.index + 1} of {self.config.selection_strategy.num_partitions}"
                )
            logger.info(f"{LOG_INDENT}seed dataset size after selection: {self._index_range.size} records")
        df_batch = lazy.pd.DataFrame()
        df_sample = lazy.pd.DataFrame() if self._df_remaining is None else self._df_remaining
        num_zero_record_responses = 0

        while len(df_sample) < num_records:
            try:
                df_batch = seed_batch_to_dataframe(self._batch_reader.read_next_batch())
                df_sample = (
                    df_batch.reset_index(drop=True)
                    if df_sample.empty
                    else lazy.pd.concat([df_sample, df_batch], ignore_index=True)
                )
            except StopIteration:
                self._reset_batch_reader(num_records)

            if len(df_batch) == 0:
                num_zero_record_responses += 1
                if num_zero_record_responses > MAX_ZERO_RECORD_RESPONSE_FACTOR * num_records:
                    raise RuntimeError(
                        "🛑 Something went wrong while reading from the datastore. "
                        "Please check your connection and try again. "
                        "If the issue persists, please contact support."
                    )

        self._df_remaining = None
        if len(df_sample) > num_records:
            self._df_remaining = df_sample.iloc[num_records:].reset_index(drop=True)
        df_sample = df_sample.iloc[:num_records]
        self._num_records_sampled += len(df_sample)

        return df_sample
