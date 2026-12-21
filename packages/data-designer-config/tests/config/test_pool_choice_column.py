# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
from pydantic import ValidationError

from data_designer.config.analysis.column_statistics import (
    DEFAULT_COLUMN_STATISTICS_MAP,
    PoolChoiceColumnStatistics,
)
from data_designer.config.base import SkipConfig
from data_designer.config.column_configs import PoolChoiceColumnConfig
from data_designer.config.column_types import DataDesignerColumnType
from data_designer.config.config_builder import DataDesignerConfigBuilder


def test_defaults() -> None:
    config = PoolChoiceColumnConfig(name="picked", source_column="pool")

    assert config.column_type == "pool-choice"
    assert config.num_samples == 1
    assert config.replace is False
    assert config.storage_encoding == "json"
    assert config.required_columns == ["pool"]
    assert config.side_effect_columns == []


def test_storage_encoding_accepts_native_storage() -> None:
    assert PoolChoiceColumnConfig(name="picked", source_column="pool", storage_encoding=None).storage_encoding is None


def test_column_type_enum_and_statistics_are_registered() -> None:
    assert DataDesignerColumnType.POOL_CHOICE.value == "pool-choice"
    assert DEFAULT_COLUMN_STATISTICS_MAP[DataDesignerColumnType.POOL_CHOICE] is PoolChoiceColumnStatistics


def test_skip_when_is_allowed() -> None:
    config = PoolChoiceColumnConfig(
        name="picked",
        source_column="pool",
        skip=SkipConfig(when="{{ available }}"),
    )

    assert config.skip is not None
    assert config.skip.columns == ["available"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source_column": "pool", "num_samples": 0},
        {"source_column": "pool", "skip": SkipConfig(when="{{ available }}", value="skipped")},
        {"source_column": "picked"},
    ],
    ids=["num_samples_must_be_positive", "skip_value_must_be_none", "source_column_cannot_be_self"],
)
def test_invalid_config(kwargs: dict) -> None:
    with pytest.raises((ValidationError, ValueError)):
        PoolChoiceColumnConfig(name="picked", **kwargs)


def test_source_column_is_required() -> None:
    with pytest.raises(ValidationError):
        PoolChoiceColumnConfig(name="picked")


def test_round_trips_through_builder_config() -> None:
    builder = DataDesignerConfigBuilder()
    builder.add_column(PoolChoiceColumnConfig(name="picked", source_column="pool", num_samples=2, replace=True))

    reloaded = DataDesignerConfigBuilder.from_config(builder.get_builder_config())

    assert reloaded.get_column_config("picked") == PoolChoiceColumnConfig(
        name="picked", source_column="pool", num_samples=2, replace=True
    )
