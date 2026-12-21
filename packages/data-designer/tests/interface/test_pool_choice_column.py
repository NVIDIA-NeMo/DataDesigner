# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.base import SkipConfig
from data_designer.config.column_configs import CustomColumnConfig, PoolChoiceColumnConfig
from data_designer.config.config_builder import DataDesignerConfigBuilder
from data_designer.config.custom_column import custom_column_generator
from data_designer.config.models import ModelProvider
from data_designer.config.seed_source import LocalFileSeedSource
from data_designer.config.seed_source_dataframe import DataFrameSeedSource
from data_designer.engine.secret_resolver import PlaintextResolver
from data_designer.interface.data_designer import DataDesigner
from data_designer.interface.errors import DataDesignerGenerationError


@custom_column_generator(required_columns=["available"])
def _emit_pool(row: dict) -> dict:
    return {**row, "pool_from_column": {"values": ["a"], "weights": [1]}}


def _data_designer(tmp_path: Path) -> DataDesigner:
    managed_assets_path = tmp_path / "managed-assets"
    managed_assets_path.mkdir(parents=True, exist_ok=True)
    return DataDesigner(
        artifact_path=tmp_path / "artifacts",
        model_providers=[
            ModelProvider(name="stub-provider", endpoint="https://api.stub-provider.com/v1", api_key="stub-key")
        ],
        secret_resolver=PlaintextResolver(),
        managed_assets_path=managed_assets_path,
    )


def _builder(seed: lazy.pd.DataFrame, **column_kwargs: object) -> DataDesignerConfigBuilder:
    builder = DataDesignerConfigBuilder()
    builder.with_seed_dataset(DataFrameSeedSource(df=seed))
    builder.add_column(PoolChoiceColumnConfig(name="picked", source_column="pool", **column_kwargs))
    return builder


def test_preview_draws_from_each_records_pool(tmp_path: Path) -> None:
    seed = lazy.pd.DataFrame(
        {
            "pool": [
                {"values": ["a", "b"], "weights": [1, 1]},
                {"values": ["c", "d"], "weights": [1, 1]},
            ]
        }
    )

    dataset = _data_designer(tmp_path).preview(_builder(seed, num_samples=2), num_records=4).dataset

    assert len(dataset) == 4
    for _, row in dataset.iterrows():
        assert len(row["picked"]) == 2
        assert set(row["picked"]) <= set(row["pool"]["values"])


def test_create_round_trips_drawn_values_through_json_storage(tmp_path: Path) -> None:
    # Nested values that vary across rows go into the pool as JSON strings; the
    # column returns the selected strings unchanged.
    seed = lazy.pd.DataFrame(
        {
            "pool": [
                {"values": ["a", '{"nested": [1, 2]}'], "weights": [1, 1]},
                {"values": ["[3, 4]", "[]"], "weights": [1, 1]},
            ]
        }
    )
    data_designer = _data_designer(tmp_path)

    results = data_designer.create(_builder(seed), num_records=3, dataset_name="pool-round-trip")
    dataset = results.load_dataset()

    assert len(dataset) == 3
    assert all(isinstance(drawn, (list, lazy.np.ndarray)) for drawn in dataset["picked"])

    export_path = results.export(tmp_path / "export.jsonl")
    exported = [json.loads(line) for line in export_path.read_text(encoding="utf-8").splitlines()]
    assert [row["picked"] for row in exported] == [list(drawn) for drawn in dataset["picked"]]


def test_skip_when_leaves_skipped_rows_empty(tmp_path: Path) -> None:
    seed = lazy.pd.DataFrame(
        {
            "pool": [{"values": ["a"], "weights": [1]}] * 4,
            "available": [1, 0, 1, 0],
        }
    )
    builder = _builder(seed, skip=SkipConfig(when="{{ available == 0 }}"))

    dataset = _data_designer(tmp_path).preview(builder, num_records=4).dataset

    assert dataset["picked"].isna().tolist() == [False, True, False, True]


def test_invalid_pool_drops_only_its_row(tmp_path: Path) -> None:
    seed = lazy.pd.DataFrame(
        {
            "pool": [
                {"values": ["a"], "weights": [1]},
                {"values": ["b"], "weights": [-1]},
                {"values": ["c"], "weights": [1]},
                {"values": ["d"], "weights": [1]},
            ]
        }
    )

    results = _data_designer(tmp_path).create(_builder(seed), num_records=4, dataset_name="pool-invalid-row")
    dataset = results.load_dataset()

    assert len(dataset) == 3
    assert {drawn[0] for drawn in dataset["picked"]} == {"a", "c", "d"}


def test_all_invalid_pools_fail_with_column_and_reason(tmp_path: Path) -> None:
    seed = lazy.pd.DataFrame({"pool": [{"values": ["a"], "weights": [0]}, {"values": ["b"], "weights": [-1]}]})

    with pytest.raises(DataDesignerGenerationError, match="Pool-choice column 'picked'"):
        _data_designer(tmp_path).create(_builder(seed), num_records=2, dataset_name="pool-all-invalid")


def test_yaml_config_runs_pool_choice_column(tmp_path: Path) -> None:
    seed_path = tmp_path / "seed.parquet"
    lazy.pd.DataFrame({"pool": [{"values": ["a", "b"], "weights": [1, 1]}] * 2}).to_parquet(seed_path)
    yaml_config = f"""
seed_config:
  source:
    seed_type: local
    path: {seed_path.as_posix()}
columns:
  - name: picked
    column_type: pool-choice
    source_column: pool
"""
    builder = DataDesignerConfigBuilder.from_config(yaml_config)

    dataset = _data_designer(tmp_path).preview(builder, num_records=2).dataset

    assert len(dataset) == 2
    assert all(len(drawn) == 1 for drawn in dataset["picked"])


def test_jsonl_seed_round_trip(tmp_path: Path) -> None:
    seed_path = tmp_path / "seed.jsonl"
    seed_path.write_text(
        "\n".join(json.dumps({"pool": {"values": ["a", "b"], "weights": [1, 1]}}) for _ in range(2)),
        encoding="utf-8",
    )
    builder = DataDesignerConfigBuilder()
    builder.with_seed_dataset(LocalFileSeedSource(path=str(seed_path)))
    builder.add_column(PoolChoiceColumnConfig(name="picked", source_column="pool"))

    results = _data_designer(tmp_path).create(builder, num_records=2, dataset_name="pool-jsonl")
    dataset = results.load_dataset()

    assert len(dataset) == 2
    assert {drawn[0] for drawn in dataset["picked"]} <= {"a", "b"}


def test_native_storage_for_fixed_type_pool(tmp_path: Path) -> None:
    seed = lazy.pd.DataFrame({"pool": [{"values": [1, 2], "weights": [1, 1]}] * 2})

    results = _data_designer(tmp_path).create(
        _builder(seed, storage_encoding=None), num_records=2, dataset_name="pool-native"
    )
    dataset = results.load_dataset()

    assert len(dataset) == 2
    assert all(len(drawn) == 1 and drawn[0] in {1, 2} for drawn in dataset["picked"])


def test_propagate_skip_from_upstream_column(tmp_path: Path) -> None:
    seed = lazy.pd.DataFrame({"available": [1, 0, 1, 0]})
    builder = DataDesignerConfigBuilder()
    builder.with_seed_dataset(DataFrameSeedSource(df=seed))
    builder.add_column(
        CustomColumnConfig(
            name="pool_from_column",
            generator_function=_emit_pool,
            skip=SkipConfig(when="{{ available == 0 }}"),
        )
    )
    builder.add_column(PoolChoiceColumnConfig(name="picked", source_column="pool_from_column"))

    dataset = _data_designer(tmp_path).preview(builder, num_records=4).dataset

    assert dataset["picked"].isna().tolist() == [False, True, False, True]
