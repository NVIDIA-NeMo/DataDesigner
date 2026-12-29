# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_designer.config.column_configs import CustomColumnConfig, ExpressionColumnConfig
from data_designer.config.config_builder import DataDesignerConfigBuilder
from data_designer.config.custom_column import custom_column_generator
from data_designer.config.models import ModelProvider
from data_designer.config.run_config import RunConfig
from data_designer.config.seed import SamplingStrategy
from data_designer.config.seed_source import LocalFileSeedSource
from data_designer.config.seed_source_dataframe import DataFrameSeedSource
from data_designer.config.utils.storage_encoding import decode_storage_table, encode_storage_table, read_storage_plan
from data_designer.config.utils.storage_schema import JSON_STORAGE_METADATA_KEY, JsonStoragePlan
from data_designer.engine.secret_resolver import PlaintextResolver
from data_designer.interface.data_designer import DataDesigner


@custom_column_generator(required_columns=["value"])
def flag_missing_value(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "flag": "MISSING" if row["value"] is None else "PRESENT"}


@custom_column_generator(required_columns=["row"], side_effect_columns=["external_id", "score"])
def add_partial_numbers(row: dict[str, Any]) -> dict[str, Any]:
    present = row["row"] == 0
    return {
        **row,
        "result": "ok",
        "external_id": 2**53 + 1 if present else None,
        "score": 1.25 if present else None,
    }


@pytest.fixture
def designer(tmp_path: Path, stub_model_providers: list[ModelProvider]) -> DataDesigner:
    managed = tmp_path / "managed"
    managed.mkdir()
    designer = DataDesigner(
        artifact_path=tmp_path / "artifacts",
        model_providers=stub_model_providers,
        secret_resolver=PlaintextResolver(),
        managed_assets_path=managed,
    )
    designer.set_run_config(RunConfig(otel_metrics_port=None))
    return designer


@pytest.mark.parametrize("run", ["preview", "create"])
def test_a_missing_seed_text_value_reaches_templates_and_generators_as_none(designer: DataDesigner, run: str) -> None:
    config = DataDesignerConfigBuilder().with_seed_dataset(
        DataFrameSeedSource(df=pd.DataFrame({"value": ["present", None, ""]}))
    )
    config.add_column(
        ExpressionColumnConfig(name="rendered", expr="{{ 'MISSING' if value is none else 'PRESENT' }}", dtype="str")
    )
    config.add_column(CustomColumnConfig(name="flag", generator_function=flag_missing_value))

    if run == "preview":
        dataset = designer.preview(config, num_records=3).dataset
    else:
        dataset = designer.create(config, num_records=3, dataset_name="missing_values").load_dataset()

    assert dataset["rendered"].tolist() == ["PRESENT", "MISSING", "PRESENT"]
    assert dataset["flag"].tolist() == ["PRESENT", "MISSING", "PRESENT"]


@pytest.mark.parametrize("run", ["preview", "create"])
@pytest.mark.parametrize("dtype, value", [(pa.int64(), 2**53 + 1), (pa.uint64(), 2**64 - 1)])
def test_recipe_preserves_nullable_and_nested_seed_integers(
    designer: DataDesigner, tmp_path: Path, run: str, dtype: pa.DataType, value: int
) -> None:
    source = tmp_path / "seeds.parquet"
    seed = pa.table(
        {
            "id": pa.array([value, None, None, None], type=dtype),
            "record": pa.array(
                [{"ids": [value, None]}, {"ids": []}, None, {"ids": None}],
                type=pa.struct([("ids", pa.list_(dtype))]),
            ),
        }
    )
    pq.write_table(seed, source)
    config = DataDesignerConfigBuilder().with_seed_dataset(
        LocalFileSeedSource(path=str(source)), sampling_strategy=SamplingStrategy.ORDERED
    )
    config.add_column(
        ExpressionColumnConfig(
            name="observed",
            expr="{{ 'missing' if id is none else id + 1 }}|"
            "{% if record is none %}no-record{% elif record.ids is none %}no-list{% elif record.ids %}"
            "{{ record.ids[0] + 1 }}:{{ record.ids[1] is none }}{% else %}empty{% endif %}",
            dtype="str",
        )
    )

    if run == "preview":
        observed = designer.preview(config, num_records=4).dataset["observed"].tolist()
    else:
        designer.set_run_config(RunConfig(buffer_size=2, otel_metrics_port=None))
        results = designer.create(config, num_records=4, dataset_name="integers")
        batches = [
            pq.read_table(path) for path in sorted(results.artifact_storage.final_dataset_path.glob("*.parquet"))
        ]
        assert len(batches) == 2
        for batch in batches:
            assert batch.schema.field("id").type == dtype
            assert batch.schema.field("record").type.field("ids").type.value_type == dtype
        stored = pa.concat_tables(batches)
        assert stored.select(seed.column_names).to_pylist() == seed.to_pylist()
        assert results.load_dataset()[seed.column_names].to_dict("records") == seed.to_pylist()
        exported = results.export(tmp_path / "integers.jsonl")
        rows = [json.loads(line) for line in exported.read_text().splitlines()]
        assert rows == stored.to_pylist()
        observed = stored["observed"].to_pylist()
    assert observed == [f"{value + 1}|{value + 1}:True", "missing|empty", "missing|no-record", "missing|no-list"]


def test_create_saves_exact_generated_integers_beside_none(designer: DataDesigner) -> None:
    config = DataDesignerConfigBuilder().with_seed_dataset(
        DataFrameSeedSource(df=pd.DataFrame({"row": [0, 1]})), sampling_strategy=SamplingStrategy.ORDERED
    )
    config.add_column(CustomColumnConfig(name="result", generator_function=add_partial_numbers))
    config.add_column(
        ExpressionColumnConfig(
            name="observed", expr="{{ 'missing' if external_id is none else external_id }}", dtype="str"
        )
    )

    result = designer.create(config, num_records=2, dataset_name="generated_integers")

    stored = pq.read_table(result.artifact_storage.final_dataset_path)
    assert stored["external_id"].to_pylist() == [2**53 + 1, None]
    assert stored["score"].to_pylist() == [1.25, None]
    assert stored["observed"].to_pylist() == [str(2**53 + 1), "missing"]


def test_create_round_trips_null_fixed_size_seed_lists(designer: DataDesigner) -> None:
    ids = [[2**53 + 1, None], None, [3, 4]]
    frame = pd.DataFrame({"ids": pd.array(ids, dtype=pd.ArrowDtype(pa.list_(pa.int64(), 2)))})
    config = DataDesignerConfigBuilder().with_seed_dataset(
        DataFrameSeedSource(df=frame), sampling_strategy=SamplingStrategy.ORDERED
    )
    config.add_column(
        ExpressionColumnConfig(name="first", expr="{{ 'missing' if ids is none else ids[0] }}", dtype="str")
    )

    result = designer.create(config, num_records=len(ids), dataset_name="fixed_size_lists")

    dataset = result.load_dataset()
    assert dataset[["ids"]].to_dict("records") == [{"ids": row} for row in ids]
    assert dataset["first"].tolist() == [str(2**53 + 1), "missing", "3"]


def test_null_parent_of_fixed_size_list_preserves_entire_batch(designer: DataDesigner) -> None:
    rows = [{"ids": [1, 2]}, None, {"ids": [3, 4]}, {"ids": [5, 6]}]
    dtype = pd.ArrowDtype(pa.struct([("ids", pa.list_(pa.int64(), 2))]))
    frame = pd.DataFrame({"record": pd.array(rows, dtype=dtype)})
    config = DataDesignerConfigBuilder().with_seed_dataset(DataFrameSeedSource(df=frame))
    config.add_column(ExpressionColumnConfig(name="seen", expr="{{ record is none }}", dtype="str"))
    designer.set_run_config(RunConfig(buffer_size=3, otel_metrics_port=None))

    result = designer.create(config, num_records=len(rows), dataset_name="nullable_structs")

    assert result.count_records() == len(rows)
    dataset = result.load_dataset()
    assert dataset[["record"]].to_dict("records") == [{"record": row} for row in rows]
    assert dataset["seen"].tolist() == ["False", "True", "False", "False"]


def test_fixed_size_list_ids_survive_json_batch_reload_and_reuse(designer: DataDesigner) -> None:
    value = 2**53 + 1
    ids = [[value, None], [3, 4], None, [5, 6]]
    frame = pd.DataFrame({"ids": pd.array(ids, dtype=pd.ArrowDtype(pa.list_(pa.int64(), 2)))})
    config = DataDesignerConfigBuilder().with_seed_dataset(DataFrameSeedSource(df=frame))
    config.add_column(
        ExpressionColumnConfig(name="seen", expr="{{ ids is none }}", dtype="str", storage_encoding="json")
    )
    designer.set_run_config(RunConfig(buffer_size=2, otel_metrics_port=None))

    result = designer.create(config, num_records=len(ids), dataset_name="list_batches")

    dataset = result.load_dataset()
    assert int(dataset.at[0, "ids"][0]) == value
    assert dataset[["ids"]].to_dict("records") == [{"ids": row} for row in ids]
    next_config = result.to_config_builder()
    next_config.add_column(ExpressionColumnConfig(name="first", expr="{{ ids[0] + 1 }}", dtype="str"))
    assert designer.preview(next_config, num_records=1).dataset["first"].tolist() == [str(value + 1)]


@pytest.mark.parametrize("dataframe_seed", [False, True], ids=["file", "dataframe"])
def test_uint64_seed_sibling_survives_json_encoding(
    designer: DataDesigner, tmp_path: Path, dataframe_seed: bool
) -> None:
    limit = 2**64 - 1
    record_type = pa.struct([("ids", pa.list_(pa.uint64())), ("tag", pa.string())])
    records = [
        None,
        None,
        None,
        {"ids": [], "tag": None},
        {"ids": [7], "tag": '["small"]'},
        {"ids": [limit, None], "tag": '{"kind":"large"}'},
    ]
    plan = JsonStoragePlan(columns={"record": [["tag"]]})
    table = pa.table({"record": pa.array(records, type=record_type)}).replace_schema_metadata(
        {JSON_STORAGE_METADATA_KEY: plan.model_dump_json().encode()}
    )
    source = tmp_path / "mixed.parquet"
    pq.write_table(table, source)
    seed = (
        DataFrameSeedSource(df=decode_storage_table(table)) if dataframe_seed else LocalFileSeedSource(path=str(source))
    )
    config = DataDesignerConfigBuilder().with_seed_dataset(seed, sampling_strategy=SamplingStrategy.ORDERED)
    config.add_column(
        ExpressionColumnConfig(
            name="observed",
            expr="{% if record and record.tag is mapping %}{{ record.ids[0] + 1 }}:{{ record.tag.kind }}:"
            "{{ record.ids[1] is none }}{% else %}other{% endif %}",
            dtype="str",
        )
    )
    designer.set_run_config(RunConfig(buffer_size=2, otel_metrics_port=None))
    result = designer.create(config, num_records=len(records), dataset_name="mixed")
    batches = [pq.read_table(path) for path in sorted(result.artifact_storage.final_dataset_path.glob("*.parquet"))]
    assert len(batches) == 3
    for batch in batches:
        assert batch.schema.field("record").type == record_type
        assert read_storage_plan(batch.schema) == plan
    stored = pa.concat_tables(batches)
    assert stored["record"].to_pylist() == records
    assert stored["observed"].to_pylist() == ["other"] * 5 + [f"{limit + 1}:large:True"]
    assert encode_storage_table(result.load_dataset(), plan)["record"].to_pylist() == records
    exported = result.export(tmp_path / "mixed.jsonl")
    exported_records = [json.loads(line)["record"] for line in exported.read_text().splitlines()]
    assert exported_records == decode_storage_table(stored)["record"].tolist()


@pytest.mark.parametrize("with_json", [False, True])
def test_nested_seed_artifacts_are_readable_with_default_pandas(
    designer: DataDesigner, tmp_path: Path, with_json: bool
) -> None:
    seed = tmp_path / "lists.parquet"
    ids = [[1, 2], [3, 4]]
    table = pa.table({"ids": ids, "record": [{"id": 1}, {"id": 3}]})
    if with_json:
        plan = JsonStoragePlan(columns={"payload": [[]]})
        table = table.append_column("payload", pa.array(["{}", "[]"])).replace_schema_metadata(
            {JSON_STORAGE_METADATA_KEY: plan.model_dump_json().encode()}
        )
    source = LocalFileSeedSource.from_dataframe(decode_storage_table(table), str(seed))
    assert [list(row) for row in pd.read_parquet(seed)["ids"]] == ids
    config = DataDesignerConfigBuilder().with_seed_dataset(source, sampling_strategy=SamplingStrategy.ORDERED)
    config.add_column(ExpressionColumnConfig(name="first_id", expr="{{ ids[0] }}", dtype="int"))
    results = designer.create(config, num_records=2, dataset_name="lists")

    frame = pd.read_parquet(results.artifact_storage.final_dataset_path)
    assert [list(row) for row in frame["ids"]] == ids
    assert frame["record"].tolist() == table["record"].to_pylist()
    assert frame["first_id"].tolist() == [1, 3]
    if with_json:
        assert results.load_dataset()["payload"].tolist() == [{}, []]


def test_renamed_native_field_stays_removed_in_dataframe_seed(designer: DataDesigner) -> None:
    plan = JsonStoragePlan(columns={"record": [["tag"]]})
    table = pa.table({"record": [{"id": 7, "label": "old", "tag": '"ok"'}]}).replace_schema_metadata(
        {JSON_STORAGE_METADATA_KEY: plan.model_dump_json().encode()}
    )
    frame = decode_storage_table(table)
    frame.at[0, "record"] = {"new_id": 7, "tag": "ok"}
    config = DataDesignerConfigBuilder().with_seed_dataset(DataFrameSeedSource(df=frame))
    config.add_column(ExpressionColumnConfig(name="seen", expr="{{ record.id is defined }}", dtype="str"))

    preview = designer.preview(config, num_records=1)

    assert preview.dataset["seen"].tolist() == ["False"]
    assert preview.dataset["record"].tolist() == [{"new_id": 7, "tag": "ok"}]
