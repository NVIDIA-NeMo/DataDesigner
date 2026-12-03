# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.processors import SchemaTransformProcessorConfig
from data_designer.config.run_config import RunConfig
from data_designer.engine.processing.processors.schema_transform import SchemaTransformProcessor
from data_designer.engine.resources.resource_provider import ResourceProvider
from data_designer.engine.storage.artifact_storage import BatchStage

if TYPE_CHECKING:
    import pandas as pd


@pytest.fixture
def stub_processor_config() -> SchemaTransformProcessorConfig:
    return SchemaTransformProcessorConfig(
        template={"text": "{{ col1 }}", "value": "{{ col2 }}"},
        name="test_schema_transform",
    )


@pytest.fixture
def stub_processor(
    stub_processor_config: SchemaTransformProcessorConfig, stub_resource_provider: ResourceProvider
) -> SchemaTransformProcessor:
    stub_resource_provider.artifact_storage = Mock()
    stub_resource_provider.artifact_storage.write_batch_to_parquet_file = Mock()

    processor = SchemaTransformProcessor(
        config=stub_processor_config,
        resource_provider=stub_resource_provider,
    )
    return processor


@pytest.fixture
def stub_simple_dataframe() -> pd.DataFrame:
    return lazy.pd.DataFrame(
        {
            "col1": ["hello", "world", "test", "data"],
            "col2": [1, 2, 3, 4],
        }
    )


def test_process_after_batch_returns_original_dataframe(
    stub_processor: SchemaTransformProcessor, stub_sample_dataframe: pd.DataFrame
) -> None:
    result = stub_processor.process_after_batch(stub_sample_dataframe, current_batch_number=0)
    lazy.pd.testing.assert_frame_equal(result, stub_sample_dataframe)


def test_process_after_batch_writes_formatted_output_to_parquet(
    stub_processor: SchemaTransformProcessor, stub_sample_dataframe: pd.DataFrame
) -> None:
    # Process the dataframe
    result = stub_processor.process_after_batch(stub_sample_dataframe, current_batch_number=0)

    # Verify the original dataframe is returned (formatted data is artifact-only)
    lazy.pd.testing.assert_frame_equal(result, stub_sample_dataframe)

    # Verify write_batch_to_parquet_file was called with correct parameters
    stub_processor.artifact_storage.write_batch_to_parquet_file.assert_called_once()
    call_args = stub_processor.artifact_storage.write_batch_to_parquet_file.call_args

    assert call_args.kwargs["batch_number"] == 0
    assert call_args.kwargs["batch_stage"] == BatchStage.PROCESSORS_OUTPUTS
    assert call_args.kwargs["subfolder"] == "test_schema_transform"

    # Verify the formatted dataframe has the correct structure
    written_dataframe: pd.DataFrame = call_args.kwargs["dataframe"]

    assert written_dataframe is not None
    assert len(written_dataframe) == 4
    assert len(written_dataframe.columns) == 2
    assert list(written_dataframe.columns) == ["text", "value"]

    # Verify the formatted content
    expected_formatted_output = [
        f'{{"text": "{stub_sample_dataframe.iloc[i]["col1"]}", "value": "{stub_sample_dataframe.iloc[i]["col2"]}"}}'
        for i in range(len(stub_sample_dataframe))
    ]

    for i, expected in enumerate(expected_formatted_output):
        actual = json.dumps(written_dataframe.iloc[i].to_dict())
        # Parse both as JSON to compare structure (ignoring whitespace differences)
        assert json.loads(actual) == json.loads(expected), f"Row {i} mismatch: {actual} != {expected}"


def test_process_after_batch_with_json_serialized_values(stub_processor: SchemaTransformProcessor) -> None:
    # Test with JSON-serialized values in dataframe
    df_with_json = lazy.pd.DataFrame(
        {
            "col1": ["hello", "world"],
            "col2": ['{"nested": "value1"}', '{"nested": "value2"}'],
        }
    )

    # Process the dataframe
    stub_processor.process_after_batch(df_with_json, current_batch_number=0)
    written_dataframe: pd.DataFrame = stub_processor.artifact_storage.write_batch_to_parquet_file.call_args.kwargs[
        "dataframe"
    ]

    # Verify the formatted dataframe was written
    assert written_dataframe is not None
    assert len(written_dataframe) == 2

    # Verify that nested JSON values are properly serialized as JSON strings in template rendering
    first_output = written_dataframe.iloc[0].to_dict()
    assert first_output["text"] == "hello"
    # Nested JSON should be properly serialized as JSON string (not Python repr)
    assert first_output["value"] == '{"nested": "value1"}'


def test_process_after_batch_with_special_characters_in_llm_output(stub_processor: SchemaTransformProcessor) -> None:
    """Test that LLM outputs with special characters are properly escaped for JSON.

    This addresses GitHub issue #227 where SchemaTransformProcessor fails with JSONDecodeError
    when LLM-generated content contains quotes, backslashes, or newlines.
    """
    df_with_special_chars = lazy.pd.DataFrame(
        {
            "col1": [
                'He said "Hello"',
                "Line1\nLine2",
                "Path: C:\\Users\\test",
                "Tab\there",
            ],
            "col2": [1, 2, 3, 4],
        }
    )

    # Process should not raise JSONDecodeError
    stub_processor.process_after_batch(df_with_special_chars, current_batch_number=0)
    written_dataframe: pd.DataFrame = stub_processor.artifact_storage.write_batch_to_parquet_file.call_args.kwargs[
        "dataframe"
    ]

    # Verify all rows were processed successfully
    assert written_dataframe is not None
    assert len(written_dataframe) == 4

    # Verify the special characters are preserved in the output
    outputs = written_dataframe.to_dict(orient="records")
    assert outputs[0]["text"] == 'He said "Hello"'
    assert outputs[1]["text"] == "Line1\nLine2"
    assert outputs[2]["text"] == "Path: C:\\Users\\test"
    assert outputs[3]["text"] == "Tab\there"


def test_process_after_batch_with_mixed_special_characters(stub_processor: SchemaTransformProcessor) -> None:
    """Test complex LLM output with multiple types of special characters."""
    df_complex = lazy.pd.DataFrame(
        {
            "col1": [
                'She replied: "I\'m not sure about that\\nLet me think..."',
            ],
            "col2": [42],
        }
    )

    stub_processor.process_after_batch(df_complex, current_batch_number=0)
    written_dataframe: pd.DataFrame = stub_processor.artifact_storage.write_batch_to_parquet_file.call_args.kwargs[
        "dataframe"
    ]

    assert len(written_dataframe) == 1
    output = written_dataframe.iloc[0].to_dict()
    assert output["text"] == 'She replied: "I\'m not sure about that\\nLet me think..."'


@pytest.mark.parametrize(
    "input_data, template, expected_records",
    [
        pytest.param(
            {
                "result": [
                    json.dumps({"quality": {"score": 95, "label": "excellent"}, "summary": "Great work"}),
                    json.dumps({"quality": {"score": 42, "label": "poor"}, "summary": "Needs improvement"}),
                ]
            },
            {"score": "{{ result.quality.score }}", "label": "{{ result.quality.label }}"},
            [{"score": "95", "label": "excellent"}, {"score": "42", "label": "poor"}],
            id="nested-dot-access",
        ),
        pytest.param(
            {
                "result": [
                    json.dumps({"quality": {"score": 95, "label": "excellent"}, "summary": "Great work"}),
                    json.dumps({"quality": {"score": 42, "label": "poor"}, "summary": "Needs improvement"}),
                ]
            },
            {"summary": "{{ result.summary }}", "full": "{{ result }}"},
            [
                {
                    "summary": "Great work",
                    "full": '{"quality": {"score": 95, "label": "excellent"}, "summary": "Great work"}',
                },
                {
                    "summary": "Needs improvement",
                    "full": '{"quality": {"score": 42, "label": "poor"}, "summary": "Needs improvement"}',
                },
            ],
            id="mixed-nested-and-flat",
        ),
        pytest.param(
            {"result": [json.dumps({"items": ["alpha", "beta"]})]},
            {"first_item": "{{ result.items[0] }}"},
            [{"first_item": "alpha"}],
            id="list-indexing",
        ),
    ],
)
def test_process_after_batch_with_nested_field_access(
    input_data: dict,
    template: dict,
    expected_records: list[dict],
    stub_resource_provider: ResourceProvider,
) -> None:
    """Nested dot access on deserialized JSON columns (e.g. {{ result.quality.score }})."""
    stub_resource_provider.artifact_storage = Mock()
    stub_resource_provider.artifact_storage.write_batch_to_parquet_file = Mock()
    processor = SchemaTransformProcessor(
        config=SchemaTransformProcessorConfig(template=template, name="nested_test"),
        resource_provider=stub_resource_provider,
    )

    data = lazy.pd.DataFrame(input_data)
    processor.process_after_batch(data, current_batch_number=0)
    written: pd.DataFrame = processor.artifact_storage.write_batch_to_parquet_file.call_args.kwargs["dataframe"]

    assert written.to_dict(orient="records") == expected_records


@pytest.mark.parametrize(
    ("keep_scalar_strings", "expected_records"),
    [
        pytest.param(
            False,
            [{"version": "v1.1", "flag": "true"}, {"version": "v007", "flag": "null"}],
            id="default-coerces",
        ),
        pytest.param(
            True,
            [{"version": "v1.10", "flag": "true"}, {"version": "v007", "flag": "null"}],
            id="keep-scalar-strings",
        ),
    ],
)
def test_process_after_batch_scalar_strings(
    keep_scalar_strings: bool, expected_records: list[dict], stub_resource_provider: ResourceProvider
) -> None:
    stub_resource_provider.artifact_storage = Mock()
    stub_resource_provider.run_config = RunConfig(keep_template_scalar_strings=keep_scalar_strings)
    processor = SchemaTransformProcessor(
        config=SchemaTransformProcessorConfig(
            template={"version": "v{{ version }}", "flag": "{{ flag }}"}, name="scalar_test"
        ),
        resource_provider=stub_resource_provider,
    )

    processor.process_after_batch(
        lazy.pd.DataFrame({"version": ["1.10", "007"], "flag": ["true", "null"]}), current_batch_number=0
    )
    written: pd.DataFrame = processor.artifact_storage.write_batch_to_parquet_file.call_args.kwargs["dataframe"]

    assert written.to_dict(orient="records") == expected_records


def test_process_after_batch_preview_mode_writes_single_file(
    stub_processor: SchemaTransformProcessor, stub_sample_dataframe: pd.DataFrame
) -> None:
    """In preview mode (current_batch_number=None), transformed output is written as a single file."""
    stub_processor.artifact_storage.write_parquet_file = Mock()
    result = stub_processor.process_after_batch(stub_sample_dataframe, current_batch_number=None)

    lazy.pd.testing.assert_frame_equal(result, stub_sample_dataframe)

    stub_processor.artifact_storage.write_batch_to_parquet_file.assert_not_called()
    stub_processor.artifact_storage.write_parquet_file.assert_called_once()
    call_args = stub_processor.artifact_storage.write_parquet_file.call_args
    assert call_args.kwargs["parquet_file_name"] == "test_schema_transform.parquet"
    assert call_args.kwargs["batch_stage"] == BatchStage.PROCESSORS_OUTPUTS
