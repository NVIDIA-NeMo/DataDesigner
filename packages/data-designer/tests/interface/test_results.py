# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.analysis.dataset_profiler import DatasetProfilerResults
from data_designer.config.config_builder import DataDesignerConfigBuilder
from data_designer.config.dataset_metadata import DatasetMetadata
from data_designer.config.errors import InvalidFileFormatError
from data_designer.config.preview_results import PreviewResults
from data_designer.config.run_config import ResumeMode
from data_designer.config.utils.errors import DatasetSampleDisplayError
from data_designer.config.utils.io_helpers import read_parquet_dataset
from data_designer.config.utils.storage_schema import JSON_STORAGE_RUN_KEY, JsonStoragePlan
from data_designer.config.utils.visualization import display_sample_record as display_fn
from data_designer.engine.storage.artifact_storage import ArtifactStorage, BatchStage
from data_designer.interface import ArtifactStorageError
from data_designer.interface.results import DatasetCreationResults


@pytest.fixture
def stub_artifact_storage(stub_dataframe):
    """Mock artifact storage that returns a test DataFrame."""
    storage = MagicMock(spec=ArtifactStorage)
    storage.load_dataset.return_value = stub_dataframe
    return storage


@pytest.fixture
def stub_dataset_metadata():
    """Fixture providing a DatasetMetadata instance."""
    return DatasetMetadata()


@pytest.fixture
def stub_dataset_creation_results(
    stub_artifact_storage, stub_dataset_profiler_results, stub_complete_builder, stub_dataset_metadata
):
    """Fixture providing a DatasetCreationResults instance."""
    return DatasetCreationResults(
        artifact_storage=stub_artifact_storage,
        analysis=stub_dataset_profiler_results,
        config_builder=stub_complete_builder,
        dataset_metadata=stub_dataset_metadata,
        requested_num_records=len(stub_artifact_storage.load_dataset.return_value),
    )


def test_init(stub_artifact_storage, stub_dataset_profiler_results, stub_complete_builder, stub_dataset_metadata):
    """Test DatasetCreationResults initialization."""
    results = DatasetCreationResults(
        artifact_storage=stub_artifact_storage,
        analysis=stub_dataset_profiler_results,
        config_builder=stub_complete_builder,
        dataset_metadata=stub_dataset_metadata,
        requested_num_records=1,
    )
    assert results.artifact_storage == stub_artifact_storage
    assert results._analysis == stub_dataset_profiler_results
    assert results._config_builder == stub_complete_builder
    assert results.dataset_metadata == stub_dataset_metadata
    assert results.requested_num_records == 1


def test_init_requires_requested_num_records(
    stub_artifact_storage, stub_dataset_profiler_results, stub_complete_builder, stub_dataset_metadata
) -> None:
    with pytest.raises(TypeError, match="requested_num_records"):
        DatasetCreationResults(
            artifact_storage=stub_artifact_storage,
            analysis=stub_dataset_profiler_results,
            config_builder=stub_complete_builder,
            dataset_metadata=stub_dataset_metadata,
        )


def test_load_dataset(stub_dataset_creation_results, stub_artifact_storage, stub_dataframe):
    """Test loading the dataset."""
    dataset = stub_dataset_creation_results.load_dataset()

    assert isinstance(dataset, lazy.pd.DataFrame)
    stub_artifact_storage.load_dataset.assert_called_once()
    lazy.pd.testing.assert_frame_equal(dataset, stub_dataframe)


@pytest.mark.parametrize(
    ("encoded", "first_score"),
    [(False, 9), (True, 9), (True, 2**53 + 1)],
    ids=["native", "json-encoded", "read-fallback"],
)
@pytest.mark.parametrize(
    ("dtype_backend", "expected_dtype"),
    [
        ("pyarrow", lazy.pd.ArrowDtype(lazy.pa.int64())),
        ("numpy_nullable", lazy.pd.Int64Dtype()),
        (None, lazy.np.dtype("int64")),
    ],
)
def test_load_dataset_selects_native_dtypes(
    tmp_path: Path,
    stub_dataset_creation_results: DatasetCreationResults,
    encoded: bool,
    first_score: int,
    dtype_backend: str | None,
    expected_dtype: object,
) -> None:
    with lazy.pd.option_context("future.infer_string", False):
        plan = JsonStoragePlan(columns={"payload": [[]]} if encoded else {})
        storage = ArtifactStorage(artifact_path=tmp_path, json_storage=plan)
        payloads = [{"alpha": 1}, {"beta": [1, "two"]}] if encoded else [{"alpha": 1}, {"alpha": 2}]
        timestamps = lazy.pd.date_range("2026-01-01T12:00:00+05:45", periods=2)
        paths = []
        for batch_number, payload in enumerate(payloads):
            batch = lazy.pd.DataFrame(
                {
                    "id": [batch_number + 1],
                    "nullable": [1 if batch_number == 0 else None],
                    "label": ["a" if batch_number == 0 else None],
                    "category": lazy.pd.Categorical(["a" if batch_number == 0 else "b"]),
                    "timestamp": timestamps[batch_number : batch_number + 1],
                    "native_struct": [{"score": first_score if batch_number == 0 else 0.5}],
                    "payload": [payload],
                    "tags": [["x" if batch_number == 0 else "y"]],
                }
            )
            batch.attrs["external"] = {"units": "USD"}
            paths.append(storage.write_batch_to_parquet_file(batch_number, batch, BatchStage.FINAL_RESULT))
        stub_dataset_creation_results.artifact_storage = storage
        result = stub_dataset_creation_results.load_dataset(dtype_backend=dtype_backend)

        assert isinstance(stub_dataset_creation_results.load_dataset()["id"].dtype, lazy.pd.ArrowDtype)
        assert result["id"].dtype == expected_dtype
        assert (result["payload"].dtype == object) is (encoded or dtype_backend != "pyarrow")
        assert result["payload"].tolist() == payloads
        assert [value["score"] for value in result["native_struct"]] == [first_score, 0.5]
        assert (result["tags"].dtype == object) is (dtype_backend != "pyarrow")
        assert [list(tags) for tags in result["tags"]] == [["x"], ["y"]]
        assert result.attrs.get(JSON_STORAGE_RUN_KEY) == (plan.model_dump() if encoded else None)
        kwargs = {} if dtype_backend is None else {"dtype_backend": dtype_backend}
        scalar_columns = ["id", "nullable", "label", "category", "timestamp"]
        for source in [storage.final_dataset_path, *paths]:
            actual = (
                result
                if source == storage.final_dataset_path
                else read_parquet_dataset(source, dtype_backend=dtype_backend)
            )
            assert actual.attrs["external"] == {"units": "USD"}
            expected = lazy.pd.read_parquet(source, columns=scalar_columns, **kwargs)
            lazy.pd.testing.assert_frame_equal(actual[scalar_columns], expected)


@pytest.mark.parametrize("dtype_backend", ["numpy_nullable", None])
def test_load_dataset_preserves_incompatible_native_scalars(
    tmp_path: Path,
    stub_dataset_creation_results: DatasetCreationResults,
    dtype_backend: str | None,
) -> None:
    plan = JsonStoragePlan(columns={"payload": [[]]})
    storage = ArtifactStorage(artifact_path=tmp_path, json_storage=plan)
    scores = [2**53 + 1, 0.5]
    for batch_number, score in enumerate(scores):
        batch = lazy.pd.DataFrame({"score": [score], "payload": [{"batch": batch_number}]})
        storage.write_batch_to_parquet_file(batch_number, batch, BatchStage.FINAL_RESULT)
    stub_dataset_creation_results.artifact_storage = storage

    result = stub_dataset_creation_results.load_dataset(dtype_backend=dtype_backend)

    assert result["score"].tolist() == scores
    assert [type(value) for value in result["score"]] == [int, float]
    assert result["payload"].tolist() == [{"batch": 0}, {"batch": 1}]


@pytest.mark.parametrize("has_artifacts", [False, True])
def test_load_dataset_rejects_unknown_dtype_backend(
    tmp_path: Path, stub_dataset_creation_results: DatasetCreationResults, has_artifacts: bool
) -> None:
    storage = ArtifactStorage(artifact_path=tmp_path)
    if has_artifacts:
        storage.write_batch_to_parquet_file(0, lazy.pd.DataFrame({"id": [1]}), BatchStage.FINAL_RESULT)
    stub_dataset_creation_results.artifact_storage = storage
    with pytest.raises(ValueError, match="dtype_backend"):
        stub_dataset_creation_results.load_dataset(dtype_backend="bogus")  # type: ignore[arg-type]


def test_load_analysis(stub_dataset_creation_results, stub_dataset_profiler_results):
    """Test loading the analysis results."""
    analysis = stub_dataset_creation_results.load_analysis()

    assert isinstance(analysis, DatasetProfilerResults)
    assert analysis == stub_dataset_profiler_results


def test_load_analysis_returns_same_instance(stub_dataset_creation_results):
    """Test that load_analysis returns the same analysis instance."""
    analysis1 = stub_dataset_creation_results.load_analysis()
    analysis2 = stub_dataset_creation_results.load_analysis()

    assert analysis1 is analysis2


def test_record_sampler_dataset_initialization(stub_dataset_creation_results, stub_artifact_storage):
    """Test that _record_sampler_dataset cached property loads dataset correctly."""
    # Access the cached property
    dataset = stub_dataset_creation_results._record_sampler_dataset

    # Verify load_dataset was called
    stub_artifact_storage.load_dataset.assert_called_once()
    lazy.pd.testing.assert_frame_equal(dataset, stub_artifact_storage.load_dataset.return_value)


@patch("data_designer.config.utils.visualization.display_sample_record", autospec=True)
def test_display_sample_record_with_default_params(
    mock_display_sample_record, stub_dataset_creation_results, stub_dataframe
):
    """Test display_sample_record with default parameters."""
    stub_dataset_creation_results.display_sample_record()

    # Verify the underlying display_sample_record function was called
    mock_display_sample_record.assert_called_once()
    call_kwargs = mock_display_sample_record.call_args.kwargs
    assert call_kwargs["syntax_highlighting_theme"] == "dracula"
    assert call_kwargs["background_color"] is None
    assert call_kwargs["record_index"] == 0
    # Verify the record passed is the first row of the dataframe
    lazy.pd.testing.assert_series_equal(mock_display_sample_record.call_args.kwargs["record"], stub_dataframe.iloc[0])


@patch("data_designer.config.utils.visualization.display_sample_record", autospec=True)
def test_display_sample_record_with_custom_index(
    mock_display_sample_record, stub_dataset_creation_results, stub_dataframe
):
    """Test display_sample_record with a specific index."""
    stub_dataset_creation_results.display_sample_record(index=5)

    mock_display_sample_record.assert_called_once()
    call_kwargs = mock_display_sample_record.call_args.kwargs
    assert call_kwargs["record_index"] == 5
    assert call_kwargs["syntax_highlighting_theme"] == "dracula"
    assert call_kwargs["background_color"] is None
    # Verify the record passed is the correct row
    lazy.pd.testing.assert_series_equal(mock_display_sample_record.call_args.kwargs["record"], stub_dataframe.iloc[5])


@patch("data_designer.config.utils.visualization.display_sample_record", autospec=True)
def test_display_sample_record_with_custom_theme(mock_display_sample_record, stub_dataset_creation_results):
    """Test display_sample_record with custom syntax highlighting theme."""
    stub_dataset_creation_results.display_sample_record(syntax_highlighting_theme="monokai")

    mock_display_sample_record.assert_called_once()
    call_kwargs = mock_display_sample_record.call_args.kwargs
    assert call_kwargs["syntax_highlighting_theme"] == "monokai"
    assert call_kwargs["background_color"] is None


@patch("data_designer.config.utils.visualization.display_sample_record", autospec=True)
def test_display_sample_record_with_custom_background_color(mock_display_sample_record, stub_dataset_creation_results):
    """Test display_sample_record with custom background color."""
    stub_dataset_creation_results.display_sample_record(background_color="#282a36")

    mock_display_sample_record.assert_called_once()
    call_kwargs = mock_display_sample_record.call_args.kwargs
    assert call_kwargs["syntax_highlighting_theme"] == "dracula"
    assert call_kwargs["background_color"] == "#282a36"


@patch("data_designer.config.utils.visualization.display_sample_record", autospec=True)
def test_display_sample_record_with_all_custom_params(mock_display_sample_record, stub_dataset_creation_results):
    """Test display_sample_record with all parameters customized."""
    stub_dataset_creation_results.display_sample_record(
        index=3,
        syntax_highlighting_theme="monokai",
        background_color="#1e1e1e",
    )

    mock_display_sample_record.assert_called_once()
    call_kwargs = mock_display_sample_record.call_args.kwargs
    assert call_kwargs["record_index"] == 3
    assert call_kwargs["syntax_highlighting_theme"] == "monokai"
    assert call_kwargs["background_color"] == "#1e1e1e"


@patch("data_designer.config.utils.visualization.display_sample_record", autospec=True)
def test_display_sample_record_multiple_calls(
    mock_display_sample_record, stub_dataset_creation_results, stub_dataframe
):
    """Test that display_sample_record cycles through records on multiple calls."""
    num_records = len(stub_dataframe)

    # Call multiple times to test cycling
    for i in range(5):
        stub_dataset_creation_results.display_sample_record()

    assert mock_display_sample_record.call_count == 5

    # Verify that record indices cycle through 0, 1, 2, ..., num_records-1, 0, ...
    for i in range(5):
        call_kwargs = mock_display_sample_record.call_args_list[i].kwargs
        expected_index = i % num_records
        assert call_kwargs["record_index"] == expected_index


def test_display_sample_record_with_empty_dataset():
    """Test display_sample_record behavior with empty dataset."""
    empty_storage = MagicMock(spec=ArtifactStorage)
    empty_storage.load_dataset.return_value = lazy.pd.DataFrame()

    results = DatasetCreationResults(
        artifact_storage=empty_storage,
        analysis=MagicMock(spec=DatasetProfilerResults),
        config_builder=MagicMock(spec=DataDesignerConfigBuilder),
        dataset_metadata=DatasetMetadata(),
        requested_num_records=1,
    )

    with pytest.raises(ArtifactStorageError, match="No batch parquet files found"):
        results.display_sample_record()


def test_display_sample_record_with_none_dataset():
    """Test display_sample_record behavior when dataset is None."""
    none_storage = MagicMock(spec=ArtifactStorage)
    none_storage.load_dataset.return_value = None

    results = DatasetCreationResults(
        artifact_storage=none_storage,
        analysis=MagicMock(spec=DatasetProfilerResults),
        config_builder=MagicMock(spec=DataDesignerConfigBuilder),
        dataset_metadata=DatasetMetadata(),
        requested_num_records=1,
    )

    # Mixin raises DatasetSampleDisplayError when dataset is None
    with pytest.raises(DatasetSampleDisplayError, match="No valid dataset found"):
        results.display_sample_record()


def test_results_protocol_conformance(stub_dataset_creation_results):
    """Test that DatasetCreationResults conforms to ResultsProtocol."""
    # ResultsProtocol requires these methods
    assert hasattr(stub_dataset_creation_results, "load_dataset")
    assert hasattr(stub_dataset_creation_results, "load_analysis")
    assert hasattr(stub_dataset_creation_results, "display_sample_record")
    assert callable(stub_dataset_creation_results.load_dataset)
    assert callable(stub_dataset_creation_results.load_analysis)
    assert callable(stub_dataset_creation_results.display_sample_record)


def test_artifact_storage_load_dataset_called_once_for_caching(stub_dataset_creation_results, stub_artifact_storage):
    """Test that artifact_storage.load_dataset is called once when _record_sampler_dataset is cached."""
    # First access to _record_sampler_dataset
    _ = stub_dataset_creation_results._record_sampler_dataset

    # Second access to _record_sampler_dataset (should use cached value)
    _ = stub_dataset_creation_results._record_sampler_dataset

    # Should only be called once due to caching
    assert stub_artifact_storage.load_dataset.call_count == 1


def test_load_dataset_independent_of_record_sampler_cache(stub_dataset_creation_results, stub_artifact_storage):
    """Test that load_dataset calls artifact_storage.load_dataset independently of cache."""
    # Access _record_sampler_dataset to trigger caching
    _ = stub_dataset_creation_results._record_sampler_dataset

    # Reset the call count
    stub_artifact_storage.load_dataset.reset_mock()

    # Call load_dataset
    stub_dataset_creation_results.load_dataset()

    # Should call load_dataset again (independent of cache)
    stub_artifact_storage.load_dataset.assert_called_once()


@pytest.fixture
def stub_batch_dir(stub_dataframe, tmp_path):
    """Directory with two batch parquet files split from stub_dataframe.

    Splitting into two batches exercises the multi-batch streaming path in export().
    """
    batch_dir = tmp_path / "parquet-files"
    batch_dir.mkdir()
    mid = len(stub_dataframe) // 2
    stub_dataframe.iloc[:mid].to_parquet(batch_dir / "batch_00000.parquet", index=False)
    stub_dataframe.iloc[mid:].to_parquet(batch_dir / "batch_00001.parquet", index=False)
    return batch_dir


@pytest.mark.parametrize("fmt", ["jsonl", "csv", "parquet"])
def test_export_writes_file(stub_dataset_creation_results, stub_batch_dir, tmp_path, fmt) -> None:
    """export() writes a non-empty file for each supported format."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    out = tmp_path / f"out.{fmt}"
    result = stub_dataset_creation_results.export(out)
    assert result == out
    assert out.exists()
    assert out.stat().st_size > 0


def test_export_jsonl_content(stub_dataset_creation_results, stub_dataframe, stub_batch_dir, tmp_path) -> None:
    """JSONL export writes one valid JSON object per line, covering all records."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    out = tmp_path / "out.jsonl"
    stub_dataset_creation_results.export(out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(stub_dataframe)
    for line in lines:
        json.loads(line)


def test_export_csv_content(stub_dataset_creation_results, stub_dataframe, stub_batch_dir, tmp_path) -> None:
    """CSV export produces a single header row and one data row per record."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    out = tmp_path / "out.csv"
    stub_dataset_creation_results.export(out)
    loaded = lazy.pd.read_csv(out)
    assert list(loaded.columns) == list(stub_dataframe.columns)
    assert len(loaded) == len(stub_dataframe)


def test_export_parquet_content(stub_dataset_creation_results, stub_dataframe, stub_batch_dir, tmp_path) -> None:
    """Parquet export round-trips to the original DataFrame across two batches."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    out = tmp_path / "out.parquet"
    stub_dataset_creation_results.export(out)
    loaded = lazy.pd.read_parquet(out)
    lazy.pd.testing.assert_frame_equal(
        loaded.reset_index(drop=True),
        stub_dataframe.reset_index(drop=True),
    )


def test_export_infers_format_from_extension(stub_dataset_creation_results, stub_batch_dir, tmp_path) -> None:
    """export() infers the output format from the file extension when format is omitted."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    out = tmp_path / "out.jsonl"
    stub_dataset_creation_results.export(out)
    lines = out.read_text(encoding="utf-8").splitlines()
    for line in lines:
        json.loads(line)


def test_export_explicit_format_overrides_extension(
    stub_dataset_creation_results, stub_dataframe, stub_batch_dir, tmp_path
) -> None:
    """Passing format= explicitly overrides extension-based inference."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    out = tmp_path / "data.txt"
    stub_dataset_creation_results.export(out, format="jsonl")
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(stub_dataframe)
    for line in lines:
        json.loads(line)


def test_export_parquet_schema_unification(stub_dataset_creation_results, tmp_path) -> None:
    """Parquet export unifies schemas across batches with diverging column types."""
    batch_dir = tmp_path / "parquet-files"
    batch_dir.mkdir()
    # Batch 0: 'value' as int64; Batch 1: 'value' as float64 (type drift)
    lazy.pd.DataFrame({"value": lazy.pd.array([1, 2], dtype="int64")}).to_parquet(
        batch_dir / "batch_00000.parquet", index=False
    )
    lazy.pd.DataFrame({"value": lazy.pd.array([3.0, 4.0], dtype="float64")}).to_parquet(
        batch_dir / "batch_00001.parquet", index=False
    )
    stub_dataset_creation_results.artifact_storage.final_dataset_path = batch_dir
    out = tmp_path / "out.parquet"
    stub_dataset_creation_results.export(out)
    loaded = lazy.pd.read_parquet(out)
    assert list(loaded["value"]) == [1.0, 2.0, 3.0, 4.0]


def test_export_parquet_normalizes_column_order_and_nested_empty_lists(
    stub_dataset_creation_results: DatasetCreationResults, tmp_path: Path
) -> None:
    batch_dir = tmp_path / "parquet-files"
    batch_dir.mkdir()
    records = [
        {"candidate_id": "first", "solution": {"sql": "SELECT 1", "reasoning": "one"}, "warnings": []},
        {"warnings": ["check"], "solution": {"reasoning": "two", "sql": "SELECT 2"}, "candidate_id": "second"},
    ]
    for index, record in enumerate(records):
        lazy.pq.write_table(lazy.pa.Table.from_pylist([record]), batch_dir / f"batch_{index:05d}.parquet")
    stub_dataset_creation_results.artifact_storage.final_dataset_path = batch_dir

    exported = stub_dataset_creation_results.export(tmp_path / "out.parquet")

    assert lazy.pq.read_table(exported).to_pylist() == records


def test_export_unknown_extension_raises(stub_dataset_creation_results, tmp_path) -> None:
    """export() raises InvalidFileFormatError when the extension is not a supported format."""
    with pytest.raises(InvalidFileFormatError, match="Unsupported export format"):
        stub_dataset_creation_results.export(tmp_path / "out.xyz")


def test_export_unsupported_explicit_format_raises(stub_dataset_creation_results, tmp_path) -> None:
    """export() raises InvalidFileFormatError for an explicit unsupported format override."""
    with pytest.raises(InvalidFileFormatError, match="Unsupported export format"):
        stub_dataset_creation_results.export(tmp_path / "out.jsonl", format="xlsx")  # type: ignore[arg-type]


def test_export_no_batch_files_raises(stub_dataset_creation_results, tmp_path) -> None:
    """export() raises ArtifactStorageError when the batch directory is empty."""
    empty_dir = tmp_path / "parquet-files"
    empty_dir.mkdir()
    stub_dataset_creation_results.artifact_storage.final_dataset_path = empty_dir
    with pytest.raises(ArtifactStorageError, match="No batch parquet files found"):
        stub_dataset_creation_results.export(tmp_path / "out.jsonl")


def test_count_records(stub_dataset_creation_results, stub_dataframe, stub_batch_dir) -> None:
    """count_records() returns the total row count without loading data pages."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    assert stub_dataset_creation_results.count_records() == len(stub_dataframe)


@pytest.mark.parametrize("error_type", [PermissionError, lazy.pa.ArrowInvalid])
def test_count_records_normalizes_unreadable_artifact_error(
    stub_dataset_creation_results, stub_batch_dir, error_type
) -> None:
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir

    with (
        patch("data_designer.interface.results.lazy.pq.read_metadata", side_effect=error_type("unreadable")),
        pytest.raises(ArtifactStorageError, match="Failed to read dataset artifacts") as exc_info,
    ):
        stub_dataset_creation_results.count_records()

    assert isinstance(exc_info.value.__cause__, error_type)


@pytest.mark.parametrize(
    ("format", "reader"),
    [
        ("jsonl", "data_designer.interface.results.lazy.pq.ParquetFile"),
        ("csv", "data_designer.interface.results.read_parquet_dataset"),
        ("parquet", "data_designer.interface.results.lazy.pq.read_schema"),
    ],
)
@pytest.mark.parametrize("error_type", [PermissionError, lazy.pa.ArrowInvalid])
def test_export_normalizes_unreadable_artifact_error(
    stub_dataset_creation_results, stub_batch_dir, tmp_path, format: str, reader: str, error_type
) -> None:
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir

    with (
        patch(reader, side_effect=error_type("unreadable")),
        pytest.raises(ArtifactStorageError, match="Failed to read dataset artifact") as exc_info,
    ):
        stub_dataset_creation_results.export(tmp_path / f"out.{format}")

    assert isinstance(exc_info.value.__cause__, error_type)


def test_missing_dataset_artifacts_raise_public_error(stub_dataset_creation_results, tmp_path) -> None:
    empty_dir = tmp_path / "parquet-files"
    empty_dir.mkdir()
    stub_dataset_creation_results.artifact_storage.final_dataset_path = empty_dir
    stub_dataset_creation_results.artifact_storage.load_dataset.return_value = lazy.pd.DataFrame()
    stub_dataset_creation_results.requested_num_records = 1

    with pytest.raises(ArtifactStorageError, match="No batch parquet files found"):
        stub_dataset_creation_results.load_dataset()
    with pytest.raises(ArtifactStorageError, match="No batch parquet files found"):
        stub_dataset_creation_results.count_records()
    with pytest.raises(ArtifactStorageError, match="No batch parquet files found"):
        _ = stub_dataset_creation_results.actual_num_records
    with pytest.raises(ArtifactStorageError, match="No batch parquet files found"):
        _ = stub_dataset_creation_results.is_partial


@pytest.mark.parametrize("error_type", [PermissionError, lazy.pa.ArrowInvalid])
def test_load_dataset_normalizes_artifact_error(stub_dataset_creation_results, error_type) -> None:
    stub_dataset_creation_results.artifact_storage.load_dataset.side_effect = error_type("unreadable")

    with pytest.raises(ArtifactStorageError, match="Failed to load dataset artifacts") as exc_info:
        stub_dataset_creation_results.load_dataset()

    assert isinstance(exc_info.value.__cause__, error_type)


@pytest.mark.parametrize("error_type", [PermissionError, lazy.pa.ArrowInvalid])
def test_load_processor_dataset_normalizes_artifact_error(stub_dataset_creation_results, error_type) -> None:
    stub_dataset_creation_results.artifact_storage.load_processor_dataset.side_effect = error_type("unreadable")

    with pytest.raises(ArtifactStorageError, match="Failed to load processor dataset artifacts") as exc_info:
        stub_dataset_creation_results.load_processor_dataset("processor")

    assert isinstance(exc_info.value.__cause__, error_type)


def test_public_creation_outcome_fields(
    stub_artifact_storage,
    stub_dataset_profiler_results,
    stub_complete_builder,
    stub_dataset_metadata,
    stub_dataframe,
    stub_batch_dir,
    tmp_path,
) -> None:
    dataset_path = tmp_path / "dataset"
    stub_artifact_storage.base_dataset_path = dataset_path
    stub_artifact_storage.final_dataset_path = stub_batch_dir
    results = DatasetCreationResults(
        artifact_storage=stub_artifact_storage,
        analysis=stub_dataset_profiler_results,
        config_builder=stub_complete_builder,
        dataset_metadata=stub_dataset_metadata,
        requested_num_records=len(stub_dataframe) + 1,
        early_shutdown=True,
        requested_resume_mode=ResumeMode.IF_POSSIBLE,
        effective_resume_mode=ResumeMode.NEVER,
    )

    assert results.dataset_path == dataset_path
    assert results.actual_num_records == len(stub_dataframe)
    assert results.is_partial is True
    assert results.early_shutdown is True
    assert results.requested_resume_mode == ResumeMode.IF_POSSIBLE
    assert results.effective_resume_mode == ResumeMode.NEVER


def test_export_uppercase_extension_is_recognised(stub_dataset_creation_results, stub_batch_dir, tmp_path) -> None:
    """export() treats file extensions case-insensitively (e.g. .JSONL → jsonl)."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    out = tmp_path / "out.JSONL"
    result = stub_dataset_creation_results.export(out)
    assert result == out
    assert out.exists()
    lines = out.read_text(encoding="utf-8").splitlines()
    for line in lines:
        json.loads(line)


def test_export_parquet_incompatible_schemas_raises(stub_dataset_creation_results, tmp_path) -> None:
    """_export_parquet wraps schema cast failures (incompatible column names) as InvalidFileFormatError.

    With promote_options="permissive", pa.unify_schemas merges the two schemas into a superset
    {col_a, col_b}. The cast step then raises ValueError because batch_00000 only has col_a.
    """
    batch_dir = tmp_path / "parquet-files"
    batch_dir.mkdir()
    lazy.pd.DataFrame({"col_a": [1, 2]}).to_parquet(batch_dir / "batch_00000.parquet", index=False)
    lazy.pd.DataFrame({"col_b": [3, 4]}).to_parquet(batch_dir / "batch_00001.parquet", index=False)
    stub_dataset_creation_results.artifact_storage.final_dataset_path = batch_dir
    with pytest.raises(InvalidFileFormatError, match="Cannot cast batch"):
        stub_dataset_creation_results.export(tmp_path / "out.parquet")


def test_export_returns_path_object(stub_dataset_creation_results, stub_batch_dir, tmp_path) -> None:
    """export() returns a Path regardless of whether str or Path was passed."""
    stub_dataset_creation_results.artifact_storage.final_dataset_path = stub_batch_dir
    out = tmp_path / "out.jsonl"
    result = stub_dataset_creation_results.export(str(out))
    assert isinstance(result, Path)


def test_preview_results_dataset_metadata() -> None:
    """Test that PreviewResults uses DatasetMetadata in display_sample_record."""
    config_builder = MagicMock(spec=DataDesignerConfigBuilder)
    config_builder.get_columns_of_type.return_value = []

    dataset_metadata = DatasetMetadata(seed_column_names=["name", "age"])

    results = PreviewResults(
        config_builder=config_builder,
        dataset=lazy.pd.DataFrame({"name": ["Alice"], "age": [25], "greeting": ["Hello"]}),
        dataset_metadata=dataset_metadata,
    )

    # Verify metadata is stored as public attribute
    assert results.dataset_metadata == dataset_metadata
    assert results.dataset_metadata.seed_column_names == ["name", "age"]

    # Patch display_sample_record to capture the seed_column_names argument
    with patch("data_designer.config.utils.visualization.display_sample_record", wraps=display_fn) as mock_display:
        results.display_sample_record(index=0)

        # Verify seed_column_names was passed to the display function
        mock_display.assert_called_once()
        call_kwargs = mock_display.call_args.kwargs
        assert call_kwargs["seed_column_names"] == ["name", "age"]
