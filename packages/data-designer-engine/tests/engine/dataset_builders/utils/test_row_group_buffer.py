# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.storage_schema import JsonStoragePlan
from data_designer.engine.dataset_builders.utils.row_group_buffer import RowGroupBufferManager
from data_designer.engine.storage.artifact_storage import ArtifactStorage


def _mock_artifact_storage() -> MagicMock:
    storage = MagicMock()
    storage.dataset_name = "test_dataset"
    storage.get_file_paths.return_value = {"parquet-files": []}
    return storage


def test_init_row_group() -> None:
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 3)

    row = mgr.get_row(0, 0)
    assert row == {}


def test_has_row_group() -> None:
    mgr = RowGroupBufferManager(_mock_artifact_storage())

    assert not mgr.has_row_group(0)

    mgr.init_row_group(0, 1)
    assert mgr.has_row_group(0)

    mgr.free_row_group(0)
    assert not mgr.has_row_group(0)


def test_update_cell() -> None:
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 2)

    mgr.update_cell(0, 0, "col_a", "val_0")
    mgr.update_cell(0, 1, "col_a", "val_1")

    assert mgr.get_row(0, 0) == {"col_a": "val_0"}
    assert mgr.get_row(0, 1) == {"col_a": "val_1"}


def test_update_batch() -> None:
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 3)

    mgr.update_batch(0, "col_a", ["x", "y", "z"])

    assert mgr.get_row(0, 0) == {"col_a": "x"}
    assert mgr.get_row(0, 1) == {"col_a": "y"}
    assert mgr.get_row(0, 2) == {"col_a": "z"}


def test_typed_seed_column_follows_row_selection_and_processor_replacement(tmp_path: Path) -> None:
    manager = RowGroupBufferManager(ArtifactStorage(artifact_path=tmp_path))
    manager.init_row_group(0, 3)
    manager.update_batch(0, "id", [2**63 + 1, None, 1], dtype=lazy.pd.ArrowDtype(lazy.pa.uint64()))
    frame = manager.get_dataframe(0, row_indices=[1, 0])
    assert frame.to_dict("records") == [{"id": None}, {"id": 2**63 + 1}]
    assert frame.index.tolist() == [1, 0]

    manager.replace_dataframe(0, lazy.pd.DataFrame({"id": ["updated", "by", "processor"]}))
    assert manager.get_dataframe(0)["id"].tolist() == ["updated", "by", "processor"]


def test_get_dataframe_excludes_dropped() -> None:
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 3)

    mgr.update_batch(0, "val", [1, 2, 3])
    mgr.drop_row(0, 1)

    df = mgr.get_dataframe(0)
    assert len(df) == 2
    assert list(df["val"]) == [1, 3]


@pytest.mark.parametrize("row_indices", [None, [2, 0]])
def test_json_materialization_preserves_values_indices_and_native_dtypes(
    tmp_path: Path, row_indices: list[int] | None
) -> None:
    storage = ArtifactStorage(artifact_path=tmp_path, json_storage=JsonStoragePlan(columns={"payload": [[]]}))
    mgr = RowGroupBufferManager(storage)
    mgr.init_row_group(0, 3)
    mgr.update_batch(0, "payload", [2**60 + 1, None, 1.25])
    mgr.update_batch(0, "native", [2, 3, 4])
    mgr.drop_row(0, 1)
    expected_indices = [0, 2] if row_indices is None else row_indices

    frame = mgr.get_dataframe(0, row_indices=row_indices)

    assert frame.columns.tolist() == ["payload", "native"]
    assert frame.index.tolist() == ([0, 1] if row_indices is None else row_indices)
    assert frame["payload"].dtype == object
    assert frame["native"].dtype.kind == "i"
    assert [(type(value), value) for value in frame["payload"]] == [
        (type(mgr.get_row(0, index)["payload"]), mgr.get_row(0, index)["payload"]) for index in expected_indices
    ]
    assert mgr.get_row(0, 0)["payload"] == 2**60 + 1
    assert mgr.get_row(0, 1)["payload"] is None


def test_drop_row_and_is_dropped() -> None:
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 3)

    assert not mgr.is_dropped(0, 1)
    mgr.drop_row(0, 1)
    assert mgr.is_dropped(0, 1)
    assert not mgr.is_dropped(0, 0)


def test_concurrent_row_groups() -> None:
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 2)
    mgr.init_row_group(1, 3)

    mgr.update_cell(0, 0, "a", "rg0_r0")
    mgr.update_cell(1, 0, "a", "rg1_r0")
    mgr.update_cell(1, 2, "a", "rg1_r2")

    assert mgr.get_row(0, 0) == {"a": "rg0_r0"}
    assert mgr.get_row(1, 0) == {"a": "rg1_r0"}
    assert mgr.get_row(1, 2) == {"a": "rg1_r2"}


def test_checkpoint_frees_memory() -> None:
    storage = _mock_artifact_storage()
    storage.write_batch_to_parquet_file.return_value = "/fake/path.parquet"
    storage.move_partial_result_to_final_file_path.return_value = "/fake/final.parquet"

    mgr = RowGroupBufferManager(storage)
    mgr.init_row_group(0, 2)
    mgr.update_batch(0, "col", ["a", "b"])

    mgr.checkpoint_row_group(0)

    with pytest.raises(KeyError):
        mgr.get_row(0, 0)
    assert mgr.actual_num_records == 2


def test_checkpoint_preserves_omitted_and_all_nan_plugin_outputs() -> None:
    storage = _mock_artifact_storage()
    mgr = RowGroupBufferManager(
        storage, plugin_columns=(("score", "score"), ("dropped", "dropped", "missing", "optional"))
    )
    mgr.init_row_group(0, 2)
    mgr.update_batch(0, "id", [2**63 + 1, None], dtype=lazy.pd.ArrowDtype(lazy.pa.uint64()))
    mgr.update_batch(0, "optional", [float("nan"), float("nan")])
    mgr.update_batch(0, "score", [float("nan"), 0.5])
    mgr.update_batch(0, "native", [float("nan"), float("nan")])

    mgr.checkpoint_row_group(0)

    frame = storage.write_batch_to_parquet_file.call_args.kwargs["dataframe"]
    table = lazy.pa.Table.from_pandas(frame, preserve_index=False)
    assert table.column_names == ["id", "native", "score", "missing", "optional"]
    assert table.column("id").to_pylist() == [2**63 + 1, None]
    assert table.column("missing").type == lazy.pa.null()
    assert table.column("optional").type == lazy.pa.null()
    assert table.column("score").to_pylist() == [None, 0.5]
    assert table.column("native").type == lazy.pa.float64()


def test_checkpoint_calls_on_complete() -> None:
    storage = _mock_artifact_storage()
    storage.write_batch_to_parquet_file.return_value = "/fake/path.parquet"
    storage.move_partial_result_to_final_file_path.return_value = "/fake/final.parquet"

    callback = Mock()

    mgr = RowGroupBufferManager(storage)
    mgr.init_row_group(0, 1)
    mgr.update_cell(0, 0, "col", "val")

    mgr.checkpoint_row_group(0, on_complete=callback)

    callback.assert_called_once_with("/fake/final.parquet")


def test_replace_dataframe_same_size() -> None:
    """replace_dataframe with same number of rows replaces data in-place."""
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 3)
    mgr.update_batch(0, "col", ["a", "b", "c"])

    df = lazy.pd.DataFrame({"col": ["x", "y", "z"]})
    mgr.replace_dataframe(0, df)

    assert mgr.get_row(0, 0) == {"col": "x"}
    assert mgr.get_row(0, 1) == {"col": "y"}
    assert mgr.get_row(0, 2) == {"col": "z"}


def test_replace_dataframe_with_dropped_rows() -> None:
    """replace_dataframe skips dropped rows and replaces only active slots."""
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 4)
    mgr.update_batch(0, "col", ["a", "b", "c", "d"])
    mgr.drop_row(0, 1)  # drop row 1

    # 3 active rows: indices 0, 2, 3
    df = lazy.pd.DataFrame({"col": ["x", "y", "z"]})
    mgr.replace_dataframe(0, df)

    assert mgr.get_row(0, 0) == {"col": "x"}
    assert mgr.is_dropped(0, 1)
    assert mgr.get_row(0, 2) == {"col": "y"}
    assert mgr.get_row(0, 3) == {"col": "z"}


def test_replace_dataframe_fewer_rows_marks_trailing_dropped() -> None:
    """replace_dataframe with fewer rows marks trailing active slots as dropped."""
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 4)
    mgr.update_batch(0, "col", ["a", "b", "c", "d"])

    # Only 2 rows - should drop indices 2 and 3
    df = lazy.pd.DataFrame({"col": ["x", "y"]})
    mgr.replace_dataframe(0, df)

    assert mgr.get_row(0, 0) == {"col": "x"}
    assert mgr.get_row(0, 1) == {"col": "y"}
    assert mgr.is_dropped(0, 2)
    assert mgr.is_dropped(0, 3)

    # get_dataframe should only return the 2 active rows
    result_df = mgr.get_dataframe(0)
    assert len(result_df) == 2


def test_replace_dataframe_gives_none_for_missing_text() -> None:
    """A missing text value is None in the buffer's rows; numeric values are kept as they are."""
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.init_row_group(0, 2)

    mgr.replace_dataframe(0, lazy.pd.DataFrame({"col": ["x", None], "score": [1.0, 2.0]}))

    assert mgr.get_row(0, 0) == {"col": "x", "score": 1.0}
    assert mgr.get_row(0, 1) == {"col": None, "score": 2.0}


def test_free_row_group_releases_memory() -> None:
    """free_row_group releases buffer memory without writing to disk."""
    storage = _mock_artifact_storage()
    mgr = RowGroupBufferManager(storage)
    mgr.init_row_group(0, 3)
    mgr.update_batch(0, "col", ["a", "b", "c"])
    mgr.drop_row(0, 1)

    mgr.free_row_group(0)

    with pytest.raises(KeyError):
        mgr.get_row(0, 0)
    storage.write_batch_to_parquet_file.assert_not_called()
    assert mgr.actual_num_records == 0


def test_free_row_group_idempotent() -> None:
    """free_row_group on a non-existent row group is a no-op."""
    mgr = RowGroupBufferManager(_mock_artifact_storage())
    mgr.free_row_group(99)  # should not raise


def test_checkpoint_calls_on_complete_when_all_rows_dropped() -> None:
    storage = _mock_artifact_storage()
    callback = Mock()

    mgr = RowGroupBufferManager(storage)
    mgr.init_row_group(0, 2)
    mgr.drop_row(0, 0)
    mgr.drop_row(0, 1)

    mgr.checkpoint_row_group(0, on_complete=callback)

    callback.assert_called_once_with(None)
    storage.write_batch_to_parquet_file.assert_not_called()


def test_initial_actual_num_records() -> None:
    """initial_actual_num_records pre-seeds the actual_num_records counter."""
    storage = _mock_artifact_storage()
    storage.write_batch_to_parquet_file.return_value = "/fake/path.parquet"
    storage.move_partial_result_to_final_file_path.return_value = "/fake/final.parquet"

    mgr = RowGroupBufferManager(storage, initial_actual_num_records=10)
    mgr.init_row_group(0, 3)
    mgr.update_batch(0, "col", ["a", "b", "c"])
    mgr.checkpoint_row_group(0)

    assert mgr.actual_num_records == 13


def test_initial_total_num_batches_reflected_in_metadata() -> None:
    """initial_total_num_batches pre-seeds the batch counter used by write_metadata."""
    storage = _mock_artifact_storage()
    storage.write_batch_to_parquet_file.return_value = "/fake/path.parquet"
    storage.move_partial_result_to_final_file_path.return_value = "/fake/final.parquet"

    mgr = RowGroupBufferManager(storage, initial_actual_num_records=5, initial_total_num_batches=2)
    mgr.init_row_group(2, 2)
    mgr.update_batch(2, "col", ["x", "y"])
    mgr.checkpoint_row_group(2)

    mgr.write_metadata(target_num_records=9, buffer_size=3)

    written = storage.write_metadata.call_args[0][0]
    assert written["num_completed_batches"] == 3  # 2 initial + 1 new
    assert written["actual_num_records"] == 7  # 5 initial + 2 new
