# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

import data_designer.lazy_heavy_imports as lazy
from data_designer.engine.resources.managed_dataset_generator import ManagedDatasetGenerator
from data_designer.engine.resources.person_reader import LocalPersonReader, PersonReader, create_person_reader
from data_designer.engine.sampling_gen.entities.person import load_person_data_sampler
from data_designer.engine.sampling_gen.errors import DatasetNotAvailableForLocaleError, ManagedDatasetGeneratorError


@pytest.fixture
def stub_reader() -> Mock:
    mock_reader = Mock(spec=PersonReader)
    mock_reader.get_dataset_uri.return_value = "/data/datasets/en_US.parquet"
    mock_reader.execute.return_value = lazy.pd.DataFrame({"name": ["John", "Jane"], "age": [25, 30]})
    return mock_reader


@pytest.mark.parametrize(
    "locale",
    ["en_US", "en_GB", "custom_dataset"],
)
def test_managed_dataset_generator_init(locale: str, stub_reader: Mock) -> None:
    generator = ManagedDatasetGenerator(stub_reader, locale=locale)

    assert generator._person_reader is stub_reader
    assert generator._locale == locale


@pytest.mark.parametrize(
    "size,evidence,expected_query_pattern,expected_parameters",
    [
        (2, None, "select * from '/data/datasets/en_US.parquet' order by random() limit 2", []),
        (
            1,
            {"name": "John"},
            "select * from '/data/datasets/en_US.parquet' where name IN (?) order by random() limit 1",
            ["John"],
        ),
        (
            3,
            {"name": ["John", "Jane"], "age": [25]},
            "select * from '/data/datasets/en_US.parquet' where name IN (?, ?) and age IN (?) order by random() limit 3",
            ["John", "Jane", 25],
        ),
        (
            1,
            {"name": [], "age": None},
            "select * from '/data/datasets/en_US.parquet' order by random() limit 1",
            [],
        ),
        (
            None,
            None,
            "select * from '/data/datasets/en_US.parquet' order by random() limit 1",
            [],
        ),
    ],
)
def test_generate_samples_scenarios(
    size: int | None,
    evidence: dict | None,
    expected_query_pattern: str,
    expected_parameters: list,
    stub_reader: Mock,
) -> None:
    generator = ManagedDatasetGenerator(stub_reader, locale="en_US")

    if size is None:
        result = generator.generate_samples(evidence=evidence)
    else:
        result = generator.generate_samples(size=size, evidence=evidence)

    stub_reader.execute.assert_called_once_with(expected_query_pattern, expected_parameters)

    assert isinstance(result, lazy.pd.DataFrame)


def test_generate_samples_different_locale(stub_reader: Mock) -> None:
    stub_reader.get_dataset_uri.return_value = "/data/datasets/en_IN.parquet"
    generator = ManagedDatasetGenerator(stub_reader, locale="en_IN")

    result = generator.generate_samples(size=1)

    stub_reader.get_dataset_uri.assert_called_once_with("en_IN")
    stub_reader.execute.assert_called_once()
    call_args = stub_reader.execute.call_args[0][0]
    assert "'/data/datasets/en_IN.parquet'" in call_args

    assert isinstance(result, lazy.pd.DataFrame)


@pytest.mark.parametrize(
    "locale",
    [
        "en_US",
        "en_GB",
        "de_DE",
        "ja_JP",
        "en_IN",
    ],
)
def test_load_person_data_sampler_scenarios(locale: str) -> None:
    mock_reader = Mock(spec=PersonReader)
    mock_reader.get_dataset_uri.return_value = f"/data/datasets/{locale}.parquet"

    result = load_person_data_sampler(mock_reader, locale=locale)

    assert isinstance(result, ManagedDatasetGenerator)


def test_load_person_data_sampler_invalid_locale() -> None:
    mock_reader = Mock(spec=PersonReader)
    with pytest.raises(DatasetNotAvailableForLocaleError, match="Locale invalid_locale is not supported"):
        load_person_data_sampler(mock_reader, locale="invalid_locale")


@pytest.mark.parametrize(
    ("locale", "labels"),
    [
        ("de_DE", ["Weiblich", "Männlich"]),
        ("es_SV", ["Femenino", "Masculino"]),
        ("ja_JP", ["女", "男"]),
        ("ja_JP", ["女性", "男性"]),
        ("pt_BR", ["Feminino", "Masculino"]),
        ("vi_VN", ["Nữ", "Nam"]),
        ("en_IN", ["Female", "Male"]),
        ("ja_JP", ["Female", "Male"]),
    ],
)
@pytest.mark.parametrize(
    ("sex", "expected"),
    [(None, {("Female", 30), ("Male", 40)}), ("Female", {("Female", 30)}), ("Male", {("Male", 40)})],
)
@pytest.mark.parametrize("columns", [None, ["sex", "age"], ["age"]], ids=["all", "projected", "sex-omitted"])
def test_managed_sex_labels_are_normalized_before_filtering(
    tmp_path: Path,
    locale: str,
    labels: list[str],
    sex: str | None,
    expected: set[tuple[str, int]],
    columns: list[str] | None,
) -> None:
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    lazy.pd.DataFrame({"sex": labels, "age": [30, 40]}).to_parquet(dataset_dir / f"{locale}.parquet")
    generator = load_person_data_sampler(LocalPersonReader(tmp_path), locale)

    result = generator.generate_samples(size=2, evidence={"sex": sex} if sex else None, columns=columns)

    assert list(result.columns) == (columns if columns is not None else ["sex", "age"])
    if "sex" in result:
        assert set(result[["sex", "age"]].itertuples(index=False, name=None)) == expected
    else:
        assert set(result["age"]) == {age for _, age in expected}


def test_project_available_columns_and_filter_on_omitted_column(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    lazy.pd.DataFrame({"AGE": [30, 40], "İD": [1, 2], "persona": ["A", "B"]}).to_parquet(dataset_dir / "en_US.parquet")
    generator = ManagedDatasetGenerator(LocalPersonReader(tmp_path), "en_US")

    result = generator.generate_samples(size=2, evidence={"persona": "A"}, columns=["age", "İD", "middle_name"])

    assert result.to_dict(orient="list") == {"AGE": [30], "İD": [1]}


@pytest.mark.parametrize("root_exists", [True, False])
def test_missing_local_finance_dataset_reports_selected_download(tmp_path: Path, root_exists: bool) -> None:
    asset_root = tmp_path / "managed-assets"
    if root_exists:
        asset_root.mkdir()
    reader = create_person_reader(str(asset_root))
    generator = load_person_data_sampler(reader, "ja_JP", "finance")
    with pytest.raises(ManagedDatasetGeneratorError) as failure:
        generator.generate_samples()
    assert str(asset_root / "datasets" / "ja_JP_finance.parquet") in str(failure.value)
    assert "data-designer download personas --locale ja_JP --domain finance" in str(failure.value)
    assert asset_root.exists() is root_exists


def test_custom_reader_error_preserves_original_cause(stub_reader: Mock) -> None:
    cause = OSError("storage query failed")
    stub_reader.execute.side_effect = cause
    generator = load_person_data_sampler(stub_reader, "ja_JP", "finance")
    with pytest.raises(OSError) as failure:
        generator.generate_samples()
    stub_reader.get_dataset_uri.assert_called_once_with("ja_JP_finance")
    assert failure.value is cause
