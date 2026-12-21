# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.analysis.column_statistics import (
    CategoricalDistribution,
    CategoricalHistogramData,
    ColumnDistributionType,
    ExpressionColumnStatistics,
    GeneralColumnStatistics,
    LLMCodeColumnStatistics,
    LLMJudgedColumnStatistics,
    LLMStructuredColumnStatistics,
    LLMTextColumnStatistics,
    MissingValue,
    NumericalDistribution,
    PoolChoiceColumnStatistics,
    SamplerColumnStatistics,
    SamplerType,
    ValidationColumnStatistics,
)


@pytest.fixture
def stub_categorical_histogram_data():
    return CategoricalHistogramData(
        categories=["A", "B", "C"],
        counts=[3, 2, 1],
    )


@pytest.fixture
def stub_categorical_distribution(stub_categorical_histogram_data):
    return CategoricalDistribution(
        most_common_value="A",
        least_common_value="C",
        histogram=stub_categorical_histogram_data,
    )


@pytest.fixture
def stub_general_stats_args_with_missing_values():
    return {
        "column_name": "test",
        "num_records": MissingValue.CALCULATION_FAILED,
        "num_null": MissingValue.CALCULATION_FAILED,
        "num_unique": MissingValue.CALCULATION_FAILED,
        "pyarrow_dtype": "string",
        "simple_dtype": "str",
    }


@pytest.fixture
def stub_general_stats_args_with_valid_values():
    return {
        "column_name": "test",
        "num_records": 100,
        "num_null": 10,
        "num_unique": 10,
        "pyarrow_dtype": "string",
        "simple_dtype": "str",
    }


@pytest.mark.parametrize(
    "general_column_statistics_based_class,column_type",
    [
        (GeneralColumnStatistics, "general"),
        (ExpressionColumnStatistics, "expression"),
        (PoolChoiceColumnStatistics, "pool-choice"),
    ],
)
def test_general_column_statistics_with_missing_values(
    stub_general_stats_args_with_missing_values, general_column_statistics_based_class, column_type
):
    general_column_statistics = general_column_statistics_based_class(
        **stub_general_stats_args_with_missing_values,
    )
    assert general_column_statistics.percent_null == MissingValue.CALCULATION_FAILED
    assert general_column_statistics.percent_unique == MissingValue.CALCULATION_FAILED
    assert general_column_statistics.column_type == column_type
    assert general_column_statistics.create_report_row_data() == {
        "column name": "test",
        "number unique values": "--",
        "data type": "str",
    }


@pytest.mark.parametrize(
    "general_column_statistics_based_class,column_type",
    [
        (GeneralColumnStatistics, "general"),
        (ExpressionColumnStatistics, "expression"),
        (PoolChoiceColumnStatistics, "pool-choice"),
    ],
)
def test_general_column_statistics_with_valid_values(
    stub_general_stats_args_with_valid_values, general_column_statistics_based_class, column_type
):
    general_column_statistics = general_column_statistics_based_class(
        **stub_general_stats_args_with_valid_values,
    )
    assert general_column_statistics.percent_null == 10.0
    assert general_column_statistics.percent_unique == 10.0
    assert general_column_statistics.column_type == column_type
    assert general_column_statistics.create_report_row_data() == {
        "column name": "test",
        "number unique values": "10 (10.0%)",
        "data type": "str",
    }


@pytest.mark.parametrize(
    "llm_text_column_statistics_based_class,column_type",
    [
        (LLMTextColumnStatistics, "llm-text"),
        (LLMCodeColumnStatistics, "llm-code"),
        (LLMStructuredColumnStatistics, "llm-structured"),
        (LLMJudgedColumnStatistics, "llm-judge"),
    ],
)
def test_llm_text_column_statistics_with_missing_values(
    stub_general_stats_args_with_missing_values, llm_text_column_statistics_based_class, column_type
):
    llm_text_column_statistics = llm_text_column_statistics_based_class(
        **stub_general_stats_args_with_missing_values,
        output_tokens_mean=MissingValue.CALCULATION_FAILED,
        output_tokens_median=MissingValue.CALCULATION_FAILED,
        output_tokens_stddev=MissingValue.CALCULATION_FAILED,
        input_tokens_mean=MissingValue.CALCULATION_FAILED,
        input_tokens_median=MissingValue.CALCULATION_FAILED,
        input_tokens_stddev=MissingValue.CALCULATION_FAILED,
    )
    assert llm_text_column_statistics.column_type == column_type
    assert llm_text_column_statistics.create_report_row_data() == {
        "column name": "test",
        "number unique values": "--",
        "data type": "str",
        "prompt tokens\nper record": "--",
        "completion tokens\nper record": "--",
    }


@pytest.mark.parametrize(
    "llm_text_column_statistics_based_class,column_type",
    [
        (LLMTextColumnStatistics, "llm-text"),
        (LLMCodeColumnStatistics, "llm-code"),
        (LLMStructuredColumnStatistics, "llm-structured"),
        (LLMJudgedColumnStatistics, "llm-judge"),
    ],
)
def test_llm_text_column_statistics_with_valid_values(
    stub_general_stats_args_with_valid_values, llm_text_column_statistics_based_class, column_type
):
    llm_text_column_statistics = llm_text_column_statistics_based_class(
        **stub_general_stats_args_with_valid_values,
        output_tokens_mean=150.0,
        output_tokens_median=150.0,
        output_tokens_stddev=25.2,
        input_tokens_mean=50.0,
        input_tokens_median=50.0,
        input_tokens_stddev=10.0,
    )
    assert llm_text_column_statistics.column_type == column_type
    assert llm_text_column_statistics.create_report_row_data() == {
        "column name": "test",
        "number unique values": "10 (10.0%)",
        "data type": "str",
        "prompt tokens\nper record": "50.0 +/- 10.0",
        "completion tokens\nper record": "150.0 +/- 25.2",
    }


def test_sampler_column_statistics(stub_general_stats_args_with_valid_values, stub_categorical_distribution):
    sampler_column_statistics = SamplerColumnStatistics(
        **stub_general_stats_args_with_valid_values,
        sampler_type=SamplerType.CATEGORY,
        distribution_type=ColumnDistributionType.CATEGORICAL,
        distribution=stub_categorical_distribution,
    )
    assert sampler_column_statistics.column_type == "sampler"
    assert isinstance(sampler_column_statistics.distribution, CategoricalDistribution)
    assert sampler_column_statistics.create_report_row_data() == {
        "column name": "test",
        "number unique values": "10 (10.0%)",
        "data type": "str",
        "sampler type": "category",
    }


def test_validation_column_statistics_with_missing_values(stub_general_stats_args_with_missing_values):
    validation_column_statistics = ValidationColumnStatistics(
        **stub_general_stats_args_with_missing_values,
        num_valid_records=MissingValue.CALCULATION_FAILED,
    )
    assert validation_column_statistics.column_type == "validation"
    assert validation_column_statistics.create_report_row_data() == {
        "column name": "test",
        "number unique values": "--",
        "data type": "str",
        "percent valid": "--",
    }


def test_validation_column_statistics_with_valid_values(stub_general_stats_args_with_valid_values):
    validation_column_statistics = ValidationColumnStatistics(
        **stub_general_stats_args_with_valid_values,
        num_valid_records=100,
    )
    assert validation_column_statistics.column_type == "validation"
    assert validation_column_statistics.create_report_row_data() == {
        "column name": "test",
        "number unique values": "10 (10.0%)",
        "data type": "str",
        "percent valid": "100.0%",
    }


def test_categorical_histogram_data():
    # test construction
    categorical_histogram_data = CategoricalHistogramData(
        categories=[lazy.np.int64(1), lazy.np.int64(2), lazy.np.int64(3), lazy.np.int64(4)],
        counts=[3.0, 2.0, 1.0, 0.0],
    )
    assert categorical_histogram_data.categories == [1, 2, 3, 4]
    assert categorical_histogram_data.counts == [3, 2, 1, 0]

    # test from pd series
    categorical_histogram_data = CategoricalHistogramData.from_series(
        lazy.pd.Series(
            [
                lazy.np.float16(1.0),
                lazy.np.float16(1.0),
                lazy.np.float16(2.0),
                lazy.np.float16(3.0),
                lazy.np.float16(3.0),
                lazy.np.float16(1.0),
            ]
        )
    )
    assert categorical_histogram_data.categories == [1, 3, 2]
    assert categorical_histogram_data.counts == [3, 2, 1]


def test_categorical_distribution(stub_categorical_histogram_data):
    categorical_distribution = CategoricalDistribution(
        most_common_value=lazy.np.int8(1),
        least_common_value=lazy.np.int8(3),
        histogram=stub_categorical_histogram_data,
    )
    assert categorical_distribution.most_common_value == 1
    assert categorical_distribution.least_common_value == 3

    categorical_distribution = CategoricalDistribution(
        most_common_value=1.0,
        least_common_value=3.0,
        histogram=stub_categorical_histogram_data,
    )
    assert categorical_distribution.most_common_value == "1.0"
    assert categorical_distribution.least_common_value == "3.0"

    # test from series
    categorical_distribution = CategoricalDistribution.from_series(
        lazy.pd.Series(
            [lazy.np.int8(1), lazy.np.int8(2), lazy.np.int8(3), lazy.np.int8(3), lazy.np.int8(2), lazy.np.int8(3)]
        )
    )
    assert categorical_distribution.most_common_value == 3
    assert categorical_distribution.least_common_value == 1
    assert categorical_distribution.histogram.categories == [3, 2, 1]
    assert categorical_distribution.histogram.counts == [3, 2, 1]


def test_numerical_distribution():
    numerical_distribution = NumericalDistribution(
        min=lazy.np.float16(1.0),
        max=lazy.np.int8(2.0),
        mean=lazy.np.int8(3),
        stddev=lazy.np.int8(4),
        median=5,
    )
    assert numerical_distribution.min == 1
    assert numerical_distribution.max == 2
    assert numerical_distribution.mean == 3.0
    assert numerical_distribution.stddev == 4.0
    assert numerical_distribution.median == 5.0

    assert isinstance(numerical_distribution.min, float)
    assert isinstance(numerical_distribution.max, int)
    assert isinstance(numerical_distribution.mean, float)
    assert isinstance(numerical_distribution.stddev, float)
    assert isinstance(numerical_distribution.median, float)

    # test from series
    numerical_distribution = NumericalDistribution.from_series(lazy.pd.Series([1, 2, 3, 4, 5, lazy.pd.NA]))
    assert numerical_distribution.min == 1
    assert numerical_distribution.max == 5
    assert numerical_distribution.mean == 3.0
    assert numerical_distribution.stddev == 1.58
    assert numerical_distribution.median == 3.0


@pytest.mark.parametrize(
    "series",
    [
        pytest.param(lazy.pd.Series([4.5]), id="numpy-float"),
        pytest.param(lazy.pd.Series([4.5], dtype="Float64"), id="nullable-float"),
        pytest.param(lazy.pd.Series([4.5], dtype=lazy.pd.ArrowDtype(lazy.pa.float64())), id="arrow-float"),
    ],
)
def test_numerical_distribution_from_single_value_keeps_the_defined_statistics(series):
    # The sample standard deviation of one value is undefined: NaN for NumPy-backed series but pd.NA for
    # nullable and Arrow-backed ones. Only that field is undefined; the others must survive.
    distribution = NumericalDistribution.from_series(series)

    assert distribution.min == 4.5
    assert distribution.max == 4.5
    assert distribution.mean == 4.5
    assert distribution.median == 4.5
    assert lazy.np.isnan(distribution.stddev)


def test_numerical_distribution_from_arrow_series_with_several_values_has_a_defined_stddev():
    series = lazy.pd.Series([1, 2, 3, 4, 5], dtype=lazy.pd.ArrowDtype(lazy.pa.int64()))

    distribution = NumericalDistribution.from_series(series)

    assert distribution.stddev == pytest.approx(1.58, abs=0.01)
