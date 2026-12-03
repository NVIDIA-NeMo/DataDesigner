# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from unittest.mock import Mock, patch

import pytest

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.column_configs import ExpressionColumnConfig
from data_designer.config.run_config import JinjaRenderingEngine, RunConfig
from data_designer.engine.column_generators.generators.expression import ExpressionColumnGenerator
from data_designer.engine.column_generators.utils.errors import ExpressionTemplateRenderError
from data_designer.engine.processing.ginja.exceptions import UserTemplateError, UserTemplateUnsupportedFiltersError
from data_designer.engine.processing.utils import CoercedColumnWarnings
from data_designer.engine.resources.resource_provider import ResourceProvider


def _create_test_config(name="test_column", expr="{{ col1 }}", dtype="str"):
    """Helper function to create test expression config."""
    return ExpressionColumnConfig(name=name, expr=expr, dtype=dtype)


def _create_test_generator(config=None, resource_provider=None):
    """Helper function to create test generator."""
    if config is None:
        config = _create_test_config()
    if resource_provider is None:
        resource_provider = Mock(spec=ResourceProvider)
        resource_provider.template_coercion_warnings = CoercedColumnWarnings()
        resource_provider.run_config = RunConfig()
    return ExpressionColumnGenerator(config=config, resource_provider=resource_provider)


def test_generator_creation():
    config = _create_test_config("test_column", "{{ col1 + col2 }}", "int")
    generator = _create_test_generator(config)
    assert generator.config == config


@patch(
    "data_designer.engine.column_generators.generators.expression.WithJinja2UserTemplateRendering.prepare_jinja2_template_renderer",
    autospec=True,
)
@patch(
    "data_designer.engine.column_generators.generators.expression.WithJinja2UserTemplateRendering.render_template",
    autospec=True,
)
@patch("data_designer.engine.column_generators.generators.expression.TemplateContextPreparer.prepare", autospec=True)
def test_generate_with_dataframe(mock_deserialize, mock_render, mock_prepare):
    config = _create_test_config("sum_column", "{{ col1 + col2 }}", "int")
    generator = _create_test_generator(config)

    df = lazy.pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})

    mock_prepare.return_value = None
    mock_deserialize.side_effect = lambda _, record: record
    mock_render.side_effect = ["5", "7", "9"]

    result = generator.generate(df)

    assert "sum_column" in result.columns
    assert result["sum_column"].tolist() == [5, 7, 9]

    mock_prepare.assert_called_once_with(generator, "{{ col1 + col2 }}", ["col1", "col2"])
    assert mock_render.call_count == 3
    assert mock_deserialize.call_count == 3


@patch(
    "data_designer.engine.column_generators.generators.expression.WithJinja2UserTemplateRendering.prepare_jinja2_template_renderer",
    autospec=True,
)
@patch(
    "data_designer.engine.column_generators.generators.expression.WithJinja2UserTemplateRendering.render_template",
    autospec=True,
)
@patch("data_designer.engine.column_generators.generators.expression.TemplateContextPreparer.prepare", autospec=True)
def test_generate_with_different_dtypes(mock_deserialize, mock_render, mock_prepare):
    config = _create_test_config("result_column", "{{ col1 }}", "float")
    generator = _create_test_generator(config)

    df = lazy.pd.DataFrame({"col1": [1, 2, 3]})

    mock_prepare.return_value = None
    mock_deserialize.side_effect = lambda _, record: record
    mock_render.side_effect = ["1.5", "2.7", "3.9"]

    result = generator.generate(df)

    assert "result_column" in result.columns
    assert result["result_column"].tolist() == [1.5, 2.7, 3.9]


@patch(
    "data_designer.engine.column_generators.generators.expression.WithJinja2UserTemplateRendering.prepare_jinja2_template_renderer",
    autospec=True,
)
@patch(
    "data_designer.engine.column_generators.generators.expression.WithJinja2UserTemplateRendering.render_template",
    autospec=True,
)
@patch("data_designer.engine.column_generators.generators.expression.TemplateContextPreparer.prepare", autospec=True)
def test_generate_with_bool_dtype_numeric(mock_deserialize, mock_render, mock_prepare):
    config = _create_test_config("bool_column", "{{ col1 }}", "bool")
    generator = _create_test_generator(config)

    df = lazy.pd.DataFrame({"col1": [1, 0, 1]})

    mock_prepare.return_value = None
    mock_deserialize.side_effect = lambda _, record: record
    mock_render.side_effect = ["1", "0", "1.0"]

    result = generator.generate(df)

    assert "bool_column" in result.columns
    assert result["bool_column"].tolist() == [True, False, True]


@patch(
    "data_designer.engine.column_generators.generators.expression.WithJinja2UserTemplateRendering.prepare_jinja2_template_renderer",
    autospec=True,
)
@patch(
    "data_designer.engine.column_generators.generators.expression.WithJinja2UserTemplateRendering.render_template",
    autospec=True,
)
@patch("data_designer.engine.column_generators.generators.expression.TemplateContextPreparer.prepare", autospec=True)
def test_generate_with_bool_dtype_string(mock_deserialize, mock_render, mock_prepare):
    config = _create_test_config("bool_column", "{{ col1 }}", "bool")
    generator = _create_test_generator(config)

    df = lazy.pd.DataFrame({"col1": ["true", "false", "True"]})

    mock_prepare.return_value = None
    mock_deserialize.side_effect = lambda _, record: record
    mock_render.side_effect = ["true", "false", "True"]

    result = generator.generate(df)

    assert "bool_column" in result.columns
    assert result["bool_column"].tolist() == [True, False, True]


def test_cast_type_invalid_dtype():
    config = _create_test_config("test_column", "{{ col1 }}", "str")
    generator = _create_test_generator(config)

    # Bypass pydantic validation to test the ValueError branch
    generator.config.dtype = "invalid"

    with pytest.raises(ValueError, match="Invalid dtype: invalid"):
        generator._cast_type("test_value")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (str(2**53 - 1), 2**53 - 1),
        (str(2**53), 2**53),
        (str(2**53 + 1), 2**53 + 1),
        (str(-(2**53 - 1)), -(2**53 - 1)),
        (str(-(2**53)), -(2**53)),
        (str(-(2**53 + 1)), -(2**53 + 1)),
        (str(2**63 - 1), 2**63 - 1),
        (str(-(2**63)), -(2**63)),
        (" 42 ", 42),
        ("+7", 7),
        ("3.0", 3),
        ("1e3", 1000),
        ("-3.9", -3),
    ],
)
def test_cast_type_int_keeps_exact_values(value: str, expected: int) -> None:
    generator = _create_test_generator(_create_test_config("number", "{{ value }}", "int"))

    result = generator._cast_type(value)

    assert type(result) is int
    assert result == expected


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("not-a-number", ValueError),
        ("nan", ValueError),
        ("inf", OverflowError),
        ("1e400", OverflowError),
        pytest.param("9" * 309, OverflowError, id="309-digits"),
        pytest.param("-" + "9" * 309, OverflowError, id="minus-309-digits"),
    ],
)
def test_cast_type_int_rejects_invalid_values(value: str, error: type[Exception]) -> None:
    generator = _create_test_generator(_create_test_config("number", "{{ value }}", "int"))

    with pytest.raises(error):
        generator._cast_type(value)


def test_generate_int_dtype_preserves_large_values() -> None:
    values = [2**53 + 1, 2**63 - 1, -(2**63)]
    config = _create_test_config("number", "{{ value }}", "int")
    generator = _create_test_generator(config)
    df = lazy.pd.DataFrame({"value": values})

    result = generator.generate(df)

    assert result["number"].dtype == "int64"
    assert result["number"].tolist() == values


def test_generate_int_dtype_drops_only_the_out_of_range_row() -> None:
    config = _create_test_config("number", "{{ value }}", "int")
    generator = _create_test_generator(config)
    df = lazy.pd.DataFrame({"value": ["1", "9" * 309, "3"]})

    result = generator.generate(df)

    assert result.index.tolist() == [0, 2]
    assert result["number"].tolist() == [1, 3]


def test_generate_coerces_scalar_strings_by_default_and_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    config = _create_test_config("next", "{{ n + 1 }} {{ flag }}", "str")
    generator = _create_test_generator(config)
    df = lazy.pd.DataFrame({"n": ["5", "6"], "flag": ["true", "false"], "other": ["1", "2"]})

    with caplog.at_level(logging.WARNING):
        result = generator.generate(df)

    assert result["next"].tolist() == ["6 True", "7 False"]
    assert len(caplog.messages) == 2
    assert "column 'n' as numbers" in caplog.messages[0]
    assert "column 'flag' as booleans" in caplog.messages[1]


def test_generate_keeps_scalar_strings_when_enabled(caplog: pytest.LogCaptureFixture) -> None:
    config = _create_test_config("label", "v{{ version }} {{ flag }} {{ flag == 'true' }} {{ meta.score }}", "str")
    resource_provider = Mock(spec=ResourceProvider)
    resource_provider.template_coercion_warnings = CoercedColumnWarnings()
    resource_provider.run_config = RunConfig(keep_template_scalar_strings=True)
    generator = _create_test_generator(config, resource_provider)
    df = lazy.pd.DataFrame(
        {"version": ["1.10", "1e3"], "flag": ["true", "null"], "meta": ['{"score": 95}', '{"score": 42}']}
    )

    with caplog.at_level(logging.WARNING):
        result = generator.generate(df)

    assert result["label"].tolist() == ["v1.10 true True 95", "v1e3 null False 42"]
    assert caplog.messages == []


def test_generate_with_missing_columns():
    config = _create_test_config("test_column", "{{ col1 }}", "str")
    generator = _create_test_generator(config)

    df = lazy.pd.DataFrame({"col2": [1, 2, 3]})

    with pytest.raises(
        ExpressionTemplateRenderError,
        match=r"There was an error preparing the Jinja2 expression template. The following columns \['col1'\] are missing!",
    ):
        generator.generate(df)


def test_generate_drops_empty_rendered_rows_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    config = _create_test_config("output", "{{ answer }}", "str")
    generator = _create_test_generator(config)
    df = lazy.pd.DataFrame({"answer": ["42", "", "   ", "7"]})

    with caplog.at_level(logging.WARNING):
        result = generator.generate(df)

    assert result["output"].tolist() == ["42", "7"]
    assert result.index.tolist() == [0, 3]
    assert "Expression column 'output' dropped 2/4 rows after render: EmptyRenderedExpression=2." in caplog.text
    assert "Continuing with 2 rows." in caplog.text


def test_generate_drops_row_specific_template_errors(caplog: pytest.LogCaptureFixture) -> None:
    config = _create_test_config("ratio", "{{ 1 / denominator }}", "float")
    generator = _create_test_generator(config)
    df = lazy.pd.DataFrame({"denominator": [1, 0, 2]})

    with caplog.at_level(logging.WARNING):
        result = generator.generate(df)

    assert result["ratio"].tolist() == [1.0, 0.5]
    assert result.index.tolist() == [0, 2]
    assert "TemplateRenderError=1" in caplog.text


def test_generate_drops_type_cast_errors(caplog: pytest.LogCaptureFixture) -> None:
    config = _create_test_config("number", "{{ value }}", "int")
    generator = _create_test_generator(config)
    df = lazy.pd.DataFrame({"value": ["1", "not-a-number", "3"]})

    with caplog.at_level(logging.WARNING):
        result = generator.generate(df)

    assert result["number"].tolist() == [1, 3]
    assert result.index.tolist() == [0, 2]
    assert "TypeCastError=1" in caplog.text


def test_generate_raises_when_all_rows_drop(caplog: pytest.LogCaptureFixture) -> None:
    config = _create_test_config("output", "{{ answer }}", "str")
    generator = _create_test_generator(config)
    df = lazy.pd.DataFrame({"answer": ["", "   "]})

    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(
            UserTemplateError,
            match="Expression column 'output' produced no valid rows.",
        ),
    ):
        generator.generate(df)

    assert "Expression column 'output' dropped 2/2 rows after render: EmptyRenderedExpression=2." in caplog.text


def test_generate_respects_run_config_jinja_rendering_engine() -> None:
    df = lazy.pd.DataFrame({"col1": [["a", "b"]]})

    native_provider = Mock(spec=ResourceProvider)

    native_provider.template_coercion_warnings = CoercedColumnWarnings()
    native_provider.run_config = RunConfig(jinja_rendering_engine=JinjaRenderingEngine.NATIVE)
    native_generator = _create_test_generator(
        _create_test_config("joined", "{{ col1 | join('-') }}", "str"),
        native_provider,
    )
    native_result = native_generator.generate(df)
    assert native_result["joined"].tolist() == ["a-b"]

    secure_provider = Mock(spec=ResourceProvider)

    secure_provider.template_coercion_warnings = CoercedColumnWarnings()
    secure_provider.run_config = RunConfig(jinja_rendering_engine=JinjaRenderingEngine.SECURE)
    secure_generator = _create_test_generator(
        _create_test_config("joined", "{{ col1 | join('-') }}", "str"),
        secure_provider,
    )

    with pytest.raises(UserTemplateUnsupportedFiltersError):
        secure_generator.generate(df)


@pytest.mark.parametrize("dtype", [None, "string"], ids=["inferred", "string"])
def test_generate_sees_a_missing_text_value_as_none(dtype: str | None) -> None:
    config = _create_test_config("rendered", "{{ 'MISSING' if value is none else 'PRESENT' }}", "str")
    df = lazy.pd.DataFrame({"value": lazy.pd.Series(["present", None, ""], dtype=dtype)})

    result = _create_test_generator(config).generate(df)

    assert result["rendered"].tolist() == ["PRESENT", "MISSING", "PRESENT"]


def test_generate_keeps_nested_values() -> None:
    config = _create_test_config("rendered", "{{ 'NONE' if payload['key'] is none else payload['key'] }}", "str")
    df = lazy.pd.DataFrame({"payload": [{"key": None}, {"key": "set"}]})

    result = _create_test_generator(config).generate(df)

    assert result["rendered"].tolist() == ["NONE", "set"]
