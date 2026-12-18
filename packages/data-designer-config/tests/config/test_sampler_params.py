# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
from pydantic import ValidationError

from data_designer.config.sampler_params import (
    CategorySamplerParams,
    DatetimeSamplerParams,
    PersonSamplerParams,
    SamplerType,
    TimeDeltaSamplerParams,
    UUIDSamplerParams,
    is_numerical_sampler_type,
)


@pytest.fixture
def stub_person_sampler_params():
    return PersonSamplerParams(locale="en_US", sex="Female", city="New York", age_range=[18, 30])


def test_category_sampler_params():
    params = CategorySamplerParams(values=["a", "b", "c"], weights=[2, 5, 3])
    assert params.values == ["a", "b", "c"]
    assert params.weights == [0.2, 0.5, 0.3]

    with pytest.raises(ValueError, match="'categories' and 'weights' must have the same length"):
        CategorySamplerParams(values=["a", "b", "c"], weights=[10, 1])


@pytest.mark.parametrize("weights", ([0, 0], [1, -1]))
def test_category_sampler_params_zero_sum_weights(weights):
    with pytest.raises(ValidationError, match="'weights' must sum to a non-zero value"):
        CategorySamplerParams(values=["a", "b"], weights=weights)


def test_datetime_sampler_params():
    params = DatetimeSamplerParams(start="2020-01-01", end="2025-01-01", unit="D")
    assert params.start == "2020-01-01"
    assert params.end == "2025-01-01"
    assert params.unit == "D"

    with pytest.raises(ValueError, match="Invalid datetime format"):
        DatetimeSamplerParams(start="invalid", end="invalid", unit="D")


@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize(
    "value,match",
    [
        ("", "Invalid datetime format"),
        ("NaT", "Invalid datetime format"),
        ("1677-09-20", "outside the supported nanosecond range"),
        ("2262-04-12", "outside the supported nanosecond range"),
    ],
)
def test_datetime_sampler_params_rejects_unrepresentable_endpoints(field: str, value: str, match: str) -> None:
    params = {"start": "1677-09-22", "end": "2024-01-02", field: value}
    with pytest.raises(ValidationError, match=match):
        DatetimeSamplerParams(**params)


@pytest.mark.parametrize(
    "start,end,unit",
    [
        ("2024-06-15", "2024-12-31", "Y"),
        ("2024-01-15", "2024-01-31", "M"),
        ("2024-01-01T12:00:00", "2024-01-01T18:00:00", "D"),
        ("2024-01-01T09:30:00", "2024-01-01T09:45:00", "h"),
        ("2024-01-01T09:30:30", "2024-01-01T09:30:45", "m"),
        ("2024-01-01T09:30:00.250", "2024-01-01T09:30:00.750", "s"),
        ("2024-01-01", "2024-01-01", "D"),
        ("2262-04-10T00:00:00.000000001", "2262-04-11T23:47:16.854775807", "Y"),
    ],
)
def test_datetime_sampler_params_rejects_range_without_unit_boundary(start: str, end: str, unit: str) -> None:
    with pytest.raises(ValidationError, match=f"No '{unit}' boundary falls in the range"):
        DatetimeSamplerParams(start=start, end=end, unit=unit)


@pytest.mark.parametrize(
    "start,unit,expected",
    [
        ("2024-06-15", "Y", "2025"),
        ("2024-01-15", "M", "2024-02"),
        ("2024-01-01T12:00:00", "D", "2024-01-02"),
        ("2024-01-01T09:30:00", "h", "2024-01-01T10"),
        ("2024-01-01T09:30:30", "m", "2024-01-01T09:31"),
        ("2024-01-01T09:30:00.250", "s", "2024-01-01T09:30:01"),
        ("2024-01-01", "Y", "2024"),
    ],
)
def test_datetime_sampler_params_first_unit_boundary(start: str, unit: str, expected: str) -> None:
    params = DatetimeSamplerParams(start=start, end="2030-01-01", unit=unit)
    assert str(params.first_unit_boundary) == expected


def test_timedelta_sampler_params():
    params = TimeDeltaSamplerParams(dt_min=1, dt_max=10, unit="D", reference_column_name="datetime")
    assert params.dt_min == 1
    assert params.dt_max == 10
    assert params.unit == "D"
    assert params.reference_column_name == "datetime"

    with pytest.raises(ValueError, match="'dt_min' must be less than 'dt_max'"):
        TimeDeltaSamplerParams(dt_min=10, dt_max=1, unit="D", reference_column_name="datetime")


def test_uuid_sampler_params():
    params = UUIDSamplerParams(prefix="test", short_form=True, uppercase=True)
    assert params.prefix == "test"
    assert params.short_form is True
    assert params.uppercase is True
    assert params.last_index == 8

    assert UUIDSamplerParams(prefix="invalid", short_form=False).last_index == 32


def test_person_sampler_params(stub_person_sampler_params):
    assert stub_person_sampler_params.locale == "en_US"
    assert stub_person_sampler_params.sex == "Female"
    assert stub_person_sampler_params.city == "New York"
    assert stub_person_sampler_params.age_range == [18, 30]
    assert stub_person_sampler_params.select_field_values is None
    assert stub_person_sampler_params.with_synthetic_personas is False
    assert stub_person_sampler_params.generator_kwargs == [
        "sex",
        "city",
        "age_range",
        "select_field_values",
        "with_synthetic_personas",
    ]
    assert stub_person_sampler_params.people_gen_key == "en_US"

    # update with synthetic personas
    stub_person_sampler_params.with_synthetic_personas = True
    assert stub_person_sampler_params.people_gen_key == "en_US_with_personas"


def test_person_sampler_age_range_validation():
    with pytest.raises(
        ValidationError,
        match="The first integer \\(min age\\) must be greater than or equal to 0, but the first integer provided was -1",
    ):
        PersonSamplerParams(locale="en_US", age_range=[-1, 15])
    with pytest.raises(
        ValidationError,
        match="The second integer \\(max age\\) must be less than or equal to 114, but the second integer provided was 1000",
    ):
        PersonSamplerParams(locale="en_US", age_range=[18, 1000])
    with pytest.raises(
        ValidationError, match="The first integer \\(min age\\) must be less than the second integer \\(max age\\)"
    ):
        PersonSamplerParams(locale="en_US", age_range=[18, 17])


def test_person_sampler_locale_validation():
    with pytest.raises(
        ValidationError,
        match="Person sampling from managed datasets is only supported for the following locales:",
    ):
        PersonSamplerParams(locale="invalid", age_range=[18, 30])


def test_person_sampler_state_validation():
    # state parameter has been replaced with select_field_values
    # Testing that select_field_values works correctly
    person_sampler = PersonSamplerParams(
        locale="en_US", select_field_values={"state": ["NY", "CA"]}, age_range=[18, 30]
    )
    assert person_sampler.select_field_values == {"state": ["NY", "CA"]}


def test_person_sampler_with_synthetic_personas_validation():
    # PersonSamplerParams now only supports locales with managed datasets
    # so trying to use a non-managed locale will fail before with_synthetic_personas is even validated
    with pytest.raises(
        ValidationError,
        match="Person sampling from managed datasets is only supported for the following locales:",
    ):
        PersonSamplerParams(locale="es_ES", with_synthetic_personas=True, age_range=[18, 30])


def test_is_numerical_sampler_type():
    assert is_numerical_sampler_type(SamplerType.BERNOULLI_MIXTURE) is True
    assert is_numerical_sampler_type(SamplerType.BERNOULLI) is True
    assert is_numerical_sampler_type(SamplerType.BINOMIAL) is True
    assert is_numerical_sampler_type(SamplerType.GAUSSIAN) is True
    assert is_numerical_sampler_type(SamplerType.POISSON) is True
    assert is_numerical_sampler_type(SamplerType.SCIPY) is True
    assert is_numerical_sampler_type(SamplerType.UNIFORM) is True
    assert is_numerical_sampler_type(SamplerType.CATEGORY) is False
    assert is_numerical_sampler_type(SamplerType.DATETIME) is False
    assert is_numerical_sampler_type(SamplerType.TIMEDELTA) is False
    assert is_numerical_sampler_type(SamplerType.UUID) is False
    assert is_numerical_sampler_type(SamplerType.PERSON) is False
    assert is_numerical_sampler_type(SamplerType.SUBCATEGORY) is False


@pytest.mark.parametrize("locale", ["en_GB", "de_DE"])
@pytest.mark.parametrize("with_synthetic_personas", [False, True])
def test_person_sampler_uk_germany_locales(locale: str, with_synthetic_personas: bool) -> None:
    params = PersonSamplerParams(locale=locale, with_synthetic_personas=with_synthetic_personas)
    restored = PersonSamplerParams.model_validate_json(params.model_dump_json())

    assert restored == params
    assert params.people_gen_key == (f"{locale}_with_personas" if with_synthetic_personas else locale)


@pytest.mark.parametrize("narratives, suffix", [(False, ""), (True, "_with_personas")])
def test_person_finance_selection_round_trip(narratives: bool, suffix: str) -> None:
    params = PersonSamplerParams(locale="ja_JP", domain="finance", with_synthetic_personas=narratives)
    assert PersonSamplerParams.model_validate_json(params.model_dump_json()) == params
    assert params.people_gen_key == f"ja_JP_finance{suffix}"
    assert "domain" not in params.generator_kwargs


@pytest.mark.parametrize("locale, domain", [("en_US", "finance"), ("ja_JP", "unknown"), ("ja_JP", "")])
def test_unpublished_person_domain_rejected(locale: str, domain: str) -> None:
    with pytest.raises(ValidationError, match=f"locale {locale!r} and domain {domain!r}"):
        PersonSamplerParams(locale=locale, domain=domain)
