# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, call, patch

import pytest
from faker import Faker
from faker.config import AVAILABLE_LOCALES as FAKER_AVAILABLE_LOCALES

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.sampler_params import PersonSamplerParams
from data_designer.config.utils.constants import AVAILABLE_LOCALES
from data_designer.engine.resources.managed_dataset_generator import ManagedDatasetGenerator
from data_designer.engine.resources.person_reader import LocalPersonReader
from data_designer.engine.sampling_gen.data_sources.errors import PersonSamplerConstraintsError
from data_designer.engine.sampling_gen.data_sources.sources import PersonSampler
from data_designer.engine.sampling_gen.entities.person import load_person_data_sampler
from data_designer.engine.sampling_gen.errors import ManagedDatasetGeneratorError
from data_designer.engine.sampling_gen.generator import DatasetGenerator
from data_designer.engine.sampling_gen.people_gen import PeopleGenFaker, PeopleGenFromDataset
from data_designer.engine.sampling_gen.schema import DataSchema

if TYPE_CHECKING:
    import pandas as pd

NUM_PEOPLE = 100
FAKER_LOCALE = "en_GB"
PGM_LOCALE = "en_US"


def test_all_available_locales(stub_people_gen_resource):
    # Filter out deprecated locales to avoid warnings
    deprecated_locales = {"fr_QC"}  # fr_QC is deprecated, use fr_CA instead
    available_locales = [locale for locale in AVAILABLE_LOCALES if locale not in deprecated_locales]

    for locale in available_locales:
        if locale == PGM_LOCALE:
            pop = stub_people_gen_resource[locale].generate(NUM_PEOPLE)
        else:
            pop = PeopleGenFaker(Faker(locale), locale).generate(NUM_PEOPLE)
        assert {p["locale"] for p in pop} == {locale}
        assert len(pop) == NUM_PEOPLE


def test_available_locales_are_the_same_as_faker_available_locales():
    faker_locales = set(FAKER_AVAILABLE_LOCALES)
    faker_locales.remove("fr_QC")
    assert set(AVAILABLE_LOCALES) == set(faker_locales)


def test_people_fix_parameters_faker():
    pop = PeopleGenFaker(Faker(FAKER_LOCALE), FAKER_LOCALE).generate(NUM_PEOPLE, sex="Male", city="London")
    assert len(pop) == NUM_PEOPLE
    assert {p["sex"] for p in pop} == {"Male"}
    assert {p["city"] for p in pop} == {"London"}
    assert {p["locale"] for p in pop} == {FAKER_LOCALE}


def test_people_fix_parameters_pgm(stub_people_gen_pgm):
    pop = stub_people_gen_pgm.generate(NUM_PEOPLE, sex="Female", city="Brooklyn")
    assert len(pop) == NUM_PEOPLE
    assert {p["sex"] for p in pop} == {"Female"}
    assert {p["city"] for p in pop} == {"Brooklyn"}
    assert {p["locale"] for p in pop} == {PGM_LOCALE}


def test_people_with_personas_pgm(stub_people_gen_with_personas):
    pop = stub_people_gen_with_personas.generate(NUM_PEOPLE, with_synthetic_personas=True)
    assert len(pop) == NUM_PEOPLE
    assert {p["locale"] for p in pop} == {PGM_LOCALE}
    # Check that at least one person has the career_goals_and_ambitions field
    assert any("career_goals_and_ambitions" in p for p in pop)


@pytest.mark.parametrize(
    "locale,demographics",
    [
        (
            "en_GB",
            {
                "district": "Camden",
                "ethnicity": "White British",
                "country_of_birth": "United Kingdom",
                "disability": "Not disabled",
                "region": "London",
                "religion": "No religion",
                "industry": "Education",
            },
        ),
        (
            "de_DE",
            {
                "migration_background": "No migration background",
                "employment_status": "Employed",
                "job_position": "Employee",
                "district": "Berlin",
                "region": "Berlin",
                "occupation_kldb": "831",
                "last_occupation": "Teacher",
                "last_occupation_kldb": "841",
                "kreis_code": "11000",
                "nationality": "German",
                "household_type": "Single person",
                "housing_tenure": "Rented",
                "religion": "No religion",
                "industry": "Education",
            },
        ),
    ],
)
@pytest.mark.parametrize("with_synthetic_personas", [False, True])
def test_managed_uk_germany_sampling(
    tmp_path: Path, locale: str, demographics: dict[str, Any], with_synthetic_personas: bool
) -> None:
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    record = {
        "first_name": "Alex",
        "last_name": "Smith",
        "age": 35,
        "sex": "Weiblich" if locale == "de_DE" else "Female",
        "persona": "Enjoys learning languages.",
        "finance_persona": "Saves regularly.",
        "healthcare_persona": "Exercises daily.",
        "openness": '{"t_score": 60, "label": "High"}',
        "internal_metadata": "excluded",
        **demographics,
    }
    geography_field = "district"
    other_record = {**record, geography_field: "Elsewhere"}
    lazy.pd.DataFrame([record, other_record]).to_parquet(dataset_dir / f"{locale}.parquet")

    class CheckingPersonReader(LocalPersonReader):
        def execute(self, query: str, parameters: list[Any]) -> pd.DataFrame:
            frame = super().execute(query, parameters)
            if query.lstrip().lower().startswith("select "):
                assert "internal_metadata" not in frame
                assert ("persona" in frame) == with_synthetic_personas
            return frame

    engine = load_person_data_sampler(CheckingPersonReader(tmp_path), locale)
    generator = PeopleGenFromDataset(engine, locale)

    params = PersonSamplerParams(
        locale=locale,
        age_range=[30, 40],
        sex="Female",
        select_field_values={geography_field: [demographics[geography_field]]},
        with_synthetic_personas=with_synthetic_personas,
    )
    sampler = PersonSampler(params, people_gen_resource={params.people_gen_key: generator})
    people = sampler.sample(1)

    assert len(people) == 1
    person = people[0]
    assert person["locale"] == locale
    assert person["age"] == 35
    assert person["sex"] == "Female"
    assert person["birth_date"]
    assert person["email_address"]
    assert person["phone_number"] is None
    assert person["national_id"] is None
    assert "internal_metadata" not in person
    for field, value in demographics.items():
        assert person[field] == value
    for field in ["persona", "finance_persona", "healthcare_persona", "openness"]:
        assert (field in person) == with_synthetic_personas
        if with_synthetic_personas:
            assert person[field] == record[field]


@pytest.mark.parametrize(
    "locale,field,selected_value,other_value",
    [
        ("es_SV", "care_access", "Public", "Private"),
        ("es_SV", "disability_status", "None", "Physical"),
        ("es_SV", "income_band", "Low", "High"),
        ("es_SV", "languages_spoken", "Spanish", "English"),
        ("vi_VN", "household_size", 4, 2),
    ],
)
@pytest.mark.parametrize("with_synthetic_personas", [False, True])
def test_managed_locale_demographic_output_and_filtering(
    tmp_path: Path,
    locale: str,
    field: str,
    selected_value: str | int,
    other_value: str | int,
    with_synthetic_personas: bool,
) -> None:
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    record = {
        "first_name": "Alex",
        "last_name": "Smith",
        "age": 35,
        "persona": "Enjoys learning languages.",
        field: selected_value,
    }
    lazy.pd.DataFrame([record, {**record, field: other_value}]).to_parquet(dataset_dir / f"{locale}.parquet")
    generator = PeopleGenFromDataset(load_person_data_sampler(LocalPersonReader(tmp_path), locale), locale)
    params = PersonSamplerParams(
        locale=locale,
        select_field_values={field: [str(selected_value)]},
        with_synthetic_personas=with_synthetic_personas,
    )
    sampler = PersonSampler(params, people_gen_resource={params.people_gen_key: generator})

    people = sampler.sample(1)

    assert len(people) == 1
    assert all(person[field] == selected_value for person in people)
    assert all(person["locale"] == locale for person in people)
    assert all(("persona" in person) == with_synthetic_personas for person in people)


def test_managed_sampling_gives_none_for_a_value_only_some_people_have(tmp_path: Path) -> None:
    """A field empty for some sampled people, such as en_SG's middle_name, comes back as None."""
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    records = [
        {"first_name": "Chin", "middle_name": "Peng", "last_name": "Tan", "age": 67, "industry": "Finance"},
        {"first_name": "Noor", "middle_name": None, "last_name": "Ismail", "age": 60, "industry": None},
        {"first_name": "Lin", "middle_name": "Hui", "last_name": "Chng", "age": 73, "industry": None},
        {"first_name": "Gulzar", "middle_name": None, "last_name": "Subramaniam", "age": 53, "industry": "Education"},
    ]
    lazy.pd.DataFrame(records).to_parquet(dataset_dir / "en_SG.parquet")
    generator = PeopleGenFromDataset(load_person_data_sampler(LocalPersonReader(tmp_path), "en_SG"), "en_SG")
    params = PersonSamplerParams(locale="en_SG")
    sampler = PersonSampler(params, people_gen_resource={params.people_gen_key: generator})

    people = sampler.sample(len(records))

    expected = {record["first_name"]: record for record in records}
    assert sorted(person["first_name"] for person in people) == sorted(expected)
    for person in people:
        assert person["middle_name"] == expected[person["first_name"]]["middle_name"]
        assert person["industry"] == expected[person["first_name"]]["industry"]
        assert person["email_address"]


@pytest.mark.parametrize("with_narratives", [False, True])
def test_general_and_finance_persons_in_one_recipe(tmp_path: Path, with_narratives: bool) -> None:
    assets = tmp_path / "publisher's assets"
    dataset_dir = assets / "datasets"
    dataset_dir.mkdir(parents=True)
    general = {"first_name": "Hana", "last_name": "Sato", "age": 35, "sex": "女"}
    finance = {
        **general,
        "sex": "女性",
        "first_name": "Aiko",
        "personal_income": "50万円未満",
        "household_financial_assets": "500万円以上",
        "family_type": "夫婦",
        "financial_concerns_persona": "老後の備え",
        "financial_plan": None,
    }
    lazy.pd.DataFrame([general]).to_parquet(dataset_dir / "ja_JP.parquet")
    lazy.pd.DataFrame(
        [
            finance,
            {**finance, "first_name": "Other income", "personal_income": "別の収入"},
            {**finance, "first_name": "Other narrative", "financial_concerns_persona": "別の関心"},
        ]
    ).to_parquet(dataset_dir / "ja_JP_finance.parquet")
    general_params = {"locale": "ja_JP", "sex": "Female"}
    finance_params = {
        **general_params,
        "domain": "finance",
        "select_field_values": {"personal_income": ["50万円未満"], "financial_concerns_persona": ["老後の備え"]},
        "with_synthetic_personas": with_narratives,
    }
    schema = DataSchema.model_validate(
        {
            "columns": [
                {"name": "general", "sampler_type": "person", "params": general_params},
                {"name": "finance", "sampler_type": "person", "params": finance_params},
                {
                    "name": "conditional",
                    "sampler_type": "person",
                    "params": general_params,
                    "conditional_params": {"general.age >= 18": finance_params},
                },
            ]
        }
    )
    reader = LocalPersonReader(assets)
    loader = Mock(wraps=partial(load_person_data_sampler, reader))
    generator = DatasetGenerator(None, schema=schema, person_generator_loader=loader)
    assert loader.call_args_list == [call(locale="ja_JP"), call(locale="ja_JP", domain="finance")]
    with patch.object(reader, "get_dataset_uri", wraps=reader.get_dataset_uri) as resolve:
        row = generator.generate(1).iloc[0]
    assert resolve.call_args_list.count(call("ja_JP")) == 1
    assert resolve.call_args_list.count(call("ja_JP_finance")) == 2

    assert row["general"]["first_name"] == "Hana"
    assert row["general"]["locale"] == "ja_JP"
    assert row["general"]["sex"] == "Female"
    assert "household_financial_assets" not in row["general"]
    for person in [row["finance"], row["conditional"]]:
        assert person["first_name"] == "Aiko"
        assert person["locale"] == "ja_JP"
        assert person["sex"] == "Female"
        assert person["household_financial_assets"] == "500万円以上"
        assert person["family_type"] == "夫婦"
        assert ("financial_concerns_persona" in person) == with_narratives
        assert "financial_plan" not in person


@pytest.mark.parametrize(
    ("params", "field", "identifier"),
    [
        ({"locale": "ja_JP"}, "personal_income", "ja_JP"),
        ({"locale": "ja_JP", "domain": "finance"}, "blood_pressure_status", "ja_JP_finance"),
    ],
)
def test_person_filters_validate_conditional_fields_before_reading(
    params: dict[str, str], field: str, identifier: str
) -> None:
    with pytest.raises(ValueError, match=f"{field}.*{identifier}"):
        DataSchema.model_validate(
            {
                "columns": [
                    {
                        "name": "person",
                        "sampler_type": "person",
                        "params": {"locale": "ja_JP"},
                        "conditional_params": {"true": {**params, "select_field_values": {field: ["example"]}}},
                    }
                ]
            }
        )


def test_legacy_loader_and_generator_still_serve_serialized_general_person(tmp_path: Path) -> None:
    class LegacyGenerator(ManagedDatasetGenerator):
        def generate_samples(self, size: int, evidence: dict[str, Any]) -> pd.DataFrame:
            assert size == 1
            assert set(evidence) == {"age"}
            return lazy.pd.DataFrame([{"first_name": "Aiko", "last_name": "Sato", "age": 32}])

    def loader(*, locale: str) -> ManagedDatasetGenerator:
        return LegacyGenerator(LocalPersonReader(tmp_path), locale)

    schema = DataSchema.model_validate_json(
        '{"columns":[{"name":"person","sampler_type":"person","params":{"locale":"ja_JP"}}]}'
    )
    generator = DatasetGenerator(None, schema=schema, person_generator_loader=loader)
    assert generator.generate(1).iloc[0]["person"]["locale"] == "ja_JP"
    finance_schema = DataSchema.model_validate(
        {
            "columns": [
                {
                    "name": "person",
                    "sampler_type": "person",
                    "params": {"locale": "ja_JP", "domain": "finance"},
                }
            ]
        }
    )
    with pytest.raises(ManagedDatasetGeneratorError, match="domain-aware loader") as failure:
        DatasetGenerator(None, schema=finance_schema, person_generator_loader=loader)
    assert isinstance(failure.value.__cause__, TypeError)


def test_domain_loader_preserves_internal_type_error() -> None:
    cause = TypeError("custom reader setup failed")

    def loader(*, locale: str, domain: str) -> ManagedDatasetGenerator:
        raise cause

    schema = DataSchema.model_validate(
        {
            "columns": [
                {
                    "name": "person",
                    "sampler_type": "person",
                    "params": {"locale": "ja_JP", "domain": "finance"},
                }
            ]
        }
    )
    with pytest.raises(ManagedDatasetGeneratorError, match="custom reader setup failed") as failure:
        DatasetGenerator(None, schema=schema, person_generator_loader=loader)
    assert failure.value.__cause__ is cause


def test_finance_age_filter_intersects_the_age_range(tmp_path: Path) -> None:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    rows = [{"first_name": "Aiko", "last_name": "Sato", "age": age} for age in [30, 31, 60]]
    lazy.pd.DataFrame(rows).to_parquet(datasets / "ja_JP_finance.parquet")
    params = PersonSamplerParams(
        locale="ja_JP", domain="finance", age_range=[18, 40], select_field_values={"age": ["30", "60"]}
    )
    engine = load_person_data_sampler(LocalPersonReader(tmp_path), params.locale, params.domain)
    generator = PeopleGenFromDataset(engine, params.locale, params.domain)
    sampler = PersonSampler(params, people_gen_resource={params.people_gen_key: generator})

    assert sampler.sample(1)[0]["age"] == 30
    with pytest.raises(PersonSamplerConstraintsError, match="Only 1 samples"):
        sampler.sample(2)

    disjoint = params.model_copy(update={"select_field_values": {"age": ["60"]}})
    sampler = PersonSampler(disjoint, people_gen_resource={disjoint.people_gen_key: generator})
    with pytest.raises(PersonSamplerConstraintsError, match="Only 0 samples"):
        sampler.sample(1)
