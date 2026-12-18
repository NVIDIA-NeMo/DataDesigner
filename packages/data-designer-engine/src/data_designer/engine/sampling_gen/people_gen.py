# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
import uuid
from abc import ABC, abstractmethod
from copy import deepcopy
from inspect import signature
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.constants import DEFAULT_AGE_RANGE
from data_designer.engine.processing.utils import dataframe_to_records
from data_designer.engine.resources.managed_dataset_generator import ManagedDatasetGenerator
from data_designer.engine.sampling_gen.entities.person import (
    convert_age_to_birth_date,
    generate_and_insert_derived_fields,
    get_person_field_groups,
)
from data_designer.engine.sampling_gen.errors import ManagedDatasetGeneratorError
from data_designer.engine.sampling_gen.person_constants import faker_constants

if TYPE_CHECKING:
    import faker
    import pandas as pd

    from data_designer.config.sampler_params import PersonSamplerParams
    from data_designer.engine.sampling_gen.schema import DataSchema

    EngineT: TypeAlias = faker.Faker | ManagedDatasetGenerator
else:
    EngineT: TypeAlias = Any


class LocalePersonGeneratorLoader(Protocol):
    def __call__(self, *, locale: str) -> ManagedDatasetGenerator: ...


class DomainPersonGeneratorLoader(Protocol):
    def __call__(self, *, locale: str, domain: str) -> ManagedDatasetGenerator: ...


PersonGeneratorLoader: TypeAlias = LocalePersonGeneratorLoader | DomainPersonGeneratorLoader


class PeopleGen(ABC):
    """Unified interface for generating people data."""

    def __init__(self, engine: EngineT, locale: str):
        self.locale = locale
        self._engine = engine

    def set_engine(self, engine: EngineT) -> None:
        self._engine = engine

    @abstractmethod
    def generate(self, n: int, **kwargs) -> list[dict[str, Any]]: ...


class PeopleGenFaker(PeopleGen):
    @property
    def _fake(self) -> faker.Faker:
        return self._engine

    def try_fake_else_none(self, attr_name: str, none_fill: Any | None = None) -> type:
        try:
            return getattr(self._fake, attr_name)()
        except AttributeError:
            return none_fill

    def _generate_name_and_sex(self, **kwargs) -> dict[str, str]:
        options = faker_constants.sex
        if "sex" in kwargs and kwargs["sex"] in [*options, *[[o] for o in options]]:
            sex = random.choice(kwargs["sex"]) if isinstance(kwargs["sex"], list) else kwargs["sex"]
        else:
            sex = random.choice(options)

        return {
            "first_name": getattr(self._fake, f"first_name_{sex.lower()}")(),
            "last_name": getattr(self._fake, f"last_name_{sex.lower()}")(),
            "middle_name": None,
            "sex": sex,
        }

    def _generate_address_fields(self, **kwargs) -> dict[str, str]:
        address = {
            "street_number": self.try_fake_else_none(faker_constants.attr_map["street_number"]),
            "street_name": self.try_fake_else_none("street_name"),
        }

        # Location fields can be filtered using the fixed_kwargs.
        for attr in faker_constants.location:
            if attr in kwargs:
                address[attr] = random.choice(kwargs[attr]) if isinstance(kwargs[attr], list) else kwargs[attr]
            else:
                address[attr] = self.try_fake_else_none(attr)

        return address

    def _generate_age(self, **kwargs) -> int:
        return random.randint(*kwargs.get("age_range", DEFAULT_AGE_RANGE))

    def _generate_marital_status(self, **kwargs) -> str:
        return random.choice(faker_constants.marital_status)

    def _generate_bachelors_field(self, **kwargs) -> str:
        return random.choice(faker_constants.bachelors)

    def _generate_education_level(self, **kwargs) -> str:
        return random.choice(faker_constants.education_level)

    def make_person(self, **kwargs) -> dict[str, Any]:
        person = {"uuid": str(uuid.uuid4()), "locale": self.locale}
        person.update(self._generate_name_and_sex(**kwargs))
        person.update(self._generate_address_fields(**kwargs))
        person.update({"age": self._generate_age(**kwargs)})
        person.update({"birth_date": convert_age_to_birth_date(person["age"]).isoformat()})
        person.update({"country": self.try_fake_else_none("country")})
        person.update({"marital_status": self._generate_marital_status(**kwargs)})
        person.update({"education_level": self._generate_education_level(**kwargs)})
        person.update({"unit": ""})
        person.update({"occupation": self.try_fake_else_none(faker_constants.attr_map["occupation"])})
        person.update({"phone_number": (self.try_fake_else_none("phone_number") if person["age"] >= 18 else None)})
        if person["education_level"] in faker_constants.college_level:
            person.update({"bachelors_field": self._generate_bachelors_field(**kwargs)})
        else:
            person.update({"bachelors_field": "no_degree"})
        return person

    def generate(self, n: int, **kwargs) -> list[dict[str, Any]]:
        return [self.make_person(**kwargs) for _ in range(n)]


class PeopleGenFromDataset(PeopleGen):
    def __init__(self, engine: ManagedDatasetGenerator, locale: str, domain: str | None = None) -> None:
        super().__init__(engine, locale)
        self._default_fields, self._persona_fields = get_person_field_groups(locale, domain)

    def _get_ages(self, age_range: tuple[int, int], selected: list[str] | None) -> list[int]:
        ages = range(age_range[0], age_range[1] + 1)
        if not selected:
            return list(ages)
        selected_ages = set(selected)
        return [age for age in ages if str(age) in selected_ages]

    def _generate_from_dataset(self, n: int, **kwargs) -> pd.DataFrame:
        kw = deepcopy(kwargs)
        with_synthetic_personas = kw.pop("with_synthetic_personas", False)
        kw["age"] = self._get_ages(kw.pop("age_range", DEFAULT_AGE_RANGE), kw.get("age"))
        if not kw["age"]:
            # The reader treats empty evidence as an omitted filter.
            return lazy.pd.DataFrame()

        fields = self._default_fields + self._persona_fields if with_synthetic_personas else self._default_fields
        # Injected generators may implement the original (size, evidence) sampling interface.
        if type(self._engine) is ManagedDatasetGenerator:
            df = self._engine.generate_samples(size=n, evidence=kw, columns=fields)
        else:
            df = self._engine.generate_samples(size=n, evidence=kw)
        df = df.dropna(axis=1, how="all")

        # We need this for derived fields.
        df["locale"] = self.locale

        return df[[field for field in fields if field in df.columns]]

    def generate(self, n: int, **kwargs) -> list[dict[str, Any]]:
        default_fields = frozenset(self._default_fields)
        persona_fields = frozenset(self._persona_fields)
        return [
            generate_and_insert_derived_fields(p, default_fields=default_fields, persona_fields=persona_fields)
            for p in dataframe_to_records(self._generate_from_dataset(n, **kwargs))
        ]


def _load_person_generator(loader: PersonGeneratorLoader | None, params: PersonSamplerParams) -> PeopleGenFromDataset:
    if loader is None:
        raise ManagedDatasetGeneratorError("A person generator loader is required for managed person sampling.")
    kwargs = {"locale": params.locale}
    if params.domain is not None:
        kwargs["domain"] = params.domain
    try:
        if params.domain is None:
            engine = cast(LocalePersonGeneratorLoader, loader)(locale=params.locale)
        else:
            engine = cast(DomainPersonGeneratorLoader, loader)(locale=params.locale, domain=params.domain)
    except Exception as exc:
        if params.domain is not None and isinstance(exc, TypeError):
            try:
                signature(loader).bind(**kwargs)
            except TypeError:
                raise ManagedDatasetGeneratorError(
                    f"Dataset {params.locale}/{params.domain} requires a domain-aware loader accepting locale= and domain=."
                ) from exc
            except ValueError:
                pass  # Some native callables do not expose a signature.
        raise ManagedDatasetGeneratorError(f"Failed to load person dataset with {kwargs}: {exc}") from exc
    return PeopleGenFromDataset(engine, params.locale, params.domain)


def create_people_gen_resource(
    schema: DataSchema,
    person_generator_loader: PersonGeneratorLoader | None = None,
) -> dict[str, PeopleGen]:
    """Creates resource of unique people generators needed to generate the dataset.

    The resource is a dictionary of person generators, where the keys are the following:
        - The dataset identifier (e.g. ja_JP or ja_JP_finance) for managed datasets
        - The identifier with _with_personas appended for opt-in narrative fields
        - {locale}_faker for faker-based person generators

    Args:
        schema: Schema of the dataset that we will generate.
        person_generator_loader: Function that loads a managed dataset generator.

    Returns:
        Dictionary of unique people generators needed to generate the dataset.
    """
    people_gen_resource = {}

    # ------------------------------------------------------------
    # Preload dataset-based person generators
    # ------------------------------------------------------------

    for column in schema.get_columns_by_sampler_type("person"):
        for params in [column.params, *list(column.conditional_params.values())]:
            if params.people_gen_key not in people_gen_resource:
                people_gen_resource[params.people_gen_key] = _load_person_generator(person_generator_loader, params)

    # ------------------------------------------------------------
    # Preload faker-based person generators
    # ------------------------------------------------------------

    for column in schema.get_columns_by_sampler_type("person_from_faker"):
        for params in [column.params, *list(column.conditional_params.values())]:
            if params.people_gen_key not in people_gen_resource:
                people_gen_resource[params.people_gen_key] = PeopleGenFaker(
                    engine=lazy.faker.Faker(params.locale), locale=params.locale
                )

    return people_gen_resource
