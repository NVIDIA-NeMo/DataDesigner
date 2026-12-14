# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Published NGC resources used by the managed person sampler and download CLI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

NEMOTRON_PERSONAS_DATASET_PREFIX = "nemotron-personas-dataset-"


@dataclass(frozen=True)
class PersonaDataset:
    """Resource identity, offline download estimate and domain-specific schema."""

    locale: str
    resource_name: str
    version: str
    size_bytes: int
    domain: str | None = None
    default_fields: tuple[str, ...] = ()
    persona_fields: tuple[str, ...] = ()
    filterable_fields: tuple[str, ...] = ()
    required_fields: tuple[tuple[str, Literal["string", "integer"]], ...] = ()

    @property
    def identifier(self) -> str:
        """Logical dataset key used by readers and as the installed filename stem."""
        return self.locale if self.domain is None else f"{self.locale}_{self.domain}"

    @property
    def size(self) -> str:
        """Download estimate for the catalogued NGC version."""
        return f"{self.size_bytes / 2**30:.2f} GiB"


# Compressed bytes reported by the NGC version inventory.
_GENERAL_RELEASES = (
    ("en_GB", "0.0.1", 2_179_686_239),
    ("de_DE", "0.0.1", 2_739_691_916),
    ("en_US", "0.0.2", 1_411_206_271),
    ("en_IN", "0.0.2", 2_640_876_110),
    ("en_SG", "0.0.1", 311_355_075),
    ("es_SV", "0.0.1", 793_065_731),
    ("fr_FR", "0.0.1", 4_150_528_885),
    ("hi_Deva_IN", "0.0.2", 4_450_063_350),
    ("hi_Latn_IN", "0.0.2", 2_948_140_838),
    ("ja_JP", "0.0.2", 1_885_999_993),
    ("ko_KR", "0.0.1", 2_854_775_231),
    ("pt_BR", "0.0.1", 2_498_511_731),
    ("vi_VN", "0.0.1", 2_766_247_800),
)

# The Japanese finance card distinguishes demographic categories from generated narratives.
_FINANCE_ATTRIBUTES = (
    "has_child",
    "employment_status",
    "work_state",
    "personal_income",
    "household_kind",
    "family_type",
    "relationship",
    "household_size",
    "household_class",
    "household_financial_assets",
    "housing_type",
    "has_car",
    "consumption_propensity",
    "financial_literacy",
    "financial_assets_held",
    "securities_mix",
    "health_consciousness",
    "is_inpatient",
    "is_outpatient",
    "disease_category",
    "has_smartphone",
    "use_internet",
    "prefecture",
    "zipcode",
)
_FINANCE_NARRATIVES = (
    "financial_behavior_persona",
    "financial_concerns_persona",
    "financial_background",
    "money_attribute",
    "financial_plan",
    "household_background",
    "parent_background",
)
# Filters run on physical source columns even when the output omits them.
_FINANCE_SHARED_SOURCE_FIELDS = (
    "uuid",
    "sex",
    "age",
    "marital_status",
    "education_level",
    "occupation",
    "region",
    "area",
    "city",
    "district",
    "last_name",
    "first_name",
    "birth_date",
    "phone_number",
    "email_address",
    "national_id",
    "country",
    "finance_persona",
    "professional_persona",
    "healthcare_persona",
    "sports_persona",
    "arts_persona",
    "travel_persona",
    "culinary_persona",
    "persona",
    "detailed_persona",
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
    "cultural_background",
    "skills_and_expertise",
    "hobbies_and_interests",
    "skills_and_expertise_list",
    "hobbies_and_interests_list",
    "career_goals_and_ambitions",
)

_DATASETS: dict[tuple[str, str | None], PersonaDataset] = {
    (locale, None): PersonaDataset(
        locale=locale,
        resource_name=f"{NEMOTRON_PERSONAS_DATASET_PREFIX}{locale.lower()}",
        version=version,
        size_bytes=size,
    )
    for locale, version, size in _GENERAL_RELEASES
}
_DATASETS["ja_JP", "finance"] = PersonaDataset(
    locale="ja_JP",
    domain="finance",
    resource_name="nemotron-personas-finance-dataset-ja_jp",
    version="1.0.0",
    size_bytes=2_773_426_973,
    default_fields=_FINANCE_ATTRIBUTES,
    persona_fields=_FINANCE_NARRATIVES,
    filterable_fields=_FINANCE_SHARED_SOURCE_FIELDS + _FINANCE_ATTRIBUTES + _FINANCE_NARRATIVES,
    required_fields=(
        ("first_name", "string"),
        ("last_name", "string"),
        ("age", "integer"),
        ("personal_income", "string"),
        ("household_financial_assets", "string"),
    ),
)


def list_persona_datasets() -> tuple[PersonaDataset, ...]:
    """Return all configured managed datasets, including domain-specific resources."""
    return tuple(_DATASETS.values())


def get_persona_dataset(locale: str, domain: str | None = None) -> PersonaDataset:
    """Resolve a managed person selection to its resource and schema."""
    if dataset := _DATASETS.get((locale, domain)):
        return dataset
    if domain is None:
        locales = ", ".join(dataset.locale for dataset in _DATASETS.values() if dataset.domain is None)
        raise ValueError(
            f"Person sampling from managed datasets is only supported for the following locales: {locales}."
        )
    raise ValueError(f"No managed persona dataset for locale {locale!r} and domain {domain!r}.")
