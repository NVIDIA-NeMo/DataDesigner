# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from data_designer.cli.repositories.persona_repository import PersonaLocale, PersonaRepository
from data_designer.config.persona_datasets import get_persona_dataset, list_persona_datasets


@pytest.fixture
def repository() -> PersonaRepository:
    """Create a repository instance for testing."""
    return PersonaRepository()


def test_init(repository: PersonaRepository) -> None:
    """Test repository initialization creates registry."""
    assert repository._registry is not None
    assert repository._registry.dataset_prefix == "nemotron-personas-dataset-"


def test_list_all(repository: PersonaRepository) -> None:
    """Test listing all available locales."""
    locales = repository.list_all()

    assert isinstance(locales, list)
    # Verify each locale has required fields
    for locale in locales:
        assert isinstance(locale, PersonaLocale)
        assert locale.code
        assert locale.size
        assert locale.dataset_name


def test_get_by_code_valid_locale(repository: PersonaRepository) -> None:
    """Test getting a locale by valid code."""
    locale = repository.get_by_code("en_US")

    assert locale is not None
    assert locale.code == "en_US"
    assert locale.size == get_persona_dataset("en_US").size
    assert locale.dataset_name == "nemotron-personas-dataset-en_us"


def test_get_by_code_all_locales(repository: PersonaRepository) -> None:
    """Test getting each locale by code."""
    general = [dataset for dataset in list_persona_datasets() if dataset.domain is None]
    assert {locale.code for locale in repository.list_all()} == {dataset.locale for dataset in general}
    for dataset in general:
        locale = repository.get_by_code(dataset.locale)
        assert locale is not None
        assert locale.code == dataset.locale
        assert locale.size == dataset.size
        assert locale.dataset_name == dataset.resource_name

    finance = repository.get_by_code("ja_JP", "finance")
    assert finance is not None
    assert finance.dataset_name == "nemotron-personas-finance-dataset-ja_jp"
    assert finance in repository.list_all("finance")
    assert finance not in repository.list_all()


def test_get_by_code_invalid_locale(repository: PersonaRepository) -> None:
    """Test getting a locale by invalid code returns None."""
    locale = repository.get_by_code("invalid_locale")
    assert locale is None


def test_get_by_code_case_sensitive(repository: PersonaRepository) -> None:
    """Test that locale code lookup is case sensitive."""
    locale = repository.get_by_code("en_us")  # lowercase
    assert locale is None

    locale = repository.get_by_code("EN_US")  # uppercase
    assert locale is None


def test_get_dataset_name_lowercase_conversion(repository: PersonaRepository) -> None:
    """Test that dataset names use lowercase locale codes."""
    # Verify that mixed-case locale codes result in lowercase dataset names
    locale = repository.get_by_code("hi_Deva_IN")
    assert locale is not None
    assert locale.dataset_name == "nemotron-personas-dataset-hi_deva_in"
    assert locale.dataset_name.islower() or "_" in locale.dataset_name


def test_persona_locale_model() -> None:
    """Test PersonaLocale Pydantic model."""
    locale = PersonaLocale(
        code="en_US",
        size="1.24 GB",
        dataset_name="nemotron-personas-dataset-en_us",
    )

    assert locale.code == "en_US"
    assert locale.size == "1.24 GB"
    assert locale.dataset_name == "nemotron-personas-dataset-en_us"


def test_persona_locale_model_validation() -> None:
    """Test PersonaLocale model validates required fields."""
    with pytest.raises(Exception):  # Pydantic validation error
        PersonaLocale(code="en_US")  # Missing required fields


def test_repository_immutability(repository: PersonaRepository) -> None:
    """Test that modifying returned list doesn't affect repository."""
    locales = repository.list_all()
    original_count = len(locales)

    # Try to modify the returned list
    locales.append(
        PersonaLocale(
            code="test",
            size="1 GB",
            dataset_name="test-dataset",
        )
    )

    # Verify repository data is unchanged
    fresh_locales = repository.list_all()
    assert len(fresh_locales) == original_count


def test_dataset_name_consistency(repository: PersonaRepository) -> None:
    """Test that all dataset names follow consistent pattern."""
    locales = repository.list_all()
    prefix = "nemotron-personas-dataset-"

    for locale in locales:
        # All dataset names should start with the prefix
        assert locale.dataset_name.startswith(prefix)
        # All dataset names should end with lowercase locale code
        expected_suffix = locale.code.lower()
        assert locale.dataset_name.endswith(expected_suffix)
