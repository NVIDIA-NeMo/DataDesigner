# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pydantic import BaseModel

from data_designer.config.persona_datasets import list_persona_datasets
from data_designer.config.utils.constants import NEMOTRON_PERSONAS_DATASET_PREFIX


class PersonaLocale(BaseModel):
    """Metadata for a single persona locale."""

    code: str
    size: str
    dataset_name: str
    domain: str | None = None


class PersonaLocaleRegistry(BaseModel):
    """Registry for available persona locales."""

    locales: list[PersonaLocale]
    dataset_prefix: str = NEMOTRON_PERSONAS_DATASET_PREFIX


class PersonaRepository:
    """Repository for persona locale metadata.

    This repository provides access to built-in persona locale metadata.
    Unlike ConfigRepository subclasses, this is read-only reference data
    about what's available in NGC, not user configuration.
    """

    def __init__(self) -> None:
        """Initialize repository with built-in locale metadata."""
        self._registry = self._initialize_registry()

    def _initialize_registry(self) -> PersonaLocaleRegistry:
        """Initialize registry from constants."""
        locales = [
            PersonaLocale(
                code=dataset.locale,
                size=dataset.size,
                dataset_name=dataset.resource_name,
                domain=dataset.domain,
            )
            for dataset in list_persona_datasets()
        ]
        return PersonaLocaleRegistry(locales=locales)

    def list_all(self, domain: str | None = None) -> list[PersonaLocale]:
        """List the locales available for this domain, or the general datasets by default."""
        return [entry for entry in self._registry.locales if entry.domain == domain]

    def list_pairs(self) -> list[PersonaLocale]:
        """Return the general and domain-specific datasets for agent inventory."""
        return list(self._registry.locales)

    def get_by_code(self, code: str, domain: str | None = None) -> PersonaLocale | None:
        """Look up a published locale and domain pair."""
        return next((entry for entry in self.list_all(domain) if entry.code == code), None)
