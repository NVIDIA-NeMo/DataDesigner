# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import data_designer.lazy_heavy_imports as lazy
from data_designer.cli.repositories.persona_repository import PersonaRepository
from data_designer.config.persona_datasets import PersonaDataset, get_persona_dataset, list_persona_datasets
from data_designer.config.utils.constants import MANAGED_ASSETS_PATH_ENV_VAR


class NgcConfigError(RuntimeError):
    """Raised when the NGC CLI default config file is missing."""


class DownloadService:
    """Business logic for downloading assets via NGC CLI."""

    config_dir: Path
    managed_assets_dir: Path
    ngc_config_path: Path
    persona_repository: PersonaRepository

    def __init__(
        self,
        config_dir: Path,
        persona_repository: PersonaRepository,
        ngc_config_path: Path | None = None,
    ) -> None:
        self.config_dir = config_dir
        assets_root = Path(os.getenv(MANAGED_ASSETS_PATH_ENV_VAR, config_dir / "managed-assets"))
        self.managed_assets_dir = assets_root / "datasets"
        self.ngc_config_path = ngc_config_path if ngc_config_path is not None else Path.home() / ".ngc" / "config"
        self.persona_repository = persona_repository

    def get_available_locales(self, domain: str | None = None) -> dict[str, str]:
        """Get dictionary of available persona locales (locale code -> locale code)."""
        locales = self.persona_repository.list_all(domain)
        return {locale.code: locale.code for locale in locales}

    def ensure_ngc_config_exists(self) -> None:
        """Raise an actionable error when the default NGC CLI config is missing."""
        if self.ngc_config_path.is_file():
            return

        raise NgcConfigError(
            f"NGC CLI config file not found at {self.ngc_config_path}. "
            "Run 'ngc config set' to create a default config file, then rerun "
            "'data-designer download personas'."
        )

    def download_persona_dataset(self, locale: str, domain: str | None = None) -> Path:
        """Download persona dataset for a specific locale using NGC CLI and move to managed assets.

        Args:
            locale: Locale code (e.g., 'en_US', 'ja_JP')

        Returns:
            Path to the managed assets datasets directory

        Raises:
            ValueError: If locale is invalid
            NgcConfigError: If the default NGC CLI config file does not exist
            subprocess.CalledProcessError: If NGC CLI command fails
        """
        try:
            dataset = get_persona_dataset(locale, domain)
        except ValueError as exc:
            if domain is None:
                raise ValueError(f"Invalid locale: {locale}") from exc
            raise

        self.ensure_ngc_config_exists()
        self.managed_assets_dir.mkdir(parents=True, exist_ok=True)

        # Use temporary directory for download
        with tempfile.TemporaryDirectory(dir=self.managed_assets_dir) as temp_dir:
            # Run NGC CLI download command (without version to get latest)
            cmd = [
                "ngc",
                "registry",
                "resource",
                "download-version",
                f"nvidia/nemotron-personas/{dataset.resource_name}",
                "--dest",
                temp_dir,
            ]

            subprocess.run(cmd, check=True)

            download_pattern = f"{dataset.resource_name}*/*.parquet"
            parquet_files = list(Path(temp_dir).glob(download_pattern))

            filenames = {path.name for path in parquet_files}
            expected = f"{dataset.identifier}.parquet"
            if domain is not None and expected not in filenames:
                raise FileNotFoundError(f"NGC resource {dataset.resource_name} must contain {expected}")
            if not parquet_files:
                raise FileNotFoundError(f"No parquet files found matching pattern: {download_pattern}")

            reserved = {
                f"{entry.identifier}.parquet".casefold() for entry in list_persona_datasets() if entry != dataset
            }
            if conflicts := sorted(name for name in filenames if name.casefold() in reserved):
                raise ValueError(
                    f"NGC resource {dataset.resource_name} contains another dataset's file: {', '.join(conflicts)}"
                )

            if domain is not None:
                matches = [path for path in parquet_files if path.name == expected]
                if len(matches) != 1:
                    raise ValueError(f"NGC resource {dataset.resource_name} must contain exactly one {expected}")
                self._validate_person_schema(matches[0], dataset)
                parquet_files = matches

            for source in parquet_files:
                source.replace(self.managed_assets_dir / source.name)

        return self.managed_assets_dir

    def get_managed_assets_directory(self) -> Path:
        """Get the directory where managed datasets are stored."""
        return self.managed_assets_dir

    def is_locale_downloaded(self, locale: str, domain: str | None = None) -> bool:
        """Check whether the selected dataset's primary Parquet file is installed."""
        try:
            dataset = get_persona_dataset(locale, domain)
        except ValueError:
            return False
        return (self.managed_assets_dir / f"{dataset.identifier}.parquet").is_file()

    @staticmethod
    def _validate_person_schema(source: Path, dataset: PersonaDataset) -> None:
        """Verify the physical fields used to generate managed persons before replacing an install."""
        schema = lazy.pq.read_schema(source)
        missing = sorted(field for field, _ in dataset.required_fields if field not in schema.names)
        if missing:
            raise ValueError(f"{source.name} is missing required columns: {', '.join(missing)}")
        for field, expected in dataset.required_fields:
            dtype = schema.field(field).type
            if expected == "integer":
                valid = lazy.pa.types.is_integer(dtype)
            else:
                valid = lazy.pa.types.is_string(dtype) or lazy.pa.types.is_large_string(dtype)
            if not valid:
                raise ValueError(f"{source.name} column {field!r} must have {expected} type, found {dtype}")
