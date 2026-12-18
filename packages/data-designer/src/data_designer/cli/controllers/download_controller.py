# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
from pathlib import Path

from data_designer.cli.repositories.persona_repository import PersonaRepository
from data_designer.cli.services.download_service import DownloadService, NgcConfigError
from data_designer.cli.ui import (
    confirm_action,
    console,
    print_error,
    print_header,
    print_info,
    print_success,
    print_text,
    select_multiple_with_arrows,
)
from data_designer.cli.utils import check_ngc_cli_available, get_ngc_version

NGC_URL = "https://catalog.ngc.nvidia.com/"
NGC_CLI_INSTALL_URL = "https://org.ngc.nvidia.com/setup/installers/cli"


class DownloadController:
    """Controller for asset download workflows."""

    def __init__(self, config_dir: Path) -> None:
        self.config_dir = config_dir
        self.persona_repository = PersonaRepository()
        self.service = DownloadService(config_dir, self.persona_repository)

    def list_personas(self, domain: str | None = None) -> bool:
        """List available persona datasets and their sizes."""
        print_header("Available Nemotron-Persona Datasets")
        console.print()

        available_locales = self.persona_repository.list_all(domain)

        if not available_locales:
            print_error(f"No persona datasets are published for domain {domain!r}")
            return False
        print_text(f"📦 Available locales for {domain}:" if domain else "📦 Available locales:")
        console.print()

        for locale in available_locales:
            already_downloaded = self.service.is_locale_downloaded(locale.code, domain)
            status = " (downloaded)" if already_downloaded else ""
            print_text(f"  • {locale.code}: {locale.size}{status}")

        console.print()
        print_info(f"Total: {len(available_locales)} datasets available")
        if domain is None:
            for name in sorted({entry.domain for entry in self.persona_repository.list_pairs() if entry.domain}):
                print_info(f"Try: data-designer download personas --list --domain {name}")

        return True

    def run_personas(
        self, locales: list[str] | None, all_locales: bool, dry_run: bool = False, domain: str | None = None
    ) -> bool:
        """Main entry point for persona dataset downloads.

        Args:
            locales: List of locale codes to download (if provided via CLI flags)
            all_locales: If True, download all available locales
            dry_run: If True, only show what would be downloaded without actually downloading
        """
        header = "Download Nemotron-Persona Datasets (Dry Run)" if dry_run else "Download Nemotron-Persona Datasets"
        print_header(header)
        print_info(f"Datasets will be saved to: {self.service.get_managed_assets_directory()}")
        console.print()

        # Check NGC CLI availability (skip checking in dry run mode)
        if not dry_run and not check_ngc_cli_with_instructions():
            return False

        if not dry_run:
            try:
                self.service.ensure_ngc_config_exists()
            except NgcConfigError as e:
                print_error(str(e))
                return False

        # Determine which locales to download
        selected_locales = self._determine_locales(locales, all_locales, domain)

        if selected_locales is None:
            return False
        if not selected_locales:
            print_info("No locales selected")
            return True

        # Show what will be downloaded
        console.print()
        action = "Would download" if dry_run else "Will download"
        print_text(f"📦 {action} {len(selected_locales)} Nemotron-Persona dataset(s):")
        for locale_code in selected_locales:
            locale = self.persona_repository.get_by_code(locale_code, domain)
            already_downloaded = self.service.is_locale_downloaded(locale_code, domain)
            status = " - already exists, will update" if already_downloaded else ""
            size = locale.size if locale else "unknown"
            label = f"{locale_code} / {domain}" if domain else locale_code
            print_text(f"  • {label} ({size}){status}")

        console.print()

        # In dry run mode, exit here
        if dry_run:
            print_info("Dry run complete - no files were downloaded")
            return True

        # Confirm download
        if not confirm_action("Proceed with download?", default=True):
            print_info("Download cancelled")
            return True

        # Download each locale
        console.print()
        successful = []
        failed = []

        for locale in selected_locales:
            label = f"{locale} / {domain}" if domain else locale
            if self._download_locale(locale, domain):
                successful.append(label)
            else:
                failed.append(label)

        # Summary
        console.print()
        if successful:
            print_success(f"Successfully downloaded {len(successful)} dataset(s): {', '.join(successful)}")
            print_info(f"Saved datasets to: {self.service.get_managed_assets_directory()}")

        if failed:
            print_error(f"Failed to download {len(failed)} dataset(s): {', '.join(failed)}")

        return not failed

    def _determine_locales(
        self, locales: list[str] | None, all_locales: bool, domain: str | None = None
    ) -> list[str] | None:
        """Determine which locales to download based on user input.

        Args:
            locales: List of locales from CLI flags (may be None)
            all_locales: Whether to download all locales

        Returns:
            List of locale codes to download
        """
        available_locales = self.service.get_available_locales(domain)
        if not available_locales:
            print_error(f"No persona datasets are published for domain {domain!r}")
            return None

        # If locales specified via flags, validate and return them
        if locales:
            invalid_locales = [loc for loc in locales if loc not in available_locales]
            if invalid_locales:
                scope = f" for domain {domain!r}" if domain else ""
                print_error(f"Invalid locale(s){scope}: {', '.join(invalid_locales)}")
                print_info(f"Available locales: {', '.join(available_locales.keys())}")
                return None
            if not all_locales:
                return locales
        if all_locales:
            return list(available_locales)

        # Interactive multi-select
        return self._select_locales_interactive(available_locales, domain)

    def _select_locales_interactive(self, available_locales: dict[str, str], domain: str | None = None) -> list[str]:
        """Interactive multi-select for locales.

        Args:
            available_locales: Dictionary of {locale_code: description}

        Returns:
            List of selected locale codes
        """
        console.print()
        scope = f" for domain {domain!r}" if domain else ""
        print_text(f"Select locales you want to download{scope}:")
        console.print()

        selected = select_multiple_with_arrows(
            options=available_locales,
            prompt_text="Use ↑/↓ to navigate, Space to toggle ✓, Enter to confirm:",
            default_keys=None,
            allow_empty=False,
        )

        return selected if selected else []

    def _download_locale(self, locale: str, domain: str | None = None) -> bool:
        """Download a single locale using NGC CLI.

        Args:
            locale: Locale code to download

        Returns:
            True if download succeeded, False otherwise
        """
        # Print header before download (NGC CLI will show its own progress)
        label = f"{locale} / {domain}" if domain else locale
        print_text(f"📦 Downloading Nemotron-Persona dataset for {label}...")
        console.print()

        try:
            self.service.download_persona_dataset(locale, domain)
            console.print()
            print_success(f"✓ Downloaded Nemotron-Persona dataset for {label}")
            return True

        except subprocess.CalledProcessError as e:
            console.print()
            print_error(f"✗ Failed to download Nemotron-Persona dataset for {label}")
            print_error(f"NGC CLI error: {e}")
            return False

        except NgcConfigError as e:
            console.print()
            print_error(f"✗ Failed to download Nemotron-Persona dataset for {label}")
            print_error(str(e))
            return False

        except Exception as e:
            console.print()
            print_error(f"✗ Failed to download Nemotron-Persona dataset for {label}")
            print_error(f"Unexpected error: {e}")
            return False


def check_ngc_cli_with_instructions() -> bool:
    """Check if NGC CLI is installed and guide user if not."""
    if check_ngc_cli_available():
        version = get_ngc_version()
        if version:
            print_info(version)
        return True

    print_error("NGC CLI not found!")
    console.print()
    print_text("The NGC CLI is required to download the Nemotron-Personas datasets.")
    console.print()
    print_text("To download the Nemotron-Personas datasets, follow these steps:")
    print_text(f"    1. Create an NVIDIA NGC account: {NGC_URL}")
    print_text(f"    2. Install the NGC CLI: {NGC_CLI_INSTALL_URL}")
    print_text("    3. Run 'ngc config set' to create a default NGC CLI config file")
    print_text("    4. Run 'data-designer download personas'")
    return False
