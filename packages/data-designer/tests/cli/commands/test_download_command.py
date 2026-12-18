# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from data_designer.cli.commands.download import personas_command
from data_designer.cli.controllers.download_controller import DownloadController
from data_designer.cli.main import app
from data_designer.config.persona_datasets import get_persona_dataset
from data_designer.config.utils.constants import DATA_DESIGNER_HOME


@patch("data_designer.cli.commands.download.DownloadController")
def test_personas_command_interactive_mode(mock_download_controller: MagicMock) -> None:
    """Test personas_command with no arguments (interactive mode)."""
    mock_controller_instance = MagicMock(spec=DownloadController)
    mock_download_controller.return_value = mock_controller_instance

    personas_command(locales=None, all_locales=False, dry_run=False, list_available=False)

    mock_download_controller.assert_called_once_with(DATA_DESIGNER_HOME)
    mock_controller_instance.run_personas.assert_called_once_with(
        locales=None, all_locales=False, dry_run=False, domain=None
    )


@patch("data_designer.cli.commands.download.DownloadController")
def test_personas_command_with_specific_locales(mock_download_controller: MagicMock) -> None:
    """Test personas_command with --locale flags."""
    mock_controller_instance = MagicMock(spec=DownloadController)
    mock_download_controller.return_value = mock_controller_instance

    personas_command(locales=["en_US", "ja_JP"], all_locales=False, dry_run=False, list_available=False)

    mock_download_controller.assert_called_once_with(DATA_DESIGNER_HOME)
    mock_controller_instance.run_personas.assert_called_once_with(
        locales=["en_US", "ja_JP"], all_locales=False, dry_run=False, domain=None
    )


@patch("data_designer.cli.commands.download.DownloadController")
def test_personas_command_with_all_flag(mock_download_controller: MagicMock) -> None:
    """Test personas_command with --all flag."""
    mock_controller_instance = MagicMock(spec=DownloadController)
    mock_download_controller.return_value = mock_controller_instance

    personas_command(locales=None, all_locales=True, dry_run=False, list_available=False)

    mock_download_controller.assert_called_once_with(DATA_DESIGNER_HOME)
    mock_controller_instance.run_personas.assert_called_once_with(
        locales=None, all_locales=True, dry_run=False, domain=None
    )


@patch("data_designer.cli.commands.download.DownloadController")
def test_personas_command_with_dry_run_flag(mock_download_controller: MagicMock) -> None:
    """Test personas_command with --dry-run flag."""
    mock_controller_instance = MagicMock(spec=DownloadController)
    mock_download_controller.return_value = mock_controller_instance

    personas_command(locales=["en_US"], all_locales=False, dry_run=True, list_available=False)

    mock_download_controller.assert_called_once_with(DATA_DESIGNER_HOME)
    mock_controller_instance.run_personas.assert_called_once_with(
        locales=["en_US"], all_locales=False, dry_run=True, domain=None
    )


@patch("data_designer.cli.commands.download.DownloadController")
def test_personas_command_with_list_flag(mock_download_controller: MagicMock) -> None:
    """Test personas_command with --list flag."""
    mock_controller_instance = MagicMock(spec=DownloadController)
    mock_download_controller.return_value = mock_controller_instance

    personas_command(locales=None, all_locales=False, dry_run=False, list_available=True)

    mock_download_controller.assert_called_once_with(DATA_DESIGNER_HOME)
    mock_controller_instance.list_personas.assert_called_once()
    mock_controller_instance.run_personas.assert_not_called()


def test_domain_listing_and_dry_run() -> None:
    runner = CliRunner()
    general = runner.invoke(app, ["download", "personas", "--list"])
    assert general.exit_code == 0, general.output
    assert "--list --domain finance" in general.output
    finance = get_persona_dataset("ja_JP", "finance")
    assert finance.size != get_persona_dataset("ja_JP").size

    for flags in (["--list"], ["--all", "--dry-run"], ["--locale", "ja_JP", "--dry-run"]):
        result = runner.invoke(app, ["download", "personas", "--domain", "finance", *flags])
        assert result.exit_code == 0, result.output
        assert "finance" in result.output
        assert "ja_JP" in result.output
        assert finance.size in result.output
        assert "en_US" not in result.output

    invalid = runner.invoke(
        app, ["download", "personas", "--domain", "finance", "--locale", "ja_JP", "--locale", "en_US", "--dry-run"]
    )
    assert invalid.exit_code == 1
    assert "Invalid locale" in invalid.output
    assert "Would download" not in invalid.output

    unknown = runner.invoke(app, ["download", "personas", "--list", "--domain", "unknown"])
    assert unknown.exit_code == 1
    assert "unknown" in unknown.output


def test_domain_download_failure_has_unsuccessful_exit() -> None:
    with (
        patch("data_designer.cli.controllers.download_controller.check_ngc_cli_with_instructions", return_value=True),
        patch("data_designer.cli.services.download_service.DownloadService.ensure_ngc_config_exists"),
        patch("data_designer.cli.controllers.download_controller.confirm_action", return_value=True),
        patch(
            "data_designer.cli.services.download_service.DownloadService.download_persona_dataset",
            side_effect=FileNotFoundError("NGC resource must contain ja_JP_finance.parquet"),
        ),
    ):
        result = CliRunner().invoke(app, ["download", "personas", "--locale", "ja_JP", "--domain", "finance"])
    assert result.exit_code == 1
    assert "ja_JP_finance.parquet" in result.output
