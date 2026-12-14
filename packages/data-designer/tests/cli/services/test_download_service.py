# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_designer.cli.repositories.persona_repository import PersonaRepository
from data_designer.cli.services.download_service import DownloadService, NgcConfigError
from data_designer.cli.utils.agent_introspection import get_persona_datasets_state
from data_designer.config.persona_datasets import get_persona_dataset
from data_designer.config.utils.constants import MANAGED_ASSETS_PATH_ENV_VAR


@pytest.fixture
def persona_repository() -> PersonaRepository:
    """Create a persona repository instance for testing."""
    return PersonaRepository()


@pytest.fixture
def ngc_config_path(tmp_path: Path) -> Path:
    """Create a default NGC CLI config file for download tests."""
    config_path = tmp_path / ".ngc" / "config"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.touch()
    return config_path


@pytest.fixture
def service(tmp_path: Path, persona_repository: PersonaRepository, ngc_config_path: Path) -> DownloadService:
    """Create a service instance for testing."""
    return DownloadService(tmp_path, persona_repository, ngc_config_path=ngc_config_path)


@pytest.fixture
def service_with_datasets(
    tmp_path: Path,
    persona_repository: PersonaRepository,
    ngc_config_path: Path,
) -> DownloadService:
    """Create a service instance with existing datasets."""
    service = DownloadService(tmp_path, persona_repository, ngc_config_path=ngc_config_path)
    # Create managed assets directory with sample parquet files
    managed_assets_dir = tmp_path / "managed-assets" / "datasets"
    managed_assets_dir.mkdir(parents=True, exist_ok=True)

    # Create sample parquet files for en_US and ja_JP
    (managed_assets_dir / "en_US.parquet").touch()
    (managed_assets_dir / "ja_JP.parquet").touch()

    return service


def test_init(tmp_path: Path, persona_repository: PersonaRepository, ngc_config_path: Path) -> None:
    """Test service initialization sets up paths correctly."""
    service = DownloadService(tmp_path, persona_repository, ngc_config_path=ngc_config_path)
    assert service.config_dir == tmp_path
    assert service.managed_assets_dir == tmp_path / "managed-assets" / "datasets"
    assert service.persona_repository is persona_repository
    assert service.ngc_config_path == ngc_config_path


def test_get_available_locales(service: DownloadService) -> None:
    """Test getting available locales returns correct dictionary."""
    locales = service.get_available_locales()

    assert isinstance(locales, dict)
    assert set(locales) == {locale.code for locale in service.persona_repository.list_all()}
    assert "en_GB" in locales
    assert "de_DE" in locales
    assert "en_US" in locales
    assert "en_IN" in locales
    assert "en_SG" in locales
    assert "fr_FR" in locales
    assert "hi_Deva_IN" in locales
    assert "hi_Latn_IN" in locales
    assert "ja_JP" in locales
    assert "ko_KR" in locales
    assert "pt_BR" in locales

    # Verify values are locale codes (not descriptions)
    assert locales["en_US"] == "en_US"
    assert locales["ja_JP"] == "ja_JP"


def test_get_managed_assets_directory(service: DownloadService, tmp_path: Path) -> None:
    """Test getting managed assets directory path."""
    expected = tmp_path / "managed-assets" / "datasets"
    assert service.get_managed_assets_directory() == expected


def test_is_locale_downloaded_returns_true(service_with_datasets: DownloadService) -> None:
    """Test checking if locale is downloaded when files exist."""
    assert service_with_datasets.is_locale_downloaded("en_US") is True
    assert service_with_datasets.is_locale_downloaded("ja_JP") is True


def test_is_locale_downloaded_returns_false(service_with_datasets: DownloadService) -> None:
    """Test checking if locale is downloaded when files don't exist."""
    assert service_with_datasets.is_locale_downloaded("en_IN") is False
    assert service_with_datasets.is_locale_downloaded("hi_Deva_IN") is False


def test_is_locale_downloaded_invalid_locale(service: DownloadService) -> None:
    """Test checking if invalid locale is downloaded."""
    assert service.is_locale_downloaded("invalid_locale") is False


def test_is_locale_downloaded_no_directory(service: DownloadService) -> None:
    """Test checking if locale is downloaded when directory doesn't exist."""
    assert service.is_locale_downloaded("en_US") is False


def test_download_persona_dataset_invalid_locale(service: DownloadService) -> None:
    """Test downloading with invalid locale raises ValueError."""
    with pytest.raises(ValueError, match="Invalid locale: invalid_locale"):
        service.download_persona_dataset("invalid_locale")


@patch.object(Path, "glob", autospec=True)
@patch("data_designer.cli.services.download_service.subprocess.run")
@patch("data_designer.cli.services.download_service.tempfile.TemporaryDirectory")
def test_download_persona_dataset_success(
    mock_temp_dir: MagicMock,
    mock_subprocess: MagicMock,
    mock_glob: MagicMock,
    service: DownloadService,
) -> None:
    """Test successful persona dataset download."""
    # Setup mock temporary directory
    temp_dir_path = "/tmp/test_temp_dir"
    mock_temp_dir_instance = MagicMock()
    mock_temp_dir_instance.__enter__.return_value = temp_dir_path
    mock_temp_dir_instance.__exit__.return_value = None
    mock_temp_dir.return_value = mock_temp_dir_instance

    # Setup mock parquet files
    mock_parquet_files = [
        Path(temp_dir_path) / "nemotron-personas-dataset-en_us_v0.0.1/file_0.parquet",
        Path(temp_dir_path) / "nemotron-personas-dataset-en_us_v0.0.1/file_1.parquet",
    ]
    mock_glob.return_value = mock_parquet_files

    # Mock Path.replace to avoid actual file operations
    with patch.object(Path, "replace", autospec=True) as mock_move:
        result = service.download_persona_dataset("en_US")

    # Verify subprocess was called correctly
    expected_cmd = [
        "ngc",
        "registry",
        "resource",
        "download-version",
        "nvidia/nemotron-personas/nemotron-personas-dataset-en_us",
        "--dest",
        temp_dir_path,
    ]
    mock_subprocess.assert_called_once_with(expected_cmd, check=True)

    # Verify glob pattern
    expected_pattern = "nemotron-personas-dataset-en_us*/*.parquet"
    mock_glob.assert_called_once_with(Path(temp_dir_path), expected_pattern)

    # Verify files were moved
    assert mock_move.call_count == 2
    expected_calls = [
        call(mock_parquet_files[0], service.managed_assets_dir / "file_0.parquet"),
        call(mock_parquet_files[1], service.managed_assets_dir / "file_1.parquet"),
    ]
    mock_move.assert_has_calls(expected_calls)

    # Verify result
    assert result == service.managed_assets_dir

    # Verify managed assets directory was created
    assert service.managed_assets_dir.exists()


@patch.object(Path, "glob", autospec=True)
@patch("data_designer.cli.services.download_service.subprocess.run")
@patch("data_designer.cli.services.download_service.tempfile.TemporaryDirectory")
def test_download_persona_dataset_no_parquet_files(
    mock_temp_dir: MagicMock,
    mock_subprocess: MagicMock,
    mock_glob: MagicMock,
    service: DownloadService,
) -> None:
    """Test download fails when no parquet files are found."""
    # Setup mock temporary directory
    temp_dir_path = "/tmp/test_temp_dir"
    mock_temp_dir_instance = MagicMock()
    mock_temp_dir_instance.__enter__.return_value = temp_dir_path
    mock_temp_dir_instance.__exit__.return_value = None
    mock_temp_dir.return_value = mock_temp_dir_instance

    # Mock glob to return empty list
    mock_glob.return_value = []

    # Should raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="No parquet files found matching pattern"):
        service.download_persona_dataset("en_US")


@patch("data_designer.cli.services.download_service.subprocess.run")
@patch("data_designer.cli.services.download_service.tempfile.TemporaryDirectory")
def test_download_persona_dataset_ngc_cli_error(
    mock_temp_dir: MagicMock,
    mock_subprocess: MagicMock,
    service: DownloadService,
) -> None:
    """Test download handles NGC CLI subprocess errors."""
    # Setup mock temporary directory
    temp_dir_path = "/tmp/test_temp_dir"
    mock_temp_dir_instance = MagicMock()
    mock_temp_dir_instance.__enter__.return_value = temp_dir_path
    mock_temp_dir_instance.__exit__.return_value = None
    mock_temp_dir.return_value = mock_temp_dir_instance

    # Mock subprocess to raise CalledProcessError
    mock_subprocess.side_effect = subprocess.CalledProcessError(1, "ngc")

    # Should propagate the error
    with pytest.raises(subprocess.CalledProcessError):
        service.download_persona_dataset("en_US")


@patch("data_designer.cli.services.download_service.subprocess.run")
def test_download_persona_dataset_missing_ngc_config(
    mock_subprocess: MagicMock,
    tmp_path: Path,
    persona_repository: PersonaRepository,
) -> None:
    """Test download fails early with instructions when the NGC config is missing."""
    missing_config_path = tmp_path / ".ngc" / "config"
    service = DownloadService(tmp_path, persona_repository, ngc_config_path=missing_config_path)

    with pytest.raises(NgcConfigError, match="Run 'ngc config set'"):
        service.download_persona_dataset("en_US")

    mock_subprocess.assert_not_called()
    assert not service.managed_assets_dir.exists()


@patch.object(Path, "glob", autospec=True)
@patch("data_designer.cli.services.download_service.subprocess.run")
@patch("data_designer.cli.services.download_service.tempfile.TemporaryDirectory")
def test_download_persona_dataset_multiple_locales(
    mock_temp_dir: MagicMock,
    mock_subprocess: MagicMock,
    mock_glob: MagicMock,
    service: DownloadService,
) -> None:
    """Test downloading multiple different locales."""
    # Setup mock temporary directory
    temp_dir_path = "/tmp/test_temp_dir"
    mock_temp_dir_instance = MagicMock()
    mock_temp_dir_instance.__enter__.return_value = temp_dir_path
    mock_temp_dir_instance.__exit__.return_value = None
    mock_temp_dir.return_value = mock_temp_dir_instance

    with patch.object(Path, "replace", autospec=True):
        # Download en_US
        mock_glob.return_value = [Path(temp_dir_path) / "nemotron-personas-dataset-en_us_v0.0.1/file.parquet"]
        service.download_persona_dataset("en_US")

        # Download ja_JP
        mock_glob.return_value = [Path(temp_dir_path) / "nemotron-personas-dataset-ja_jp_v0.0.1/file.parquet"]
        service.download_persona_dataset("ja_JP")

    # Verify both locales were downloaded with correct resources
    assert mock_subprocess.call_count == 2

    # Check first call was for en_US
    first_call_args = mock_subprocess.call_args_list[0][0][0]
    assert "nvidia/nemotron-personas/nemotron-personas-dataset-en_us" in first_call_args

    # Check second call was for ja_JP
    second_call_args = mock_subprocess.call_args_list[1][0][0]
    assert "nvidia/nemotron-personas/nemotron-personas-dataset-ja_jp" in second_call_args


@patch.object(Path, "glob", autospec=True)
@patch("data_designer.cli.services.download_service.subprocess.run")
@patch("data_designer.cli.services.download_service.tempfile.TemporaryDirectory")
def test_download_persona_dataset_lowercase_handling(
    mock_temp_dir: MagicMock,
    mock_subprocess: MagicMock,
    mock_glob: MagicMock,
    service: DownloadService,
) -> None:
    """Test that glob pattern uses lowercase locale for NGC directory naming."""
    # Setup mock temporary directory
    temp_dir_path = "/tmp/test_temp_dir"
    mock_temp_dir_instance = MagicMock()
    mock_temp_dir_instance.__enter__.return_value = temp_dir_path
    mock_temp_dir_instance.__exit__.return_value = None
    mock_temp_dir.return_value = mock_temp_dir_instance

    mock_glob.return_value = [Path(temp_dir_path) / "nemotron-personas-dataset-hi_deva_in_v0.0.1/file.parquet"]

    with patch.object(Path, "replace", autospec=True):
        service.download_persona_dataset("hi_Deva_IN")

    # Verify glob was called with lowercase locale
    expected_pattern = "nemotron-personas-dataset-hi_deva_in*/*.parquet"
    mock_glob.assert_called_once_with(Path(temp_dir_path), expected_pattern)


@pytest.mark.parametrize("locale", ["en_GB", "de_DE"])
def test_download_uk_germany_persona_dataset(service: DownloadService, tmp_path: Path, locale: str) -> None:
    download_dir = tmp_path / f"nemotron-personas-dataset-{locale.lower()}_v0.0.1"
    download_dir.mkdir()
    parquet_file = download_dir / f"{locale}.parquet"
    parquet_file.write_bytes(b"persona dataset")

    with (
        patch("data_designer.cli.services.download_service.subprocess.run") as mock_run,
        patch.object(Path, "glob", return_value=[parquet_file]),
    ):
        result = service.download_persona_dataset(locale)

    assert (result / f"{locale}.parquet").read_bytes() == b"persona dataset"
    assert service.is_locale_downloaded(locale)
    assert not parquet_file.exists()
    assert mock_run.call_args.args[0][4] == f"nvidia/nemotron-personas/nemotron-personas-dataset-{locale.lower()}"


@pytest.fixture
def ngc_bundles(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, bytes]]:
    """Populate NGC's versioned download directory from in-memory fixture bundles."""
    bundles: dict[str, dict[str, bytes]] = {}

    def download(cmd: list[str], *, check: bool) -> None:
        assert check
        resource = cmd[4].split("/")[-1]
        directory = Path(cmd[-1]) / f"{resource}_v1"
        directory.mkdir()
        for filename, content in bundles[resource].items():
            (directory / filename).write_bytes(content)

    monkeypatch.setattr(subprocess, "run", download)
    return bundles


def finance_parquet(omit: str | None = None, **overrides: list[str] | list[int]) -> bytes:
    values = {
        "first_name": ["Haru"],
        "last_name": ["Sato"],
        "age": [38],
        "personal_income": ["50万円未満"],
        "household_financial_assets": ["100万円未満"],
    }
    if omit is not None:
        del values[omit]
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.table(values | overrides), buffer)
    return buffer.getvalue().to_pybytes()


@pytest.mark.parametrize("order", [(None, "finance"), ("finance", None)])
def test_install_and_refresh_pairs_independently(
    order: tuple[str | None, str | None],
    tmp_path: Path,
    ngc_config_path: Path,
    ngc_bundles: dict[str, dict[str, bytes]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets_root = tmp_path / "custom-assets[01]"
    monkeypatch.setenv(MANAGED_ASSETS_PATH_ENV_VAR, str(assets_root))
    service = DownloadService(tmp_path, PersonaRepository(), ngc_config_path)
    storage = assets_root / "datasets"
    general = get_persona_dataset("ja_JP")
    finance = get_persona_dataset("ja_JP", "finance")
    ngc_bundles[general.resource_name] = {"ja_JP.parquet": b"general", "auxiliary.parquet": b"aux"}
    ngc_bundles[finance.resource_name] = {"ja_JP_finance.parquet": finance_parquet()}

    for index, domain in enumerate(order):
        assert service.download_persona_dataset("ja_JP", domain) == storage
        state = get_persona_datasets_state(tmp_path)
        assert state["managed_assets_directory"] == str(storage)
        rows = {item["domain"]: item for item in state["items"] if item["locale"] == "ja_JP"}
        assert {key for key, row in rows.items() if row["installed"]} == set(order[: index + 1])
        assert rows[None]["size"] == general.size
        assert rows["finance"]["size"] == finance.size

    for domain in order:
        dataset = get_persona_dataset("ja_JP", domain)
        filename = f"{dataset.identifier}.parquet"
        ngc_bundles[dataset.resource_name][filename] = finance_parquet(age=[48]) if domain else b"updated general"
        service.download_persona_dataset("ja_JP", domain)
        for spec in (general, finance):
            name = f"{spec.identifier}.parquet"
            assert (storage / name).read_bytes() == ngc_bundles[spec.resource_name][name]
    assert (storage / "auxiliary.parquet").read_bytes() == b"aux"


@pytest.mark.parametrize(
    ("domain", "files", "error", "message"),
    [
        ("finance", {"ja_JP.parquet": b"old release"}, FileNotFoundError, "ja_JP_finance.parquet"),
        (None, {"ja_JP.parquet": b"general", "ja_JP_finance.parquet": b"aux"}, ValueError, "another dataset"),
    ],
)
def test_conflicting_bundle_leaves_installs_intact(
    service: DownloadService,
    ngc_bundles: dict[str, dict[str, bytes]],
    domain: str | None,
    files: dict[str, bytes],
    error: type[Exception],
    message: str,
) -> None:
    storage = service.get_managed_assets_directory()
    storage.mkdir(parents=True)
    originals = {"ja_JP.parquet": b"installed general", "ja_JP_finance.parquet": b"installed finance"}
    for name, content in originals.items():
        (storage / name).write_bytes(content)
    ngc_bundles[get_persona_dataset("ja_JP", domain).resource_name] = files
    with pytest.raises(error, match=message):
        service.download_persona_dataset("ja_JP", domain)
    assert {path.name: path.read_bytes() for path in storage.iterdir()} == originals


@pytest.mark.parametrize(
    ("payload", "expected_error"),
    [
        (finance_parquet(omit="personal_income"), "missing required columns"),
        (finance_parquet(age=["forty-two"]), "integer type"),
        (finance_parquet(personal_income=[500]), "string type"),
    ],
)
def test_invalid_finance_schema_preserves_previous_file(
    service: DownloadService, ngc_bundles: dict[str, dict[str, bytes]], payload: bytes, expected_error: str
) -> None:
    storage = service.get_managed_assets_directory()
    storage.mkdir(parents=True)
    installed = storage / "ja_JP_finance.parquet"
    installed.write_bytes(b"previous")
    ngc_bundles[get_persona_dataset("ja_JP", "finance").resource_name] = {installed.name: payload}

    with pytest.raises(ValueError, match=expected_error):
        service.download_persona_dataset("ja_JP", "finance")
    assert installed.read_bytes() == b"previous"
