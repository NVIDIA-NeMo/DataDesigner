# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import tarfile
from email.utils import formatdate
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from urllib.parse import urlsplit
from uuid import UUID
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).parents[3]
SPEC = importlib.util.spec_from_file_location("kitmaker_release", ROOT / "scripts" / "kitmaker_release.py")
assert SPEC and SPEC.loader
RELEASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RELEASE)
VERSION = "1.2.3"
TOKEN = "kmp_service_test_secret"
STAGING = "https://artifactory.nvidia.com/artifactory/releases/data-designer/1.2.3"


@pytest.fixture
def project_config() -> dict[str, Any]:
    return {"owner_email": "owner@nvidia.com", "projects": {name: i for i, name in enumerate(RELEASE.PROJECTS, 1)}}


@pytest.fixture
def prepared(tmp_path: Path) -> Path:
    artifacts = []
    for name in RELEASE.PROJECTS:
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            filename = f"{name.replace('-', '_')}-{VERSION}{suffix}"
            content = filename.encode()
            (tmp_path / filename).write_bytes(content)
            artifacts.append({"project": name, "filename": filename, "sha256": hashlib.sha256(content).hexdigest()})
    (tmp_path / "manifest.json").write_text(
        json.dumps({"version": VERSION, "commit": "source-sha", "artifacts": artifacts})
    )
    return tmp_path


@pytest.fixture
def curl(monkeypatch: pytest.MonkeyPatch, prepared: Path) -> dict[str, Any]:
    monkeypatch.delenv("ARTIFACTORY_TOKEN", raising=False)
    state: dict[str, Any] = {
        "posts": [],
        "responses": [],
        "requests": [],
        "staged_changed": False,
        "submission_error": False,
        "http_error": 0,
    }

    def request(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        assert command[0] == "curl", "Publication must not invoke build, git, tests or Twine"
        state["requests"].append((command, kwargs))
        if command[-1].startswith(RELEASE.API):
            assert TOKEN not in " ".join(command)
            assert f"Bearer {TOKEN}" in kwargs["input"]
            if "--request" in command:
                if status := state["http_error"]:
                    return subprocess.CompletedProcess(
                        command, 22, '{"detail":"Rejected"}', f"HTTP {status}\nKITMAKER_HTTP_STATUS:{status}\n"
                    )
                payload = json.loads(command[command.index("--data-binary") + 1])
                state["posts"].append(payload)
                if state["submission_error"]:
                    return subprocess.CompletedProcess(command, 28, "", "Request timed out")
                response = {"release_uuid": str(UUID(int=len(state["posts"])))}
            elif state["responses"]:
                response = state["responses"].pop(0)
            else:
                index = UUID(command[-1].rsplit("/", 1)[-1]).int - 1
                count = len(state["posts"][index]["payload"]) if index < len(state["posts"]) else 2
                response = {"status": "completed", "jobs": [{"status": "success"}] * count}
            return subprocess.CompletedProcess(command, 0, json.dumps(response), "")
        assert "input" not in kwargs, "Portal credentials must not be sent to artifact hosts"
        filename = urlsplit(command[-1]).path.rsplit("/", 1)[-1]
        content = b"changed" if state["staged_changed"] else (prepared / filename).read_bytes()
        return subprocess.CompletedProcess(command, 0, content, b"")

    monkeypatch.setattr(RELEASE.subprocess, "run", request)
    return state


def test_dry_run_then_publish_all_four_projects(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True)

    assert [post["project_name"] for post in curl["posts"]] == list(RELEASE.PROJECTS) * 2
    for index, payload in enumerate(curl["posts"]):
        assert len(payload["payload"]) == 2
        for artifact in payload["payload"]:
            assert artifact["upload"] is (index >= 4)
            assert artifact["pic"] == "owner@nvidia.com"
            assert artifact["job_type"] == "wheel-release-job"
            assert artifact["mirroring_strategy"] == "upload-both"
    assert len(list(prepared.glob("*-dry-run.json"))) == 4
    assert len(list(prepared.glob("*-publish.json"))) == 4
    assert all(TOKEN not in path.read_text() for path in prepared.glob("*.json"))


def test_publish_requires_completed_matching_dry_run(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    with pytest.raises(RELEASE.ReleaseError, match="--dry-run"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True)
    assert curl["posts"] == []


def test_completed_requests_are_not_resubmitted(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    for upload in (False, False, True, True):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=upload)
    assert len(curl["posts"]) == 8


@pytest.mark.parametrize("location", ["local", "remote"])
def test_modified_artifacts_are_rejected_before_submission(
    location: str, prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    if location == "local":
        next(prepared.glob("*.whl")).write_bytes(b"modified")
    else:
        curl["staged_changed"] = True
    with pytest.raises(RELEASE.ReleaseError, match="changed|SHA-256"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    assert curl["posts"] == []


@pytest.mark.parametrize("change", ["url", "owner", "project_id"])
def test_changed_release_inputs_require_another_dry_run(
    change: str, prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    staging = STAGING + "-replacement" if change == "url" else STAGING
    if change == "owner":
        project_config["owner_email"] = "new-owner@nvidia.com"
    if change == "project_id":
        project_config["projects"][RELEASE.PROJECTS[0]] = 123
    with pytest.raises(RELEASE.ReleaseError, match="--dry-run"):
        RELEASE.release(VERSION, prepared, project_config, staging, TOKEN, upload=True)
    RELEASE.release(VERSION, prepared, project_config, staging, TOKEN, upload=False)
    RELEASE.release(VERSION, prepared, project_config, staging, TOKEN, upload=True)
    assert all(post["payload"][0]["upload"] is False for post in curl["posts"][:-4])


def test_unknown_submission_is_not_blindly_retried(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    curl["submission_error"] = True
    with pytest.raises(RELEASE.ReleaseError, match="Request timed out"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    with pytest.raises(RELEASE.ReleaseError, match="Submission outcome unknown"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    assert len(curl["posts"]) == 1


@pytest.mark.parametrize("upload", [False, True])
def test_confirmed_rejection_can_retry_without_an_original_uuid(
    upload: bool, prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    if upload:
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    curl["http_error"] = 403
    with pytest.raises(RELEASE.RequestRejected):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=upload)
    curl["http_error"] = 0
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=upload)
    count = len(curl["posts"])
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=upload)
    assert len(curl["posts"]) == count
    archived = list(prepared.glob("*-rejected-*.json"))
    assert len(archived) == 1
    assert json.loads(archived[0].read_text())["http_status"] == 403


def test_unknown_retry_after_rejection_is_not_treated_as_rejected(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    curl["http_error"] = 403
    with pytest.raises(RELEASE.RequestRejected):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    curl["http_error"] = 0
    curl["submission_error"] = True
    with pytest.raises(RELEASE.ReleaseError, match="Request timed out"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    curl["submission_error"] = False
    with pytest.raises(RELEASE.ReleaseError, match="Submission outcome unknown"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    assert len(curl["posts"]) == 1


def test_local_single_artifact_retry_cannot_bypass_an_unknown_batch(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    curl["submission_error"] = True
    with pytest.raises(RELEASE.ReleaseError, match="Request timed out"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True)
    curl["submission_error"] = False
    filename = f"data_designer_config-{VERSION}.tar.gz"
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False, filename=filename)
    with pytest.raises(RELEASE.ReleaseError, match="earlier publication outcome is unknown"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True, filename=filename)
    assert sum(post["payload"][0]["upload"] for post in curl["posts"]) == 1


def test_local_full_batch_cannot_replay_a_completed_single_file_upload(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    filename = f"data_designer_config-{VERSION}.tar.gz"
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False, filename=filename)
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True, filename=filename)
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    with pytest.raises(RELEASE.ReleaseError, match="prior upload exists"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True)
    assert sum(post["payload"][0]["upload"] for post in curl["posts"]) == 1


@pytest.mark.parametrize(
    "http_status,is_post,exit_code,rejected",
    [
        (400, True, 22, True),
        (401, True, 22, True),
        (403, True, 22, True),
        (404, True, 22, True),
        (422, True, 22, True),
        (408, True, 22, False),
        (409, True, 22, False),
        (429, True, 22, False),
        (500, True, 22, False),
        (503, True, 22, False),
        (403, False, 22, False),
        (403, True, 28, False),
    ],
)
def test_only_confirmed_post_rejections_allow_another_attempt(
    http_status: int, is_post: bool, exit_code: int, rejected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = Mock(
        return_value=subprocess.CompletedProcess(
            ["curl"], exit_code, TOKEN, f"{TOKEN}\nKITMAKER_HTTP_STATUS:{http_status}\n"
        )
    )
    monkeypatch.setattr(RELEASE.subprocess, "run", request)
    with pytest.raises(RELEASE.ReleaseError) as exc:
        RELEASE.api_request("projects/1/releases" if is_post else "status/uuid", TOKEN, {} if is_post else None)
    assert isinstance(exc.value, RELEASE.RequestRejected) is rejected
    assert exc.value.http_status == (http_status if exit_code == 22 else 0)
    assert TOKEN not in str(exc.value)
    assert "--write-out" in request.call_args.args[0]


def test_ferry_renews_identity_for_submission_and_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    issuer = "https://issuer.example/oidc?api-version=2.0"
    monkeypatch.setenv("KITMAKER_FERRY", "true")
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_URL", issuer)
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "issuer-credential")
    request = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 0, '{"value":"first-identity"}', ""),
            subprocess.CompletedProcess([], 0, '{"release_uuid":"test-id"}', ""),
            subprocess.CompletedProcess([], 0, '{"value":"second-identity"}', ""),
            subprocess.CompletedProcess([], 0, '{"status":"completed"}', ""),
        ]
    )
    monkeypatch.setattr(RELEASE.subprocess, "run", request)

    assert RELEASE.api_request("projects/1/releases", TOKEN, {"payload": []}) == {"release_uuid": "test-id"}
    assert RELEASE.api_request("status/test-id", TOKEN) == {"status": "completed"}

    mint, submit, refresh, poll = request.call_args_list
    for call in (mint, refresh):
        assert call.args[0][-1] == f"{issuer}&audience=charon.nvidia.com"
        assert call.kwargs["input"] == "Authorization: Bearer issuer-credential\n"
        assert "issuer-credential" not in call.args[0]
    for call, path, identity in (
        (submit, "projects/1/releases", "first-identity"),
        (poll, "status/test-id", "second-identity"),
    ):
        assert call.args[0][-1] == f"{RELEASE.FERRY_API}/{path}"
        assert TOKEN not in " ".join(call.args[0]) and identity not in " ".join(call.args[0])
        assert f"Authorization: Bearer {TOKEN}\n" in call.kwargs["input"]
        assert f"X-Charon-GHA-Token: {identity}\n" in call.kwargs["input"]


def test_oidc_failure_leaves_no_submission_intent(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KITMAKER_FERRY", "true")
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", raising=False)
    checkpoint = Mock()

    with pytest.raises(RELEASE.ReleaseError, match="id-token: write"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False, checkpoint=checkpoint)

    checkpoint.assert_not_called()
    assert not curl["posts"]
    assert not list(prepared.glob("*-dry-run.json"))


@pytest.mark.parametrize(
    "failures, outcome, timeout, delays",
    [
        ([("oidc", 429, "60"), ("portal", 0, None), ("portal", 503, None)], "completed", 100, [60, 4, 8]),
        ([("portal", 429, formatdate(80, usegmt=True))], "completed", 100, [80]),
        ([("portal", 429, "invalid")], "completed", 100, [2]),
        ([("portal", 429, None)], "completed", 100, [2]),
        ([("portal", 429, "60")], "timed out", 5, [5]),
        ([("portal", 503, None)] * 4, "error", 100, [2, 4, 8]),
        ([("portal", 403, None)], "error", 100, []),
    ],
)
def test_release_retries_transient_ferry_polls_without_resubmitting(
    failures: list[tuple[str, int, str | None]],
    outcome: str,
    timeout: int,
    delays: list[int],
    prepared: Path,
    project_config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KITMAKER_FERRY", "true")
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_URL", "https://issuer.example/oidc")
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "issuer-credential")
    monkeypatch.setattr(RELEASE, "verify_staged_artifact", Mock())
    elapsed = 0.0

    def advance(delay: float) -> None:
        nonlocal elapsed
        elapsed += delay

    sleep = Mock(side_effect=advance)
    monkeypatch.setattr(RELEASE.time, "sleep", sleep)
    monkeypatch.setattr(RELEASE.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(RELEASE.time, "time", lambda: 0.0)
    identity = subprocess.CompletedProcess([], 0, '{"value":"ferry-identity"}', "")
    events = [identity, subprocess.CompletedProcess([], 0, f'{{"release_uuid":"{UUID(int=1)}"}}', "")]
    for source, status, retry_after in failures:
        if source == "portal":
            events.append(identity)
        stderr = f"\nKITMAKER_HTTP_STATUS:{status:03}\nKITMAKER_RETRY_AFTER:{retry_after or ''}\n"
        events.append(subprocess.CompletedProcess([], 22 if status else 7, "", stderr))
    if outcome == "completed":
        events.extend(
            [
                identity,
                subprocess.CompletedProcess([], 0, '{"status":"completed","jobs":[{"status":"success"}]}', ""),
            ]
        )
    request = Mock(side_effect=events)
    monkeypatch.setattr(RELEASE.subprocess, "run", request)
    checkpoint = Mock()
    arguments = dict(
        upload=False,
        filename=f"{RELEASE.PROJECTS[0].replace('-', '_')}-{VERSION}.tar.gz",
        checkpoint=checkpoint,
        timeout=timeout,
    )
    if outcome == "completed":
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, **arguments)
    elif outcome == "timed out":
        with pytest.raises(RELEASE.ReleaseError, match="Polling timed out"):
            RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, **arguments)
    else:
        with pytest.raises(RELEASE.PortalHTTPError):
            RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, **arguments)

    assert [call.args[0] for call in sleep.call_args_list] == delays
    assert sum("--data-binary" in call.args[0] for call in request.call_args_list) == 1
    assert request.call_count == len(events)
    assert checkpoint.call_count == 2


@pytest.mark.parametrize("token", ["", "invalid\ntoken", 'invalid"token', "invalid\\token"])
def test_invalid_credentials_do_not_create_unknown_submissions(
    token: str, prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    with pytest.raises(RELEASE.ReleaseError, match="KITMAKER_API_TOKEN"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, token, upload=False)
    assert not curl["requests"]
    assert not list(prepared.glob("*-dry-run.json"))


@pytest.mark.parametrize(
    "response",
    [
        {"status": "in_progress", "jobs": [{"status": "success"}]},
        {"status": "failed", "jobs": [{"status": "failed"}, {"status": "in_progress"}]},
        {"status": "completed", "jobs": []},
        {"status": "completed", "jobs": None},
        {"status": "unknown", "jobs": [{"status": "success"}]},
        {"status": "completed", "jobs": [None]},
    ],
)
def test_terminal_status_requires_all_jobs_to_have_stopped(response: dict[str, Any]) -> None:
    assert not RELEASE.is_terminal(response)


def test_polling_timeout_resumes_the_existing_uuid(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Mock(side_effect=[0, 0, 2, 2])
    monkeypatch.setattr(RELEASE.time, "monotonic", clock)
    monkeypatch.setattr(RELEASE.time, "sleep", Mock())
    curl["responses"] = [{"status": "new_intermediate_state", "jobs": []}]
    with pytest.raises(RELEASE.ReleaseError, match="Polling timed out"):
        RELEASE.release(
            VERSION, prepared, project_config, STAGING, TOKEN, upload=False, project=RELEASE.PROJECTS[0], timeout=1
        )
    receipt = json.loads((prepared / f"{RELEASE.PROJECTS[0]}-dry-run.json").read_text())
    assert receipt["status"] == "new_intermediate_state"
    monkeypatch.setattr(RELEASE.time, "monotonic", lambda: 0)
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False, project=RELEASE.PROJECTS[0])
    assert len(curl["posts"]) == 1


@pytest.mark.parametrize("jobs", [[], [{"status": "success"}], [{"status": "success"}, {"status": "in_progress"}]])
def test_batch_completion_requires_every_expected_job(
    jobs: list[dict[str, str]],
    prepared: Path,
    project_config: dict[str, Any],
    curl: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RELEASE.time, "monotonic", Mock(side_effect=[0, 0, 2, 2]))
    monkeypatch.setattr(RELEASE.time, "sleep", Mock())
    curl["responses"] = [{"status": "completed", "jobs": jobs}]
    with pytest.raises(RELEASE.ReleaseError, match="Polling timed out"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False, timeout=1)
    receipt = json.loads((prepared / f"{RELEASE.PROJECTS[0]}-dry-run.json").read_text())
    assert receipt["status"] != "completed"
    with pytest.raises(RELEASE.ReleaseError, match="--dry-run"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True)


def test_partial_publication_stops_and_allows_only_selected_missing_artifact(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    curl["responses"] = [{"status": "completed", "jobs": [{"status": "success"}, {"status": "failed"}]}]
    with pytest.raises(RELEASE.ReleaseError, match="Retry only genuinely missing"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True)
    assert len(curl["posts"]) == 5
    with pytest.raises(RELEASE.ReleaseError, match="Prior release failed"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True)
    filename = f"data_designer_config-{VERSION}.tar.gz"
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False, filename=filename)
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=True, filename=filename)
    assert len(curl["posts"][-1]["payload"]) == 1
    assert curl["posts"][-1]["payload"][0]["url"].endswith(filename)


@pytest.mark.parametrize("invalid", ["missing_id", "service_account_pic", "missing_sdist", "wrong_version"])
def test_invalid_configuration_fails_before_any_submission(
    invalid: str, prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    manifest = json.loads((prepared / "manifest.json").read_text())
    if invalid == "missing_id":
        project_config["projects"][RELEASE.PROJECTS[-1]] = 0
    elif invalid == "service_account_pic":
        project_config["owner_email"] = "kmp_service_invalid"
    elif invalid == "missing_sdist":
        manifest["artifacts"].pop()
    else:
        manifest["version"] = "1.2.2"
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RELEASE.ReleaseError):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    assert curl["posts"] == []


@pytest.mark.parametrize("base", [STAGING, "https://github.com/NVIDIA-NeMo/DataDesigner/releases/download/v1.2.3"])
def test_supported_staging_urls(base: str) -> None:
    assert RELEASE.staged_url(base, "example.whl") == base + "/example.whl"


@pytest.mark.parametrize(
    "base",
    [
        "http://host/artifactory/repo",
        "https://host/ui/repos",
        "https://host/files",
        "https://github.com/org/repo/blob/main",
        "https://token@host/artifactory/repo",
        STAGING + "?token=secret",
    ],
)
def test_unsupported_staging_urls(base: str) -> None:
    with pytest.raises(RELEASE.ReleaseError, match="HTTPS Artifactory"):
        RELEASE.staged_url(base, "example.whl")


def test_api_error_does_not_expose_service_token(monkeypatch: pytest.MonkeyPatch) -> None:
    request = Mock(return_value=subprocess.CompletedProcess(["curl"], 22, TOKEN, TOKEN))
    monkeypatch.setattr(RELEASE.subprocess, "run", request)
    with pytest.raises(RELEASE.ReleaseError) as exc:
        RELEASE.api_request("projects/1/releases", TOKEN, {"payload": []})
    assert TOKEN not in str(exc.value)
    assert TOKEN not in " ".join(request.call_args.args[0])


@pytest.mark.parametrize(
    "source,send_token",
    [
        (STAGING, True),
        ("https://github.com/NVIDIA-NeMo/DataDesigner/releases/download/v1.2.3", False),
        ("https://github.com/artifactory/DataDesigner/releases/download/v1.2.3", False),
        ("https://github.com/NVIDIA-NeMo/artifactory/releases/download/v1.2.3", False),
        ("https://github.com/NVIDIA-NeMo/DataDesigner/releases/download/artifactory", False),
    ],
)
def test_artifactory_read_token_is_separate_and_never_sent_to_github(
    source: str, send_token: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_token = "artifactory-read-secret"
    monkeypatch.setenv("ARTIFACTORY_TOKEN", artifact_token)
    request = Mock(return_value=subprocess.CompletedProcess([], 0, b"artifact", b""))
    monkeypatch.setattr(RELEASE.subprocess, "run", request)
    url = RELEASE.staged_url(source, "file.whl")
    RELEASE.verify_staged_artifact(url, hashlib.sha256(b"artifact").hexdigest())
    assert artifact_token not in " ".join(request.call_args.args[0])
    if send_token:
        assert request.call_args.kwargs["input"] == f"Authorization: Bearer {artifact_token}\n".encode()
    else:
        assert "input" not in request.call_args.kwargs


def test_failed_dry_run_can_be_repeated_with_evidence_preserved(
    prepared: Path, project_config: dict[str, Any], curl: dict[str, Any]
) -> None:
    curl["responses"] = [{"status": "failed", "jobs": [{"status": "failed"}]}]
    with pytest.raises(RELEASE.ReleaseError, match="Release failed"):
        RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    RELEASE.release(VERSION, prepared, project_config, STAGING, TOKEN, upload=False)
    assert len(curl["posts"]) == 5
    assert list(prepared.glob(f"*-{UUID(int=1)}.json"))
    assert all(not entry["upload"] for post in curl["posts"] for entry in post["payload"])


def write_distributions(directory: Path, name: str, version: str) -> None:
    """Create small real archives for build-boundary and metadata tests."""
    prefix = f"{name.replace('-', '_')}-{version}"
    metadata = f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n".encode()
    with ZipFile(directory / f"{prefix}-py3-none-any.whl", "w") as archive:
        archive.writestr(f"{prefix}.dist-info/METADATA", metadata)
    with tarfile.open(directory / f"{prefix}.tar.gz", "w:gz") as archive:
        member = tarfile.TarInfo(f"{prefix}/PKG-INFO")
        member.size = len(metadata)
        archive.addfile(member, io.BytesIO(metadata))


def test_preparation_builds_the_tagged_revision_without_uploading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def git(command: list[str], **kwargs: Any) -> str:
        commands.append(command)
        if command[1:3] == ["branch", "--show-current"]:
            return "main"
        if command[1:3] == ["rev-parse", "HEAD"]:
            return "revision"
        return ""

    def build(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        commands.append(command)
        if command[:2] == ["uv", "build"]:
            write_distributions(Path(command[command.index("--out-dir") + 1]), Path(command[-1]).name, VERSION)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(RELEASE.subprocess, "check_output", git)
    monkeypatch.setattr(RELEASE.subprocess, "run", build)
    directory = tmp_path / "dist"
    RELEASE.prepare(VERSION, directory, allow_branch=False, root=tmp_path)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["commit"] == "revision"
    assert len(manifest["artifacts"]) == 8
    assert ["git", "tag", "v1.2.3"] in commands
    assert all("push" not in command and "upload" not in command and "curl" not in command for command in commands)
    for artifact in manifest["artifacts"]:
        path = directory / artifact["filename"]
        assert RELEASE.artifact_metadata(path) == (artifact["project"], VERSION)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"]
    with pytest.raises(RELEASE.ReleaseError, match="Already prepared"):
        RELEASE.prepare(VERSION, directory, allow_branch=False, root=tmp_path)


@pytest.mark.parametrize("problem", ["dirty", "branch", "moved_tag"])
def test_preparation_rejects_wrong_source_revision(
    problem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(command: list[str], **kwargs: Any) -> str:
        if command[1:3] == ["status", "--porcelain"]:
            return " M file.py" if problem == "dirty" else ""
        if command[1] == "branch":
            return "feature" if problem == "branch" else "main"
        if command[1:3] == ["rev-parse", "HEAD"]:
            return "revision"
        return "another-revision"

    monkeypatch.setattr(RELEASE.subprocess, "check_output", git)
    build = Mock()
    monkeypatch.setattr(RELEASE.subprocess, "run", build)
    with pytest.raises(RELEASE.ReleaseError):
        RELEASE.prepare(VERSION, tmp_path / "dist", allow_branch=False, root=tmp_path)
    build.assert_not_called()


def test_status_command_needs_neither_config_nor_artifacts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("KITMAKER_API_TOKEN", TOKEN)
    monkeypatch.setattr(
        RELEASE.subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0, '{"status":"pending"}', ""))
    )
    assert RELEASE.main(["--status", str(UUID(int=1))]) == 0
    assert '"status": "pending"' in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments", [["v1.2.3"], ["1.2.3+local"], ["1.2.3", "--timeout", "nan"], ["1.2.3", "--poll-interval", "0"]]
)
def test_cli_rejects_invalid_arguments(arguments: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    network = Mock()
    monkeypatch.setattr(RELEASE.subprocess, "run", network)
    assert RELEASE.main(arguments) == 1
    network.assert_not_called()


def test_make_commands_preserve_validation_and_do_not_print_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KITMAKER_API_TOKEN", TOKEN)
    for target, flags in (("kitmaker-prepare", []), ("kitmaker-portal", ["DRY_RUN=1"]), ("kitmaker-portal", [])):
        output = subprocess.check_output(["make", "-n", target, "VERSION=1.2.3", *flags], cwd=ROOT, text=True)
        assert "scripts/kitmaker_release.py" in output
        assert ("--prepare" in output) is (target == "kitmaker-prepare")
        assert ("--dry-run" in output) is bool(flags)
        assert TOKEN not in output
