# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any
from uuid import UUID
from zipfile import ZipFile

import pytest
import yaml

ROOT = Path(__file__).parents[3]
for name in ("kitmaker_release", "github_release"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
RELEASE = sys.modules["github_release"]
VERSION = "1.2.3"
COMMIT = "a" * 40
TOKEN = "kmp_service_release_test_secret"


@pytest.fixture
def distributions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GITHUB_ACTOR", "release-maintainer")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    monkeypatch.delenv("RELEASE_SOURCE_SHA", raising=False)
    artifacts = []
    for project in RELEASE.portal.PROJECTS:
        prefix = f"{project.replace('-', '_')}-{VERSION}"
        metadata = f"Metadata-Version: 2.4\nName: {project}\nVersion: {VERSION}\n".encode()
        with ZipFile(tmp_path / f"{prefix}-py3-none-any.whl", "w") as archive:
            archive.writestr(f"{prefix}.dist-info/METADATA", metadata)
        with tarfile.open(tmp_path / f"{prefix}.tar.gz", "w:gz") as archive:
            member = tarfile.TarInfo(f"{prefix}/PKG-INFO")
            member.size = len(metadata)
            archive.addfile(member, io.BytesIO(metadata))
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            path = tmp_path / f"{prefix}{suffix}"
            artifacts.append(
                {"project": project, "filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            )
    (tmp_path / "manifest.json").write_text(json.dumps({"version": VERSION, "commit": COMMIT, "artifacts": artifacts}))
    config = {
        "owner_email": "owner@nvidia.com",
        "projects": {name: index for index, name in enumerate(RELEASE.portal.PROJECTS, 1)},
    }
    (tmp_path / "projects.json").write_text(json.dumps(config))
    monkeypatch.setenv("KITMAKER_CONFIG", str(tmp_path / "projects.json"))
    monkeypatch.setenv("KITMAKER_API_TOKEN", TOKEN)
    monkeypatch.setenv("GITHUB_REPOSITORY", "NVIDIA-NeMo/DataDesigner")
    return tmp_path


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch, distributions: Path) -> dict[str, Any]:
    monkeypatch.delenv("KITMAKER_STATE_SECRET", raising=False)
    state: dict[str, Any] = {
        "info": {},
        "assets": {},
        "commands": [],
        "posts": [],
        "lost_response": False,
        "lost_uuid": False,
        "index_missing": False,
        "index_bad_hash": False,
        "install_failed": False,
        "fail_next_validation": False,
        "failed_uuids": set(),
        "environment": {"protection_rules": []},
        "role": "maintain",
        "on_main": True,
        "existing_tag": True,
        "changed_workflows": False,
        "hide_draft": False,
        "read_only": False,
        "http_error": 0,
        "active_uuids": set(),
        "active_job_uuids": set(),
        "expose_upload_mode": False,
    }

    def execute(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        state["commands"].append(command)
        result: Any = b""
        if command[0] == "gh":
            if command[1] == "api":
                if (
                    "--method" in command
                    and "POST" in command
                    and command[command.index("POST") + 1].endswith("/releases")
                ):
                    state["info"] = {
                        "id": 1,
                        "tag_name": "v" + VERSION,
                        "draft": True,
                        "immutable": False,
                        "body": RELEASE.PENDING + "\n\nRelease notes",
                    }
                    result = state["info"]
                elif "/collaborators/" in command[-1]:
                    result = {"role_name": state["role"]}
                elif "/releases?" in command[-1]:
                    visible = state["info"] and not (state["read_only"] and state["info"].get("draft"))
                    result = [[state["info"]]] if visible else [[]]
                elif "/environments/" in command[-1]:
                    result = state["environment"]
                elif "/assets?" in command[-1]:
                    result = [[{"name": name} for name in state["assets"]]]
                elif state["info"] and not ((state["hide_draft"] or state["read_only"]) and state["info"]["draft"]):
                    result = state["info"]
                else:
                    return subprocess.CompletedProcess(command, 1, b"", b"HTTP 404: Not Found")
            elif command[2] == "create":
                state["info"] = {
                    "id": 1,
                    "draft": True,
                    "immutable": False,
                    "body": RELEASE.PENDING + "\n\nRelease notes",
                }
            elif command[2] == "upload":
                path = Path(command[4])
                if (
                    state["lost_uuid"]
                    and path.name.startswith("kitmaker-")
                    and not path.name.endswith("-submitting.json")
                ):
                    return subprocess.CompletedProcess(command, 1, b"", b"Connection lost")
                assert path.name not in state["assets"], "Release files and records must never be overwritten"
                state["assets"][path.name] = path.read_bytes()
            elif command[2] == "download":
                result = state["assets"][command[command.index("--pattern") + 1]]
            elif command[2] == "edit":
                if "--target" in command:
                    state["info"]["target_commitish"] = command[command.index("--target") + 1]
                if "--draft=false" in command:
                    state["info"]["draft"] = False
                if "--notes-file" in command:
                    state["info"]["body"] = Path(command[command.index("--notes-file") + 1]).read_text()
        elif command[0] == "curl":
            assert TOKEN not in " ".join(command)
            if command[-1].startswith(RELEASE.portal.API):
                if "--request" in command:
                    payload = json.loads(command[command.index("--data-binary") + 1])
                    assert any(name.endswith("-submitting.json") for name in state["assets"])
                    if status := state["http_error"]:
                        return subprocess.CompletedProcess(
                            command, 22, '{"detail":"Rejected"}', f"HTTP {status}\nKITMAKER_HTTP_STATUS:{status}\n"
                        )
                    state["posts"].append(payload)
                    if state["lost_response"]:
                        return subprocess.CompletedProcess(command, 28, "", "Request timed out")
                    result = {"release_uuid": str(UUID(int=len(state["posts"])))}
                elif command[-1].endswith("/projects"):
                    result = {"projects": []}
                elif command[-1].endswith("/releases"):
                    project_id = int(command[-1].split("/")[-2])
                    result = [
                        {"uuid": str(UUID(int=index)), "project_id": project_id, "payload": payload}
                        for index, payload in enumerate(state["posts"], 1)
                        if RELEASE.portal.PROJECTS.index(payload["project_name"]) + 1 == project_id
                    ]
                else:
                    index = UUID(command[-1].rsplit("/", 1)[-1]).int - 1
                    payload = state["posts"][index]
                    result = {
                        "status": "completed",
                        "project_id": RELEASE.portal.PROJECTS.index(payload["project_name"]) + 1,
                        "jobs": [{"status": "success", "wheel_url": item["url"]} for item in payload["payload"]],
                    }
                    if index + 1 in state["failed_uuids"]:
                        result["status"] = "failed"
                        result["jobs"][-1]["status"] = "failed"
                    elif state["fail_next_validation"]:
                        state["fail_next_validation"] = False
                        state["failed_uuids"].add(index + 1)
                        result["status"] = "failed"
                        result["jobs"][-1]["status"] = "failed"
                    if index + 1 in state["active_uuids"]:
                        result["status"] = "in_progress"
                    if index + 1 in state["active_job_uuids"]:
                        result["jobs"][0]["status"] = "failed"
                        result["jobs"][-1]["status"] = "in_progress"
                    if state["expose_upload_mode"]:
                        result["upload"] = payload["payload"][0]["upload"]
                return subprocess.CompletedProcess(command, 0, json.dumps(result), "")
            assert "input" not in kwargs, "Portal credentials must never reach the artifact host"
            result = state["assets"][command[-1].rsplit("/", 1)[-1]]
        elif command[0] == "uv":
            if command[1] == "build":
                source = Path(command[command.index("--wheel") + 1])
                destination = Path(command[command.index("--out-dir") + 1]) / source.name.replace(
                    ".tar.gz", "-py3-none-any.whl"
                )
                destination.write_bytes((distributions / destination.name).read_bytes())
                return subprocess.CompletedProcess(command, 0, b"", b"")
            state["install"] = (command, kwargs)
            if state["install_failed"]:
                raise subprocess.CalledProcessError(1, command)
        elif command[0] == "git":
            return subprocess.CompletedProcess(command, 0 if state["on_main"] else 1)
        else:
            raise AssertionError(command)
        if not isinstance(result, bytes):
            result = json.dumps(result).encode()
        return subprocess.CompletedProcess(command, 0, result, b"")

    def output(command: list[str], **kwargs: Any) -> Any:
        if command[0] == "git":
            state["commands"].append(command)
            if command[1:3] == ["tag", "--list"]:
                return "v" + VERSION if state["existing_tag"] else ""
            if command[1] == "merge-base":
                return "b" * 40
            if command[-1].endswith(("release.yml", "kitmaker.yml")):
                return (
                    "main-workflow"
                    if command[-1].startswith("b" * 40 + ":") or not state["changed_workflows"]
                    else "different-workflow"
                )
            return COMMIT if command[1] == "rev-parse" else ""
        assert command[0] == "curl"
        url = command[-1]
        manifest = json.loads((distributions / "manifest.json").read_text())
        if url.startswith(("https://pypi.org/", "https://test.pypi.org/")):
            project = url.split("/")[4]
            files = [
                {
                    "filename": item["filename"],
                    "digests": {"sha256": item["sha256"]},
                    "url": f"https://test-files.pythonhosted.org/packages/{item['filename']}",
                }
                for item in manifest["artifacts"]
                if item["project"] == project
            ]
            if state["index_missing"]:
                files.pop()
            if state["index_bad_hash"] and url.startswith("https://test.pypi.org/"):
                files[0]["digests"]["sha256"] = "0" * 64
            return json.dumps({"urls": files}).encode()
        project = url.split("/")[3]
        return "\n".join(
            f'<a href="{item["filename"]}#sha256={"0" * 64 if state["index_bad_hash"] else item["sha256"]}">file</a>'
            for item in manifest["artifacts"]
            if item["project"] == project
        ).encode()

    monkeypatch.setattr(RELEASE.subprocess, "run", execute)
    monkeypatch.setattr(RELEASE.subprocess, "check_output", output)
    return state


def invoke(operation: str, directory: Path, *extra: str) -> int:
    """Exercise the same command-line entry point as Actions."""
    return RELEASE.main([operation, VERSION, "--output-dir", str(directory), *extra])


def publish_draft(directory: Path, remote: dict[str, Any]) -> None:
    """Model the maintainer clicking Publish after reviewing the prepared draft."""
    assert invoke("stage", directory) == 0
    remote["info"]["draft"] = False


def test_stage_leaves_all_artifacts_in_draft_until_human_publication(
    distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("stage", distributions) == 0
    assert len(remote["assets"]) == 9
    assert remote["info"]["draft"]
    assert remote["posts"] == []
    publication = [command for command in remote["commands"] if command[1:3] == ["release", "edit"]][-1]
    assert "--draft=false" not in publication and "--latest=false" in publication
    assert "--target" in publication and COMMIT in publication


def test_stage_retry_never_replaces_prepared_files(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("stage", distributions) == 0
    path = next(distributions.glob("*.whl"))
    original = path.read_bytes()
    path.write_bytes(b"different rebuild")
    assert invoke("stage", distributions) == 1
    assert remote["assets"][path.name] == original
    assert len(remote["assets"]) == 9


def test_existing_ui_draft_is_adopted_with_human_notes(distributions: Path, remote: dict[str, Any]) -> None:
    remote["info"] = {"id": 7, "tag_name": "v" + VERSION, "draft": True, "body": "Human release notes"}
    remote["hide_draft"] = True
    assert invoke("stage", distributions) == 0
    assert remote["info"]["body"].startswith("Human release notes")
    assert remote["info"]["draft"]
    assert not any("POST" in command for command in remote["commands"])


def test_ui_publication_builds_assets_then_runs_automatic_validation_and_publication(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote["info"] = {"id": 7, "tag_name": "v" + VERSION, "draft": False, "body": "Reviewed notes"}
    monkeypatch.setenv("GITHUB_EVENT_NAME", "release")
    monkeypatch.setenv("GITHUB_SHA", COMMIT)
    assert invoke("resolve", distributions, "--mode", "publish") == 0
    assert invoke("reuse", distributions) == 0
    assert "reused=false" in (distributions / "outputs").read_text()
    assert invoke("stage", distributions, "--mode", "publish") == 0
    assert not remote["info"]["draft"]
    assert invoke("validate", distributions) == 0
    assert invoke("publish", distributions) == 0
    assert [item["payload"][0]["upload"] for item in remote["posts"]] == [False] * 4 + [True] * 4


def test_prepared_bytes_are_restored_without_rebuilding(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("stage", distributions) == 0
    original = next(distributions.glob("*.whl"))
    checksum = hashlib.sha256(original.read_bytes()).hexdigest()
    original.unlink()
    assert invoke("reuse", distributions) == 0
    assert hashlib.sha256(original.read_bytes()).hexdigest() == checksum
    assert "reused=true" in (distributions / "outputs").read_text()
    assert not any(command[:2] == ["uv", "build"] for command in remote["commands"])


def test_draft_restoration_runs_with_write_access_before_read_only_builds(
    distributions: Path, remote: dict[str, Any]
) -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    jobs = workflow["jobs"]
    assert jobs["resolve"]["permissions"]["contents"] == "write"
    assert jobs["build"]["permissions"]["contents"] == "read"
    assert all(
        step.get("with", {}).get("ref") == "main"
        for step in jobs["resolve"]["steps"]
        if "actions/checkout@" in step.get("uses", "")
    )
    assert any(step.get("id") == "reuse" for step in jobs["resolve"]["steps"])
    assert not any(
        "reuse" in step.get("run", "") or "GH_TOKEN" in step.get("env", {}) for step in jobs["build"]["steps"]
    )
    assert any(step.get("with", {}).get("name") == "prepared-distributions" for step in jobs["build"]["steps"])
    assert "needs.resolve.outputs.prepared_manifest_sha256" in jobs["build"]["outputs"]["manifest_sha256"]
    assert invoke("stage", distributions) == 0
    remote["hide_draft"] = True
    assert invoke("reuse", distributions) == 0
    outputs = (distributions / "outputs").read_text()
    expected = hashlib.sha256((distributions / RELEASE.MANIFEST).read_bytes()).hexdigest()
    assert "reused=true" in outputs and f"manifest_sha256={expected}" in outputs


def test_partial_staging_cannot_be_rebuilt_silently(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("stage", distributions) == 0
    del remote["assets"][RELEASE.MANIFEST]
    assert invoke("reuse", distributions) == 1


@pytest.mark.parametrize(
    "version,on_main,success", [(VERSION, True, True), (VERSION, False, False), ("1.2.3rc1", False, True)]
)
def test_source_rules_allow_feature_branch_candidates_only(
    version: str, on_main: bool, success: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    remote["on_main"] = on_main
    result = RELEASE.main(["resolve", version, "--mode", "prepare"])
    assert result == (0 if success else 1)


def test_feature_candidate_requires_main_release_workflows(distributions: Path, remote: dict[str, Any]) -> None:
    remote["on_main"] = False
    remote["changed_workflows"] = True
    assert RELEASE.main(["resolve", "1.2.3rc1"]) == 1


@pytest.mark.parametrize("role,success", [("maintain", True), ("admin", True), ("write", False), ("read", False)])
def test_maintainer_role_controls_release_preparation(
    role: str, success: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    remote["role"] = role
    assert invoke("resolve", distributions) == (0 if success else 1)
    assert not remote["posts"]


def test_new_draft_tag_needs_no_git_ref_creation(distributions: Path, remote: dict[str, Any]) -> None:
    remote["existing_tag"] = False
    remote["info"] = {"id": 7, "tag_name": "v" + VERSION, "draft": True, "target_commitish": "feature/rc"}
    remote["hide_draft"] = True
    assert invoke("resolve", distributions) == 0
    assert any("origin/feature/rc^{commit}" in command for command in remote["commands"])
    assert not any("POST" in command for command in remote["commands"])
    assert remote["info"]["target_commitish"] == COMMIT


def test_prepared_draft_cannot_be_retargeted_to_another_commit(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("stage", distributions) == 0
    name = RELEASE.MANIFEST
    metadata = json.loads(remote["assets"][name])
    metadata["commit"] = "c" * 40
    remote["assets"][name] = json.dumps(metadata).encode()
    remote["commands"].clear()
    assert invoke("resolve", distributions) == 1
    assert not any(command[1:3] == ["release", "edit"] for command in remote["commands"])


@pytest.mark.parametrize("problem", ["draft", "missing_tag", "changed_tag", "off_main_dispatch"])
def test_publishing_requires_the_human_gate_and_unchanged_tag(
    problem: str, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote["info"] = {"id": 7, "tag_name": "v" + VERSION, "draft": problem == "draft"}
    if problem == "missing_tag":
        remote["existing_tag"] = False
    elif problem == "changed_tag":
        monkeypatch.setenv("GITHUB_EVENT_NAME", "release")
        monkeypatch.setenv("GITHUB_SHA", "b" * 40)
    elif problem == "off_main_dispatch":
        monkeypatch.setenv("GITHUB_REF", "refs/heads/feature/rc")
    assert invoke("resolve", distributions, "--mode", "publish") == 1
    assert not remote["posts"]


def test_source_branch_checks_with_real_git_history(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-b", "main")
    git("config", "user.name", "Release test")
    git("config", "user.email", "release@example.test")
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    for name in ("release.yml", "kitmaker.yml"):
        (workflows / name).write_text("name: trusted\n")
    git("add", ".")
    git("commit", "-m", "base", "--no-gpg-sign")
    main = git("rev-parse", "HEAD")
    git("update-ref", "refs/remotes/origin/main", main)
    RELEASE.check_source(VERSION, main, tmp_path)
    git("checkout", "-b", "feature/rc")
    (tmp_path / "change.txt").write_text("candidate")
    git("add", ".")
    git("commit", "-m", "candidate", "--no-gpg-sign")
    candidate = git("rev-parse", "HEAD")
    RELEASE.check_source("1.2.3rc1", candidate, tmp_path)
    with pytest.raises(RELEASE.portal.ReleaseError, match="Stable releases"):
        RELEASE.check_source(VERSION, candidate, tmp_path)
    # A later main workflow update must not strand an already-prepared RC/retry.
    git("checkout", "main")
    (workflows / "release.yml").write_text("name: newer trusted automation\n")
    git("add", ".")
    git("commit", "-m", "advance main workflows", "--no-gpg-sign")
    git("update-ref", "refs/remotes/origin/main", git("rev-parse", "HEAD"))
    RELEASE.check_source("1.2.3rc1", candidate, tmp_path)
    RELEASE.check_source(VERSION, main, tmp_path)
    git("checkout", "feature/rc")
    (workflows / "release.yml").write_text("name: modified\n")
    git("add", ".")
    git("commit", "-m", "change workflow", "--no-gpg-sign")
    with pytest.raises(RELEASE.portal.ReleaseError, match="main's release workflows"):
        RELEASE.check_source("1.2.3rc1", git("rev-parse", "HEAD"), tmp_path)


@pytest.mark.parametrize("problem", ["wrong_commit", "path_traversal", "changed_bytes"])
def test_invalid_artifacts_are_not_published(problem: str, distributions: Path, remote: dict[str, Any]) -> None:
    path = distributions / "manifest.json"
    manifest = json.loads(path.read_text())
    if problem == "wrong_commit":
        manifest["commit"] = "b" * 40
    elif problem == "path_traversal":
        manifest["artifacts"][0]["filename"] = "../escape.whl"
    elif problem == "changed_bytes":
        next(distributions.glob("*.whl")).write_bytes(b"changed")
    path.write_text(json.dumps(manifest))
    assert invoke("stage", distributions) == 1
    assert not remote["assets"]


def test_validate_publish_and_retry_from_a_new_runner(
    distributions: Path, remote: dict[str, Any], tmp_path: Path
) -> None:
    publish_draft(distributions, remote)
    assert invoke("publish", distributions) == 0
    assert len(remote["posts"]) == 8
    fresh = tmp_path / "new-runner"
    assert invoke("publish", fresh) == 0
    assert len(remote["posts"]) == 8
    assert all(TOKEN.encode() not in data and b"owner@nvidia.com" not in data for data in remote["assets"].values())
    for name, data in remote["assets"].items():
        assert str(UUID(int=1)) not in name and str(UUID(int=1)).encode() not in data


def test_public_manifest_must_match_the_tested_build(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    assert invoke("publish", distributions, "--manifest-sha256", "0" * 64) == 1
    assert remote["posts"] == []


def test_recovery_uuid_cannot_be_read_with_a_different_secret(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    assert invoke("validate", distributions) == 0
    monkeypatch.setenv("KITMAKER_STATE_SECRET", "different-wrapping-secret")
    assert invoke("publish", distributions) == 1
    assert len(remote["posts"]) == 4


@pytest.mark.parametrize("lost", ["lost_response", "lost_uuid"])
def test_interrupted_submission_blocks_blind_retries_and_can_record_original_uuid(
    lost: str, distributions: Path, remote: dict[str, Any], tmp_path: Path
) -> None:
    publish_draft(distributions, remote)
    remote[lost] = True
    assert invoke("validate", distributions) == 1
    remote[lost] = False
    fresh = tmp_path / "new-runner"
    assert invoke("validate", fresh) == 1
    assert len(remote["posts"]) == 1
    assert (
        invoke("record-uuid", fresh, "--receipt", "data-designer-config-dry-run.json", "--uuid", str(UUID(int=1))) == 0
    )
    assert invoke("validate", fresh) == 0
    assert len(remote["posts"]) == 4


def test_invalid_uuid_recovery_does_not_modify_release(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    count = len(remote["assets"])
    assert (
        invoke(
            "record-uuid", distributions, "--receipt", "data-designer-config-dry-run.json", "--uuid", str(UUID(int=1))
        )
        == 1
    )
    assert len(remote["assets"]) == count


def test_terminal_validation_failure_requires_an_explicit_new_attempt(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote["fail_next_validation"] = True
    assert invoke("validate", distributions) == 1
    assert invoke("validate", distributions) == 1
    assert len(remote["posts"]) == 1
    assert invoke("validate", distributions, "--validation-attempt", "2") == 0
    assert len(remote["posts"]) == 5


def test_new_validation_attempt_cannot_bypass_an_uncertain_submission(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote["lost_response"] = True
    assert invoke("validate", distributions) == 1
    remote["lost_response"] = False
    assert invoke("validate", distributions, "--validation-attempt", "2") == 1
    assert len(remote["posts"]) == 1


def test_single_file_retry_cannot_bypass_an_unknown_batch(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    assert invoke("validate", distributions) == 0
    remote["lost_response"] = True
    assert invoke("publish", distributions) == 1
    remote["lost_response"] = False
    assert (
        invoke("publish", distributions / "fresh-runner", "--artifact", f"data_designer_config-{VERSION}.tar.gz") == 1
    )
    assert sum(post["payload"][0]["upload"] for post in remote["posts"]) == 1


@pytest.mark.parametrize("active", ["active_uuids", "active_job_uuids"])
def test_single_file_retry_waits_for_every_job_in_earlier_batch(
    active: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote[active].add(5)
    remote["failed_uuids"].add(5)
    assert invoke("publish", distributions) == 1
    assert (
        invoke("publish", distributions / "fresh-runner", "--artifact", f"data_designer_config-{VERSION}.tar.gz") == 1
    )
    assert sum(post["payload"][0]["upload"] for post in remote["posts"]) == 1


def test_single_file_retry_is_allowed_after_terminal_partial_failure(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote["failed_uuids"].add(5)
    assert invoke("publish", distributions) == 1
    assert (
        invoke("publish", distributions / "fresh-runner", "--artifact", f"data_designer_config-{VERSION}.tar.gz") == 0
    )
    assert sum(post["payload"][0]["upload"] for post in remote["posts"]) == 2


def test_full_batch_cannot_replay_a_completed_single_file_upload(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    assert invoke("publish", distributions, "--artifact", f"data_designer_config-{VERSION}.tar.gz") == 0
    assert invoke("publish", distributions / "fresh-runner") == 1
    assert sum(post["payload"][0]["upload"] for post in remote["posts"]) == 1


@pytest.mark.parametrize("operation", ["validate", "publish"])
def test_explicit_rejection_is_retriable_from_a_fresh_runner(
    operation: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    if operation == "publish":
        assert invoke("validate", distributions) == 0
    remote["http_error"] = 403
    assert invoke(operation, distributions) == 1
    rejected = [name for name in remote["assets"] if name.endswith("-rejected.json")]
    assert len(rejected) == 1
    assert b"owner@nvidia.com" not in remote["assets"][rejected[0]]
    remote["http_error"] = 0
    fresh = distributions / "fresh-runner"
    assert invoke(operation, fresh) == 0
    posts = len(remote["posts"])
    assert invoke(operation, distributions / "another-runner") == 0
    assert len(remote["posts"]) == posts
    assert any("-retry-1-" in name and name.endswith("-accepted.json") for name in remote["assets"])


def test_rejected_then_uncertain_retry_cannot_reuse_old_rejection(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    remote["http_error"] = 403
    assert invoke("validate", distributions) == 1
    remote["http_error"] = 0
    remote["lost_response"] = True
    assert invoke("validate", distributions / "fresh-runner") == 1
    remote["lost_response"] = False
    assert invoke("validate", distributions / "third-runner") == 1
    assert invoke("validate", distributions / "fourth-runner", "--validation-attempt", "2") == 1
    assert len(remote["posts"]) == 1


def test_repeated_rejections_keep_each_attempt_and_then_resume(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    remote["http_error"] = 403
    for _ in range(3):
        assert invoke("validate", distributions) == 1
    assert sum(name.endswith("-rejected.json") for name in remote["assets"]) == 3
    remote["http_error"] = 0
    assert invoke("validate", distributions) == 0
    assert len(remote["posts"]) == 4
    assert any("-retry-3-" in name and name.endswith("-accepted.json") for name in remote["assets"])


def test_tampered_rejection_does_not_authorize_resubmission(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    remote["http_error"] = 403
    assert invoke("validate", distributions) == 1
    name = next(name for name in remote["assets"] if name.endswith("-rejected.json"))
    record = json.loads(remote["assets"][name])
    record["encrypted_rejection"] = "forged"
    remote["assets"][name] = json.dumps(record).encode()
    remote["http_error"] = 0
    assert invoke("validate", distributions) == 1
    assert not remote["posts"]


@pytest.mark.parametrize("known_uuid", [True, False])
def test_validation_uuid_cannot_be_recovered_as_publication(
    known_uuid: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("validate", distributions) == 0
    remote["lost_response"] = True
    assert invoke("publish", distributions) == 1
    remote["lost_response"] = False
    if not known_uuid:
        name = next(
            name
            for name in remote["assets"]
            if "data-designer-config-dry-run" in name and name.endswith("-accepted.json")
        )
        del remote["assets"][name]
    before = len(remote["assets"])
    assert (
        invoke(
            "record-uuid", distributions, "--receipt", "data-designer-config-publish.json", "--uuid", str(UUID(int=1))
        )
        == 1
    )
    assert len(remote["assets"]) == before


def test_correct_original_publication_uuid_is_recovered_without_replay(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("validate", distributions) == 0
    remote["lost_response"] = True
    assert invoke("publish", distributions) == 1
    remote["lost_response"] = False
    assert (
        invoke(
            "record-uuid", distributions, "--receipt", "data-designer-config-publish.json", "--uuid", str(UUID(int=5))
        )
        == 0
    )
    assert invoke("publish", distributions) == 0
    assert len(remote["posts"]) == 8


@pytest.mark.parametrize(
    "change",
    [
        "upload",
        "pic",
        "mirroring_strategy",
        "wrong_project",
        "missing_record",
        "missing_payload",
        "malformed_entries",
        "malformed_history",
        "project_name",
    ],
)
def test_recovery_checks_the_authenticated_original_request(
    change: str, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    assert invoke("validate", distributions) == 0
    remote["lost_response"] = True
    assert invoke("publish", distributions) == 1
    remote["lost_response"] = False
    original = RELEASE.portal.api_request

    def request(path: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        result = original(path, token, payload)
        if path == "projects/1/releases" and payload is None:
            result = json.loads(json.dumps(result))
            record = next(item for item in result["releases"] if item["uuid"] == str(UUID(int=5)))
            if change in {"upload", "pic", "mirroring_strategy"}:
                record["payload"]["payload"][0][change] = {
                    "upload": False,
                    "pic": "other@nvidia.com",
                    "mirroring_strategy": "claim-project",
                }[change]
            elif change == "wrong_project":
                record["project_id"] = 999
            elif change == "missing_record":
                result["releases"].remove(record)
            elif change == "missing_payload":
                record["payload"] = None
            elif change == "malformed_entries":
                record["payload"]["payload"] = [None, None]
            elif change == "malformed_history":
                result["releases"] = None
            else:
                record["payload"]["project_name"] = "another-project"
        return result

    monkeypatch.setattr(RELEASE.portal, "api_request", request)
    count = len(remote["assets"])
    assert (
        invoke(
            "record-uuid", distributions, "--receipt", "data-designer-config-publish.json", "--uuid", str(UUID(int=5))
        )
        == 1
    )
    assert len(remote["assets"]) == count


def test_recovery_accepts_reordered_payloads_with_portal_default_fields(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    assert invoke("validate", distributions) == 0
    remote["lost_response"] = True
    assert invoke("publish", distributions) == 1
    remote["lost_response"] = False
    original = RELEASE.portal.api_request

    def request(path: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        result = original(path, token, payload)
        if path == "projects/1/releases" and payload is None:
            result = json.loads(json.dumps(result))
            for record in result["releases"]:
                record["payload"]["payload"].reverse()
                for item in record["payload"]["payload"]:
                    item.update(size="small", publish_to="both_devzone_pypi")
        return result

    monkeypatch.setattr(RELEASE.portal, "api_request", request)
    assert (
        invoke(
            "record-uuid", distributions, "--receipt", "data-designer-config-publish.json", "--uuid", str(UUID(int=5))
        )
        == 0
    )


def test_changed_publish_configuration_cannot_evade_previous_submission(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("publish", distributions) == 0
    path = distributions / "projects.json"
    config = json.loads(path.read_text())
    config["owner_email"] = "new-owner@nvidia.com"
    path.write_text(json.dumps(config))
    assert invoke("publish", distributions) == 1
    assert len(remote["posts"]) == 12  # New validation is safe; production is never repeated.


@pytest.mark.parametrize("rule", ["required_reviewers", "wait_timer"])
def test_second_approval_is_rejected(rule: str, distributions: Path, remote: dict[str, Any]) -> None:
    remote["environment"]["protection_rules"] = [{"type": rule}]
    with pytest.raises(RELEASE.portal.ReleaseError, match="publishing the GitHub draft"):
        RELEASE.check_environment("kitmaker")
    assert not remote["assets"] and not remote["posts"]


def test_finish_verifies_all_files_and_isolated_install_before_promoting(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("finish", distributions) == 0
    command, options = remote["install"]
    assert "--no-config" in command and "--isolated" in command and "--no-project" in command
    assert "data-designer[slurm]==1.2.3" in command
    assert Path(options["cwd"]) != ROOT
    assert "PyPI publication is pending" not in remote["info"]["body"]
    assert remote["info"]["body"] == "Release notes"
    assert "--prerelease=false" in remote["commands"][-1]


@pytest.mark.parametrize("failure", ["index_missing", "install_failed"])
def test_finish_cannot_promote_an_incomplete_release(failure: str, distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    remote[failure] = True
    assert invoke("finish", distributions, "--timeout", "0.000001") == 1
    assert "PyPI publication is pending" in remote["info"]["body"]
    assert not any("--prerelease=false" in command for command in remote["commands"])


def test_automated_promotion_checks_indexes_without_executing_package_code(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("promote", distributions) == 0
    assert "install" not in remote
    assert RELEASE.PENDING not in remote["info"]["body"]
    assert not any(command[0] == "uv" for command in remote["commands"])


def test_promotion_preserves_notes_edited_during_verification(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    release = RELEASE.GitHubRelease(VERSION, distributions)
    remote["info"]["body"] = "Updated by a maintainer\n\n" + RELEASE.PENDING
    RELEASE.finish(release, VERSION)
    assert remote["info"]["body"].strip() == "Updated by a maintainer"


def test_staging_preserves_notes_edited_while_assets_are_uploaded(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote["info"] = {"id": 1, "tag_name": "v" + VERSION, "draft": True, "body": "Original notes"}
    original = RELEASE.subprocess.run

    def execute(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        result = original(command, **kwargs)
        if command[:3] == ["gh", "release", "upload"]:
            remote["info"]["body"] = "Updated while uploading"
        return result

    monkeypatch.setattr(RELEASE.subprocess, "run", execute)
    assert invoke("stage", distributions) == 0
    assert remote["info"]["body"].startswith("Updated while uploading")


@pytest.mark.parametrize("failure", ["index_missing", "index_bad_hash"])
def test_promotion_requires_matching_files_after_read_only_installation(
    failure: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote[failure] = True
    assert invoke("promote", distributions) == 1
    assert RELEASE.PENDING in remote["info"]["body"]
    assert "install" not in remote


def test_portal_preflight_requires_no_public_release(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("check-access", distributions) == 0
    assert not remote["info"] and not remote["assets"] and not remote["posts"]


def test_exact_sdists_build_and_local_wheels_install_before_publication(
    distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("check-artifacts", distributions) == 0
    builds = [command for command in remote["commands"] if command[:2] == ["uv", "build"]]
    assert len(builds) == 4
    assert all(".tar.gz" in command[command.index("--wheel") + 1] for command in builds)
    command, options = remote["install"]
    assert command.count("--with") == 4
    assert any("data-designer[slurm] @ file:" in argument for argument in command)
    assert "KITMAKER_API_TOKEN" not in options["env"]
    assert not remote["assets"] and not remote["posts"]


def test_immutable_release_is_rejected_before_portal_submission(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    remote["info"]["immutable"] = True
    assert invoke("publish", distributions) == 1
    assert remote["posts"] == []


def test_release_workflow_protects_publication_and_orders_follow_up_jobs() -> None:
    workflows = ROOT / ".github" / "workflows"
    workflow = yaml.load((workflows / "release.yml").read_text(), Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    assert workflow["on"]["release"]["types"] == ["published"]
    assert "push" not in workflow["on"], "Publishing a release with a new tag must not schedule two release runs"
    assert workflow["concurrency"]["cancel-in-progress"] == "false"
    assert "build" in jobs["github-assets"]["needs"]
    assert all("environment" not in jobs[name] for name in ("resolve", "build", "github-assets", "complete"))
    assert "validate" in jobs["publish"]["needs"]
    assert "publish" in jobs["verify"]["needs"]
    assert "verify" in jobs["complete"]["needs"]
    assert "test-pypi" in jobs["test-pypi-verify"]["needs"]
    for name in ("build", "verify", "test-pypi-verify"):
        assert jobs[name]["permissions"] == {"contents": "read"}
    assert any(" promote " in step.get("run", "") for step in jobs["complete"]["steps"])
    assert not any(" finish " in step.get("run", "") for step in jobs["complete"]["steps"])
    assert not any(
        "actions/checkout@" in step.get("uses", "") or "uv run" in step.get("run", "")
        for step in jobs["test-pypi"]["steps"]
    )
    reusable = yaml.load((workflows / "kitmaker.yml").read_text(), Loader=yaml.BaseLoader)
    assert reusable["jobs"]["kitmaker"]["environment"] == "kitmaker"
    assert jobs["publish"]["uses"].endswith("kitmaker.yml@main")
    assert jobs["validate"]["if"] == "needs.resolve.outputs.mode != 'prepare'"
    assert reusable["jobs"]["kitmaker"]["permissions"]["id-token"] == "write"
    assert any("hashicorp/vault-action@" in step.get("uses", "") for step in reusable["jobs"]["kitmaker"]["steps"])
    test_pypi = jobs["test-pypi"]
    assert "inputs.test_pypi" in test_pypi["if"] and "'prepare'" in test_pypi["if"]
    assert test_pypi["environment"] == "test-pypi"
    assert test_pypi["permissions"]["id-token"] == "write"
    publisher = next(step for step in test_pypi["steps"] if "pypa/gh-action" in step.get("uses", ""))
    assert publisher["with"]["repository-url"] == "https://test.pypi.org/legacy/"
    assert "password" not in publisher["with"]
    for name in ("build-fern-docs.yml", "pack-tutorials.yml", "health-checks.yml"):
        follow_up = yaml.load((workflows / name).read_text(), Loader=yaml.BaseLoader)
        assert "release" not in follow_up["on"], f"{name} must wait for verified Kitmaker completion"
        assert "release_tag" in follow_up["on"]["workflow_dispatch"]["inputs"]


def test_release_make_command_defaults_to_draft_preparation() -> None:
    for flags in ([], ["SOURCE_REF=feature/new-api"]):
        result = subprocess.check_output(["make", "-n", "release", f"VERSION={VERSION}", *flags], cwd=ROOT, text=True)
        assert "-f mode=prepare" in result
        assert '-f tag="v1.2.3"' in result
        if flags:
            assert '-f source_ref="feature/new-api"' in result


def test_existing_publish_command_only_prepares_a_draft() -> None:
    result = subprocess.check_output(["make", "-n", "publish", f"VERSION={VERSION}"], cwd=ROOT, text=True)
    assert "-f mode=prepare" in result
    assert "gh workflow run release.yml" in result
    assert "twine upload" not in result and "scripts/publish.sh" not in result


@pytest.mark.parametrize("target", ["release", "publish"])
def test_testpypi_is_an_explicit_draft_preparation_option(target: str) -> None:
    result = subprocess.check_output(["make", "-n", target, f"VERSION={VERSION}", "TEST_PYPI=1"], cwd=ROOT, text=True)
    assert "-f mode=prepare" in result and '-f test_pypi="true"' in result


def test_testpypi_verifies_exact_wheels_and_uses_pypi_for_dependencies(
    distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("check-artifacts", distributions) == 0
    assert invoke("verify-testpypi", distributions) == 0
    command, _ = remote["install"]
    assert command.count("--with") == 4
    requirements = [command[index + 1] for index, item in enumerate(command) if item == "--with"]
    assert all(" @ https://test-files.pythonhosted.org/" in item and "#sha256=" in item for item in requirements)
    assert any(item.startswith("data-designer[slurm] @ ") for item in requirements)
    assert command[command.index("--default-index") + 1] == "https://pypi.org/simple"
    assert "--extra-index-url" not in command
    assert not remote["posts"] and not remote["assets"]


@pytest.mark.parametrize("failure", ["index_missing", "index_bad_hash", "install_failed"])
def test_testpypi_failures_are_reported_without_production_publication(
    failure: str, distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("check-artifacts", distributions) == 0
    remote[failure] = True
    assert invoke("verify-testpypi", distributions, "--timeout", "0.000001") == 1
    assert not remote["posts"]


@pytest.mark.parametrize("flags,mode", [([], "publish"), (["DRY_RUN=1"], "validate")])
def test_retry_command_is_separate_from_draft_preparation(flags: list[str], mode: str) -> None:
    result = subprocess.check_output(["make", "-n", "release-retry", f"VERSION={VERSION}", *flags], cwd=ROOT, text=True)
    assert f'-f mode="{mode}"' in result
