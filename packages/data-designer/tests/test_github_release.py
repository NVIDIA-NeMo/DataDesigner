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
from datetime import UTC, datetime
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
STATE_KEY = "test-release-build-seal-key"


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
    monkeypatch.setenv("KITMAKER_STATE_SECRET", STATE_KEY)
    monkeypatch.delenv("KITMAKER_LEGACY_STATE_SECRET", raising=False)
    state: dict[str, Any] = {
        "info": {},
        "assets": {},
        "commands": [],
        "posts": [],
        "post_times": [],
        "upload_notes": [],
        "other_releases": [],
        "latest": None,
        "missing_files": set(),
        "absent_status": {},
        "absent_body": {},
        "project_overrides": {},
        "project_ids": {name: index for index, name in enumerate(RELEASE.portal.PROJECTS, 1)},
        "project_owner": "owner@nvidia.com",
        "project_list": None,
        "projects_http_error": 0,
        "inaccessible_projects": set(),
        "lost_response": False,
        "lost_uuid": False,
        "index_missing": False,
        "index_bad_hash": False,
        "install_failed": False,
        "fail_next_validation": False,
        "failed_uuids": set(),
        "environment": {
            "protection_rules": [],
            "deployment_branch_policy": {"protected_branches": False, "custom_branch_policies": True},
        },
        "branch_policies": [{"name": "main", "type": "branch"}],
        "role": "maintain",
        "roles": {},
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
                        "prerelease": "prerelease=true" in command,
                        "body": next(item.removeprefix("body=") for item in command if item.startswith("body="))
                        + "\n\nRelease notes",
                    }
                    result = state["info"]
                elif "/collaborators/" in command[-1]:
                    result = {"role_name": state["roles"].get(command[-1].split("/")[-2], state["role"])}
                elif "/releases?" in command[-1]:
                    visible = state["info"] and not (state["read_only"] and state["info"].get("draft"))
                    result = [[state["info"], *state["other_releases"]]] if visible else [state["other_releases"]]
                elif "/deployment-branch-policies" in command[-1]:
                    result = [{"branch_policies": state["branch_policies"]}]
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
                state["upload_notes"].append(state["info"].get("body"))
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
                if "--latest=true" in command:
                    state["latest"] = command[3]
                elif "--latest=false" in command and state["latest"] == command[3]:
                    state["latest"] = None
                if "--prerelease=true" in command:
                    state["info"]["prerelease"] = True
                elif "--prerelease=false" in command:
                    state["info"]["prerelease"] = False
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
                    state["post_times"].append(datetime.now(UTC).isoformat())
                    if state["lost_response"]:
                        return subprocess.CompletedProcess(command, 28, "", "Request timed out")
                    result = {"release_uuid": str(UUID(int=len(state["posts"])))}
                elif command[-1].endswith("/projects"):
                    if status := state["projects_http_error"]:
                        return subprocess.CompletedProcess(
                            command,
                            22,
                            json.dumps({"detail": TOKEN}),
                            f"HTTP {status}\nKITMAKER_HTTP_STATUS:{status}\n",
                        )
                    result = (
                        state["project_list"]
                        if state["project_list"] is not None
                        else [
                            {"id": index, "name": name, "owner_email": state["project_owner"]}
                            for name, index in state["project_ids"].items()
                            if index not in state["inaccessible_projects"]
                        ]
                    )
                elif command[-1].endswith("/releases"):
                    project_id = int(command[-1].split("/")[-2])
                    result = [
                        {
                            "uuid": str(UUID(int=index)),
                            "project_id": project_id,
                            "payload": payload,
                            "created_at": state["post_times"][index - 1],
                        }
                        for index, payload in enumerate(state["posts"], 1)
                        if state["project_ids"][payload["project_name"]] == project_id
                    ]
                elif "/projects/" in command[-1]:
                    project_id = int(command[-1].rsplit("/", 1)[-1])
                    result = {
                        "id": project_id,
                        "name": next(name for name, value in state["project_ids"].items() if value == project_id),
                        "owner_email": state["project_owner"],
                        **state["project_overrides"].get(project_id, {}),
                    }
                else:
                    index = UUID(command[-1].rsplit("/", 1)[-1]).int - 1
                    payload = state["posts"][index]
                    result = {
                        "status": "completed",
                        "project_id": state["project_ids"][payload["project_name"]],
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
            if command[-1].startswith(("https://pypi.org/", "https://pypi.nvidia.com/")):
                status = state["absent_status"].get(command[-1].split("/")[2], 200)
                body = state["absent_body"].get(command[-1].split("/")[2])
                if body is None:
                    body = output(command) if status == 200 else b""
                return subprocess.CompletedProcess(command, 0, body + f"\n{status}".encode(), b"")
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
            if command[-1].endswith(("release.yml", "kitmaker.yml", "release-request.yml")):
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
                if item["project"] == project and item["filename"] not in state["missing_files"]
            ]
            if state["index_missing"]:
                files.pop()
            if state["index_bad_hash"] and url.startswith("https://test.pypi.org/"):
                files[0]["digests"]["sha256"] = "0" * 64
            return json.dumps({"info": {"name": project, "version": VERSION}, "urls": files}).encode()
        project = url.split("/")[3]
        listing = "\n".join(
            f'<a href="{item["filename"]}#sha256={"0" * 64 if state["index_bad_hash"] else item["sha256"]}">{item["filename"]}</a>'
            for item in manifest["artifacts"]
            if item["project"] == project and item["filename"] not in state["missing_files"]
        )
        return f"<!DOCTYPE html><html><body>{listing}</body></html>".encode()

    monkeypatch.setattr(RELEASE.subprocess, "run", execute)
    monkeypatch.setattr(RELEASE.subprocess, "check_output", output)
    return state


def invoke(operation: str, directory: Path, *extra: str) -> int:
    """Exercise the same command-line entry point as Actions."""
    return RELEASE.main([operation, VERSION, "--output-dir", str(directory), *extra])


def seal_build(directory: Path) -> None:
    """Model the protected seal job using the current Actions build digest."""
    digest = hashlib.sha256((directory / RELEASE.MANIFEST).read_bytes()).hexdigest()
    assert invoke("seal-artifacts", directory, "--create-seal", "--manifest-sha256", digest) == 0


def publish_draft(directory: Path, remote: dict[str, Any]) -> None:
    """Model the maintainer clicking Publish after reviewing the prepared draft."""
    assert invoke("stage", directory) == 0
    seal_build(directory)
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
    remote["info"] = {
        "id": 7,
        "tag_name": "v" + VERSION,
        "draft": False,
        "body": "Reviewed notes\n" + RELEASE.KITMAKER_MANAGED,
    }
    monkeypatch.setenv("GITHUB_EVENT_NAME", "release")
    monkeypatch.setenv("GITHUB_SHA", COMMIT)
    assert invoke("resolve", distributions, "--mode", "publish") == 0
    assert invoke("reuse", distributions) == 0
    assert "reused=false" in (distributions / "outputs").read_text()
    assert invoke("stage", distributions, "--mode", "publish") == 0
    assert not remote["info"]["draft"]
    seal_build(distributions)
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
    for name in ("release.yml", "kitmaker.yml", "release-request.yml"):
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


@pytest.mark.parametrize("rotated_token", [False, True])
def test_published_release_recovers_token_encrypted_evidence_after_configuring_a_state_key(
    rotated_token: bool, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Model a release from before draft preparation had a dedicated state key.
    monkeypatch.delenv("KITMAKER_STATE_SECRET")
    assert invoke("stage", distributions) == 0
    remote["info"]["draft"] = False
    digest = hashlib.sha256(remote["assets"][RELEASE.MANIFEST]).hexdigest()
    assert (
        invoke("seal-artifacts", distributions, "--mode", "publish", "--create-seal", "--manifest-sha256", digest) == 0
    )
    assert invoke("validate", distributions) == 0
    remote["lost_response"] = True
    assert invoke("publish", distributions) == 1
    assert len(remote["posts"]) == 5

    remote["lost_response"] = False
    monkeypatch.setenv("KITMAKER_STATE_SECRET", STATE_KEY)
    runner = distributions / "recovery-runner"
    if rotated_token:
        monkeypatch.setenv("KITMAKER_API_TOKEN", "test-rotated-portal-token")
        assert invoke("preflight", runner, "--mode", "publish", "--manifest-sha256", digest) == 1
        monkeypatch.setenv("KITMAKER_LEGACY_STATE_SECRET", TOKEN)
    assert invoke("preflight", runner, "--mode", "publish", "--manifest-sha256", digest) == 0
    assert invoke("record-uuid", runner, "--receipt", "data-designer-config-publish.json") == 0
    assert len(remote["posts"]) == 5
    assert invoke("publish", runner) == 0
    assert len(remote["posts"]) == 8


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
    remote["missing_files"].add(f"data_designer_config-{VERSION}.tar.gz")
    remote["failed_uuids"].add(5)
    assert invoke("publish", distributions) == 1
    assert (
        invoke("publish", distributions / "fresh-runner", "--artifact", f"data_designer_config-{VERSION}.tar.gz") == 0
    )
    assert sum(post["payload"][0]["upload"] for post in remote["posts"]) == 2


def test_full_batch_cannot_replay_a_completed_single_file_upload(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    remote["missing_files"].add(f"data_designer_config-{VERSION}.tar.gz")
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
    remote["info"]["body"] = f"{RELEASE.PENDING}\n\nRelease notes\n\n{RELEASE.KITMAKER_MANAGED}"
    assert invoke("finish", distributions) == 0
    command, options = remote["install"]
    assert "--no-config" in command and "--isolated" in command and "--no-project" in command
    assert "data-designer[slurm]==1.2.3" in command
    assert Path(options["cwd"]) != ROOT
    assert "PyPI publication is pending" not in remote["info"]["body"]
    assert remote["info"]["body"] == f"Release notes\n\n{RELEASE.KITMAKER_MANAGED}\n\n{RELEASE.VERIFIED}"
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
    assert remote["info"]["body"].strip() == "Updated by a maintainer\n\n" + RELEASE.VERIFIED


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
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KITMAKER_LEGACY_STATE_SECRET", "legacy-recovery-only")
    assert invoke("check-artifacts", distributions) == 0
    builds = [command for command in remote["commands"] if command[:2] == ["uv", "build"]]
    assert len(builds) == 4
    assert all(".tar.gz" in command[command.index("--wheel") + 1] for command in builds)
    command, options = remote["install"]
    assert command.count("--with") == 4
    assert any("data-designer[slurm] @ file:" in argument for argument in command)
    assert {"KITMAKER_API_TOKEN", "KITMAKER_STATE_SECRET", "KITMAKER_LEGACY_STATE_SECRET"}.isdisjoint(options["env"])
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
    request = yaml.load((workflows / "release-request.yml").read_text(), Loader=yaml.BaseLoader)
    assert request["on"]["release"]["types"] == ["published"]
    assert workflow["on"]["workflow_run"] == {"workflows": ["Request Kitmaker publication"], "types": ["completed"]}
    assert "release" not in workflow["on"]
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
    assert "== 'validate'" in jobs["validate"]["if"] and "== 'publish'" in jobs["validate"]["if"]
    assert "id-token" not in reusable["jobs"]["kitmaker"]["permissions"]
    assert "github.ref == 'refs/heads/main'" in reusable["jobs"]["authorize"]["if"]
    assert not any("vault" in step.get("uses", "") for step in reusable["jobs"]["kitmaker"]["steps"])
    token_steps = [
        step for step in reusable["jobs"]["kitmaker"]["steps"] if "KITMAKER_API_TOKEN" in step.get("env", {})
    ]
    assert token_steps and all(
        step["env"]["KITMAKER_API_TOKEN"] == "${{ secrets.KITMAKER_API_TOKEN }}" for step in token_steps
    )
    test_pypi = jobs["test-pypi"]
    assert "inputs.test_pypi" in test_pypi["if"] and "'prepare'" in test_pypi["if"]
    assert test_pypi["environment"] == "test-pypi"
    assert test_pypi["permissions"]["id-token"] == "write"
    publisher = next(step for step in test_pypi["steps"] if "pypa/gh-action" in step.get("uses", ""))
    assert publisher["with"]["repository-url"] == "https://test.pypi.org/legacy/"
    assert "password" not in publisher["with"]
    for name in ("build-fern-docs.yml", "pack-tutorials.yml", "health-checks.yml"):
        follow_up = yaml.load((workflows / name).read_text(), Loader=yaml.BaseLoader)
        assert follow_up["on"]["release"]["types"] == ["published"], (
            "The existing release path must retain its automation"
        )
        first_job = next(iter(follow_up["jobs"].values()))
        assert RELEASE.KITMAKER_MANAGED in first_job["if"]
        assert "release_tag" in follow_up["on"]["workflow_dispatch"]["inputs"]


def test_draft_preparation_and_testpypi_use_only_hosted_runners() -> None:
    workflows = ROOT / ".github/workflows"
    jobs = yaml.load((workflows / "release.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]
    reusable = yaml.load((workflows / "kitmaker.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]
    for name in ("resolve", "build", "github-assets", "test-pypi", "test-pypi-verify"):
        assert jobs[name]["runs-on"] == "ubuntu-latest"
        assert "KITMAKER_STATE_SECRET" not in str(jobs[name])
        assert "secrets.KITMAKER_API_TOKEN" not in str(jobs[name])
    for name in ("preflight", "build-seal"):
        assert jobs[name]["uses"].endswith("kitmaker.yml@main")
        assert jobs[name]["with"]["mode"] == "${{ needs.resolve.outputs.mode }}"

    authorize = reusable["authorize"]
    prepare = reusable["prepare"]
    portal = reusable["kitmaker"]
    assert authorize["runs-on"] == prepare["runs-on"] == "ubuntu-latest"
    assert prepare["needs"] == portal["needs"] == "authorize"
    assert "inputs.mode == 'prepare'" in prepare["if"]
    assert "inputs.mode != 'prepare'" in portal["if"]
    assert "KITMAKER_RUNNER" in portal["runs-on"]
    assert prepare["environment"] == "kitmaker"
    assert "secrets." not in str(authorize)
    assert "secrets.KITMAKER_STATE_SECRET" in str(prepare)
    for job in (prepare, portal):
        assert job["env"]["SOURCE_REF"] == "${{ needs.authorize.outputs.commit }}"
        steps = job["steps"]
        approval = next(i for i, step in enumerate(steps) if step.get("id") == "approved")
        assert all("secrets." not in str(step) for step in steps[: approval + 1])
        assert any("secrets." in str(step) for step in steps[approval + 1 :])
        assert any(
            step.get("env", {}).get("RELEASE_SOURCE_SHA") == "${{ steps.approved.outputs.commit }}" for step in steps
        )
    for name in ("KITMAKER_API_TOKEN", "KITMAKER_LEGACY_STATE_SECRET", "KITMAKER_CONFIG", "discover-projects"):
        assert name not in str(prepare)
    assert "build-seal" in jobs["test-pypi"]["needs"]


@pytest.mark.parametrize(
    "mode,operation,expected_command",
    [
        ("prepare", "preflight", "resolve"),
        ("prepare", "seal-artifacts", "authorize-seal"),
        ("prepare", "publish", None),
        ("prepare", "record-uuid", None),
        ("publish", "preflight", "resolve"),
        ("publish", "seal-artifacts", "resolve"),
        ("", "publish", "resolve"),
        ("", "validate", "resolve"),
        ("", "record-uuid", "resolve"),
        ("validate", "publish", None),
        ("unexpected", "preflight", None),
    ],
)
def test_reusable_workflow_authorizes_the_release_before_scheduling_a_runner(
    mode: str, operation: str, expected_command: str | None, tmp_path: Path
) -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/kitmaker.yml").read_text())
    step = next(step for step in workflow["jobs"]["authorize"]["steps"] if step.get("id") == "approved")
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    uv.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", "-e", "-c", step["run"]],
        env={
            "PATH": str(tmp_path),
            "VERSION": VERSION,
            "RELEASE_TAG": f"v{VERSION}",
            "RELEASE_MODE": mode,
            "OPERATION": operation,
            "SOURCE_REF": COMMIT,
        },
        capture_output=True,
        text=True,
    )
    if expected_command is None:
        assert result.returncode != 0
        assert "scripts/github_release.py" not in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        args = result.stdout.splitlines()
        assert args[:5] == ["run", "--script", "scripts/github_release.py", expected_command, VERSION]
        assert args[args.index("--source-ref") + 1] == COMMIT
        if expected_command == "resolve":
            assert args[args.index("--mode") + 1] == (mode or operation) and "--read-only" in args


def test_release_make_command_defaults_to_draft_preparation() -> None:
    for flags in ([], ["SOURCE_REF=feature/new-api"]):
        result = subprocess.check_output(
            ["make", "-n", "kitmaker-release", f"VERSION={VERSION}", *flags], cwd=ROOT, text=True
        )
        assert "-f mode=prepare" in result
        assert '-f tag="v1.2.3"' in result
        if flags:
            assert '-f source_ref="feature/new-api"' in result


@pytest.mark.parametrize("flags", [[], ["DRY_RUN=1"], ["TEST_PYPI=1"], ["ALLOW_BRANCH=1"], ["FORCE_TAG=1"]])
def test_existing_publish_command_retains_its_original_path(flags: list[str]) -> None:
    result = subprocess.check_output(["make", "-n", "publish", f"VERSION={VERSION}", *flags], cwd=ROOT, text=True)
    assert "scripts/publish.sh" in result and "gh workflow run" not in result
    expected = {
        "DRY_RUN": "--dry-run",
        "TEST_PYPI": "--test-pypi",
        "ALLOW_BRANCH": "--allow-branch",
        "FORCE_TAG": "--force-tag",
    }
    for flag in flags:
        assert expected[flag.split("=")[0]] in result


def test_testpypi_is_an_explicit_kitmaker_draft_preparation_option() -> None:
    result = subprocess.check_output(
        ["make", "-n", "kitmaker-release", f"VERSION={VERSION}", "TEST_PYPI=1"], cwd=ROOT, text=True
    )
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
    result = subprocess.check_output(
        ["make", "-n", "kitmaker-retry", f"VERSION={VERSION}", *flags], cwd=ROOT, text=True
    )
    assert f'-f mode="{mode}"' in result


@pytest.mark.parametrize(
    "existing,version,expected",
    [
        ("1.3.0", "1.2.3", False),
        ("1.2.3", "1.3.0", True),
        ("1.9.0", "1.10.0", True),
        ("1.2.3.post10", "1.2.3.post2", False),
        ("1.2.3", "1.2.3.post1", True),
        ("1.2.3.post0", "1.2.3", False),
        ("1.2.3", "1.2.3", True),
        ("1.2.3", "1.3.0rc1", False),
    ],
)
def test_promotion_never_moves_latest_backwards(
    existing: str, version: str, expected: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote["other_releases"] = [{"tag_name": "v" + existing, "draft": False, "body": "Verified notes"}]
    remote["latest"] = "v" + existing
    release = RELEASE.GitHubRelease(version, distributions)
    RELEASE.finish(release, version)
    assert remote["latest"] == "v" + (version if expected else existing)
    assert f"latest={str(expected).lower()}" in (distributions / "outputs").read_text()
    assert RELEASE.PENDING not in remote["info"]["body"]


def test_complete_jobs_serialize_promotion_and_gate_default_docs() -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
    assert jobs["complete"]["concurrency"] == {
        "group": "release-promotion",
        "cancel-in-progress": False,
        "queue": "max",
    }
    follow_up = jobs["complete"]["steps"][-1]
    assert follow_up["env"]["PROMOTED_LATEST"] == "${{ steps.promote.outputs.latest }}"
    assert 'if [ "$PROMOTED_LATEST" = true ]; then' in follow_up["run"]


def test_validation_of_completed_release_preserves_notes_and_latest(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("finish", distributions) == 0
    original = dict(remote["info"])
    assets = dict(remote["assets"])
    remote["commands"].clear()
    assert invoke("stage", distributions, "--mode", "validate") == 0
    assert remote["info"] == original and remote["latest"] == "v" + VERSION
    assert remote["assets"] == assets
    assert not any(command[1:3] == ["release", "edit"] for command in remote["commands"])
    assert invoke("validate", distributions) == 0
    assert len(remote["posts"]) == 4 and not any(post["payload"][0]["upload"] for post in remote["posts"])
    assert remote["info"] == original and remote["latest"] == "v" + VERSION
    next(distributions.glob("*.whl")).write_bytes(b"changed")
    assert invoke("stage", distributions, "--mode", "validate") == 1
    assert remote["info"] == original


@pytest.mark.parametrize("destination", ["retry", "validation"])
def test_rejection_bytes_cannot_be_replayed_under_another_attempt(
    destination: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote["http_error"] = 403
    assert invoke("validate", distributions) == 1
    original = next(name for name in remote["assets"] if name.endswith("-rejected.json"))
    remote["http_error"] = 0
    remote["lost_response"] = True
    extra = ["--validation-attempt", "2"] if destination == "validation" else []
    assert invoke("validate", distributions / "second", *extra) == 1
    submitting = next(
        name
        for name in remote["assets"]
        if name.endswith("-submitting.json")
        and ("-validation-2-" in name if destination == "validation" else "-retry-1-" in name)
    )
    remote["assets"][submitting.replace("-submitting.json", "-rejected.json")] = remote["assets"][original]
    remote["lost_response"] = False
    assert invoke("validate", distributions / "third", *extra) == 1
    assert len(remote["posts"]) == 1


@pytest.mark.parametrize("problem", ["owner_email", "name", "id", "access"])
def test_published_preflight_checks_all_configured_projects(
    problem: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    digest = hashlib.sha256(remote["assets"][RELEASE.MANIFEST]).hexdigest()
    if problem == "access":
        remote["inaccessible_projects"].add(4)
    else:
        remote["project_overrides"][4] = {problem: 999 if problem == "id" else "different"}
    assert invoke("preflight", distributions, "--mode", "publish", "--manifest-sha256", digest) == 1
    assert any(command[-1] == f"{RELEASE.portal.API}/projects" for command in remote["commands"])
    assert not remote["posts"]


@pytest.mark.parametrize(
    "change,expected", [("none", 0), ("different_saved_manifest", 1), ("removed", 1), ("appeared", 1), ("wrong_key", 1)]
)
def test_preflight_binds_the_saved_prepared_manifest_to_its_build_seal(
    change: str, expected: int, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KITMAKER_CONFIG")
    monkeypatch.delenv("KITMAKER_API_TOKEN")
    assert invoke("stage", distributions) == 0
    seal_build(distributions)
    sealed = remote["assets"][RELEASE.MANIFEST]
    assets = remote["assets"].copy()
    if change == "different_saved_manifest":
        remote["assets"][RELEASE.MANIFEST] = sealed + b"\n"
    elif change == "appeared":
        remote["assets"].clear()

    saved = distributions / "resolved-runner"
    assert invoke("reuse", saved) == 0
    outputs = dict(line.split("=", 1) for line in (distributions / "outputs").read_text().splitlines())
    if change == "removed":
        del remote["assets"][RELEASE.MANIFEST]
    else:
        remote["assets"].update(assets)
    preflight = distributions / "preflight-runner"
    digest = outputs.get("manifest_sha256", "")
    if change == "wrong_key":
        monkeypatch.setenv("KITMAKER_STATE_SECRET", "wrong-state-key")
        monkeypatch.setenv("KITMAKER_LEGACY_STATE_SECRET", STATE_KEY)
    assert invoke("preflight", preflight, "--mode", "prepare", "--manifest-sha256", digest) == expected
    assert not any(command[0] == "curl" for command in remote["commands"])


def test_preparation_needs_only_github_until_a_maintainer_publishes_the_draft(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as hosted:
        hosted.delenv("KITMAKER_API_TOKEN")
        hosted.delenv("KITMAKER_CONFIG")
        assert invoke("resolve", distributions) == 0
        assert invoke("preflight", distributions, "--mode", "prepare") == 0
        assert invoke("check-artifacts", distributions) == 0
        assert invoke("stage", distributions) == 0
        assert invoke("authorize-seal", distributions, "--source-ref", COMMIT) == 0
        seal_build(distributions)
        assert remote["info"]["draft"] and RELEASE.BUILD_SEAL in remote["assets"]
        assert not any(command[0] == "curl" for command in remote["commands"])

    remote["info"]["draft"] = False
    runner = distributions / "publication-runner"
    assert invoke("reuse", runner) == 0
    digest = hashlib.sha256((runner / RELEASE.MANIFEST).read_bytes()).hexdigest()
    assert invoke("discover-projects", runner) == 0
    assert invoke("preflight", runner, "--mode", "publish", "--manifest-sha256", digest) == 0
    assert invoke("publish", runner, "--manifest-sha256", digest) == 0
    assert [post["payload"][0]["upload"] for post in remote["posts"]] == [False] * 4 + [True] * 4


@pytest.mark.parametrize("operation", ["preflight", "seal-artifacts"])
def test_fresh_prepare_refuses_to_fall_back_to_publication_secrets(
    operation: str,
    distributions: Path,
    remote: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("KITMAKER_STATE_SECRET")
    monkeypatch.setenv("KITMAKER_LEGACY_STATE_SECRET", "old-key-for-recovery-only")
    monkeypatch.delenv("KITMAKER_CONFIG")
    args = ["--mode", "prepare"]
    if operation == "seal-artifacts":
        assert invoke("stage", distributions) == 0
        digest = hashlib.sha256(remote["assets"][RELEASE.MANIFEST]).hexdigest()
        args.extend(["--create-seal", "--manifest-sha256", digest])
    assert invoke(operation, distributions, *args) == 1
    assert "KITMAKER_STATE_SECRET" in capsys.readouterr().err
    assert not any(command[0] == "curl" for command in remote["commands"])
    assert RELEASE.BUILD_SEAL not in remote["assets"]


def test_prepare_preflight_is_read_only_and_supports_a_new_draft_tag(
    distributions: Path, remote: dict[str, Any]
) -> None:
    remote["existing_tag"] = False
    remote["info"] = {"id": 1, "tag_name": "v" + VERSION, "draft": True, "target_commitish": "main"}
    original = remote["info"].copy()
    assert invoke("preflight", distributions, "--mode", "prepare") == 0
    assert remote["info"] == original
    assert not remote["posts"] and not remote["assets"]
    assert not any(command[1:3] == ["release", "edit"] for command in remote["commands"])


@pytest.mark.parametrize("mode", ["validate", "publish"])
def test_workflow_recovers_unique_original_uuid_without_public_input_or_token_export(
    mode: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    if mode == "publish":
        assert invoke("validate", distributions) == 0
    remote["lost_response"] = True
    assert invoke(mode, distributions) == 1
    remote["lost_response"] = False
    posted = len(remote["posts"])
    receipt = f"data-designer-config-{'publish' if mode == 'publish' else 'dry-run'}.json"
    assert invoke("record-uuid", distributions / "recovery", "--receipt", receipt) == 0
    assert len(remote["posts"]) == posted
    assert invoke(mode, distributions / "resumed") == 0
    assert len(remote["posts"]) == (8 if mode == "publish" else 4)
    workflow = yaml.load((ROOT / ".github/workflows/release.yml").read_text(), Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    assert jobs["recover"]["uses"].endswith("kitmaker.yml@main")
    assert jobs["recover"]["with"]["operation"] == "record-uuid"
    assert "record-uuid" in jobs["recover"]["if"]
    assert "record-uuid" in jobs["build"]["if"]
    assert not any("uuid" in name for name in workflow["on"]["workflow_dispatch"]["inputs"])


@pytest.mark.parametrize("problem", ["ambiguous", "before_intent", "missing", "wrong_phase"])
def test_discovered_uuid_recovery_refuses_uncertain_history(
    problem: str, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    remote["lost_response"] = True
    assert invoke("validate", distributions) == 1
    remote["lost_response"] = False
    original = RELEASE.portal.api_request

    def request(path: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        value = original(path, token, payload)
        if path == "projects/1/releases" and payload is None:
            value = json.loads(json.dumps(value))
            record = value["releases"][0]
            if problem == "ambiguous":
                value["releases"].append({**record, "uuid": str(UUID(int=999))})
            elif problem == "before_intent":
                record["created_at"] = "2000-01-01T00:00:00+00:00"
            elif problem == "missing":
                value["releases"] = []
            else:
                record["payload"]["payload"][0]["upload"] = True
        return value

    monkeypatch.setattr(RELEASE.portal, "api_request", request)
    assets = dict(remote["assets"])
    assert invoke("record-uuid", distributions / "recovery", "--receipt", "data-designer-config-dry-run.json") == 1
    assert remote["assets"] == assets and len(remote["posts"]) == 1


@pytest.mark.parametrize(
    "problem", ["none", "active", "active_job", "unknown", "pypi", "nvidia", "http_error", "completed"]
)
def test_failed_single_file_publication_requires_safe_explicit_attempt(
    problem: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    filename = f"data_designer_config-{VERSION}.tar.gz"
    remote["missing_files"].add(filename)
    remote["failed_uuids"].add(2)
    extra = ["--artifact", filename]
    if problem == "unknown":
        remote["lost_uuid"] = True
        # Keep the preceding validation UUID known; lose only the publication record below.
        assert invoke("validate", distributions, *extra) == 1
        remote["lost_uuid"] = False
        assert (
            invoke(
                "record-uuid",
                distributions,
                "--receipt",
                f"data-designer-config-{hashlib.sha256(filename.encode()).hexdigest()[:12]}-dry-run.json",
                *extra,
            )
            == 0
        )
        remote["lost_response"] = True
    assert invoke("publish", distributions, *extra) == 1
    remote["lost_response"] = False
    posted = len(remote["posts"])
    assert invoke("publish", distributions / "resume", *extra) == 1
    assert len(remote["posts"]) == posted
    if problem == "active":
        remote["active_uuids"].add(2)
    elif problem == "active_job":
        remote["active_job_uuids"].add(2)
    elif problem in {"pypi", "nvidia"}:
        remote["missing_files"].clear()
        other = "pypi.nvidia.com" if problem == "pypi" else "pypi.org"
        remote["absent_status"][other] = 404
    elif problem == "http_error":
        remote["absent_status"]["pypi.nvidia.com"] = 503
    elif problem == "completed":
        remote["failed_uuids"].clear()
    if problem == "none":
        remote["failed_uuids"].clear()
        # Earlier UUID must remain terminal failed while the next UUID succeeds.
        remote["failed_uuids"].add(2)
    result = invoke("publish", distributions / "next-attempt", *extra, "--publication-attempt", "2")
    assert result == (0 if problem == "none" else 1)
    assert len(remote["posts"]) == posted + (1 if problem == "none" else 0)
    if problem == "none":
        assert invoke("publish", distributions / "retry-next", *extra, "--publication-attempt", "2") == 0
        assert len(remote["posts"]) == posted + 1
        assert any("-publication-2-" in name and name.endswith("-accepted.json") for name in remote["assets"])


@pytest.mark.parametrize("triggering_role", ["maintain", "write"])
def test_recovery_authorizes_the_user_rerunning_the_workflow(
    triggering_role: str, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    monkeypatch.setenv("GITHUB_TRIGGERING_ACTOR", "rerun-user")
    remote["role"] = triggering_role
    assert invoke("resolve", distributions, "--mode", "record-uuid") == (0 if triggering_role == "maintain" else 1)
    assert any("collaborators/rerun-user/permission" in command[-1] for command in remote["commands"])


def test_recovery_command_dispatches_to_main_without_a_uuid_or_secret() -> None:
    command = subprocess.check_output(
        ["make", "-n", "kitmaker-recover", f"VERSION={VERSION}", "RECEIPT=data-designer-config-publish.json"],
        cwd=ROOT,
        text=True,
    )
    assert "--ref main" in command and "-f mode=record-uuid" in command
    assert "KITMAKER_API_TOKEN" not in command and "uuid=" not in command


def test_manifest_bytes_remain_identical_through_restoration_and_build_checks(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    original = remote["assets"][RELEASE.MANIFEST]
    fresh = distributions / "fresh"
    assert invoke("reuse", fresh) == 0
    assert invoke("check-artifacts", fresh) == 0
    assert (fresh / RELEASE.MANIFEST).read_bytes() == original
    assert invoke("stage", fresh, "--mode", "validate") == 0


@pytest.mark.parametrize("timestamp", ["2026-12-02T10:00:00", "2026-12-02T10:00:00Z", "2026-12-02T12:00:00+02:00"])
def test_recovery_compares_portal_timestamps_in_utc(timestamp: str) -> None:
    assert RELEASE.portal_timestamp(timestamp) == datetime(2026, 12, 2, 10, tzinfo=UTC)


@pytest.mark.parametrize("publication_attempt", ["0", "2"])
def test_new_publication_attempt_requires_a_positive_number_and_selected_artifact(
    publication_attempt: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("publish", distributions, "--publication-attempt", publication_attempt) == 1
    assert not remote["posts"]


def test_stable_slurm_waits_for_the_exact_base_version_to_be_available(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    assert not RELEASE.prerelease(VERSION)
    original = RELEASE.portal.api_request
    base_available = False

    def request(path: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal base_available
        if payload and payload["project_name"] == "data-designer-slurm" and payload["payload"][0]["upload"]:
            if not base_available:
                raise RELEASE.portal.RequestRejected(400)
            assert all(f"data_designer_slurm-{VERSION}" in item["url"] for item in payload["payload"])
        response = original(path, token, payload)
        if path.startswith("status/") and RELEASE.portal.is_terminal(response):
            submission = remote["posts"][UUID(path.split("/")[-1]).int - 1]
            if submission["project_name"] == "data-designer" and submission["payload"][0]["upload"]:
                assert all(f"data_designer-{VERSION}" in item["url"] for item in submission["payload"])
                base_available = True
        return response

    monkeypatch.setattr(RELEASE.portal, "api_request", request)
    assert invoke("publish", distributions) == 0
    assert base_available


def test_an_older_completion_cannot_promote_while_a_newer_stable_retry_is_pending(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote["other_releases"] = [{"tag_name": "v1.3.0", "draft": False, "body": RELEASE.PENDING}]
    remote["latest"] = "v1.3.0"
    RELEASE.finish(RELEASE.GitHubRelease(VERSION, distributions), VERSION)
    assert remote["latest"] == "v1.3.0"
    assert "latest=false" in (distributions / "outputs").read_text()


@pytest.mark.parametrize("rule", ["required_reviewers", "wait_timer"])
def test_preparation_rejects_second_approval_before_scheduling_secret_job(
    rule: str, distributions: Path, remote: dict[str, Any]
) -> None:
    remote["environment"]["protection_rules"] = [{"type": rule}]
    assert invoke("resolve", distributions, "--mode", "prepare") == 1
    assert not (distributions / "outputs").exists()
    assert not remote["posts"] and not remote["assets"]


def publication_event(directory: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Model GitHub's authenticated workflow_run event from the release request."""
    path = directory / "github-event.json"
    path.write_text(
        json.dumps(
            {
                "repository": {"full_name": "NVIDIA-NeMo/DataDesigner"},
                "workflow_run": {
                    "id": 123,
                    "event": "release",
                    "conclusion": "success",
                    "path": ".github/workflows/release-request.yml",
                    "head_sha": COMMIT,
                    "head_repository": {"full_name": "NVIDIA-NeMo/DataDesigner"},
                    "display_title": f"kitmaker:v{VERSION}",
                    "actor": {"login": "release-maintainer"},
                    "triggering_actor": {"login": "release-maintainer"},
                },
            }
        )
    )
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_SHA", "b" * 40)
    monkeypatch.setenv("GITHUB_ACTOR", "github-actions[bot]")
    monkeypatch.setenv("GITHUB_TRIGGERING_ACTOR", "github-actions[bot]")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    return path


def test_opted_in_publication_runs_on_main_for_the_original_release_commit(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    publication_event(distributions, monkeypatch)
    assert invoke("resolve", distributions, "--mode", "publish") == 0
    assert f"commit={COMMIT}" in (distributions / "outputs").read_text()
    assert any("collaborators/release-maintainer/permission" in command[-1] for command in remote["commands"])
    assert not any("collaborators/github-actions[bot]" in command[-1] for command in remote["commands"])
    assert invoke("publish", distributions) == 0
    assert len(remote["posts"]) == 8


@pytest.mark.parametrize(
    "problem",
    [
        "path",
        "event",
        "conclusion",
        "head_sha",
        "head_repository",
        "repository",
        "display_title",
        "unmarked",
        "legacy",
        "off_main",
        "draft",
    ],
)
def test_automatic_publication_rejects_untrusted_or_unapproved_requests(
    problem: str, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    path = publication_event(distributions, monkeypatch)
    event = json.loads(path.read_text())
    if problem in {"path", "event", "conclusion", "head_sha", "display_title"}:
        event["workflow_run"][problem] = {
            "path": ".github/workflows/other.yml",
            "event": "pull_request",
            "conclusion": "failure",
            "head_sha": "c" * 40,
            "display_title": "kitmaker:v9.9.9",
        }[problem]
    elif problem == "repository":
        event["repository"]["full_name"] = "someone/fork"
    elif problem == "head_repository":
        event["workflow_run"]["head_repository"]["full_name"] = "someone/fork"
    elif problem == "legacy":
        event["workflow_run"]["display_title"] = f"legacy:v{VERSION}"
    elif problem == "unmarked":
        remote["info"]["body"] = "Regular release notes"
    elif problem == "draft":
        remote["info"]["draft"] = True
    else:
        monkeypatch.setenv("GITHUB_REF", "refs/tags/v1.2.3")
    path.write_text(json.dumps(event))
    assert invoke("resolve", distributions, "--mode", "publish") == 1
    assert not remote["posts"]


@pytest.mark.parametrize("role", ["maintain", "write"])
def test_rerunning_automatic_publication_checks_the_rerunning_user(
    role: str, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    publication_event(distributions, monkeypatch)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("GITHUB_TRIGGERING_ACTOR", "rerun-user")
    remote["roles"]["rerun-user"] = role
    assert invoke("resolve", distributions, "--mode", "publish") == (0 if role == "maintain" else 1)


@pytest.mark.parametrize(
    "policies",
    [
        [],
        [{"name": "*", "type": "branch"}],
        [{"name": "main", "type": "tag"}],
        [{"name": "main"}],
        [{"name": "main", "type": "branch"}, {"name": "v*", "type": "tag"}],
    ],
)
def test_secret_environment_allows_only_the_main_branch(
    policies: list[dict[str, str]], distributions: Path, remote: dict[str, Any]
) -> None:
    remote["branch_policies"] = policies
    assert invoke("resolve", distributions) == 1
    assert not remote["posts"]


def test_secret_environment_rejects_unrestricted_and_protected_branches_modes(
    distributions: Path, remote: dict[str, Any]
) -> None:
    for policy in (None, {"protected_branches": True, "custom_branch_policies": False}):
        remote["environment"]["deployment_branch_policy"] = policy
        assert invoke("resolve", distributions) == 1
    assert not remote["posts"]


@pytest.mark.parametrize(
    "notes", [None, "", "Human release notes\nwith reviewed details", "Notes\n\n" + RELEASE.KITMAKER_MANAGED]
)
def test_ui_draft_published_during_preparation_keeps_kitmaker_routing(
    notes: str | None, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote["info"] = {"id": 7, "tag_name": "v" + VERSION, "draft": True, "body": notes, "target_commitish": "main"}
    for _ in range(2):
        assert invoke("resolve", distributions) == 0
        assert remote["info"]["body"].count(RELEASE.KITMAKER_MANAGED) == 1
    assert remote["info"]["body"].startswith(notes or "")
    assert remote["info"]["target_commitish"] == COMMIT
    assert remote["info"]["draft"]
    assert not remote["assets"] and not remote["posts"]

    # Publish before the preparation run has built or staged any artifacts.
    remote["info"]["draft"] = False
    publication_event(distributions, monkeypatch)
    assert invoke("resolve", distributions, "--mode", "publish") == 0
    assert invoke("reuse", distributions) == 0
    assert "reused=false" in (distributions / "outputs").read_text()
    assert invoke("stage", distributions, "--mode", "publish") == 0
    seal_build(distributions)
    assert invoke("publish", distributions) == 0
    assert len(remote["posts"]) == 8


def test_new_draft_has_kitmaker_routing_before_any_assets_upload(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("stage", distributions) == 0
    assert len(remote["upload_notes"]) == 9
    assert all(RELEASE.KITMAKER_MANAGED in notes for notes in remote["upload_notes"])
    assert remote["info"]["body"].count(RELEASE.KITMAKER_MANAGED) == 1
    assert remote["info"]["draft"]
    assert not remote["posts"]


def test_preparation_marks_only_the_explicit_kitmaker_release(distributions: Path, remote: dict[str, Any]) -> None:
    remote["info"] = {"id": 1, "tag_name": "v" + VERSION, "draft": True, "body": "Human notes"}
    assert RELEASE.KITMAKER_MANAGED not in remote["info"]["body"]
    assert invoke("stage", distributions) == 0
    assert remote["info"]["body"].startswith("Human notes")
    assert remote["info"]["body"].count(RELEASE.KITMAKER_MANAGED) == 1
    assert invoke("stage", distributions) == 0
    assert remote["info"]["body"].count(RELEASE.KITMAKER_MANAGED) == 1
    request = yaml.load((ROOT / ".github/workflows/release-request.yml").read_text(), Loader=yaml.BaseLoader)
    assert request["permissions"] == {}
    assert RELEASE.KITMAKER_MANAGED in request["jobs"]["request"]["if"]
    assert RELEASE.KITMAKER_MANAGED in request["run-name"]
    assert not any("uses" in step for step in request["jobs"]["request"]["steps"])
    workflow = yaml.load((ROOT / ".github/workflows/release.yml").read_text(), Loader=yaml.BaseLoader)
    assert "startsWith(github.event.workflow_run.display_title, 'kitmaker:v')" in workflow["jobs"]["resolve"]["if"]
    assert "format('kitmaker:{0}', inputs.tag)" in workflow["concurrency"]["group"]


@pytest.mark.parametrize("role", ["maintain", "admin", "write"])
def test_automatic_publication_checks_the_original_release_owners_role(
    role: str, distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_draft(distributions, remote)
    publication_event(distributions, monkeypatch)
    remote["roles"]["release-maintainer"] = role
    assert invoke("resolve", distributions, "--mode", "publish") == (0 if role in {"maintain", "admin"} else 1)
    assert not remote["posts"]


def test_workflow_discovers_configuration_with_only_the_environment_token() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/kitmaker.yml").read_text())
    steps = workflow["jobs"]["kitmaker"]["steps"]
    discovery = next(
        step for step in steps if step.get("name") == "Discover Portal projects and owner using the stored token"
    )
    assert discovery["env"]["KITMAKER_API_TOKEN"] == "${{ secrets.KITMAKER_API_TOKEN }}"
    assert discovery["env"]["KITMAKER_CONFIG"] == "${{ runner.temp }}/kitmaker-projects.json"
    assert 'discover-projects "$VERSION"' in discovery["run"]
    assert '"$GITHUB_ENV"' in discovery["run"]
    assert "KITMAKER_CONFIG_JSON" not in (ROOT / ".github/workflows/kitmaker.yml").read_text()
    assert workflow["jobs"]["kitmaker"]["needs"] == "authorize"
    operation = next(step for step in steps if step.get("name", "").startswith("Check access, recover"))
    assert steps.index(discovery) < steps.index(operation)
    assert steps[-1]["if"] == "always()" and "kitmaker-projects.json" in steps[-1]["run"]


@pytest.mark.parametrize("mode", ["publish", "validate", "record-uuid"])
def test_manual_kitmaker_pipeline_rejects_an_unmarked_existing_release(
    mode: str, distributions: Path, remote: dict[str, Any]
) -> None:
    remote["info"] = {"id": 1, "tag_name": "v" + VERSION, "draft": False, "body": "Existing release"}
    assert invoke("resolve", distributions, "--mode", mode) == 1
    assert not remote["posts"] and not remote["assets"]


def test_discovery_uses_portal_ids_and_owner_then_publishes_without_manual_config(
    distributions: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    config = distributions / "projects.json"
    config.unlink()
    remote["project_ids"] = {name: 401 + index * 37 for index, name in enumerate(RELEASE.portal.PROJECTS)}
    remote["project_owner"] = "release.owner@nvidia.com"
    assert invoke("discover-projects", distributions) == 0
    assert json.loads(config.read_text()) == {"owner_email": remote["project_owner"], "projects": remote["project_ids"]}
    assert TOKEN not in config.read_text() + capsys.readouterr().out
    assert not remote["posts"] and not remote["assets"]
    publish_draft(distributions, remote)
    assert invoke("publish", distributions) == 0
    assert len(remote["posts"]) == 8
    assert all(item["pic"] == remote["project_owner"] for post in remote["posts"] for item in post["payload"])
    requested = [command[-1] for command in remote["commands"] if command[0] == "curl" and "--request" in command]
    assert all(
        f"projects/{remote['project_ids'][project]}/releases" in requested[index]
        for index, project in enumerate(RELEASE.portal.PROJECTS)
    )


def test_discovery_ignores_unrelated_projects_and_uses_owner_from_details(
    distributions: Path, remote: dict[str, Any]
) -> None:
    remote["project_list"] = [
        {"name": name, "id": value, "owner_email": None} for name, value in remote["project_ids"].items()
    ]
    remote["project_list"].append({"name": "unrelated-package", "id": 900, "owner_email": "someone@example.com"})
    assert invoke("discover-projects", distributions) == 0
    assert json.loads((distributions / "projects.json").read_text()) == {
        "owner_email": "owner@nvidia.com",
        "projects": remote["project_ids"],
    }
    assert not remote["posts"]


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate_name",
        "duplicate_id",
        "zero_id",
        "negative_id",
        "string_id",
        "boolean_id",
        "test_project",
        "malformed_list",
        "malformed_entry",
    ],
)
def test_discovery_rejects_invalid_project_lists_before_writing_configuration(
    problem: str, distributions: Path, remote: dict[str, Any]
) -> None:
    projects = [
        {"name": name, "id": value, "owner_email": "owner@nvidia.com"} for name, value in remote["project_ids"].items()
    ]
    if problem == "missing":
        projects.pop()
    elif problem == "duplicate_name":
        projects.append({**projects[0], "id": 900})
    elif problem == "duplicate_id":
        projects[1]["id"] = projects[0]["id"]
    elif problem in {"zero_id", "negative_id", "string_id", "boolean_id"}:
        projects[0]["id"] = {"zero_id": 0, "negative_id": -1, "string_id": "1", "boolean_id": True}[problem]
    elif problem == "test_project":
        projects[0]["is_test_project"] = True
    elif problem == "malformed_entry":
        projects.append(None)
    remote["project_list"] = {"projects": "invalid"} if problem == "malformed_list" else projects
    config = distributions / "projects.json"
    before = config.read_bytes()
    assert invoke("discover-projects", distributions) == 1
    assert config.read_bytes() == before and not remote["posts"]


@pytest.mark.parametrize(
    "problem",
    [
        "id",
        "name",
        "test_project",
        "missing_owner",
        "invalid_owner",
        "foreign_owner",
        "owner_changed",
        "different_owners",
    ],
)
def test_discovery_rejects_invalid_project_details_before_writing_configuration(
    problem: str, distributions: Path, remote: dict[str, Any]
) -> None:
    changes = {
        "id": {"id": 999},
        "name": {"name": "other-package"},
        "test_project": {"is_test_project": True},
        "missing_owner": {"owner_email": None},
        "invalid_owner": {"owner_email": "invalid"},
        "foreign_owner": {"owner_email": "owner@example.com"},
        "owner_changed": {"owner_email": "new.owner@nvidia.com"},
        "different_owners": {"owner_email": "new.owner@nvidia.com"},
    }
    remote["project_overrides"][1] = changes[problem]
    if problem == "different_owners":
        remote["project_list"] = [
            {
                "name": name,
                "id": value,
                "owner_email": changes[problem]["owner_email"] if value == 1 else "owner@nvidia.com",
            }
            for name, value in remote["project_ids"].items()
        ]
    config = distributions / "projects.json"
    before = config.read_bytes()
    assert invoke("discover-projects", distributions) == 1
    assert config.read_bytes() == before and not remote["posts"]


@pytest.mark.parametrize("status", [401, 403, 500])
def test_discovery_authentication_and_service_failures_never_write_config_or_publish(
    status: int, distributions: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    remote["projects_http_error"] = status
    config = distributions / "projects.json"
    config.unlink()
    assert invoke("discover-projects", distributions) == 1
    assert not config.exists() and not remote["posts"]
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err


def test_discovery_requires_the_token_before_any_network_request(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KITMAKER_API_TOKEN")
    assert invoke("discover-projects", distributions) == 1
    assert not remote["commands"]


def test_rediscovered_owner_cannot_bypass_an_unknown_upload(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("discover-projects", distributions) == 0
    publish_draft(distributions, remote)
    assert invoke("validate", distributions) == 0
    remote["lost_response"] = True
    assert invoke("publish", distributions) == 1
    remote["lost_response"] = False
    remote["project_owner"] = "replacement.owner@nvidia.com"
    assert invoke("discover-projects", distributions) == 0
    assert invoke("publish", distributions / "fresh") == 1
    assert sum(post["payload"][0]["upload"] for post in remote["posts"]) == 1


@pytest.mark.parametrize("existing", [False, True])
def test_stable_release_remains_provisional_until_verification(
    existing: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    remote["latest"] = "v1.2.2"
    if existing:
        remote["info"] = {"id": 7, "tag_name": "v" + VERSION, "draft": True, "body": "Reviewed notes"}
        assert invoke("resolve", distributions) == 0
        assert remote["info"]["prerelease"]
    publish_draft(distributions, remote)
    assert remote["info"]["prerelease"]
    assert remote["latest"] == "v1.2.2"
    remote["inaccessible_projects"].add(4)
    assert invoke("preflight", distributions, "--mode", "publish") == 1
    assert remote["info"]["prerelease"] and remote["latest"] == "v1.2.2"
    assert RELEASE.VERIFIED not in remote["info"]["body"]
    remote["inaccessible_projects"].clear()
    assert invoke("finish", distributions) == 0
    assert not remote["info"]["prerelease"]
    assert remote["latest"] == "v" + VERSION
    assert RELEASE.VERIFIED in remote["info"]["body"]


@pytest.mark.parametrize("prepared", [False, True])
def test_ui_stable_release_is_provisional_before_environment_failure(
    prepared: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    if prepared:
        publish_draft(distributions, remote)
        assert RELEASE.MANIFEST in remote["assets"]
    else:
        remote["info"] = {"id": 7, "tag_name": "v" + VERSION, "draft": False}
    notes = "Reviewed notes\n\n" + RELEASE.KITMAKER_MANAGED
    remote["info"].update(prerelease=False, body=notes)
    remote["latest"] = "v" + VERSION
    remote["environment"]["protection_rules"] = [{"type": "required_reviewers"}]
    assert invoke("resolve", distributions, "--mode", "publish") == 1
    assert remote["info"]["prerelease"]
    assert remote["latest"] != "v" + VERSION
    assert notes in remote["info"]["body"]
    assert RELEASE.PENDING in remote["info"]["body"]
    assert RELEASE.VERIFIED not in remote["info"]["body"]
    assert not remote["posts"]


@pytest.mark.parametrize(
    "body",
    [
        b"<html><body>Maintenance</body></html>",
        b"<html><body><a href='/login'>Log in</a></body></html>",
        b"<html><body></body></html>",
        b'{"error": "temporarily unavailable"}',
        b"<html><body><a href='other-1.0.0.tar.gz#sha256=" + b"a" * 64 + b"'>other-1.0.0.tar.gz</a></body></html>",
        b"<html><body><a href='data_designer_config-1.0.0.tar.gz#sha256="
        + b"a" * 64
        + b"'>data_designer_config-1.0.0.tar.gz</a>",
        b"<html><body><a href='data_designer_config-1.0.0.tar.gz'>data_designer_config-1.0.0.tar.gz</a></body></html>",
    ],
)
def test_unexpected_http_200_index_blocks_a_fresh_single_file_upload(
    body: bytes, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    filename = f"data_designer_config-{VERSION}.tar.gz"
    remote["missing_files"].add(filename)
    remote["failed_uuids"].add(2)
    assert invoke("publish", distributions, "--artifact", filename) == 1
    posted = len(remote["posts"])
    remote["absent_status"]["pypi.org"] = 404
    remote["absent_body"]["pypi.nvidia.com"] = body
    assert invoke("publish", distributions / "retry", "--artifact", filename, "--publication-attempt", "2") == 1
    assert len(remote["posts"]) == posted


def test_confirmed_absence_on_both_indexes_allows_the_deliberate_retry(
    distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    filename = f"data_designer_config-{VERSION}.tar.gz"
    remote["missing_files"].add(filename)
    remote["failed_uuids"].add(2)
    assert invoke("publish", distributions, "--artifact", filename) == 1
    posted = len(remote["posts"])
    remote["absent_status"] = {"pypi.org": 404, "pypi.nvidia.com": 404}
    assert invoke("publish", distributions / "retry", "--artifact", filename, "--publication-attempt", "2") == 0
    assert len(remote["posts"]) == posted + 1


@pytest.mark.parametrize(
    "metadata",
    [
        {"info": {"name": "wrong-package", "version": VERSION}, "urls": []},
        {"info": {"name": "data-designer-config", "version": "9.9.9"}, "urls": []},
        {"info": {"name": "data-designer-config", "version": VERSION}, "urls": {}},
        {"info": {"name": "data-designer-config", "version": VERSION}, "urls": [None]},
        {"urls": []},
    ],
)
def test_unexpected_pypi_metadata_does_not_confirm_absence(
    metadata: dict[str, Any], distributions: Path, remote: dict[str, Any]
) -> None:
    remote["absent_body"]["pypi.org"] = json.dumps(metadata).encode()
    remote["absent_status"]["pypi.nvidia.com"] = 404
    artifact = {"project": "data-designer-config", "filename": f"data_designer_config-{VERSION}.tar.gz"}
    with pytest.raises(RELEASE.portal.ReleaseError, match="Malformed PyPI metadata"):
        RELEASE.verify_absent(artifact, VERSION)
    assert not remote["posts"]


@pytest.mark.parametrize("stop", ["cancelled", "validation_failure"])
def test_verified_stable_retry_keeps_release_metadata_and_latest(
    stop: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("finish", distributions) == 0
    original = dict(remote["info"])
    assets = dict(remote["assets"])
    assert invoke("resolve", distributions, "--mode", "publish") == 0
    assert invoke("stage", distributions, "--mode", "publish") == 0
    assert remote["info"] == original
    assert remote["assets"] == assets
    assert remote["latest"] == "v" + VERSION
    if stop == "validation_failure":
        remote["fail_next_validation"] = True
        assert invoke("validate", distributions) == 1
        assert remote["info"] == original
        assert remote["latest"] == "v" + VERSION
    newer = dict(remote["info"])
    remote["other_releases"] = [newer]
    remote["info"] = {"id": 2, "tag_name": "v1.2.2", "draft": False, "body": RELEASE.PENDING}
    RELEASE.finish(RELEASE.GitHubRelease("1.2.2", distributions), "1.2.2")
    assert remote["latest"] == "v" + VERSION


@pytest.mark.parametrize("problem", ["missing_asset", "changed_remote_asset", "changed_local_artifact"])
def test_verified_release_retry_never_replaces_or_repairs_original_assets(
    problem: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    assert invoke("finish", distributions) == 0
    original = dict(remote["info"])
    filename = f"data_designer_config-{VERSION}.tar.gz"
    if problem == "missing_asset":
        del remote["assets"][filename]
    elif problem == "changed_remote_asset":
        remote["assets"][filename] = b"changed"
    else:
        (distributions / filename).write_bytes(b"changed")
    assets = dict(remote["assets"])
    assert invoke("stage", distributions, "--mode", "publish") == 1
    assert remote["info"] == original
    assert remote["assets"] == assets
    assert remote["latest"] == "v" + VERSION


@pytest.mark.parametrize("verified", [True, False])
def test_newer_verified_version_still_blocks_latest_if_github_prerelease_flag_changes(
    verified: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    remote["latest"] = "v1.3.0"
    remote["other_releases"] = [
        {
            "tag_name": "v1.3.0",
            "draft": False,
            "prerelease": True,
            "body": RELEASE.PENDING + (RELEASE.VERIFIED if verified else ""),
        }
    ]
    RELEASE.finish(RELEASE.GitHubRelease(VERSION, distributions), VERSION)
    assert remote["latest"] == ("v1.3.0" if verified else "v" + VERSION)


@pytest.mark.parametrize("verified", [False, True])
def test_changed_manifest_and_wheel_cannot_replace_the_authenticated_build(
    verified: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    if verified:
        assert invoke("finish", distributions) == 0
    filename = f"data_designer_config-{VERSION}-py3-none-any.whl"
    wheel = distributions / filename
    with ZipFile(wheel, "a") as archive:
        archive.writestr("unreviewed_payload.py", "raise RuntimeError('unreviewed artifact')")
    manifest = json.loads(remote["assets"][RELEASE.MANIFEST])
    for item in manifest["artifacts"]:
        if item["filename"] == filename:
            item["sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
    remote["assets"][filename] = wheel.read_bytes()
    remote["assets"][RELEASE.MANIFEST] = json.dumps(manifest).encode()
    fresh = distributions / "fresh-runner"
    assert invoke("reuse", fresh) == 0
    digest = hashlib.sha256((fresh / RELEASE.MANIFEST).read_bytes()).hexdigest()
    assert invoke("preflight", fresh, "--mode", "publish", "--manifest-sha256", digest) == 1
    assert invoke("publish", fresh) == 1
    assert not remote["posts"]


@pytest.mark.parametrize("problem", ["missing", "invalid_ciphertext", "other_tag", "other_repository", "other_commit"])
def test_build_seal_must_authenticate_its_exact_release_identity(
    problem: str, distributions: Path, remote: dict[str, Any]
) -> None:
    publish_draft(distributions, remote)
    if problem == "missing":
        del remote["assets"][RELEASE.BUILD_SEAL]
    elif problem == "invalid_ciphertext":
        remote["assets"][RELEASE.BUILD_SEAL] = b'{"encrypted_manifest": "invalid"}'
    else:
        release = RELEASE.GitHubRelease(VERSION, distributions)
        record = json.loads(remote["assets"][RELEASE.BUILD_SEAL])
        identity = json.loads(release.cipher().decrypt(record["encrypted_manifest"].encode()))
        field = {"other_tag": "tag", "other_repository": "repository", "other_commit": "commit"}[problem]
        identity[field] = "different"
        record["encrypted_manifest"] = release.cipher().encrypt(json.dumps(identity).encode()).decode()
        remote["assets"][RELEASE.BUILD_SEAL] = json.dumps(record).encode()
    assets = dict(remote["assets"])
    assert invoke("publish", distributions) == 1
    assert remote["assets"] == assets
    assert not remote["posts"]


@pytest.mark.parametrize("digest", ["", "not-a-digest", "b" * 64])
def test_initial_build_seal_requires_the_original_actions_manifest_digest(
    digest: str, distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("stage", distributions) == 0
    assert invoke("seal-artifacts", distributions, "--create-seal", "--manifest-sha256", digest) == 1
    assert RELEASE.BUILD_SEAL not in remote["assets"]
    assert not remote["posts"]


@pytest.mark.parametrize("published", [False, True])
def test_build_sealing_authorization_handles_early_human_publication(
    published: bool, distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("stage", distributions) == 0
    remote["info"]["draft"] = not published
    original = dict(remote["info"])
    assert invoke("authorize-seal", distributions, "--source-ref", COMMIT) == 0
    assert remote["info"] == original
    seal_build(distributions)
    original_seal = remote["assets"][RELEASE.BUILD_SEAL]
    # A lost upload response or retried seal step authenticates the same receipt.
    seal_build(distributions)
    assert remote["assets"][RELEASE.BUILD_SEAL] == original_seal


def test_sealing_tampered_assets_cannot_replace_an_existing_seal(distributions: Path, remote: dict[str, Any]) -> None:
    publish_draft(distributions, remote)
    original = remote["assets"][RELEASE.BUILD_SEAL]
    manifest = json.loads(remote["assets"][RELEASE.MANIFEST])
    manifest["extra"] = "changed manifest"
    remote["assets"][RELEASE.MANIFEST] = json.dumps(manifest).encode()
    digest = hashlib.sha256(remote["assets"][RELEASE.MANIFEST]).hexdigest()
    assert invoke("seal-artifacts", distributions, "--create-seal", "--manifest-sha256", digest) == 1
    assert remote["assets"][RELEASE.BUILD_SEAL] == original


def test_workflow_seals_only_fresh_builds_and_requires_seal_before_validation() -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
    seal = jobs["build-seal"]
    assert seal["needs"] == ["resolve", "build", "github-assets"]
    assert seal["with"]["operation"] == "seal-artifacts"
    assert seal["with"]["create_seal"] == "${{ needs.resolve.outputs.reused != 'true' }}"
    assert seal["with"]["manifest_sha256"] == "${{ needs.build.outputs.manifest_sha256 }}"
    assert jobs["preflight"]["with"]["manifest_sha256"] == "${{ needs.resolve.outputs.prepared_manifest_sha256 }}"
    assert "preflight" in jobs["build"]["needs"]
    assert "build-seal" in jobs["test-pypi"]["needs"]
    assert "build-seal" in jobs["validate"]["needs"]
    assert seal["uses"].endswith("kitmaker.yml@main")
    assert "environment" not in jobs["build"]
