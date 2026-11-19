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
        "environment": {
            "can_admins_bypass": False,
            "protection_rules": [
                {
                    "type": "required_reviewers",
                    "prevent_self_review": True,
                    "reviewers": [{"type": "Team", "reviewer": {"slug": "release-team"}}],
                }
            ],
        },
    }

    def execute(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        state["commands"].append(command)
        result: Any = b""
        if command[0] == "gh":
            if command[1] == "api":
                if "/environments/" in command[-1]:
                    result = state["environment"]
                elif "/assets?" in command[-1]:
                    result = [[{"name": name} for name in state["assets"]]]
                elif state["info"]:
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
                    state["posts"].append(payload)
                    if state["lost_response"]:
                        return subprocess.CompletedProcess(command, 28, "", "Request timed out")
                    result = {"release_uuid": str(UUID(int=len(state["posts"])))}
                elif command[-1].endswith("/projects"):
                    result = {"projects": []}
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
                    elif state["fail_next_validation"]:
                        state["fail_next_validation"] = False
                        state["failed_uuids"].add(index + 1)
                        result["status"] = "failed"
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
        else:
            raise AssertionError(command)
        if not isinstance(result, bytes):
            result = json.dumps(result).encode()
        return subprocess.CompletedProcess(command, 0, result, b"")

    def output(command: list[str], **kwargs: Any) -> Any:
        if command[0] == "git":
            return COMMIT if command[1] == "rev-parse" else ""
        assert command[0] == "curl"
        url = command[-1]
        manifest = json.loads((distributions / "manifest.json").read_text())
        if url.startswith("https://pypi.org/"):
            project = url.split("/")[4]
            files = [
                {"filename": item["filename"], "digests": {"sha256": item["sha256"]}}
                for item in manifest["artifacts"]
                if item["project"] == project
            ]
            if state["index_missing"]:
                files.pop()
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


def test_stage_publishes_all_artifacts_before_any_kitmaker_submission(
    distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("stage", distributions) == 0
    assert len(remote["assets"]) == 9
    assert not remote["info"]["draft"]
    assert remote["posts"] == []
    publication = [command for command in remote["commands"] if command[1:3] == ["release", "edit"]][-1]
    assert "--prerelease" in publication and "--latest=false" in publication


def test_stage_retry_uses_original_public_files(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("stage", distributions) == 0
    path = next(distributions.glob("*.whl"))
    original = path.read_bytes()
    path.write_bytes(b"different rebuild")
    assert invoke("stage", distributions) == 0
    assert path.read_bytes() == original
    assert len(remote["assets"]) == 9


@pytest.mark.parametrize("problem", ["wrong_commit", "path_traversal", "changed_bytes", "unmanaged_draft"])
def test_invalid_artifacts_are_not_published(problem: str, distributions: Path, remote: dict[str, Any]) -> None:
    path = distributions / "manifest.json"
    manifest = json.loads(path.read_text())
    if problem == "wrong_commit":
        manifest["commit"] = "b" * 40
    elif problem == "path_traversal":
        manifest["artifacts"][0]["filename"] = "../escape.whl"
    elif problem == "changed_bytes":
        next(distributions.glob("*.whl")).write_bytes(b"changed")
    else:
        remote["info"] = {"id": 1, "draft": True, "body": "Human-created draft"}
    path.write_text(json.dumps(manifest))
    assert invoke("stage", distributions) == 1
    assert not remote["assets"]


def test_validate_publish_and_retry_from_a_new_runner(
    distributions: Path, remote: dict[str, Any], tmp_path: Path
) -> None:
    assert invoke("stage", distributions) == 0
    assert invoke("publish", distributions) == 0
    assert len(remote["posts"]) == 8
    fresh = tmp_path / "new-runner"
    assert invoke("publish", fresh) == 0
    assert len(remote["posts"]) == 8
    assert all(TOKEN.encode() not in data and b"owner@nvidia.com" not in data for data in remote["assets"].values())
    for name, data in remote["assets"].items():
        assert str(UUID(int=1)) not in name and str(UUID(int=1)).encode() not in data


def test_public_manifest_must_match_the_tested_build(distributions: Path, remote: dict[str, Any]) -> None:
    assert invoke("stage", distributions) == 0
    assert invoke("publish", distributions, "--manifest-sha256", "0" * 64) == 1
    assert remote["posts"] == []


def test_recovery_uuid_cannot_be_read_with_a_different_secret(
    distributions: Path, remote: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert invoke("stage", distributions) == 0
    assert invoke("validate", distributions) == 0
    monkeypatch.setenv("KITMAKER_STATE_SECRET", "different-wrapping-secret")
    assert invoke("publish", distributions) == 1
    assert len(remote["posts"]) == 4


@pytest.mark.parametrize("lost", ["lost_response", "lost_uuid"])
def test_interrupted_submission_blocks_blind_retries_and_can_record_original_uuid(
    lost: str, distributions: Path, remote: dict[str, Any], tmp_path: Path
) -> None:
    assert invoke("stage", distributions) == 0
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
    assert invoke("stage", distributions) == 0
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
    assert invoke("stage", distributions) == 0
    remote["fail_next_validation"] = True
    assert invoke("validate", distributions) == 1
    assert invoke("validate", distributions) == 1
    assert len(remote["posts"]) == 1
    assert invoke("validate", distributions, "--validation-attempt", "2") == 0
    assert len(remote["posts"]) == 5


def test_new_validation_attempt_cannot_bypass_an_uncertain_submission(
    distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("stage", distributions) == 0
    remote["lost_response"] = True
    assert invoke("validate", distributions) == 1
    remote["lost_response"] = False
    assert invoke("validate", distributions, "--validation-attempt", "2") == 1
    assert len(remote["posts"]) == 1


def test_changed_publish_configuration_cannot_evade_previous_submission(
    distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("stage", distributions) == 0
    assert invoke("publish", distributions) == 0
    path = distributions / "projects.json"
    config = json.loads(path.read_text())
    config["owner_email"] = "new-owner@nvidia.com"
    path.write_text(json.dumps(config))
    assert invoke("publish", distributions) == 1
    assert len(remote["posts"]) == 12  # New validation is safe; production is never repeated.


@pytest.mark.parametrize("problem", ["admin_bypass", "self_review", "no_reviewers", "user_reviewer", "no_rule"])
def test_approval_configuration_fails_closed(problem: str, distributions: Path, remote: dict[str, Any]) -> None:
    env = remote["environment"]
    if problem == "admin_bypass":
        env["can_admins_bypass"] = True
    elif problem == "self_review":
        env["protection_rules"][0]["prevent_self_review"] = False
    elif problem == "no_reviewers":
        env["protection_rules"][0]["reviewers"] = []
    elif problem == "user_reviewer":
        env["protection_rules"][0]["reviewers"][0]["type"] = "User"
    else:
        env["protection_rules"] = []
    with pytest.raises(RELEASE.portal.ReleaseError, match="Configure"):
        RELEASE.check_environment("release")
    assert not remote["assets"] and not remote["posts"]


def test_finish_verifies_all_files_and_isolated_install_before_promoting(
    distributions: Path, remote: dict[str, Any]
) -> None:
    assert invoke("stage", distributions) == 0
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
    assert invoke("stage", distributions) == 0
    remote[failure] = True
    assert invoke("finish", distributions, "--timeout", "0.000001") == 1
    assert "PyPI publication is pending" in remote["info"]["body"]
    assert not any("--prerelease=false" in command for command in remote["commands"])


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
    assert invoke("stage", distributions) == 0
    remote["info"]["immutable"] = True
    assert invoke("publish", distributions) == 1
    assert remote["posts"] == []


def test_release_workflow_protects_publication_and_orders_follow_up_jobs() -> None:
    workflows = ROOT / ".github" / "workflows"
    workflow = yaml.load((workflows / "release.yml").read_text(), Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    assert "release" not in workflow["on"]
    assert workflow["concurrency"]["cancel-in-progress"] == "false"
    assert {"build", "access"} <= set(jobs["github-release"]["needs"])
    assert jobs["github-release"]["environment"] == "release"
    assert "validate" in jobs["publish"]["needs"]
    assert "publish" in jobs["complete"]["needs"]
    reusable = yaml.load((workflows / "kitmaker.yml").read_text(), Loader=yaml.BaseLoader)
    assert "kitmaker-publish" in reusable["jobs"]["kitmaker"]["environment"]
    assert reusable["jobs"]["kitmaker"]["permissions"]["id-token"] == "write"
    assert any("hashicorp/vault-action@" in step.get("uses", "") for step in reusable["jobs"]["kitmaker"]["steps"])
    for name in ("build-fern-docs.yml", "pack-tutorials.yml", "health-checks.yml"):
        follow_up = yaml.load((workflows / name).read_text(), Loader=yaml.BaseLoader)
        assert "release" not in follow_up["on"], f"{name} must wait for verified Kitmaker completion"
        assert "release_tag" in follow_up["on"]["workflow_dispatch"]["inputs"]


def test_release_make_command_defaults_to_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    for flags, expected in (([], "false"), (["PUBLISH=1"], "true")):
        result = subprocess.check_output(["make", "-n", "release", f"VERSION={VERSION}", *flags], cwd=ROOT, text=True)
        assert f'-f publish="{expected}"' in result
        assert '-f tag="v1.2.3"' in result


def test_existing_publish_command_dispatches_the_protected_workflow() -> None:
    for flags, expected in (([], "true"), (["DRY_RUN=1"], "false")):
        result = subprocess.check_output(["make", "-n", "publish", f"VERSION={VERSION}", *flags], cwd=ROOT, text=True)
        assert f'-f publish="{expected}"' in result
        assert "gh workflow run release.yml" in result
        assert "twine upload" not in result and "scripts/publish.sh" not in result
