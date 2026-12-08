# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.11"
# dependencies = ["cryptography>=50.0.0,<51"]
# ///

"""Coordinate public GitHub artifacts, approved Kitmaker publication, and release completion."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlsplit
from uuid import UUID, uuid4

import kitmaker_release as portal
from cryptography.fernet import Fernet, InvalidToken

MANIFEST = "kitmaker-manifest.json"
BUILD_SEAL = "kitmaker-build-seal.json"
KITMAKER_MANAGED = "<!-- data-designer-publisher: kitmaker -->"
VERIFIED = "<!-- kitmaker-publication-verified -->"
PENDING = "<!-- kitmaker-publication-pending -->\nPyPI publication is pending.\n<!-- /kitmaker-publication-pending -->"
VERSION = re.compile(r"\d+\.\d+\.\d+(?:(?:a|b|rc|\.post|\.dev)\d+)?")


def gh(*arguments: str, missing_ok: bool = False) -> bytes | None:
    """Run GitHub CLI without placing its credential in arguments or output."""
    response = subprocess.run(["gh", *arguments], capture_output=True, check=False)
    if response.returncode:
        error = response.stderr.decode(errors="replace")
        if missing_ok and "HTTP 404" in error:
            return None
        for name in ("GH_TOKEN", "GITHUB_TOKEN", "KITMAKER_API_TOKEN", "KITMAKER_STATE_SECRET"):
            if value := os.environ.get(name):
                error = error.replace(value, "<redacted>")
        raise portal.ReleaseError(f"GitHub request failed: {error}")
    return response.stdout


def repository() -> str:
    """Select the repository explicitly instead of depending on checkout credentials."""
    name = os.environ.get("GITHUB_REPOSITORY", "NVIDIA-NeMo/DataDesigner")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", name):
        raise portal.ReleaseError("GITHUB_REPOSITORY must be OWNER/REPO.")
    return name


def read_manifest(directory: Path, version: str, *, check_files: bool = True) -> dict[str, Any]:
    """Reject unexpected filenames, revisions and bytes before using a release manifest."""
    value = json.loads((directory / MANIFEST).read_text())
    expected = {
        (project, f"{project.replace('-', '_')}-{version}{suffix}")
        for project in portal.PROJECTS
        for suffix in ("-py3-none-any.whl", ".tar.gz")
    }
    artifacts = value["artifacts"]
    if (
        value["version"] != version
        or not re.fullmatch(r"[0-9a-f]{40}", value["commit"])
        or len(artifacts) != len(expected)
        or {(item["project"], item["filename"]) for item in artifacts} != expected
        or any(not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) for item in artifacts)
    ):
        raise portal.ReleaseError("Invalid release manifest; expected all eight versioned distributions.")
    expected_commit = os.environ.get("RELEASE_SOURCE_SHA") or portal.run(["git", "rev-parse", "HEAD"])
    if value["commit"] != expected_commit:
        raise portal.ReleaseError("The release manifest belongs to a different source revision.")
    if check_files:
        for item in artifacts:
            path = directory / item["filename"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise portal.ReleaseError(f"Release artifact changed: {path.name}")
            if portal.artifact_metadata(path) != (item["project"], version):
                raise portal.ReleaseError(f"Release metadata mismatch: {path.name}")
    return value


class GitHubRelease:
    """Keep immutable submission evidence on an otherwise mutable GitHub release."""

    repo: str
    tag: str
    directory: Path
    info: dict[str, Any]
    assets: set[str]
    validation_attempt: int
    publication_attempt: int

    def __init__(
        self, version: str, directory: Path, validation_attempt: int = 1, publication_attempt: int = 1
    ) -> None:
        self.repo = repository()
        self.tag = f"v{version}"
        self.directory = directory
        self.info = {}
        self.assets = set()
        self.validation_attempt = validation_attempt
        self.publication_attempt = publication_attempt
        self.refresh()

    def refresh(self) -> None:
        """Read current metadata and the complete asset list, including recovery records."""
        raw = gh("api", f"repos/{self.repo}/releases/tags/{self.tag}", missing_ok=True)
        self.info = json.loads(raw) if raw is not None else {}
        if not self.info:
            pages = json.loads(gh("api", "--paginate", "--slurp", f"repos/{self.repo}/releases?per_page=100") or b"[]")
            self.info = next((item for page in pages for item in page if item["tag_name"] == self.tag), {})
        self.assets = set()
        if self.info:
            pages = json.loads(
                gh("api", "--paginate", "--slurp", f"repos/{self.repo}/releases/{self.info['id']}/assets?per_page=100")
                or b"[]"
            )
            self.assets = {item["name"] for page in pages for item in page}

    def mark_pending(self, commit: str = "") -> None:
        """Keep unverified releases provisional until index and installation checks pass."""
        body = self.info.get("body") or ""
        if not self.info.get("draft") and VERIFIED in body:
            return
        for marker in (KITMAKER_MANAGED, PENDING):
            if marker not in body:
                body = body.rstrip() + "\n\n" + marker
        with tempfile.TemporaryDirectory() as temporary:
            notes = Path(temporary) / "release-notes.md"
            notes.write_text(body)
            target = ["--target", commit] if commit else []
            gh(
                "release",
                "edit",
                self.tag,
                "--repo",
                self.repo,
                "--notes-file",
                str(notes),
                "--prerelease=true",
                "--latest=false",
                *target,
            )

    def download(self, name: str) -> bytes:
        """Download exactly one named release asset."""
        return gh("release", "download", self.tag, "--repo", self.repo, "--pattern", name, "--output", "-") or b""

    def upload(self, path: Path) -> None:
        """Append an asset, refusing to overwrite existing evidence."""
        gh("release", "upload", self.tag, str(path), "--repo", self.repo)
        self.assets.add(path.name)

    def restore_artifacts(
        self, version: str, expected_sha256: str = "", *, allow_draft: bool = False
    ) -> dict[str, Any]:
        """Reuse the original files on a retry; never replace them with a rebuild."""
        if not self.info or (self.info.get("draft") and not allow_draft) or MANIFEST not in self.assets:
            raise portal.ReleaseError("Expected a published GitHub release with its original Kitmaker manifest.")
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / MANIFEST).write_bytes(self.download(MANIFEST))
        if expected_sha256 and hashlib.sha256((self.directory / MANIFEST).read_bytes()).hexdigest() != expected_sha256:
            raise portal.ReleaseError("GitHub manifest differs from the tested build's manifest.")
        manifest = read_manifest(self.directory, version, check_files=False)
        for artifact in manifest["artifacts"]:
            (self.directory / artifact["filename"]).write_bytes(self.download(artifact["filename"]))
        read_manifest(self.directory, version)
        (self.directory / "manifest.json").write_bytes((self.directory / MANIFEST).read_bytes())
        return manifest

    def check_build_seal(self, manifest: dict[str, Any], *, create: bool = False, expected_sha256: str = "") -> None:
        """Authenticate the original build before trusting mutable release assets."""
        digest = hashlib.sha256((self.directory / MANIFEST).read_bytes()).hexdigest()
        identity = {
            "repository": self.repo,
            "tag": self.tag,
            "commit": manifest["commit"],
            "manifest_sha256": digest,
        }
        if (create or expected_sha256) and digest != expected_sha256:
            raise portal.ReleaseError("GitHub manifest differs from the expected Actions manifest digest.")
        if BUILD_SEAL in self.assets:
            try:
                record = json.loads(self.download(BUILD_SEAL))
                sealed = json.loads(self.cipher().decrypt(record["encrypted_manifest"].encode()))
            except InvalidToken as exc:
                raise portal.ReleaseError(
                    "Cannot authenticate the build seal; retain its original state encryption key."
                ) from exc
            if sealed != identity:
                raise portal.ReleaseError("Release assets differ from the authenticated original build.")
        elif create:
            target = self.directory / BUILD_SEAL
            portal.save_json(
                target, {"encrypted_manifest": self.cipher().encrypt(json.dumps(identity).encode()).decode()}
            )
            self.upload(target)
        else:
            raise portal.ReleaseError(
                "Missing authenticated build seal; rerun sealing in the original trusted Actions run."
            )

    def record_prefix(self, path: Path, identity: dict[str, Any]) -> str:
        """Bind public evidence to the exact request without exposing its owner or payload."""
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        attempt = f"-validation-{self.validation_attempt}" if path.stem.endswith("dry-run") else ""
        if path.stem.endswith("publish") and self.publication_attempt > 1:
            attempt = f"-publication-{self.publication_attempt}"
        stem = f"kitmaker-{path.stem}{attempt}"
        pattern = re.compile(rf"{re.escape(stem)}(?:-retry-(\d+))?-{digest}-rejected\.json")
        retry = 0
        for name in self.assets:
            if match := pattern.fullmatch(name):
                self.verify_rejection(name)
                retry = max(retry, int(match[1] or 0) + 1)
        return f"{stem}{f'-retry-{retry}' if retry else ''}-{digest}"

    def checkpoint(self, path: Path, receipt: dict[str, Any]) -> None:
        """Save intent before POST and UUID after POST, without overwriting either record."""
        prefix = self.record_prefix(path, receipt["identity"])
        uuid = receipt.get("release_uuid")
        rejected = receipt.get("status") == "rejected"
        kind = "accepted" if uuid else "rejected" if rejected else "submitting"
        name = f"{prefix}-{kind}.json"
        if name in self.assets:
            if uuid and self.decrypt_record(name) != uuid:
                raise portal.ReleaseError("A different UUID is already recorded; inspect Portal.")
            return
        if kind != "submitting" and f"{prefix}-submitting.json" not in self.assets:
            raise portal.ReleaseError("Expected the original submission intent before recording its outcome.")
        record = {
            "request_digest": prefix.rsplit("-", 1)[-1],
            "encrypted_uuid": self.cipher()
            .encrypt(json.dumps({"uuid": uuid, "digest": prefix.rsplit("-", 1)[-1], "attempt": prefix}).encode())
            .decode()
            if uuid
            else None,
            "state": "pending" if uuid else kind,
        }
        if rejected:
            if uuid or receipt.get("http_status") not in portal.REJECTED_HTTP_STATUSES:
                raise portal.ReleaseError("Cannot record rejection without a definitive non-acceptance response.")
            record["encrypted_rejection"] = (
                self.cipher()
                .encrypt(
                    json.dumps(
                        {"digest": record["request_digest"], "attempt": prefix, "http_status": receipt["http_status"]}
                    ).encode()
                )
                .decode()
            )
        if kind == "submitting":
            record["encrypted_intent"] = (
                self.cipher()
                .encrypt(
                    json.dumps(
                        {
                            "digest": record["request_digest"],
                            "attempt": prefix,
                            "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
                        }
                    ).encode()
                )
                .decode()
            )
        target = self.directory / name
        portal.save_json(target, record)
        self.upload(target)

    def cipher(self) -> Fernet:
        """Keep Portal UUIDs private even when recovery records are public release assets."""
        secret = os.environ.get("KITMAKER_STATE_SECRET") or os.environ.get("KITMAKER_API_TOKEN", "")
        if not secret:
            raise portal.ReleaseError("A state encryption secret or Portal token is required.")
        key = hashlib.sha256(("kitmaker-release-state-v1:" + secret).encode()).digest()
        return Fernet(base64.urlsafe_b64encode(key))

    def decrypt_evidence(self, name: str, field: str) -> dict[str, Any]:
        """Authenticate the private evidence and its binding to this request digest."""
        try:
            record = json.loads(self.download(name))
            expected = re.sub(r"-(?:accepted|rejected|submitting)\.json$", "", name).rsplit("-", 1)[-1]
            if record["request_digest"] != expected:
                raise portal.ReleaseError("Recovery record digest differs from its filename.")
            decoded = json.loads(self.cipher().decrypt(record[field].encode()))
            if decoded["digest"] != expected:
                raise portal.ReleaseError("Encrypted evidence belongs to a different release request.")
            if decoded.get("attempt") != name.rsplit("-", 1)[0]:
                raise portal.ReleaseError("Encrypted evidence belongs to a different submission attempt.")
            return decoded
        except InvalidToken as exc:
            raise portal.ReleaseError(
                "Cannot decrypt submission evidence. KITMAKER_STATE_SECRET must retain its original value "
                "when rotating the Portal token."
            ) from exc

    def decrypt_record(self, name: str) -> str:
        """Authenticate a recovery record before using its original UUID."""
        return str(UUID(self.decrypt_evidence(name, "encrypted_uuid")["uuid"]))

    def verify_rejection(self, name: str) -> None:
        """Require authenticated proof of non-acceptance before allowing another attempt."""
        if self.decrypt_evidence(name, "encrypted_rejection").get("http_status") not in portal.REJECTED_HTTP_STATUSES:
            raise portal.ReleaseError("Rejection evidence does not prove Portal rejected the request.")

    def guard_publication(self, path: Path, identity: dict[str, Any]) -> None:
        """Check earlier project uploads across both full-batch and single-file receipt names."""
        project = re.escape(identity["payload"]["project_name"])
        pattern = re.compile(
            rf"kitmaker-{project}(?:-[0-9a-f]{{12}})?-publish(?:-publication-\d+)?(?:-retry-\d+)?-[0-9a-f]{{64}}-submitting\.json"
        )
        previous_failed = False
        for name in sorted(self.assets):
            if not pattern.fullmatch(name):
                continue
            prefix = name.removesuffix("-submitting.json")
            if f"{prefix}-rejected.json" in self.assets:
                self.verify_rejection(f"{prefix}-rejected.json")
                continue
            accepted = f"{prefix}-accepted.json"
            if accepted not in self.assets:
                raise portal.ReleaseError("An earlier publication outcome is unknown; recover its original UUID first.")
            uuid = self.decrypt_record(accepted)
            status = portal.api_request(f"status/{uuid}", os.environ["KITMAKER_API_TOKEN"])
            if not portal.is_terminal(status):
                raise portal.ReleaseError("An earlier publication is still running; resume its original UUID first.")
            if path.name == f"{identity['payload']['project_name']}-publish.json" or name.startswith(
                f"kitmaker-{path.stem}-"
            ):
                match = re.search(r"-publication-(\d+)(?:-retry-\d+)?-[0-9a-f]{64}$", prefix)
                earlier_attempt = int(match[1]) if match else 1
                if self.publication_attempt <= earlier_attempt or status.get("status") != "failed":
                    raise portal.ReleaseError(
                        "Publication inputs changed; inspect both indexes and retry only missing artifacts."
                    )
                previous_failed = True
        if self.publication_attempt > 1 and not previous_failed:
            raise portal.ReleaseError("A new publication attempt requires a terminal failed single-file attempt.")
        if len(identity["artifacts"]) == 1:
            verify_absent(identity["artifacts"][0], self.tag.removeprefix("v"))
        elif self.publication_attempt > 1:
            raise portal.ReleaseError("New publication attempts require one exact missing --artifact.")

    def check_recovery_uuid(self, uuid: str, prefix: str) -> None:
        """Do not rebind an existing validation or publication UUID to another request."""
        for name in self.assets:
            if (
                name.endswith("-accepted.json")
                and self.decrypt_record(name) == uuid
                and name != f"{prefix}-accepted.json"
            ):
                raise portal.ReleaseError(
                    "UUID is already bound to a different request or validation/publication phase."
                )

    def restore(self, path: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
        """Resume a saved UUID, or stop if a previous POST's outcome is uncertain."""
        prefix = self.record_prefix(path, identity)
        records = sorted(name for name in self.assets if name.startswith(prefix + "-") and name.endswith(".json"))
        submitted = [name for name in records if name != f"{prefix}-submitting.json"]
        if len(submitted) > 1:
            raise portal.ReleaseError(f"Multiple submission UUIDs recorded for {path.name}; inspect Portal.")
        if submitted:
            uuid = self.decrypt_record(submitted[0])
            if submitted[0] != f"{prefix}-accepted.json":
                raise portal.ReleaseError("GitHub submission evidence does not match this request.")
            return {"identity": identity, "release_uuid": uuid, "status": "pending"}
        if records:
            raise portal.ReleaseError(
                f"Submission outcome unknown for {path.name}. Inspect Portal before retrying. "
                "Save the original UUID using the record-uuid command; do not delete intent records."
            )
        if path.stem.endswith("dry-run") and self.validation_attempt > 1:
            prior = [name for name in self.assets if name.startswith(f"kitmaker-{path.stem}-")]
            for name in prior:
                if name.endswith("-rejected.json"):
                    self.verify_rejection(name)
                if name.endswith("-submitting.json") and not any(
                    name.removesuffix("-submitting.json") + suffix in self.assets
                    for suffix in ("-accepted.json", "-rejected.json")
                ):
                    raise portal.ReleaseError(
                        "An earlier validation submission has an unknown outcome; recover its UUID first."
                    )
            for name in prior:
                if name.endswith("-accepted.json"):
                    uuid = self.decrypt_record(name)
                    status = portal.api_request(f"status/{uuid}", os.environ["KITMAKER_API_TOKEN"])
                    if not portal.is_terminal(status):
                        raise portal.ReleaseError("Earlier validation is still running; resume that attempt.")
            if path.exists():
                path.replace(path.with_suffix(f".validation-{self.validation_attempt - 1}.json"))
        # A changed request must not evade a previous potentially successful upload.
        if identity["payload"]["payload"][0]["upload"]:
            self.guard_publication(path, identity)
            if self.publication_attempt > 1 and path.exists():
                path.replace(path.with_name(f"{path.stem}.publication-{self.publication_attempt - 1}.json"))
        return None


def check_environment(name: str) -> None:
    """Ensure publication will not unexpectedly wait for a second human approval."""
    value = json.loads(gh("api", f"repos/{repository()}/environments/{name}") or b"{}")
    if any(rule.get("type") in {"required_reviewers", "wait_timer"} for rule in value.get("protection_rules", [])):
        raise portal.ReleaseError(
            f"Remove reviewers/wait timers from {name}; publishing the GitHub draft is the approval."
        )

    if value.get("deployment_branch_policy") != {"protected_branches": False, "custom_branch_policies": True}:
        raise portal.ReleaseError(f"Restrict the {name} environment to selected branches: main only, no tags.")
    pages = json.loads(
        gh(
            "api",
            "--paginate",
            "--slurp",
            f"repos/{repository()}/environments/{name}/deployment-branch-policies?per_page=100",
        )
        or b"[]"
    )
    policies = [policy for page in pages for policy in page["branch_policies"]]
    if len(policies) != 1 or policies[0].get("name") != "main" or policies[0].get("type") != "branch":
        raise portal.ReleaseError(
            f"Allow only the main branch in the {name} environment; remove other branches and tags."
        )


def publication_request() -> dict[str, Any] | None:
    """Authenticate GitHub's release-request completion before using its source and actor."""
    if os.environ.get("GITHUB_EVENT_NAME") != "workflow_run":
        return None
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    run = event.get("workflow_run", {})
    if (
        event.get("repository", {}).get("full_name") != repository()
        or run.get("path") != ".github/workflows/release-request.yml"
        or run.get("event") != "release"
        or run.get("conclusion") != "success"
        or run.get("head_repository", {}).get("full_name") != repository()
        or not re.fullmatch(r"[0-9a-f]{40}", run.get("head_sha", ""))
        or not VERSION.fullmatch(run.get("display_title", "").removeprefix("kitmaker:v"))
        or not run.get("display_title", "").startswith("kitmaker:v")
    ):
        raise portal.ReleaseError(
            "Expected a successful release request from this repository's published-release workflow."
        )
    return run


def prerelease(version: str) -> bool:
    """Distinguish experimental versions from stable/post releases."""
    return bool(re.search(r"(?:a|b|rc|\.dev)\d+", version))


def check_maintainer() -> None:
    """Authorize the initiating maintainer without sharing Portal tokens."""
    actor = os.environ.get("GITHUB_TRIGGERING_ACTOR") or os.environ.get("GITHUB_ACTOR", "")
    request = publication_request()
    actors = [actor]
    if request:
        actors = [(request.get("triggering_actor") or request.get("actor", {})).get("login", "")]
        if int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")) > 1:
            actors.append(actor)
    for actor in set(actors):
        if not re.fullmatch(r"[A-Za-z0-9-]+", actor):
            raise portal.ReleaseError("A GitHub maintainer actor is required.")
        permissions = json.loads(gh("api", f"repos/{repository()}/collaborators/{actor}/permission") or b"{}")
        if permissions.get("role_name", permissions.get("permission")) not in {"maintain", "admin"}:
            raise portal.ReleaseError("The initiating user must have the repository Maintain or Admin role.")


def check_source(version: str, commit: str, root: Path | None = None) -> None:
    """Permit feature-branch prereleases while keeping stable releases and CI trusted."""
    root = root or portal.ROOT
    result = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/main"], cwd=root, check=False)
    if result.returncode not in {0, 1}:
        raise portal.ReleaseError("Cannot check release source against origin/main.")
    if result.returncode and not prerelease(version):
        raise portal.ReleaseError(
            "Stable releases must come from main; feature branches require an RC/prerelease version."
        )
    try:
        trusted_base = portal.run(["git", "merge-base", commit, "origin/main"], root)
        for path in (
            ".github/workflows/release.yml",
            ".github/workflows/kitmaker.yml",
            ".github/workflows/release-request.yml",
        ):
            if portal.run(["git", "rev-parse", f"{commit}:{path}"], root) != portal.run(
                ["git", "rev-parse", f"{trusted_base}:{path}"], root
            ):
                raise portal.ReleaseError("Update the release branch with main's release workflows before tagging it.")
    except subprocess.CalledProcessError as exc:
        raise portal.ReleaseError("Merge main's release workflows into the release branch before tagging it.") from exc


def source_commit(source: str) -> str:
    """Resolve a repository branch or the SHA frozen into an existing draft."""
    ref = source if re.fullmatch(r"[0-9a-f]{40}", source) else f"origin/{source}"
    return portal.run(["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"])


def resolve(version: str, mode: str = "prepare", source_ref: str = "", *, read_only: bool = False) -> None:
    """Resolve a frozen snapshot; publishing the draft creates its tag and authorizes PyPI publication."""
    if (
        os.environ.get("GITHUB_EVENT_NAME") in {"workflow_dispatch", "workflow_run"}
        and os.environ.get("GITHUB_REF") != "refs/heads/main"
    ):
        raise portal.ReleaseError("Dispatch the release workflow from main.")
    request = publication_request()
    if request and (mode == "prepare" or request["display_title"] != f"kitmaker:v{version}"):
        raise portal.ReleaseError("The release request tag and publication mode must match the published release.")
    check_maintainer()
    release = GitHubRelease(version, portal.ROOT / "dist" / "kitmaker" / version)
    tag = f"v{version}"
    if mode != "prepare" and KITMAKER_MANAGED not in (release.info.get("body") or ""):
        raise portal.ReleaseError("This release has not opted into Kitmaker publication.")
    existing = portal.run(["git", "tag", "--list", tag])
    if existing:
        commit = portal.run(["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"])
        if source_ref and source_commit(source_ref) != commit:
            raise portal.ReleaseError("Existing tag points at another source; tags are never moved.")
    else:
        if mode != "prepare":
            raise portal.ReleaseError("Published releases must already have their release tag.")
        source = source_ref or release.info.get("target_commitish") or "main"
        commit = source_commit(source)
    if request and request["head_sha"] != commit:
        raise portal.ReleaseError("Release tag changed after the human publication event.")
    check_source(version, commit)
    if mode == "prepare":
        if release.info and not release.info.get("draft"):
            raise portal.ReleaseError("This release is already published; use retry or validate instead.")
        if release.info:
            if MANIFEST in release.assets and json.loads(release.download(MANIFEST)).get("commit") != commit:
                raise portal.ReleaseError(
                    "Prepared draft belongs to another source commit; do not retarget this version."
                )
            if not read_only:
                release.mark_pending(commit)
    else:
        if not release.info or release.info.get("draft"):
            raise portal.ReleaseError("Publish the reviewed GitHub draft before invoking Kitmaker.")
        if os.environ.get("GITHUB_EVENT_NAME") == "release" and os.environ.get("GITHUB_SHA") != commit:
            raise portal.ReleaseError("Release tag changed after the human publication event.")
        if mode == "publish" and not read_only:
            release.mark_pending()
    check_environment("kitmaker")
    output = f"version={version}\ntag={tag}\ncommit={commit}\nmode={mode}\n"
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        stream.write(output)


def reuse(version: str, directory: Path) -> None:
    """Carry the original prepared bytes across publication and retries without rebuilding."""
    release = GitHubRelease(version, directory)
    prepared = MANIFEST in release.assets
    if prepared:
        release.restore_artifacts(version, allow_draft=True)
    elif any(name.endswith((".whl", ".tar.gz")) for name in release.assets):
        raise portal.ReleaseError(
            "Incomplete asset staging; recover the original release-distributions Actions artifact before retrying."
        )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        stream.write(f"reused={str(prepared).lower()}\n")
        if prepared:
            stream.write(f"manifest_sha256={hashlib.sha256((directory / MANIFEST).read_bytes()).hexdigest()}\n")


def discover_projects() -> dict[str, Any]:
    """Resolve the four production projects and their human owner from authenticated Portal metadata."""
    token = os.environ.get("KITMAKER_API_TOKEN", "")
    portal.validate_token(token)
    projects = portal.api_request("projects", token).get("projects")
    if not isinstance(projects, list) or any(not isinstance(project, dict) for project in projects):
        raise portal.ReleaseError("Portal did not return a valid accessible-project list.")
    selected: dict[str, dict[str, Any]] = {}
    for name in portal.PROJECTS:
        matches = [project for project in projects if project.get("name") == name]
        if len(matches) != 1:
            raise portal.ReleaseError(
                f"Expected exactly one accessible Portal project named {name}; check Portal access and names."
            )
        project = matches[0]
        if (
            type(project.get("id")) is not int
            or project["id"] <= 0
            or project.get("is_test_project", False) is not False
        ):
            raise portal.ReleaseError(f"Expected a production Portal project with a positive numeric ID: {name}")
        selected[name] = project
    project_ids = {name: project["id"] for name, project in selected.items()}
    if len(set(project_ids.values())) != len(portal.PROJECTS):
        raise portal.ReleaseError("Portal returned duplicate IDs for the four release projects.")
    owners: set[str] = set()
    for name, project_id in project_ids.items():
        project = portal.api_request(f"projects/{project_id}", token)
        if (
            type(project.get("id")) is not int
            or project["id"] != project_id
            or project.get("name") != name
            or project.get("is_test_project", False) is not False
        ):
            raise portal.ReleaseError(f"Portal project details do not match the discovered production project: {name}")
        owner = project.get("owner_email")
        if not isinstance(owner, str) or not re.fullmatch(r"[^\s@]+@nvidia\.com", owner):
            raise portal.ReleaseError(
                f"Portal did not return the human owner's NVIDIA email for {name}; check project ownership in Portal."
            )
        if selected[name].get("owner_email") not in (None, owner):
            raise portal.ReleaseError(
                f"Portal project ownership changed during discovery: {name}; retry after confirming ownership."
            )
        owners.add(owner)
    if len(owners) != 1:
        raise portal.ReleaseError(
            "The four Portal projects must share one human owner for this service-account release."
        )
    return {"owner_email": owners.pop(), "projects": project_ids}


def check_access() -> None:
    """Prove the runner can authenticate to Portal before making a release public."""
    config = json.loads(Path(os.environ["KITMAKER_CONFIG"]).read_text())
    if not re.fullmatch(r"[^\s@]+@nvidia\.com", config.get("owner_email", "")):
        raise portal.ReleaseError("Configure the human Portal owner's NVIDIA email.")
    projects = config.get("projects", {})
    if (
        set(projects) != set(portal.PROJECTS)
        or any(type(value) is not int or value <= 0 for value in projects.values())
        or len(set(projects.values())) != len(portal.PROJECTS)
    ):
        raise portal.ReleaseError("Configure all four positive numeric Portal project IDs.")
    token = os.environ["KITMAKER_API_TOKEN"]
    accessible = portal.api_request("projects", token).get("projects", [])
    if not isinstance(accessible, list) or not set(projects.values()) <= {
        item.get("id") for item in accessible if isinstance(item, dict)
    }:
        raise portal.ReleaseError("The shared token cannot access all four configured Portal projects.")
    for name, project_id in projects.items():
        project = portal.api_request(f"projects/{project_id}", token)
        if (
            project.get("id") != project_id
            or project.get("name") != name
            or project.get("owner_email") != config["owner_email"]
        ):
            raise portal.ReleaseError(f"Portal project ID, name or human owner does not match the config: {name}")
    print("Runner authenticated to Kitmaker Portal successfully.")


def probe_ferry() -> None:
    """Verify Ferry routing without a Portal credential."""
    if os.environ.get("KITMAKER_FERRY") != "true":
        raise portal.ReleaseError("Run the probe through a Ferry tunnel.")

    # These exact project IDs are in the Ferry tenant grant.
    auth_required = (401, "Authentication required")
    portal.api_request("projects", None, expected_error=auth_required)
    for project_id in (7822, 7823, 7824, 7825):
        project = f"projects/{project_id}"
        portal.api_request(project, None, expected_error=auth_required)
        portal.api_request(f"{project}/releases", None, expected_error=auth_required)
        # The POST has no Portal token or release payload.
        portal.api_request(f"{project}/releases", None, method="POST", expected_error=auth_required)
    portal.api_request(f"status/{uuid4()}", None, expected_error=(404, "Release not found"))
    portal.api_request("projects", None, method="OPTIONS", expected_error=(403, None))
    portal.api_request("auth/status", None, expected_error=(403, None))
    print("Staging Ferry forwarded discovery, release GET and POST, and status requests and denied ungranted requests.")


def original_request_matches(original: dict[str, Any], identity: dict[str, Any]) -> bool:
    """Match the authenticated original payload, including the publication phase."""
    payload = original.get("payload")
    submitted = payload.get("payload") if isinstance(payload, dict) else None
    expected = identity["payload"]
    if (
        original.get("project_id") != identity["project_id"]
        or not isinstance(submitted, list)
        or any(not isinstance(item, dict) for item in submitted)
        or len(submitted) != len(expected["payload"])
        or payload.get("project_name", expected["project_name"]) != expected["project_name"]
    ):
        return False
    by_url = {item.get("url"): item for item in submitted}
    return all(
        all(by_url.get(item["url"], {}).get(key) == value for key, value in item.items() if key != "upload")
        and by_url.get(item["url"], {}).get("upload", False) is item["upload"]
        for item in expected["payload"]
    )


def portal_timestamp(value: str) -> datetime:
    """Normalize Portal's UTC timestamps, including database values without an offset."""
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def recovery_uuid(release: GitHubRelease, prefix: str, identity: dict[str, Any], supplied: str) -> str:
    """Find a unique original request without exposing its UUID in public dispatch inputs."""
    records = portal.api_request(f"projects/{identity['project_id']}/releases", os.environ["KITMAKER_API_TOKEN"])
    history = records.get("releases")
    if not isinstance(history, list):
        raise portal.ReleaseError("Portal did not return the original release history; inspect Portal.")
    if supplied:
        uuid = str(UUID(supplied))
        candidates = [item for item in history if isinstance(item, dict) and item.get("uuid") == uuid]
    else:
        intent = release.decrypt_evidence(f"{prefix}-submitting.json", "encrypted_intent")
        started = datetime.fromisoformat(intent["created_at"])
        candidates = [
            item
            for item in history
            if isinstance(item, dict)
            and original_request_matches(item, identity)
            and isinstance(item.get("created_at"), str)
            and portal_timestamp(item["created_at"]) >= started
        ]
    if len(candidates) != 1 or not original_request_matches(candidates[0], identity):
        raise portal.ReleaseError(
            "Cannot identify one exact original Portal request. Inspect Portal; use local record-uuid --uuid "
            "only for a confirmed original request. No submission was made."
        )
    uuid = str(UUID(candidates[0]["uuid"]))
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::add-mask::{uuid}", flush=True)
    return uuid


def record_uuid(release: GitHubRelease, manifest: dict[str, Any], args: argparse.Namespace) -> None:
    """Attach a manually confirmed original UUID after a lost POST response, without resubmission."""
    if not args.receipt or Path(args.receipt).name != args.receipt:
        raise portal.ReleaseError("Specify --receipt FILENAME for the interrupted submission.")
    config = json.loads(Path(os.environ["KITMAKER_CONFIG"]).read_text())
    base = f"https://github.com/{release.repo}/releases/download/{release.tag}"
    for project in portal.PROJECTS:
        entries = [
            item
            for item in manifest["artifacts"]
            if item["project"] == project and (not args.artifact or item["filename"] == args.artifact)
        ]
        suffix = f"-{hashlib.sha256(args.artifact.encode()).hexdigest()[:12]}" if args.artifact else ""
        for mode in ("dry-run", "publish"):
            if args.receipt != f"{project}{suffix}-{mode}.json" or not entries:
                continue
            identity = {
                "project_id": config["projects"][project],
                "payload": {
                    "project_name": project,
                    "payload": [
                        {
                            "pic": config["owner_email"],
                            "job_type": "wheel-release-job",
                            "url": portal.staged_url(base, item["filename"]),
                            "upload": mode == "publish",
                            "mirroring_strategy": "upload-both",
                        }
                        for item in entries
                    ],
                },
                "artifacts": entries,
            }
            path = release.directory / args.receipt
            prefix = release.record_prefix(path, identity)
            if f"{prefix}-submitting.json" not in release.assets:
                raise portal.ReleaseError("No matching pre-submission marker for this exact configuration.")
            uuid = recovery_uuid(release, prefix, identity, args.uuid or "")
            release.check_recovery_uuid(uuid, prefix)
            status = portal.api_request(f"status/{uuid}", os.environ["KITMAKER_API_TOKEN"])
            expected_urls = {item["url"] for item in identity["payload"]["payload"]}
            if (
                status.get("project_id") != identity["project_id"]
                or {item.get("wheel_url") for item in status.get("jobs", [])} != expected_urls
                or any(job["upload"] is not (mode == "publish") for job in status.get("jobs", []) if "upload" in job)
                or ("upload" in status and status["upload"] is not (mode == "publish"))
            ):
                raise portal.ReleaseError(
                    "UUID does not identify the expected project and all artifact URLs; inspect Portal."
                )
            release.checkpoint(path, {"identity": identity, "release_uuid": uuid})
            return
    raise portal.ReleaseError("Receipt name does not match the selected project/artifact.")


def stage(
    version: str, directory: Path, expected_sha256: str = "", *, draft: bool = True, read_only: bool = False
) -> None:
    """Attach tested assets without publishing drafts automatically."""
    release = GitHubRelease(version, directory)
    if draft and release.info and not release.info.get("draft"):
        raise portal.ReleaseError("This release is already public; use the publication retry workflow.")
    if not draft and (not release.info or release.info.get("draft")):
        raise portal.ReleaseError("A human must publish the GitHub draft before Kitmaker can run.")
    if release.info.get("immutable"):
        raise portal.ReleaseError("Mutable releases are required to attach built assets and recovery records.")
    source = directory / "manifest.json"
    (directory / MANIFEST).write_bytes(source.read_bytes())
    manifest = read_manifest(directory, version)
    if expected_sha256 and hashlib.sha256((directory / MANIFEST).read_bytes()).hexdigest() != expected_sha256:
        raise portal.ReleaseError("Prepared manifest differs from the tested build.")
    if read_only or (not draft and VERIFIED in (release.info.get("body") or "")):
        if MANIFEST not in release.assets or any(
            item["filename"] not in release.assets for item in manifest["artifacts"]
        ):
            raise portal.ReleaseError("Validation requires all original public release assets.")
        for item in [*manifest["artifacts"], {"filename": MANIFEST}]:
            if release.download(item["filename"]) != (directory / item["filename"]).read_bytes():
                raise portal.ReleaseError("Validation assets differ from the original release.")
        return
    if not release.info:
        gh(
            "api",
            "--method",
            "POST",
            f"repos/{release.repo}/releases",
            "-f",
            f"tag_name={release.tag}",
            "-f",
            f"target_commitish={manifest['commit']}",
            "-F",
            "draft=true",
            "-F",
            "prerelease=true",
            "-f",
            f"name={release.tag}",
            "-f",
            f"body={KITMAKER_MANAGED}\n\n{PENDING}",
            "-F",
            "generate_release_notes=true",
        )
        release.refresh()
    for item in [*manifest["artifacts"], {"filename": MANIFEST}]:
        name = item["filename"]
        path = directory / name
        if name in release.assets:
            if release.download(name) != path.read_bytes():
                raise portal.ReleaseError(f"Existing draft asset differs: {name}; nothing was overwritten.")
        else:
            release.upload(path)
    release.refresh()
    release.mark_pending(manifest["commit"] if draft else "")


class IndexLinks(HTMLParser):
    """Collect artifact links and recognize complete package listings."""

    links: list[str]
    anchors: list[tuple[str, str]]
    opened: set[str]
    closed: set[str]
    current_link: str | None
    current_text: list[str]
    malformed: bool

    def __init__(self) -> None:
        super().__init__()
        self.links = []
        self.anchors = []
        self.opened = set()
        self.closed = set()
        self.current_link = None
        self.current_text = []
        self.malformed = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.opened.add(tag)
        if tag == "a":
            href = dict(attrs).get("href")
            if self.current_link is not None or not href:
                self.malformed = True
            self.current_link = href
            self.current_text = []
            if href:
                self.links.append(href)

    def handle_data(self, data: str) -> None:
        if self.current_link is not None:
            self.current_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        self.closed.add(tag)
        if tag == "a":
            if self.current_link is None:
                self.malformed = True
            else:
                self.anchors.append((self.current_link, "".join(self.current_text)))
            self.current_link = None

    def get_project_filenames(self, project: str) -> set[str]:
        """Require a complete NVIDIA listing of hashed distributions for this exact package."""
        error = "Unrecognized NVIDIA package listing; cannot prove artifact absence."
        if (
            self.malformed
            or self.current_link is not None
            or not self.anchors
            or len(self.links) != len(self.anchors)
            or not {"html", "body"} <= self.opened & self.closed
        ):
            raise portal.ReleaseError(error)
        filenames = set()
        for href, text in self.anchors:
            link = urlsplit(urljoin(f"https://pypi.nvidia.com/{project}/", href))
            filename = unquote(Path(link.path).name)
            if filename.endswith(".whl") and len(filename[:-4].split("-")) in {5, 6}:
                distribution = filename.partition("-")[0]
            elif filename.endswith(".tar.gz"):
                distribution, _, version = filename[:-7].rpartition("-")
                if not version:
                    raise portal.ReleaseError(error)
            else:
                raise portal.ReleaseError(error)
            if (
                link.scheme != "https"
                or not link.netloc
                or text.strip() != filename
                or re.sub(r"[-_.]+", "-", distribution).lower() != project
                or not re.fullmatch(r"[0-9a-fA-F]{64}", parse_qs(link.fragment).get("sha256", [""])[0])
            ):
                raise portal.ReleaseError(error)
            filenames.add(filename)
        return filenames


def absent_index_metadata(url: str) -> bytes | None:
    """Distinguish confirmed HTTP 404 from transport and authorization failures."""
    response = subprocess.run(
        [
            "curl",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-time",
            "120",
            "--write-out",
            "\\n%{http_code}",
            url,
        ],
        capture_output=True,
        check=False,
    )
    body, _, status = response.stdout.rpartition(b"\n")
    if response.returncode or status not in {b"200", b"404"}:
        raise portal.ReleaseError("Could not establish artifact absence on both indexes; no new upload is allowed.")
    return body if status == b"200" else None


def verify_absent(artifact: dict[str, Any], version: str) -> None:
    """Allow a fresh single-file submission only if neither index lists that filename."""
    project, filename = artifact["project"], artifact["filename"]
    pypi = absent_index_metadata(f"https://pypi.org/pypi/{project}/{version}/json")
    if pypi is not None:
        metadata = json.loads(pypi)
        info = metadata.get("info")
        urls = metadata.get("urls")
        if (
            not isinstance(info, dict)
            or re.sub(r"[-_.]+", "-", str(info.get("name"))).lower() != project
            or info.get("version") != version
            or not isinstance(urls, list)
            or any(not isinstance(item, dict) or not isinstance(item.get("filename"), str) for item in urls)
        ):
            raise portal.ReleaseError("Malformed PyPI metadata; cannot prove artifact absence.")
        if any(item["filename"] == filename for item in urls):
            raise portal.ReleaseError("The selected artifact is already present on PyPI; do not resubmit it.")
    nvidia = absent_index_metadata(f"https://pypi.nvidia.com/{project}/")
    if nvidia is not None:
        links = IndexLinks()
        links.feed(nvidia.decode())
        links.close()
        if filename in links.get_project_filenames(project):
            raise portal.ReleaseError("The selected artifact is already present on NVIDIA's index; do not resubmit it.")


def public_get(url: str) -> bytes:
    """Read public index metadata with no Portal or GitHub authorization headers."""
    return subprocess.check_output(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-time",
            "120",
            url,
        ]
    )


def verify_indexes(manifest: dict[str, Any]) -> None:
    """Require every expected filename and checksum on both public indexes."""
    for project in portal.PROJECTS:
        metadata = json.loads(public_get(f"https://pypi.org/pypi/{project}/{manifest['version']}/json"))
        pypi = {item["filename"]: item["digests"]["sha256"] for item in metadata["urls"]}
        base = f"https://pypi.nvidia.com/{project}/"
        parser = IndexLinks()
        parser.feed(public_get(base).decode())
        links = {urlsplit(url).path.rsplit("/", 1)[-1]: urljoin(base, url) for url in parser.links}
        for item in (artifact for artifact in manifest["artifacts"] if artifact["project"] == project):
            name, checksum = item["filename"], item["sha256"]
            if pypi.get(name) != checksum or name not in links:
                raise portal.ReleaseError(f"Exact artifact is not yet present on both indexes: {name}")
            url = links[name]
            fragment_hash = parse_qs(urlsplit(url).fragment).get("sha256", [])
            if fragment_hash != [checksum] and hashlib.sha256(public_get(url)).hexdigest() != checksum:
                raise portal.ReleaseError(f"NVIDIA index checksum differs: {name}")


def verify(version: str, manifest: dict[str, Any], timeout: float) -> None:
    """Wait for index propagation and prove the customer installation path outside the checkout."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            verify_indexes(manifest)
            break
        except (portal.ReleaseError, subprocess.CalledProcessError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(15, max(0, deadline - time.monotonic())))
    install(version, [f"data-designer[slurm]=={version}"])


def verify_testpypi(version: str, directory: Path, expected_sha256: str, timeout: float) -> None:
    """Verify TestPyPI bytes and install its exact wheels with production dependencies."""
    manifest = read_manifest(directory, version)
    if expected_sha256 and hashlib.sha256((directory / MANIFEST).read_bytes()).hexdigest() != expected_sha256:
        raise portal.ReleaseError("TestPyPI manifest differs from the tested build.")
    deadline = time.monotonic() + timeout
    while True:
        try:
            requirements = []
            for project in portal.PROJECTS:
                metadata = json.loads(public_get(f"https://test.pypi.org/pypi/{project}/{version}/json"))
                files = {item["filename"]: item for item in metadata["urls"]}
                for item in (artifact for artifact in manifest["artifacts"] if artifact["project"] == project):
                    remote = files.get(item["filename"], {})
                    if remote.get("digests", {}).get("sha256") != item["sha256"]:
                        raise portal.ReleaseError(f"Exact artifact is not yet present on TestPyPI: {item['filename']}")
                    if item["filename"].endswith(".whl"):
                        url = remote["url"]
                        parsed = urlsplit(url)
                        if parsed.scheme != "https" or parsed.hostname != "test-files.pythonhosted.org":
                            raise portal.ReleaseError("Unexpected TestPyPI wheel download host.")
                        extra = "[slurm]" if project == "data-designer" else ""
                        requirements.append(f"{project}{extra} @ {url}#sha256={item['sha256']}")
            break
        except (portal.ReleaseError, subprocess.CalledProcessError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(15, max(0, deadline - time.monotonic())))
    install(version, requirements)


def install(version: str, requirements: list[str]) -> None:
    """Install without workspace sources or inherited private index/credential configuration."""
    code = (
        "import importlib.metadata as m; "
        "from data_designer.interface import DataDesigner; import data_designer.slurm; "
        f"assert all(m.version(p) == {version!r} for p in {portal.PROJECTS!r}); "
        "print('All four release packages install and import successfully')"
    )
    with tempfile.TemporaryDirectory() as directory:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("UV_", "PIP_"))
            and key
            not in {
                "GH_TOKEN",
                "GITHUB_TOKEN",
                "KITMAKER_API_TOKEN",
                "KITMAKER_STATE_SECRET",
                "PYTHONPATH",
                "VIRTUAL_ENV",
            }
        }
        extras = [argument for requirement in requirements for argument in ("--with", requirement)]
        subprocess.run(
            [
                "uv",
                "run",
                "--no-config",
                "--no-project",
                "--isolated",
                "--python",
                "3.11",
                "--default-index",
                "https://pypi.org/simple",
                *extras,
                "python",
                "-I",
                "-c",
                code,
            ],
            cwd=directory,
            env=environment,
            check=True,
        )


def check_artifacts(version: str, directory: Path) -> None:
    """Prove the exact source archives build and the exact local wheels install together."""
    (directory / MANIFEST).write_bytes((directory / "manifest.json").read_bytes())
    manifest = read_manifest(directory, version)
    with tempfile.TemporaryDirectory() as output:
        for item in manifest["artifacts"]:
            if item["filename"].endswith(".tar.gz"):
                subprocess.run(
                    ["uv", "build", "--wheel", str(directory / item["filename"]), "--out-dir", output], check=True
                )
                wheel = Path(output) / item["filename"].replace(".tar.gz", "-py3-none-any.whl")
                if portal.artifact_metadata(wheel) != (item["project"], version):
                    raise portal.ReleaseError(f"Source archive builds incorrect metadata: {item['filename']}")
    requirements = [
        f"{item['project']}{'[slurm]' if item['project'] == 'data-designer' else ''} @ {(directory / item['filename']).as_uri()}"
        for item in manifest["artifacts"]
        if item["filename"].endswith(".whl")
    ]
    install(version, requirements)


def stable_version_key(version: str) -> tuple[int, ...] | None:
    """Compare supported stable versions numerically, with post0 newer than its base."""
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(?:\.post(\d+))?", version)
    if not match:
        return None
    return (*map(int, match.groups()[:3]), int(match[4] is not None), int(match[4] or 0))


def finish(release: GitHubRelease, version: str) -> None:
    """Promote only a verified release, retaining generated and manually edited notes."""
    release.refresh()
    body = release.info.get("body", "").replace(PENDING, "").lstrip()
    if VERIFIED not in body:
        body = body.rstrip() + "\n\n" + VERIFIED
    notes = release.directory / "release-notes.md"
    notes.write_text(body)
    is_prerelease = prerelease(version)
    pages = json.loads(gh("api", "--paginate", "--slurp", f"repos/{release.repo}/releases?per_page=100") or b"[]")
    current_key = stable_version_key(version)
    promote = current_key is not None and not any(
        candidate > current_key
        for page in pages
        for item in page
        if not item.get("draft")
        and (not item.get("prerelease") or VERIFIED in (item.get("body") or ""))
        and (candidate := stable_version_key(item["tag_name"])) is not None
    )
    gh(
        "release",
        "edit",
        release.tag,
        "--repo",
        release.repo,
        "--notes-file",
        str(notes),
        f"--prerelease={str(is_prerelease).lower()}",
        f"--latest={str(promote).lower()}",
    )

    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a") as stream:
            stream.write(f"latest={str(promote).lower()}\n")


def main(argv: list[str] | None = None) -> int:
    """Expose release stages that each have one explicit publication responsibility."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=[
            "resolve",
            "authorize-seal",
            "seal-artifacts",
            "reuse",
            "check-access",
            "discover-projects",
            "probe-ferry",
            "preflight",
            "check-artifacts",
            "verify-testpypi",
            "stage",
            "validate",
            "publish",
            "verify",
            "finish",
            "promote",
            "record-uuid",
        ],
    )
    parser.add_argument("version", nargs="?")
    parser.add_argument("--artifact", help="Recovery: only this exact missing filename")
    parser.add_argument("--receipt", help="Recovery: local receipt path relative to the release directory")
    parser.add_argument("--uuid", help="Recovery: original UUID confirmed in Portal, never a new request")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=["prepare", "publish", "validate", "record-uuid"], default="prepare")
    parser.add_argument(
        "--publication-attempt", type=int, default=1, help="Increment only for a failed single-file recovery"
    )
    parser.add_argument("--create-seal", action="store_true", help="Seal only a fresh trusted Actions build")
    parser.add_argument("--read-only", action="store_true", help="Authorize without changing draft metadata")
    parser.add_argument("--source-ref", default="", help="Source branch; defaults to the draft's target or main")
    parser.add_argument("--manifest-sha256", default="", help="Expected manifest digest from the tested Actions build")
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument(
        "--validation-attempt", type=int, default=1, help="Increment only to retry terminal validation failures"
    )
    args = parser.parse_args(argv)
    try:
        if args.operation == "probe-ferry":
            probe_ferry()
            return 0
        if (
            not VERSION.fullmatch(args.version or "")
            or not 0 < args.timeout < float("inf")
            or args.validation_attempt < 1
            or args.publication_attempt < 1
        ):
            raise portal.ReleaseError("Use an unprefixed public package version and a positive finite timeout.")
        if args.publication_attempt > 1 and not args.artifact:
            raise portal.ReleaseError("A new publication attempt requires one exact missing --artifact.")
        directory = (args.output_dir or portal.ROOT / "dist" / "kitmaker" / args.version).resolve()
        if args.operation == "resolve":
            resolve(args.version, args.mode, args.source_ref, read_only=args.read_only)
        elif args.operation == "authorize-seal":
            release = GitHubRelease(args.version, directory)
            resolve(
                args.version, "prepare" if release.info.get("draft") else "publish", args.source_ref, read_only=True
            )
        elif args.operation == "seal-artifacts":
            release = GitHubRelease(args.version, directory)
            manifest = release.restore_artifacts(args.version, args.manifest_sha256, allow_draft=True)
            release.check_build_seal(manifest, create=args.create_seal, expected_sha256=args.manifest_sha256)
        elif args.operation == "preflight":
            check_environment("kitmaker")
            resolve(args.version, args.mode, args.source_ref, read_only=True)
            check_access()
            release = GitHubRelease(args.version, directory)
            if bool(args.manifest_sha256) != (MANIFEST in release.assets):
                raise portal.ReleaseError(
                    "Prepared manifest appeared or disappeared after resolution; restart the run."
                )
            if args.manifest_sha256:
                directory.mkdir(parents=True, exist_ok=True)
                (directory / MANIFEST).write_bytes(release.download(MANIFEST))
                manifest = read_manifest(directory, args.version, check_files=False)
                release.check_build_seal(manifest, expected_sha256=args.manifest_sha256)
        elif args.operation == "reuse":
            reuse(args.version, directory)
        elif args.operation == "discover-projects":
            config = discover_projects()
            portal.save_json(Path(os.environ["KITMAKER_CONFIG"]), config)
            print("Discovered and verified all four Kitmaker projects and their human owner.")
        elif args.operation == "check-access":
            check_access()
        elif args.operation == "check-artifacts":
            check_artifacts(args.version, directory)
        elif args.operation == "verify-testpypi":
            verify_testpypi(args.version, directory, args.manifest_sha256, min(args.timeout, 1200))
        elif args.operation == "stage":
            stage(
                args.version,
                directory,
                args.manifest_sha256,
                draft=args.mode == "prepare",
                read_only=args.mode == "validate",
            )
        else:
            release = GitHubRelease(args.version, directory, args.validation_attempt, args.publication_attempt)
            manifest = release.restore_artifacts(args.version, args.manifest_sha256)
            if release.info.get("immutable"):
                raise portal.ReleaseError(
                    "Mutable releases are required for submission evidence and documentation assets."
                )
            if args.operation in {"validate", "publish", "record-uuid"}:
                release.check_build_seal(manifest)
                config = json.loads(Path(os.environ["KITMAKER_CONFIG"]).read_text())
                token = os.environ["KITMAKER_API_TOKEN"]
                base = f"https://github.com/{release.repo}/releases/download/{release.tag}"
                if args.operation == "record-uuid":
                    record_uuid(release, manifest, args)
                else:
                    for upload in [False, True] if args.operation == "publish" else [False]:
                        portal.release(
                            args.version,
                            directory,
                            config,
                            base,
                            token,
                            upload=upload,
                            filename=args.artifact,
                            timeout=args.timeout,
                            checkpoint=release.checkpoint,
                            restore=release.restore,
                        )
            else:
                if args.operation == "promote":
                    # Actions runs executable installation checks in a preceding read-only job.
                    verify_indexes(manifest)
                else:
                    verify(args.version, manifest, min(args.timeout, 1200))
                if args.operation in {"finish", "promote"}:
                    finish(release, args.version)
        return 0
    except (portal.ReleaseError, OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        error = str(exc)
        for name in ("KITMAKER_API_TOKEN", "KITMAKER_STATE_SECRET", "GH_TOKEN", "GITHUB_TOKEN"):
            if value := os.environ.get(name):
                error = error.replace(value, "<redacted>")
        print(f"Release error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
