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
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urljoin, urlsplit
from uuid import UUID

import kitmaker_release as portal
from cryptography.fernet import Fernet, InvalidToken

MANIFEST = "kitmaker-manifest.json"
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

    def __init__(self, version: str, directory: Path, validation_attempt: int = 1) -> None:
        self.repo = repository()
        self.tag = f"v{version}"
        self.directory = directory
        self.info = {}
        self.assets = set()
        self.validation_attempt = validation_attempt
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
        portal.save_json(self.directory / "manifest.json", manifest)
        return manifest

    def record_prefix(self, path: Path, identity: dict[str, Any]) -> str:
        """Bind public evidence to the exact request without exposing its owner or payload."""
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        attempt = f"-validation-{self.validation_attempt}" if path.stem.endswith("dry-run") else ""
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
            .encrypt(json.dumps({"uuid": uuid, "digest": prefix.rsplit("-", 1)[-1]}).encode())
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
                    json.dumps({"digest": record["request_digest"], "http_status": receipt["http_status"]}).encode()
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
            expected = re.sub(r"-(?:accepted|rejected)\.json$", "", name).rsplit("-", 1)[-1]
            if record["request_digest"] != expected:
                raise portal.ReleaseError("Recovery record digest differs from its filename.")
            decoded = json.loads(self.cipher().decrypt(record[field].encode()))
            if decoded["digest"] != expected:
                raise portal.ReleaseError("Encrypted evidence belongs to a different release request.")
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
            rf"kitmaker-{project}(?:-[0-9a-f]{{12}})?-publish(?:-retry-\d+)?-[0-9a-f]{{64}}-submitting\.json"
        )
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
            if not portal.is_terminal(portal.api_request(f"status/{uuid}", os.environ["KITMAKER_API_TOKEN"])):
                raise portal.ReleaseError("An earlier publication is still running; resume its original UUID first.")
            if path.name == f"{identity['payload']['project_name']}-publish.json" or name.startswith(
                f"kitmaker-{path.stem}-"
            ):
                raise portal.ReleaseError(
                    "Publication inputs changed; inspect both indexes and retry only missing artifacts."
                )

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
        return None


def check_environment(name: str) -> None:
    """Ensure publication will not unexpectedly wait for a second human approval."""
    value = json.loads(gh("api", f"repos/{repository()}/environments/{name}") or b"{}")
    if any(rule.get("type") in {"required_reviewers", "wait_timer"} for rule in value.get("protection_rules", [])):
        raise portal.ReleaseError(
            f"Remove reviewers/wait timers from {name}; publishing the GitHub draft is the approval."
        )


def prerelease(version: str) -> bool:
    """Distinguish experimental versions from stable/post releases."""
    return bool(re.search(r"(?:a|b|rc|\.dev)\d+", version))


def check_maintainer() -> None:
    """Authorize the initiating maintainer without sharing Portal tokens."""
    actor = os.environ.get("GITHUB_ACTOR", "")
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
        for path in (".github/workflows/release.yml", ".github/workflows/kitmaker.yml"):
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


def resolve(version: str, mode: str = "prepare", source_ref: str = "") -> None:
    """Resolve a frozen snapshot; publishing the draft creates its tag and authorizes PyPI publication."""
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("GITHUB_REF") != "refs/heads/main":
        raise portal.ReleaseError("Dispatch the release workflow from main.")
    check_maintainer()
    release = GitHubRelease(version, portal.ROOT / "dist" / "kitmaker" / version)
    tag = f"v{version}"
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
    check_source(version, commit)
    if mode == "prepare":
        if release.info and not release.info.get("draft"):
            raise portal.ReleaseError("This release is already published; use retry or validate instead.")
        if release.info:
            if MANIFEST in release.assets and json.loads(release.download(MANIFEST)).get("commit") != commit:
                raise portal.ReleaseError(
                    "Prepared draft belongs to another source commit; do not retarget this version."
                )
            # Freeze before long-running builds so a human can publish safely while preparation is running.
            gh("release", "edit", tag, "--repo", release.repo, "--target", commit)
    else:
        if not release.info or release.info.get("draft"):
            raise portal.ReleaseError("Publish the reviewed GitHub draft before invoking Kitmaker.")
        if os.environ.get("GITHUB_EVENT_NAME") == "release" and os.environ.get("GITHUB_SHA") != commit:
            raise portal.ReleaseError("Release tag changed after the human publication event.")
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
    portal.api_request("projects", os.environ["KITMAKER_API_TOKEN"])
    print("Runner authenticated to Kitmaker Portal successfully.")


def check_original_request(uuid: str, identity: dict[str, Any]) -> None:
    """Verify recovery against Portal's authenticated original request, including upload mode."""
    records = portal.api_request(f"projects/{identity['project_id']}/releases", os.environ["KITMAKER_API_TOKEN"])
    history = records.get("releases")
    if not isinstance(history, list):
        raise portal.ReleaseError("Portal did not return the original release history; inspect Portal.")
    original = next((item for item in history if isinstance(item, dict) and item.get("uuid") == uuid), {})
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
        raise portal.ReleaseError("Portal's original release request does not match this recovery; inspect Portal.")
    by_url = {item.get("url"): item for item in submitted}
    for item in expected["payload"]:
        actual = by_url.get(item["url"], {})
        if (
            any(actual.get(key) != value for key, value in item.items() if key != "upload")
            or actual.get("upload", False) is not item["upload"]
        ):
            raise portal.ReleaseError(
                "UUID belongs to a different request or validation/publication mode; inspect Portal."
            )


def record_uuid(release: GitHubRelease, manifest: dict[str, Any], args: argparse.Namespace) -> None:
    """Attach a manually confirmed original UUID after a lost POST response, without resubmission."""
    if not args.receipt or Path(args.receipt).name != args.receipt or not args.uuid:
        raise portal.ReleaseError("Specify --receipt FILENAME and the original --uuid from Portal.")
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
            uuid = str(UUID(args.uuid))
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
            check_original_request(uuid, identity)
            release.checkpoint(path, {"identity": identity, "release_uuid": uuid})
            return
    raise portal.ReleaseError("Receipt name does not match the selected project/artifact.")


def stage(version: str, directory: Path, expected_sha256: str = "", *, draft: bool = True) -> None:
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
            f"prerelease={str(prerelease(version)).lower()}",
            "-f",
            f"name={release.tag}",
            "-f",
            f"body={PENDING}",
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
    body = release.info.get("body", "")
    if PENDING not in body:
        body = body.rstrip() + "\n\n" + PENDING
    notes = directory / "release-notes.md"
    notes.write_text(body)
    target = ["--target", manifest["commit"]] if draft else []
    gh("release", "edit", release.tag, "--repo", release.repo, "--notes-file", str(notes), "--latest=false", *target)


class IndexLinks(HTMLParser):
    """Collect artifact URLs from a PEP 503 index without executing its content."""

    links: list[str]

    def __init__(self) -> None:
        super().__init__()
        self.links = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a" and (href := dict(attrs).get("href")):
            self.links.append(href)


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


def finish(release: GitHubRelease, version: str) -> None:
    """Promote only a verified release, retaining generated and manually edited notes."""
    release.refresh()
    body = release.info.get("body", "").replace(PENDING, "").lstrip()
    notes = release.directory / "release-notes.md"
    notes.write_text(body)
    is_prerelease = prerelease(version)
    gh(
        "release",
        "edit",
        release.tag,
        "--repo",
        release.repo,
        "--notes-file",
        str(notes),
        f"--prerelease={str(is_prerelease).lower()}",
        f"--latest={str(not is_prerelease).lower()}",
    )


def main(argv: list[str] | None = None) -> int:
    """Expose release stages that each have one explicit publication responsibility."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=[
            "resolve",
            "reuse",
            "check-access",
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
    parser.add_argument("version")
    parser.add_argument("--artifact", help="Recovery: only this exact missing filename")
    parser.add_argument("--receipt", help="Recovery: local receipt path relative to the release directory")
    parser.add_argument("--uuid", help="Recovery: original UUID confirmed in Portal, never a new request")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=["prepare", "publish", "validate"], default="prepare")
    parser.add_argument("--source-ref", default="", help="Source branch; defaults to the draft's target or main")
    parser.add_argument("--manifest-sha256", default="", help="Expected manifest digest from the tested Actions build")
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument(
        "--validation-attempt", type=int, default=1, help="Increment only to retry terminal validation failures"
    )
    args = parser.parse_args(argv)
    try:
        if not VERSION.fullmatch(args.version) or not 0 < args.timeout < float("inf") or args.validation_attempt < 1:
            raise portal.ReleaseError("Use an unprefixed public package version and a positive finite timeout.")
        directory = (args.output_dir or portal.ROOT / "dist" / "kitmaker" / args.version).resolve()
        if args.operation == "resolve":
            resolve(args.version, args.mode, args.source_ref)
        elif args.operation == "reuse":
            reuse(args.version, directory)
        elif args.operation == "check-access":
            check_access()
        elif args.operation == "check-artifacts":
            check_artifacts(args.version, directory)
        elif args.operation == "verify-testpypi":
            verify_testpypi(args.version, directory, args.manifest_sha256, min(args.timeout, 1200))
        elif args.operation == "stage":
            stage(args.version, directory, args.manifest_sha256, draft=args.mode == "prepare")
        else:
            release = GitHubRelease(args.version, directory, args.validation_attempt)
            manifest = release.restore_artifacts(args.version, args.manifest_sha256)
            if release.info.get("immutable"):
                raise portal.ReleaseError(
                    "Mutable releases are required for submission evidence and documentation assets."
                )
            if args.operation in {"validate", "publish", "record-uuid"}:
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
