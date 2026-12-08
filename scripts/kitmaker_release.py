# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

"""Prepare DataDesigner artifacts and release the same files through Kitmaker Portal."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from datetime import UTC
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit
from uuid import UUID
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
API = "https://kitmaker-portal.nvidia.com/api/v0"
FERRY_API = "http://127.0.0.1:8888/kitmaker-portal/api/v0"
PROJECTS = ("data-designer-config", "data-designer-engine", "data-designer", "data-designer-slurm")
REJECTED_HTTP_STATUSES = {400, 401, 403, 404, 422}
CURL_STATUS = "%{stderr}\\nKITMAKER_HTTP_STATUS:%{http_code}\\nKITMAKER_RETRY_AFTER:%header{retry-after}\\n"
CURL_STATUS_PATTERN = re.compile(r"\nKITMAKER_HTTP_STATUS:(\d{3})(?:\nKITMAKER_RETRY_AFTER:([^\n]*))?\n?$")


class ReleaseError(Exception):
    """An actionable preparation, validation, or Portal error."""


class PortalHTTPError(ReleaseError):
    """A failed Portal request with a confirmed HTTP status, if available."""

    http_status: int
    retry_after: str | None

    def __init__(self, message: str, http_status: int, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.retry_after = retry_after


class RequestRejected(PortalHTTPError):
    """A documented client error confirming that Portal did not accept a POST."""


def validate_token(token: str) -> None:
    """Reject missing or unsafe credentials before persisting any submission intent."""
    if not token or any(character in token for character in '\r\n"\\'):
        raise ReleaseError("Set KITMAKER_API_TOKEN to the Portal service-account token.")


def run(command: list[str], root: Path = ROOT) -> str:
    """Run a local preparation command and return its output."""
    return subprocess.check_output(command, cwd=root, text=True).strip()


def artifact_metadata(path: Path) -> tuple[str, str]:
    """Read a wheel or sdist's declared distribution name and version."""
    if path.name.endswith(".whl"):
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
            if len(members) != 1:
                raise ReleaseError(f"Expected one METADATA file in {path.name}")
            raw = archive.read(members[0])
    else:
        with tarfile.open(path) as archive:
            members = [
                member for member in archive if member.name.count("/") == 1 and member.name.endswith("/PKG-INFO")
            ]
            if len(members) != 1 or (stream := archive.extractfile(members[0])) is None:
                raise ReleaseError(f"Expected one top-level PKG-INFO in {path.name}")
            raw = stream.read()
    metadata = BytesParser().parsebytes(raw)
    name = re.sub(r"[-_.]+", "-", metadata.get("Name", "")).lower()
    return name, metadata.get("Version", "")


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Persist release evidence atomically."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(version: str, directory: Path, *, allow_branch: bool, root: Path = ROOT) -> None:
    """Test and build a clean revision, retaining artifacts and checksums for staging."""
    if (directory / "manifest.json").exists():
        raise ReleaseError(f"Already prepared: {directory}. Reuse those files; do not rebuild a staged release.")
    if run(["git", "status", "--porcelain"], root):
        raise ReleaseError("Commit or stash working-directory changes before preparing a release.")
    if not allow_branch and run(["git", "branch", "--show-current"], root) != "main":
        raise ReleaseError("Prepare on main, or pass --allow-branch for validation of a release branch.")
    commit = run(["git", "rev-parse", "HEAD"], root)
    tag = f"v{version}"
    existing = run(["git", "tag", "--list", tag], root)
    if existing and run(["git", "rev-parse", f"{tag}^{{commit}}"], root) != commit:
        raise ReleaseError(f"{tag} points at another commit. Release tags must not be moved.")
    subprocess.run(["make", "test"], cwd=root, check=True)
    if run(["git", "status", "--porcelain"], root) or run(["git", "rev-parse", "HEAD"], root) != commit:
        raise ReleaseError("Source revision changed during tests. Restore a clean checkout and prepare again.")
    if not existing:
        run(["git", "tag", tag], root)
    directory.mkdir(parents=True, exist_ok=True)
    for project in PROJECTS:
        subprocess.run(
            ["uv", "build", "--out-dir", str(directory), str(root / "packages" / project)], cwd=root, check=True
        )
    artifacts = []
    for project in PROJECTS:
        prefix = project.replace("-", "_")
        for filename in (f"{prefix}-{version}-py3-none-any.whl", f"{prefix}-{version}.tar.gz"):
            path = directory / filename
            if not path.is_file() or artifact_metadata(path) != (project, version):
                raise ReleaseError(f"Missing artifact or incorrect metadata: {filename}")
            artifacts.append(
                {"project": project, "filename": filename, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            )
    subprocess.run(
        [
            "uv",
            "run",
            "--with",
            "twine",
            "python",
            "-m",
            "twine",
            "check",
            *[str(directory / a["filename"]) for a in artifacts],
        ],
        cwd=root,
        check=True,
    )
    save_json(directory / "manifest.json", {"version": version, "commit": commit, "artifacts": artifacts})
    print(f"Prepared {len(artifacts)} artifacts in {directory}")
    print("Install/test these exact wheels and rebuild the sdists before release approval.")
    print("Upload only the .whl and .tar.gz files to an immutable Artifactory path or public GitHub release.")
    print(f"Local tag {tag} has not been pushed. Keep manifest.json and Portal receipts locally.")


def staged_url(base_url: str, filename: str) -> str:
    """Require the direct artifact sources supported by Kitmaker."""
    url = f"{base_url.rstrip('/')}/{quote(filename)}"
    parts = urlsplit(url)
    github = parts.hostname == "github.com" and re.fullmatch(r"/[^/]+/[^/]+/releases/download/[^/]+/[^/]+", parts.path)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or (not github and "/artifactory/" not in parts.path)
        or unquote(parts.path.rsplit("/", 1)[-1]) != filename
    ):
        raise ReleaseError(
            "Use an HTTPS Artifactory /artifactory/ path or a public GitHub releases/download/<tag> path."
        )
    return url


def ferry_identity() -> str:
    """Mint a fresh token so long-running Portal operations can keep polling."""
    endpoint = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
    credential = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
    if not endpoint.startswith("https://") or not credential or "\r" in credential or "\n" in credential:
        raise ReleaseError("Ferry requires a GitHub Actions job with id-token: write.")
    separator = "&" if "?" in endpoint else "?"
    result = subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--max-time",
            "20",
            "--header",
            "@-",
            "--write-out",
            CURL_STATUS,
            f"{endpoint}{separator}audience=charon.nvidia.com",
        ],
        input=f"Authorization: Bearer {credential}\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        match = CURL_STATUS_PATTERN.search(result.stderr)
        status = int(match[1]) if match and result.returncode == 22 else 0
        raise PortalHTTPError("Could not mint a GitHub OIDC token for Ferry.", status, match[2] if match else None)
    try:
        token = json.loads(result.stdout)["value"]
    except (ValueError, KeyError, TypeError):
        raise ReleaseError("GitHub returned an invalid OIDC token for Ferry.") from None
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", token):
        raise ReleaseError("GitHub returned an invalid OIDC token for Ferry.")
    return token


def api_request(
    path: str,
    token: str | None,
    payload: dict[str, Any] | None = None,
    *,
    method: str | None = None,
    before_send: Callable[[], None] | None = None,
    expected_error: tuple[int, str | None] | None = None,
) -> dict[str, Any]:
    """Call Portal without exposing credentials in process arguments or release records."""
    if token is not None:
        validate_token(token)
    if path.startswith("status/") and os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::add-mask::{path.rsplit('/', 1)[-1]}", flush=True)
    command = [
        "curl",
        "--fail-with-body",
        "--silent",
        "--show-error",
        "--max-time",
        "60",
        "--header",
        "@-",
        "--write-out",
        CURL_STATUS,
    ]
    if expected_error is not None:
        command.insert(1, "--disable")
    headers = "Content-Type: application/json\n"
    if token is not None:
        headers = f"Authorization: Bearer {token}\n{headers}"
    base_url = API
    oidc = ""
    if os.environ.get("KITMAKER_FERRY") == "true":
        oidc = ferry_identity()
        headers += f"X-Charon-GHA-Token: {oidc}\n"
        base_url = FERRY_API
        command += ["--noproxy", "127.0.0.1"]
    if payload is not None:
        command += ["--request", "POST", "--data-binary", json.dumps(payload)]
    elif method is not None:
        command += ["--request", method]
    if before_send is not None:
        before_send()
    result = subprocess.run(
        [*command, f"{base_url}/{path}"],
        input=headers,
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout.replace(token, "<redacted>") if token else result.stdout
    if oidc:
        output = output.replace(oidc, "<redacted>")
    match = CURL_STATUS_PATTERN.search(result.stderr)
    http_status = int(match[1]) if match else 0
    if expected_error is not None:
        expected_status, expected_detail = expected_error
        if result.returncode != 22 or http_status != expected_status:
            raise ReleaseError(
                f"Ferry probe expected HTTP {expected_status} for {method or 'GET'} /{path}. "
                f"Received HTTP {http_status or 'unknown'} (curl exit {result.returncode})."
            )
        if expected_detail is not None:
            try:
                response = json.loads(output)
            except ValueError:
                response = None
            if response != {"detail": expected_detail}:
                raise ReleaseError(f"Ferry probe received an unexpected HTTP {http_status} response for /{path}.")
        return {}
    if result.returncode:
        stderr = result.stderr[: match.start()] if match else result.stderr
        details = stderr if os.environ.get("GITHUB_ACTIONS") == "true" else stderr + output
        if token:
            details = details.replace(token, "<redacted>")
        if oidc:
            details = details.replace(oidc, "<redacted>")
        message = f"Portal request failed (HTTP {http_status or 'unknown'}): {details}"
        if payload is not None and result.returncode == 22 and http_status in REJECTED_HTTP_STATUSES:
            raise RequestRejected(message, http_status)
        raise PortalHTTPError(message, http_status if result.returncode == 22 else 0, match[2] if match else None)
    response = json.loads(output)
    if payload is None and isinstance(response, list):
        if path == "projects":
            return {"projects": response}
        if re.fullmatch(r"projects/\d+/releases", path):
            return {"releases": response}
    if not isinstance(response, dict):
        raise ReleaseError("Portal returned an unexpected response; inspect the release in Portal before retrying.")
    return response


def verify_staged_artifact(url: str, sha256: str) -> None:
    """Compare the staged bytes, optionally using a separate Artifactory read token."""
    command = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--max-time",
        "120",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
    ]
    options: dict[str, Any] = {"capture_output": True, "check": False}
    artifact_token = os.environ.get("ARTIFACTORY_TOKEN", "")
    source = urlsplit(url)
    if artifact_token and source.hostname != "github.com" and "/artifactory/" in source.path:
        if any(character in artifact_token for character in "\r\n"):
            raise ReleaseError("ARTIFACTORY_TOKEN contains an invalid newline.")
        command += ["--header", "@-"]
        options["input"] = f"Authorization: Bearer {artifact_token}\n".encode()
    downloaded = subprocess.run([*command, url], **options)
    if downloaded.returncode or hashlib.sha256(downloaded.stdout).hexdigest() != sha256:
        raise ReleaseError(f"Staged file is inaccessible or its SHA-256 differs: {url}")


def retry_delay(retry_after: str | None, backoff: float) -> float:
    """Use the Retry-After delay or date when the server provides one."""
    if not retry_after:
        return backoff
    if re.fullmatch("[0-9]+", retry_after):
        return float(retry_after)
    try:
        retry_at = parsedate_to_datetime(retry_after)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(0, retry_at.timestamp() - time.time())
    except (ValueError, OverflowError):
        return backoff


def wait_for_release(
    uuid: str, token: str, receipt_path: Path, receipt: dict[str, Any], timeout: float, interval: float
) -> None:
    """Poll a saved UUID without resubmitting, including across unknown intermediate states."""
    deadline = time.monotonic() + timeout
    retries = 0
    while time.monotonic() < deadline:
        try:
            response = api_request(f"status/{uuid}", token)
        except PortalHTTPError as exc:
            transient = exc.http_status in {0, 408, 429} or 500 <= exc.http_status < 600
            if not transient or retries == 3:
                raise
            retries += 1
            delay = retry_delay(exc.retry_after, 2**retries) if exc.http_status == 429 else 2**retries
            print("Temporary Kitmaker status request failure. Retrying the status check.", flush=True)
            time.sleep(min(delay, max(0, deadline - time.monotonic())))
            continue
        retries = 0
        receipt["response"] = response
        portal_status = response.get("status", "unknown")
        jobs = response.get("jobs", [])
        successful = (
            portal_status == "completed"
            and len(jobs) == len(receipt["identity"]["artifacts"])
            and all(job.get("status") in {"completed", "success"} for job in jobs)
        )
        failed = portal_status == "failed" or any(
            job.get("status") in {"failed", "canceled", "cancelled"} for job in jobs
        )
        receipt["status"] = (
            "failed"
            if failed
            else "completed"
            if successful
            else "verifying"
            if portal_status == "completed"
            else portal_status
        )
        save_json(receipt_path, receipt)
        print(
            f"{uuid}: {receipt['status']} ({', '.join(str(job.get('status', 'unknown')) for job in jobs)})", flush=True
        )
        if failed:
            raise ReleaseError(
                f"Release failed; inspect {receipt_path} and BOTH indexes. Retry only genuinely missing files "
                "using --artifact after a new dry run. Never replay the full batch or repair with Twine."
            )
        if successful:
            return
        time.sleep(min(interval, max(0, deadline - time.monotonic())))
    raise ReleaseError(f"Polling timed out; remote work may continue. Rerun the same command to resume {uuid}.")


def is_terminal(response: dict[str, Any]) -> bool:
    """Require a terminal batch and no artifact job that can still publish."""
    jobs = response.get("jobs")
    return (
        response.get("status") in {"completed", "failed"}
        and isinstance(jobs, list)
        and bool(jobs)
        and all(
            isinstance(job, dict)
            and job.get("status") in {"completed", "success", "failed", "canceled", "cancelled", "skipped"}
            for job in jobs
        )
    )


def guard_local_publication(directory: Path, path: Path, identity: dict[str, Any], token: str) -> None:
    """Do not let another receipt name bypass an unresolved upload for this project."""
    for other in directory.glob("*-publish*.json"):
        if other == path or other.name.startswith("kitmaker-"):
            continue
        receipt = json.loads(other.read_text())
        if receipt["identity"]["payload"]["project_name"] != identity["payload"]["project_name"]:
            continue
        if (
            not receipt.get("release_uuid")
            and receipt.get("status") == "rejected"
            and receipt.get("http_status") in REJECTED_HTTP_STATUSES
        ):
            continue
        uuid = receipt.get("release_uuid")
        if not uuid:
            raise ReleaseError(f"An earlier publication outcome is unknown: {other}. Recover its original UUID first.")
        if not is_terminal(api_request(f"status/{uuid}", token)):
            raise ReleaseError(f"An earlier publication is still running: {other}. Resume its original UUID first.")
        if path.name == f"{identity['payload']['project_name']}-publish.json":
            raise ReleaseError(
                "A prior upload exists for this project. Inspect both indexes and retry only missing artifacts."
            )


def release(
    version: str,
    directory: Path,
    config: dict[str, Any],
    base_url: str,
    token: str,
    *,
    upload: bool,
    project: str | None = None,
    filename: str | None = None,
    timeout: float = 7200,
    interval: float = 15,
    checkpoint: Callable[[Path, dict[str, Any]], None] | None = None,
    restore: Callable[[Path, dict[str, Any]], dict[str, Any] | None] | None = None,
) -> None:
    """Validate or publish prepared artifacts, resuming existing UUIDs instead of repeating POSTs."""
    validate_token(token)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != version:
        raise ReleaseError("Prepared version differs from the requested version.")
    owner = config.get("owner_email", "")
    if not isinstance(owner, str) or not re.fullmatch(r"[^\s@]+@nvidia\.com", owner):
        raise ReleaseError("owner_email must be the human Portal project owner's NVIDIA email.")
    artifacts = manifest["artifacts"]
    expected = {
        (p, f"{p.replace('-', '_')}-{version}{suffix}") for p in PROJECTS for suffix in ("-py3-none-any.whl", ".tar.gz")
    }
    if len(artifacts) != len(expected) or {(a["project"], a["filename"]) for a in artifacts} != expected:
        raise ReleaseError("The manifest must contain one wheel and one sdist for each of the four projects.")
    selected = [
        a for a in artifacts if (not project or a["project"] == project) and (not filename or a["filename"] == filename)
    ]
    if not selected:
        raise ReleaseError("No prepared artifacts match the selected project/filename.")
    requests = []
    for name in PROJECTS:
        entries = [a for a in selected if a["project"] == name]
        if not entries:
            continue
        project_id = config.get("projects", {}).get(name)
        if type(project_id) is not int or project_id <= 0:
            raise ReleaseError(f"Set a positive numeric Portal project ID for {name} in the config.")
        payload = {"project_name": name, "payload": []}
        for artifact in entries:
            path = directory / artifact["filename"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
                raise ReleaseError(f"Prepared artifact changed: {path}. Do not replace staged artifacts.")
            url = staged_url(base_url, artifact["filename"])
            verify_staged_artifact(url, artifact["sha256"])
            payload["payload"].append(
                {
                    "pic": owner,
                    "job_type": "wheel-release-job",
                    "url": url,
                    "upload": upload,
                    "mirroring_strategy": "upload-both",
                }
            )
        identity = {"project_id": project_id, "payload": payload, "artifacts": entries}
        suffix = f"-{hashlib.sha256(filename.encode()).hexdigest()[:12]}" if filename else ""
        dry_path = directory / f"{name}{suffix}-dry-run.json"
        publish_path = directory / f"{name}{suffix}-publish.json"
        if upload:
            dry = json.loads(dry_path.read_text(encoding="utf-8")) if dry_path.exists() else {}
            dry_identity = json.loads(json.dumps(identity))
            for item in dry_identity["payload"]["payload"]:
                item["upload"] = False
            if dry.get("status") != "completed" or dry.get("identity") != dry_identity:
                raise ReleaseError(f"Run --dry-run for these exact files, URLs and config first: {name}")
        requests.append((project_id, identity, publish_path if upload else dry_path))

    def record_intent(path: Path, receipt: dict[str, Any]) -> None:
        # An exclusive record prevents an interrupted POST from being blindly replayed.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
        if checkpoint is not None:
            checkpoint(path, receipt)

    for project_id, identity, path in requests:
        if restore is not None:
            restored = restore(path, identity)
            if restored is not None:
                save_json(path, restored)
        if path.exists():
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if (
                not receipt.get("release_uuid")
                and receipt.get("status") == "rejected"
                and receipt.get("http_status") in REJECTED_HTTP_STATUSES
            ):
                path.replace(path.with_name(f"{path.stem}-rejected-{time.time_ns()}.json"))
        if path.exists():
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if (
                not upload
                and receipt.get("release_uuid")
                and receipt.get("status") in {"failed", "completed"}
                and (receipt.get("identity") != identity or receipt.get("status") == "failed")
            ):
                path.replace(path.with_name(f"{path.stem}-{receipt['release_uuid']}.json"))
        if path.exists():
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if receipt.get("identity") != identity:
                raise ReleaseError(
                    f"Request changed since {path} was created. Restore the original files, URLs and config."
                )
            uuid = receipt.get("release_uuid")
            if not uuid:
                raise ReleaseError(f"Submission outcome unknown: {path}. Check Portal before any new submission.")
            if receipt.get("status") == "failed":
                raise ReleaseError(
                    f"Prior release failed: {path}. Check both indexes and use --artifact for missing files only."
                )
            if receipt.get("status") == "completed":
                print(f"Already completed: {path.name} ({uuid})")
                continue
        else:
            if upload:
                guard_local_publication(directory, path, identity, token)
            receipt = {"identity": identity, "status": "submitting"}
            try:
                response = api_request(
                    f"projects/{project_id}/releases",
                    token,
                    identity["payload"],
                    before_send=partial(record_intent, path, receipt),
                )
            except RequestRejected as exc:
                receipt.update(status="rejected", http_status=exc.http_status)
                save_json(path, receipt)
                if checkpoint is not None:
                    checkpoint(path, receipt)
                raise
            uuid = str(UUID(response["release_uuid"]))
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::add-mask::{uuid}", flush=True)
            receipt.update(release_uuid=uuid, status="pending", submission=response)
            save_json(path, receipt)
            if checkpoint is not None:
                checkpoint(path, receipt)
            print(f"Saved release UUID {uuid} to {path}", flush=True)
        wait_for_release(uuid, token, path, receipt, timeout, interval)
    if upload:
        print(
            f"Portal completed. Verify exact files on PyPI AND pypi.nvidia.com, then clean-install data-designer[slurm]=={version}."
        )
        if checkpoint is None:
            print(f"After live validation, push v{version} and create the GitHub release as usual.")


def main(argv: list[str] | None = None) -> int:
    """Expose preparation, Portal dry runs, publication and read-only status checks."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Prepare -> stage artifacts -> --dry-run -> publish. Publication never rebuilds or pushes tags. "
            "Use ARTIFACTORY_TOKEN for staging paths that require a separate read credential."
        ),
    )
    parser.add_argument("version", nargs="?", help="Release version, e.g. 1.0.1 or 1.1.0rc1")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--prepare", action="store_true", help="Run tests, create/reuse a local tag, build and validate all eight files"
    )
    modes.add_argument("--dry-run", action="store_true", help="Run and wait for Portal checks without publishing")
    modes.add_argument("--status", metavar="UUID", help="Print the current status of an existing release UUID")
    parser.add_argument("--allow-branch", action="store_true", help="Allow preparation outside main")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("KITMAKER_CONFIG", ROOT / ".kitmaker-projects.json")),
        help="Project IDs and human owner; copy scripts/kitmaker-projects.example.json",
    )
    parser.add_argument(
        "--artifact-base-url",
        default=os.environ.get("KITMAKER_ARTIFACT_BASE_URL", ""),
        help="Immutable staging directory URL (also KITMAKER_ARTIFACT_BASE_URL)",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Prepared artifact/receipt directory; default dist/kitmaker/<version>"
    )
    parser.add_argument("--package", choices=PROJECTS, help="Operate on only this project's artifacts")
    parser.add_argument(
        "--artifact", help="Recovery: operate on only this exact missing filename, after inspecting both indexes"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=7200,
        help="Polling deadline per project in seconds (remote work is not cancelled)",
    )
    parser.add_argument("--poll-interval", type=float, default=15, help="Seconds between status checks")
    args = parser.parse_args(argv)
    try:
        token = os.environ.get("KITMAKER_API_TOKEN", "")
        if args.status:
            uuid = str(UUID(args.status))
            print(json.dumps(api_request(f"status/{uuid}", token), indent=2))
            return 0
        if not args.version or not re.fullmatch(r"\d+\.\d+\.\d+(?:(?:a|b|rc|\.post|\.dev)\d+)?", args.version):
            raise ReleaseError(
                "Supply a public PEP 440 version such as 1.0.1 or 1.1.0rc1 (without a v prefix or local suffix)."
            )
        if not all(math.isfinite(value) and value > 0 for value in (args.timeout, args.poll_interval)):
            raise ReleaseError("--timeout and --poll-interval must be positive finite numbers.")
        directory = (args.output_dir or ROOT / "dist" / "kitmaker" / args.version).resolve()
        if args.prepare:
            prepare(args.version, directory, allow_branch=args.allow_branch)
        else:
            if not token:
                raise ReleaseError("Set KITMAKER_API_TOKEN to the Portal service-account token.")
            if not args.artifact_base_url:
                raise ReleaseError(
                    "Set KITMAKER_ARTIFACT_BASE_URL or --artifact-base-url to the uploaded release directory."
                )
            config = json.loads(args.config.read_text(encoding="utf-8"))
            release(
                args.version,
                directory,
                config,
                args.artifact_base_url,
                token,
                upload=not args.dry_run,
                project=args.package,
                filename=args.artifact,
                timeout=args.timeout,
                interval=args.poll_interval,
            )
    except (
        ReleaseError,
        OSError,
        ValueError,
        KeyError,
        BadZipFile,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as exc:
        print(
            f"Release error: {str(exc).replace(os.environ.get('KITMAKER_API_TOKEN') or chr(0), '<redacted>')}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
