# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).parents[4]
MANAGED = "<!-- data-designer-publisher: kitmaker -->"
VERIFIED = "<!-- kitmaker-publication-verified -->"
PENDING = "<!-- kitmaker-publication-pending -->"


@pytest.fixture
def guard() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fern_release_guard", ROOT / "fern/scripts/fern-release-guard.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "problem",
    [
        "none",
        "older",
        "draft",
        "prerelease",
        "pending",
        "unverified",
        "legacy",
        "malformed_body",
        "invalid_json",
        "api_error",
    ],
)
def test_only_current_verified_stable_release_can_change_default_docs(
    problem: str, guard: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    latest: dict[str, Any] = {"tag_name": "v1.3.0", "draft": False, "prerelease": False, "body": MANAGED + VERIFIED}
    if problem in {"draft", "prerelease"}:
        latest[problem] = True
    elif problem == "pending":
        latest["body"] += PENDING
    elif problem == "unverified":
        latest["body"] = MANAGED
    elif problem == "malformed_body":
        latest["body"] = {}
    elif problem == "legacy":
        latest["body"] = "Legacy release notes"

    def response(command: list[str], **kwargs: Any) -> bytes:
        assert command[:2] == ["gh", "api"]
        assert command[2].endswith("/releases/latest")
        if problem == "api_error":
            raise subprocess.CalledProcessError(1, command)
        return b"not json" if problem == "invalid_json" else json.dumps(latest).encode()

    monkeypatch.setattr(guard.subprocess, "check_output", response)
    tag = "v1.2.3" if problem == "older" else "v1.3.0"
    assert guard.main(["--release-tag", tag]) == (0 if problem in {"none", "legacy"} else 1)


def test_delayed_or_rerun_old_docs_cannot_replace_a_newer_snapshot(
    guard: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    latest = {"tag_name": "v1.3.0", "draft": False, "prerelease": False, "body": MANAGED + VERIFIED}
    monkeypatch.setattr(guard.subprocess, "check_output", lambda *args, **kwargs: json.dumps(latest).encode())
    snapshot = tmp_path / "latest.txt"
    for tag in ("v1.3.0", "v1.2.3", "v1.2.3"):
        if guard.main(["--release-tag", tag]) == 0:
            snapshot.write_text(tag)
    assert snapshot.read_text() == "v1.3.0"
