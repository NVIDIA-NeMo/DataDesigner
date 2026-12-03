# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[3]


@pytest.fixture
def github_shell(tmp_path: Path) -> tuple[dict[str, str], Path]:
    executable = tmp_path / "gh"
    log = tmp_path / "arguments.jsonl"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['ARGUMENT_LOG'], 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    executable.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "ARGUMENT_LOG": str(log),
        "GITHUB_REPOSITORY": "NVIDIA-NeMo/DataDesigner",
    }
    return environment, log


@pytest.mark.parametrize("tag", ['v1.2.3"; touch injected; #', "$(touch injected)", "`touch injected`"])
def test_tutorial_upload_uses_the_tag_as_literal_data(
    tag: str, github_shell: tuple[dict[str, str], Path], tmp_path: Path
) -> None:
    environment, log = github_shell
    workflow = yaml.safe_load((ROOT / ".github/workflows/pack-tutorials.yml").read_text())
    step = next(
        step
        for step in workflow["jobs"]["zip-and-upload"]["steps"]
        if step["name"] == "Upload zip file as release asset"
    )
    assert step["env"]["RELEASE_TAG"] == "${{ steps.get_release.outputs.tag }}"
    assert "${{" not in step["run"]
    subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={**environment, "RELEASE_TAG": tag, "ZIP_FILE_NAME": "tutorials.zip"},
        check=True,
    )
    assert json.loads(log.read_text()) == [
        "release",
        "upload",
        tag,
        "tutorials.zip",
        "--repo",
        "NVIDIA-NeMo/DataDesigner",
    ]
    assert not (tmp_path / "injected").exists()


def test_followups_receive_verified_sha_instead_of_an_ambiguous_tag(
    github_shell: tuple[dict[str, str], Path], tmp_path: Path
) -> None:
    environment, log = github_shell
    workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    dispatch = workflow["jobs"]["complete"]["steps"][-1]
    assert dispatch["env"]["RELEASE_SOURCE_SHA"] == "${{ needs.resolve.outputs.commit }}"
    sha = "a" * 40
    subprocess.run(
        ["bash", "-e", "-c", dispatch["run"]],
        cwd=tmp_path,
        env={**environment, "RELEASE_TAG": "v1.2.3", "RELEASE_SOURCE_SHA": sha, "PROMOTED_LATEST": "true"},
        check=True,
    )
    requests = {args[2]: args for args in map(json.loads, log.read_text().splitlines())}
    for name in ("build-fern-docs.yml", "pack-tutorials.yml", "health-checks.yml"):
        args = requests[name]
        assert "release_tag=v1.2.3" in args
        assert ("source_ref=" if name == "build-fern-docs.yml" else "source_sha=") + sha in args
    tutorials = yaml.safe_load((ROOT / ".github/workflows/pack-tutorials.yml").read_text())
    health = yaml.safe_load((ROOT / ".github/workflows/health-checks.yml").read_text())
    for checkout in (
        tutorials["jobs"]["build-notebooks"]["with"]["checkout_ref"],
        health["jobs"]["health-checks"]["steps"][0]["with"]["ref"],
    ):
        assert checkout.startswith("${{ inputs.source_sha ||")
        assert "format('refs/tags/{0}', inputs.release_tag)" in checkout


def test_fern_rechecks_current_release_before_default_docs_mutations() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/build-fern-docs.yml").read_text())
    assert workflow["concurrency"]["group"] == "fern-docs-website"
    jobs = workflow["jobs"]
    prepare = {step["name"]: step for step in jobs["prepare-published-release"]["steps"]}
    publish_steps = jobs["publish"]["steps"]
    publish = {step["name"]: step for step in publish_steps}
    for step, mutation in (
        (prepare["Prepare Fern release snapshot"], " sync-source "),
        (prepare["Commit published branch"], "git push"),
        (publish["Commit executed notebook snapshot"], "git push"),
        (publish["Publish Fern docs"], "generate --docs"),
    ):
        assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
        assert step["run"].index("fern-release-guard.py") < step["run"].index(mutation)
        assert '--release-tag "$RELEASE_TAG"' in step["run"]
    guard = publish["Confirm the current verified release before publishing"]
    assert publish_steps.index(guard) < publish_steps.index(publish["Checkout published branch"])
    resolve = jobs["resolve-release"]["steps"][0]["run"]
    assert "refs/tags/$EVENT_RELEASE_TAG" in resolve
    assert "refs/tags/$INPUT_RELEASE_TAG" in resolve
