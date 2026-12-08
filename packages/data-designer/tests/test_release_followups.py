# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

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
        "if sys.argv[1:3] == ['release', 'view']:\n"
        "    print(json.dumps({'tagName': os.environ['VIEW_TAG'], 'databaseId': 42}))\n"
        "elif sys.argv[1] == 'api':\n"
        "    print(os.environ['ASSET_PAGES'])\n"
        "    sys.exit(int(os.environ.get('API_EXIT', 0)))\n"
        "elif sys.argv[1:3] == ['release', 'upload']:\n"
        "    sys.exit(int(os.environ.get('UPLOAD_EXIT', 0)))\n"
    )
    executable.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "ARGUMENT_LOG": str(log),
        "GITHUB_REPOSITORY": "NVIDIA-NeMo/DataDesigner",
    }
    return environment, log


def run_tutorial_step(step: dict[str, Any], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    shell = ["bash", "-e"]
    if step.get("shell") == "bash":
        shell.extend(["-o", "pipefail"])
    return subprocess.run([*shell, "-c", step["run"]], cwd=cwd, env=env, capture_output=True, text=True)


def tutorial_asset_pages(state: str) -> str:
    # gh api --paginate streams a JSON array per page.
    unrelated = {"name": "old_data_designer_tutorial.zip", "state": "uploaded", "id": 11, "size": 2048}
    tutorial = {"name": "data_designer_tutorial.zip", "state": state, "id": 12, "size": 2048}
    return json.dumps([unrelated]) + "\n" + json.dumps([tutorial] if state else [])


@pytest.mark.parametrize(
    "tag,state,api_exit",
    [("", "uploaded", 0), ("v1.2.3", "", 0), ("$(touch injected)", "starter", 0), ("v1.2.3", "uploaded", 1)],
)
def test_skip_notebook_build_only_for_a_completed_tutorial_zip(
    tag: str, state: str, api_exit: int, github_shell: tuple[dict[str, str], Path], tmp_path: Path
) -> None:
    environment, log = github_shell
    workflow = yaml.safe_load((ROOT / ".github/workflows/pack-tutorials.yml").read_text())
    jobs = workflow["jobs"]
    check = jobs["check-release"]
    assert check["permissions"] == {"contents": "read"}
    assert "data-designer-publisher: kitmaker" in check["if"]
    build = jobs["build-notebooks"]
    assert build["needs"] == "check-release"
    assert "needs.check-release.outputs.has_tutorials == 'false'" in build["if"]
    assert set(jobs["zip-and-upload"]["needs"]) == {"check-release", "build-notebooks"}
    step = next(step for step in check["steps"] if "run" in step)
    assert step["env"]["INPUT_RELEASE_TAG"] == "${{ inputs.release_tag || github.event.release.tag_name }}"
    for output_name in ("tag", "release_id", "has_tutorials"):
        assert check["outputs"][output_name] == "${{ steps." + step["id"] + ".outputs." + output_name + " }}"
    selected = tag or "v2.0.0"
    output = tmp_path / "outputs"
    result = run_tutorial_step(
        step,
        tmp_path,
        {
            **environment,
            **workflow["env"],
            "INPUT_RELEASE_TAG": tag,
            "VIEW_TAG": selected,
            "GITHUB_OUTPUT": str(output),
            "ASSET_PAGES": tutorial_asset_pages(state),
            "API_EXIT": str(api_exit),
        },
    )
    view, assets = map(json.loads, log.read_text().splitlines())
    assert view[:2] == ["release", "view"]
    assert view[view.index("--") + 1 :] == ([tag] if tag else [])
    assert "--paginate" in assets
    assert any(arg.partition("?")[0] == "repos/NVIDIA-NeMo/DataDesigner/releases/42/assets" for arg in assets)
    assert not (tmp_path / "injected").exists()
    if api_exit:
        assert result.returncode != 0, "A failed listing cannot establish whether the asset exists"
    else:
        assert result.returncode == 0, result.stderr
        outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
        assert outputs["tag"] == selected
        assert outputs["release_id"] == "42"
        assert outputs["has_tutorials"] == str(state == "uploaded").lower()


@pytest.mark.parametrize(
    "tag,upload_exit,state,api_exit,success",
    [
        ('v1.2.3"; touch injected; #', 0, "", 0, True),
        ("$(touch injected)", 1, "uploaded", 0, True),
        ("`touch injected`", 1, "", 0, False),
        ("v1.2.3", 1, "starter", 0, False),
        ("v1.2.3", 1, "uploaded", 1, False),
    ],
)
def test_tutorial_upload_preserves_completed_asset_and_propagates_failures(
    tag: str,
    upload_exit: int,
    state: str,
    api_exit: int,
    success: bool,
    github_shell: tuple[dict[str, str], Path],
    tmp_path: Path,
) -> None:
    environment, log = github_shell
    workflow = yaml.safe_load((ROOT / ".github/workflows/pack-tutorials.yml").read_text())
    step = next(
        step for step in workflow["jobs"]["zip-and-upload"]["steps"] if "gh release upload" in step.get("run", "")
    )
    assert step["env"]["RELEASE_TAG"] == "${{ needs.check-release.outputs.tag }}"
    assert step["env"]["RELEASE_ID"] == "${{ needs.check-release.outputs.release_id }}"
    assert "${{" not in step["run"]
    result = run_tutorial_step(
        step,
        tmp_path,
        {
            **environment,
            **workflow["env"],
            "RELEASE_TAG": tag,
            "RELEASE_ID": "42",
            "UPLOAD_EXIT": str(upload_exit),
            "ASSET_PAGES": tutorial_asset_pages(state),
            "API_EXIT": str(api_exit),
        },
    )
    upload, *followup = map(json.loads, log.read_text().splitlines())
    assert upload == [
        "release",
        "upload",
        "--repo",
        "NVIDIA-NeMo/DataDesigner",
        "--",
        tag,
        "data_designer_tutorial.zip",
    ]
    assert not (tmp_path / "injected").exists()
    if upload_exit:
        (assets,) = followup
        assert "--paginate" in assets
        assert any(arg.partition("?")[0] == "repos/NVIDIA-NeMo/DataDesigner/releases/42/assets" for arg in assets)
    else:
        assert not followup
    assert (result.returncode == 0) == success, result.stderr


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


@pytest.mark.parametrize("change", ["extra-archive", "changed-manifest", "changed-wheel"])
def test_testpypi_upload_uses_only_the_sealed_distributions(tmp_path: Path, change: str) -> None:
    version = "1.2.3"
    source = tmp_path / "dist" / "kitmaker" / version
    source.mkdir(parents=True)
    artifacts = []
    for project in ("data_designer", "data_designer_config", "data_designer_engine", "data_designer_slurm"):
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            archive = source / f"{project}-{version}{suffix}"
            archive.write_text(archive.name)
            artifacts.append({"filename": archive.name, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()})
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps({"artifacts": artifacts}))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    (source / "unlisted-1.0.tar.gz").touch()
    if change == "changed-manifest":
        manifest.write_bytes(manifest.read_bytes() + b" ")
    elif change == "changed-wheel":
        (source / artifacts[0]["filename"]).write_text("changed after staging")

    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
    steps = jobs["test-pypi"]["steps"]
    select = next(step for step in steps if step.get("name") == "Select only distribution files for upload")
    publisher = next(step for step in steps if "pypa/gh-action" in step.get("uses", ""))
    assert steps.index(select) < steps.index(publisher)
    assert publisher["with"]["packages-dir"] == "dist/test-pypi/"
    assert select["env"]["MANIFEST_SHA256"] == "${{ needs.build.outputs.manifest_sha256 }}"
    assert select["shell"] == "python"
    result = subprocess.run(
        [sys.executable, "-c", select["run"]],
        cwd=tmp_path,
        env={**os.environ, "VERSION": version, "MANIFEST_SHA256": digest},
        capture_output=True,
        text=True,
    )
    if change == "extra-archive":
        assert result.returncode == 0, result.stderr
        uploaded = {path.name for path in (tmp_path / "dist/test-pypi").iterdir()}
        assert uploaded == {item["filename"] for item in artifacts}
    else:
        assert result.returncode != 0
        expected_error = "manifest differs" if change == "changed-manifest" else "checksum mismatch"
        assert expected_error in result.stderr
