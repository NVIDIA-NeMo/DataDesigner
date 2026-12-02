# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.metadata
import runpy
from pathlib import Path

import data_designer
import data_designer.slurm

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_slurm_uses_shared_namespace() -> None:
    assert data_designer.__file__ is None
    assert data_designer.slurm.__name__ == "data_designer.slurm"


def test_slurm_license_matches_repository() -> None:
    package_license = REPO_ROOT / "packages" / "data-designer-slurm" / "LICENSE"

    assert package_license.read_bytes() == (REPO_ROOT / "LICENSE").read_bytes()


def test_stable_slurm_dependency_is_published_before_slurm() -> None:
    projects = runpy.run_path(str(REPO_ROOT / "scripts" / "kitmaker_release.py"))["PROJECTS"]

    requirements = importlib.metadata.requires("data-designer-slurm") or []
    assert any(requirement.startswith("data-designer==") for requirement in requirements)
    assert projects.index("data-designer") < projects.index("data-designer-slurm")


def test_slurm_registers_lazy_cli_extension() -> None:
    entry_points = importlib.metadata.entry_points(group="data_designer.cli")
    slurm_entry_point = next(
        entry_point
        for entry_point in entry_points
        if entry_point.name == "slurm" and entry_point.dist.name == "data-designer-slurm"
    )

    assert slurm_entry_point.value == "data_designer.slurm.cli:create_cli"
