# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest
from verify import CASES

pytest.importorskip("data_designer_gym.config")

import gym_python_repair as recipe

PASSING_REPORT = {name: {"passed": True} for name in CASES}


@pytest.fixture
def batch(tmp_path: Path) -> recipe.RepairBatch:
    task = tmp_path / "tasks" / "task"
    task.mkdir(parents=True)
    (task / "orders.csv").touch()
    (task / "public_test.py").touch()
    (tmp_path / "episodes" / "task").mkdir(parents=True)
    return recipe.RepairBatch(tmp_path, "http://127.0.0.1", "test", [{"row_id": "task"}])


@pytest.mark.parametrize(
    ("public_output", "held_out_output", "reward"),
    [
        (recipe.PUBLIC_PASS, "", 0.0),
        (recipe.PUBLIC_PASS, "[]", 0.0),
        (recipe.PUBLIC_PASS, json.dumps({"empty_input": {"passed": True}}), 0.0),
        (recipe.PUBLIC_PASS, json.dumps({**PASSING_REPORT, "empty_input": {"passed": False}}), 0.0),
        (recipe.PUBLIC_PASS, json.dumps({**PASSING_REPORT, "empty_input": {"passed": 1}}), 0.0),
        ("", json.dumps(PASSING_REPORT), 0.0),
        (recipe.PUBLIC_PASS, json.dumps(PASSING_REPORT), 1.0),
    ],
)
def test_verify_requires_passing_test_evidence(
    batch: recipe.RepairBatch,
    monkeypatch: pytest.MonkeyPatch,
    public_output: str,
    held_out_output: str,
    reward: float,
) -> None:
    outputs = {"public_test.py": public_output, "verify.py": held_out_output}

    def execute(_folder: Path, entrypoint: str) -> CompletedProcess[str]:
        return CompletedProcess([entrypoint], 0, outputs[entrypoint], "")

    monkeypatch.setattr(recipe, "execute_sample", execute)

    assert batch.verify("task", "completed")["result"]["reward"] == reward
