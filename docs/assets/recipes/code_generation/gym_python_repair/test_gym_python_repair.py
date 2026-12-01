# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess

import pandas as pd
import pytest
from verify import CASES

import data_designer.config as dd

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


def test_workflow_skips_repair_and_verifier_for_unqualified_starters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_workflow = recipe.build_workflow
    source = "def dedupe(rows): return rows\n"
    calls = []

    def use_fixed_starters(
        run: Path, endpoint: str, cases: list[dict[str, str]], model: str, max_tokens: int, concurrency: int
    ) -> dd.DataDesignerConfigBuilder:
        builder = build_workflow(run, endpoint, cases, model, max_tokens, concurrency)
        builder.delete_column("starter_code").delete_model_config("generator")
        seeds = pd.DataFrame(cases)
        seeds["starter_code"] = [f"```python\n{source}```", source, "def"]
        return builder.with_seed_dataset(dd.DataFrameSeedSource(df=seeds), sampling_strategy="ordered")

    def execute(folder: Path, entrypoint: str) -> CompletedProcess[str]:
        if folder.name == "keep_first-01":
            return CompletedProcess([entrypoint], 1, recipe.PUBLIC_MISMATCH, "")
        return CompletedProcess([entrypoint], 0, recipe.PUBLIC_PASS, "")

    def repair(_batch: recipe.RepairBatch, row_id: str) -> dict[str, str]:
        calls.append(("repair", row_id))
        return {"status": "completed"}

    def verify(_batch: recipe.RepairBatch, row_id: str, repair_status: str) -> dict:
        assert repair_status == "completed"
        calls.append(("verify", row_id))
        return {"result": {"reward": 1.0, "mask_sample": False}}

    monkeypatch.setattr(recipe, "build_workflow", use_fixed_starters)
    monkeypatch.setattr(recipe, "execute_sample", execute)
    monkeypatch.setattr(recipe.RepairBatch, "repair", repair)
    monkeypatch.setattr(recipe.RepairBatch, "verify", verify)
    monkeypatch.setattr(recipe.RepairBatch, "containers", lambda _: set())

    recipe.run_dd(tmp_path, "http://127.0.0.1", "test", repeats=1, model="stub", max_tokens=16, concurrency=1)

    rows = {row["row_id"]: row for row in map(json.loads, (tmp_path / "rows.jsonl").read_text().splitlines())}
    assert calls == [("repair", "keep_first-01"), ("verify", "keep_first-01")]
    assert rows["keep_first-01"]["accepted"] is True
    assert rows["keep_first-01"]["qualification"]["source"] == source
    assert (tmp_path / "tasks" / "keep_first-01" / "clean.py").read_text() == source
    assert rows["keep_last-01"]["qualification"]["status"] == "public_pass"
    assert rows["ties_keep_last-01"]["qualification"]["status"] == "syntax_error"
    for row_id in ("keep_last-01", "ties_keep_last-01"):
        assert rows[row_id]["rollout"] is rows[row_id]["verifier"] is None
        assert rows[row_id]["accepted"] is False
