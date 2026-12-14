# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_designer.config.utils import constants

SCRIPT = Path(__file__).resolve().parents[3] / "skills/data-designer/scripts/get_person_object_schema.py"


def test_inspects_only_selected_dataset_and_field_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(constants, "MANAGED_ASSETS_PATH", tmp_path)
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    pq.write_table(pa.table({"city": ["京都市"]}), datasets / "ja_JP.parquet")
    pq.write_table(
        pa.table(
            {
                "first_name": ["葵"],
                "personal_income": ["50万円未満"],
                "financial_concerns_persona": ["sample narrative"],
                "financial_plan": [None],
                "unused_field": [1],
            }
        ),
        datasets / "ja_JP_finance.parquet",
    )
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "ja_JP"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    general = capsys.readouterr().out
    assert "city: string" in general
    assert "personal_income" not in general

    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "ja_JP", "--domain", "finance"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    default, narratives = capsys.readouterr().out.split("with_synthetic_personas=True")
    assert "first_name: string" in default
    assert "personal_income: string" in default
    assert "city:" not in default
    assert "financial_concerns_persona" not in default
    assert "financial_concerns_persona: string" in narratives
    assert "financial_plan" not in narratives
    assert "unused_field" not in default + narratives


@pytest.mark.parametrize(("domain", "message"), [("finance", "ja_JP_finance.parquet"), ("unknown", "unknown")])
def test_domain_errors_identify_dataset(
    domain: str, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(constants, "MANAGED_ASSETS_PATH", tmp_path)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "ja_JP", "--domain", domain])
    with pytest.raises(SystemExit, match=message):
        runpy.run_path(str(SCRIPT), run_name="__main__")
