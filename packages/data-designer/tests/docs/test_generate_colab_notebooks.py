# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

GENERATOR = Path(__file__).resolve().parents[4] / "docs/scripts/generate_colab_notebooks.py"


def test_colab_cell_ids_are_reproducible_and_survive_reordering(tmp_path: Path) -> None:
    pytest.importorskip("jupytext")
    generate = runpy.run_path(str(GENERATOR))["generate_colab_notebook"]
    source = tmp_path / "tutorial.py"
    title = "# %% [markdown]\n# Tutorial"
    first = "# %%\nprint('first')"
    second = "# %%\nprint('second')"
    source.write_text("\n\n".join((title, first, second)) + "\n", encoding="utf-8")
    initial = generate(source, tmp_path / "initial").read_bytes()
    assert generate(source, tmp_path / "repeat").read_bytes() == initial

    source.write_text("\n\n".join((title, second, first, second)) + "\n", encoding="utf-8")
    updated = json.loads(generate(source, tmp_path / "updated").read_bytes())
    original_ids = {(cell["cell_type"], "".join(cell["source"])): cell["id"] for cell in json.loads(initial)["cells"]}
    matching_ids = {}
    for cell in updated["cells"]:
        key = cell["cell_type"], "".join(cell["source"])
        matching_ids.setdefault(key, []).append(cell["id"])

    assert {key: ids[0] for key, ids in matching_ids.items()} == original_ids
    new_ids = [cell["id"] for cell in updated["cells"]]
    assert len(new_ids) == len(set(new_ids))
    assert len(matching_ids[("code", "print('second')")]) == 2
