# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect the default and optional persona fields of an installed managed dataset."""

from __future__ import annotations

import argparse

import pyarrow.parquet as pq

from data_designer.config.persona_datasets import get_persona_dataset
from data_designer.config.utils.constants import MANAGED_ASSETS_PATH
from data_designer.engine.sampling_gen.entities.person import get_person_field_groups


def main(locale: str, domain: str | None = None) -> None:
    try:
        dataset = get_persona_dataset(locale, domain)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    path = MANAGED_ASSETS_PATH / "datasets" / f"{dataset.identifier}.parquet"
    if not path.is_file():
        raise SystemExit(f"Missing managed persona dataset: {path}")

    schema = {field.name: str(field.type) for field in pq.read_schema(path)}
    default_fields, persona_fields = get_person_field_groups(locale, domain)

    default = {k: v for k, v in schema.items() if k in default_fields and v != "null"}
    persona = {k: v for k, v in schema.items() if k in persona_fields and v != "null"}

    print(f"=== {dataset.identifier} default fields ({len(default)}) ===")
    for name, dtype in default.items():
        print(f"  {name}: {dtype}")

    print(f"\n=== {dataset.identifier} persona fields (with_synthetic_personas=True) ({len(persona)}) ===")
    for name, dtype in persona.items():
        print(f"  {name}: {dtype}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("locale", help="Managed dataset locale, for example ja_JP")
    parser.add_argument("--domain", help="Dataset domain, for example finance")
    args = parser.parse_args()
    main(args.locale, args.domain)
