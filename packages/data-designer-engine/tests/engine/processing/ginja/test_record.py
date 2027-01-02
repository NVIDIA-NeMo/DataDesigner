# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from unittest.mock import patch

import pytest

from data_designer.engine.processing.ginja.exceptions import RecordContentsError
from data_designer.engine.processing.ginja.record import sanitize_record


def test_sanitize_record() -> None:
    @dataclass
    class Bar:
        foo: int
        you: list[int]
        unicode_str: str

    record = Bar(foo=1, you=[1, 2, 3], unicode_str="你好")
    valid_input = {"foo": 1, "you": [1, 2, 3], "unicode_str": "你好"}
    assert sanitize_record(valid_input) == valid_input

    invalid_input = {"test": "case", "BarClass": record}
    with pytest.raises(RecordContentsError):
        sanitize_record(invalid_input)


def test_sanitize_record_skips_json_roundtrip_for_json_primitives() -> None:
    shared = [1, 2]
    valid_input = {
        "int": 1,
        "float": 2.5,
        "bool": True,
        "none": None,
        "str": "你好",
        "nested": {"a": shared, "b": shared},
    }

    with patch("data_designer.engine.processing.ginja.record.serialize_data") as serialize_spy:
        sanitized = sanitize_record(valid_input)

    serialize_spy.assert_not_called()
    assert sanitized == valid_input
    assert sanitized is not valid_input


@pytest.mark.parametrize(
    ("raw_record", "expected"),
    [
        ({"tuple": (1, 2)}, {"tuple": [1, 2]}),
        ({"set": {1}}, {"set": [1]}),
        ({1: "value"}, {"1": "value"}),
        ({"ordered": OrderedDict([("a", 1)])}, {"ordered": {"a": 1}}),
        ({"decimal": Decimal("1.5")}, {"decimal": 1.5}),
        ({"date": date(2026, 1, 2)}, {"date": "2026-01-02"}),
        ({"dt": datetime(2026, 1, 2, 3, 4, 5)}, {"dt": "2026-01-02T03:04:05"}),
        ({"bytes": b"hello"}, {"bytes": "hello"}),
    ],
)
def test_sanitize_record_matches_json_roundtrip_for_non_json_types(raw_record: dict, expected: dict) -> None:
    assert sanitize_record(raw_record) == expected


def test_sanitize_record_rejects_cyclic_and_tuple_key_records() -> None:
    cyclic: dict = {}
    cyclic["self"] = cyclic
    with pytest.raises(RecordContentsError):
        sanitize_record(cyclic)

    with pytest.raises(RecordContentsError):
        sanitize_record({(1, 2): "bad"})


def test_sanitize_record_preserves_nan_float() -> None:
    sanitized = sanitize_record({"x": float("nan")})
    assert math.isnan(sanitized["x"])
