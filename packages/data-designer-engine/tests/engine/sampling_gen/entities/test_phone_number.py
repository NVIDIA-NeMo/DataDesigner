# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pandas as pd
import pytest

from data_designer.engine.sampling_gen.entities import phone_number
from data_designer.engine.sampling_gen.entities.phone_number import PhoneNumber, get_area_code
from tests.engine.fork_probe import requires_fork, run_fork_probe


@pytest.fixture
def stub_sample_phone_number():
    return PhoneNumber(country_code="1", area_code="555", prefix="123", line_number="4567")


def test_phone_number_creation(stub_sample_phone_number):
    assert stub_sample_phone_number.country_code == "1"
    assert stub_sample_phone_number.area_code == "555"
    assert stub_sample_phone_number.prefix == "123"
    assert stub_sample_phone_number.line_number == "4567"


def test_phone_number_default_country_code():
    phone = PhoneNumber(area_code="555", prefix="123", line_number="4567")
    assert phone.country_code == "1"


def test_validate_digits_invalid():
    with pytest.raises(ValueError, match="Must contain only digits"):
        PhoneNumber(country_code="1a", area_code="555", prefix="123", line_number="4567")


def test_validate_country_code_length_invalid():
    with pytest.raises(ValueError, match="Country code 1234 is longer than 3 digits"):
        PhoneNumber(country_code="1234", area_code="555", prefix="123", line_number="4567")


def test_format_styles(stub_sample_phone_number):
    assert stub_sample_phone_number.format("dash") == "555-123-4567"
    assert stub_sample_phone_number.format("parentheses") == "(555) 123-4567"
    assert stub_sample_phone_number.format("dot") == "555.123.4567"
    assert stub_sample_phone_number.format("space") == "555 123 4567"
    assert stub_sample_phone_number.format("no_separation") == "5551234567"
    assert stub_sample_phone_number.format("international_plus") == "+1 555 123 4567"
    assert stub_sample_phone_number.format("international") == "001 555 123 4567"


def test_format_invalid_style(stub_sample_phone_number):
    with pytest.raises(ValueError, match="Unsupported format style"):
        stub_sample_phone_number.format("invalid_style")


def test_from_area_code():
    with patch("random.randint") as mock_randint:
        mock_randint.side_effect = [500, 1234]

        phone = PhoneNumber.from_area_code("555")

        assert phone.area_code == "555"
        assert phone.prefix == "500"
        assert phone.line_number == "1234"


@pytest.mark.parametrize(
    ("upper_bound", "expected"),
    [(False, "202-200-0000"), (True, "202-999-9999")],
)
def test_from_area_code_boundaries(upper_bound: bool, expected: str) -> None:
    with patch("random.randint", side_effect=lambda low, high: high if upper_bound else low):
        phone = PhoneNumber.from_area_code("202")
    assert str(phone) == expected


@pytest.mark.parametrize("reserved_prefix", range(211, 912, 100))
def test_from_area_code_skips_n11_exchanges(reserved_prefix: int) -> None:
    with patch("random.randint", side_effect=[reserved_prefix, 500, 42]):
        phone = PhoneNumber.from_area_code("202")
    assert str(phone) == "202-500-0042"


def test_str_and_repr_representations(stub_sample_phone_number):
    assert str(stub_sample_phone_number) == "555-123-4567"
    assert repr(stub_sample_phone_number) == "PhoneNumber(555-123-4567)"


@pytest.fixture
def zip_data() -> Iterator[pd.DataFrame]:
    data = pd.DataFrame(
        {
            "zipcode": ["04568", "04560", "03210", "45678", "99000"],
            "area_codes": [("555", "556"), ("557",), ("558",), ("559",), ("560",)],
            "count": [10.0, 20.0, 30.0, 40.0, 0.0],
        }
    )
    phone_number._load_zip_area_code_data.cache_clear()
    try:
        with patch.object(phone_number.lazy.pd, "read_parquet", return_value=data):
            yield data
    finally:
        phone_number._load_zip_area_code_data.cache_clear()


@pytest.mark.parametrize("prefix", [None, "", "0", "04", "045", "0456"])
def test_weighted_area_code_preserves_seeded_draws(
    zip_data: pd.DataFrame, prefix: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_rng = random.Random(1234)
    actual_rng = random.Random(1234)
    monkeypatch.setattr(phone_number, "random", actual_rng)
    matching = zip_data[zip_data["zipcode"].str.startswith(prefix or "")]
    area_codes = dict(zip(matching["zipcode"], matching["area_codes"]))
    for _ in range(32):
        zipcode = expected_rng.choices(matching["zipcode"].tolist(), weights=matching["count"].tolist(), k=1)[0]
        assert get_area_code(prefix) == expected_rng.choice(area_codes[zipcode])
    assert actual_rng.getstate() == expected_rng.getstate()


def test_exact_zip_uses_all_candidates_regardless_of_population(zip_data: pd.DataFrame) -> None:
    with patch("random.choice", side_effect=lambda codes: codes[-1]), patch("random.choices") as select_zip:
        assert get_area_code("04568") == "556"
        assert get_area_code("99000") == "560"
    select_zip.assert_not_called()


@pytest.mark.parametrize(
    ("prefix", "error"),
    [
        ("12345", "ZIP code 12345 not found"),
        ("940", "No ZIP codes found"),
        ("990", "weights must be greater than zero"),
    ],
)
def test_area_code_missing_or_zero_population(zip_data: pd.DataFrame, prefix: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        get_area_code(prefix)


def test_concurrent_first_phone_lookups_build_one_index(zip_data: pd.DataFrame) -> None:
    reading = Event()
    second_lookup = Event()
    lock = phone_number._zip_area_code_lock

    def acquire() -> None:
        if reading.is_set():
            second_lookup.set()
        lock.acquire()

    def read(_path: Path) -> pd.DataFrame:
        if reading.is_set():
            second_lookup.set()
        reading.set()
        # Hold the first read until the second caller reaches the lock or starts a duplicate read.
        assert second_lookup.wait(timeout=5)
        return zip_data

    with (
        patch.object(phone_number, "_zip_area_code_lock") as observed_lock,
        patch.object(phone_number.lazy.pd, "read_parquet", side_effect=read) as read_parquet,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        observed_lock.__enter__.side_effect = acquire
        observed_lock.__exit__.side_effect = lock.__exit__
        first = pool.submit(get_area_code, "04560")
        assert reading.wait(timeout=5)
        second = pool.submit(get_area_code, "04560")
        assert first.result(timeout=5) == second.result(timeout=5) == "557"
        read_parquet.assert_called_once()


@requires_fork
def test_forked_child_can_read_zip_index_while_parent_holds_lock() -> None:
    run_fork_probe(
        """
        from data_designer.engine.sampling_gen.entities import phone_number

        def sample(queue):
            queue.put(phone_number.get_area_code("02108"))

        expected = phone_number._load_zip_area_code_data()[0]["02108"]
        with phone_number._zip_area_code_lock:
            assert run_forked_child(sample) in expected
        """
    )
