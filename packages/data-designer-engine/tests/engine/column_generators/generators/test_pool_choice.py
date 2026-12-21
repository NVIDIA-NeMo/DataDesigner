# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import datetime
from decimal import Decimal
from unittest.mock import Mock

import numpy as np
import pytest

from data_designer.config.column_configs import PoolChoiceColumnConfig
from data_designer.engine.column_generators.generators.pool_choice import PoolChoiceCellGenerator
from data_designer.engine.column_generators.utils.errors import PoolChoiceError
from data_designer.engine.resources.resource_provider import ResourceProvider


def _generator(**config_kwargs: object) -> PoolChoiceCellGenerator:
    config = PoolChoiceColumnConfig(name="picked", source_column="pool", **config_kwargs)
    return PoolChoiceCellGenerator(config=config, resource_provider=Mock(spec=ResourceProvider))


def _generate(generator: PoolChoiceCellGenerator, pool: object) -> list:
    return generator.generate({"pool": pool})["picked"]


def test_generate_preserves_other_row_fields() -> None:
    result = _generator().generate({"pool": {"values": ["a"], "weights": [1]}, "keep": 7})

    assert result["keep"] == 7
    assert result["picked"] == ["a"]


def test_with_replacement_draws_requested_count() -> None:
    drawn = _generate(_generator(num_samples=5, replace=True), {"values": ["a", "b", "c"], "weights": [1, 1, 1]})

    assert len(drawn) == 5
    assert set(drawn) <= {"a", "b", "c"}


def test_without_replacement_draws_distinct_positions() -> None:
    drawn = _generate(_generator(num_samples=3), {"values": ["a", "a", "b"], "weights": [1, 1, 1]})

    # Positions are distinct, but duplicate values can still repeat.
    assert sorted(drawn) == ["a", "a", "b"]


def test_ordinary_weights_use_one_batched_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> list[int]:
        raise AssertionError("sequential draws are only for unrepresentable weight ratios")

    monkeypatch.setattr(PoolChoiceCellGenerator, "_draw_without_replacement", fail)
    drawn = _generate(_generator(num_samples=2), {"values": ["a", "b", "c"], "weights": [3, 2, 1]})

    assert len(drawn) == 2
    assert len(set(drawn)) == 2


@pytest.mark.parametrize("num_samples", [1, 2, 5])
def test_without_replacement_clamps_to_eligible_positions(num_samples: int) -> None:
    drawn = _generate(_generator(num_samples=num_samples), {"values": ["a", "b", "c"], "weights": [0, 2, 0]})

    assert drawn == ["b"]


def test_with_replacement_only_draws_eligible_positions() -> None:
    drawn = _generate(_generator(num_samples=20, replace=True), {"values": ["a", "b", "c"], "weights": [0, 2, 0]})

    assert drawn == ["b"] * 20


def test_num_samples_one_returns_one_element_list() -> None:
    drawn = _generate(_generator(), {"values": ["only"], "weights": [1]})

    assert drawn == ["only"]


def test_weighted_frequencies_match_weights() -> None:
    np.random.seed(0)
    generator = _generator(num_samples=1, replace=True)
    pool = {"values": ["east", "west"], "weights": [8, 2]}

    drawn = [_generate(generator, pool)[0] for _ in range(10_000)]

    assert drawn.count("west") / len(drawn) == pytest.approx(0.2, abs=0.02)


def test_zero_weight_is_never_drawn() -> None:
    drawn = _generate(_generator(num_samples=200, replace=True), {"values": ["never", "always"], "weights": [0, 1]})

    assert drawn == ["always"] * 200


def test_huge_finite_weights_do_not_overflow() -> None:
    drawn = _generate(_generator(), {"values": ["a", "b"], "weights": [1e308, 1e308]})

    assert drawn[0] in {"a", "b"}


def test_extreme_weight_ratio_keeps_every_positive_weight_eligible() -> None:
    drawn = _generate(_generator(num_samples=2), {"values": ["heavy", "light"], "weights": [1e308, 1e-308]})

    # The tiny positive weight underflows when normalized, but it must stay drawable.
    assert sorted(drawn) == ["heavy", "light"]


def test_later_draws_keep_relative_weights_after_an_extreme_first_draw() -> None:
    np.random.seed(0)
    drawn = _generate(
        _generator(num_samples=2),
        {"values": ["heavy", "light", "medium"], "weights": [1e308, 1e-308, 1e-300]},
    )

    # The dominant weight is drawn first; the second draw must keep the 1e8 ratio
    # between "medium" and "light" instead of treating both as equally likely.
    assert drawn == ["heavy", "medium"]


def test_empty_values_returns_empty_list() -> None:
    assert _generate(_generator(), {"values": [], "weights": []}) == []


def test_values_and_weights_accept_numpy_arrays() -> None:
    drawn = _generate(_generator(num_samples=1), {"values": np.array(["a"]), "weights": np.array([1])})

    assert drawn == ["a"]


def test_mixed_pool_keeps_each_value_type() -> None:
    generator = _generator()

    assert _generate(generator, {"values": [1, "two", 3.5], "weights": [1, 0, 0]}) == [1]
    assert _generate(generator, {"values": [1, "two", 3.5], "weights": [0, 1, 0]}) == ["two"]
    assert _generate(generator, {"values": [1, "two", 3.5], "weights": [0, 0, 1]}) == [3.5]


def test_drawn_values_are_python_builtins_at_every_level() -> None:
    value = {
        "array": np.array([1, 2]),
        "tuple": (3, 4),
        "scalar": np.int64(5),
        "nested": {"weight": np.float64(1.5)},
    }

    drawn = _generate(_generator(), {"values": [value], "weights": [1]})[0]

    assert drawn == {"array": [1, 2], "tuple": [3, 4], "scalar": 5, "nested": {"weight": 1.5}}
    assert isinstance(drawn["array"], list)
    assert isinstance(drawn["tuple"], list)
    assert isinstance(drawn["scalar"], int)
    assert isinstance(drawn["nested"]["weight"], float)


@pytest.mark.parametrize(
    ("pool", "reason"),
    [
        (None, "pool_not_object"),
        ("text", "pool_not_object"),
        (["a"], "pool_not_object"),
        ({}, "pool_keys"),
        ({"values": ["a"]}, "pool_keys"),
        ({"weights": [1]}, "pool_keys"),
        ({"values": ["a"], "weights": [1], "extra": 0}, "pool_keys"),
        ({"values": "ab", "weights": [1, 1]}, "values_not_array"),
        ({"values": ["a"], "weights": "1"}, "weights_not_array"),
        ({"values": ["a"], "weights": None}, "weights_not_array"),
        ({"values": ["a"], "weights": []}, "weights_length_mismatch"),
        ({"values": ["a"], "weights": [-1]}, "negative_weight"),
        ({"values": ["a"], "weights": [float("inf")]}, "non_finite_weight"),
        ({"values": ["a"], "weights": [float("nan")]}, "non_finite_weight"),
        ({"values": ["a"], "weights": ["1"]}, "non_numeric_weight"),
        ({"values": ["a"], "weights": [True]}, "non_numeric_weight"),
        ({"values": ["a"], "weights": [0]}, "no_positive_weight"),
    ],
)
def test_invalid_pool_is_rejected(pool: object, reason: str) -> None:
    with pytest.raises(PoolChoiceError) as exc_info:
        _generate(_generator(), pool)

    assert exc_info.value.reason == reason
    assert exc_info.value.column_name == "picked"
    assert "Pool-choice column 'picked'" in str(exc_info.value)


def test_rejection_message_truncates_long_pool() -> None:
    pool = {"values": ["x" * 1000], "weights": [0]}

    with pytest.raises(PoolChoiceError) as exc_info:
        _generate(_generator(), pool)

    assert "..." in str(exc_info.value)
    assert len(str(exc_info.value)) < 500


@pytest.mark.parametrize("value", [float("nan"), Decimal("1.5"), datetime.datetime(2026, 1, 1), b"bytes"])
def test_json_storage_rejects_value_it_cannot_hold(value: object) -> None:
    with pytest.raises(PoolChoiceError) as exc_info:
        _generate(_generator(), {"values": [value], "weights": [1]})

    assert exc_info.value.reason == "json_storage_unsupported_type"
    assert type(value).__name__ in str(exc_info.value)


def test_native_storage_allows_value_json_cannot_hold() -> None:
    drawn = _generate(_generator(storage_encoding=None), {"values": [float("nan")], "weights": [1]})

    assert len(drawn) == 1
    assert np.isnan(drawn[0])
