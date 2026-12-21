# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from typing import Any

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.column_configs import PoolChoiceColumnConfig
from data_designer.config.utils.storage_encoding import validate_json_storable
from data_designer.engine.column_generators.generators.base import ColumnGeneratorCellByCell
from data_designer.engine.column_generators.utils.errors import PoolChoiceError
from data_designer.engine.sampling_gen.utils import check_random_state

_POOL_KEYS = frozenset({"values", "weights"})
_MAX_POOL_REPR_LENGTH = 200
_UNSET = object()


class PoolChoiceCellGenerator(ColumnGeneratorCellByCell[PoolChoiceColumnConfig]):
    """Draw values from the pool object held in each record.

    Each pool is ``{"values": [...], "weights": [...]}`` with one non-negative,
    finite weight per value. A draw returns a list of values (drawn positions, so
    mixed value types keep their own type), using numpy's global ``RandomState``
    like the sampler columns. Invalid pools raise ``PoolChoiceError``, which the
    scheduler turns into a per-row rejection.
    """

    def generate(self, data: dict) -> dict:
        pool = data.get(self.config.source_column)
        values, weights = self._parse_pool(pool)
        drawn = self._draw(values, weights)
        data[self.config.name] = drawn
        return data

    def _parse_pool(self, pool: object) -> tuple[list[Any], list[float]]:
        if not isinstance(pool, Mapping):
            raise self._build_rejection(
                "pool_not_object",
                f"expected an object with 'values' and 'weights', got {type(pool).__name__}",
                pool,
            )
        if set(pool.keys()) != _POOL_KEYS:
            raise self._build_rejection(
                "pool_keys",
                f"expected exactly the keys 'values' and 'weights', got {sorted(map(str, pool.keys()))}",
                pool,
            )

        values = self._coerce_sequence(pool["values"])
        if values is None:
            raise self._build_rejection("values_not_array", "the 'values' entry must be a list, tuple or array", pool)
        weights = self._coerce_sequence(pool["weights"])
        if weights is None:
            raise self._build_rejection("weights_not_array", "the 'weights' entry must be a list, tuple or array", pool)
        if len(values) != len(weights):
            raise self._build_rejection(
                "weights_length_mismatch",
                f"'values' has {len(values)} entries but 'weights' has {len(weights)}",
                pool,
            )

        numeric_weights = [self._coerce_weight(weight, pool) for weight in weights]
        if not values:
            return [], numeric_weights
        if not any(weight > 0 for weight in numeric_weights):
            raise self._build_rejection(
                "no_positive_weight",
                "every weight is zero, so no value can be drawn",
                pool,
            )
        return values, numeric_weights

    def _draw(self, values: list[Any], weights: list[float]) -> list[Any]:
        if not values:
            return []

        rng = check_random_state(None)
        replace = self.config.replace
        probabilities = self._compute_probabilities(weights)
        if replace:
            positions = rng.choice(len(values), size=self.config.num_samples, replace=True, p=probabilities)
        else:
            eligible = sum(1 for weight in weights if weight > 0)
            size = min(self.config.num_samples, eligible)
            if size <= 1 or not self._has_unrepresentable_weight(weights):
                positions = rng.choice(len(values), size=size, replace=False, p=probabilities)
            else:
                positions = self._draw_without_replacement(weights, size, rng)
        drawn = [self._convert_to_python_builtin(values[int(position)]) for position in positions]

        if self.config.storage_encoding == "json":
            for value in drawn:
                try:
                    validate_json_storable(value)
                except TypeError as exc:
                    raise self._build_rejection(
                        "json_storage_unsupported_type",
                        f"drawn value cannot be stored as JSON: {exc}",
                    ) from None
        return drawn

    @staticmethod
    def _has_unrepresentable_weight(weights: list[float]) -> bool:
        """Return True when a positive weight normalizes to zero."""
        weight_array = lazy.np.asarray(weights, dtype=float)
        scaled = weight_array / weight_array.max()
        return bool(lazy.np.any((scaled == 0) & (weight_array > 0)))

    def _draw_without_replacement(self, weights: list[float], size: int, rng: Any) -> list[int]:
        """Draw positions one at a time so later draws keep their relative weights.

        A single normalized probability vector cannot represent ratios beyond the
        float range, but renormalizing over the remaining weights after each
        removed position can.
        """
        remaining_weights = list(weights)
        remaining_positions = list(range(len(weights)))
        positions: list[int] = []
        for _ in range(size):
            probabilities = self._compute_probabilities(remaining_weights)
            picked = int(rng.choice(len(remaining_weights), p=probabilities))
            positions.append(remaining_positions.pop(picked))
            remaining_weights.pop(picked)
        return positions

    @staticmethod
    def _compute_probabilities(weights: list[float]) -> Any:
        weight_array = lazy.np.asarray(weights, dtype=float)
        # Scale by the maximum first so very large finite weights cannot overflow the sum.
        probabilities = weight_array / weight_array.max()
        probabilities /= probabilities.sum()
        # A weight ratio beyond float range underflows to zero even though the
        # weight is positive. Keep every positive weight drawable, especially
        # when drawing without replacement.
        underflowed = (probabilities == 0) & (weight_array > 0)
        if underflowed.any():
            probabilities[underflowed] = lazy.np.finfo(float).tiny
            probabilities /= probabilities.sum()
        return probabilities

    @staticmethod
    def _coerce_sequence(value: object) -> list[Any] | None:
        if isinstance(value, lazy.np.ndarray):
            listed = value.tolist()
            return listed if isinstance(listed, list) else None
        if isinstance(value, (list, tuple)):
            return list(value)
        return None

    def _coerce_weight(self, weight: object, pool: object) -> float:
        if isinstance(weight, bool) or not isinstance(weight, numbers.Real):
            raise self._build_rejection(
                "non_numeric_weight",
                f"weight {weight!r} is not a number",
                pool,
            )
        numeric_weight = float(weight)
        if not math.isfinite(numeric_weight):
            raise self._build_rejection("non_finite_weight", f"weight {weight!r} is not finite", pool)
        if numeric_weight < 0:
            raise self._build_rejection("negative_weight", f"weight {weight!r} is negative", pool)
        return numeric_weight

    @classmethod
    def _convert_to_python_builtin(cls, value: Any) -> Any:
        if isinstance(value, lazy.np.ndarray):
            return [cls._convert_to_python_builtin(item) for item in value.tolist()]
        if isinstance(value, lazy.np.generic):
            return cls._convert_to_python_builtin(value.item())
        if isinstance(value, Mapping):
            return {key: cls._convert_to_python_builtin(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._convert_to_python_builtin(item) for item in value]
        return value

    def _build_rejection(self, reason: str, detail: str, pool: object = _UNSET) -> PoolChoiceError:
        message = f"Pool-choice column {self.config.name!r} rejected a row: {detail}"
        if pool is not _UNSET:
            message += f" (pool={self._format_pool_repr(pool)})"
        return PoolChoiceError(message, column_name=self.config.name, reason=reason)

    @staticmethod
    def _format_pool_repr(pool: object) -> str:
        text = repr(pool)
        if len(text) > _MAX_POOL_REPR_LENGTH:
            return text[: _MAX_POOL_REPR_LENGTH - 3] + "..."
        return text
