# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import os
import random
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
from threading import Lock

from pydantic import BaseModel, Field, field_validator

import data_designer.lazy_heavy_imports as lazy

_zip_area_code_lock = Lock()


def _reset_zip_area_code_lock_after_fork() -> None:
    # The parent may have forked while another thread was loading the index.
    global _zip_area_code_lock
    _zip_area_code_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_zip_area_code_lock_after_fork)


@functools.lru_cache(maxsize=1)
def _load_zip_area_code_data() -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[list[str], list[float]]]]:
    """Load area codes and index population-weighted ZIP draws by prefix."""
    data = lazy.pd.read_parquet(Path(__file__).parent / "assets" / "zip_area_code_map.parquet")
    candidates = data["area_codes"] if "area_codes" in data else data["area_code"].map(lambda value: [value])
    area_code_map = dict(zip(data["zipcode"], (tuple(str(code) for code in values) for values in candidates)))
    population_map = dict(zip(data["zipcode"], data["count"]))
    zipcodes_by_prefix: defaultdict[str, list[str]] = defaultdict(list)
    for zipcode in population_map:
        # The empty prefix represents the nationwide draw. Preserve the asset's ZIP order for seeded draws.
        for length in range(len(zipcode)):
            zipcodes_by_prefix[zipcode[:length]].append(zipcode)

    distributions = {
        prefix: (zipcodes, list(accumulate(population_map[zipcode] for zipcode in zipcodes)))
        for prefix, zipcodes in zipcodes_by_prefix.items()
    }
    return area_code_map, distributions


def get_area_code(zip_prefix: str | None = None) -> str:
    """
    Sample a population-weighted ZIP, then one of its area-code candidates uniformly.

    Args:
        zip_prefix: The prefix of a ZIP code, 5 digits or fewer. If None, sample from all ZIP codes.

    Returns:
        An area-code candidate for a matching ZIP.
    """
    # Concurrent misses of lru_cache can each build the full index.
    with _zip_area_code_lock:
        area_code_map, distributions = _load_zip_area_code_data()
    if zip_prefix is not None and len(zip_prefix) == 5:
        if zip_prefix not in area_code_map:
            raise ValueError(f"ZIP code {zip_prefix} not found.")
        zipcode = zip_prefix
    else:
        distribution = distributions.get(zip_prefix or "")
        if distribution is None:
            raise ValueError(f"No ZIP codes found with prefix {zip_prefix}.")
        zipcodes, cumulative_weights = distribution
        zipcode = random.choices(zipcodes, cum_weights=cumulative_weights, k=1)[0]
    return random.choice(area_code_map[zipcode])


class PhoneNumber(BaseModel):
    """
    A phone number object that supports various formatting styles
    """

    country_code: str = Field(default="1")
    area_code: str
    prefix: str  # First part of the local number
    line_number: str  # Second part of the local number

    @field_validator("country_code", "area_code", "prefix", "line_number")
    @classmethod
    def validate_digits(cls, v):
        if not v.isdigit():
            raise ValueError("Must contain only digits")
        return v

    @field_validator("country_code")
    @classmethod
    def validate_country_code_length(cls, v):
        max_length = 3
        if len(v) > max_length:
            raise ValueError(f"Country code {v} is longer than {max_length} digits")
        return v

    def format(self, style: str = "dash") -> str:
        """
        Format the phone number according to the specified style.

        Args:
            style: One of "dash", "parentheses", "dot", "space", "no_separation",
                  "international_plus", "international"

        Returns:
            Formatted phone number string
        """
        if style == "dash":
            formatted = f"{self.area_code}-{self.prefix}-{self.line_number}"
        elif style == "parentheses":
            formatted = f"({self.area_code}) {self.prefix}-{self.line_number}"
        elif style == "dot":
            formatted = f"{self.area_code}.{self.prefix}.{self.line_number}"
        elif style == "space":
            formatted = f"{self.area_code} {self.prefix} {self.line_number}"
        elif style == "no_separation":
            formatted = f"{self.area_code}{self.prefix}{self.line_number}"
        elif style == "international_plus":
            cc = self.country_code or "1"  # Default to US/Canada
            formatted = f"+{cc} {self.area_code} {self.prefix} {self.line_number}"
        elif style == "international":
            cc = int(self.country_code or 1)  # Default to US/Canada
            formatted = f"{cc:03d} {self.area_code} {self.prefix} {self.line_number}"
        else:
            raise ValueError(f"Unsupported format style: {style}")

        return formatted

    @classmethod
    def from_area_code(cls, area_code: str) -> "PhoneNumber":
        prefix = random.randint(200, 999)
        while prefix % 100 == 11:
            prefix = random.randint(200, 999)
        line_number = str(random.randint(0, 9999)).zfill(4)
        return PhoneNumber(area_code=area_code, prefix=str(prefix), line_number=line_number)

    @classmethod
    def from_zip_prefix(cls, zip_prefix: str) -> "PhoneNumber":
        """Create a phone number from the given ZIP code prefix."""
        area_code = get_area_code(zip_prefix)
        return cls.from_area_code(area_code)

    @classmethod
    def generate(cls) -> "PhoneNumber":
        """Create a random valid US phone number."""
        area_code = get_area_code()
        return cls.from_area_code(area_code)

    def __str__(self) -> str:
        return self.format("dash")

    def __repr__(self) -> str:
        return f"PhoneNumber({str(self)})"
