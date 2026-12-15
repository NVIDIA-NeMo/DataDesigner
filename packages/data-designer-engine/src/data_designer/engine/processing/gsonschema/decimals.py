# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from decimal import ROUND_HALF_UP, Context, Decimal, DecimalException
from fractions import Fraction
from typing import Any

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.type_helpers import DECIMAL_SCHEMA_KEY, MAX_DECIMAL_PLACES, validate_decimal_tag
from data_designer.engine.processing.gsonschema.exceptions import JSONSchemaValidationError
from data_designer.engine.processing.gsonschema.types import DataObjectT, JSONSchemaT

_LEGACY_DECIMAL_PREFIX = r"^(?!^[-+.]*$)[+-]?0*"
# Linear-time syntax check for Decimal strings: sign, digits with an optional point, optional exponent.
_DECIMAL_STRING = re.compile(r"[+-]?([0-9]*)(?:\.([0-9]*))?([eE][+-]?[0-9]+)?")
_NON_FINITE = re.compile(r"[+-]?(?:inf(?:inity)?|s?nan[0-9]*)", re.IGNORECASE)


def _legacy_decimal_tag(branches: list[dict]) -> dict[str, int] | None:
    """Read the decimal places of an untagged Decimal schema from the string pattern pydantic < 2.14 emitted."""
    # Pydantic can flatten a nullable Decimal into the same anyOf. An extra text or numeric
    # alternative is a genuine union, so its strings need to keep their ordinary meaning.
    branches = [item for item in branches if item != {"type": "null"}]
    if len(branches) != 2:
        return None
    number, string = branches
    if string.get("type") == "number":
        number, string = string, number
    if number.get("type") != "number" or string.get("type") != "string":
        return None
    pattern = string.get("pattern")
    if not isinstance(pattern, str) or not pattern.startswith(_LEGACY_DECIMAL_PREFIX):
        return None
    suffix = pattern.removeprefix(_LEGACY_DECIMAL_PREFIX)
    if suffix == r"\d*\.?\d*$":
        return {}

    # Only the upper bounds vary between instances of each template.
    try:
        bounds = [int(bound) for bound in re.findall(r"\{[01],([0-9]+)\}", suffix)]
    except ValueError:
        return None

    match bounds:
        case [places]:
            expected = rf"\d*\.?\d{{0,{places}}}0*$"
        case [digits, width] if width == digits + 1:
            expected = rf"(?:\d{{0,{digits}}}|(?=[\d.]{{1,{width}}}0*$)\d*\.\d*0*$)"
            return {} if suffix == expected else None
        case [whole, width, _, places] if width >= 1 and whole == max(0, width - 1 - places):
            expected = rf"(?:\d{{0,{whole}}}|(?=[\d.]{{1,{width}}}0*$)\d{{0,{whole}}}\.\d{{0,{places}}}0*$)"
        case _:
            return None
    return {"decimal_places": places} if suffix == expected else None


_SCALAR_KEYWORDS = {"type", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "pattern"}
_CONTAINER_KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "minProperties",
    "maxProperties",
    "items",
    "minItems",
    "maxItems",
}


def _decimal_tag(schema: dict) -> dict[str, Any] | None:
    """Read the Decimal constraints of a tagged or legacy number/string schema."""
    if "anyOf" not in schema:
        return None
    keywords = lazy.jsonschema.Draft202012Validator.VALIDATORS.keys()
    if (schema.keys() & keywords) - (_SCALAR_KEYWORDS | {"anyOf"}) or any(
        not isinstance(branch, dict) or (branch.keys() & keywords) - _SCALAR_KEYWORDS for branch in schema["anyOf"]
    ):
        return None
    if DECIMAL_SCHEMA_KEY in schema:
        return validate_decimal_tag(schema[DECIMAL_SCHEMA_KEY])
    return _legacy_decimal_tag(schema["anyOf"])


def _supported_places(places: int | None) -> int | None:
    return places if places is not None and places <= MAX_DECIMAL_PLACES else None


def _is_decimal_string(value: str, tag: dict[str, Any]) -> bool:
    """Check a string against pydantic's Decimal syntax and its max_digits/decimal_places, in linear time.

    Mirrors the pattern pydantic builds in validation mode: constraints apply to strings without an exponent, and
    leading zeros of the whole part and trailing zeros of the fraction don't count.
    """
    if tag.get("allow_inf_nan") and _NON_FINITE.fullmatch(value):
        return True
    match = _DECIMAL_STRING.fullmatch(value)
    if match is None:
        return False
    whole, fraction, exponent = match.groups("")
    if not whole and not fraction:
        return False
    if exponent:
        return True
    whole, fraction = whole.lstrip("0"), fraction.rstrip("0")
    return _fits_decimal_digits(len(whole), len(fraction), tag)


def _fits_decimal_digits(whole: int, fraction: int, tag: dict[str, Any]) -> bool:
    places, max_digits = tag.get("decimal_places"), tag.get("max_digits")
    if places is not None and fraction > places:
        return False
    if max_digits is None:
        return True
    return whole + fraction <= max_digits and (places is None or whole <= max(0, max_digits - places))


def _is_multiple_of(number: Decimal, step: Decimal) -> bool:
    if not number.is_finite():
        return False
    if not number:
        return True
    # Bound the exponent before expanding a Decimal into a fraction.
    if number.adjusted() > 308:
        raise ValueError("Decimal exceeds the finite float range")
    return number.copy_abs() >= step and Fraction(number) % Fraction(step) == 0


def _accepts_decimal_step(raw_step: Any, *values: int | float | str | Decimal) -> bool:
    if type(raw_step) not in (int, float) or not 0 < raw_step < math.inf:
        raise ValueError("multipleOf must be a positive finite number")
    step = Decimal(str(raw_step))
    return all(_is_multiple_of(Decimal(str(value)), step) for value in values)


def _decimal_alternatives(branches: list, *values: int | float | str | Decimal) -> list:
    """Keep alternatives whose multipleOf accepts each value exactly."""
    result = list(branches)
    for index, branch in enumerate(branches):
        if "multipleOf" not in branch:
            continue
        if _accepts_decimal_step(branch["multipleOf"], *values):
            result[index] = {key: bound for key, bound in branch.items() if key != "multipleOf"}
        else:
            result[index] = False
    return result


def extend_with_decimal_validation(base: type) -> type:
    """Check Decimal syntax and exact multiples before jsonschema uses float division."""

    def validate_any_of(validator: Any, branches: list, value: Any, schema: dict) -> Iterator[Any]:
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            try:
                tag = _decimal_tag(schema)
                if tag is not None:
                    if isinstance(value, str) and not _is_decimal_string(value, tag):
                        raise ValueError(f"{value!r} is not a valid Decimal string")
                    branches = _decimal_alternatives(branches, value)
            except (ValueError, DecimalException) as exc:
                yield lazy.jsonschema.ValidationError(str(exc), cause=exc)
                return
        yield from base.VALIDATORS["anyOf"](validator, branches, value, schema)

    def validate_multiple_of(validator: Any, step: Any, value: Any, schema: dict) -> Iterator[Any]:
        try:
            if DECIMAL_SCHEMA_KEY in schema and _decimal_tag(schema) is not None:
                values = (value,) if isinstance(value, (int, float)) and not isinstance(value, bool) else ()
                if not _accepts_decimal_step(step, *values):
                    raise ValueError(f"{value!r} is not a multiple of {step}")
                return
        except (ValueError, DecimalException) as exc:
            yield lazy.jsonschema.ValidationError(str(exc), cause=exc)
            return
        yield from base.VALIDATORS["multipleOf"](validator, step, value, schema)

    return lazy.jsonschema.validators.extend(base, {"anyOf": validate_any_of, "multipleOf": validate_multiple_of})


def _decimal_number(schema: dict, tag: dict[str, Any], value: int | float | str) -> float:
    """Normalize a supported Decimal scalar after validation."""
    number = Decimal(str(value))
    if not number.is_finite() and (not tag.get("allow_inf_nan") or number.is_snan()):
        raise ValueError("non-finite Decimal")
    places = _supported_places(tag.get("decimal_places"))
    if number.is_finite() and number and number.adjusted() > 308:
        raise ValueError("Decimal exceeds the finite float range")
    if number.is_finite() and places is not None and number.as_tuple().exponent < -places:
        # One extra digit allows a carry. The float range and places limit bound the required precision.
        context = Context(prec=max(1, number.adjusted() + places + 2), rounding=ROUND_HALF_UP)
        number = number.quantize(Decimal((0, (1,), -places)), context=context)
    if tag.get("max_digits") is not None and number.is_finite() and number:
        # Count digits on the rounded Decimal without expanding scientific notation.
        digits = number.as_tuple().digits
        end = len(digits)
        while digits[end - 1] == 0:
            end -= 1
        point = number.adjusted() + 1
        if not _fits_decimal_digits(max(0, point), max(0, end - point), tag):
            raise ValueError("rounded value exceeds the Decimal digit bounds")
    result = float(number)
    if number.is_finite() and not math.isfinite(result):
        raise ValueError("Decimal exceeds the finite float range")
    # The string branch cannot enforce numeric bounds, and rounding can cross an exclusive bound.
    numeric_schema = {**schema, "anyOf": _decimal_alternatives(schema["anyOf"], value, number)}
    if "multipleOf" in numeric_schema and not _accepts_decimal_step(numeric_schema.pop("multipleOf"), value, number):
        raise ValueError("Decimal does not satisfy multipleOf")
    error = next(lazy.jsonschema.Draft202012Validator(numeric_schema).iter_errors(result), None)
    if error is not None:
        raise ValueError(error.message)
    return result


def normalize_validated_decimals(obj: DataObjectT, schema: JSONSchemaT) -> DataObjectT:
    """Normalize declared Decimal fields in records, homogeneous lists and nullable values."""
    definitions = schema.get("$defs", {}) if isinstance(schema, dict) else {}

    def visit(value: Any, node: Any, path: tuple[str | int, ...]) -> Any:
        seen = set()
        while isinstance(node, dict) and value is not None and id(node) not in seen:
            seen.add(id(node))
            if node is not schema and "$id" in node:
                break
            if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                try:
                    if (tag := _decimal_tag(node)) is not None:
                        return _decimal_number(node, tag, value)
                except (ValueError, DecimalException, OverflowError) as exc:
                    raise JSONSchemaValidationError(f"Invalid Decimal at {list(path)}: {exc}", path=path) from exc
            keywords = node.keys() & lazy.jsonschema.Draft202012Validator.VALIDATORS.keys()
            if "allOf" in keywords and all(branch in ({}, True) for branch in node["allOf"]):
                keywords.remove("allOf")
            if keywords == {"$ref"}:
                ref = node["$ref"]
                if not isinstance(ref, str) or not ref.startswith("#/$defs/") or "/" in ref[8:]:
                    break
                node = definitions.get(ref[8:].replace("~1", "/").replace("~0", "~"))
                continue
            if keywords == {"anyOf"}:
                alternatives = node["anyOf"]
                non_null = [branch for branch in alternatives if branch != {"type": "null"}]
                if len(alternatives) == 2 and len(non_null) == 1:
                    node = non_null[0]
                    continue
                break
            # A sibling assertion such as const can constrain the entire object or array.
            if keywords - _CONTAINER_KEYWORDS:
                break
            if isinstance(value, dict):
                for key, child in node.get("properties", {}).items():
                    if key in value:
                        value[key] = visit(value[key], child, (*path, key))
            elif isinstance(value, list) and "items" in node:
                for index, item in enumerate(value):
                    value[index] = visit(item, node["items"], (*path, index))
            break
        return value

    return visit(obj, schema, ())


def _standalone_decimal_tag(schema: dict) -> dict | None:
    """Preserve the original helper's broader support for hand-written string patterns."""
    branches = schema.get("anyOf")
    if not isinstance(branches, list):
        return None
    if DECIMAL_SCHEMA_KEY in schema:
        tag = validate_decimal_tag(schema[DECIMAL_SCHEMA_KEY])
        return {"decimal_places": _supported_places(tag.get("decimal_places"))}
    if not any(isinstance(branch, dict) and branch.get("type") == "number" for branch in branches):
        return None
    for branch in branches:
        if isinstance(branch, dict) and branch.get("type") == "string" and "pattern" in branch:
            match = re.search(r"\\d\{0,(\d+)\}", branch["pattern"])
            return {"decimal_places": int(match[1])} if match else {}
    return None


def normalize_decimal_fields(obj: DataObjectT, schema: JSONSchemaT) -> DataObjectT:
    """Apply legacy Decimal normalization to a dictionary in place, without validating it.

    Use `validate` for schema-aware normalization of nested records.
    """
    if not isinstance(obj, dict):
        return obj

    defs = schema.get("$defs", {})
    obj_schema = defs.get(schema.get("$ref", "")[len("#/$defs/") :], schema)
    props = obj_schema.get("properties", {})

    for key, value in obj.items():
        field_schema = props.get(key, {})
        if "$ref" in field_schema:
            field_schema = defs.get(field_schema["$ref"][len("#/$defs/") :], {})

        if isinstance(value, dict):
            obj[key] = normalize_decimal_fields(value, schema)
        elif isinstance(value, list):
            obj[key] = [normalize_decimal_fields(v, schema) if isinstance(v, dict) else v for v in value]
        elif isinstance(value, (int, float, str)) and not isinstance(value, bool):
            if (tag := _standalone_decimal_tag(field_schema)) is not None:
                decimal_places = tag.get("decimal_places")
                d = Decimal(str(value))
                if decimal_places is not None:
                    d = d.quantize(Decimal((0, (1,), -decimal_places)), rounding=ROUND_HALF_UP)
                obj[key] = float(d)

    return obj
