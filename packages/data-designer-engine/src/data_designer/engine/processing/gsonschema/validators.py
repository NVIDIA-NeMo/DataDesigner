# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import logging
import math
import re
from collections.abc import Iterator
from copy import deepcopy
from decimal import ROUND_HALF_UP, Context, Decimal, DecimalException
from fractions import Fraction
from typing import Any, Literal, overload

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.type_helpers import DECIMAL_SCHEMA_KEY, MAX_DECIMAL_PLACES, validate_decimal_tag
from data_designer.engine.processing.gsonschema.exceptions import JSONSchemaValidationError
from data_designer.engine.processing.gsonschema.schema_transformers import forbid_additional_properties
from data_designer.engine.processing.gsonschema.types import DataObjectT, JSONSchemaT, T_primitive


@functools.lru_cache(maxsize=1)
def _get_default_validator() -> type:
    return lazy.jsonschema.Draft202012Validator


logger = logging.getLogger(__name__)


def prune_additional_properties(
    validator: Any, allow_additional_properties: bool | JSONSchemaT, instance: DataObjectT, schema: JSONSchemaT
) -> Iterator[Any]:
    """Prune forbidden properties and validate explicitly allowed dictionary values.

    Operates on an individual schema in-place.

    Args:
        validator: The active JSON Schema validator.
        allow_additional_properties: The value of the `additionalProperties`
            field for this schema.
        instance (DataObjectT): The data object being validated.
        schema (JSONSchemaT): The schema for this object.

    Yields:
        Validation errors for schema-valued additional properties.
    """
    if allow_additional_properties is not False:
        yield from lazy.jsonschema.Draft202012Validator.VALIDATORS["additionalProperties"](
            validator, allow_additional_properties, instance, schema
        )
        return
    if not isinstance(instance, dict):
        return

    # Properties matched by a pattern are also declared fields.
    allowed = schema.get("properties", {}).keys()

    # Iterate over a copy of keys so we can modify the dict in place.
    n_removed = 0
    for key in list(instance.keys()):
        if key not in allowed and not any(re.search(pattern, key) for pattern in schema.get("patternProperties", {})):
            instance.pop(key)
            n_removed += 1
            logger.info(f"Unspecified property removed from data object: {key}.")

    if n_removed > 0:
        logger.info(f"{n_removed} unspecified properties removed from data object.")


def _validate_alternatives_with_pruning(
    validator: Any,
    alternatives: list[JSONSchemaT],
    instance: DataObjectT,
    keyword: Literal["anyOf", "oneOf"],
) -> Iterator[Any]:
    """Prefer unchanged matches, falling back to isolated pruning candidates."""
    errors = []
    unpruned_matches: list[DataObjectT] = []
    pruned_matches: list[DataObjectT] = []
    for index, subschema in enumerate(alternatives):
        candidate = deepcopy(instance)
        candidate_errors = list(validator.descend(candidate, subschema, schema_path=index))
        if candidate_errors:
            errors.extend(candidate_errors)
        elif candidate == instance:
            unpruned_matches.append(candidate)
            if keyword == "anyOf":
                return
        else:
            pruned_matches.append(candidate)

    matches = unpruned_matches or pruned_matches
    if not matches:
        yield lazy.jsonschema.ValidationError(
            f"{instance!r} is not valid under any of the given schemas", context=errors
        )
        return
    if keyword == "oneOf" and len(matches) > 1:
        yield lazy.jsonschema.ValidationError(f"{instance!r} is valid under more than one of the given schemas")
        return

    if keyword == "oneOf":
        # An explicit dialect selects the stock validator while evolve retains reference scope.
        strict_validator = validator.evolve(
            schema={"$schema": _get_default_validator().META_SCHEMA["$id"], "oneOf": alternatives}
        )
        final_errors = list(strict_validator.iter_errors(matches[0]))
        if final_errors:
            yield from final_errors
            return

    if isinstance(instance, dict):
        instance.clear()
        instance.update(matches[0])
    elif isinstance(instance, list):
        instance[:] = matches[0]


def _validate_any_of_with_pruning(
    validator: Any, any_of: list[JSONSchemaT], instance: DataObjectT, schema: JSONSchemaT
) -> Iterator[Any]:
    yield from _validate_alternatives_with_pruning(validator, any_of, instance, "anyOf")


def _validate_one_of_with_discriminator(
    validator: Any, one_of: list[JSONSchemaT], instance: DataObjectT, schema: JSONSchemaT
) -> Iterator[Any]:
    """Validate a oneOf using the discriminator to select the correct variant.

    Standard oneOf tries all variants, which combined with in-place pruning
    can corrupt the instance (pruning from a failed variant removes properties
    needed by the correct variant). When a discriminator is present, this
    validator selects the matching variant directly. Without a discriminator,
    each variant is validated on an independent copy. Matches that need no
    pruning take precedence over matches that remove fields.
    """
    discriminator = schema.get("discriminator")
    if not discriminator or not isinstance(discriminator, dict) or not isinstance(instance, dict):
        yield from _validate_alternatives_with_pruning(validator, one_of, instance, "oneOf")
        return

    prop_name = discriminator.get("propertyName")
    mapping = discriminator.get("mapping", {})
    if not prop_name or prop_name not in instance or not mapping:
        yield from _validate_alternatives_with_pruning(validator, one_of, instance, "oneOf")
        return

    matched_ref = mapping.get(str(instance[prop_name]))
    if matched_ref is None:
        yield lazy.jsonschema.ValidationError(
            f"{instance[prop_name]!r} is not a valid value for discriminator {prop_name!r}",
        )
        return

    matched_schema = {"$ref": matched_ref}
    errs = list(validator.descend(instance, matched_schema))
    yield from errs


def extend_jsonschema_validator_with_pruning(validator):
    """Modify behavior of a jsonschema.Validator to use pruning.

    Validators extended using this function will prune extra
    fields, rather than raising a ValidationError, when encountering
    extra, unspecified fiends when `additionalProperties: False` is
    set in the validating schema.

    Alternatives are checked on independent copies so failed candidates cannot
    prune fields from later candidates. Unchanged matches take precedence over
    pruned matches. Selected oneOf results must match exactly one alternative
    without further pruning. Discriminated oneOf schemas select the correct variant directly.

    Args:
        validator (Type[jsonschema.Validator): A validator class
            to extend with pruning behavior.

    Returns:
        Type[jsonschema.Validator]: A validator class that will
            prune extra fields.
    """
    return lazy.jsonschema.validators.extend(
        validator,
        {
            "additionalProperties": prune_additional_properties,
            "anyOf": _validate_any_of_with_pruning,
            "oneOf": _validate_one_of_with_discriminator,
        },
    )


_NOT_DECIMAL = object()
_LEGACY_DECIMAL_PREFIX = r"^(?!^[-+.]*$)[+-]?0*"
# Linear-time syntax check for Decimal strings: sign, digits with an optional point, optional exponent.
_DECIMAL_STRING = re.compile(r"([+-]?)([0-9]*)(?:\.([0-9]*))?(?:[eE][+-]?[0-9]+)?")
_NON_FINITE = re.compile(r"[+-]?(?:inf(?:inity)?|s?nan[0-9]*)", re.IGNORECASE)


def _legacy_decimal_places(schema: dict) -> int | None | object:
    """Read the decimal places of an untagged Decimal schema from the string pattern pydantic < 2.14 emitted."""
    any_of = schema.get("anyOf")
    if not isinstance(any_of, list):
        return _NOT_DECIMAL
    # Pydantic can flatten a nullable Decimal into the same anyOf. An extra text or numeric
    # alternative is a genuine union, so its strings need to keep their ordinary meaning.
    branches = [item for item in any_of if item != {"type": "null"}]
    if len(branches) != 2 or not all(isinstance(item, dict) for item in branches):
        return _NOT_DECIMAL
    number, string = branches
    if string.get("type") == "number":
        number, string = string, number
    if number.get("type") != "number" or string.get("type") != "string":
        return _NOT_DECIMAL
    pattern = string.get("pattern")
    if isinstance(pattern, str) and pattern.startswith(_LEGACY_DECIMAL_PREFIX):
        return _match_legacy_decimal_suffix(pattern[len(_LEGACY_DECIMAL_PREFIX) :])
    return _NOT_DECIMAL


def _match_legacy_decimal_suffix(suffix: str) -> int | None | object:
    """Match the four regex templates emitted by Pydantic 2.12 and 2.13."""
    if suffix == r"\d*\.?\d*$":
        return None

    # Only the upper bounds vary between instances of each template.
    try:
        bounds = [int(bound) for bound in re.findall(r"\{[01],([0-9]+)\}", suffix)]
    except ValueError:
        return _NOT_DECIMAL

    match bounds:
        case [places]:
            expected = rf"\d*\.?\d{{0,{places}}}0*$"
        case [digits, width] if width == digits + 1:
            expected = rf"(?:\d{{0,{digits}}}|(?=[\d.]{{1,{width}}}0*$)\d*\.\d*0*$)"
            return None if suffix == expected else _NOT_DECIMAL
        case [whole, width, _, places] if width >= 1 and whole == max(0, width - 1 - places):
            expected = rf"(?:\d{{0,{whole}}}|(?=[\d.]{{1,{width}}}0*$)\d{{0,{whole}}}\.\d{{0,{places}}}0*$)"
        case _:
            return _NOT_DECIMAL
    return places if suffix == expected else _NOT_DECIMAL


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
    keywords = _get_default_validator().VALIDATORS.keys()
    if (schema.keys() & keywords) - (_SCALAR_KEYWORDS | {"anyOf"}) or any(
        not isinstance(branch, dict) or (branch.keys() & keywords) - _SCALAR_KEYWORDS for branch in schema["anyOf"]
    ):
        return None
    if DECIMAL_SCHEMA_KEY in schema:
        return validate_decimal_tag(schema[DECIMAL_SCHEMA_KEY])
    places = _legacy_decimal_places(schema)
    return None if places is _NOT_DECIMAL else {"decimal_places": places}


def _supported_places(places: Any) -> int | None:
    if isinstance(places, int) and not isinstance(places, bool) and 0 <= places <= MAX_DECIMAL_PLACES:
        return places
    return None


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
    whole, fraction = match.group(2), match.group(3) or ""
    if not whole and not fraction:
        return False
    if "e" in value or "E" in value:
        return True
    whole, fraction = whole.lstrip("0"), fraction.rstrip("0")
    return _fits_decimal_digits(len(whole), len(fraction), tag)


def _fits_decimal_digits(whole: int, fraction: int, tag: dict[str, Any]) -> bool:
    places, max_digits = tag.get("decimal_places"), tag.get("max_digits")
    if places is not None and fraction > places:
        return False
    if max_digits is not None:
        if whole + fraction > max_digits:
            return False
        if places is not None and whole > max(0, max_digits - places):
            return False
    return True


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
    if (
        type(raw_step) not in (int, float)
        or raw_step <= 0
        or (isinstance(raw_step, float) and not math.isfinite(raw_step))
    ):
        raise ValueError("multipleOf must be a positive finite number")
    step = Decimal(str(raw_step))
    return all(_is_multiple_of(Decimal(str(value)), step) for value in values)


def _decimal_alternatives(branches: list, *values: int | float | str | Decimal) -> list:
    """Keep alternatives whose multipleOf accepts each value exactly."""
    result = list(branches)
    for index, branch in enumerate(branches):
        if not isinstance(branch, dict) or "multipleOf" not in branch:
            continue
        if _accepts_decimal_step(branch["multipleOf"], *values):
            result[index] = {key: bound for key, bound in branch.items() if key != "multipleOf"}
        else:
            result[index] = False
    return result


@functools.lru_cache(maxsize=2)
def _validation_class(pruning: bool) -> type:
    base = _get_default_validator()
    if pruning:
        base = extend_jsonschema_validator_with_pruning(base)
    any_of = base.VALIDATORS["anyOf"]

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
        yield from any_of(validator, branches, value, schema)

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
    if not number.is_finite():
        if not tag.get("allow_inf_nan") or number.is_snan():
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
    error = next(_get_default_validator()(numeric_schema).iter_errors(result), None)
    if error is not None:
        raise ValueError(error.message)
    return result


def _normalize_validated_decimals(obj: DataObjectT, schema: JSONSchemaT) -> DataObjectT:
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
            keywords = node.keys() & _get_default_validator().VALIDATORS.keys()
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
            elif isinstance(value, list) and "items" in node and "prefixItems" not in node:
                for index, item in enumerate(value):
                    value[index] = visit(item, node["items"], (*path, index))
            break
        return value

    return visit(obj, schema, ())


def _get_decimal_info_from_anyof(schema: dict) -> tuple[bool, int | None]:
    """Check if schema is a Decimal anyOf and extract decimal places.

    Returns (is_decimal, decimal_places) where decimal_places is None if no constraint.
    """
    if "anyOf" in schema and DECIMAL_SCHEMA_KEY in schema:
        tag = validate_decimal_tag(schema[DECIMAL_SCHEMA_KEY])
        return True, _supported_places(tag.get("decimal_places"))
    any_of = schema.get("anyOf")
    if not isinstance(any_of, list):
        return False, None

    has_number = any(item.get("type") == "number" for item in any_of)
    if not has_number:
        return False, None

    for item in any_of:
        if item.get("type") == "string" and "pattern" in item:
            match = re.search(r"\\d\{0,(\d+)\}", item["pattern"])
            if match:
                return True, int(match.group(1))
            return True, None  # Decimal without precision constraint
    return False, None


def normalize_decimal_fields(obj: DataObjectT, schema: JSONSchemaT) -> DataObjectT:
    """Apply legacy Decimal normalization to a dictionary in place, without validating it.

    Use `validate` for schema-aware normalization of nested records and unions.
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
            is_decimal, decimal_places = _get_decimal_info_from_anyof(field_schema)
            if is_decimal:
                d = Decimal(str(value))
                if decimal_places is not None:
                    d = d.quantize(Decimal((0, (1,), -decimal_places)), rounding=ROUND_HALF_UP)
                obj[key] = float(d)

    return obj


## We don't expect the outer data type (e.g. dict, list, or const) to be
## modified by the pruning action.
@overload
def validate(
    obj: dict[str, Any],
    schema: JSONSchemaT,
    pruning: bool = False,
    no_extra_properties: bool = False,
) -> dict[str, Any]: ...


@overload
def validate(
    obj: list[Any],
    schema: JSONSchemaT,
    pruning: bool = False,
    no_extra_properties: bool = False,
) -> list[Any]: ...


@overload
def validate(
    obj: T_primitive,
    schema: JSONSchemaT,
    pruning: bool = False,
    no_extra_properties: bool = False,
) -> T_primitive: ...


def validate(
    obj: DataObjectT,
    schema: JSONSchemaT,
    pruning: bool = False,
    no_extra_properties: bool = False,
) -> DataObjectT:
    """Validate a data object against a JSONSchema.

    Args:
        obj (DataObjectT): A data structure to validate against the
            schema.
        schema: (JSONSchemaT): A valid JSONSchema to use to validate
            the provided data object.
        pruning (bool): If set to `True`, then the default behavior for
            `additionalProperties: False` is set to prune non-specified
            properties instead of raising a ValidationError.
            Default: `False`.
        no_extra_properties (bool): If set to `True`, then
            `additionalProperties: False` is set on all the schema
            and its record sub-schemas where no explicit setting exists.
            Declared dictionary schemas and explicit `additionalProperties`
            settings are preserved. Default: `False`.

    Raises:
        JSONSchemaValidationError: This exception raised in the
            event that the JSONSchema doesn't match the provided
            schema.
    """
    final_object = deepcopy(obj)
    if no_extra_properties:
        schema = forbid_additional_properties(schema)

    try:
        _validation_class(pruning)(schema).validate(final_object)
    except lazy.jsonschema.ValidationError as exc:
        raise JSONSchemaValidationError(str(exc), path=exc.absolute_path) from exc

    return _normalize_validated_decimals(final_object, schema)
