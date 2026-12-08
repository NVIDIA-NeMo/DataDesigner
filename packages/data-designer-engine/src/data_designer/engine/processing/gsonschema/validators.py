# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import logging
import math
import re
from collections.abc import Iterator
from contextvars import ContextVar
from copy import deepcopy
from decimal import ROUND_HALF_UP, Context, Decimal, DecimalException
from fractions import Fraction
from typing import Any, Literal, TypeGuard, overload

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.type_helpers import DECIMAL_SCHEMA_KEY, MAX_DECIMAL_PLACES, iter_subschemas
from data_designer.engine.processing.gsonschema.exceptions import JSONSchemaValidationError
from data_designer.engine.processing.gsonschema.schema_transformers import forbid_additional_properties
from data_designer.engine.processing.gsonschema.types import DataObjectT, JSONSchemaT, T_primitive


@functools.lru_cache(maxsize=1)
def _get_default_validator() -> type:
    return lazy.jsonschema.Draft202012Validator


logger = logging.getLogger(__name__)

# Each union candidate records its normalized values. Only the selected candidate's values are written.
_DecimalConversions = list[tuple[tuple[Any, ...], float]]
_pending_decimals: ContextVar[_DecimalConversions | None] = ContextVar("_pending_decimals", default=None)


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


def _descend_isolated(
    validator: Any, instance: Any, subschema: Any, index: int
) -> tuple[list[Any], _DecimalConversions]:
    """Validate one alternative, keeping the Decimal fields it records apart from everyone else's."""
    token = _pending_decimals.set([] if _pending_decimals.get() is not None else None)
    try:
        errors = list(validator.descend(instance, subschema, schema_path=index))
        return errors, _pending_decimals.get() or []
    finally:
        _pending_decimals.reset(token)


def _keep_decimals(records: _DecimalConversions) -> None:
    pending = _pending_decimals.get()
    if pending is not None:
        pending.extend(records)


def _converts_string(instance: Any, records: _DecimalConversions) -> TypeGuard[str]:
    """Whether a branch would turn this string into a number: a Decimal field accepted the string itself."""
    return isinstance(instance, str) and any(not path for path, _ in records)


def _no_retrieval(uri: str) -> Any:
    raise lazy.referencing_exceptions.NoSuchResource(ref=uri)


def _matches_string_alternative(validator: Any, instance: str, alternatives: list[JSONSchemaT]) -> bool:
    """Prefer a string-preserving match only if it can be decided from resources already in scope."""
    if not alternatives:
        return False
    # Keep the current resource and dynamic scope, changing only how missing resources are retrieved.
    evolve = lazy.attrs.evolve
    resolver = validator._resolver
    registry = evolve(resolver._registry, retrieve=_no_retrieval)
    local = evolve(validator, resolver=None, registry=registry, _resolver=evolve(resolver, registry=registry))
    for index, subschema in enumerate(alternatives):
        try:
            errors, records = _descend_isolated(local, instance, subschema, index)
        except lazy.referencing_exceptions.Unresolvable:
            continue
        if not errors and not _converts_string(instance, records):
            return True
    return False


def _validate_alternatives(
    validator: Any,
    alternatives: list[JSONSchemaT],
    instance: DataObjectT,
    keyword: Literal["anyOf", "oneOf"],
    *,
    pruning: bool = True,
    strict_type: type | None = None,
) -> Iterator[Any]:
    """Keep conversions from the same candidate that wins ordinary validation and pruning."""
    errors = []
    unchanged: list[tuple[Any, _DecimalConversions]] = []
    pruned: list[tuple[Any, _DecimalConversions]] = []
    for index, subschema in enumerate(alternatives):
        candidate = deepcopy(instance) if pruning else instance
        candidate_errors, records = _descend_isolated(validator, candidate, subschema, index)
        if candidate_errors:
            errors.extend(candidate_errors)
        elif not pruning or candidate == instance:
            if keyword == "anyOf":
                if _converts_string(instance, records) and _matches_string_alternative(
                    validator, instance, alternatives[index + 1 :]
                ):
                    return
                _keep_decimals(records)
                return
            unchanged.append((candidate, records))
        else:
            pruned.append((candidate, records))

    matches = unchanged or pruned
    if not matches:
        yield lazy.jsonschema.ValidationError(
            f"{instance!r} is not valid under any of the given schemas", context=errors
        )
        return
    if keyword == "oneOf" and len(matches) > 1:
        yield lazy.jsonschema.ValidationError(f"{instance!r} is valid under more than one of the given schemas")
        return

    selected, records = matches[0]
    if pruning and keyword == "oneOf":
        # Recheck the pruned result without pruning or recording a second set of conversions.
        strict = (strict_type or _get_default_validator())(
            {"oneOf": alternatives},
            _resolver=validator._resolver,
            resolver=validator._ref_resolver,
            format_checker=validator.format_checker,
            registry=validator._registry,
        )
        token = _pending_decimals.set(None)
        try:
            final_errors = list(strict.iter_errors(selected))
        finally:
            _pending_decimals.reset(token)
        if final_errors:
            yield from final_errors
            return

    _keep_decimals(records)
    if pruning and selected is not instance:
        if isinstance(instance, dict):
            instance.clear()
            instance.update(selected)
        elif isinstance(instance, list):
            instance[:] = selected


def _validate_any_of_with_pruning(
    validator: Any, any_of: list[JSONSchemaT], instance: DataObjectT, schema: JSONSchemaT
) -> Iterator[Any]:
    yield from _validate_alternatives(validator, any_of, instance, "anyOf")


def _validate_one_of_with_discriminator(
    validator: Any,
    one_of: list[JSONSchemaT],
    instance: DataObjectT,
    schema: JSONSchemaT,
    *,
    strict_type: type | None = None,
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
        yield from _validate_alternatives(validator, one_of, instance, "oneOf", strict_type=strict_type)
        return

    prop_name = discriminator.get("propertyName")
    mapping = discriminator.get("mapping", {})
    if not prop_name or prop_name not in instance or not mapping:
        yield from _validate_alternatives(validator, one_of, instance, "oneOf", strict_type=strict_type)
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


@functools.lru_cache(maxsize=1)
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


def _decimal_tag(schema: Any) -> dict[str, Any] | object:
    """Return the Decimal constraints of a schema node, or `_NOT_DECIMAL` if it isn't a Decimal field."""
    if not isinstance(schema, dict):
        return _NOT_DECIMAL
    if DECIMAL_SCHEMA_KEY in schema:
        tag = schema[DECIMAL_SCHEMA_KEY]
        return tag if isinstance(tag, dict) else {}
    places = _legacy_decimal_places(schema)
    return _NOT_DECIMAL if places is _NOT_DECIMAL else {"decimal_places": places}


def _supported_places(places: Any) -> int | None:
    if isinstance(places, int) and not isinstance(places, bool) and 0 <= places <= MAX_DECIMAL_PLACES:
        return places
    return None


def _has_decimal_fields(schema: Any) -> bool:
    if _decimal_tag(schema) is not _NOT_DECIMAL:
        return True
    return any(_has_decimal_fields(child) for _, child in iter_subschemas(schema))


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


class _ChildPaths:
    """Delegate validation and collect conversions only from descents that apply to an output value."""

    def __init__(self, validator: Any, pending: _DecimalConversions) -> None:
        self.validator = validator
        self.pending = pending

    def __getattr__(self, name: str) -> Any:
        return getattr(self.validator, name)

    def descend(
        self, instance: Any, schema: Any, path: Any = None, schema_path: Any = None, **kwargs: Any
    ) -> Iterator[Any]:
        errors = self.validator.descend(instance, schema, path=path, schema_path=schema_path, **kwargs)
        # jsonschema's if keyword descends into the selected branch without changing the instance path.
        if path is None and schema_path not in ("then", "else"):
            yield from errors  # A validity probe, e.g. while locating unevaluated keys.
            return
        children: _DecimalConversions = []
        token = _pending_decimals.set(children)
        try:
            failures = list(errors)
        finally:
            _pending_decimals.reset(token)
        if not failures:
            prefix = () if path is None else (path,)
            self.pending.extend((prefix + child, number) for child, number in children)
        yield from failures


def _unevaluated_items_with_paths(
    validator: _ChildPaths, item_schema: JSONSchemaT, instance: DataObjectT, schema: JSONSchemaT
) -> Iterator[Any]:
    if not validator.is_type(instance, "array"):
        return
    # The stock keyword probes each item without its index. Keep those probes for sibling keywords
    # and descend at the actual index when applying this keyword's schema.
    siblings = {key: value for key, value in schema.items() if key != "unevaluatedItems"}
    evaluated = set(lazy.jsonschema._utils.find_evaluated_item_indexes_by_schema(validator, instance, siblings))
    invalid = []
    for index, item in enumerate(instance):
        if index not in evaluated and any(validator.descend(item, item_schema, path=index)):
            invalid.append(item)
    if invalid:
        yield lazy.jsonschema.ValidationError(
            "Unevaluated items are not allowed (%s %s unexpected)" % lazy.jsonschema._utils.extras_msg(invalid)
        )


def _with_child_paths(name: str, base: Any) -> Any:
    def keyword(validator: Any, value: Any, instance: Any, schema: Any) -> Iterator[Any]:
        pending = _pending_decimals.get()
        if pending is None:
            yield from base(validator, value, instance, schema)
            return
        if name == "unevaluatedProperties":
            # Have the stock keyword visit the remaining values with their paths. Otherwise its
            # preliminary scan counts values accepted by this very keyword as already evaluated.
            schema = {k: v for k, v in schema.items() if k != name}
        token = _pending_decimals.set(None)
        try:
            handler = _unevaluated_items_with_paths if name == "unevaluatedItems" and isinstance(value, dict) else base
            errors = list(handler(_ChildPaths(validator, pending), value, instance, schema))
        finally:
            _pending_decimals.reset(token)
        yield from errors

    return keyword


def _is_multiple_of(number: Decimal, step: Decimal) -> bool:
    if not number.is_finite():
        return False
    if not number:
        return True
    # Bound the exponent before expanding a Decimal into a fraction.
    if number.adjusted() > 308:
        raise ValueError("Decimal exceeds the finite float range")
    return number.copy_abs() >= step and Fraction(number) % Fraction(step) == 0


def _decimal_alternatives(branches: list, *values: int | float | str | Decimal) -> list:
    """Keep alternatives whose multipleOf accepts each value exactly."""
    result = list(branches)
    for index, branch in enumerate(branches):
        if not isinstance(branch, dict) or "multipleOf" not in branch:
            continue
        step = Decimal(str(branch["multipleOf"]))
        if not step.is_finite() or step <= 0:
            raise ValueError("multipleOf must be a positive finite number")
        if all(_is_multiple_of(Decimal(str(value)), step) for value in values):
            result[index] = {key: bound for key, bound in branch.items() if key != "multipleOf"}
        else:
            result[index] = False
    return result


def _decimal_number(validator: Any, schema: dict, tag: dict[str, Any], value: int | float | str) -> float:
    """Return the canonical numeric output, or fail validation at this field."""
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
    numeric_validator = validator.evolve(
        schema={**numeric_schema, "$schema": _get_default_validator().META_SCHEMA["$id"]}
    )
    error = next(numeric_validator.iter_errors(result), None)
    if error is not None:
        raise ValueError(error.message)
    return result


def _any_of_with_decimals(alternatives: Any) -> Any:
    def keyword(validator: Any, any_of: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        """Validate an anyOf; if it is a Decimal field that accepts the value, record the value's path."""
        tag = _decimal_tag(schema)
        if tag is _NOT_DECIMAL or isinstance(instance, bool) or not isinstance(instance, (int, float, str)):
            yield from alternatives(validator, any_of, instance, "anyOf")
            return
        if isinstance(instance, str) and not _is_decimal_string(instance, tag):
            yield lazy.jsonschema.ValidationError(f"{instance!r} is not a valid Decimal string")
            return
        try:
            branches = _decimal_alternatives(any_of, instance)
            errors = list(alternatives(validator, branches, instance, "anyOf"))
            if errors:
                yield from errors
                return
            number = _decimal_number(validator, schema, tag, instance)
        except (DecimalException, ValueError, OverflowError) as exc:
            yield lazy.jsonschema.ValidationError(f"Invalid Decimal: {exc}", cause=exc)
            return
        _keep_decimals([((), number)])

    return keyword


def _one_of(alternatives: Any) -> Any:
    def keyword(validator: Any, one_of: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        yield from alternatives(validator, one_of, instance, "oneOf")

    return keyword


@functools.lru_cache(maxsize=2)
def _extend_with_decimals(validator: type, pruning: bool) -> type:
    keywords = validator.VALIDATORS
    alternatives = functools.partial(_validate_alternatives, pruning=pruning)
    return lazy.jsonschema.validators.extend(
        validator,
        {
            "anyOf": _any_of_with_decimals(alternatives),
            # With pruning, a discriminator picks the oneOf branch; without it, oneOf keeps its exactly-one rule.
            "oneOf": functools.partial(
                _validate_one_of_with_discriminator, strict_type=_extend_with_decimals(_get_default_validator(), False)
            )
            if pruning
            else _one_of(alternatives),
            **{
                name: _with_child_paths(name, keywords[name])
                for name in (
                    "properties",
                    "patternProperties",
                    "additionalProperties",
                    "items",
                    "prefixItems",
                    "if",
                    "not",
                    "contains",
                    "propertyNames",
                    "unevaluatedProperties",
                    "unevaluatedItems",
                )
            },
        },
    )


def _apply_decimals(obj: Any, records: _DecimalConversions) -> Any:
    """Apply conversions after every constraint has seen the original data."""
    for path, number in records:
        if not path:
            obj = number
            continue
        parent = obj
        try:
            for key in path[:-1]:
                parent = parent[key]
            if isinstance(parent, dict) and path[-1] not in parent:
                continue
            parent[path[-1]] = number
        except (KeyError, IndexError, TypeError):
            continue  # A selected pruning branch removed this field.
    return obj


def _get_decimal_info_from_anyof(schema: dict) -> tuple[bool, int | None]:
    """Check if schema is a Decimal anyOf and extract decimal places.

    Returns (is_decimal, decimal_places) where decimal_places is None if no constraint.
    """
    if DECIMAL_SCHEMA_KEY in schema:
        tag = _decimal_tag(schema)
        if isinstance(tag, dict):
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
    validator = _get_default_validator()
    if pruning:
        validator = extend_jsonschema_validator_with_pruning(validator)

    if no_extra_properties:
        schema = forbid_additional_properties(schema)

    has_decimals = _has_decimal_fields(schema)
    if has_decimals:
        validator = _extend_with_decimals(validator, pruning)

    pending: _DecimalConversions = []
    token = _pending_decimals.set(pending if has_decimals else None)
    try:
        validator(schema).validate(final_object)
    except lazy.jsonschema.ValidationError as exc:
        raise JSONSchemaValidationError(str(exc), path=exc.absolute_path) from exc
    finally:
        _pending_decimals.reset(token)

    return _apply_decimals(final_object, pending)
