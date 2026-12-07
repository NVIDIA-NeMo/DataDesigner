# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Iterator
from contextvars import ContextVar
from copy import deepcopy
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal, overload

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.type_helpers import DECIMAL_SCHEMA_KEY, MAX_DECIMAL_PLACES, iter_subschemas
from data_designer.engine.processing.gsonschema.exceptions import JSONSchemaValidationError
from data_designer.engine.processing.gsonschema.schema_transformers import forbid_additional_properties
from data_designer.engine.processing.gsonschema.types import DataObjectT, JSONSchemaT, T_primitive


@functools.lru_cache(maxsize=1)
def _get_default_validator() -> type:
    return lazy.jsonschema.Draft202012Validator


logger = logging.getLogger(__name__)

# Decimal fields accepted during validation, as (path, decimal places). Each union candidate records into its own
# list, and only the selected candidate's records are kept. The values are rounded once the whole schema has validated.
_pending_decimals: ContextVar[list[tuple[tuple[Any, ...], int | None]] | None] = ContextVar(
    "_pending_decimals", default=None
)
# The path of the value being validated, from the root of the validated object.
_current_path: ContextVar[tuple[Any, ...]] = ContextVar("_current_path", default=())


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
) -> tuple[list[Any], list[tuple[tuple[Any, ...], int | None]]]:
    """Validate one alternative, keeping the Decimal fields it records apart from everyone else's."""
    token = _pending_decimals.set([] if _pending_decimals.get() is not None else None)
    try:
        errors = list(validator.descend(instance, subschema, schema_path=index))
        return errors, _pending_decimals.get() or []
    finally:
        _pending_decimals.reset(token)


def _keep_decimals(records: list[tuple[tuple[Any, ...], int | None]]) -> None:
    pending = _pending_decimals.get()
    if pending is not None:
        pending.extend(records)


def _converts_string(instance: Any, records: list[tuple[tuple[Any, ...], int | None]]) -> bool:
    """Whether a branch would turn this string into a number: a Decimal field accepted the string itself."""
    here = _current_path.get()
    return isinstance(instance, str) and any(path == here for path, _ in records)


def _first_keeping_strings(instance: Any, matches: list[Any]) -> Any:
    """Pick the first match, preferring one that keeps a string as a string (like pydantic's smart unions, where `str`
    wins over `Decimal` for string input)."""
    return next((match for match in matches if not _converts_string(instance, match[-1])), matches[0])


def _validate_alternatives_with_pruning(
    validator: Any,
    alternatives: list[JSONSchemaT],
    instance: DataObjectT,
    keyword: Literal["anyOf", "oneOf"],
) -> Iterator[Any]:
    """Prefer unchanged matches, falling back to isolated pruning candidates."""
    errors = []
    unpruned_matches: list[tuple[int, DataObjectT, list[Any]]] = []
    pruned_matches: list[tuple[int, DataObjectT, list[Any]]] = []
    for index, subschema in enumerate(alternatives):
        candidate = deepcopy(instance)
        candidate_errors, records = _descend_isolated(validator, candidate, subschema, index)
        if candidate_errors:
            errors.extend(candidate_errors)
        elif candidate == instance:
            unpruned_matches.append((index, candidate, records))
            if keyword == "anyOf" and not _converts_string(instance, records):
                _keep_decimals(records)
                return
        else:
            pruned_matches.append((index, candidate, records))

    matches = unpruned_matches or pruned_matches
    if not matches:
        yield lazy.jsonschema.ValidationError(
            f"{instance!r} is not valid under any of the given schemas", context=errors
        )
        return
    if keyword == "oneOf" and len(matches) > 1:
        yield lazy.jsonschema.ValidationError(f"{instance!r} is valid under more than one of the given schemas")
        return

    index, selected, records = _first_keeping_strings(instance, matches) if keyword == "anyOf" else matches[0]
    if keyword == "oneOf":
        # An explicit dialect selects the stock validator while evolve retains reference scope.
        strict_validator = validator.evolve(
            schema={"$schema": _get_default_validator().META_SCHEMA["$id"], "oneOf": alternatives}
        )
        final_errors = list(strict_validator.iter_errors(selected))
        if final_errors:
            yield from final_errors
            return

    # Records are paths, so they stay valid when the selected candidate's contents move into the instance.
    _keep_decimals(records)
    if isinstance(instance, dict):
        instance.clear()
        instance.update(selected)
    elif isinstance(instance, list):
        instance[:] = selected


def _validate_alternatives(
    validator: Any, alternatives: list[JSONSchemaT], instance: DataObjectT, keyword: Literal["anyOf", "oneOf"]
) -> Iterator[Any]:
    """Stock anyOf/oneOf semantics (no pruning), keeping only the matching alternative's Decimal fields."""
    errors = []
    matches: list[tuple[int, list[Any]]] = []
    for index, subschema in enumerate(alternatives):
        candidate_errors, records = _descend_isolated(validator, instance, subschema, index)
        if candidate_errors:
            errors.extend(candidate_errors)
            continue
        matches.append((index, records))
        if keyword == "anyOf" and not _converts_string(instance, records):
            break
    if not matches:
        yield lazy.jsonschema.ValidationError(
            f"{instance!r} is not valid under any of the given schemas", context=errors
        )
        return
    if keyword == "oneOf" and len(matches) > 1:
        reprs = ", ".join(repr(alternatives[index]) for index, _ in matches)
        yield lazy.jsonschema.ValidationError(f"{instance!r} is valid under each of {reprs}")
        return
    _keep_decimals(_first_keeping_strings(instance, matches)[1])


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
    if not isinstance(any_of, list) or not any(
        isinstance(item, dict) and item.get("type") == "number" for item in any_of
    ):
        return _NOT_DECIMAL
    for item in any_of:
        if isinstance(item, dict) and item.get("type") == "string":
            pattern = item.get("pattern")
            if isinstance(pattern, str) and pattern.startswith(_LEGACY_DECIMAL_PREFIX):
                places = _match_legacy_decimal_suffix(pattern[len(_LEGACY_DECIMAL_PREFIX) :])
                if places is not _NOT_DECIMAL:
                    return places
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
    return _NOT_DECIMAL if places is _NOT_DECIMAL else {"decimal_places": places, "legacy": True}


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
    places, max_digits = tag.get("decimal_places"), tag.get("max_digits")
    if places is not None and len(fraction) > places:
        return False
    if max_digits is not None:
        if len(whole) + len(fraction) > max_digits:
            return False
        if places is not None and len(whole) > max(0, max_digits - places):
            return False
    return True


def _descend_child(validator: Any, container: Any, key: Any, subschema: Any, **kwargs: Any) -> Iterator[Any]:
    token = _current_path.set((*_current_path.get(), key))
    try:
        errors = list(validator.descend(container[key], subschema, path=key, **kwargs))
    finally:
        _current_path.reset(token)
    yield from errors


def _properties(validator: Any, properties: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
    if validator.is_type(instance, "object"):
        for key, subschema in properties.items():
            if key in instance:
                yield from _descend_child(validator, instance, key, subschema, schema_path=key)


def _pattern_properties(validator: Any, patterns: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
    if validator.is_type(instance, "object"):
        for pattern, subschema in patterns.items():
            for key in list(instance):
                if re.search(pattern, key):
                    yield from _descend_child(validator, instance, key, subschema, schema_path=pattern)


def _additional_properties(base: Any) -> Any:
    def keyword(validator: Any, extra: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        if not isinstance(extra, dict) or not validator.is_type(instance, "object"):
            yield from base(validator, extra, instance, schema)
            return
        declared = schema.get("properties", {})
        patterns = schema.get("patternProperties", {})
        for key in list(instance):
            if key not in declared and not any(re.search(pattern, key) for pattern in patterns):
                yield from _descend_child(validator, instance, key, extra)

    return keyword


def _items(base: Any) -> Any:
    def keyword(validator: Any, items: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        if items is False or not validator.is_type(instance, "array"):
            yield from base(validator, items, instance, schema)
            return
        for index in range(len(schema.get("prefixItems", [])), len(instance)):
            yield from _descend_child(validator, instance, index, items)

    return keyword


def _prefix_items(validator: Any, prefix_items: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
    if validator.is_type(instance, "array"):
        for index, subschema in enumerate(prefix_items[: len(instance)]):
            yield from _descend_child(validator, instance, index, subschema, schema_path=index)


def _rounded(value: Any, places: int | None) -> Any:
    """Convert a Decimal field's value to a float, rounded to its decimal places. Values the default Decimal context
    can't represent at that precision are left as they are."""
    try:
        d = Decimal(str(value))
        if places is not None:
            d = d.quantize(Decimal((0, (1,), -places)), rounding=ROUND_HALF_UP)
    except InvalidOperation:
        return value
    return float(d)


def _any_of_with_decimals(alternatives: Any) -> Any:
    def keyword(validator: Any, any_of: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        """Validate an anyOf; if it is a Decimal field that accepts the value, record the value's path."""
        errors = list(alternatives(validator, any_of, instance, "anyOf"))
        yield from errors
        tag = _decimal_tag(schema)
        if errors or tag is _NOT_DECIMAL or isinstance(instance, bool) or not isinstance(instance, (int, float, str)):
            return
        if isinstance(instance, str) and not tag.get("legacy") and not _is_decimal_string(instance, tag):
            yield lazy.jsonschema.ValidationError(f"{instance!r} is not a valid decimal for this field")
            return
        # Only the path and precision are recorded: no arithmetic until validation has picked the winning branches.
        _keep_decimals([(_current_path.get(), _supported_places(tag.get("decimal_places")))])

    return keyword


def _one_of(alternatives: Any) -> Any:
    def keyword(validator: Any, one_of: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        yield from alternatives(validator, one_of, instance, "oneOf")

    return keyword


def _without_decimals(base: Any) -> Any:
    """Wrap a keyword that only inspects values (`not`, `contains`, `propertyNames`, `unevaluated*`) so it records
    nothing."""

    def keyword(validator: Any, value: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        token = _pending_decimals.set(None)
        try:
            errors = list(base(validator, value, instance, schema))
        finally:
            _pending_decimals.reset(token)
        yield from errors

    return keyword


def _if_with_decimals(validator: Any, if_schema: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
    """Like the stock `if`, but only the condition check records nothing; the selected then/else branch still does."""
    token = _pending_decimals.set(None)
    try:
        matches_if = validator.evolve(schema=if_schema).is_valid(instance)
    finally:
        _pending_decimals.reset(token)
    branch = "then" if matches_if else "else"
    if branch in schema:
        yield from validator.descend(instance, schema[branch], schema_path=branch)


def _unevaluated_properties(validator: Any, extra: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
    """Like the stock keyword, but only the probes that find the evaluated keys record nothing; the unevaluated
    values are validated (and record their Decimals) at their own paths."""
    from jsonschema._utils import extras_msg, find_evaluated_property_keys_by_schema

    if not validator.is_type(instance, "object"):
        return
    token = _pending_decimals.set(None)
    try:
        # The stock probe also counts keys that `unevaluatedProperties` itself accepts, which would skip them here.
        others = {key: value for key, value in schema.items() if key != "unevaluatedProperties"}
        evaluated = find_evaluated_property_keys_by_schema(validator, instance, others)
    finally:
        _pending_decimals.reset(token)
    invalid = [
        key
        for key in list(instance)
        if key not in evaluated and any(True for _ in _descend_child(validator, instance, key, extra, schema_path=key))
    ]
    if not invalid:
        return
    if extra is False:
        message = "Unevaluated properties are not allowed (%s %s unexpected)"
        yield lazy.jsonschema.ValidationError(message % extras_msg(sorted(invalid, key=str)))
    else:
        message = "Unevaluated properties are not valid under the given schema (%s %s unevaluated and invalid)"
        yield lazy.jsonschema.ValidationError(message % extras_msg(invalid))


def _extend_with_decimals(validator: type, pruning: bool) -> type:
    keywords = validator.VALIDATORS
    alternatives = _validate_alternatives_with_pruning if pruning else _validate_alternatives
    return lazy.jsonschema.validators.extend(
        validator,
        {
            "anyOf": _any_of_with_decimals(alternatives),
            # With pruning, a discriminator picks the oneOf branch; without it, oneOf keeps its exactly-one rule.
            "oneOf": _validate_one_of_with_discriminator if pruning else _one_of(alternatives),
            "properties": _properties,
            "patternProperties": _pattern_properties,
            "additionalProperties": _additional_properties(keywords["additionalProperties"]),
            "items": _items(keywords["items"]),
            "prefixItems": _prefix_items,
            "not": _without_decimals(keywords["not"]),
            "if": _if_with_decimals,
            "contains": _without_decimals(keywords["contains"]),
            "propertyNames": _without_decimals(keywords["propertyNames"]),
            "unevaluatedProperties": _unevaluated_properties,
            "unevaluatedItems": _without_decimals(keywords["unevaluatedItems"]),
        },
    )


def _apply_decimals(obj: Any, records: list[tuple[tuple[Any, ...], int | None]]) -> Any:
    """Round each recorded Decimal field that is still present in the validated object."""
    for path, places in dict(records).items():
        if not path:
            obj = _rounded(obj, places) if not isinstance(obj, bool) else obj
            continue
        container = obj
        for key in path[:-1]:
            try:
                container = container[key]
            except (KeyError, IndexError, TypeError):
                container = None
                break
        key = path[-1]
        if isinstance(container, dict) and key in container or isinstance(container, list) and key < len(container):
            value = container[key]
            if isinstance(value, (int, float, str)) and not isinstance(value, bool):
                container[key] = _rounded(value, places)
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

    pending: list[tuple[tuple[Any, ...], int | None]] = []
    token = _pending_decimals.set(pending if has_decimals else None)
    path_token = _current_path.set(())
    try:
        validator(schema).validate(final_object)
    except lazy.jsonschema.ValidationError as exc:
        raise JSONSchemaValidationError(str(exc)) from exc
    finally:
        _current_path.reset(path_token)
        _pending_decimals.reset(token)

    # Decimals are rounded only after every constraint has checked the original values, and only for the branches
    # validation selected. Paths that pruning removed are skipped.
    final_object = _apply_decimals(final_object, pending)

    return final_object
