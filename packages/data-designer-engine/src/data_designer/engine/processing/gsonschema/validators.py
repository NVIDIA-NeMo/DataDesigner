# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Iterator
from contextvars import ContextVar
from copy import deepcopy
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal, overload

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.type_helpers import DECIMAL_SCHEMA_KEY
from data_designer.engine.processing.gsonschema.exceptions import JSONSchemaValidationError
from data_designer.engine.processing.gsonschema.schema_transformers import forbid_additional_properties
from data_designer.engine.processing.gsonschema.types import DataObjectT, JSONSchemaT, T_primitive


@functools.lru_cache(maxsize=1)
def _get_default_validator() -> type:
    return lazy.jsonschema.Draft202012Validator


logger = logging.getLogger(__name__)

# Decimal roundings found during validation, as [container, key, rounded value]. They are written only after the whole
# schema has validated the original values, and only into containers that end up in the validated object.
_pending_decimals: ContextVar[list[list[Any]] | None] = ContextVar("_pending_decimals", default=None)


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
    unpruned_matches: list[tuple[int, DataObjectT]] = []
    pruned_matches: list[tuple[int, DataObjectT]] = []
    pending = _pending_decimals.get()
    for index, subschema in enumerate(alternatives):
        candidate = deepcopy(instance)
        n_pending = len(pending) if pending is not None else 0
        candidate_errors = list(validator.descend(candidate, subschema, schema_path=index))
        rounds = pending is not None and len(pending) > n_pending
        if candidate_errors:
            errors.extend(candidate_errors)
        elif candidate == instance and not rounds:
            unpruned_matches.append((index, candidate))
            if keyword == "anyOf":
                return
        else:
            pruned_matches.append((index, candidate))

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
        index, selected = matches[0]
        final_errors = list(strict_validator.iter_errors(selected))
        if final_errors:
            yield from final_errors
            return

    selected = matches[0][1]
    if pending is not None:
        # The selected candidate's contents move into the instance, so its own roundings now target the instance.
        for entry in pending:
            if entry[0] is selected:
                entry[0] = instance
    if isinstance(instance, dict):
        instance.clear()
        instance.update(selected)
    elif isinstance(instance, list):
        instance[:] = selected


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
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions")
_SCHEMA_CHILDREN = (*_SCHEMA_MAPS, "additionalProperties", "anyOf", "oneOf", "allOf", "items", "prefixItems")


def _legacy_decimal_places(schema: dict) -> int | None | object:
    """Read the decimal places of an untagged Decimal schema from the string pattern pydantic < 2.14 emitted."""
    any_of = schema.get("anyOf")
    if not isinstance(any_of, list) or not any(
        isinstance(item, dict) and item.get("type") == "number" for item in any_of
    ):
        return _NOT_DECIMAL
    for item in any_of:
        if isinstance(item, dict) and item.get("type") == "string" and "pattern" in item:
            # The decimal places follow the decimal point; with max_digits the pattern starts with the integer places.
            match = re.search(r"\\\.\??\\d\{0,(\d+)\}", item["pattern"])
            return int(match.group(1)) if match else None
    return _NOT_DECIMAL


def _decimal_places(schema: Any) -> int | None | object:
    if not isinstance(schema, dict):
        return _NOT_DECIMAL
    if DECIMAL_SCHEMA_KEY in schema:
        return (schema[DECIMAL_SCHEMA_KEY] or {}).get("decimal_places")
    return _legacy_decimal_places(schema)


def _has_decimal_fields(schema: Any) -> bool:
    if isinstance(schema, list):
        return any(_has_decimal_fields(child) for child in schema)
    if not isinstance(schema, dict):
        return False
    if _decimal_places(schema) is not _NOT_DECIMAL:
        return True
    return any(
        _has_decimal_fields(list(child.values()) if key in _SCHEMA_MAPS else child)
        for key, child in schema.items()
        if key in _SCHEMA_CHILDREN and isinstance(child, (dict, list))
    )


def _is_valid_under(validator: Any, schema: Any, value: Any) -> bool:
    # An explicit dialect selects the stock validator while evolve retains reference scope.
    return validator.evolve(
        schema={"$schema": _get_default_validator().META_SCHEMA["$id"], "anyOf": [schema]}
    ).is_valid(value)


def _enter_scope(validator: Any, schema: Any) -> Any:
    """Return the validator scoped to a subschema that declares its own `$id`, like `descend` does."""
    if isinstance(schema, dict) and isinstance(schema.get("$id"), str):
        from referencing.jsonschema import DRAFT202012  # installed with jsonschema; imported lazily like it

        resource = DRAFT202012.create_resource(schema)
        return validator.evolve(schema=schema, _resolver=validator._resolver.in_subresource(resource))
    return validator


def _resolve_ref(validator: Any, schema: Any) -> tuple[Any, Any]:
    """Follow `$ref`s from the schema's own scope, returning the validator scoped to the referenced schema."""
    for _ in range(32):
        validator = _enter_scope(validator, schema)
        ref = schema.get("$ref") if isinstance(schema, dict) else None
        if not isinstance(ref, str) or _decimal_places(schema) is not _NOT_DECIMAL:
            break
        resolved = validator._resolver.lookup(ref)
        validator, schema = validator.evolve(schema=resolved.contents, _resolver=resolved.resolver), resolved.contents
    return validator, schema


def _normalized_decimal(validator: Any, schema: Any, value: Any) -> Any:
    """Return a value that already passed `schema` as a rounded float if the branch it matched is a Decimal."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return value
    validator, schema = _resolve_ref(validator, schema)
    places = _decimal_places(schema)
    if places is _NOT_DECIMAL:
        alternatives = schema.get("anyOf", schema.get("oneOf")) if isinstance(schema, dict) else None
        if not isinstance(alternatives, list):
            return value
        matches = [
            _resolve_ref(validator, alternative)[1]
            for alternative in alternatives
            if _is_valid_under(_enter_scope(validator, schema), alternative, value)
        ]
        decimal_matches = [m for m in matches if _decimal_places(m) is not _NOT_DECIMAL]
        # A value that also fits a non-Decimal branch (e.g. a string) is left unchanged.
        if not decimal_matches or len(decimal_matches) != len(matches):
            return value
        places = _decimal_places(decimal_matches[0])
    d = Decimal(str(value))
    if places is not None:
        d = d.quantize(Decimal(f"0.{'0' * places}") if places else Decimal(1), rounding=ROUND_HALF_UP)
    return float(d)


def _record_decimal(validator: Any, schema: Any, container: dict | list, key: str | int) -> None:
    pending = _pending_decimals.get()
    if pending is None:
        return
    value = container[key]
    rounded = _normalized_decimal(validator, schema, value)
    if rounded is not value:
        pending.append([container, key, rounded])


def _with_decimals(base: Any, record: Any) -> Any:
    """Wrap a keyword validator so that, once it passes, it records roundings for the children it checked."""

    def keyword(validator: Any, value: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        errors = list(base(validator, value, instance, schema))
        yield from errors
        if not errors:
            record(validator, value, instance, schema)

    return keyword


def _record_properties(validator: Any, properties: Any, instance: DataObjectT, schema: JSONSchemaT) -> None:
    if isinstance(instance, dict) and isinstance(properties, dict):
        for key, subschema in properties.items():
            if key in instance:
                _record_decimal(validator, subschema, instance, key)


def _record_pattern_properties(validator: Any, patterns: Any, instance: DataObjectT, schema: JSONSchemaT) -> None:
    if isinstance(instance, dict) and isinstance(patterns, dict):
        for pattern, subschema in patterns.items():
            for key in instance:
                if re.search(pattern, key):
                    _record_decimal(validator, subschema, instance, key)


def _record_additional_properties(validator: Any, extra: Any, instance: DataObjectT, schema: JSONSchemaT) -> None:
    if not isinstance(instance, dict) or not isinstance(extra, dict):
        return
    declared = schema.get("properties", {})
    patterns = schema.get("patternProperties", {})
    for key in instance:
        if key not in declared and not any(re.search(pattern, key) for pattern in patterns):
            _record_decimal(validator, extra, instance, key)


def _record_items(validator: Any, items: Any, instance: DataObjectT, schema: JSONSchemaT) -> None:
    if isinstance(instance, list):
        for index in range(len(schema.get("prefixItems", [])), len(instance)):
            _record_decimal(validator, items, instance, index)


def _record_prefix_items(validator: Any, prefix_items: Any, instance: DataObjectT, schema: JSONSchemaT) -> None:
    if isinstance(instance, list) and isinstance(prefix_items, list):
        for index, subschema in enumerate(prefix_items[: len(instance)]):
            _record_decimal(validator, subschema, instance, index)


def _without_decimals(base: Any) -> Any:
    """Wrap a keyword whose subschemas don't decide the value's type (`not`, `if`, `contains`) so they record nothing."""

    def keyword(validator: Any, value: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
        token = _pending_decimals.set(None)
        try:
            errors = list(base(validator, value, instance, schema))
        finally:
            _pending_decimals.reset(token)
        yield from errors

    return keyword


def _extend_with_decimals(validator: type) -> type:
    keywords = validator.VALIDATORS
    return lazy.jsonschema.validators.extend(
        validator,
        {
            "anyOf": _validate_any_of_with_pruning,
            "oneOf": _validate_one_of_with_discriminator,
            "properties": _with_decimals(keywords["properties"], _record_properties),
            "patternProperties": _with_decimals(keywords["patternProperties"], _record_pattern_properties),
            "additionalProperties": _with_decimals(keywords["additionalProperties"], _record_additional_properties),
            "items": _with_decimals(keywords["items"], _record_items),
            "prefixItems": _with_decimals(keywords["prefixItems"], _record_prefix_items),
            "not": _without_decimals(keywords["not"]),
            "if": _without_decimals(keywords["if"]),
            "contains": _without_decimals(keywords["contains"]),
        },
    )


def _containers(obj: Any) -> set[int]:
    found: set[int] = set()
    stack = [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, (dict, list)) and id(item) not in found:
            found.add(id(item))
            stack.extend(item.values() if isinstance(item, dict) else item)
    return found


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
        validator = _extend_with_decimals(validator)

    pending: list[list[Any]] = []
    token = _pending_decimals.set(pending if has_decimals else None)
    try:
        validator(schema).validate(final_object)
    except lazy.jsonschema.ValidationError as exc:
        raise JSONSchemaValidationError(str(exc)) from exc
    finally:
        _pending_decimals.reset(token)

    # Decimals are rounded only after every constraint has checked the original values, and only in the branches
    # validation selected: roundings recorded on discarded union candidates aren't part of the result.
    reachable = _containers(final_object)
    for container, key, rounded in pending:
        if id(container) in reachable:
            container[key] = rounded

    return final_object
