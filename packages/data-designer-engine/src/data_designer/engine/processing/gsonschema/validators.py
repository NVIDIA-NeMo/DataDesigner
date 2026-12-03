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

# Off while checking that a oneOf result matches exactly one branch, so rounding can't make another branch match.
_round_decimals: ContextVar[bool] = ContextVar("_round_decimals", default=True)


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
    for index, subschema in enumerate(alternatives):
        candidate = deepcopy(instance)
        candidate_errors = list(validator.descend(candidate, subschema, schema_path=index))
        if candidate_errors:
            errors.extend(candidate_errors)
        elif candidate == instance:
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
        if _round_decimals.get():
            # Check the branch's own result before any Decimal rounding.
            selected = deepcopy(instance)
            token = _round_decimals.set(False)
            try:
                list(validator.descend(selected, alternatives[index], schema_path=index))
            finally:
                _round_decimals.reset(token)
        final_errors = list(strict_validator.iter_errors(selected))
        if final_errors:
            yield from final_errors
            return

    if isinstance(instance, dict):
        instance.clear()
        instance.update(matches[0][1])
    elif isinstance(instance, list):
        instance[:] = matches[0][1]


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
_SCHEMA_CHILDREN = ("properties", "$defs", "definitions", "anyOf", "oneOf", "allOf", "items", "prefixItems")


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
        _has_decimal_fields(list(child.values()) if key in ("properties", "$defs", "definitions") else child)
        for key, child in schema.items()
        if key in _SCHEMA_CHILDREN and isinstance(child, (dict, list))
    )


def _is_valid_under(validator: Any, schema: Any, value: Any) -> bool:
    # An explicit dialect selects the stock validator while evolve retains reference scope.
    return validator.evolve(
        schema={"$schema": _get_default_validator().META_SCHEMA["$id"], "anyOf": [schema]}
    ).is_valid(value)


def _resolve_ref(validator: Any, schema: Any) -> tuple[Any, Any]:
    """Follow `$ref`s from the current scope, returning the validator scoped to the referenced schema."""
    for _ in range(32):
        ref = schema.get("$ref") if isinstance(schema, dict) else None
        if not isinstance(ref, str) or _decimal_places(schema) is not _NOT_DECIMAL:
            break
        resolved = validator._resolver.lookup(ref)
        validator, schema = validator.evolve(schema=resolved.contents, _resolver=resolved.resolver), resolved.contents
    return validator, schema


def _normalized_decimal(validator: Any, schema: Any, value: Any) -> Any:
    """Return a value that already passed `schema` as a rounded float if the branch it matched is a Decimal."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)) or not _round_decimals.get():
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
            if _is_valid_under(validator, alternative, value)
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


def _properties_with_decimals(
    validator: Any, properties: dict, instance: DataObjectT, schema: JSONSchemaT
) -> Iterator[Any]:
    errors = list(_get_default_validator().VALIDATORS["properties"](validator, properties, instance, schema))
    yield from errors
    if errors or not isinstance(instance, dict):
        return
    for key, subschema in properties.items():
        if key in instance:
            instance[key] = _normalized_decimal(validator, subschema, instance[key])


def _items_with_decimals(validator: Any, items: Any, instance: DataObjectT, schema: JSONSchemaT) -> Iterator[Any]:
    errors = list(_get_default_validator().VALIDATORS["items"](validator, items, instance, schema))
    yield from errors
    if errors or not isinstance(instance, list):
        return
    for index in range(len(schema.get("prefixItems", [])), len(instance)):
        instance[index] = _normalized_decimal(validator, items, instance[index])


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

    if _has_decimal_fields(schema):
        # Decimals are rounded as each object or list validates. Alternatives are checked on copies, so only the
        # union branch that validation selects keeps its rounded values.
        validator = lazy.jsonschema.validators.extend(
            validator,
            {
                "anyOf": _validate_any_of_with_pruning,
                "oneOf": _validate_one_of_with_discriminator,
                "properties": _properties_with_decimals,
                "items": _items_with_decimals,
            },
        )

    try:
        validator(schema).validate(final_object)
    except lazy.jsonschema.ValidationError as exc:
        raise JSONSchemaValidationError(str(exc)) from exc

    return final_object
