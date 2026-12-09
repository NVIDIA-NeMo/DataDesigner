# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
from collections.abc import Iterator
from enum import Enum
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel
from pydantic.json_schema import GenerateJsonSchema

from data_designer.config import sampler_params
from data_designer.config.utils.errors import (
    InvalidDiscriminatorFieldError,
    InvalidEnumValueError,
    InvalidTypeUnionError,
)


class StrEnum(str, Enum):
    pass


def create_str_enum_from_discriminated_type_union(
    enum_name: str,
    type_union: type,
    discriminator_field_name: str,
) -> StrEnum:
    """Create a string enum from a type union.

    The type union is assumed to be a union of configs (Pydantic models) that have a discriminator field,
    which must be a Literal string type - e.g., Literal["expression"].

    Args:
        enum_name: Name of the StrEnum.
        type_union: Type union of configs (Pydantic models).
        discriminator_field_name: Name of the discriminator field.

    Returns:
        StrEnum with values being the discriminator field values of the configs in the type union.

    Example:
        DataDesignerColumnType = create_str_enum_from_discriminated_type_union(
            enum_name="DataDesignerColumnType",
            type_union=ColumnConfigT,
            discriminator_field_name="column_type",
        )
    """
    discriminator_field_values = []
    for model in type_union.__args__:
        if not issubclass(model, BaseModel):
            raise InvalidTypeUnionError(f"🛑 {model} must be a subclass of pydantic.BaseModel.")
        if discriminator_field_name not in model.model_fields:
            raise InvalidDiscriminatorFieldError(f"🛑 '{discriminator_field_name}' is not a field of {model}.")
        if get_origin(model.model_fields[discriminator_field_name].annotation) is not Literal:
            raise InvalidDiscriminatorFieldError(f"🛑 '{discriminator_field_name}' must be a Literal type.")
        discriminator_field_values.extend(get_args(model.model_fields[discriminator_field_name].annotation))
    return StrEnum(enum_name, {v.replace("-", "_").upper(): v for v in set(discriminator_field_values)})


def get_sampler_params() -> dict[str, type[BaseModel]]:
    """Returns a dictionary of sampler parameter classes."""
    params_cls_list = [
        params_cls
        for cls_name, params_cls in inspect.getmembers(sampler_params, inspect.isclass)
        if cls_name.endswith("SamplerParams")
    ]

    params_cls_dict = {}

    for source in sampler_params.SamplerType:
        source_name = source.value.replace("_", "")
        # Iterate in reverse order so the shortest match is first.
        # This is necessary for params that start with the same name.
        # For example, "bernoulli" and "bernoulli_mixture".
        params_cls_dict[source.value] = [
            params_cls
            for params_cls in reversed(params_cls_list)
            # Match param type string with parameter class.
            # For example, "gaussian" -> "GaussianSamplerParams"
            if source_name == params_cls.__name__.lower()[: len(source_name)]
            # Take the first match.
        ][0]

    return params_cls_dict


def resolve_string_enum(enum_instance: Any, enum_type: type[Enum]) -> Enum:
    if not issubclass(enum_type, Enum):
        raise InvalidEnumValueError(f"🛑 `enum_type` must be a subclass of Enum. You provided: {enum_type}")
    invalid_enum_value_error = InvalidEnumValueError(
        f"🛑 '{enum_instance}' is not a valid string enum of type {type(enum_type)}. "
        f"Valid options are: {[option.value for option in enum_type]}"
    )
    if isinstance(enum_instance, enum_type):
        return enum_instance
    elif isinstance(enum_instance, str):
        try:
            return enum_type(enum_instance)
        except ValueError:
            raise invalid_enum_value_error
    else:
        raise invalid_enum_value_error


SAMPLER_PARAMS = get_sampler_params()


DECIMAL_SCHEMA_KEY = "x-data-designer-decimal"
# Larger precisions can't be quantized in the default Decimal context, and huge ones are costly to build.
MAX_DECIMAL_PLACES = 28


class _DecimalJsonSchema(GenerateJsonSchema):
    """Tag Decimal fields with their constraints so structured outputs can be checked and normalized without regexes."""

    def decimal_schema(self, schema: Any) -> dict[str, Any]:
        json_schema = super().decimal_schema(schema)
        if self.mode == "validation":
            # The engine checks Decimal strings with a bounded parser, so the pattern pydantic < 2.14 emits is dropped.
            for item in json_schema.get("anyOf", []):
                if isinstance(item, dict) and item.get("type") == "string":
                    item.pop("pattern", None)
            allow_inf_nan = schema.get("allow_inf_nan")
            if allow_inf_nan is None:
                allow_inf_nan = self._config.config_dict.get("allow_inf_nan", False)
            json_schema[DECIMAL_SCHEMA_KEY] = {
                "decimal_places": schema.get("decimal_places"),
                "max_digits": schema.get("max_digits"),
                "allow_inf_nan": bool(allow_inf_nan),
            }
        return json_schema


# JSON Schema keywords whose values are subschemas: maps of subschemas, lists of subschemas, and single subschemas.
# Other keywords (`const`, `enum`, `default`, `examples`, ...) hold literal data and are never walked.
_SUBSCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SUBSCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SUBSCHEMA_VALUES = (
    "additionalProperties",
    "items",
    "additionalItems",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "propertyNames",
    "unevaluatedProperties",
    "unevaluatedItems",
)


def iter_subschemas(schema: Any) -> Iterator[tuple[str, Any]]:
    """Yield `(relative JSON pointer, subschema)` for each direct subschema of a schema node."""
    if not isinstance(schema, dict):
        return
    for key, value in schema.items():
        if key in _SUBSCHEMA_MAPS and isinstance(value, dict):
            for name, child in value.items():
                yield f"{key}/{name}", child
        elif key in _SUBSCHEMA_LISTS and isinstance(value, list):
            for index, child in enumerate(value):
                yield f"{key}/{index}", child
        elif key in _SUBSCHEMA_VALUES:
            # Draft 2019 and earlier allow a list under `items`.
            for index, child in enumerate(value) if isinstance(value, list) else [(None, value)]:
                yield (key if index is None else f"{key}/{index}"), child


def check_decimal_tags(schema: Any, path: str = "#") -> None:
    """Check Decimal constraints on schema nodes, excluding literal data such as const and enum."""
    if not isinstance(schema, dict):
        return
    if DECIMAL_SCHEMA_KEY in schema:
        tag = schema[DECIMAL_SCHEMA_KEY]
        if not isinstance(tag, dict):
            raise ValueError(f"{DECIMAL_SCHEMA_KEY} at {path} must be an object.")
        digits = tag.get("max_digits")
        if digits is not None and (not isinstance(digits, int) or isinstance(digits, bool) or digits < 0):
            raise ValueError(f"max_digits for the Decimal field at {path} must be a nonnegative integer or null.")
        if "allow_inf_nan" in tag and not isinstance(tag["allow_inf_nan"], bool):
            raise ValueError(f"allow_inf_nan for the Decimal field at {path} must be a boolean.")
        places = tag.get("decimal_places")
        if places is not None and (
            isinstance(places, bool) or not isinstance(places, int) or not 0 <= places <= MAX_DECIMAL_PLACES
        ):
            raise ValueError(
                f"decimal_places for the Decimal field at {path} must be an integer from 0 to {MAX_DECIMAL_PLACES}, "
                f"got {places!r}."
            )
    for pointer, child in iter_subschemas(schema):
        check_decimal_tags(child, f"{path}/{pointer}")


def model_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Tag Decimal fields when the model accepts a schema generator, or preserve its custom schema."""
    generate = model.model_json_schema
    try:
        inspect.signature(generate).bind(schema_generator=_DecimalJsonSchema)
    except (TypeError, ValueError):
        return generate()
    return generate(schema_generator=_DecimalJsonSchema)
