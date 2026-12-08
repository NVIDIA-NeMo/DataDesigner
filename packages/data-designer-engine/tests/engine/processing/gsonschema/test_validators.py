# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Annotated
from urllib.request import Request

import pytest
from pydantic import BaseModel, Field

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.type_helpers import model_json_schema
from data_designer.engine.processing.gsonschema.validators import (
    JSONSchemaValidationError,
    normalize_decimal_fields,
    validate,
)


@pytest.mark.parametrize("no_extra_properties", [False, True])
@pytest.mark.parametrize("additional_properties", [{}, {"type": "integer"}, True])
def test_validate_dictionary_entries(additional_properties: dict | bool, no_extra_properties: bool) -> None:
    schema = {"type": "object", "additionalProperties": additional_properties}
    data = {"alpha": 1, "beta": 2}
    assert validate(data, schema, pruning=True, no_extra_properties=no_extra_properties) == data


@pytest.mark.parametrize("no_extra_properties", [False, True])
@pytest.mark.parametrize("pruning", [False, True])
def test_reject_invalid_dictionary_value(pruning: bool, no_extra_properties: bool) -> None:
    schema = {"type": "object", "additionalProperties": {"type": "integer"}}
    with pytest.raises(JSONSchemaValidationError):
        validate({"alpha": "invalid"}, schema, pruning=pruning, no_extra_properties=no_extra_properties)


def test_prune_record_fields_inside_dictionary() -> None:
    schema = {
        "type": "object",
        "additionalProperties": {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
        },
    }
    data = {"alpha": {"value": 1, "extra": 2}}
    assert validate(data, schema, pruning=True, no_extra_properties=True) == {"alpha": {"value": 1}}
    assert data == {"alpha": {"value": 1, "extra": 2}}


def test_preserve_pattern_properties_during_pruning() -> None:
    schema = {
        "type": "object",
        "patternProperties": {"^item_": {"type": "integer"}},
    }
    assert validate({"item_alpha": 1, "extra": 2}, schema, pruning=True, no_extra_properties=True) == {"item_alpha": 1}


@pytest.fixture
def stub_ap_false_flag():
    return {"additionalProperties": False}


@pytest.fixture
def stub_simple_object_schema():
    return {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
        "additionalProperties": False,
    }


@pytest.fixture
def stub_simple_object_data():
    return {"name": "Alice", "age": 30, "extra": "remove me"}


@pytest.fixture
def stub_nested_object_schema():
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "address": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    }


@pytest.fixture
def stub_nested_object_data():
    return {
        "name": "Bob",
        "address": {"street": "Main St", "city": "Town", "zipcode": "12345"},
        "extra": "should be removed",
    }


@pytest.fixture
def stub_array_schema():
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"id": {"type": "number"}, "value": {"type": "string"}},
            "additionalProperties": False,
        },
    }


@pytest.fixture
def stub_array_data():
    return [
        {"id": 1, "value": "one", "extra": "remove"},
        {"id": 2, "value": "two", "another": "remove"},
    ]


@pytest.mark.parametrize(
    "test_case,schema_fixture,data_fixture,expected_result",
    [
        (
            "simple_object_pruning",
            "stub_simple_object_schema",
            "stub_simple_object_data",
            {"name": "Alice", "age": 30},
        ),
        (
            "nested_object_pruning",
            "stub_nested_object_schema",
            "stub_nested_object_data",
            {"name": "Bob", "address": {"street": "Main St", "city": "Town"}},
        ),
        (
            "array_pruning",
            "stub_array_schema",
            "stub_array_data",
            [{"id": 1, "value": "one"}, {"id": 2, "value": "two"}],
        ),
    ],
)
def test_pruning_scenarios(request, test_case, schema_fixture, data_fixture, expected_result):
    schema = request.getfixturevalue(schema_fixture)
    data = request.getfixturevalue(data_fixture)

    result = validate(data, schema, pruning=True)
    assert result == expected_result


@pytest.mark.parametrize(
    "test_case,schema_fixture,data_fixture,validation_method,should_raise",
    [
        ("simple_object_no_pruning", "stub_simple_object_schema", "stub_simple_object_data", "ap_false_flag", True),
        (
            "simple_object_no_extra_properties",
            "stub_simple_object_schema",
            "stub_simple_object_data",
            "no_extra_properties",
            True,
        ),
        (
            "simple_object_pruning_with_ap_false",
            "stub_simple_object_schema",
            "stub_simple_object_data",
            "pruning_with_ap_false",
            False,
        ),
        (
            "simple_object_pruning_with_no_extra",
            "stub_simple_object_schema",
            "stub_simple_object_data",
            "pruning_with_no_extra",
            False,
        ),
    ],
)
def test_validation_scenarios(request, test_case, schema_fixture, data_fixture, validation_method, should_raise):
    schema = request.getfixturevalue(schema_fixture)
    data = request.getfixturevalue(data_fixture)

    if validation_method == "ap_false_flag":
        ap_false_flag = request.getfixturevalue("stub_ap_false_flag")
        if should_raise:
            with pytest.raises(JSONSchemaValidationError):
                validate(data, schema | ap_false_flag)
        else:
            result = validate(data, schema | ap_false_flag)
            assert result == data
    elif validation_method == "no_extra_properties":
        if should_raise:
            with pytest.raises(JSONSchemaValidationError):
                validate(data, schema, no_extra_properties=True)
        else:
            result = validate(data, schema, no_extra_properties=True)
            assert result == data
    elif validation_method == "pruning_with_ap_false":
        ap_false_flag = request.getfixturevalue("stub_ap_false_flag")
        result = validate(data, schema | ap_false_flag, pruning=True)
        assert "extra" not in result
        assert result == {"name": "Alice", "age": 30}
    elif validation_method == "pruning_with_no_extra":
        result = validate(data, schema, pruning=True, no_extra_properties=True)
        assert "extra" not in result
        assert result == {"name": "Alice", "age": 30}


@pytest.mark.parametrize(
    "test_case,schema,data,expected_result",
    [
        (
            "no_extra_properties_no_changes",
            {
                "type": "object",
                "properties": {"foo": {"type": "string"}},
                "additionalProperties": False,
            },
            {"foo": "bar"},
            {"foo": "bar"},
        ),
        (
            "non_dict_instance",
            {"type": "string"},
            "just a string",
            "just a string",
        ),
    ],
)
def test_special_cases(test_case, schema, data, expected_result):
    result = validate(data, schema, pruning=True)
    assert result == expected_result


def test_invalid_data_type():
    schema = {
        "type": "object",
        "properties": {"num": {"type": "number"}},
    }

    data = {"num": "not a number", "extra": "should be removed"}
    with pytest.raises(JSONSchemaValidationError):
        validate(data, schema, pruning=True, no_extra_properties=True)


DISCRIMINATED_UNION_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "oneOf": [{"$ref": "#/$defs/AlphaItem"}, {"$ref": "#/$defs/BetaItem"}],
                "discriminator": {
                    "propertyName": "kind",
                    "mapping": {"alpha": "#/$defs/AlphaItem", "beta": "#/$defs/BetaItem"},
                },
            },
        },
    },
    "$defs": {
        "AlphaItem": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "const": "alpha"},
                "name": {"type": "string"},
                "alpha_detail": {"type": "string"},
            },
            "required": ["kind", "name", "alpha_detail"],
        },
        "BetaItem": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "const": "beta"},
                "name": {"type": "string"},
                "beta_tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["kind", "name", "beta_tags"],
        },
    },
}


@pytest.mark.parametrize(
    "item,expected_keys",
    [
        ({"kind": "alpha", "name": "A", "alpha_detail": "d", "beta_tags": ["leak"]}, {"kind", "name", "alpha_detail"}),
        ({"kind": "beta", "name": "B", "beta_tags": ["t"], "alpha_detail": "leak"}, {"kind", "name", "beta_tags"}),
    ],
    ids=["alpha_with_leaked_beta_field", "beta_with_leaked_alpha_field"],
)
def test_discriminated_union_prunes_leaked_properties(item: dict, expected_keys: set) -> None:
    data = {"items": [item]}
    result = validate(data, DISCRIMINATED_UNION_SCHEMA, pruning=True, no_extra_properties=True)
    assert set(result["items"][0].keys()) == expected_keys


def test_discriminated_union_invalid_discriminator_value() -> None:
    data = {"items": [{"kind": "gamma", "name": "G"}]}
    with pytest.raises(JSONSchemaValidationError):
        validate(data, DISCRIMINATED_UNION_SCHEMA, pruning=True, no_extra_properties=True)


def test_non_discriminated_one_of_fallback() -> None:
    schema = {
        "type": "object",
        "properties": {
            "value": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "number"},
                ],
            },
        },
    }
    assert validate({"value": "hello"}, schema, pruning=True)["value"] == "hello"
    assert validate({"value": 42}, schema, pruning=True)["value"] == 42
    with pytest.raises(JSONSchemaValidationError):
        validate({"value": []}, schema, pruning=True)


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("use_array", [False, True], ids=["object", "array"])
def test_validate_alternatives_without_mutating_failed_candidates(keyword: str, use_array: bool) -> None:
    alternatives = [
        {"type": "object", "properties": {name: {"type": "integer"}}, "required": [name]} for name in ("a", "b")
    ]
    if use_array:
        alternatives = [{"type": "array", "items": alternative} for alternative in alternatives]
    schema = {keyword: alternatives}
    data = [{"b": 2, "extra": 3}] if use_array else {"b": 2, "extra": 3}
    expected = [{"b": 2}] if use_array else {"b": 2}
    assert validate(data, schema, pruning=True, no_extra_properties=True) == expected
    assert data == ([{"b": 2, "extra": 3}] if use_array else {"b": 2, "extra": 3})


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_reject_dictionary_value_matching_no_alternative(keyword: str) -> None:
    schema = {
        "type": "object",
        "additionalProperties": {
            keyword: [
                {"type": "object", "properties": {name: {"type": "integer"}}, "required": [name]} for name in ("a", "b")
            ]
        },
    }
    data = {"x": {"a": "invalid", "b": "invalid"}}
    with pytest.raises(JSONSchemaValidationError):
        validate(data, schema, pruning=True, no_extra_properties=True)
    assert data == {"x": {"a": "invalid", "b": "invalid"}}


def test_reject_ambiguous_one_of_after_independent_pruning() -> None:
    schema = {
        "oneOf": [
            {"type": "object", "properties": {name: {"type": "integer"}}, "required": [name]} for name in ("a", "b")
        ]
    }
    with pytest.raises(JSONSchemaValidationError):
        validate({"a": 1, "b": 2}, schema, pruning=True, no_extra_properties=True)


@pytest.mark.parametrize("reverse", [False, True], ids=["original-order", "reversed-order"])
def test_reject_multiple_unpruned_one_of_matches(reverse: bool) -> None:
    alternatives = [
        {"type": "object", "properties": {"text": {"type": "string"}}, "additionalProperties": False},
        {"type": "object", "required": ["text"], "additionalProperties": True},
        {"type": "object", "required": ["image"], "additionalProperties": True},
    ]
    if reverse:
        alternatives.reverse()
    with pytest.raises(JSONSchemaValidationError):
        validate({"text": "t", "image": "i"}, {"oneOf": alternatives}, pruning=True)


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_prune_alternative_when_no_unpruned_match_exists(keyword: str) -> None:
    schema = {
        keyword: [
            {
                "type": "object",
                "properties": {name: {"type": "integer"}},
                "required": [name],
                "additionalProperties": False,
            }
            for name in ("a", "b")
        ]
    }
    assert validate({"b": 2, "extra": 3}, schema, pruning=True) == {"b": 2}


def test_any_of_uses_first_pruned_match_when_no_unpruned_match_exists() -> None:
    schema = {
        "anyOf": [
            {"type": "object", "properties": {name: {"type": "integer"}}, "required": [name]} for name in ("a", "b")
        ]
    }
    assert validate({"a": 1, "b": 2}, schema, pruning=True, no_extra_properties=True) == {"a": 1}


@pytest.mark.parametrize("reverse", [False, True], ids=["original-order", "reversed-order"])
@pytest.mark.parametrize("use_refs", [False, True], ids=["inline", "references"])
@pytest.mark.parametrize("constraint", ["const", "enum"])
@pytest.mark.parametrize("literal_value", [1, 2], ids=["ambiguous-result", "exclusive-result"])
def test_validate_pruned_one_of_result_exclusivity(
    reverse: bool, use_refs: bool, constraint: str, literal_value: int
) -> None:
    record_schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    literal = {"a": literal_value}
    literal_schema = {constraint: literal if constraint == "const" else [literal]}
    definitions = {"record": record_schema, "literal": literal_schema}
    alternatives = [{"$ref": f"#/$defs/{name}"} for name in definitions] if use_refs else list(definitions.values())
    if reverse:
        alternatives.reverse()
    schema = {"oneOf": alternatives, "$defs": definitions}
    data = {"a": 1, "extra": 2}
    if literal_value == 1:
        with pytest.raises(JSONSchemaValidationError):
            validate(data, schema, pruning=True)
    else:
        assert validate(data, schema, pruning=True) == {"a": 1}
    assert data == {"a": 1, "extra": 2}


def test_normalize_decimal_anyof_fields() -> None:
    """Test that Decimal-like anyOf fields are normalized to floats with proper precision."""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "price": {
                "anyOf": [
                    {"type": "number"},
                    {"type": "string", "pattern": r"^(?!^[-+.]*$)[+-]?0*\d*\.?\d{0,2}0*$"},
                ]
            },
        },
    }

    # Numeric value with extra precision should be rounded to 2 decimal places
    result1 = validate({"name": "Widget", "price": 189.999}, schema)
    assert result1["price"] == 190.0
    assert isinstance(result1["price"], float)

    # Numeric value should be converted to float
    result2 = validate({"name": "Gadget", "price": 50.5}, schema)
    assert result2["price"] == 50.5
    assert isinstance(result2["price"], float)

    # String value should be converted to float
    result3 = validate({"name": "Gizmo", "price": "249.99"}, schema)
    assert result3["price"] == 249.99
    assert isinstance(result3["price"], float)


@pytest.mark.parametrize(
    "price_schema",
    [
        {"anyOf": [{"type": "number"}, {"type": "string", "pattern": r"^\d+\.\d{0,2}$"}]},
        {"anyOf": [{"type": "number"}, {"type": "string"}], "x-data-designer-decimal": {"decimal_places": 2}},
    ],
)
def test_standalone_decimal_normalization_preserves_its_calling_convention(price_schema: dict) -> None:
    schema = {
        "$defs": {"Price": price_schema},
        "properties": {"price": {"$ref": "#/$defs/Price"}},
        "required": ["name"],
    }
    row = {"price": "1.255", "code": "0012"}
    assert normalize_decimal_fields(obj=row, schema=schema) is row
    assert row == {"price": 1.26, "code": "0012"}
    rows = [row]
    assert normalize_decimal_fields(rows, schema) is rows
    assert normalize_decimal_fields("1.255", price_schema) == "1.255"


class _LineItem(BaseModel):
    name: str
    price: Decimal = Field(decimal_places=2)


class _Order(BaseModel):
    total: Decimal = Field(decimal_places=2)
    item: _LineItem
    backup_item: _LineItem | None = None
    items: list[_LineItem]


def test_normalize_decimal_fields_in_nested_models() -> None:
    """Decimal fields of nested, optional and list-item models are normalized like top-level ones."""
    data = {
        "total": "10.50",
        "item": {"name": "pen", "price": "3.25"},
        "backup_item": {"name": "pencil", "price": 1.005},
        "items": [{"name": "ink", "price": 7.257}, {"name": "pad", "price": 2}],
    }

    result = validate(data, model_json_schema(_Order), pruning=True, no_extra_properties=True)

    assert result == {
        "total": 10.5,
        "item": {"name": "pen", "price": 3.25},
        "backup_item": {"name": "pencil", "price": 1.01},
        "items": [{"name": "ink", "price": 7.26}, {"name": "pad", "price": 2.0}],
    }
    assert isinstance(result["item"]["price"], float)
    assert all(isinstance(item["price"], float) for item in result["items"])


def test_normalize_decimal_fields_uses_the_nested_schema() -> None:
    """A nested field is not normalized because a top-level field with the same name is a Decimal."""

    class Inner(BaseModel):
        code: str

    class Outer(BaseModel):
        code: Decimal = Field(decimal_places=1)
        inner: Inner

    result = validate({"code": 1.25, "inner": {"code": "2.25"}}, model_json_schema(Outer))

    assert result == {"code": 1.3, "inner": {"code": "2.25"}}


def test_normalize_decimal_fields_picks_the_matching_union_model() -> None:
    """In a union of models, each value is normalized with the model it matches, not the first one."""

    class Note(BaseModel):
        text: str
        price: str

    class Charge(BaseModel):
        amount: Decimal = Field(decimal_places=2)
        price: Decimal = Field(decimal_places=1)

    class Entry(BaseModel):
        entry: Note | Charge

    schema = model_json_schema(Entry)

    note = validate({"entry": {"text": "memo", "price": "2.25"}}, schema)
    charge = validate({"entry": {"amount": "3.25", "price": 1.25}}, schema)

    assert note == {"entry": {"text": "memo", "price": "2.25"}}
    assert charge == {"entry": {"amount": 3.25, "price": 1.3}}


def test_normalize_decimal_fields_in_optional_list() -> None:
    """Items of an optional list of models (`list[Model] | None`) are normalized too."""

    class Cart(BaseModel):
        items: list[_LineItem] | None = None

    result = validate(
        {"items": [{"name": "ink", "price": 7.257}, {"name": "pad", "price": "2.50"}]}, model_json_schema(Cart)
    )

    assert result == {"items": [{"name": "ink", "price": 7.26}, {"name": "pad", "price": 2.5}]}


def test_normalize_decimal_fields_picks_the_matching_list_type() -> None:
    """In a union of list types, the items are normalized with the list type they match, even with the same keys."""

    class Charge(BaseModel):
        price: Decimal = Field(decimal_places=2)

    class Note(BaseModel):
        price: str

    class Ledger(BaseModel):
        items: list[Charge] | list[Note]

    schema = model_json_schema(Ledger)

    notes = validate({"items": [{"price": "memo"}]}, schema)
    charges = validate({"items": [{"price": 1.257}]}, schema)

    assert notes == {"items": [{"price": "memo"}]}
    assert charges == {"items": [{"price": 1.26}]}


@pytest.mark.parametrize("root_keywords", [{}, {"$id": "urn:example:order"}, {"allOf": [{}]}])
def test_nested_decimals_write_to_one_parquet_batch(tmp_path: Path, root_keywords: dict) -> None:
    """A batch mixing string and numeric nested Decimal values ends up with one column type, so Parquet can write it."""
    schema = {**model_json_schema(_Order), **root_keywords}
    records = [
        {"total": "10.50", "item": {"name": "pen", "price": "3.25"}, "items": [{"name": "ink", "price": 7.257}]},
        {"total": 4, "item": {"name": "pad", "price": 2.505}, "items": [{"name": "nib", "price": "1.5"}]},
    ]

    batch = lazy.pd.DataFrame([validate(record, schema) for record in records])
    batch.to_parquet(tmp_path / "batch.parquet", index=False)

    written = lazy.pd.read_parquet(tmp_path / "batch.parquet")
    assert [row["price"] for row in written["item"]] == [3.25, 2.51]
    assert [row[0]["price"] for row in written["items"]] == [7.26, 1.5]


def test_normalize_decimal_fields_uses_decimal_places_not_max_digits() -> None:
    """`max_digits` doesn't change how many decimal places a valid value keeps."""

    class Prices(BaseModel):
        both: Decimal = Field(max_digits=3, decimal_places=2)
        digits_only: Decimal = Field(max_digits=5)

    result = validate({"both": "1.25", "digits_only": 1.2345}, model_json_schema(Prices))

    assert result == {"both": 1.25, "digits_only": 1.2345}


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        (r"^(?!^[-+.]*$)[+-]?0*\d*\.?\d*$", 1.23456),
        (r"^(?!^[-+.]*$)[+-]?0*\d*\.?\d{0,2}0*$", 1.23),
        (r"^(?!^[-+.]*$)[+-]?0*(?:\d{0,6}|(?=[\d.]{1,7}0*$)\d*\.\d*0*$)", 1.23456),
        (r"^(?!^[-+.]*$)[+-]?0*(?:\d{0,4}|(?=[\d.]{1,7}0*$)\d{0,4}\.\d{0,2}0*$)", 1.23),
    ],
)
def test_normalize_untagged_decimal_pattern(pattern: str, expected: float) -> None:
    schema = {
        "type": "object",
        "properties": {"price": {"anyOf": [{"type": "number"}, {"type": "string", "pattern": pattern}]}},
    }

    assert validate({"price": "1.25"}, schema) == {"price": 1.25}
    assert validate({"price": 1.23456}, schema) == {"price": expected}


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.parametrize(
    "pattern",
    [
        r"^[0-9]{4}$",
        r"^(?!^[-+.]*$)[+-]?0*\d{4}$",
        r"^(?!^[-+.]*$)[+-]?0*(?:\d{0,5}|(?=[\d.]{1,7}0*$)\d{0,5}\.\d{0,2}0*$)",
    ],
)
def test_nested_patterned_string_or_number_keeps_leading_zeros(pattern: str, pruning: bool) -> None:
    identifier = {"anyOf": [{"type": "string", "pattern": pattern}, {"type": "number"}]}
    schema = {"type": "object", "properties": {"product": {"type": "object", "properties": {"id": identifier}}}}
    record = {"product": {"id": "0012"}}

    assert validate(record, schema, pruning=pruning) == record


def test_normalize_decimal_fields_keeps_reference_scope() -> None:
    """References inside union branches resolve against the original root while picking a branch."""
    schema = model_json_schema(_LineItem)
    schema = {
        "type": "object",
        "$defs": schema.get("$defs", {}),
        "properties": {
            "marker": {"type": "string"},
            "entry": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"tag": {"$ref": "#/properties/marker"}, "price": schema["properties"]["price"]},
                        "required": ["tag"],
                    },
                    {"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"]},
                ]
            },
        },
    }

    result = validate({"marker": "a", "entry": {"tag": "b", "price": 2.505}}, schema, pruning=True)

    assert result == {"marker": "a", "entry": {"tag": "b", "price": 2.51}}


def test_normalize_decimal_fields_skips_boolean_schemas() -> None:
    """Boolean schemas in a nested union are not treated as Decimal schemas."""
    schema = model_json_schema(_Order)
    schema["properties"]["note"] = {"anyOf": [False, {"type": "string"}]}
    data = {"total": 1, "item": {"name": "pen", "price": 1}, "items": [], "note": "memo"}

    assert validate(data, schema, pruning=True)["note"] == "memo"


def test_normalize_referenced_decimal_fields() -> None:
    """A Decimal schema reached through a `$ref` is rounded like an inline one."""
    price = model_json_schema(_LineItem)["properties"]["price"]
    schema = {
        "type": "object",
        "$defs": {"Price": price},
        "properties": {
            "price": {"$ref": "#/$defs/Price"},
            "tip": {"anyOf": [{"$ref": "#/$defs/Price"}, {"type": "null"}]},
        },
    }

    assert validate({"price": 1.257, "tip": "2.50"}, schema) == {"price": 1.26, "tip": 2.5}


def test_one_of_match_is_checked_before_rounding() -> None:
    """Rounding the selected oneOf branch doesn't make another branch match too."""
    item = model_json_schema(_LineItem)
    schema = {
        "oneOf": [
            {"type": "object", "properties": {"price": item["properties"]["price"]}, "required": ["price"]},
            {"const": {"price": 1.26}},
        ]
    }

    assert validate({"price": 1.257}, schema, pruning=True) == {"price": 1.26}


_TwoPlaces = Annotated[Decimal, Field(decimal_places=2)]


@pytest.mark.parametrize("all_of_first", [True, False], ids=["allOf-first", "properties-first"])
def test_constraints_check_the_value_before_rounding(all_of_first: bool) -> None:
    """Every constraint sees the original value, whatever order the schema lists them in."""
    price = model_json_schema(_LineItem)["properties"]["price"]
    keywords = {
        "allOf": [{"properties": {"price": {"minimum": 1.26}}}],
        "properties": {"price": price},
    }
    schema = {"type": "object", **(keywords if all_of_first else dict(reversed(keywords.items())))}

    with pytest.raises(JSONSchemaValidationError):
        validate({"price": 1.257}, schema)
    assert validate({"price": 1.265}, schema) == {"price": 1.27}


def test_normalize_decimal_map_values_and_tuples(tmp_path: Path) -> None:
    """Decimal dict values (`additionalProperties`) and fixed tuples (`prefixItems`) are rounded too."""

    class Row(BaseModel):
        prices: dict[str, _TwoPlaces]
        pair: tuple[_TwoPlaces, _TwoPlaces]

    schema = model_json_schema(Row)
    rows = [
        validate({"prices": {"k": "1.25"}, "pair": [1.257, "2.50"]}, schema, pruning=True, no_extra_properties=True),
        validate({"prices": {"k": 1.257}, "pair": ["3.10", 4]}, schema, pruning=True, no_extra_properties=True),
    ]

    assert rows == [{"prices": {"k": 1.25}, "pair": [1.26, 2.5]}, {"prices": {"k": 1.26}, "pair": [3.1, 4.0]}]
    lazy.pd.DataFrame(rows).to_parquet(tmp_path / "batch.parquet", index=False)


def test_normalize_decimal_fields_enters_property_reference_scope() -> None:
    """A property with its own `$id` resolves its local references in its own scope."""
    schema = model_json_schema(_LineItem)
    schema["properties"]["name"] = {"$id": "child", "$defs": {"Text": {"type": "string"}}, "$ref": "#/$defs/Text"}

    assert validate({"name": "pen", "price": 1.257}, schema) == {"name": "pen", "price": 1.26}


def test_normalize_decimal_fields_reuses_the_selected_branch() -> None:
    """Rounding reuses validation's branch choice, so an unused branch's remote `$ref` is never looked up."""
    schema = model_json_schema(_LineItem)
    schema["properties"]["label"] = {"anyOf": [{"type": "string"}, {"$ref": "https://example.invalid/label.json"}]}

    assert validate({"name": "pen", "price": 1.257, "label": "ok"}, schema) == {
        "name": "pen",
        "price": 1.26,
        "label": "ok",
    }


def test_normalize_decimals_in_the_selected_conditional_branch() -> None:
    """A Decimal inside the then/else branch an `if` selects is rounded; the condition check itself records nothing."""
    price = model_json_schema(_LineItem)["properties"]["price"]
    schema = {
        "type": "object",
        "$defs": {"Price": price},
        "if": {"properties": {"kind": {"const": "charge"}}},
        "then": {"properties": {"price": {"$ref": "#/$defs/Price"}}},
        "else": {"properties": {"price": {"type": "string"}}},
    }

    assert validate({"kind": "charge", "price": 1.257}, schema) == {"kind": "charge", "price": 1.26}
    assert validate({"kind": "note", "price": "1.257"}, schema) == {"kind": "note", "price": "1.257"}


def test_roundings_follow_children_copied_by_a_later_union() -> None:
    """A rounding recorded on a child survives a later union that replaces the child with its own (pruned) copy."""
    item = model_json_schema(_LineItem)
    schema = {
        "type": "object",
        "$defs": item.get("$defs", {}),
        "properties": {"child": {"type": "object", "properties": {"price": item["properties"]["price"]}}},
        "allOf": [
            {"anyOf": [{"type": "object", "properties": {"child": {}}, "additionalProperties": False}]},
        ],
    }

    result = validate({"child": {"price": "1.25"}, "extra": 1}, schema, pruning=True)

    assert result == {"child": {"price": 1.25}}


def test_decimal_branch_that_already_matches_stops_the_any_of() -> None:
    """A Decimal branch that accepts the value as-is wins, so a later branch's remote `$ref` is never looked up."""
    price = model_json_schema(_LineItem)["properties"]["price"]
    schema = {"type": "object", "properties": {"price": {"anyOf": [price, {"$ref": "https://example.invalid/p.json"}]}}}

    assert validate({"price": 1.257}, schema) == {"price": 1.26}
    assert validate({"price": 1.257}, schema, pruning=True) == {"price": 1.26}


@pytest.fixture
def fetched_refs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    requests: list[str] = []

    def fetch(request: Request) -> BytesIO:
        requests.append(request.full_url)
        return BytesIO(b'{"type":"string"}')

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    return requests


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.parametrize("include_local_text", [False, True])
def test_optional_decimal_branch_search_never_fetches_remote_refs(
    pruning: bool, include_local_text: bool, fetched_refs: list[str]
) -> None:
    price = model_json_schema(_LineItem)["properties"]["price"]
    branches = [price, {"$ref": "#/$defs/External"}, {"$ref": "#/$defs/Missing"}]
    if include_local_text:
        branches.append({"$ref": "#/$defs/Identifier"})
    schema = {
        "properties": {
            "value": {
                "$id": "https://example.invalid/field",
                "$defs": {"External": {"allOf": [{"$ref": "remote"}]}, "Identifier": {"pattern": "^00"}},
                "anyOf": branches,
            }
        }
    }

    result = validate({"value": "0012"}, schema, pruning=pruning)

    assert fetched_refs == []
    assert result == {"value": "0012" if include_local_text else 12.0}


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.filterwarnings("ignore:Automatically retrieving remote references:DeprecationWarning")
def test_required_decimal_union_branch_uses_normal_resolution(pruning: bool, fetched_refs: list[str]) -> None:
    price = model_json_schema(_LineItem)["properties"]["price"]
    remote = "https://example.invalid/identifier"
    schema = {"items": {"anyOf": [price, {"$ref": remote}]}}

    assert validate(["0012", "SKU"], schema, pruning=pruning) == [12.0, "SKU"]
    assert fetched_refs == [remote]


class _Short(BaseModel):
    price: float


class _Full(BaseModel):
    price: Decimal = Field(decimal_places=2)
    currency: str


class _Priced(BaseModel):
    item: _Short | _Full


def test_union_prefers_the_branch_that_keeps_every_field() -> None:
    """A Decimal field doesn't make its branch count as pruned, so `Full` wins over `Short` dropping `currency`."""
    schema = model_json_schema(_Priced)

    result = validate({"item": {"price": 1.257, "currency": "USD"}}, schema, pruning=True, no_extra_properties=True)

    assert result == {"item": {"price": 1.26, "currency": "USD"}}


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_bounded_decimal_union_preserves_matching_text(keyword: str, pruning: bool) -> None:
    class Charge(BaseModel):
        amount: Decimal = Field(le=10, decimal_places=2)

    class Note(BaseModel):
        amount: str

    class Row(BaseModel):
        entry: Charge | Note

    schema = model_json_schema(Row)
    if keyword == "oneOf":
        entry = schema["properties"]["entry"]
        entry["oneOf"] = entry.pop("anyOf")

    for text in ("12.25", "19.50", "1e400"):
        row = {"entry": {"amount": text}}
        assert validate(row, schema, pruning=pruning) == row
    assert validate({"entry": {"amount": 9.125}}, schema, pruning=pruning) == {"entry": {"amount": 9.13}}
    if keyword == "oneOf":
        with pytest.raises(JSONSchemaValidationError, match="more than one"):
            validate({"entry": {"amount": "9.12"}}, schema, pruning=pruning)


def test_one_of_without_pruning_keeps_exactly_one_match() -> None:
    """Without pruning, a Decimal field anywhere in the schema doesn't switch oneOf to the discriminator shortcut."""
    price = model_json_schema(_LineItem)["properties"]["price"]
    schema = {
        "type": "object",
        "properties": {"amount": price},
        "oneOf": [{"$ref": "#/$defs/Check"}, {"$ref": "#/$defs/Score"}],
        "discriminator": {"propertyName": "kind", "mapping": {"check": "#/$defs/Check"}},
        "$defs": {
            "Check": {"type": "object", "required": ["kind"]},
            "Score": {"type": "object", "required": ["score"]},
        },
    }

    with pytest.raises(JSONSchemaValidationError):
        validate({"kind": "check", "score": 1, "is_valid": True}, schema)
    assert validate({"kind": "check", "amount": 1.257}, schema) == {"kind": "check", "amount": 1.26}


@pytest.mark.parametrize("pruning", [False, True])
def test_one_of_recheck_preserves_plain_text(pruning: bool) -> None:
    price = model_json_schema(_LineItem)["properties"]["price"]
    schema = {"oneOf": [price, {"type": "string"}]}
    assert validate("memo", schema, pruning=pruning) == "memo"


class _DecimalOrText(BaseModel):
    value: Annotated[Decimal, Field(decimal_places=2)] | str


def test_decimal_or_text_keeps_a_long_string() -> None:
    digits = "1" * 27

    assert validate({"value": digits}, model_json_schema(_DecimalOrText)) == {"value": digits}
    assert validate({"value": 1.257}, model_json_schema(_DecimalOrText)) == {"value": 1.26}


def test_failed_branch_checked_by_unevaluated_properties_records_nothing() -> None:
    price = model_json_schema(_LineItem)["properties"]["price"]
    schema = {
        "type": "object",
        "anyOf": [
            {"properties": {"price": price, "currency": {"type": "string"}}, "required": ["price", "currency"]},
            {"properties": {"price": {"type": "number"}}},
        ],
        "unevaluatedProperties": False,
    }

    assert validate({"price": 1.257}, schema) == {"price": 1.257}
    assert validate({"price": 1.257, "currency": "USD"}, schema) == {"price": 1.26, "currency": "USD"}


class _Bounded(BaseModel):
    price: Decimal = Field(max_digits=6, decimal_places=2)


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        ("1234.56", True),
        ("001234.5600", True),
        ("-0.5", True),
        (".5", True),
        ("5.", True),
        ("1.5e3", True),
        ("12345.6", False),
        ("1.234", False),
        ("1234567", False),
        ("", False),
        (".", False),
        ("+", False),
        ("1.2.3", False),
        ("12x", False),
        ("NaN", False),
        ("١٢", False),
    ],
)
def test_decimal_strings_are_checked_against_the_field_constraints(value: str, valid: bool) -> None:
    schema = model_json_schema(_Bounded)
    if valid:
        assert isinstance(validate({"price": value}, schema)["price"], float)
    else:
        with pytest.raises(JSONSchemaValidationError):
            validate({"price": value}, schema)


def test_long_malformed_decimal_string_is_rejected_in_linear_time() -> None:
    schema = model_json_schema(_LineItem)
    start = time.process_time()
    for _ in range(20):
        with pytest.raises(JSONSchemaValidationError):
            validate({"name": "pen", "price": "1" * 12_288 + "X"}, schema)
    assert time.process_time() - start < 2


@pytest.mark.parametrize(("step", "control"), [(None, "12.34"), (Decimal("0.03"), "12.36")])
def test_large_decimal_amounts_survive_parquet(tmp_path: Path, step: Decimal | None, control: str) -> None:
    class Price(BaseModel):
        price: Decimal = Field(max_digits=18, decimal_places=2, multiple_of=step)

    schema = model_json_schema(Price)
    rows = [validate({"price": price}, schema, pruning=True) for price in ("9999999999999999.99", control)]
    path = tmp_path / "prices.parquet"
    lazy.pd.DataFrame(rows).to_parquet(path, index=False)
    assert lazy.pd.read_parquet(path)["price"].tolist() == [1e16, float(control)]
    with pytest.raises(JSONSchemaValidationError):
        validate({"price": "10000000000000000.00"}, schema)


def test_unsupported_decimal_places_skip_rounding() -> None:
    schema = {
        "type": "object",
        "properties": {
            "x": {
                "anyOf": [{"type": "number"}, {"type": "string"}],
                "x-data-designer-decimal": {"decimal_places": 10**6},
            }
        },
    }

    assert validate({"x": 1}, schema) == {"x": 1.0}


class _Code(BaseModel):
    code: Decimal | str


@pytest.mark.parametrize("pruning", [False, True])
def test_string_that_fits_the_str_branch_stays_a_string(pruning: bool) -> None:
    """Like pydantic's smart unions, a string that `str` accepts as-is keeps its leading zeros; numbers still round."""
    schema = model_json_schema(_Code)

    assert validate({"code": "0012"}, schema, pruning=pruning) == {"code": "0012"}
    assert validate({"code": 12.5}, schema, pruning=pruning) == {"code": 12.5}
    # A Decimal-only field still converts the string.
    assert validate({"name": "pen", "price": "0012"}, model_json_schema(_LineItem), pruning=pruning)["price"] == 12.0


def test_decimals_under_unevaluated_properties_write_to_one_parquet_batch(tmp_path: Path) -> None:
    """Values validated by `unevaluatedProperties` are normalized; only the evaluated-key probes record nothing."""
    price = model_json_schema(_LineItem)["properties"]["price"]
    schema = {
        "type": "object",
        "properties": {"note": price},
        "unevaluatedProperties": {"type": "object", "properties": {"price": price}},
    }
    records = [{"item": {"price": "1.25"}}, {"item": {"price": 1.257}}]

    batch = lazy.pd.DataFrame([validate(record, schema) for record in records])
    batch.to_parquet(tmp_path / "batch.parquet", index=False)

    written = lazy.pd.read_parquet(tmp_path / "batch.parquet")
    assert [row["price"] for row in written["item"]] == [1.25, 1.26]


@pytest.mark.parametrize("pruning", [False, True])
def test_decimals_under_unevaluated_items_write_to_one_parquet_batch(tmp_path: Path, pruning: bool) -> None:
    price = model_json_schema(_LineItem)["properties"]["price"]
    item = {"type": "object", "properties": {"price": price}}
    schema = {"properties": {"items": {"type": "array", "unevaluatedItems": item}}}
    rows = [{"items": [{"price": value}]} for value in ("1.25", 1.257)]

    batch = [validate(row, schema, pruning=pruning) for row in rows]

    assert batch == [{"items": [{"price": 1.25}]}, {"items": [{"price": 1.26}]}]
    path = tmp_path / "batch.parquet"
    lazy.pd.DataFrame(batch).to_parquet(path, index=False)
    assert [items[0]["price"] for items in lazy.pd.read_parquet(path)["items"]] == [1.25, 1.26]


@pytest.mark.parametrize("pruning", [False, True])
def test_unevaluated_items_skips_indexes_covered_by_other_keywords(pruning: bool) -> None:
    price = model_json_schema(_LineItem)["properties"]["price"]
    schema = {
        "prefixItems": [{}],
        "contains": {"const": "002"},
        "$defs": {"Price": price},
        "unevaluatedItems": {"$ref": "#/$defs/Price"},
    }

    assert validate(["001", "1.25", "002", 1.257], schema, pruning=pruning) == ["001", 1.25, "002", 1.26]
    with pytest.raises(JSONSchemaValidationError, match="Unevaluated items"):
        validate(["001", "002", "invalid"], schema, pruning=pruning)


@pytest.mark.parametrize("inline", [False, True])
def test_inline_decimal_in_a_conditional_branch_is_normalized(inline: bool) -> None:
    """Moving the Decimal declaration from `$defs` into `then` leaves the output unchanged."""
    price = model_json_schema(_LineItem)["properties"]["price"]
    then = {"properties": {"price": price if inline else {"$ref": "#/$defs/Price"}}}
    schema = {"type": "object", "if": {"properties": {"kind": {"const": "charge"}}}, "then": then}
    if not inline:
        schema["$defs"] = {"Price": price}

    assert validate({"kind": "charge", "price": "1.25"}, schema) == {"kind": "charge", "price": 1.25}


@pytest.mark.parametrize("pruning", [False, True])
def test_decimal_output_at_supported_precision_survives_parquet(tmp_path: Path, pruning: bool) -> None:
    class Price(BaseModel):
        price: Decimal = Field(decimal_places=28)

    class Row(Price):
        items: list[Price] | None

    schema = model_json_schema(Row)
    rows = [
        validate({"price": value, "items": [{"price": value}]}, schema, pruning=pruning) for value in ("1.25", 1.25)
    ]
    path = tmp_path / "prices.parquet"
    lazy.pd.DataFrame(rows).to_parquet(path, index=False)
    written = lazy.pd.read_parquet(path)
    assert written["price"].tolist() == [1.25, 1.25]
    assert [items[0]["price"] for items in written["items"]] == [1.25, 1.25]


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.parametrize("value", [9.999, "10.00", "1e400"])
def test_decimal_output_must_satisfy_its_numeric_bounds(value: float | str, pruning: bool) -> None:
    class Price(BaseModel):
        price: Decimal = Field(lt=10, decimal_places=2)

    class Row(BaseModel):
        items: list[Price]

    with pytest.raises(JSONSchemaValidationError) as error:
        validate({"items": [{"price": value}]}, model_json_schema(Row), pruning=pruning)
    assert list(error.value.path) == ["items", 0, "price"]


@pytest.mark.parametrize("pruning", [False, True])
def test_legacy_decimal_rejects_text_accepted_by_its_pattern(pruning: bool) -> None:
    pattern = r"^(?!^[-+.]*$)[+-]?0*(?:\d{0,4}|(?=[\d.]{1,7}0*$)\d{0,4}\.\d{0,2}0*$)"
    price = {"anyOf": [{"type": "number"}, {"type": "string", "pattern": pattern}]}
    schema = {"type": "object", "properties": {"price": price}}

    with pytest.raises(JSONSchemaValidationError, match="price"):
        validate({"price": "N/A"}, schema, pruning=pruning)


@pytest.mark.parametrize("pruning", [False, True])
def test_legacy_decimal_with_explicit_text_alternative_preserves_identifiers(pruning: bool) -> None:
    schema = {
        "anyOf": [
            {"type": "number"},
            {"type": "string", "pattern": r"^(?!^[-+.]*$)[+-]?0*\d*\.?\d*$"},
            {"type": "string"},
        ]
    }
    assert validate("0012", schema, pruning=pruning) == "0012"
    assert validate("N/A", schema, pruning=pruning) == "N/A"
    schema["anyOf"][-1] = {"type": "null"}
    assert validate("0012", schema, pruning=pruning) == 12.0
    assert validate(None, schema, pruning=pruning) is None


@pytest.mark.parametrize("pruning", [False, True])
def test_decimal_multiple_of_is_local_to_each_alternative(pruning: bool) -> None:
    price = model_json_schema(_LineItem)["properties"]["price"]
    price["anyOf"] = [{"type": "number", "multipleOf": 0.05}, {"multipleOf": 0.03}, {"type": "string"}]
    assert validate(0.03, price, pruning=pruning) == 0.03
    assert validate("0.05", price, pruning=pruning) == 0.05
    with pytest.raises(JSONSchemaValidationError):
        validate("0.07", price, pruning=pruning)


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.parametrize("places", [None, 2])
@pytest.mark.parametrize(
    ("value", "valid"),
    [
        ("0.07", True),
        (0.07, True),
        ("7e-2", True),
        ("0.075", False),
        (0.075, False),
        ("7.5e-2", False),
        ("0.070000000000000001", False),
        ("1e-999999999", False),
    ],
)
def test_decimal_multiple_of_uses_decimal_arithmetic(
    value: float | str, valid: bool, places: int | None, pruning: bool
) -> None:
    class Price(BaseModel):
        price: Decimal = Field(multiple_of=Decimal("0.01"), decimal_places=places)

    schema = model_json_schema(Price)
    if valid:
        assert validate({"price": value}, schema, pruning=pruning) == {"price": 0.07}
    else:
        with pytest.raises(JSONSchemaValidationError, match="price"):
            validate({"price": value}, schema, pruning=pruning)
