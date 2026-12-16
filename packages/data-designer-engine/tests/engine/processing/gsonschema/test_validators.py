# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.utils.type_helpers import model_json_schema
from data_designer.engine.processing.gsonschema.validators import (
    JSONSchemaValidationError,
    extend_jsonschema_validator_with_pruning,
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


def test_pruning_supports_drafts_without_union_keywords() -> None:
    validator = extend_jsonschema_validator_with_pruning(lazy.jsonschema.Draft3Validator)
    row = {"extra": 1}
    validator({"type": "object", "additionalProperties": False}).validate(row)
    assert row == {}


@pytest.fixture
def cent_price_schema() -> dict:
    class Price(BaseModel):
        amount: Decimal = Field(multiple_of=Decimal("0.01"))

    return model_json_schema(Price)


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.parametrize("value", ["memo", 0.07])
def test_one_of_keeps_decimal_checks(cent_price_schema: dict, value: str | float, pruning: bool) -> None:
    schema = {"oneOf": [cent_price_schema["properties"]["amount"], {"type": "string"}]}
    assert validate(value, schema, pruning=pruning) == value
    with pytest.raises(JSONSchemaValidationError):
        validate("0.07", schema, pruning=pruning)  # Both alternatives match.


def test_one_of_rechecks_pruned_decimal_with_local_references(cent_price_schema: dict) -> None:
    cent_price_schema["additionalProperties"] = False
    schema = {"$defs": {"Price": cent_price_schema}, "oneOf": [{"$ref": "#/$defs/Price"}, {"type": "string"}]}
    assert validate({"amount": 0.07, "extra": 1}, schema, pruning=True) == {"amount": 0.07}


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
    price: Decimal = Field(decimal_places=2)
    total: str


class _Order(BaseModel):
    total: Decimal = Field(decimal_places=2)
    item: _LineItem
    backup: _LineItem | None
    items: list[_LineItem] | None


@pytest.mark.parametrize("root_keywords", [{}, {"$id": "urn:example:order"}, {"allOf": [{}]}])
def test_nested_decimal_fields_survive_parquet(tmp_path: Path, root_keywords: dict) -> None:
    schema = {**model_json_schema(_Order), **root_keywords}
    rows = []
    for value, optional in [("1.25", True), (1.255, False)]:
        item = {"price": value, "total": "0012"}
        row = {
            "total": value,
            "item": item,
            "backup": item if optional else None,
            "items": [item] if optional else None,
        }
        rows.append(validate(row, schema, pruning=True, no_extra_properties=True))

    assert rows[0]["backup"]["price"] == rows[0]["items"][0]["price"] == 1.25
    assert rows[1]["backup"] is rows[1]["items"] is None
    assert [r["total"] for r in rows] == [1.25, 1.26]
    path = tmp_path / "batch.parquet"
    lazy.pd.DataFrame(rows).to_parquet(path, index=False)
    result = lazy.pd.read_parquet(path)
    assert [item["price"] for item in result["item"]] == [1.25, 1.26]
    assert [item["total"] for item in result["item"]] == ["0012", "0012"]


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
        ("1.20e-1", True),
        ("0e-999999999", True),
        ("12345.6", False),
        ("1.234", False),
        ("1e-999999999", False),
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


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.parametrize("value", ["1.002", "1.002e0", "1002E-3"])
def test_decimal_strings_cannot_round_into_range(value: str, pruning: bool) -> None:
    class Price(BaseModel):
        amount: Decimal = Field(decimal_places=2, le=1)

    with pytest.raises(JSONSchemaValidationError):
        validate({"amount": value}, model_json_schema(Price), pruning=pruning)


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


@pytest.mark.parametrize("pruning", [False, True])
def test_ambiguous_unions_keep_the_validated_values(pruning: bool) -> None:
    class Charge(BaseModel):
        amount: Decimal = Field(decimal_places=2)

    class Note(BaseModel):
        amount: str

    class Record(BaseModel):
        entry: Charge | Note
        value: Decimal | str

    schema = model_json_schema(Record)
    for value in ("0012", 1.257):
        row = {"entry": {"amount": value}, "value": value}
        assert validate(row, schema, pruning=pruning) == row


@pytest.mark.parametrize("value", ["0012", "memo"])
def test_decimal_walk_skips_compound_alternatives(value: str) -> None:
    price = {"x-data-designer-decimal": {}, "anyOf": [{"type": "string"}, {"$ref": "urn:unresolvable:price"}]}
    assert validate(value, price) == value


def test_nullable_decimal_multiple_accepts_null() -> None:
    price = {
        "x-data-designer-decimal": {},
        "anyOf": [{"type": "number", "multipleOf": 0.01}, {"type": "string"}, {"type": "null"}],
    }
    assert validate(None, price) is None


@pytest.mark.parametrize("pruning", [False, True])
@pytest.mark.parametrize("literal", ["const", "enum", "allOf", "$ref"])
def test_enclosing_literal_preserves_nested_decimal(literal: str, pruning: bool) -> None:
    item = {"price": "1.25", "total": "0012"}
    item_schema = model_json_schema(_LineItem)
    assertion = {"const": item}
    if literal == "enum":
        assertion = {"enum": [item]}
    elif literal == "allOf":
        assertion = {"allOf": [assertion]}
    elif literal == "$ref":
        assertion = {"$ref": "#/$defs/LiteralItem", "$defs": {"LiteralItem": assertion}}
    schema = {**item_schema, **assertion}
    assert validate(item, schema, pruning=pruning) == item


@pytest.mark.parametrize("tag", [None, {"max_digits": "3"}, {"decimal_places": True}, {"allow_inf_nan": "false"}])
def test_validate_reports_malformed_decimal_tag(tag: object) -> None:
    price = {"x-data-designer-decimal": tag, "anyOf": [{"type": "number"}, {"type": "string"}]}
    with pytest.raises(JSONSchemaValidationError, match="price") as exc:
        validate({"price": "1.25"}, {"properties": {"price": price}})
    assert list(exc.value.path) == ["price"]


@pytest.mark.parametrize("step", ["1e-200000", True, 0, -0.01, float("inf")])
@pytest.mark.parametrize("field_step", [True, False])
@pytest.mark.parametrize("value", ["1", 1])
def test_decimal_step_must_be_a_positive_finite_json_number(step: object, field_step: bool, value: str | int) -> None:
    number = {"type": "number"}
    price = {"x-data-designer-decimal": {}, "anyOf": [{"type": "string"}, number]}
    (price if field_step else number)["multipleOf"] = step
    with pytest.raises(JSONSchemaValidationError, match="multipleOf"):
        validate(value, price)


@pytest.mark.parametrize("value", ["0.07", 0.07])
def test_decimal_step_on_field_uses_exact_arithmetic(value: str | float) -> None:
    price = {"multipleOf": 0.01, "anyOf": [{"type": "number"}, {"type": "string"}], "x-data-designer-decimal": {}}
    assert validate(value, price) == 0.07
    with pytest.raises(JSONSchemaValidationError):
        validate("0.075", price)
