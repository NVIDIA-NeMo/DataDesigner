# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from typing import Any

from data_designer.config.utils.io_helpers import serialize_data
from data_designer.engine.processing.ginja.exceptions import RecordContentsError

_JSON_PRIMITIVE_TYPES = frozenset((str, int, float, bool, type(None)))


def _is_json_compatible_container(value: Any, seen: set[int] | None) -> bool:
    value_type = type(value)
    if value_type is dict:
        obj_id = id(value)
        if seen is None:
            seen = {obj_id}
        else:
            if obj_id in seen:
                return False
            seen.add(obj_id)
        try:
            for key, item in value.items():
                if type(key) is not str:
                    return False
                if type(item) not in _JSON_PRIMITIVE_TYPES and not _is_json_compatible_container(item, seen):
                    return False
        finally:
            seen.discard(obj_id)
        return True
    if value_type is list:
        obj_id = id(value)
        if seen is None:
            seen = {obj_id}
        else:
            if obj_id in seen:
                return False
            seen.add(obj_id)
        try:
            for item in value:
                if type(item) not in _JSON_PRIMITIVE_TYPES and not _is_json_compatible_container(item, seen):
                    return False
        finally:
            seen.discard(obj_id)
        return True
    return False


def sanitize_record(record: dict) -> dict:
    """Sanitize a record into basic types.

    To prevent any unexpected attributes from being callable from
    the template, we ensure that the record used as context for the
    rendering step consists of basic JSON-compatible Python types
    (dict with str keys, list, str, int, float, bool, None).

    Args:
        record (dict): A dictionary object which can be serialized.

    Raises:
        RecordContentsError if the record contents are not able
            to be represented with JSON.
    """
    if type(record) is dict:
        try:
            if _is_json_compatible_container(record, None):
                return record.copy()
        except RecursionError:
            pass

    try:
        ser = serialize_data(record)
    except (TypeError, ValueError) as e:
        raise RecordContentsError("Unexpected unserializable content found in record.") from e

    return json.loads(ser)
