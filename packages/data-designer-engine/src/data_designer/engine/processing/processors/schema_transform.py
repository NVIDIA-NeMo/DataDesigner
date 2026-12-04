# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import json
import logging
from typing import TYPE_CHECKING, Any

from data_designer.config.processors import SchemaTransformProcessorConfig
from data_designer.config.utils.misc import extract_keywords_from_jinja2_template
from data_designer.config.utils.storage_encoding import create_logical_dataframe
from data_designer.config.utils.storage_schema import JsonStoragePlan
from data_designer.engine.processing.ginja.environment import WithJinja2UserTemplateRendering
from data_designer.engine.processing.processors.base import Processor
from data_designer.engine.processing.utils import TemplateContextPreparer, dataframe_to_records
from data_designer.engine.storage.artifact_storage import BatchStage

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


def _escape_value_for_json(value: Any) -> str:
    """Escape a value for safe embedding inside a JSON string.

    Unlike prompt or expression templates (which produce plain text),
    schema transform templates produce JSON. Values interpolated into
    a JSON string must be escaped - e.g. quotes and backslashes - so
    the rendered output is valid JSON. We pass this as record_str_fn
    to also enable nested dot access, such as `{{ col.sub.field }}`, on
    deserialized JSON columns.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)[1:-1]
    if isinstance(value, (dict, list)):
        # Double-encode: inner json.dumps serializes the structure to a JSON string;
        # outer json.dumps + [1:-1] escapes that string for embedding inside a JSON
        # string literal (e.g. {"full": "{{ result }}"} -> {"full": "{...}"}).
        return json.dumps(json.dumps(value))[1:-1]
    if value is None:
        return "null"
    return str(value)


class SchemaTransformProcessor(WithJinja2UserTemplateRendering, Processor[SchemaTransformProcessorConfig]):
    """Transforms dataset schema using Jinja2 templates after each batch."""

    @property
    def template_as_str(self) -> str:
        return json.dumps(self.config.template)

    @functools.cached_property
    def template_context(self) -> TemplateContextPreparer:
        return TemplateContextPreparer(
            keep_scalar_strings=self.resource_provider.run_config.keep_template_scalar_strings,
            columns=extract_keywords_from_jinja2_template(self.template_as_str),
            warned_columns=self.resource_provider.template_coercion_warnings,
        )

    def process_after_batch(self, data: pd.DataFrame, *, current_batch_number: int | None) -> pd.DataFrame:
        if len(data) == 0:
            return data
        formatted_data = self._transform(data)
        missing = set(self.config.json_storage_columns) - set(formatted_data.columns)
        if missing:
            raise ValueError(f"JSON storage columns missing from processor output: {sorted(missing)}")
        storage = JsonStoragePlan(columns={name: [[]] for name in self.config.json_storage_columns})
        if current_batch_number is not None:
            self.artifact_storage.write_batch_to_parquet_file(
                batch_number=current_batch_number,
                dataframe=formatted_data,
                batch_stage=BatchStage.PROCESSORS_OUTPUTS,
                subfolder=self.config.name,
                json_storage=storage,
            )
        else:
            self.artifact_storage.write_parquet_file(
                parquet_file_name=f"{self.config.name}.parquet",
                dataframe=formatted_data,
                batch_stage=BatchStage.PROCESSORS_OUTPUTS,
                json_storage=storage,
            )
        return data

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        self.prepare_jinja2_template_renderer(
            self.template_as_str, data.columns.to_list(), record_str_fn=_escape_value_for_json
        )
        formatted_records = []
        for record in dataframe_to_records(data):
            deserialized = self.template_context.prepare(record)
            rendered = self.render_template(deserialized)
            formatted_records.append(json.loads(rendered))
        return create_logical_dataframe(formatted_records, self.config.json_storage_columns)
