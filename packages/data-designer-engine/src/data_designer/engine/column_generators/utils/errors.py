# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from data_designer.engine.errors import DataDesignerError


class PromptTemplateRenderError(DataDesignerError): ...


class ExpressionTemplateRenderError(DataDesignerError): ...


class SeedDatasetError(DataDesignerError): ...


class CustomColumnGenerationError(DataDesignerError): ...


class PoolChoiceError(DataDesignerError):
    """A pool-choice cell could not be drawn from its record's pool.

    The scheduler treats this as an expected per-row rejection: it drops only the
    row, keeps the outcome out of the early-shutdown window, and logs one warning
    per ``(column_name, reason)`` instead of one per row.
    """

    def __init__(self, message: str, *, column_name: str, reason: str) -> None:
        super().__init__(message)
        self.column_name = column_name
        self.reason = reason
