# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.analysis.dataset_profiler import DatasetProfilerResults
from data_designer.config.config_builder import DataDesignerConfigBuilder
from data_designer.config.dataset_metadata import DatasetMetadata
from data_designer.config.errors import InvalidFileFormatError
from data_designer.config.run_config import ResumeMode
from data_designer.config.seed_source_dataframe import DataFrameSeedSource
from data_designer.config.utils.io_helpers import read_parquet_dataset, serialize_data
from data_designer.config.utils.storage_encoding import (
    decode_storage_dataframe,
    read_dataframe_storage_plan,
    read_storage_plan,
    validate_storage_plans,
)
from data_designer.config.utils.storage_schema import JSON_STORAGE_METADATA_KEY, JSON_STORAGE_RUN_KEY
from data_designer.config.utils.visualization import WithRecordSamplerMixin
from data_designer.engine.dataset_builders.errors import ArtifactStorageError
from data_designer.engine.storage.artifact_storage import ArtifactStorage
from data_designer.integrations.huggingface.client import HuggingFaceHubClient

if TYPE_CHECKING:
    import pandas as pd

    from data_designer.engine.dataset_builders.scheduling.task_model import TaskTrace

ExportFormat = Literal["jsonl", "csv", "parquet"]
SUPPORTED_EXPORT_FORMATS: tuple[str, ...] = get_args(ExportFormat)


class DatasetCreationResults(WithRecordSamplerMixin):
    """Results container for a Data Designer dataset creation run.

    This class provides access to the generated dataset, profiling analysis, and
    visualization utilities. It is returned by the DataDesigner.create() method
    and implements ResultsProtocol of the DataDesigner interface.

    Resume scope: methods that read from the artifact directory (``load_dataset``,
    ``count_records``, ``load_analysis``, ``export``, ``push_to_hub``) reflect the
    full dataset on disk, including rows produced by earlier ``create()`` calls
    that the current invocation resumed. Per-run observability — ``task_traces``
    and any model-usage / telemetry side effects emitted during the call — is
    scoped to the current invocation only, because the original run's in-memory
    state is not persisted across process boundaries.
    """

    def __init__(
        self,
        *,
        artifact_storage: ArtifactStorage,
        analysis: DatasetProfilerResults,
        config_builder: DataDesignerConfigBuilder,
        dataset_metadata: DatasetMetadata,
        requested_num_records: int,
        task_traces: list[TaskTrace] | None = None,
        early_shutdown: bool | None = None,
        requested_resume_mode: ResumeMode | None = None,
        effective_resume_mode: ResumeMode | None = None,
    ):
        """Creates a new instance with results based on a dataset creation run.

        Args:
            artifact_storage: Storage manager for accessing generated artifacts.
            analysis: Profiling results for the generated dataset.
            config_builder: Configuration builder used to create the dataset.
            dataset_metadata: Metadata about the generated dataset (e.g., seed column names).
            requested_num_records: Number of records requested for this invocation.
            task_traces: Optional list of TaskTrace objects from the async scheduler.
                Resume note: only contains traces for the current invocation; traces
                from earlier ``create()`` calls that this run resumed are not
                retained.
            early_shutdown: Whether generation stopped at the early-shutdown gate.
                ``None`` when no generation invocation produced this result object.
            requested_resume_mode: Resume mode requested for this invocation, or
                ``None`` when no generation invocation produced this result object.
            effective_resume_mode: Resume mode selected after compatibility checks,
                or ``None`` when no generation invocation produced this result object.
        """
        self.artifact_storage = artifact_storage
        self._analysis = analysis
        self._config_builder = config_builder
        self.dataset_metadata = dataset_metadata
        self.task_traces: list[TaskTrace] = task_traces or []
        self.requested_num_records = requested_num_records
        self.early_shutdown = early_shutdown
        self.requested_resume_mode = requested_resume_mode
        self.effective_resume_mode = effective_resume_mode

    @property
    def dataset_path(self) -> Path:
        """Return the resolved dataset directory for this result."""
        return self.artifact_storage.base_dataset_path

    @property
    def actual_num_records(self) -> int:
        """Return the total number of records in the result dataset."""
        return self.count_records()

    @property
    def is_partial(self) -> bool:
        """Return whether the result contains fewer records than requested."""
        return self.actual_num_records < self.requested_num_records

    def load_analysis(self) -> DatasetProfilerResults:
        """Load the profiling analysis results for the generated dataset.

        Returns:
            DatasetProfilerResults containing statistical analysis and quality metrics
                for configured columns in the generated dataset.
        """
        return self._analysis

    def load_dataset(self, *, dtype_backend: Literal["pyarrow", "numpy_nullable"] | None = "pyarrow") -> pd.DataFrame:
        """Load the generated dataset as a pandas DataFrame.

        Args:
            dtype_backend: The pandas dtype backend for native columns. `"pyarrow"` (the default)
                selects Arrow-backed dtypes; `"numpy_nullable"` selects pandas nullable dtypes.
                `None` uses pandas' default conversion, including persisted pandas metadata.
                Decoded JSON storage columns remain object dtype for every backend. This option
                does not normalize nested values or repair incompatible persisted dtype metadata.

        Returns:
            A pandas DataFrame containing the full generated dataset.

        Raises:
            ArtifactStorageError: If the dataset artifacts are missing or unreadable.
        """
        try:
            dataset = self.artifact_storage.load_dataset(dtype_backend=dtype_backend)
        except (OSError, lazy.pa.ArrowException) as e:
            raise ArtifactStorageError(f"Failed to load dataset artifacts: {e}") from e
        if dataset is not None and dataset.empty:
            self._get_batch_files()
        return dataset

    def to_config_builder(self, columns: list[str] | None = None) -> DataDesignerConfigBuilder:
        """Create a new config builder seeded from this result dataset.

        Loads the full dataset into memory; intended for interactive use. For
        production pipelines, prefer ``CompositeWorkflow``.
        """
        df = self.load_dataset()
        if columns is not None:
            df = df.loc[:, columns]
        if JSON_STORAGE_RUN_KEY in df.attrs:
            df.attrs[JSON_STORAGE_RUN_KEY] = read_dataframe_storage_plan(df).model_dump()
        return DataDesignerConfigBuilder(
            model_configs=self._config_builder.model_configs,
            tool_configs=self._config_builder.tool_configs,
        ).with_seed_dataset(DataFrameSeedSource(df=df.copy()))

    def count_records(self) -> int:
        """Return the total number of records in the generated dataset.

        Counts rows by reading Parquet file metadata only — no data pages are
        loaded, so memory usage is constant regardless of dataset size.

        Returns:
            Total row count across all batch parquet files.

        Raises:
            ArtifactStorageError: If the dataset artifacts are missing or unreadable.
        """
        batch_files = self._get_batch_files()
        try:
            return sum(lazy.pq.read_metadata(f).num_rows for f in batch_files)
        except (OSError, lazy.pa.ArrowException) as e:
            raise ArtifactStorageError(f"Failed to read dataset artifacts: {e}") from e

    def _get_batch_files(self) -> list[Path]:
        batch_files = sorted(self.artifact_storage.final_dataset_path.glob("batch_*.parquet"))
        if not batch_files:
            raise ArtifactStorageError("No batch parquet files found.")
        return batch_files

    def load_processor_dataset(self, processor_name: str) -> pd.DataFrame:
        """Load the dataset generated by a processor.

        This only works for processors that write their artifacts in Parquet format.

        Args:
            processor_name: The name of the processor to load the dataset from.

        Returns:
            A pandas DataFrame containing the dataset generated by the processor.

        Raises:
            ArtifactStorageError: If the processor artifacts are missing or unreadable.
        """
        try:
            return self.artifact_storage.load_processor_dataset(processor_name)
        except (OSError, lazy.pa.ArrowException) as e:
            raise ArtifactStorageError(f"Failed to load processor dataset artifacts: {e}") from e

    def get_path_to_processor_artifacts(self, processor_name: str) -> Path:
        """Get the path to the artifacts generated by a processor.

        Args:
            processor_name: The name of the processor to load the artifact from.

        Returns:
            The path to the artifacts.
        """
        if not self.artifact_storage.processors_outputs_path.exists():
            raise ArtifactStorageError(f"Processor {processor_name} has no artifacts.")
        return self.artifact_storage.processors_outputs_path / processor_name

    def export(self, path: Path | str, *, format: ExportFormat | None = None) -> Path:
        """Export the generated dataset to a single file by streaming batch files.

        The output format is inferred from the file extension when *format* is
        omitted.  Pass *format* explicitly to override the extension (e.g. write a
        ``.txt`` file as JSONL).

        Unlike :meth:`load_dataset`, this method never materialises the full dataset
        in memory — it reads batch parquet files one at a time and appends each to
        the output file, keeping peak memory proportional to a single batch.

        Args:
            path: Output file path. The exact path is used as-is; the extension is
                not rewritten.
            format: Output format. One of ``'jsonl'``, ``'csv'``, or ``'parquet'``.
                When omitted, the format is inferred from the file extension.

        Returns:
            Path to the written file.

        Raises:
            InvalidFileFormatError: If the format cannot be determined or is not
                one of the supported values.
            ArtifactStorageError: If batch parquet files are missing or unreadable.

        Example:
            >>> results = data_designer.create(config, num_records=1000)
            >>> results.export("output.jsonl")
            PosixPath('output.jsonl')
            >>> results.export("output.csv")
            PosixPath('output.csv')
            >>> results.export("output.txt", format="jsonl")
            PosixPath('output.txt')
        """
        path = Path(path)
        resolved_format: str = format if format is not None else path.suffix.lstrip(".").lower()
        if resolved_format not in SUPPORTED_EXPORT_FORMATS:
            raise InvalidFileFormatError(
                f"Unsupported export format: {resolved_format!r}. Choose one of: {', '.join(SUPPORTED_EXPORT_FORMATS)}."
            )
        batch_files = self._get_batch_files()
        if resolved_format == "jsonl":
            _export_jsonl(batch_files, path)
        elif resolved_format == "csv":
            _export_csv(batch_files, path)
        elif resolved_format == "parquet":
            _export_parquet(batch_files, path)
        return path

    def push_to_hub(
        self,
        repo_id: str,
        description: str,
        *,
        token: str | None = None,
        private: bool = False,
        tags: list[str] | None = None,
    ) -> str:
        """Push dataset to HuggingFace Hub.

        Uploads all artifacts including:
        - Main parquet batch files (data subset)
        - Processor output batch files ({processor_name} subsets)
        - Configuration (builder_config.json)
        - Metadata (metadata.json)
        - Auto-generated dataset card (README.md)

        Args:
            repo_id: HuggingFace repo ID (e.g., "username/my-dataset")
            description: Custom description text for the dataset card.
                Appears after the title.
            token: HuggingFace API token. If None, the token is automatically
                resolved from HF_TOKEN environment variable or cached credentials
                from `hf auth login`.
            private: Create private repo
            tags: Additional custom tags for the dataset.

        Returns:
            URL to the uploaded dataset

        Example:
            >>> results = data_designer.create(config, num_records=1000)
            >>> description = "This dataset contains synthetic conversations for training chatbots."
            >>> results.push_to_hub("username/my-synthetic-dataset", description, tags=["chatbot", "conversation"])
            'https://huggingface.co/datasets/username/my-synthetic-dataset'
        """
        client = HuggingFaceHubClient(token=token)
        return client.upload_dataset(
            repo_id=repo_id,
            base_dataset_path=self.artifact_storage.base_dataset_path,
            private=private,
            description=description,
            tags=tags,
        )


def _export_jsonl(batch_files: list[Path], output: Path) -> None:
    """Write *batch_files* to *output* as JSONL, one record per line.

    Each batch is appended in turn so peak memory stays proportional to one batch.
    """
    with output.open("w", encoding="utf-8") as f:
        for batch_file in batch_files:
            try:
                table = lazy.pq.ParquetFile(batch_file).read()
                plan = read_storage_plan(table.schema)
                chunk = table.to_pandas()
            except (OSError, lazy.pa.ArrowException) as e:
                raise ArtifactStorageError(f"Failed to read dataset artifact {batch_file}: {e}") from e
            content = chunk.to_json(orient="records", lines=True, force_ascii=False, date_format="iso")
            if content and plan.columns:
                # Keep encoded leaves as text through pandas' JSON conversion,
                # which rounds floats. Decode them only after native fields have
                # received the usual date/null normalization.
                records = [json.loads(line) for line in content.split("\n") if line]
                logical = decode_storage_dataframe(lazy.pd.DataFrame(records, dtype=object), plan)
                for record in logical.to_dict(orient="records"):
                    f.write(serialize_data(record, allow_nan=False) + "\n")
            elif content:
                f.write(content)


def _export_csv(batch_files: list[Path], output: Path) -> None:
    """Write *batch_files* to *output* as CSV with a single header row."""
    for i, batch_file in enumerate(batch_files):
        try:
            chunk = read_parquet_dataset(batch_file)
        except (OSError, lazy.pa.ArrowException) as e:
            raise ArtifactStorageError(f"Failed to read dataset artifact {batch_file}: {e}") from e
        for name in chunk.attrs.get(JSON_STORAGE_RUN_KEY, {}).get("columns", {}):
            chunk[name] = lazy.pd.Series(
                [
                    serialize_data(_normalize_csv_json_value(value), allow_nan=False)
                    if isinstance(value, (dict, list))
                    else value
                    for value in chunk[name]
                ],
                index=chunk.index,
                dtype=object,
            )
        chunk.to_csv(output, mode="a" if i > 0 else "w", header=(i == 0), index=False)


def _normalize_csv_json_value(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _normalize_csv_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_csv_json_value(item) for item in value]
    return value


def _export_parquet(batch_files: list[Path], output: Path) -> None:
    """Write *batch_files* to *output* as a single Parquet file.

    Schemas are unified across batches before writing so that columns with minor
    type drift (e.g. ``int64`` vs ``float64`` across batches) are cast to a
    consistent schema rather than causing a write error.

    Raises:
        InvalidFileFormatError: If batch schemas have incompatible column names or
            types that cannot be unified or cast.
    """
    try:
        schemas = [lazy.pq.read_schema(f) for f in batch_files]
    except (OSError, lazy.pa.ArrowException) as e:
        raise ArtifactStorageError(f"Failed to read dataset artifacts: {e}") from e
    plan = validate_storage_plans(schemas)
    try:
        # promote_options="permissive" allows minor numeric type drift (e.g. int64 → double)
        unified_schema = lazy.pa.unify_schemas(schemas, promote_options="permissive")
    except (lazy.pa.ArrowInvalid, lazy.pa.ArrowTypeError) as e:
        raise InvalidFileFormatError(f"Cannot unify batch schemas for parquet export: {e}") from e
    if plan.columns:
        unified_schema = unified_schema.with_metadata(
            {**(unified_schema.metadata or {}), JSON_STORAGE_METADATA_KEY: plan.model_dump_json().encode()}
        )
    with lazy.pq.ParquetWriter(output, unified_schema) as writer:
        for batch_file in batch_files:
            try:
                table = lazy.pq.read_table(batch_file)
            except (OSError, lazy.pa.ArrowException) as e:
                raise ArtifactStorageError(f"Failed to read dataset artifact {batch_file}: {e}") from e
            try:
                writer.write_table(table.select(unified_schema.names).cast(unified_schema))
            except (KeyError, lazy.pa.ArrowInvalid, ValueError) as e:
                raise InvalidFileFormatError(f"Cannot cast batch {batch_file.name} to unified schema: {e}") from e
