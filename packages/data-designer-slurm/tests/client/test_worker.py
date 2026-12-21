# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import ClientWorkerCase, FakeCreationResults, FakeDataDesigner

import data_designer.slurm.client.execution as execution_module
import data_designer.slurm.client.worker as worker_module
from data_designer.config import ResumeMode
from data_designer.slurm.client.errors import ClientWorkerError
from data_designer.slurm.client.execution import ClientWorker
from data_designer.slurm.client.records import (
    ClientEnvironmentManifest,
    ClientEnvironmentOutcome,
    ClientErrorCode,
    ClientOutcome,
    ClientPluginEntryPoint,
    ClientProgress,
    ClientProgressPhase,
    ClientResult,
)
from data_designer.slurm.contracts import compute_serialized_json_sha256
from data_designer.slurm.planning import ResolvedDependencyLock, ResolvedSlurmRunPlan
from data_designer.slurm.runtime.ports import resolve_allocation_plan
from data_designer.slurm.state import CandidateOutputManifest, compute_candidate_schema_digest
from data_designer.slurm.state.artifacts import CandidateArtifactVerifier


def test_preflight_materializes_endpoint_and_ready_environment(client_worker_case: ClientWorkerCase) -> None:
    designers: list[FakeDataDesigner] = []

    def factory(**kwargs: object) -> FakeDataDesigner:
        designer = FakeDataDesigner(**kwargs)
        designers.append(designer)
        return designer

    manifest = ClientWorker(data_designer_factory=factory).preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    assert manifest.outcome is ClientEnvironmentOutcome.READY
    assert designers[0].validated_builder is not None
    model_config = designers[0].validated_builder.model_configs[0]
    assert model_config.model == client_worker_case.plan.deployments[0].served_model_name
    assert model_config.provider == "slurm-generator"
    assert designers[0].initialization["model_providers"][0].endpoint == next(
        iter(client_worker_case.endpoints.values())
    )


def test_preflight_rejects_endpoint_from_another_gpu_allocation(client_worker_case: ClientWorkerCase) -> None:
    alias = client_worker_case.plan.deployments[0].authored.model_alias

    with pytest.raises(ClientWorkerError, match="runtime model endpoint is invalid"):
        ClientWorker(data_designer_factory=FakeDataDesigner, environment={"SLURM_JOB_GPUS": "0"}).preflight(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints={alias: "http://127.0.0.1:10256/v1"},
            plugins=(),
        )


def test_preflight_rejects_missing_managed_assets(client_worker_case: ClientWorkerCase) -> None:
    Path(client_worker_case.plan.invocation.effective_input_bindings.managed_assets_path).rmdir()

    with pytest.raises(ClientWorkerError) as error:
        ClientWorker(data_designer_factory=FakeDataDesigner).preflight(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
        )

    assert error.value.code is ClientErrorCode.CONFIG_INVALID
    manifest = ClientEnvironmentManifest.model_validate_json(
        (client_worker_case.attempt_dir / "client-environment.json").read_text()
    )
    assert manifest.outcome is ClientEnvironmentOutcome.FAILED


@pytest.mark.parametrize("previous_result", [False, True])
def test_preflight_reports_validation_error_on_restart(
    client_worker_case: ClientWorkerCase, monkeypatch: pytest.MonkeyPatch, previous_result: bool
) -> None:
    case = client_worker_case
    result = case.attempt_dir / "client-result.json"
    if previous_result:
        result.write_text("previous execution")
    monkeypatch.setattr(FakeDataDesigner, "validate", Mock(side_effect=ValueError("invalid config")))

    with pytest.raises(ClientWorkerError, match="Data Designer configuration is invalid") as error:
        ClientWorker(data_designer_factory=FakeDataDesigner).preflight(
            case.plan_path, prepared=case.prepared, endpoints=case.endpoints, plugins=()
        )

    assert error.value.code is ClientErrorCode.CONFIG_INVALID
    progress = ClientProgress.model_validate_json((case.attempt_dir / "client-progress.json").read_text())
    assert progress.error_code == ClientErrorCode.CONFIG_INVALID
    if previous_result:
        assert result.read_text() == "previous execution"
    else:
        assert ClientResult.model_validate_json(result.read_text()).error_code == ClientErrorCode.CONFIG_INVALID.value


def test_preflight_normalizes_context_construction_failure(client_worker_case: ClientWorkerCase) -> None:
    def factory(**_: object) -> FakeDataDesigner:
        raise RuntimeError("credential=do-not-persist")

    with pytest.raises(ClientWorkerError) as error:
        ClientWorker(data_designer_factory=factory).preflight(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
        )

    assert error.value.code is ClientErrorCode.CONFIG_INVALID
    persisted = (client_worker_case.attempt_dir / "client-environment.json").read_text()
    assert "do-not-persist" not in persisted
    assert ClientEnvironmentManifest.model_validate_json(persisted).error_code == ClientErrorCode.CONFIG_INVALID.value


def test_main_preserves_equals_in_model_alias(
    client_worker_case: ClientWorkerCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment_builder = Mock()
    environment_builder.prepare.return_value = client_worker_case.prepared
    worker = Mock()
    modules = {
        "data_designer.slurm.client.plugins": SimpleNamespace(discover_plugins=lambda _: ()),
        "data_designer.slurm.client.execution": SimpleNamespace(ClientWorker=lambda: worker),
    }
    monkeypatch.setattr(worker_module, "ClientEnvironmentBuilder", lambda: environment_builder)
    monkeypatch.setattr(worker_module, "activate_environment", lambda _: None)
    monkeypatch.setattr(worker_module, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    endpoint = "http://127.0.0.1:17000/v1"

    result = worker_module.main(
        [
            "preflight",
            "--plan",
            client_worker_case.plan_path.as_posix(),
            "--shard-id",
            client_worker_case.prepared.shard_id,
            "--attempt-id",
            client_worker_case.prepared.attempt_id,
            "--attempt-dir",
            client_worker_case.attempt_dir.as_posix(),
            "--resume-mode",
            "always",
            "--endpoint",
            f"judge=v2={endpoint}",
        ]
    )

    assert result == 0
    assert worker.preflight.call_args.kwargs["endpoints"] == {"judge=v2": endpoint}
    assert worker.preflight.call_args.kwargs["retry_resume"] is ResumeMode.ALWAYS


@pytest.mark.parametrize(
    ("record_delta", "expected_outcome"),
    ((0, ClientOutcome.COMPLETE), (-1, ClientOutcome.PARTIAL)),
)
def test_run_persists_semantic_result_and_candidate(
    client_worker_case: ClientWorkerCase,
    record_delta: int,
    expected_outcome: ClientOutcome,
) -> None:
    actual_records = client_worker_case.plan.shards[0].requested_records + record_delta
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, actual_records=actual_records))
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )
    result = worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    assert result.outcome is expected_outcome
    assert result.actual_records == actual_records
    persisted = ClientResult.model_validate_json((client_worker_case.attempt_dir / "client-result.json").read_text())
    candidate = CandidateOutputManifest.model_validate_json(
        (client_worker_case.attempt_dir / "output-manifest.json").read_text()
    )
    progress = ClientProgress.model_validate_json((client_worker_case.attempt_dir / "client-progress.json").read_text())
    assert persisted == result
    assert candidate.actual_records == actual_records
    assert tuple(file.relative_path for file in candidate.files) == ("parquet-files/batch_00000.parquet",)
    assert not (client_worker_case.attempt_dir / "dataset/part-00000.parquet").exists()
    assert result.candidate_output_manifest.sha256 == candidate.compute_sha256()
    assert progress.phase is ClientProgressPhase.COMPLETE


def test_progress_metadata_error_does_not_abort_generation(
    client_worker_case: ClientWorkerCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, batch_count=2))
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )
    original = pq.read_metadata
    reads = 0

    def fail_once(path: Path) -> object:
        nonlocal reads
        reads += 1
        if reads == 1:
            raise OSError("transient metadata read failure")
        return original(path)

    monkeypatch.setattr(execution_module.lazy.pq, "read_metadata", fail_once)
    result = worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    assert result.outcome is ClientOutcome.COMPLETE
    assert result.actual_records == client_worker_case.plan.shards[0].requested_records


def test_progress_retries_transient_batch_metadata_errors(
    client_worker_case: ClientWorkerCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, batch_count=3))
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )
    original_read = pq.read_metadata
    original_best_effort = execution_module._ProgressWriter.best_effort  # noqa: SLF001
    failed = False
    generating_counts: list[int | None] = []

    def fail_second_batch_once(path: Path) -> object:
        nonlocal failed
        if path.name == "batch_00001.parquet" and not failed:
            failed = True
            raise OSError("transient metadata read failure")
        return original_read(path)

    def observe_progress(
        writer: object,
        phase: ClientProgressPhase,
        *,
        completed_records: int | None = None,
        error_code: ClientErrorCode | None = None,
    ) -> None:
        if phase is ClientProgressPhase.GENERATING:
            generating_counts.append(completed_records)
        original_best_effort(writer, phase, completed_records=completed_records, error_code=error_code)

    monkeypatch.setattr(execution_module.lazy.pq, "read_metadata", fail_second_batch_once)
    monkeypatch.setattr(execution_module._ProgressWriter, "best_effort", observe_progress)  # noqa: SLF001
    result = worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    assert failed
    assert result.outcome is ClientOutcome.COMPLETE
    assert generating_counts[-1] == result.actual_records


def test_run_normalizes_parquet_schema_metadata(client_worker_case: ClientWorkerCase) -> None:
    worker = ClientWorker(
        data_designer_factory=partial(FakeDataDesigner, schema_metadata={b"producer": b"data-designer"})
    )
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    candidate = CandidateOutputManifest.model_validate_json(
        (client_worker_case.attempt_dir / "output-manifest.json").read_text()
    )
    schema = pq.read_schema(client_worker_case.attempt_dir / "dataset/parquet-files/batch_00000.parquet")
    assert candidate.dataset_schema_digest == compute_candidate_schema_digest(schema)


@pytest.mark.parametrize("batch_count", (2, 65))
def test_run_uses_batch_files_when_candidate_is_bounded(
    client_worker_case: ClientWorkerCase,
    batch_count: int,
) -> None:
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, batch_count=batch_count))
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )
    worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    candidate = CandidateOutputManifest.model_validate_json(
        (client_worker_case.attempt_dir / "output-manifest.json").read_text()
    )
    if batch_count == 2:
        assert tuple(file.relative_path for file in candidate.files) == (
            "parquet-files/batch_00000.parquet",
            "parquet-files/batch_00001.parquet",
        )
        assert not (client_worker_case.attempt_dir / "dataset/part-00000.parquet").exists()
        with CandidateArtifactVerifier().verify(candidate) as verified:
            assert sum(verified.record_counts) == candidate.actual_records
            assert verified.dataset_schema_digest == candidate.dataset_schema_digest
    else:
        assert tuple(file.relative_path for file in candidate.files) == ("part-00000.parquet",)
        assert (client_worker_case.attempt_dir / "dataset/part-00000.parquet").is_file()


def test_run_rejects_unreadable_fixed_size_list_export(
    client_worker_case: ClientWorkerCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    def export(self: FakeCreationResults, path: Path, *, format: str) -> Path:
        values = pa.array([None] * self.actual_num_records, type=pa.list_(pa.int64(), 2))
        pq.write_table(pa.table({"value": values}), path)
        return path

    monkeypatch.setattr(FakeCreationResults, "export", export)
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, batch_count=2, mixed_batch_schemas=True))
    case = client_worker_case
    worker.preflight(case.plan_path, prepared=case.prepared, endpoints=case.endpoints, plugins=())
    with pytest.raises(ClientWorkerError) as error:
        worker.run(case.plan_path, prepared=case.prepared, endpoints=case.endpoints, plugins=())
    assert error.value.code is ClientErrorCode.OUTPUT_INVALID
    assert not (case.attempt_dir / "output-manifest.json").exists()


def test_run_exports_batches_with_different_schemas(client_worker_case: ClientWorkerCase) -> None:
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, batch_count=2, mixed_batch_schemas=True))
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )
    worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    candidate = CandidateOutputManifest.model_validate_json(
        (client_worker_case.attempt_dir / "output-manifest.json").read_text()
    )
    assert tuple(file.relative_path for file in candidate.files) == ("part-00000.parquet",)


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    (
        (RuntimeError("credential=do-not-persist"), ClientErrorCode.GENERATION_FAILED),
        (KeyboardInterrupt(), ClientErrorCode.INTERRUPTED),
    ),
)
def test_run_normalizes_generation_failures(
    client_worker_case: ClientWorkerCase,
    failure: BaseException,
    expected_code: ClientErrorCode,
) -> None:
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, create_error=failure))
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    with pytest.raises(ClientWorkerError) as error:
        worker.run(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
        )

    assert error.value.code is expected_code
    persisted = (client_worker_case.attempt_dir / "client-result.json").read_text()
    assert "do-not-persist" not in persisted
    assert ClientResult.model_validate_json(persisted).error_code == expected_code.value


def test_run_rejects_overcount_as_invalid_output(client_worker_case: ClientWorkerCase) -> None:
    actual_records = client_worker_case.plan.shards[0].requested_records + 1
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, actual_records=actual_records))
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    with pytest.raises(ClientWorkerError) as error:
        worker.run(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
        )

    assert error.value.code is ClientErrorCode.OUTPUT_INVALID
    persisted = ClientResult.model_validate_json((client_worker_case.attempt_dir / "client-result.json").read_text())
    assert persisted.error_code == ClientErrorCode.OUTPUT_INVALID.value


@pytest.mark.parametrize("interrupted", [False, True])
def test_preflight_rejects_required_resume_without_checkpoint(
    client_worker_case: ClientWorkerCase, interrupted: bool
) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["invocation"]["authored"]["resume"] = "if_possible" if interrupted else "always"
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())
    if interrupted:
        workspace = Path(plan.shards[0].resume_workspace.path)
        workspace.mkdir()
        (workspace / "builder_config.json").touch()

    with pytest.raises(ClientWorkerError) as error:
        ClientWorker(data_designer_factory=FakeDataDesigner).preflight(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
            retry_resume=ResumeMode.ALWAYS if interrupted else None,
        )

    assert error.value.code is ClientErrorCode.CONFIG_INVALID


def test_run_relocates_completed_resume_downgrade(client_worker_case: ClientWorkerCase) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["invocation"]["authored"]["resume"] = "always"
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())
    resume_path = Path(plan.shards[0].resume_workspace.path)
    resume_path.mkdir()
    (resume_path / "metadata.json").touch()
    worker = ClientWorker(data_designer_factory=FakeDataDesigner)
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    result = worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    assert result.effective_resume_mode == "never"
    assert not resume_path.exists()
    assert (client_worker_case.attempt_dir / "dataset").is_dir()


def test_if_possible_without_workspace_uses_attempt_dataset(client_worker_case: ClientWorkerCase) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["invocation"]["authored"]["resume"] = "if_possible"
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())
    worker = ClientWorker(data_designer_factory=FakeDataDesigner)
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    result = worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    assert result.requested_resume_mode == "if_possible"
    assert result.effective_resume_mode == "never"
    assert result.dataset_path == (client_worker_case.attempt_dir / "dataset").as_posix()


@pytest.mark.parametrize("retry_resume", [ResumeMode.NEVER, ResumeMode.ALWAYS])
def test_retry_resume_mode_controls_if_possible_generation(
    client_worker_case: ClientWorkerCase,
    retry_resume: ResumeMode,
) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["invocation"]["authored"]["resume"] = "if_possible"
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())
    if retry_resume is ResumeMode.ALWAYS:
        resume_path = Path(plan.shards[0].resume_workspace.path)
        resume_path.mkdir()
        (resume_path / "metadata.json").touch()
    worker = ClientWorker(
        data_designer_factory=partial(FakeDataDesigner, effective_resume=retry_resume),
    )
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
        retry_resume=retry_resume,
    )

    result = worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
        retry_resume=retry_resume,
    )

    expected_path = (
        Path(plan.shards[0].resume_workspace.path)
        if retry_resume is ResumeMode.ALWAYS
        else client_worker_case.attempt_dir / "dataset"
    )
    assert result.requested_resume_mode == "if_possible"
    assert result.effective_resume_mode == retry_resume.value
    assert result.dataset_path == expected_path.as_posix()


def test_retry_rejects_effective_resume_mode_drift(client_worker_case: ClientWorkerCase) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["invocation"]["authored"]["resume"] = "if_possible"
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())
    resume_path = Path(plan.shards[0].resume_workspace.path)
    resume_path.mkdir()
    (resume_path / "metadata.json").touch()
    worker = ClientWorker(data_designer_factory=FakeDataDesigner)
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
        retry_resume=ResumeMode.ALWAYS,
    )

    with pytest.raises(ClientWorkerError) as error:
        worker.run(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
            retry_resume=ResumeMode.ALWAYS,
        )

    assert error.value.code is ClientErrorCode.OUTPUT_INVALID


@pytest.mark.parametrize("precreated", [False, True])
@pytest.mark.parametrize("retry_resume", [ResumeMode.NEVER, ResumeMode.ALWAYS])
def test_if_possible_interruption_preserves_workspace_for_retry(
    client_worker_case: ClientWorkerCase, precreated: bool, retry_resume: ResumeMode
) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["invocation"]["authored"]["resume"] = "if_possible"
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())
    resume_path = Path(plan.shards[0].resume_workspace.path)
    if precreated:
        resume_path.mkdir()
    interrupted = ClientWorker(
        data_designer_factory=partial(
            FakeDataDesigner,
            batch_count=int(retry_resume is ResumeMode.ALWAYS),
            create_error_after_batch=KeyboardInterrupt(),
        )
    )
    interrupted.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    with pytest.raises(ClientWorkerError):
        interrupted.run(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
        )

    batch = resume_path / "parquet-files/batch_00000.parquet"
    assert batch.is_file() == (retry_resume is ResumeMode.ALWAYS)
    (resume_path / "builder_config.json").touch()
    if retry_resume is ResumeMode.ALWAYS:
        (resume_path / "metadata.json").touch()
    attempt_dir = resume_path.parent / "attempts" / "attempt-0002"
    scratch_root = client_worker_case.scratch_root.parent / "retry-scratch"
    overlay_path = scratch_root / "client-env" / "site-packages"
    overlay_path.mkdir(parents=True)
    prepared = replace(
        client_worker_case.prepared,
        attempt_id="attempt-0002",
        attempt_dir=attempt_dir,
        scratch_root=scratch_root,
        overlay_path=overlay_path,
    )
    retry = ClientWorker(data_designer_factory=partial(FakeDataDesigner, effective_resume=retry_resume))
    retry.preflight(
        client_worker_case.plan_path,
        prepared=prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
        retry_resume=retry_resume,
    )

    result = retry.run(
        client_worker_case.plan_path,
        prepared=prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
        retry_resume=retry_resume,
    )

    assert result.effective_resume_mode == retry_resume
    expected_path = resume_path if retry_resume is ResumeMode.ALWAYS else attempt_dir / "dataset"
    assert result.dataset_path == expected_path.as_posix()
    assert result.candidate_output_manifest is not None


@pytest.mark.parametrize("kind", [None, "processor", "column-generator"], ids=["missing", "wrong-kind", "unregistered"])
def test_preflight_requires_registered_column_generator(client_worker_case: ClientWorkerCase, kind: str | None) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["array_tasks"].update(count=2, shardable_plugin_column_types=["example-plugin"])
    first = payload["shards"][0]
    first["record_range"]["end_index_exclusive"] = 4
    payload["shards"].append(
        dict(
            first,
            array_task_index=1,
            shard_index=1,
            shard_id="shard-00001",
            record_range={"start_index": 4, "end_index_exclusive": 8},
            resume_workspace={"path": first["resume_workspace"]["path"].replace("shard-00000", "shard-00001")},
        )
    )
    client_worker_case.plan_path.write_text(json.dumps(payload))
    plugins = (
        ()
        if kind is None
        else (
            ClientPluginEntryPoint(
                entry_point="example",
                value="example:plugin",
                distribution="example",
                distribution_version="1.0",
                plugin_name="example-plugin",
                plugin_type=kind,
            ),
        )
    )
    with pytest.raises(ClientWorkerError, match="example-plugin.*client.dependencies") as error:
        ClientWorker(data_designer_factory=FakeDataDesigner).preflight(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=plugins,
        )
    assert error.value.code is ClientErrorCode.PLUGIN_LOAD_FAILED


def test_single_task_preflight_ignores_unused_plugin_opt_in(client_worker_case: ClientWorkerCase) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["array_tasks"]["shardable_plugin_column_types"] = ["missing-plugin"]
    client_worker_case.plan_path.write_text(json.dumps(payload))
    ClientWorker(data_designer_factory=FakeDataDesigner).preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )


def test_preflight_rejects_builder_with_missing_plugin(client_worker_case: ClientWorkerCase) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    builder = payload["builder"]["inline"]
    builder["data_designer"]["columns"] = [{"name": "custom", "column_type": "missing-plugin"}]
    payload["builder"]["content_sha256"] = compute_serialized_json_sha256(builder)
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())

    with pytest.raises(ClientWorkerError) as error:
        ClientWorker(data_designer_factory=FakeDataDesigner).preflight(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
        )

    assert error.value.code is ClientErrorCode.CONFIG_INVALID


@pytest.mark.parametrize("ephemeral", ("32768 60999", "9000 65000"))
def test_preflight_rejects_plugin_secondary_model_alias(
    client_worker_case: ClientWorkerCase,
    fake_plugin_overlay: Path,
    port_sysctls: Path,
    ephemeral: str,
) -> None:
    (port_sysctls / "ip_local_port_range").write_text(ephemeral)
    payload = client_worker_case.plan.model_dump(mode="json")
    builder = payload["builder"]["inline"]
    builder["data_designer"]["columns"] = [
        {
            "name": "custom",
            "column_type": "fake-slurm-column",
            "model_alias": "generator",
            "judge_model_alias": "missing",
        }
    ]
    payload["builder"]["content_sha256"] = compute_serialized_json_sha256(builder)
    lock_payload = client_worker_case.lock.model_dump(mode="json")
    wheel_path = (
        client_worker_case.plan_path.parent / "dependencies" / "fake_data_designer_plugin-1.0.0-py3-none-any.whl"
    )
    lock_payload["authored_requirements"] = ["fake-data-designer-plugin==1.0.0"]
    lock_payload["overlay_packages"] = [
        {
            "name": "fake-data-designer-plugin",
            "version": "1.0.0",
            "artifact": {"path": wheel_path.as_posix(), "sha256": "a" * 64},
        }
    ]
    lock = ResolvedDependencyLock.model_validate_json(json.dumps(lock_payload))
    Path(client_worker_case.plan.client.dependency_lock.path).write_text(lock.serialize_json())
    payload["client"]["dependency_lock"]["sha256"] = lock.compute_sha256()
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())
    script = """
import json
import sys
from pathlib import Path

import data_designer.slurm.client.worker as worker
from data_designer.slurm.client.environment import PreparedClientEnvironment
from data_designer.slurm.client.records import ClientErrorCode, ClientInstallerOutcome
from data_designer.slurm.contracts import ArtifactReference, InstalledDistribution
from data_designer.slurm.runtime import network

network._SYSCTL_ROOT = Path(sys.argv[5])
plan_path = Path(sys.argv[1])
attempt_dir = Path(sys.argv[2])
plan = json.loads(plan_path.read_text())
lock = json.loads(Path(plan["client"]["dependency_lock"]["path"]).read_text())
installed = tuple(
    sorted(
        (
            *(InstalledDistribution(**item) for item in lock["base_distributions"]),
            *(InstalledDistribution(name=item["name"], version=item["version"]) for item in lock["overlay_packages"]),
        ),
        key=lambda item: item.name,
    )
)
prepared = PreparedClientEnvironment(
    run_id=plan["run_id"],
    shard_id=plan["shards"][0]["shard_id"],
    attempt_id="attempt-0001",
    attempt_dir=attempt_dir,
    scratch_root=Path(sys.argv[4]),
    overlay_path=Path(sys.argv[3]),
    dependency_lock=ArtifactReference(**plan["client"]["dependency_lock"]),
    client_runtime_sha256=plan["client"]["runtime"]["runtime_sha256"],
    python_abi=lock["python_abi"],
    installer_outcome=ClientInstallerOutcome.REUSED,
    installed_distributions=installed,
)
worker.activate_environment(prepared)

from data_designer.slurm.client.plugins import discover_plugins

plugins = discover_plugins(installed)
from data_designer.slurm.client.execution import ClientWorker
from data_designer.slurm.client.errors import ClientWorkerError

try:
    ClientWorker().preflight(
        plan_path,
        prepared=prepared,
        endpoints={"generator": sys.argv[6]},
        plugins=plugins,
    )
except ClientWorkerError as error:
    assert error.code is ClientErrorCode.CONFIG_INVALID
    assert error.redacted_message == "builder references unavailable model aliases"
else:
    raise AssertionError("preflight accepted a missing secondary model alias")
"""
    scratch_root = client_worker_case.attempt_dir.parent / "scratch"
    scratch_root.mkdir()
    port = resolve_allocation_plan(plan, {"SLURM_JOB_GPUS": "0"}).client.ports[0].port
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            client_worker_case.plan_path.as_posix(),
            client_worker_case.attempt_dir.as_posix(),
            fake_plugin_overlay.as_posix(),
            scratch_root.as_posix(),
            port_sysctls.as_posix(),
            f"http://127.0.0.1:{port}/v1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_preflight_rejects_profiler_model_alias(client_worker_case: ClientWorkerCase) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    builder = payload["builder"]["inline"]
    builder["data_designer"]["profilers"] = [{"model_alias": "missing"}]
    payload["builder"]["content_sha256"] = compute_serialized_json_sha256(builder)
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())

    with pytest.raises(ClientWorkerError) as error:
        ClientWorker(data_designer_factory=FakeDataDesigner).preflight(
            client_worker_case.plan_path,
            prepared=client_worker_case.prepared,
            endpoints=client_worker_case.endpoints,
            plugins=(),
        )

    assert error.value.code is ClientErrorCode.CONFIG_INVALID


def test_preflight_keeps_mcp_secret_out_of_records(
    client_worker_case: ClientWorkerCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = client_worker_case.plan.model_dump(mode="json")
    payload["invocation"]["authored"]["mcp_providers"] = [
        {
            "provider_type": "sse",
            "name": "private-mcp",
            "endpoint": "https://mcp.example.test/events",
            "api_key": {"type": "secret", "environment": "WORKER_SECRET"},
        }
    ]
    plan = ResolvedSlurmRunPlan.model_validate_json(json.dumps(payload))
    client_worker_case.plan_path.write_text(plan.serialize_json())
    monkeypatch.setenv("WORKER_SECRET", "private-value")
    designers: list[FakeDataDesigner] = []

    def factory(**kwargs: object) -> FakeDataDesigner:
        designer = FakeDataDesigner(**kwargs)
        designers.append(designer)
        return designer

    ClientWorker(data_designer_factory=factory).preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )

    assert designers[0].initialization["mcp_providers"][0].api_key == "private-value"
    assert "private-value" not in (client_worker_case.attempt_dir / "client-environment.json").read_text()


@pytest.mark.parametrize("elapsed_seconds", [-5, 0, 300], ids=["clock-rollback", "same-time", "forward"])
@pytest.mark.parametrize("record_delta", [0, -1], ids=["complete", "partial"])
def test_client_records_start_before_setup_and_generation(
    client_worker_case: ClientWorkerCase, elapsed_seconds: int, record_delta: int
) -> None:
    started_at = datetime(2026, 11, 20, tzinfo=UTC)
    clock = Mock(return_value=started_at)
    actual_records = client_worker_case.plan.shards[0].requested_records + record_delta
    worker = ClientWorker(data_designer_factory=partial(FakeDataDesigner, actual_records=actual_records), clock=clock)
    worker.preflight(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )
    # Later progress/finalization timestamps must not replace the initial start.
    clock.side_effect = [started_at] + [started_at + timedelta(seconds=elapsed_seconds)] * 20
    result = worker.run(
        client_worker_case.plan_path,
        prepared=client_worker_case.prepared,
        endpoints=client_worker_case.endpoints,
        plugins=(),
    )
    persisted = ClientResult.model_validate_json((client_worker_case.attempt_dir / "client-result.json").read_text())

    expected_start = started_at if elapsed_seconds >= 0 else None
    assert result.started_at == persisted.started_at == expected_start
    assert result.completed_at == started_at + timedelta(seconds=elapsed_seconds)
    assert result.outcome is (ClientOutcome.COMPLETE if record_delta == 0 else ClientOutcome.PARTIAL)
    assert result.actual_records == actual_records
    candidate = CandidateOutputManifest.model_validate_json(
        (client_worker_case.attempt_dir / "output-manifest.json").read_text()
    )
    assert candidate.actual_records == actual_records
    assert (
        sum(pq.read_metadata(Path(candidate.dataset_path) / file.relative_path).num_rows for file in candidate.files)
        == actual_records
    )
    if expected_start is None:
        assert "started_at" not in json.loads((client_worker_case.attempt_dir / "client-result.json").read_text())
