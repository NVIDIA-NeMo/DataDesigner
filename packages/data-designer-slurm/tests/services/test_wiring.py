# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import JsonValue

import data_designer.slurm.services.retry_collection as retry_collection_module
import data_designer.slurm.services.wiring as wiring_module
from data_designer.config import default_model_settings
from data_designer.config.config_builder import DataDesignerConfigBuilder
from data_designer.config.models import ModelProvider
from data_designer.slurm.benchmark.compiler import BenchmarkCompiler
from data_designer.slurm.client.dependencies import ResolvedClientDependencies
from data_designer.slurm.client.runtime import ClientRuntimeInspectionError, ClientRuntimeInspector
from data_designer.slurm.config import (
    BenchmarkBaseRun,
    BuilderInput,
    DataDesignerSlurmBenchmarkConfig,
    DataDesignerSlurmConfig,
    DataDesignerSlurmConfigBuilder,
    SecretRef,
    SlurmProfile,
    SlurmProfileCatalog,
    load_builder_payload,
    select_profile,
)
from data_designer.slurm.contracts import ArtifactReference, canonical_json, compute_serialized_json_sha256
from data_designer.slurm.images.records import RegisteredImage
from data_designer.slurm.images.registry import ImageRegistryStore
from data_designer.slurm.launcher.errors import SlurmLauncherError, SlurmSubmissionError
from data_designer.slurm.launcher.models import (
    SlurmAccountingEntry,
    SlurmJobSubmissionReceipt,
    SlurmProcessExitCode,
    SlurmQueueEntry,
    SlurmSubmissionMatch,
)
from data_designer.slurm.launcher.scheduler_path import SchedulerPathError
from data_designer.slurm.planning import ResolvedSlurmRunPlan
from data_designer.slurm.runtime.models import AllocationContext
from data_designer.slurm.services import (
    SlurmRunService,
    SlurmServiceError,
    SlurmServiceErrorCode,
    SlurmServiceOperation,
    create_slurm_benchmark_service,
    create_slurm_image_service,
    create_slurm_run_service,
)
from data_designer.slurm.state import (
    AttemptLifecycleState,
    AttemptManifest,
    AttemptTerminalClassification,
    CollectionState,
    RunManifest,
    SchedulerIdentity,
    SchedulerState,
    ShardManifest,
    SlurmStateWriter,
    StateConflictError,
    StateNotFoundError,
)


@pytest.fixture(autouse=True)
def _use_persisted_client_runtime(
    monkeypatch: pytest.MonkeyPatch,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    monkeypatch.setattr(ClientRuntimeInspector, "inspect", lambda self: single_node_plan.client.runtime)
    monkeypatch.setattr(wiring_module, "resolve_scheduler_bin_path", lambda configured: configured or "/opt/slurm/bin")


@pytest.fixture
def hosted_settings(
    tmp_path: Path, hosted_model_providers: tuple[ModelProvider, ...], monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    path = tmp_path / "dd-home" / "model_providers.yaml"
    path.parent.mkdir()
    path.write_text(
        json.dumps({"providers": [provider.model_dump(mode="json") for provider in hosted_model_providers]})
    )
    monkeypatch.setattr(default_model_settings, "MODEL_PROVIDERS_FILE_PATH", path)
    monkeypatch.setenv("MODEL_API_KEY", "fake-provider-secret")
    yield path


@pytest.fixture(
    params=(
        "llm-text",
        "llm-code",
        "llm-judge",
        "expression",
        "structured-properties",
        "structured-items",
        "structured-required",
        "structured-enum",
        "structured-json-storage",
        "sampler-uuid",
        "sampler-explicit",
        "sampler-category",
        "sampler-conditional",
        "validation-code",
        "validation-explicit",
        "shipped-example",
    )
)
def preflight_builder_payload(request: pytest.FixtureRequest) -> dict[str, JsonValue]:
    if request.param == "shipped-example":
        return load_builder_payload(Path(__file__).parents[2] / "examples" / "builder.yaml")
    text = {"name": "text", "column_type": "llm-text", "model_alias": "generator", "prompt": "Return a value."}
    code = dict(text, name="code", column_type="llm-code", code_lang="python")
    cases = {
        "llm-text": [text],
        "llm-code": [code],
        "llm-judge": [
            dict(
                text,
                column_type="llm-judge",
                scores=[
                    {
                        "name": "quality",
                        "description": "Rate quality.",
                        "options": {"0": "bad", "1": "good"},
                    }
                ],
            )
        ],
        "expression": [text, {"name": "number", "column_type": "expression", "expr": "1 + 1", "dtype": "int"}],
        "structured-properties": [
            dict(
                text,
                column_type="llm-structured",
                output_format={
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                },
            )
        ],
        "structured-items": [
            dict(
                text,
                column_type="llm-structured",
                output_format={
                    "type": "object",
                    "properties": {"values": {"type": "array", "items": {"type": "integer"}}},
                },
            )
        ],
        "structured-required": [
            dict(
                text,
                column_type="llm-structured",
                output_format={
                    "type": "object",
                    "required": ["answer"],
                },
            )
        ],
        "structured-enum": [
            dict(
                text,
                column_type="llm-structured",
                output_format={
                    "type": "string",
                    "enum": ["a", "b"],
                },
            )
        ],
        "structured-json-storage": [
            dict(
                text,
                column_type="llm-structured",
                output_format={
                    "type": "object",
                    "x-data-designer-storage": "json",
                },
            )
        ],
        "sampler-uuid": [text, {"name": "id", "column_type": "sampler", "sampler_type": "uuid", "params": {}}],
        "sampler-explicit": [
            text,
            {
                "name": "id",
                "column_type": "sampler",
                "sampler_type": "uuid",
                "params": {"sampler_type": "uuid"},
            },
        ],
        "sampler-category": [
            text,
            {
                "name": "category",
                "column_type": "sampler",
                "sampler_type": "category",
                "params": {"values": ["a", "b"]},
            },
        ],
        "sampler-conditional": [
            text,
            {
                "name": "category",
                "column_type": "sampler",
                "sampler_type": "category",
                "params": {"sampler_type": "category", "values": ["a", "b"]},
                "conditional_params": {"true": {"values": ["c"]}},
            },
        ],
        "validation-code": [
            code,
            {
                "name": "checked",
                "column_type": "validation",
                "target_columns": ["code"],
                "validator_type": "code",
                "validator_params": {"code_lang": "python"},
            },
        ],
        "validation-explicit": [
            code,
            {
                "name": "checked",
                "column_type": "validation",
                "target_columns": ["code"],
                "validator_type": "code",
                "validator_params": {"validator_type": "code", "code_lang": "python"},
            },
        ],
    }
    return {
        "data_designer": {
            "model_configs": [{"alias": "generator", "model": "example/generator", "provider": "openai"}],
            "columns": cases[request.param],
        }
    }


class _Launcher:
    def __init__(
        self,
        gpu_counts: tuple[int, ...] = (),
        *,
        submission_job_ids: tuple[int, ...] | None = None,
        cancel_error: Exception | None = None,
        job_id: int = 42,
        release_error: Exception | None = None,
        submission_error: Exception | None = None,
    ) -> None:
        self.submissions: list[str] = []
        self.cancellations: list[int] = []
        self.releases: list[int] = []
        self.held_submissions: list[bool] = []
        self.exported_environments: list[dict[str, str]] = []
        self.queue_entries: tuple[SlurmQueueEntry, ...] = ()
        self.accounting_entries: tuple[SlurmAccountingEntry, ...] = ()
        self.submission_matches: tuple[SlurmSubmissionMatch, ...] = ()
        self.submission_job_ids = (job_id,) if submission_job_ids is None else submission_job_ids
        self.gpu_counts = gpu_counts
        self.cancel_error = cancel_error
        self.release_error = release_error
        self.submission_error = submission_error

    def submit_script(
        self,
        script: str,
        *,
        hold: bool = False,
        export_environment: Mapping[str, str] | None = None,
    ) -> SlurmJobSubmissionReceipt:
        self.submissions.append(script)
        self.held_submissions.append(hold)
        self.exported_environments.append(dict(export_environment or {}))
        if self.submission_error is not None:
            raise self.submission_error
        index = min(len(self.submissions) - 1, len(self.submission_job_ids) - 1)
        return SlurmJobSubmissionReceipt(job_id=self.submission_job_ids[index])

    def cancel(self, job_id: int) -> None:
        self.cancellations.append(job_id)
        if self.cancel_error is not None:
            raise self.cancel_error

    def release(self, job_id: int) -> None:
        self.releases.append(job_id)
        if self.release_error is not None:
            raise self.release_error

    def query_gpu_counts(self, *, partition: str | None = None) -> tuple[int, ...]:
        assert partition is not None
        return self.gpu_counts

    def query_queue(self, selectors: object) -> tuple[SlurmQueueEntry, ...]:
        del selectors
        return self.queue_entries

    def query_accounting(self, selectors: object) -> tuple[SlurmAccountingEntry, ...]:
        del selectors
        return self.accounting_entries

    def query_submissions_by_name(
        self,
        job_name: str,
        *,
        submitted_after: datetime,
    ) -> tuple[SlurmSubmissionMatch, ...]:
        del job_name, submitted_after
        return self.submission_matches


class _Publisher:
    def __init__(
        self,
        *,
        initialization_error: BaseException | None = None,
        submission_error: BaseException | None = None,
    ) -> None:
        self.initializations: list[tuple[str, bool]] = []
        self.plans: list[ResolvedSlurmRunPlan] = []
        self.submissions: list[tuple[str, int, datetime]] = []
        self.submission_failures: list[tuple[str, int, datetime]] = []
        self.initialization_error = initialization_error
        self.submission_error = submission_error

    def initialize(
        self,
        authored: DataDesignerSlurmConfig,
        plan: ResolvedSlurmRunPlan,
        dependencies: ResolvedClientDependencies,
        builder_payload: dict[str, object] | None,
        *,
        force: bool,
    ) -> None:
        if self.initialization_error is not None:
            raise self.initialization_error
        assert plan.authored_config.sha256 == authored.compute_sha256()
        assert builder_payload is None
        assert all(path.is_file() for path in dependencies.wheel_sources)
        self.plans.append(plan)
        self.initializations.append((plan.run_id, force))

    def record_submission(self, plan: ResolvedSlurmRunPlan, job_id: int, *, submitted_at: datetime) -> None:
        if self.submission_error is not None:
            raise self.submission_error
        self.submissions.append((plan.run_id, job_id, submitted_at))

    def record_submission_failure(
        self,
        plan: ResolvedSlurmRunPlan,
        job_id: int,
        *,
        failed_at: datetime,
    ) -> None:
        self.submission_failures.append((plan.run_id, job_id, failed_at))


def _profile(tmp_path: Path, profile_catalog: SlurmProfileCatalog) -> SlurmProfile:
    return profile_catalog.clusters["primary"].model_copy(update={"workspace_root": tmp_path.as_posix()})


def _register_images(
    tmp_path: Path,
    authored: DataDesignerSlurmConfig,
    plan: ResolvedSlurmRunPlan,
) -> None:
    store = ImageRegistryStore(tmp_path)
    pairs = tuple(
        (deployment.server.image, resolved.image)
        for deployment, resolved in zip(authored.deployments, plan.deployments, strict=True)
    )
    for index, (reference, resolved) in enumerate(pairs):
        path = tmp_path / f"image-{index}.sqsh"
        path.write_bytes(f"image-{index}".encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        inspection = resolved.inspection.model_copy(update={"sqsh_sha256": digest})
        assert reference.name is not None
        image = RegisteredImage(
            schema_version=1,
            name=reference.name,
            path=path.as_posix(),
            sqsh_sha256=digest,
            inspection=inspection,
        )
        store.register(image, verify_before_publish=lambda _: None)


def test_production_wiring_dry_run_resolves_and_renders_without_submission(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    result = service.execute(authored_run_single, source_root=tmp_path, dry_run=True)

    assert result.run_id == "run-wired"
    assert result.state == "dry_run"
    assert result.batch_script is not None
    assert "#SBATCH --array=0" in result.batch_script
    assert 'export PATH="/opt/slurm/bin:/usr/local/sbin:' in result.batch_script
    plan = service.plan(authored_run_single, source_root=tmp_path)
    assert plan.scheduler_bin_path == "/opt/slurm/bin"
    assert plan.selected_profile.profile.scheduler.bin_path is None
    assert launcher.submissions == []


@pytest.mark.parametrize("external_run", ("hosted-only",), indirect=True)
@pytest.mark.parametrize("qos", ["cpu-short", None], ids=["override", "clear"])
def test_hosted_only_cpu_run_and_retry_use_submission_qos(
    hosted_settings: Path,
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    external_run: DataDesignerSlurmConfig,
    qos: str | None,
) -> None:
    profile = _profile(tmp_path, profile_catalog)
    scheduler = profile.scheduler.model_copy(update={"qos": "gpu-normal"})
    profile = profile.model_copy(update={"gpus_per_node": "auto", "scheduler": scheduler})
    submission = external_run.submission.model_copy(update={"partition": "cpu", "qos": qos})
    external_run = external_run.model_copy(update={"submission": submission})
    launcher = _Launcher(submission_job_ids=(42, 43))
    service = create_slurm_run_service(
        profile=profile,
        launcher=launcher,
        run_id_factory=lambda: "run-hosted",
        package_version="0.9.2",
    )
    plan = service.plan(external_run, source_root=tmp_path)
    assert plan.resolved_gpus_per_node == 0
    assert plan.deployments == ()
    result = service.execute(external_run, source_root=tmp_path, dry_run=True)
    assert launcher.submissions == []

    service.execute(external_run, source_root=tmp_path)
    launcher.accounting_entries = (
        SlurmAccountingEntry(
            job_identity=SchedulerIdentity(array_job_id=42, array_task_id=0),
            state=SchedulerState.FAILED,
            process_exit_code=SlurmProcessExitCode(exit_status=1, termination_signal=0),
        ),
    )
    preview = service.retry("run-hosted", resume="if_possible", dry_run=True)
    service.retry("run-hosted", resume="if_possible")

    assert len(launcher.submissions) == 2
    for script in (result.batch_script, preview.batch_script, *launcher.submissions):
        assert script is not None
        assert "#SBATCH --gres=none" in script
        assert "#SBATCH --partition=cpu\n" in script
        qos_directives = [line for line in script.splitlines() if line.startswith("#SBATCH --qos")]
        assert qos_directives == ([] if qos is None else [f"#SBATCH --qos={qos}"])


def test_missing_srun_fails_before_submission(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_scheduler(_configured: str | None) -> str:
        raise SchedulerPathError("srun was not found on the submit host PATH")

    monkeypatch.setattr(wiring_module, "resolve_scheduler_bin_path", missing_scheduler)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-missing-srun",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.execute(authored_run_single, source_root=tmp_path, dry_run=False)

    assert caught.value.code is SlurmServiceErrorCode.UNAVAILABLE
    assert "srun was not found" in str(caught.value)
    assert launcher.submissions == []


def test_dry_run_reports_missing_native_runtime_dependency(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_inspection(_inspector: ClientRuntimeInspector) -> None:
        raise ClientRuntimeInspectionError("client Python requires aiohttp>=3.14.3,<4 for the inference proxy")

    monkeypatch.setattr(ClientRuntimeInspector, "inspect", fail_inspection)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-missing-runtime-dependency",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.execute(authored_run_single, source_root=tmp_path, dry_run=True)

    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST
    assert str(caught.value) == "client Python requires aiohttp>=3.14.3,<4 for the inference proxy"


@pytest.mark.parametrize("preflight_builder_payload", ["shipped-example", "structured-properties"], indirect=True)
def test_production_benchmark_wiring_submits_each_case_as_an_ordinary_run(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    benchmark_config: DataDesignerSlurmBenchmarkConfig,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    preflight_builder_payload: dict[str, JsonValue],
) -> None:
    authored_run_single = authored_run_single.model_copy(
        update={"builder": BuilderInput(inline=preflight_builder_payload)}
    )
    config = benchmark_config.model_copy(
        update={
            "base_run": BenchmarkBaseRun(inline=authored_run_single),
            "concurrency_values": [32],
            "deployment_cases": [benchmark_config.deployment_cases[0]],
        }
    )
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    publisher = _Publisher()
    service = create_slurm_benchmark_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        artifact_publisher=publisher,
        package_version="0.9.2",
    )

    manifest = service.run(config, source_root=tmp_path, force=True)

    assert len(manifest.children) == 1
    assert publisher.initializations == [(manifest.children[0].child_run_id, False)]
    assert len(launcher.submissions) == 1
    assert (tmp_path / "benchmarks" / manifest.benchmark_id / "benchmark.json").is_file()


def test_production_benchmark_children_preserve_catalog_profile_provenance(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    benchmark_config: DataDesignerSlurmBenchmarkConfig,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    config = benchmark_config.model_copy(
        update={
            "base_run": BenchmarkBaseRun(inline=authored_run_single),
            "concurrency_values": [32],
            "deployment_cases": [benchmark_config.deployment_cases[0]],
        }
    )
    catalog = profile_catalog.model_copy(
        update={
            "clusters": {
                name: profile.model_copy(update={"workspace_root": tmp_path.as_posix()})
                for name, profile in profile_catalog.clusters.items()
            }
        }
    )
    _register_images(tmp_path, authored_run_single, single_node_plan)
    publisher = _Publisher()
    service = create_slurm_benchmark_service(
        catalog=catalog,
        cluster="primary",
        launcher=_Launcher(),  # type: ignore[arg-type]
        artifact_publisher=publisher,
        package_version="0.9.2",
    )

    service.run(config, source_root=tmp_path)

    assert publisher.plans[0].selected_profile == select_profile(catalog, cluster="primary")


@pytest.mark.parametrize("drop_run_manifest", [False, True])
def test_production_benchmark_force_resumes_initialized_child_without_submission(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    benchmark_config: DataDesignerSlurmBenchmarkConfig,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    drop_run_manifest: bool,
) -> None:
    config = benchmark_config.model_copy(
        update={
            "base_run": BenchmarkBaseRun(inline=authored_run_single),
            "concurrency_values": [32],
            "deployment_cases": [benchmark_config.deployment_cases[0]],
        }
    )
    child_run_id = BenchmarkCompiler.compile(config, authored_run_single).cases[0].child_run_id
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher(submission_error=SlurmLauncherError("unavailable"))
    service = create_slurm_benchmark_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError, match="1 of 1") as unavailable:
        service.run(config, source_root=tmp_path)
    assert unavailable.value.code is SlurmServiceErrorCode.UNAVAILABLE
    run_root = tmp_path / "runs" / child_run_id
    if drop_run_manifest:
        (run_root / "run.json").unlink()
    launcher.submission_error = None

    manifest = service.run(config, source_root=tmp_path, force=True)

    writer = SlurmStateWriter(tmp_path, manifest.children[0].child_run_id)
    shard = writer.load_shards()[0]
    assert len(launcher.submissions) == 2
    assert writer.load_attempts(shard.shard_id)[0].scheduler is not None


def test_public_plan_resolves_builder_relative_to_explicit_source_root(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    payload = authored_run_single.builder.inline
    assert payload is not None
    (tmp_path / "builder.json").write_bytes(canonical_json(payload))
    authored = authored_run_single.model_copy(update={"builder": BuilderInput(source="builder.json")})
    _register_images(tmp_path, authored, single_node_plan)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    plan = service.plan(authored, source_root=tmp_path)

    assert plan.builder.authored_source == "builder.json"
    assert plan.builder.source is not None
    assert plan.builder.source.path == (tmp_path / "runs/run-wired/builder-config.json").as_posix()


def test_execute_reports_missing_builder_source(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    authored = authored_run_single.model_copy(update={"builder": BuilderInput(source="builder-20b.yaml")})
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.execute(authored, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST
    assert caught.value.operation is SlurmServiceOperation.EXECUTE_RUN
    assert str(caught.value) == (
        f"run configuration cannot be prepared: builder source file not found: {tmp_path / 'builder-20b.yaml'}"
    )
    assert not launcher.submissions


@pytest.mark.parametrize("sourced", [False, True], ids=["inline", "file"])
def test_public_preflight_accepts_valid_builders(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    preflight_builder_payload: dict[str, JsonValue],
    sourced: bool,
) -> None:
    DataDesignerConfigBuilder.from_config(preflight_builder_payload)
    path = tmp_path / "builder.json"
    if sourced:
        path.write_bytes(canonical_json(preflight_builder_payload))
    builder = BuilderInput(source=path.name) if sourced else BuilderInput(inline=preflight_builder_payload)
    authored = authored_run_single.model_copy(update={"builder": builder})
    before = authored.serialize_json()
    digest = compute_serialized_json_sha256(preflight_builder_payload)
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    plan = service.plan(authored, source_root=tmp_path)
    result = service.execute(authored, source_root=tmp_path, dry_run=True)

    assert plan.builder.content_sha256 == digest
    assert plan.authored_config.sha256 == authored.compute_sha256()
    assert result.state == "dry_run"
    assert result.batch_script == service.render_attempt(plan)
    assert authored.serialize_json() == before
    assert launcher.submissions == []


def test_public_plan_accepts_structured_python_config_builder(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    payload = authored_run_single.builder.model_dump(mode="json")["inline"]
    payload["data_designer"]["columns"] = [
        {
            "name": "answer",
            "column_type": "llm-structured",
            "model_alias": "generator",
            "prompt": "Return an answer.",
            "output_format": {"type": "object", "properties": {"answer": {"type": "string"}}},
        }
    ]
    builder = DataDesignerSlurmConfigBuilder.from_config_builder(DataDesignerConfigBuilder.from_config(payload))
    config = builder.with_invocation(num_records=1, dataset_name="structured").build()
    authored = authored_run_single.model_copy(update={"builder": config.builder})
    _register_images(tmp_path, authored, single_node_plan)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        package_version="0.9.2",
    )

    service.plan(authored, source_root=tmp_path)


@pytest.mark.parametrize(
    "invalid_columns,sampler_type", [(1, "not-a-sampler"), (100, "not-a-sampler"), (1, "category")]
)
def test_execute_rejects_invalid_builtin_builder_before_submission(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    invalid_columns: int,
    sampler_type: str,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["columns"] = [
        {"name": f"invalid-{index}", "column_type": "sampler", "sampler_type": sampler_type}
        | ({"params": {}} if sampler_type == "category" else {})
        for index in range(invalid_columns)
    ]
    authored = DataDesignerSlurmConfig.model_validate(payload)
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError, match="builder configuration failed validation") as caught:
        service.execute(authored, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST
    assert len(str(caught.value)) <= 512
    assert not launcher.submissions


@pytest.mark.parametrize("overlay", [False, True])
@pytest.mark.parametrize("declared", [[], ["example-plugin", "unused"]])
def test_plan_reports_plugin_opt_in_errors(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    declared: list[str],
    overlay: bool,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    service = create_slurm_run_service(profile=_profile(tmp_path, profile_catalog), launcher=_Launcher())
    payload = authored_run_single.model_dump(mode="json")
    payload["array_tasks"] = {"count": 2, "shardable_plugin_column_types": declared}
    if overlay:
        payload["client"]["dependencies"]["requirements"] = ["example-plugin==1.0.0"]
    payload["builder"]["inline"]["data_designer"]["columns"] = [{"name": "example", "column_type": "example-plugin"}]
    with pytest.raises(SlurmServiceError, match="array_tasks.shardable_plugin_column_types"):
        service.plan(DataDesignerSlurmConfig.model_validate(payload), source_root=tmp_path)


def test_planning_defers_opted_in_plugin_to_shared_client_environment(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    service = create_slurm_run_service(profile=_profile(tmp_path, profile_catalog), launcher=_Launcher())
    payload = authored_run_single.model_dump(mode="json")
    payload["array_tasks"] = {"count": 2, "shardable_plugin_column_types": ["example-plugin"]}
    payload["builder"]["inline"]["data_designer"]["columns"] = [{"name": "example", "column_type": "example-plugin"}]
    plan = service.plan(DataDesignerSlurmConfig.model_validate(payload), source_root=tmp_path)

    assert len(plan.shards) == 2
    assert plan.array_tasks.shardable_plugin_column_types == ["example-plugin"]

    payload["array_tasks"]["count"] = 1
    # A leftover opt-in must not defer an unknown column for a single task.
    with pytest.raises(SlurmServiceError) as error:
        service.plan(DataDesignerSlurmConfig.model_validate(payload), source_root=tmp_path)
    assert error.value.code is SlurmServiceErrorCode.INVALID_REQUEST


def test_submit_validation_defers_overlay_plugin_components(
    authored_run_single: DataDesignerSlurmConfig,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["client"]["dependencies"]["requirements"] = ["example-plugin==1.0.0"]
    payload["builder"]["inline"]["data_designer"]["columns"] = [
        {"name": "plugin", "column_type": "example-plugin-column"}
    ]
    payload["builder"]["inline"]["data_designer"]["processors"] = [{"processor_type": "example-plugin-processor"}]
    authored = DataDesignerSlurmConfig.model_validate(payload)

    wiring_module._validate_builder_for_submission(  # noqa: SLF001
        authored,
        None,
        SlurmServiceOperation.EXECUTE_RUN,
    )


def test_submit_validation_rejects_invalid_model_with_overlay_plugin_column(
    authored_run_single: DataDesignerSlurmConfig,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["client"]["dependencies"]["requirements"] = ["example-plugin==1.0.0"]
    builder = payload["builder"]["inline"]["data_designer"]
    builder["columns"] = [{"name": "plugin", "column_type": "example-plugin-column"}]
    builder["model_configs"] = [{"alias": "generator", "model": 123}]
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmServiceError, match="builder configuration failed validation") as caught:
        wiring_module._validate_builder_for_submission(  # noqa: SLF001
            authored,
            None,
            SlurmServiceOperation.EXECUTE_RUN,
        )

    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST


def test_submit_validation_defers_overlay_plugin_seed_source(
    authored_run_single: DataDesignerSlurmConfig,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["client"]["dependencies"]["requirements"] = ["example-plugin==1.0.0"]
    payload["builder"]["inline"]["data_designer"]["seed_config"] = {
        "source": {"seed_type": "plugin-seed-source", "dataset": "demo"},
        "sampling_strategy": "ordered",
    }
    authored = DataDesignerSlurmConfig.model_validate(payload)

    wiring_module._validate_builder_for_submission(  # noqa: SLF001
        authored,
        None,
        SlurmServiceOperation.EXECUTE_RUN,
    )

    payload["builder"]["inline"]["data_designer"]["seed_config"]["sampling_strategy"] = "invalid"
    invalid = DataDesignerSlurmConfig.model_validate(payload)
    with pytest.raises(SlurmServiceError, match="builder configuration failed validation") as caught:
        wiring_module._validate_builder_for_submission(  # noqa: SLF001
            invalid,
            None,
            SlurmServiceOperation.EXECUTE_RUN,
        )
    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST


def test_submit_validation_defers_compute_only_local_seed_path(
    authored_run_single: DataDesignerSlurmConfig,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["seed_config"] = {
        "source": {"seed_type": "local", "path": "/compute-only/seed.parquet"},
        "sampling_strategy": "ordered",
    }
    authored = DataDesignerSlurmConfig.model_validate(payload)

    wiring_module._validate_builder_for_submission(  # noqa: SLF001
        authored,
        None,
        SlurmServiceOperation.EXECUTE_RUN,
    )

    payload["builder"]["inline"]["data_designer"]["seed_config"]["source"]["path"] = "/compute-only/seed.txt"
    invalid = DataDesignerSlurmConfig.model_validate(payload)
    with pytest.raises(SlurmServiceError, match="builder configuration failed validation") as caught:
        wiring_module._validate_builder_for_submission(  # noqa: SLF001
            invalid,
            None,
            SlurmServiceOperation.EXECUTE_RUN,
        )
    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST


def test_production_wiring_submits_after_publisher_initialization(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NEMO_DEPLOYMENT_TYPE", raising=False)
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    publisher = _Publisher()
    submitted_at = datetime(2026, 9, 8, tzinfo=UTC)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=publisher,  # type: ignore[arg-type]
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: submitted_at,
        package_version="0.9.2",
    )

    result = service.execute(authored_run_single, source_root=tmp_path)

    assert result.state == "submitted"
    assert result.job_id == 42
    assert publisher.initializations == [("run-wired", False)]
    assert publisher.submissions == [("run-wired", 42, submitted_at)]
    assert len(launcher.submissions) == 1
    assert launcher.held_submissions == [True]
    assert launcher.releases == [42]
    assert launcher.exported_environments == [{"SLURM_EXPORT_ENV": "ALL", "NEMO_DEPLOYMENT_TYPE": "slurm"}]
    assert (tmp_path / "managed-assets").is_dir()


def test_execute_releases_run_reference_lock_before_submission(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)

    class _CheckingLauncher(_Launcher):
        def submit_script(
            self,
            script: str,
            *,
            hold: bool = False,
            export_environment: Mapping[str, str] | None = None,
        ) -> SlurmJobSubmissionReceipt:
            def acquire_deletion_lock() -> None:
                with ImageRegistryStore(tmp_path).acquire_run_reference_lock(exclusive=True):
                    pass

            executor = ThreadPoolExecutor(max_workers=1)
            try:
                executor.submit(acquire_deletion_lock).result(timeout=2)
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
            return super().submit_script(script, hold=hold, export_environment=export_environment)

    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=_Publisher(),  # type: ignore[arg-type]
        launcher=_CheckingLauncher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    assert service.execute(authored_run_single, source_root=tmp_path).state == "submitted"


def test_production_wiring_exports_referenced_secrets_to_the_allocation(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    deployment = authored_run_single.deployments[0]
    server = deployment.server.model_copy(
        update={"environment": {"HF_TOKEN": SecretRef(type="secret", environment="SOURCE_TOKEN")}}
    )
    authored = authored_run_single.model_copy(
        update={"deployments": [deployment.model_copy(update={"server": server})]}
    )
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=_Publisher(),  # type: ignore[arg-type]
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
        source_environment={"SOURCE_TOKEN": "secret-value"},
    )

    service.execute(authored, source_root=tmp_path)

    assert launcher.exported_environments == [
        {"SLURM_EXPORT_ENV": "ALL", "NEMO_DEPLOYMENT_TYPE": "slurm", "SOURCE_TOKEN": "secret-value"}
    ]


def test_production_wiring_preserves_selected_deployment_type(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=_Publisher(),  # type: ignore[arg-type]
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
        source_environment={"NEMO_DEPLOYMENT_TYPE": "slurm-nvidia-internal"},
    )

    service.execute(authored_run_single, source_root=tmp_path)

    assert launcher.exported_environments == [
        {"SLURM_EXPORT_ENV": "ALL", "NEMO_DEPLOYMENT_TYPE": "slurm-nvidia-internal"}
    ]


def test_production_wiring_rejects_missing_secret_before_publishing(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    deployment = authored_run_single.deployments[0]
    server = deployment.server.model_copy(
        update={"environment": {"HF_TOKEN": SecretRef(type="secret", environment="MISSING_TOKEN")}}
    )
    authored = authored_run_single.model_copy(
        update={"deployments": [deployment.model_copy(update={"server": server})]}
    )
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher()
    publisher = _Publisher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=publisher,  # type: ignore[arg-type]
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
        source_environment={},
    )

    with pytest.raises(SlurmServiceError, match="MISSING_TOKEN") as caught:
        service.execute(authored, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST
    assert publisher.initializations == []
    assert launcher.submissions == []


def test_production_wiring_publishes_initial_state_before_releasing_submission(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    result = service.execute(authored_run_single, source_root=tmp_path)

    writer = SlurmStateWriter(tmp_path, result.run_id)
    attempts = writer.load_attempts("shard-00000")
    assert result.state == "submitted"
    assert writer.load_run().run_id == result.run_id
    dependency_bytes = (tmp_path / "runs/run-wired/dependency-lock.json").read_bytes()
    assert hashlib.sha256(dependency_bytes).hexdigest() == writer.load_resolved_plan().client.dependency_lock.sha256
    assert attempts[0].state is AttemptLifecycleState.SUBMITTED
    assert attempts[0].scheduler == SchedulerIdentity(array_job_id=42, array_task_id=0)
    assert launcher.held_submissions == [True]
    assert launcher.releases == [42]


def test_execute_reports_safe_submission_and_log_guidance(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    progress: list[str] = []
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
        progress=progress.append,
    )

    result = service.execute(authored_run_single, source_root=tmp_path)

    assert result.state == "submitted"
    assert progress[0] == "Rendered batch script; invoking sbatch --parsable --hold (script via stdin)."
    assert "data-designer slurm status run-wired" in progress[1]
    assert "tail -F" in progress[2]
    assert "slurm-attempt-0001-42_0.out" in progress[2]
    assert "slurm-attempt-0001-42_0.err" in progress[2]
    assert "watch shard 0 vLLM logs (including new executions)" in progress[3]
    assert "shards/shard-00000/attempts/attempt-0001/logs" in progress[3]
    assert "watch -n 2 -t" in progress[3]
    assert "deployment-*.out" in progress[3]
    assert "deployment-*.err" in progress[3]
    assert "-exec tail -n 10 {} +" in progress[3]


def test_execute_distinguishes_shard_index_from_shard_id_in_log_guidance(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    sharded_run = authored_run_single.model_copy(
        update={"array_tasks": authored_run_single.array_tasks.model_copy(update={"count": 2})}
    )
    _register_images(tmp_path, sharded_run, single_node_plan)
    progress: list[str] = []
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
        progress=progress.append,
    )

    result = service.execute(sharded_run, source_root=tmp_path)

    assert result.shard_count == 2
    assert "_1 and shard-00001" in progress[4]


def test_execute_status_guidance_preserves_explicit_profile_selection(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    catalog = profile_catalog.model_copy(
        update={"clusters": {**profile_catalog.clusters, "primary": _profile(tmp_path, profile_catalog)}}
    )
    profile_file = tmp_path / "profiles.json"
    profile_file.write_text(catalog.model_dump_json())
    progress: list[str] = []
    service = create_slurm_run_service(
        profile_file=profile_file,
        cluster="primary",
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
        progress=progress.append,
    )

    result = service.execute(authored_run_single, source_root=tmp_path)

    assert result.state == "submitted"
    assert progress[1] == (
        f"Submitted. Check status: data-designer slurm status run-wired --profile-file {profile_file} --cluster primary"
    )


@pytest.mark.parametrize(
    ("submission_error", "message"),
    [
        (
            SlurmSubmissionError(
                "sbatch failed with exit code 1: Invalid account or account/partition combination specified",
                may_have_succeeded=False,
            ),
            "Slurm submission failed: sbatch failed with exit code 1: "
            "Invalid account or account/partition combination specified",
        ),
        (
            SlurmSubmissionError("sbatch could not be executed: missing executable", may_have_succeeded=False),
            "Slurm submission failed: sbatch could not be executed: missing executable",
        ),
        (
            SlurmSubmissionError("sbatch response was lost", may_have_succeeded=True),
            "Slurm submission outcome is uncertain",
        ),
    ],
)
def test_execute_reports_bounded_redacted_submission_diagnostic(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    submission_error: SlurmSubmissionError,
    message: str,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(submission_error=submission_error),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError, match=message) as caught:
        service.execute(authored_run_single, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.UNAVAILABLE
    assert SlurmStateWriter(tmp_path, "run-wired").load_attempts("shard-00000") == ()


def test_execute_redacts_submission_diagnostic(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    error = SlurmSubmissionError(
        "sbatch rejected account with token=secretvalue\n" + "extra detail " * 100,
        may_have_succeeded=False,
    )
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(submission_error=error),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.execute(authored_run_single, source_root=tmp_path)

    message = str(caught.value)
    assert message.startswith("Slurm submission failed: sbatch rejected account with token=<redacted>")
    assert "secretvalue" not in message
    assert "\n" not in message
    assert len(message) <= 512


def test_status_reconciles_cancelled_scheduler_attempt(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: datetime(2026, 9, 8, tzinfo=UTC),
        package_version="0.9.2",
    )
    result = service.execute(authored_run_single, source_root=tmp_path)
    service.cancel(result.run_id)
    scheduler = SchedulerIdentity(array_job_id=42, array_task_id=0)
    launcher.accounting_entries = (
        SlurmAccountingEntry(
            job_identity=scheduler,
            state=SchedulerState.CANCELLED,
            process_exit_code=SlurmProcessExitCode(exit_status=0, termination_signal=15),
        ),
    )

    status = service.status(result.run_id)

    attempt = status.shards[0].attempts[0].attempt
    assert attempt.state is AttemptLifecycleState.FAILED
    assert attempt.terminal_classification is AttemptTerminalClassification.CANCELLED


def test_status_expires_unrequeued_preemption_and_cancel_skips_terminal_job(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    current_time = [datetime(2026, 9, 8, tzinfo=UTC)]
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: current_time[0],
        package_version="0.9.2",
    )
    result = service.execute(authored_run_single, source_root=tmp_path)
    scheduler = SchedulerIdentity(array_job_id=42, array_task_id=0)
    launcher.accounting_entries = (
        SlurmAccountingEntry(
            job_identity=scheduler,
            state=SchedulerState.PREEMPTED,
            process_exit_code=SlurmProcessExitCode(exit_status=0, termination_signal=0),
        ),
    )

    pending = service.status(result.run_id)
    current_time[0] += timedelta(minutes=5, seconds=1)
    failed = service.status(result.run_id)
    cancellation = service.cancel(result.run_id)

    assert pending.shards[0].attempts[0].attempt.state is AttemptLifecycleState.PENDING
    assert failed.shards[0].attempts[0].attempt.state is AttemptLifecycleState.FAILED
    assert cancellation.job_ids == ()
    assert launcher.cancellations == []


def test_status_does_not_expire_requeue_window_from_another_attempt_clock(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    authored = authored_run_single.model_copy(
        update={
            "array_tasks": authored_run_single.array_tasks.model_copy(update={"count": 2}),
            "invocation": authored_run_single.invocation.model_copy(update={"resume": "if_possible"}),
        }
    )
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher()
    current_time = [datetime(2026, 9, 8, tzinfo=UTC)]
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: current_time[0],
        package_version="0.9.2",
    )
    result = service.execute(authored, source_root=tmp_path)
    preempted = SchedulerIdentity(array_job_id=42, array_task_id=0)
    running = SchedulerIdentity(array_job_id=42, array_task_id=1)
    launcher.queue_entries = (SlurmQueueEntry(job_identity=running, state=SchedulerState.RUNNING),)
    launcher.accounting_entries = (
        SlurmAccountingEntry(
            job_identity=preempted,
            state=SchedulerState.PREEMPTED,
            process_exit_code=SlurmProcessExitCode(exit_status=0, termination_signal=0),
        ),
    )
    service.status(result.run_id)
    writer = SlurmStateWriter(tmp_path, result.run_id)
    other_attempt = writer.load_attempt("shard-00001", "attempt-0001")
    writer.update_attempt(other_attempt.model_copy(update={"updated_at": current_time[0] + timedelta(minutes=10)}))

    current_time[0] += timedelta(minutes=1)
    still_requeueing = service.status(result.run_id)
    current_time[0] += timedelta(minutes=1)
    launcher.queue_entries = (
        SlurmQueueEntry(job_identity=preempted, state=SchedulerState.PENDING),
        SlurmQueueEntry(job_identity=running, state=SchedulerState.RUNNING),
    )
    requeued = service.status(result.run_id)

    assert still_requeueing.shards[0].attempts[0].attempt.state is AttemptLifecycleState.PENDING
    assert requeued.shards[0].attempts[0].attempt.state is AttemptLifecycleState.PENDING


@pytest.mark.parametrize(
    ("source_environment", "expected_deployment_type"),
    (
        pytest.param({"NEMO_DEPLOYMENT_TYPE": "slurm-nvidia-internal"}, "slurm-nvidia-internal", id="selected"),
        pytest.param({}, "slurm", id="unset"),
    ),
)
def test_production_retry_dry_run_and_submission_are_sparse_and_idempotent(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    monkeypatch: pytest.MonkeyPatch,
    source_environment: Mapping[str, str],
    expected_deployment_type: str,
) -> None:
    monkeypatch.setenv("NEMO_DEPLOYMENT_TYPE", "api")
    authored = authored_run_single.model_copy(
        update={
            "array_tasks": authored_run_single.array_tasks.model_copy(update={"count": 2}),
            "invocation": authored_run_single.invocation.model_copy(update={"resume": "if_possible"}),
            "submission": authored_run_single.submission.model_copy(update={"qos": "short"}),
        }
    )
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher(submission_job_ids=(42, 43))
    now = datetime(2026, 9, 8, tzinfo=UTC)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: now,
        package_version="0.9.2",
        source_environment=source_environment,
    )
    service.execute(authored, source_root=tmp_path)
    assert SlurmStateWriter(tmp_path, "run-wired").load_resolved_plan().invocation.authored.resume == "if_possible"
    failed = SchedulerIdentity(array_job_id=42, array_task_id=0)
    launcher.accounting_entries = (
        SlurmAccountingEntry(
            job_identity=failed,
            state=SchedulerState.FAILED,
            process_exit_code=SlurmProcessExitCode(exit_status=1, termination_signal=0),
        ),
    )

    preview = service.retry("42", shard_ids=("shard-00000",), resume="if_possible", dry_run=True)
    assert not (tmp_path / "runs" / "run-wired" / "retries").exists()
    assert not (tmp_path / "runs" / "run-wired" / "retry.lock").exists()
    assert not (
        tmp_path / "runs" / "run-wired" / "shards" / "shard-00000" / "attempts" / "attempt-0001" / "scheduler.json"
    ).exists()
    assert len(launcher.submissions) == 1
    submitted = service.retry("42", shard_ids=("shard-00000",), resume="if_possible")
    repeated = service.retry("run-wired", shard_ids=("shard-00000",), resume="if_possible")

    assert preview.state == "dry_run"
    assert preview.job_id is None
    assert preview.shard_ids == ("shard-00000",)
    assert preview.effective_resume_mode == "never"
    assert preview.batch_script is not None
    assert "#SBATCH --array=0" in preview.batch_script
    assert "#SBATCH --qos=short\n" in preview.batch_script
    assert submitted.state == "submitted"
    assert submitted.job_id == 43
    assert submitted.shard_ids == ("shard-00000",)
    assert repeated == submitted
    assert len(launcher.submissions) == 2
    assert all("#SBATCH --qos=short\n" in script for script in launcher.submissions)
    assert launcher.exported_environments == [
        {"SLURM_EXPORT_ENV": "ALL", "NEMO_DEPLOYMENT_TYPE": expected_deployment_type},
        {"SLURM_EXPORT_ENV": "ALL", "NEMO_DEPLOYMENT_TYPE": expected_deployment_type},
    ]


@pytest.mark.parametrize("external_run", ("hosted-only",), indirect=True)
@pytest.mark.parametrize("active_state", (SchedulerState.PENDING, SchedulerState.RUNNING))
def test_hosted_retry_requires_credentials_only_for_new_submissions(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    external_run: DataDesignerSlurmConfig,
    hosted_settings: Path,
    active_state: SchedulerState,
) -> None:
    launcher = _Launcher(submission_job_ids=(42, 43, 44))
    now = datetime(2026, 9, 8, tzinfo=UTC)
    profile = _profile(tmp_path, profile_catalog)
    source_environment = {"MODEL_API_KEY": "fake-provider-secret"}
    service = create_slurm_run_service(
        profile=profile,
        launcher=launcher,
        run_id_factory=lambda: "run-hosted-retry",
        clock=lambda: now,
        package_version="0.9.2",
        source_environment=source_environment,
    )
    service.execute(external_run, source_root=tmp_path)
    initial_failure = SlurmAccountingEntry(
        job_identity=SchedulerIdentity(array_job_id=42, array_task_id=0),
        state=SchedulerState.FAILED,
        process_exit_code=SlurmProcessExitCode(exit_status=1, termination_signal=0),
    )
    launcher.accounting_entries = (initial_failure,)
    without_credentials = create_slurm_run_service(
        profile=profile,
        launcher=launcher,
        clock=lambda: now,
        package_version="0.9.2",
        source_environment={},
    )
    run_root = tmp_path / "runs/run-hosted-retry"
    preview = without_credentials.retry("run-hosted-retry", resume="if_possible", dry_run=True)
    assert preview.state == "dry_run"
    assert not (run_root / "retries").exists()
    assert not (run_root / "retry.lock").exists()
    with pytest.raises(SlurmServiceError, match="required secret environment"):
        without_credentials.retry("run-hosted-retry", resume="if_possible")
    assert not (run_root / "retries").exists()
    assert len(launcher.submissions) == 1

    submitted = service.retry("run-hosted-retry", resume="if_possible")
    assert submitted.job_id == 43
    assert launcher.exported_environments[-1]["MODEL_API_KEY"] == "fake-provider-secret"
    launcher.queue_entries = (
        SlurmQueueEntry(job_identity=SchedulerIdentity(array_job_id=43, array_task_id=0), state=active_state),
    )
    repeated = without_credentials.retry("run-hosted-retry", resume="if_possible")
    assert repeated == submitted
    assert len(launcher.submissions) == 2

    launcher.queue_entries = ()
    launcher.accounting_entries = (
        initial_failure,
        SlurmAccountingEntry(
            job_identity=SchedulerIdentity(array_job_id=43, array_task_id=0),
            state=SchedulerState.FAILED,
            process_exit_code=SlurmProcessExitCode(exit_status=1, termination_signal=0),
        ),
    )
    records = {path: path.read_bytes() for path in (run_root / "retries").rglob("*.json")}
    with pytest.raises(SlurmServiceError, match="required secret environment"):
        without_credentials.retry("run-hosted-retry", resume="if_possible")
    assert {path: path.read_bytes() for path in (run_root / "retries").rglob("*.json")} == records
    assert len(launcher.submissions) == 2

    replacement = service.retry("run-hosted-retry", resume="if_possible")
    assert replacement.job_id == 44
    assert replacement.attempt_ids != submitted.attempt_ids
    assert launcher.exported_environments[-1]["MODEL_API_KEY"] == "fake-provider-secret"
    assert all("fake-provider-secret" not in path.read_text() for path in run_root.rglob("*.json"))


def test_production_retry_preview_recovers_active_pinned_mode(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher(submission_job_ids=(42, 43))
    now = datetime(2026, 9, 8, tzinfo=UTC)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: now,
        package_version="0.9.2",
    )
    service.execute(authored_run_single, source_root=tmp_path)
    launcher.accounting_entries = (
        SlurmAccountingEntry(
            job_identity=SchedulerIdentity(array_job_id=42, array_task_id=0),
            state=SchedulerState.FAILED,
            process_exit_code=SlurmProcessExitCode(exit_status=1, termination_signal=0),
        ),
    )
    submitted = service.retry("run-wired", resume="never")

    preview = service.retry("run-wired", resume="never", dry_run=True)

    assert preview.state == "dry_run"
    assert preview.shard_ids == submitted.shard_ids
    assert preview.attempt_ids == submitted.attempt_ids
    assert preview.effective_resume_mode == "never"
    assert len(launcher.submissions) == 2


@pytest.fixture
def interrupted_run(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path]:
    authored = authored_run_single.model_copy(
        update={"invocation": authored_run_single.invocation.model_copy(update={"resume": "if_possible"})}
    )
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher(submission_job_ids=(42, 43, 44))
    now = datetime(2026, 9, 8, tzinfo=UTC)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: now,
        package_version="0.9.2",
    )
    service.execute(authored, source_root=tmp_path)
    writer = SlurmStateWriter(tmp_path, "run-wired")
    resume_workspace = Path(writer.load_resolved_plan().shards[0].resume_workspace.path)
    resume_workspace.mkdir(parents=True)
    (resume_workspace / "builder_config.json").touch()
    failed = SchedulerIdentity(array_job_id=42, array_task_id=0)
    launcher.accounting_entries = (
        SlurmAccountingEntry(
            job_identity=failed,
            state=SchedulerState.FAILED,
            process_exit_code=SlurmProcessExitCode(exit_status=1, termination_signal=0),
        ),
    )

    return service, launcher, writer, resume_workspace


@pytest.mark.parametrize(("checkpoint", "expected"), [(False, "never"), (True, "always")])
def test_production_retry_if_possible_requires_checkpoint_metadata(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path],
    checkpoint: bool,
    expected: str,
) -> None:
    service, _, _, workspace = interrupted_run
    if checkpoint:
        (workspace / "metadata.json").touch()

    preview = service.retry("run-wired", resume="if_possible", dry_run=True)

    assert preview.effective_resume_mode == expected
    assert preview.shard_ids == ("shard-00000",)
    assert (workspace / "builder_config.json").exists()


def test_retry_rejects_mode_change_after_confirmation(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path],
) -> None:
    service, launcher, _, workspace = interrupted_run
    preview = service.retry("run-wired", dry_run=True)
    (workspace / "metadata.json").touch()

    with pytest.raises(SlurmServiceError, match="resume mode changed") as error:
        service.retry("run-wired", shard_ids=preview.shard_ids, confirmed_resume_mode=preview.effective_resume_mode)
    assert error.value.code is SlurmServiceErrorCode.CONFLICT
    assert len(launcher.submissions) == 1


def test_automatic_retry_recovers_pending_explicit_fresh_submission(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path],
) -> None:
    service, launcher, writer, _ = interrupted_run
    launcher.submission_error = SlurmSubmissionError("lost receipt", may_have_succeeded=True)
    with pytest.raises(SlurmServiceError) as error:
        service.retry("run-wired", resume="never")
    assert error.value.code is SlurmServiceErrorCode.UNAVAILABLE
    launcher.submission_error = None
    plan = writer.load_retry_plan("retry-0001")
    launcher.submission_matches = (
        SlurmSubmissionMatch(job_id=43, job_name=plan.submission_job_name, array_task_ids=(0,)),
    )

    assert service.retry("run-wired").job_id == 43
    assert len(launcher.submissions) == 2


@pytest.mark.parametrize("symlink", [True, False])
def test_fresh_retry_archives_invalid_checkpoint_entry(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path], symlink: bool
) -> None:
    service, _, writer, workspace = interrupted_run
    metadata = workspace / "metadata.json"
    if symlink:
        metadata.symlink_to("builder_config.json")
    else:
        metadata.mkdir()

    retry = service.retry("run-wired")
    assert retry.effective_resume_mode == "never"
    with writer.acquire_dataset_workspace("shard-00000", retry.attempt_ids[0], "if_possible") as path:
        assert not path.exists()
        archived = workspace.parent / "dataset.before-attempt-0002/metadata.json"
        assert archived.is_symlink() if symlink else archived.is_dir()


@pytest.mark.parametrize("mode", ["never", "always", "if_possible"])
def test_requeue_preserves_uncommitted_outputs_and_honors_resume_mode(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path],
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["never", "always", "if_possible"],
) -> None:
    service, _, writer, workspace = interrupted_run
    if mode == "always":
        (workspace / "metadata.json").touch()
    service.retry("run-wired", resume=mode)
    attempt = writer.load_attempts("shard-00000")[-1]
    writer.update_attempt(attempt.model_copy(update={"state": AttemptLifecycleState.RUNNING}))
    directory = workspace.parent / "attempts" / attempt.attempt_id
    with writer.acquire_dataset_workspace(attempt.shard_id, attempt.attempt_id, mode) as path:
        path.mkdir(exist_ok=True)
        (path / "metadata.json").write_text("checkpoint")
        (directory / "client-result.json").write_text("failed")
        (directory / "output-manifest.json").write_text("uncommitted")
        if mode == "if_possible":
            path.rename(directory / "dataset")

    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    with writer.acquire_dataset_workspace(attempt.shard_id, attempt.attempt_id, mode) as path:
        archived = directory / "before-restart-1"
        assert (archived / "client-result.json").read_text() == "failed"
        assert (archived / "output-manifest.json").read_text() == "uncommitted"
        assert not (directory / "client-result.json").exists()
        assert not (directory / "output-manifest.json").exists()
        if mode == "never":
            assert not any(path.iterdir())
            assert (archived / "dataset/metadata.json").read_text() == "checkpoint"
            assert (workspace / "builder_config.json").exists()
        else:
            assert path == workspace
            assert (path / "metadata.json").read_text() == "checkpoint"
            assert not (directory / "dataset").exists()


@pytest.mark.parametrize("collision", ["dataset", "archive"])
def test_requeue_never_overwrites_an_existing_destination(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path],
    monkeypatch: pytest.MonkeyPatch,
    collision: str,
) -> None:
    service, _, writer, workspace = interrupted_run
    service.retry("run-wired")
    attempt = writer.load_attempts("shard-00000")[-1]
    writer.update_attempt(attempt.model_copy(update={"state": AttemptLifecycleState.RUNNING}))
    directory = workspace.parent / "attempts" / attempt.attempt_id
    with writer.acquire_dataset_workspace(attempt.shard_id, attempt.attempt_id, "if_possible") as path:
        path.mkdir()
        (path / "metadata.json").write_text("checkpoint")
        (directory / "client-result.json").write_text("interrupted")
    if collision == "dataset":
        existing = directory / "dataset"
        existing.mkdir()
    else:
        existing = directory / "before-restart-1/client-result.json"
        existing.parent.mkdir()
        existing.write_text("previous")

    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    with pytest.raises(StateConflictError, match="datasets exist|archive already exists"):
        with writer.acquire_dataset_workspace(attempt.shard_id, attempt.attempt_id, "if_possible"):
            pytest.fail("unexpected workspace")
    assert (workspace / "metadata.json").read_text() == "checkpoint"
    assert (directory / "client-result.json").read_text() == "interrupted"
    assert existing.is_dir() if collision == "dataset" else existing.read_text() == "previous"


@pytest.mark.parametrize("prior_dataset", [True, False])
def test_requeued_fresh_retry_uses_its_own_checkpoint(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path], prior_dataset: bool
) -> None:
    service, _, writer, workspace = interrupted_run
    if not prior_dataset:
        (workspace / "builder_config.json").unlink()
        workspace.rmdir()
    attempt_id = service.retry("run-wired").attempt_ids[0]
    for _ in range(2):
        with writer.acquire_dataset_workspace("shard-00000", attempt_id, "if_possible") as path:
            assert path == workspace
            path.mkdir()
            (path / "builder_config.json").write_text("partial")
    (workspace / "metadata.json").write_text("checkpoint")
    with writer.acquire_dataset_workspace("shard-00000", attempt_id, "if_possible") as path:
        assert (path / "metadata.json").read_text() == "checkpoint"
    archives = sorted(workspace.parent.glob("dataset.before-attempt-0002*"))
    assert len(archives) == 1 + prior_dataset
    assert (archives[-1] / "builder_config.json").read_text() == "partial"


def test_requeued_fresh_retry_rejects_wrong_workspace_owner(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path],
) -> None:
    service, _, writer, workspace = interrupted_run
    attempt_id = service.retry("run-wired").attempt_ids[0]
    with writer.acquire_dataset_workspace("shard-00000", attempt_id, "if_possible") as path:
        path.mkdir()
        (path / "metadata.json").touch()
    (workspace.parent / "attempts" / attempt_id / "workspace-ready").write_text("attempt-0001")
    with pytest.raises(StateConflictError, match="workspace owner"):
        with writer.acquire_dataset_workspace("shard-00000", attempt_id, "if_possible"):
            pytest.fail("unexpected workspace")
    assert (workspace / "metadata.json").is_file()


@pytest.mark.parametrize("automatic", [True, False])
def test_retry_after_interrupted_fresh_retry(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path], automatic: bool
) -> None:
    service, launcher, writer, workspace = interrupted_run
    retry = service.retry("run-wired", resume="if_possible" if automatic else "never", confirmed_resume_mode="never")
    assert retry.effective_resume_mode == "never"
    assert service.retry("run-wired", confirmed_resume_mode="never") == retry
    if automatic:
        with pytest.raises(SlurmServiceError) as error:
            service.retry("run-wired", resume="never")
        assert error.value.code is SlurmServiceErrorCode.CONFLICT
    plan = writer.load_resolved_plan()
    attempt = writer.load_attempts("shard-00000")[-1]
    directory = workspace.parent / "attempts" / attempt.attempt_id
    context = AllocationContext(plan, plan.shards[0], attempt, directory, writer.load_retry_plan("retry-0001"))
    mode = context.client_resume_mode or plan.invocation.authored.resume
    with writer.acquire_dataset_workspace(attempt.shard_id, attempt.attempt_id, mode) as path:
        assert path == (workspace if automatic else directory / "dataset")
        if automatic:
            assert not path.exists()
            assert (workspace.parent / "dataset.before-attempt-0002/builder_config.json").exists()
            path.mkdir()
        else:
            assert (workspace / "builder_config.json").exists()
        (path / "metadata.json").touch()

    launcher.accounting_entries += (
        SlurmAccountingEntry(
            job_identity=SchedulerIdentity(array_job_id=43, array_task_id=0),
            state=SchedulerState.FAILED,
            process_exit_code=SlurmProcessExitCode(exit_status=1, termination_signal=0),
        ),
    )
    next_retry = service.retry("run-wired")
    assert next_retry.attempt_ids == ("attempt-0003",)
    assert next_retry.effective_resume_mode == ("always" if automatic else "never")


@pytest.mark.parametrize(
    ("file", "error"),
    [("dataset/metadata.json", "checkpoint appeared"), ("dataset.before-attempt-0002", "archive already exists")],
)
def test_fresh_retry_preserves_files_created_after_submission(
    interrupted_run: tuple[SlurmRunService, _Launcher, SlurmStateWriter, Path],
    file: str,
    error: str,
) -> None:
    service, _, writer, workspace = interrupted_run
    retry = service.retry("run-wired")
    existing = workspace.parent / file
    existing.touch()

    with pytest.raises(StateConflictError, match=error):
        with writer.acquire_dataset_workspace("shard-00000", retry.attempt_ids[0], "if_possible"):
            pytest.fail("unexpected fresh workspace")
    assert existing.is_file()
    assert (workspace / "builder_config.json").is_file()


def test_production_retry_if_possible_rejects_mixed_workspace_availability(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    authored = authored_run_single.model_copy(
        update={
            "array_tasks": authored_run_single.array_tasks.model_copy(update={"count": 2}),
            "invocation": authored_run_single.invocation.model_copy(update={"resume": "if_possible"}),
        }
    )
    _register_images(tmp_path, authored, single_node_plan)
    launcher = _Launcher()
    now = datetime(2026, 9, 8, tzinfo=UTC)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: now,
        package_version="0.9.2",
    )
    service.execute(authored, source_root=tmp_path)
    plan = SlurmStateWriter(tmp_path, "run-wired").load_resolved_plan()
    resume_workspace = Path(plan.shards[0].resume_workspace.path)
    resume_workspace.mkdir(parents=True)
    (resume_workspace / "metadata.json").touch()
    launcher.accounting_entries = tuple(
        SlurmAccountingEntry(
            job_identity=SchedulerIdentity(array_job_id=42, array_task_id=task_id),
            state=SchedulerState.FAILED,
            process_exit_code=SlurmProcessExitCode(exit_status=1, termination_signal=0),
        )
        for task_id in range(2)
    )

    with pytest.raises(SlurmServiceError, match="mixes resumable and fresh shards") as caught:
        service.retry("run-wired", resume="if_possible", dry_run=True)

    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST


def test_production_retry_rejects_no_retryable_shards(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )
    service.execute(authored_run_single, source_root=tmp_path)

    with pytest.raises(SlurmServiceError, match="no retryable shards") as caught:
        service.retry("run-wired", resume="never")

    assert caught.value.code is SlurmServiceErrorCode.CONFLICT
    assert caught.value.operation is SlurmServiceOperation.RETRY_RUN


def test_production_retry_rejects_ambiguous_scheduler_job_id(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    run_ids = iter(("run-one", "run-two"))
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: next(run_ids),
        package_version="0.9.2",
    )
    service.execute(authored_run_single, source_root=tmp_path)
    service.execute(authored_run_single, source_root=tmp_path)

    with pytest.raises(SlurmServiceError, match="multiple managed runs") as caught:
        service.retry("42", resume="never")

    assert caught.value.code is SlurmServiceErrorCode.CONFLICT


def test_production_retry_rejects_numeric_run_and_job_ambiguity(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    run_ids = iter(("run-one", "42"))
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(submission_job_ids=(42, 43)),  # type: ignore[arg-type]
        run_id_factory=lambda: next(run_ids),
        package_version="0.9.2",
    )
    service.execute(authored_run_single, source_root=tmp_path)
    service.execute(authored_run_single, source_root=tmp_path)

    with pytest.raises(SlurmServiceError, match="numeric reference") as caught:
        service.retry("42", resume="never")

    assert caught.value.code is SlurmServiceErrorCode.CONFLICT


def test_collection_rejects_unmanaged_input_and_destination(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )
    service.execute(authored_run_single, source_root=tmp_path)

    with pytest.raises(SlurmServiceError) as unmanaged:
        service.collect(tmp_path / "run-wired", destination=tmp_path / "collected")
    with pytest.raises(SlurmServiceError) as destination:
        service.collect(tmp_path / "runs/run-wired", destination=tmp_path.parent / "collected")
    with pytest.raises(SlurmServiceError) as managed_state:
        service.collect(tmp_path / "runs/run-wired", destination=tmp_path / "runs/run-wired/collections")
    with pytest.raises(SlurmServiceError) as partitions:
        service.collect(tmp_path / "runs/run-wired", destination=tmp_path / "collected", num_partitions=9)

    assert unmanaged.value.code is SlurmServiceErrorCode.INVALID_REQUEST
    assert destination.value.code is SlurmServiceErrorCode.INVALID_REQUEST
    assert managed_state.value.code is SlurmServiceErrorCode.INVALID_REQUEST
    assert partitions.value.code is SlurmServiceErrorCode.INVALID_REQUEST


def test_collection_returns_active_and_completed_jobs(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )
    service.execute(authored_run_single, source_root=tmp_path)
    statuses = iter(
        (
            SimpleNamespace(collection_id="collection-0001", state=CollectionState.RUNNING, scheduler=43),
            SimpleNamespace(collection_id="collection-0001", state=CollectionState.SUCCEEDED, scheduler=43),
        )
    )

    class Coordinator:
        def submit(self, *, destination: Path, num_partitions: int | None, submitted_at: datetime) -> SimpleNamespace:
            del destination, num_partitions, submitted_at
            return next(statuses)

    monkeypatch.setattr(retry_collection_module, "SlurmCollectionCoordinator", lambda *_: Coordinator())
    monkeypatch.setattr(
        retry_collection_module,
        "CollectionStorage",
        lambda *_: SimpleNamespace(
            read_plan=lambda _: SimpleNamespace(num_partitions=3, host_destination=output_path.as_posix())
        ),
    )
    output_path = tmp_path / "collected"

    active = service.collect("run-wired", destination=output_path, num_partitions=3)
    completed = service.collect("run-wired")

    assert active.state is CollectionState.RUNNING
    assert completed.state is CollectionState.SUCCEEDED
    assert active.job_id == completed.job_id == 43
    assert active.num_partitions == completed.num_partitions == 3
    assert active.output_path == completed.output_path == output_path.as_posix()


def test_auto_gpu_resolution_rejects_mixed_node_shapes(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    profile = profile_catalog.clusters["lab"].model_copy(update={"workspace_root": tmp_path.as_posix()})
    service = create_slurm_run_service(
        profile=profile,
        launcher=_Launcher((4, 8)),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.execute(authored_run_single, source_root=tmp_path, dry_run=True)

    assert caught.value.code is SlurmServiceErrorCode.UNAVAILABLE


def test_publisher_value_error_is_not_misattributed_to_run_preparation(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=_Publisher(initialization_error=ValueError("backend bug")),  # type: ignore[arg-type]
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.execute(authored_run_single, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.INTERNAL
    assert str(caught.value) == "execute run failed"
    assert launcher.submissions == []


def test_recording_conflict_cancels_the_accepted_job(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    publisher = _Publisher(submission_error=StateConflictError("conflict"))
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=publisher,  # type: ignore[arg-type]
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.execute(authored_run_single, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.CONFLICT
    assert launcher.cancellations == [42]
    assert len(publisher.submission_failures) == 1


def test_recording_conflict_does_not_fail_another_submission_attempt(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    profile = _profile(tmp_path, profile_catalog)
    first = create_slurm_run_service(
        profile=profile,
        launcher=_Launcher(job_id=41),  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )
    first.execute(authored_run_single, source_root=tmp_path)
    launcher = _Launcher(job_id=42)
    second = create_slurm_run_service(
        profile=profile,
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        second.execute(authored_run_single, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.CONFLICT
    assert launcher.cancellations == [42]
    attempt = SlurmStateWriter(tmp_path, "run-wired").load_attempt("shard-00000", "attempt-0001")
    assert attempt.state is AttemptLifecycleState.SUBMITTED
    assert attempt.scheduler == SchedulerIdentity(array_job_id=41, array_task_id=0)


def test_partial_submission_recording_failure_cancels_job_and_fails_created_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    authored = authored_run_single.model_copy(
        update={"array_tasks": authored_run_single.array_tasks.model_copy(update={"count": 2})}
    )
    _register_images(tmp_path, authored, single_node_plan)
    original_create = SlurmStateWriter.create_attempt
    created = 0

    def fail_second_attempt(writer: SlurmStateWriter, attempt: AttemptManifest) -> AttemptManifest:
        nonlocal created
        created += 1
        if created == 2:
            raise StateConflictError("injected partial submission failure")
        return original_create(writer, attempt)

    monkeypatch.setattr(SlurmStateWriter, "create_attempt", fail_second_attempt)
    launcher = _Launcher()
    failed_at = datetime(2026, 9, 8, tzinfo=UTC)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: failed_at,
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.execute(authored, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.CONFLICT
    assert launcher.cancellations == [42]
    writer = SlurmStateWriter(tmp_path, "run-wired")
    attempt = writer.load_attempt("shard-00000", "attempt-0001")
    assert attempt.state is AttemptLifecycleState.FAILED
    assert attempt.terminal_classification is AttemptTerminalClassification.CANCELLED
    with pytest.raises(StateNotFoundError):
        writer.load_attempt("shard-00001", "attempt-0001")


def test_release_failure_cancels_the_held_job(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher(release_error=SlurmLauncherError("release failed"))
    failed_at = datetime(2026, 9, 8, tzinfo=UTC)
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        clock=lambda: failed_at,
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError, match="could not be released and was cancelled") as caught:
        service.execute(authored_run_single, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.UNAVAILABLE
    assert launcher.releases == [42]
    assert launcher.cancellations == [42]
    attempt = SlurmStateWriter(tmp_path, "run-wired").load_attempt("shard-00000", "attempt-0001")
    assert attempt.state is AttemptLifecycleState.FAILED
    assert attempt.terminal_classification is AttemptTerminalClassification.CANCELLED
    assert attempt.updated_at == failed_at


def test_failed_compensating_cancel_reports_accepted_job_id(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher(cancel_error=RuntimeError("cancel failed"))
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=_Publisher(submission_error=StateConflictError("conflict")),  # type: ignore[arg-type]
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError, match="Slurm job 42") as caught:
        service.execute(authored_run_single, source_root=tmp_path)

    assert caught.value.code is SlurmServiceErrorCode.UNAVAILABLE


def test_recording_interrupt_is_preserved_when_compensating_cancel_fails(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher(cancel_error=RuntimeError("cancel failed"))
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=_Publisher(submission_error=KeyboardInterrupt()),  # type: ignore[arg-type]
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )

    with pytest.raises(KeyboardInterrupt):
        service.execute(authored_run_single, source_root=tmp_path)

    assert launcher.cancellations == [42]


def test_production_status_and_cancel_use_only_persisted_m2_records(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,  # type: ignore[arg-type]
        run_id_factory=lambda: "run-wired",
        package_version="0.9.2",
    )
    plan = service.plan(authored_run_single)
    now = datetime(2026, 9, 8, tzinfo=UTC)
    plan_reference = ArtifactReference(
        path=(tmp_path / "runs/run-wired/resolved-plan.json").as_posix(),
        sha256=plan.compute_sha256(),
    )
    run = RunManifest(
        schema_version=1,
        run_id=plan.run_id,
        created_at=now,
        authored_config=plan.authored_config,
        resolved_plan=plan_reference,
        shard_count=len(plan.shards),
    )
    shards = tuple(
        ShardManifest(
            schema_version=1,
            run_id=plan.run_id,
            shard_id=shard.shard_id,
            shard_index=shard.shard_index,
            record_range=shard.record_range,
            input_partition=shard.input_partition,
            resume_workspace=shard.resume_workspace,
            created_at=now,
        )
        for shard in plan.shards
    )
    writer = SlurmStateWriter(tmp_path, plan.run_id)
    writer.initialize_run(authored_run_single, plan, run, shards)
    created = AttemptManifest(
        schema_version=1,
        run_id=plan.run_id,
        shard_id=shards[0].shard_id,
        attempt_id="attempt-0001",
        attempt_ordinal=1,
        resolved_plan=plan_reference,
        state=AttemptLifecycleState.CREATED,
        created_at=now,
        updated_at=now,
    )
    writer.create_attempt(created)
    assert service.cancel(plan.run_id).job_ids == ()
    assert launcher.cancellations == []
    writer.update_attempt(
        created.model_copy(
            update={
                "state": AttemptLifecycleState.SUBMITTED,
                "scheduler": SchedulerIdentity(array_job_id=42, array_task_id=0),
            }
        )
    )

    status = service.status(plan.run_id)
    cancellation = service.cancel(plan.run_id)
    persisted_after_cancel = service.status(plan.run_id)

    assert status.run == run
    assert status.shards[0].attempts[0].attempt.state is AttemptLifecycleState.SUBMITTED
    assert cancellation.job_ids == (42,)
    assert persisted_after_cancel.shards[0].attempts[0].attempt.state is AttemptLifecycleState.SUBMITTED
    assert launcher.cancellations == [42]


def test_production_status_maps_unknown_run_to_not_found(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
) -> None:
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),  # type: ignore[arg-type]
        package_version="0.9.2",
    )

    with pytest.raises(SlurmServiceError) as caught:
        service.status("run-missing")

    assert caught.value.code is SlurmServiceErrorCode.NOT_FOUND


def test_production_image_registry_operations(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    service = create_slurm_image_service(profile=_profile(tmp_path, profile_catalog))

    images = service.list()
    selected = service.get(images[0].name)
    removed = service.remove(images[0].name)

    assert selected == removed == images[0]
    assert service.list() == ()


def test_production_image_remove_refuses_to_delete_external_sqsh(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    authored_run_single: DataDesignerSlurmConfig,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    _register_images(tmp_path, authored_run_single, single_node_plan)
    service = create_slurm_image_service(profile=_profile(tmp_path, profile_catalog))
    image = service.list()[0]

    with pytest.raises(SlurmServiceError) as caught:
        service.remove(image.name, delete_artifact=True)

    assert caught.value.code is SlurmServiceErrorCode.CONFLICT
    assert "package-owned" in str(caught.value)
    assert service.get(image.name) == image


@pytest.mark.parametrize("external_run", ("hosted-only",), indirect=True)
def test_native_provider_settings_are_captured_as_immutable_run_inputs(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    external_run: DataDesignerSlurmConfig,
    hosted_settings: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),
        run_id_factory=lambda: "run-snapshot",
        package_version="0.9.2",
    )
    plan = service.plan(external_run, source_root=tmp_path)
    assert len(plan.hosted_model_providers) == 1
    assert plan.hosted_model_providers[0]["api_key"] == "MODEL_API_KEY"
    original = plan.serialize_json()
    hosted_settings.write_text('{"providers": []}')
    monkeypatch.setattr(
        wiring_module, "get_default_providers", lambda: pytest.fail("persisted plan must not reload provider settings")
    )
    assert "#SBATCH --gres=none" in service.render_attempt(plan)
    assert plan.serialize_json() == original
    with pytest.raises(TypeError, match="frozen"):
        plan.hosted_model_providers[0]["endpoint"] = "https://changed.example/v1"
    assert "model_providers" not in plan.invocation.authored.model_dump()


@pytest.mark.parametrize("external_run", ("hosted-only",), indirect=True)
@pytest.mark.parametrize("present", (False, True))
def test_native_provider_credentials_are_validated_before_publication_and_forwarded_only_at_runtime(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    external_run: DataDesignerSlurmConfig,
    hosted_settings: Path,
    present: bool,
) -> None:
    publisher = _Publisher()
    launcher = _Launcher()
    source = {"MODEL_API_KEY": "fake-provider-secret"} if present else {}
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        artifact_publisher=publisher,
        launcher=launcher,
        run_id_factory=lambda: "run-native-key",
        package_version="0.9.2",
        source_environment=source,
    )
    if not present:
        with pytest.raises(SlurmServiceError, match="required secret environment"):
            service.execute(external_run, source_root=tmp_path)
        assert publisher.initializations == []
        assert launcher.submissions == []
        return
    service.execute(external_run, source_root=tmp_path)
    assert launcher.exported_environments[0]["MODEL_API_KEY"] == "fake-provider-secret"
    assert "fake-provider-secret" not in publisher.plans[0].serialize_json()
    assert all("fake-provider-secret" not in script for script in launcher.submissions)


@pytest.mark.parametrize("external_run", ("hosted-only",), indirect=True)
def test_missing_native_hosted_provider_is_rejected_before_submission(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    external_run: DataDesignerSlurmConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wiring_module, "get_default_providers", list)
    launcher = _Launcher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog), launcher=launcher, package_version="0.9.2"
    )
    with pytest.raises(SlurmServiceError):
        service.execute(external_run, source_root=tmp_path)
    assert launcher.submissions == []


@pytest.mark.parametrize("external_run", ("hosted-only",), indirect=True)
@pytest.mark.parametrize("key", ("plaintext", "PLAINTEXT_SECRET", "sk-plaintext-key"))
def test_plaintext_native_provider_keys_are_rejected_without_echoing_or_capturing_the_value(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
    external_run: DataDesignerSlurmConfig,
    hosted_settings: Path,
    key: str,
) -> None:
    hosted_settings.write_text(
        json.dumps({"providers": [{"name": "external", "endpoint": "https://models.example/v1", "api_key": key}]})
    )
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=_Launcher(),
        source_environment={"MODEL_API_KEY": "fake-provider-secret"},
    )
    with pytest.raises(SlurmServiceError) as error:
        service.plan(external_run, source_root=tmp_path)
    assert key not in str(error.value)


@pytest.mark.parametrize("sourced", (False, True))
def test_model_free_runs_are_rejected_before_submission(
    tmp_path: Path,
    model_free_run: DataDesignerSlurmConfig,
    profile_catalog: SlurmProfileCatalog,
    sourced: bool,
) -> None:
    config = model_free_run
    if sourced:
        (tmp_path / "builder.json").write_text(json.dumps(config.builder.inline))
        config = config.model_copy(update={"builder": BuilderInput(source="builder.json")})
    launcher = _Launcher()
    publisher = _Publisher()
    service = create_slurm_run_service(
        profile=_profile(tmp_path, profile_catalog),
        launcher=launcher,
        artifact_publisher=publisher,
        run_id_factory=lambda: "run-model-free",
        package_version="0.9.2",
    )
    with pytest.raises(SlurmServiceError, match="Slurm runs require at least one configured model") as caught:
        service.execute(config, source_root=tmp_path)
    assert caught.value.code is SlurmServiceErrorCode.INVALID_REQUEST
    assert "Sampler-only recipes are not currently supported" in str(caught.value)
    assert launcher.submissions == []
    assert publisher.initializations == []
    assert not (tmp_path / "runs").exists()
