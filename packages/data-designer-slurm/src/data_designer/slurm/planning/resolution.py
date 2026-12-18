# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal pure authored-configuration resolution for Slurm planning."""

from __future__ import annotations

import posixpath
from typing import Annotated

from pydantic import JsonValue, NonNegativeInt, StringConstraints, TypeAdapter, ValidationError

from data_designer.config import RunConfig
from data_designer.config.models import ModelProvider
from data_designer.slurm._errors import format_validation_error
from data_designer.slurm.config.images import ImageKind
from data_designer.slurm.config.profiles import SelectedSlurmProfile
from data_designer.slurm.config.run import BUILTIN_COLUMN_TYPES, BuilderInput, DataDesignerSlurmConfig, InputBindings
from data_designer.slurm.contracts import (
    ArtifactReference,
    ContractValue,
    Identifier,
    compute_serialized_json_sha256,
    derive_managed_assets_path,
    is_path_below,
    paths_overlap,
)
from data_designer.slurm.planning.builder_identity import (
    get_declared_model_aliases,
    get_external_model_aliases,
    get_persisted_builder_identity,
)
from data_designer.slurm.planning.errors import SlurmConfigResolutionError
from data_designer.slurm.planning.model_providers import (
    dump_hosted_model_providers,
)
from data_designer.slurm.planning.models import (
    LEGACY_RUN_CONFIG_DEFAULTS,
    ResolvedBuilderInput,
    ResolvedClientRuntime,
    ResolvedDependencyLock,
    ResolvedImage,
    ResolvedInvocation,
    ResolvedSubmission,
    derive_deployment_placement,
)

__all__: list[str] = []

_COMPATIBILITY_RUN_DEFAULTS: dict[str, JsonValue] = {
    "buffer_size": 16384,
    "disable_early_shutdown": True,
    "display_tui": False,
    "max_conversation_correction_steps": 0,
    "max_conversation_restarts": 0,
    "non_inference_max_parallel_workers": 4,
    "otel_metrics_port": None,
    "shutdown_error_rate": 1.0,
}
_RUN_ID_ADAPTER = TypeAdapter(Identifier)
_PACKAGE_VERSION_ADAPTER = TypeAdapter(Annotated[str, StringConstraints(min_length=1, max_length=128)])
_RESOLUTION_VALIDATION_MODELS = (
    RunConfig,
    ArtifactReference,
    BuilderInput,
    InputBindings,
    ResolvedBuilderInput,
    ResolvedInvocation,
    ResolvedSubmission,
)


class EffectiveDataDesignerSlurmConfig(ContractValue):
    """Fully materialized, side-effect-free input to the plan compiler."""

    run_id: Identifier
    package_version: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    authored: DataDesignerSlurmConfig
    selected_profile: SelectedSlurmProfile
    scheduler_bin_path: str | None = None
    resolved_gpus_per_node: NonNegativeInt
    builder: ResolvedBuilderInput
    builder_payload: dict[str, JsonValue] | None = None
    hosted_model_providers: tuple[dict[str, JsonValue], ...] = ()
    invocation: ResolvedInvocation
    client_runtime: ResolvedClientRuntime
    deployment_images: tuple[ResolvedImage, ...]
    dependency_lock: ResolvedDependencyLock
    submission: ResolvedSubmission
    runtime_bundle: ArtifactReference


def resolve_slurm_config(
    authored: DataDesignerSlurmConfig,
    *,
    selected_profile: SelectedSlurmProfile,
    client_runtime: ResolvedClientRuntime,
    deployment_images: tuple[ResolvedImage, ...],
    dependency_lock: ResolvedDependencyLock,
    runtime_bundle: ArtifactReference,
    run_id: str,
    package_version: str,
    scheduler_bin_path: str | None = None,
    resolved_gpus_per_node: int | None = None,
    builder_payload: dict[str, JsonValue] | None = None,
    hosted_model_providers: tuple[ModelProvider, ...] = (),
) -> EffectiveDataDesignerSlurmConfig:
    """Materialize all non-secret defaults from explicitly supplied resolved inputs."""
    try:
        run_id = _RUN_ID_ADAPTER.validate_python(run_id, strict=True)
        package_version = _PACKAGE_VERSION_ADAPTER.validate_python(package_version, strict=True)
        if not authored.deployments:
            if resolved_gpus_per_node not in (None, 0):
                raise SlurmConfigResolutionError("client-only runs must resolve zero GPUs")
            gpus_per_node = 0
        else:
            gpus_per_node = _resolve_gpu_count(selected_profile, resolved_gpus_per_node)
        workspace_root = selected_profile.profile.workspace_root
        run_root = posixpath.join(workspace_root, "runs", run_id)
        builder, resolved_builder_payload = _resolve_builder(
            authored,
            run_root=run_root,
            builder_payload=builder_payload,
        )
        effective = EffectiveDataDesignerSlurmConfig(
            run_id=run_id,
            package_version=package_version,
            authored=authored,
            selected_profile=selected_profile,
            scheduler_bin_path=scheduler_bin_path,
            resolved_gpus_per_node=gpus_per_node,
            builder=builder,
            builder_payload=resolved_builder_payload,
            hosted_model_providers=dump_hosted_model_providers(hosted_model_providers),
            invocation=_materialize_invocation(authored, workspace_root),
            client_runtime=client_runtime,
            deployment_images=deployment_images,
            dependency_lock=dependency_lock,
            submission=_materialize_submission(authored, selected_profile),
            runtime_bundle=runtime_bundle,
        )
        return validate_effective_slurm_config(effective)
    except SlurmConfigResolutionError:
        raise
    except ValidationError as error:
        message = format_validation_error(
            error,
            subject="Slurm configuration resolution",
            models=(*_RESOLUTION_VALIDATION_MODELS, EffectiveDataDesignerSlurmConfig),
        )
        raise SlurmConfigResolutionError(message) from None
    except ValueError as error:
        raise SlurmConfigResolutionError(str(error)) from None


def validate_effective_slurm_config(
    effective: EffectiveDataDesignerSlurmConfig,
) -> EffectiveDataDesignerSlurmConfig:
    """Validate one fully materialized compiler input."""
    authored = effective.authored
    profile = effective.selected_profile.profile
    workspace_root = profile.workspace_root
    if not authored.deployments and effective.resolved_gpus_per_node != 0:
        raise SlurmConfigResolutionError("client-only runs must resolve zero GPUs")
    if authored.deployments and effective.resolved_gpus_per_node <= 0:
        raise SlurmConfigResolutionError("server deployments require a positive GPU count")
    if (
        authored.deployments
        and profile.gpus_per_node != "auto"
        and profile.gpus_per_node != effective.resolved_gpus_per_node
    ):
        raise SlurmConfigResolutionError("resolved GPU count does not match the selected profile")
    if profile.gpu_request_mode == "visible" and profile.scheduler.mem_per_gpu is not None:
        raise SlurmConfigResolutionError("mem_per_gpu requires GRES GPU request mode")

    if authored.builder.inline is not None:
        if effective.builder_payload is not None:
            raise SlurmConfigResolutionError("inline builder input must not provide a separate payload")
    else:
        if effective.builder_payload is None:
            raise SlurmConfigResolutionError("sourced builder input requires its resolved payload")
        BuilderInput(inline=effective.builder_payload)
    expected_invocation = _materialize_invocation(authored, workspace_root)
    if effective.invocation != expected_invocation:
        raise SlurmConfigResolutionError("resolved invocation does not match the authored invocation")
    expected_submission = _materialize_submission(authored, effective.selected_profile)
    if effective.submission != expected_submission:
        raise SlurmConfigResolutionError("resolved submission does not match the authored and profile input")

    _validate_dependency_resolution(authored, effective.client_runtime, effective.dependency_lock)
    _validate_resolved_images(authored, effective.deployment_images)
    derive_deployment_placement(authored.deployments, effective.resolved_gpus_per_node)
    shared_images: dict[str, ResolvedImage] = {}
    for deployment, image in zip(authored.deployments, effective.deployment_images, strict=True):
        group = deployment.resources.shared_node
        if group is None:
            continue
        if profile.gpu_request_mode != "gres":
            raise SlurmConfigResolutionError("shared_node requires GRES GPU request mode")
        first = shared_images.setdefault(group, image)
        if (image.path, image.sha256, image.inspection_facts) != (first.path, first.sha256, first.inspection_facts):
            raise SlurmConfigResolutionError("shared_node requires the same resolved serving image")
    _validate_sharding_constraints(authored, builder_payload=effective.builder_payload)
    managed_assets_path = effective.invocation.effective_input_bindings.managed_assets_path
    assert managed_assets_path is not None
    _validate_managed_assets_path(managed_assets_path, workspace_root)
    runtime_root = posixpath.join(workspace_root, "runtime")
    runtime_name = posixpath.basename(effective.runtime_bundle.path)
    if (
        not is_path_below(effective.runtime_bundle.path, runtime_root)
        or runtime_name != f"{effective.runtime_bundle.sha256}.tar.gz"
    ):
        raise SlurmConfigResolutionError(
            "runtime bundle must be a content-addressed tar archive below the selected workspace runtime root"
        )
    return effective


def _resolve_gpu_count(selected: SelectedSlurmProfile, resolved: int | None) -> int:
    configured = selected.profile.gpus_per_node
    if configured == "auto":
        if type(resolved) is not int or resolved <= 0:
            raise SlurmConfigResolutionError("auto gpus_per_node requires one resolved positive integer")
        return resolved
    if resolved is not None and resolved != configured:
        raise SlurmConfigResolutionError("resolved GPU count conflicts with the selected profile")
    return configured


def _resolve_builder(
    authored: DataDesignerSlurmConfig,
    *,
    run_root: str,
    builder_payload: dict[str, JsonValue] | None,
) -> tuple[ResolvedBuilderInput, dict[str, JsonValue] | None]:
    local_aliases = {deployment.model_alias for deployment in authored.deployments}
    if authored.builder.inline is not None:
        if builder_payload is not None:
            raise SlurmConfigResolutionError("inline builder input must not provide a separate payload")
        return (
            ResolvedBuilderInput(
                inline=authored.builder.inline,
                content_sha256=compute_serialized_json_sha256(authored.builder.inline),
                model_aliases=get_declared_model_aliases(authored.builder.inline),
                external_model_aliases=get_external_model_aliases(authored.builder.inline, local_aliases),
            ),
            None,
        )
    if builder_payload is None:
        raise SlurmConfigResolutionError("sourced builder input requires its resolved payload")
    validated_payload = BuilderInput(inline=builder_payload).inline
    assert validated_payload is not None
    aliases, digest = get_persisted_builder_identity(validated_payload)
    source = ArtifactReference(
        path=posixpath.join(run_root, "builder-config.json"),
        sha256=digest,
    )
    return (
        ResolvedBuilderInput(
            authored_source=authored.builder.source,
            source=source,
            content_sha256=source.sha256,
            model_aliases=aliases,
            external_model_aliases=get_external_model_aliases(validated_payload, local_aliases),
        ),
        validated_payload,
    )


def _materialize_invocation(authored: DataDesignerSlurmConfig, workspace_root: str) -> ResolvedInvocation:
    input_bindings = authored.invocation.input_bindings
    return ResolvedInvocation(
        authored=authored.invocation,
        effective_input_bindings=InputBindings(
            seed_path=input_bindings.seed_path,
            managed_assets_path=input_bindings.managed_assets_path or derive_managed_assets_path(workspace_root),
        ),
        effective_run_config=_materialize_run_config(authored),
    )


def _materialize_submission(
    authored: DataDesignerSlurmConfig,
    selected_profile: SelectedSlurmProfile,
) -> ResolvedSubmission:
    return ResolvedSubmission(
        account=authored.submission.account or selected_profile.profile.scheduler.account,
        partition=authored.submission.partition or selected_profile.profile.scheduler.partition,
        job_name=authored.submission.job_name,
        time_limit=authored.submission.time_limit,
        comment=authored.submission.comment,
        memory=authored.submission.memory,
    )


def _materialize_run_config(authored: DataDesignerSlurmConfig) -> dict[str, JsonValue]:
    values = dict(authored.invocation.run_config)
    if authored.array_tasks.count > 1 and authored.array_tasks.shardable_plugin_column_types:
        values.setdefault("normalize_plugin_outputs", True)
    authored_early_shutdown = {"disable_early_shutdown", "shutdown_error_rate", "shutdown_error_window"}.intersection(
        values
    )
    for name, value in _COMPATIBILITY_RUN_DEFAULTS.items():
        if authored_early_shutdown and name in {"disable_early_shutdown", "shutdown_error_rate"}:
            continue
        values.setdefault(name, value)
    materialized = RunConfig.model_validate(values).model_dump(mode="json")
    return {
        name: value
        for name, value in materialized.items()
        if name not in LEGACY_RUN_CONFIG_DEFAULTS or value != LEGACY_RUN_CONFIG_DEFAULTS[name]
    }


def _validate_sharding_constraints(
    authored: DataDesignerSlurmConfig,
    *,
    builder_payload: dict[str, JsonValue] | None,
) -> None:
    if authored.array_tasks.count == 1:
        return
    payload = authored.builder.inline if authored.builder.inline is not None else builder_payload
    assert payload is not None
    data_designer = payload.get("data_designer", payload)
    if not isinstance(data_designer, dict):
        raise SlurmConfigResolutionError("builder data_designer value must be an object")
    if data_designer.get("processors"):
        raise SlurmConfigResolutionError("multi-shard runs do not support global processors")
    if data_designer.get("profilers"):
        raise SlurmConfigResolutionError("multi-shard runs do not support global profilers")

    seed_config = data_designer.get("seed_config")
    if isinstance(seed_config, dict):
        if seed_config.get("sampling_strategy") == "shuffle":
            raise SlurmConfigResolutionError("multi-shard runs do not support shuffled seed input")
        if seed_config.get("selection_strategy") is not None:
            raise SlurmConfigResolutionError("multi-shard runs do not support authored seed selection strategies")
        if authored.invocation.input_bindings.seed_path is None:
            raise SlurmConfigResolutionError("multi-shard seed input requires a typed seed_path binding")

    columns = data_designer.get("columns", [])
    if not isinstance(columns, list):
        raise SlurmConfigResolutionError("builder columns must be a list")
    plugin_types = set(authored.array_tasks.shardable_plugin_column_types)
    allowed_types = BUILTIN_COLUMN_TYPES | plugin_types
    for column in columns:
        if not isinstance(column, dict) or not isinstance(column.get("column_type"), str):
            raise SlurmConfigResolutionError("multi-shard runs require known column semantics")
        column_type = column["column_type"]
        if column_type == "image":
            raise SlurmConfigResolutionError("multi-shard runs do not support media output columns")
        if column_type == "custom":
            raise SlurmConfigResolutionError("multi-shard runs do not support custom columns")
        if column_type not in allowed_types:
            raise SlurmConfigResolutionError(
                "multi-shard runs reject unknown column semantics. For independent, retry-safe plugins, "
                "list each column_type in array_tasks.shardable_plugin_column_types"
            )
        if column_type == "validation" and column.get("validator_type") == "local_callable":
            raise SlurmConfigResolutionError("multi-shard runs do not support local callable validators")
        plugin_types.discard(column_type)
    if plugin_types:
        raise SlurmConfigResolutionError("array_tasks.shardable_plugin_column_types contains unused column types")


def _validate_dependency_resolution(
    authored: DataDesignerSlurmConfig,
    client_runtime: ResolvedClientRuntime,
    dependency_lock: ResolvedDependencyLock,
) -> None:
    if dependency_lock.client_runtime_sha256 != client_runtime.runtime_sha256:
        raise SlurmConfigResolutionError("dependency lock does not match the resolved client runtime")
    if dependency_lock.python_abi != client_runtime.python_abi:
        raise SlurmConfigResolutionError("dependency lock Python ABI does not match the client runtime")
    if dependency_lock.base_distributions != client_runtime.distributions:
        raise SlurmConfigResolutionError("dependency lock inventory does not match the client runtime")
    requirements = authored.client.dependencies.requirements
    if requirements is not None:
        if dependency_lock.authored_source is not None or dependency_lock.source is not None:
            raise SlurmConfigResolutionError("inline requirements cannot resolve from an authored lock file")
        if dependency_lock.authored_requirements != tuple(requirements):
            raise SlurmConfigResolutionError("dependency lock requirements do not match authored requirements")
    elif dependency_lock.authored_source != authored.client.dependencies.lock_file or dependency_lock.source is None:
        raise SlurmConfigResolutionError("dependency lock source does not match the authored lock file")


def _validate_resolved_images(
    authored: DataDesignerSlurmConfig,
    deployment_images: tuple[ResolvedImage, ...],
) -> None:
    if len(deployment_images) != len(authored.deployments):
        raise SlurmConfigResolutionError("resolved serving images must match the authored deployment count")
    for deployment, image in zip(authored.deployments, deployment_images, strict=True):
        _validate_resolved_image_identity(image)
        if image.kind is not ImageKind.SERVING:
            raise SlurmConfigResolutionError("resolved deployment image must contain serving inspection facts")
        if image.authored_ref != deployment.server.image:
            raise SlurmConfigResolutionError("resolved deployment image does not match the authored reference")


def _validate_resolved_image_identity(image: ResolvedImage) -> None:
    if image.sha256 != image.inspection.sqsh_sha256:
        raise SlurmConfigResolutionError("resolved image digest does not match its inspection record")
    if image.authored_ref.path is not None and image.path != image.authored_ref.path:
        raise SlurmConfigResolutionError("resolved image path does not match the authored path")


def _validate_managed_assets_path(managed_assets_path: str, workspace_root: str) -> None:
    workspace_state = tuple(
        posixpath.join(workspace_root, name) for name in ("images", "runtime", "benchmarks", "runs")
    )
    if any(paths_overlap(managed_assets_path, path) for path in workspace_state):
        raise SlurmConfigResolutionError("managed_assets_path must not overlap package-managed workspace state")
