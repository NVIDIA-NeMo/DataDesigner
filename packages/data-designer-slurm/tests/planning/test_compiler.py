# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from data_designer.config import (
    DataDesignerConfigBuilder,
    DropColumnsProcessorConfig,
    JudgeScoreProfilerConfig,
    LLMTextColumnConfig,
    ModelConfig,
)
from data_designer.config.column_types import DataDesignerColumnType, is_plugin_column_type
from data_designer.slurm.config import (
    BuilderInput,
    DataDesignerSlurmConfig,
    InputBindings,
    SlurmProfileCatalog,
    select_profile,
)
from data_designer.slurm.config.run import BUILTIN_COLUMN_TYPES
from data_designer.slurm.contracts import compute_serialized_json_sha256
from data_designer.slurm.planning import (
    ArtifactReference,
    ResolvedDependencyLock,
    ResolvedSlurmRunPlan,
)
from data_designer.slurm.planning.compiler import SlurmRunCompiler
from data_designer.slurm.planning.errors import (
    SlurmConfigResolutionError,
    SlurmPlanCompilationError,
    SlurmPlanContractError,
)
from data_designer.slurm.planning.resolution import EffectiveDataDesignerSlurmConfig, resolve_slurm_config
from data_designer.slurm.planning.validation import validate_resolved_plan

GOLDEN_DIRECTORY = Path(__file__).parents[1] / "contracts" / "golden"


def test_planner_knows_all_builtin_column_types() -> None:
    assert BUILTIN_COLUMN_TYPES == {
        column.value for column in DataDesignerColumnType if not is_plugin_column_type(column)
    }


def _resolve_fixture(
    authored: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    expected: ResolvedSlurmRunPlan,
    **updates: object,
) -> EffectiveDataDesignerSlurmConfig:
    values = {
        "selected_profile": expected.selected_profile,
        "client_runtime": expected.client.runtime,
        "deployment_images": tuple(deployment.image for deployment in expected.deployments),
        "dependency_lock": dependency_lock,
        "runtime_bundle": expected.runtime_bundle,
        "run_id": expected.run_id,
        "package_version": expected.package_version,
        "resolved_gpus_per_node": expected.resolved_gpus_per_node,
    }
    values.update(updates)
    return resolve_slurm_config(authored, **values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("authored_fixture", "lock_fixture", "plan_fixture", "golden_name"),
    [
        ("authored_run_single", "dependency_lock_single", "single_node_plan", "single_node_plan.json"),
        ("authored_run", "dependency_lock", "multi_node_plan", "multi_node_plan.json"),
    ],
)
def test_compiler_reproduces_plan_goldens_byte_for_byte(
    request: pytest.FixtureRequest,
    authored_fixture: str,
    lock_fixture: str,
    plan_fixture: str,
    golden_name: str,
) -> None:
    authored = request.getfixturevalue(authored_fixture)
    dependency_lock = request.getfixturevalue(lock_fixture)
    expected = request.getfixturevalue(plan_fixture)
    effective = _resolve_fixture(authored, dependency_lock, expected)

    first = SlurmRunCompiler.compile(effective)
    second = SlurmRunCompiler.compile(effective)

    assert first.serialize_json() == (GOLDEN_DIRECTORY / golden_name).read_text()
    assert first.serialize_canonical_json() == second.serialize_canonical_json()
    assert first.compute_sha256() == second.compute_sha256() == expected.compute_sha256()


def test_compiler_resolves_explicit_hostname_and_default_profile_selection(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    profile_catalog: SlurmProfileCatalog,
) -> None:
    selections = (
        select_profile(profile_catalog, cluster="primary", hostnames=("lab-login-1",)),
        select_profile(profile_catalog, hostnames=("PRIMARY-LOGIN-1",)),
        select_profile(profile_catalog, hostnames=("unmatched",)),
    )

    plans = tuple(
        SlurmRunCompiler.compile(
            _resolve_fixture(
                authored_run_single,
                dependency_lock_single,
                single_node_plan,
                selected_profile=selected,
            )
        )
        for selected in selections
    )

    assert {plan.selected_profile.selection_source.value for plan in plans} == {
        "explicit",
        "hostname",
        "default",
    }
    assert all(plan.deployments[0].node_indices == (0,) for plan in plans)
    assert all(
        plan.invocation.effective_input_bindings.managed_assets_path == "/workspace/primary/managed-assets"
        for plan in plans
    )
    assert all(plan.invocation.effective_run_config["non_inference_max_parallel_workers"] == 4 for plan in plans)


def test_auto_gpu_resolution_is_explicit_and_scheduler_free(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    profile_catalog: SlurmProfileCatalog,
) -> None:
    selected = select_profile(profile_catalog, cluster="lab")
    runtime_bundle = single_node_plan.runtime_bundle.model_copy(
        update={"path": f"/workspace/lab/runtime/{single_node_plan.runtime_bundle.sha256}.tar.gz"}
    )

    with pytest.raises(SlurmConfigResolutionError, match="auto gpus_per_node"):
        _resolve_fixture(
            authored_run_single,
            dependency_lock_single,
            single_node_plan,
            selected_profile=selected,
            runtime_bundle=runtime_bundle,
            resolved_gpus_per_node=None,
        )

    plan = SlurmRunCompiler.compile(
        _resolve_fixture(
            authored_run_single,
            dependency_lock_single,
            single_node_plan,
            selected_profile=selected,
            runtime_bundle=runtime_bundle,
            resolved_gpus_per_node=8,
        )
    )

    assert plan.resolved_gpus_per_node == 8
    assert plan.submission.account == "lab"


@pytest.mark.parametrize(
    ("submission", "expected_qos"),
    [({}, "gpu-normal"), ({"qos": None}, None), ({"qos": "short"}, "short")],
    ids=["inherit", "null-clears", "override"],
)
def test_compiler_resolves_and_validates_submission_qos(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    profile_catalog: SlurmProfileCatalog,
    submission: dict[str, str | None],
    expected_qos: str | None,
) -> None:
    catalog = profile_catalog.model_dump(mode="json")
    catalog["clusters"]["primary"]["scheduler"]["qos"] = "gpu-normal"
    selected = select_profile(SlurmProfileCatalog.model_validate(catalog), cluster="primary")
    payload = authored_run_single.model_dump(mode="json")
    payload["submission"].update(submission)
    authored = DataDesignerSlurmConfig.model_validate(payload)

    plan = SlurmRunCompiler.compile(
        _resolve_fixture(authored, dependency_lock_single, single_node_plan, selected_profile=selected)
    )

    assert plan.submission.qos == expected_qos
    saved_authored = DataDesignerSlurmConfig.model_validate_json(authored.serialize_json())
    saved_plan = ResolvedSlurmRunPlan.model_validate_json(plan.serialize_json())
    assert validate_resolved_plan(saved_authored, dependency_lock_single, saved_plan) == plan
    wrong_qos = "gpu-normal" if expected_qos is None else None
    altered = plan.model_copy(update={"submission": plan.submission.model_copy(update={"qos": wrong_qos})})
    with pytest.raises(SlurmPlanContractError, match="resolved qos"):
        validate_resolved_plan(authored, dependency_lock_single, altered)


def test_compiler_preserves_explicit_compatibility_run_values(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["invocation"]["run_config"] = {
        "buffer_size": 2048,
        "disable_early_shutdown": False,
        "max_conversation_restarts": 3,
        "otel_metrics_port": 24000,
        "shutdown_error_rate": 0.25,
        "non_inference_max_parallel_workers": 7,
    }
    payload["invocation"]["input_bindings"]["managed_assets_path"] = "/workspace/explicit-assets"
    authored = DataDesignerSlurmConfig.model_validate(payload)

    effective = _resolve_fixture(authored, dependency_lock_single, single_node_plan)

    assert effective.invocation.effective_run_config["buffer_size"] == 2048
    assert effective.invocation.effective_run_config["disable_early_shutdown"] is False
    assert effective.invocation.effective_run_config["max_conversation_restarts"] == 3
    assert effective.invocation.effective_run_config["otel_metrics_port"] == 24000
    assert effective.invocation.effective_run_config["shutdown_error_rate"] == 0.25
    assert effective.invocation.effective_run_config["non_inference_max_parallel_workers"] == 7
    assert effective.invocation.effective_input_bindings.managed_assets_path == "/workspace/explicit-assets"


@pytest.mark.parametrize(
    ("run_config", "expected"),
    [({}, None), ({"keep_template_scalar_strings": False}, None), ({"keep_template_scalar_strings": True}, True)],
    ids=["unset", "explicit-false", "true"],
)
def test_compiler_leaves_out_keep_template_scalar_strings_at_its_legacy_default(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    run_config: dict[str, object],
    expected: bool | None,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["invocation"]["run_config"] = run_config
    authored = DataDesignerSlurmConfig.model_validate(payload)

    effective = _resolve_fixture(authored, dependency_lock_single, single_node_plan)
    plan = SlurmRunCompiler.compile(effective)

    assert plan.invocation.effective_run_config.get("keep_template_scalar_strings") == expected
    validate_resolved_plan(authored, dependency_lock_single, plan)


@pytest.mark.parametrize(
    ("run_config", "expected_rate", "expected_window"),
    [
        ({"shutdown_error_rate": 0.25}, 0.25, 10),
        ({"shutdown_error_window": 25}, 0.5, 25),
        ({"disable_early_shutdown": False}, 0.5, 10),
        ({"disable_early_shutdown": False, "shutdown_error_window": 25}, 0.5, 25),
    ],
)
def test_compiler_preserves_partial_early_shutdown_configuration(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    run_config: dict[str, object],
    expected_rate: float,
    expected_window: int,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["invocation"]["run_config"] = run_config
    authored = DataDesignerSlurmConfig.model_validate(payload)

    effective = _resolve_fixture(authored, dependency_lock_single, single_node_plan)

    assert effective.invocation.effective_run_config["disable_early_shutdown"] is False
    assert effective.invocation.effective_run_config["shutdown_error_rate"] == expected_rate
    assert effective.invocation.effective_run_config["shutdown_error_window"] == expected_window


def test_compiler_rejects_tensor_parallelism_that_does_not_divide_gpu_shape(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["deployments"][0]["topology"]["tensor_parallel"] = 3
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmPlanCompilationError, match="tensor_parallel"):
        SlurmRunCompiler.compile(_resolve_fixture(authored, dependency_lock_single, single_node_plan))


@pytest.mark.parametrize(
    "managed_assets_path",
    [
        "/workspace/primary",
        "/workspace/primary/images/assets",
        "/workspace/primary/runs",
    ],
)
def test_resolution_rejects_managed_assets_overlapping_workspace_state(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    managed_assets_path: str,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["invocation"]["input_bindings"]["managed_assets_path"] = managed_assets_path
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmConfigResolutionError, match="managed_assets_path"):
        _resolve_fixture(authored, dependency_lock_single, single_node_plan)


def test_compiler_rejects_direct_effective_input_resolution_bypass(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
) -> None:
    effective = _resolve_fixture(authored_run, dependency_lock, multi_node_plan)

    with pytest.raises(SlurmPlanCompilationError, match="runtime bundle"):
        SlurmRunCompiler.compile(
            effective.model_copy(
                update={
                    "runtime_bundle": ArtifactReference(path="/tmp/runtime.tar.gz", sha256="e" * 64),
                }
            )
        )

    profile = effective.selected_profile.profile.model_copy(
        update={
            "gpu_request_mode": "visible",
            "scheduler": effective.selected_profile.profile.scheduler.model_copy(update={"mem_per_gpu": "80G"}),
        }
    )
    with pytest.raises(SlurmPlanCompilationError, match="requires GRES"):
        SlurmRunCompiler.compile(
            effective.model_copy(
                update={"selected_profile": effective.selected_profile.model_copy(update={"profile": profile})}
            )
        )


def test_compiler_rejects_direct_effective_record_drift(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    effective = _resolve_fixture(authored_run_single, dependency_lock_single, single_node_plan)
    run_config = dict(effective.invocation.effective_run_config)
    run_config["jinja_rendering_engine"] = "native"

    with pytest.raises(SlurmPlanCompilationError, match="resolved invocation"):
        SlurmRunCompiler.compile(
            effective.model_copy(
                update={"invocation": effective.invocation.model_copy(update={"effective_run_config": run_config})}
            )
        )
    bindings = effective.invocation.effective_input_bindings.model_copy(
        update={"managed_assets_path": "/workspace/other-assets"}
    )
    with pytest.raises(SlurmPlanCompilationError, match="resolved invocation"):
        SlurmRunCompiler.compile(
            effective.model_copy(
                update={"invocation": effective.invocation.model_copy(update={"effective_input_bindings": bindings})}
            )
        )


def test_compiler_rejects_model_alias_missing_from_builder(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["model_configs"][0]["alias"] = "other"
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmPlanCompilationError, match="exactly cover"):
        SlurmRunCompiler.compile(_resolve_fixture(authored, dependency_lock_single, single_node_plan))


@pytest.mark.parametrize("sourced", [False, True], ids=["inline", "sourced"])
def test_compiler_rejects_builder_model_alias_without_deployment(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    sourced: bool,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["model_configs"].append(
        {"alias": "undeployed", "model": "example/undeployed", "provider": "openai"}
    )
    builder_payload = None
    if sourced:
        builder_payload = payload["builder"]["inline"]
        payload["builder"] = {"source": "builder.json"}
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmPlanCompilationError, match="exactly cover"):
        SlurmRunCompiler.compile(
            _resolve_fixture(
                authored,
                dependency_lock_single,
                single_node_plan,
                builder_payload=builder_payload,
            )
        )


def test_compiler_rejects_inline_builder_identity_drift(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    effective = _resolve_fixture(authored_run_single, dependency_lock_single, single_node_plan)

    with pytest.raises(SlurmPlanCompilationError, match="builder digest"):
        SlurmRunCompiler.compile(
            effective.model_copy(update={"builder": effective.builder.model_copy(update={"content_sha256": "a" * 64})})
        )

    payload = authored_run_single.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["model_configs"].append(
        {"alias": "undeployed", "model": "example/undeployed", "provider": "openai"}
    )
    authored = DataDesignerSlurmConfig.model_validate(payload)
    effective = _resolve_fixture(authored, dependency_lock_single, single_node_plan)
    forged_builder = effective.builder.model_copy(update={"model_aliases": ("generator",)})

    with pytest.raises(SlurmPlanCompilationError, match="model aliases"):
        SlurmRunCompiler.compile(effective.model_copy(update={"builder": forged_builder}))


def test_compiler_rejects_resolved_image_identity_drift(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    effective = _resolve_fixture(authored_run_single, dependency_lock_single, single_node_plan)
    deployment_images = (
        effective.deployment_images[0].model_copy(update={"sha256": "a" * 64}),
        *effective.deployment_images[1:],
    )
    with pytest.raises(SlurmPlanCompilationError, match="inspection record"):
        SlurmRunCompiler.compile(effective.model_copy(update={"deployment_images": deployment_images}))


@pytest.mark.parametrize("invalid_field", ["client_runtime", "runtime_bundle"])
def test_compiler_revalidates_nested_effective_contracts(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    invalid_field: str,
) -> None:
    effective = _resolve_fixture(authored_run_single, dependency_lock_single, single_node_plan)
    if invalid_field == "client_runtime":
        invalid_value = effective.client_runtime.model_copy(update={"python_executable": "relative/python"})
    else:
        invalid_value = effective.runtime_bundle.model_copy(
            update={"path": f"/workspace/primary/runtime/../{effective.runtime_bundle.sha256}.tar.gz"}
        )

    with pytest.raises(SlurmPlanCompilationError, match="failed validation"):
        SlurmRunCompiler.compile(effective.model_copy(update={invalid_field: invalid_value}))


def test_compiler_rejects_otel_collision_before_runtime(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["invocation"]["run_config"] = {"otel_metrics_port": 17000}
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmPlanCompilationError, match="OTEL"):
        SlurmRunCompiler.compile(_resolve_fixture(authored, dependency_lock_single, single_node_plan))


def test_sharded_seed_inputs_have_stable_ranges_and_partition_digests(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
) -> None:
    invocation = authored_run.invocation.model_copy(
        update={"input_bindings": InputBindings(seed_path="/datasets/seed.parquet")}
    )
    authored = authored_run.model_copy(update={"invocation": invocation})

    first = SlurmRunCompiler.compile(_resolve_fixture(authored, dependency_lock, multi_node_plan))
    second = SlurmRunCompiler.compile(_resolve_fixture(authored, dependency_lock, multi_node_plan))

    assert [(shard.record_range.start_index, shard.record_range.end_index_exclusive) for shard in first.shards] == [
        (0, 50),
        (50, 100),
    ]
    assert all(shard.input_partition is not None for shard in first.shards)
    for shard in first.shards:
        assert shard.input_partition is not None
        assert shard.input_partition.sha256 == compute_serialized_json_sha256(
            {
                "record_range": shard.record_range.model_dump(mode="json"),
                "seed_path": "/datasets/seed.parquet",
            }
        )
    assert first.shards == second.shards


def test_uneven_shards_assign_remainder_to_the_final_task(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
) -> None:
    authored = authored_run.model_copy(update={"array_tasks": authored_run.array_tasks.model_copy(update={"count": 3})})

    plan = SlurmRunCompiler.compile(_resolve_fixture(authored, dependency_lock, multi_node_plan))

    assert tuple((shard.record_range.start_index, shard.record_range.end_index_exclusive) for shard in plan.shards) == (
        (0, 33),
        (33, 66),
        (66, 100),
    )


@pytest.mark.parametrize(
    ("builder_update", "message"),
    [
        (
            {
                "seed_config": {
                    "sampling_strategy": "shuffle",
                    "source": {"path": "/datasets/seed.parquet", "seed_type": "local"},
                }
            },
            "shuffled seed",
        ),
        (
            {
                "seed_config": {
                    "sampling_strategy": "ordered",
                    "source": {"path": "/datasets/seed.parquet", "seed_type": "local"},
                }
            },
            "seed_path",
        ),
        (
            {
                "seed_config": {
                    "sampling_strategy": "ordered",
                    "selection_strategy": {"start": 0, "end": 9},
                    "source": {"path": "/datasets/seed.parquet", "seed_type": "local"},
                }
            },
            "selection strategies",
        ),
        (
            {
                "columns": [
                    {
                        "column_type": "image",
                        "model_alias": "generator",
                        "name": "picture",
                        "prompt": "an image",
                    }
                ]
            },
            "media output",
        ),
    ],
)
def test_resolution_rejects_unshardable_big_iron_fields(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
    builder_update: dict[str, object],
    message: str,
) -> None:
    payload = authored_run.model_dump(mode="json")
    payload["array_tasks"]["shardable_plugin_column_types"] = ["example-plugin"]
    payload["builder"]["inline"]["data_designer"].update(builder_update)
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmConfigResolutionError, match=message):
        _resolve_fixture(authored, dependency_lock, multi_node_plan)


@pytest.mark.parametrize("field", ["processors", "profilers"])
def test_resolution_rejects_real_global_builder_configs(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
    field: str,
) -> None:
    builder = DataDesignerConfigBuilder(
        model_configs=[ModelConfig(alias="generator", model="example/generator", provider="openai")]
    )
    builder.add_column(LLMTextColumnConfig(name="generated", prompt="hello", model_alias="generator"))
    if field == "processors":
        builder.add_processor(DropColumnsProcessorConfig(name="global", column_names=["generated"]))
    else:
        builder.add_profiler(JudgeScoreProfilerConfig(model_alias="generator"))
    data_designer = builder.get_builder_config().to_dict()["data_designer"]
    payload = authored_run.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"][field] = data_designer[field]
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmConfigResolutionError, match=field):
        _resolve_fixture(authored, dependency_lock, multi_node_plan)


@pytest.mark.parametrize("sourced", [False, True], ids=["inline", "sourced"])
@pytest.mark.parametrize(
    ("column", "message"),
    [
        ({"column_type": "future-column", "name": "future"}, "unknown column semantics"),
        ({"column_type": "fake-slurm-column", "name": "plugin"}, "plugin"),
        ({"column_type": "custom", "generator_function": "generate", "name": "custom"}, "custom"),
        (
            {
                "column_type": "validation",
                "name": "validate",
                "target_columns": ["generated"],
                "validator_params": {
                    "validation_function": "validate",
                    "validator_type": "local_callable",
                },
                "validator_type": "local_callable",
            },
            "local callable",
        ),
    ],
)
def test_resolution_rejects_unportable_multi_shard_columns(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
    sourced: bool,
    column: dict[str, object],
    message: str,
) -> None:
    payload = authored_run.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["columns"] = [column]
    builder_payload = None
    if sourced:
        builder_payload = payload["builder"]["inline"]
        payload["builder"] = {"source": "builder.json"}
    authored = DataDesignerSlurmConfig.model_validate(payload)

    with pytest.raises(SlurmConfigResolutionError, match=message):
        _resolve_fixture(
            authored,
            dependency_lock,
            multi_node_plan,
            builder_payload=builder_payload,
        )


@pytest.mark.parametrize("sourced", [False, True], ids=["inline", "sourced"])
def test_multi_shard_requires_opt_in_for_each_plugin_type(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
    sourced: bool,
) -> None:
    payload = authored_run.model_dump(mode="json")
    builder = payload["builder"]["inline"]
    builder["data_designer"]["columns"] = [
        {"column_type": "generate-example", "name": "example"},
        {"column_type": "score-example", "name": "score"},
    ]
    if sourced:
        payload["builder"] = {"source": "builder.json"}
    plugin_types = ["generate-example"]
    payload["array_tasks"]["shardable_plugin_column_types"] = plugin_types
    authored = DataDesignerSlurmConfig.model_validate(payload)
    with pytest.raises(SlurmConfigResolutionError, match="array_tasks.shardable_plugin_column_types"):
        _resolve_fixture(authored, dependency_lock, multi_node_plan, builder_payload=builder if sourced else None)

    plugin_types.append("score-example")
    authored = DataDesignerSlurmConfig.model_validate(payload)
    effective = _resolve_fixture(
        authored, dependency_lock, multi_node_plan, builder_payload=builder if sourced else None
    )
    plan = SlurmRunCompiler.compile(effective)
    assert plan.array_tasks.shardable_plugin_column_types == plugin_types
    assert "normalize_plugin_outputs" not in plan.invocation.effective_run_config
    assert len(plan.shards) == 2

    plugin_types.append("unused")
    authored = DataDesignerSlurmConfig.model_validate(payload)
    with pytest.raises(SlurmConfigResolutionError, match="unused column types"):
        _resolve_fixture(authored, dependency_lock, multi_node_plan, builder_payload=builder if sourced else None)


def test_sharded_seed_binding_may_override_authored_source(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
) -> None:
    payload = authored_run.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["seed_config"] = {
        "sampling_strategy": "ordered",
        "source": {"path": "/datasets/original.parquet", "seed_type": "local"},
    }
    payload["invocation"]["input_bindings"]["seed_path"] = "/datasets/override.parquet"
    authored = DataDesignerSlurmConfig.model_validate(payload)

    plan = SlurmRunCompiler.compile(_resolve_fixture(authored, dependency_lock, multi_node_plan))

    assert all(shard.input_partition is not None for shard in plan.shards)


def test_single_shard_allows_non_collectable_big_iron_fields(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"].update(
        {
            "columns": [
                {
                    "column_type": "image",
                    "model_alias": "generator",
                    "name": "picture",
                    "prompt": "an image",
                }
            ],
            "seed_config": {
                "sampling_strategy": "shuffle",
                "source": {"path": "/datasets/seed.parquet", "seed_type": "local"},
            },
        }
    )
    authored = DataDesignerSlurmConfig.model_validate(payload)

    plan = SlurmRunCompiler.compile(_resolve_fixture(authored, dependency_lock_single, single_node_plan))

    assert plan.array_tasks.count == 1


@pytest.mark.parametrize("sourced", [False, True], ids=["inline", "sourced"])
def test_single_shard_defers_opaque_plugin_aliases_to_client_preflight(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    sourced: bool,
) -> None:
    payload = authored_run_single.model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["columns"] = [
        {
            "column_type": "plugin-column",
            "fallback_model_alias": None,
            "name": "plugin",
        }
    ]
    builder_payload = None
    if sourced:
        builder_payload = payload["builder"]["inline"]
        payload["builder"] = {"source": "builder.json"}
    authored = DataDesignerSlurmConfig.model_validate(payload)

    plan = SlurmRunCompiler.compile(
        _resolve_fixture(
            authored,
            dependency_lock_single,
            single_node_plan,
            builder_payload=builder_payload,
        )
    )

    assert plan.builder.model_aliases == ("generator",)


def test_sourced_builder_is_resolved_to_one_digest_bound_run_input(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    builder_payload = authored_run_single.model_dump(mode="json")["builder"]["inline"]
    assert isinstance(builder_payload, dict)
    authored = authored_run_single.model_copy(update={"builder": BuilderInput(source="builder.json")})

    plan = SlurmRunCompiler.compile(
        _resolve_fixture(
            authored,
            dependency_lock_single,
            single_node_plan,
            builder_payload=builder_payload,
        )
    )

    assert plan.builder.authored_source == "builder.json"
    assert plan.builder.source is not None
    assert plan.builder.source.path == "/workspace/primary/runs/run-single/builder-config.json"
    assert plan.builder.content_sha256 == plan.builder.source.sha256


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("bytes", "builder digest"),
        ("aliases", "model aliases"),
    ],
)
def test_compiler_rejects_sourced_builder_payload_identity_drift(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    mutation: str,
    message: str,
) -> None:
    builder_payload = authored_run_single.model_dump(mode="json")["builder"]["inline"]
    authored = authored_run_single.model_copy(update={"builder": BuilderInput(source="builder.json")})
    effective = _resolve_fixture(
        authored,
        dependency_lock_single,
        single_node_plan,
        builder_payload=builder_payload,
    )
    drifted_payload = deepcopy(builder_payload)
    if mutation == "bytes":
        drifted_payload["library_version"] = "drifted"
    else:
        drifted_payload["data_designer"]["model_configs"][0]["alias"] = "drifted"
    drifted = effective.model_copy(update={"builder_payload": drifted_payload})

    with pytest.raises(SlurmPlanContractError, match=message):
        SlurmRunCompiler.compile(drifted)


def test_resolution_rejects_secret_values_in_sourced_builder_payload(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    builder_payload = authored_run_single.model_dump(mode="json")["builder"]["inline"]
    secret = "super-secret-token"
    builder_payload["data_designer"]["api_key"] = secret
    authored = authored_run_single.model_copy(update={"builder": BuilderInput(source="builder.json")})

    with pytest.raises(SlurmConfigResolutionError, match="failed validation") as error:
        _resolve_fixture(
            authored,
            dependency_lock_single,
            single_node_plan,
            builder_payload=builder_payload,
        )

    assert secret not in str(error.value)
    assert error.value.__cause__ is None


def test_resolution_rejects_dependency_identity_mismatch(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    wrong_lock = dependency_lock_single.model_copy(update={"client_runtime_sha256": "a" * 64})

    with pytest.raises(SlurmConfigResolutionError, match="client runtime"):
        _resolve_fixture(authored_run_single, wrong_lock, single_node_plan)


@pytest.mark.parametrize(
    "runtime_path",
    [
        "/tmp/" + "e" * 64 + ".tar.gz",
        "/workspace/primary/runtime/runtime.tar.gz",
        "/workspace/primary/runtime/" + "e" * 64 + ".tgz",
    ],
)
def test_resolution_rejects_invalid_runtime_bundle_paths(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
    runtime_path: str,
) -> None:
    wrong_runtime = ArtifactReference(path=runtime_path, sha256="e" * 64)

    with pytest.raises(SlurmConfigResolutionError, match="runtime bundle"):
        _resolve_fixture(
            authored_run_single,
            dependency_lock_single,
            single_node_plan,
            runtime_bundle=wrong_runtime,
        )


def test_plan_contains_secret_references_without_credentials(
    authored_run: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    multi_node_plan: ResolvedSlurmRunPlan,
) -> None:
    plan = SlurmRunCompiler.compile(_resolve_fixture(authored_run, dependency_lock, multi_node_plan))
    serialized = plan.serialize_json()

    assert "PACKAGE_INDEX_TOKEN" in serialized
    assert "HF_TOKEN" in serialized
    assert "secret-value" not in serialized
