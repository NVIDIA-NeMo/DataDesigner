# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import pytest

from data_designer.slurm.config import DataDesignerSlurmConfig
from data_designer.slurm.planning import ResolvedDependencyLock, ResolvedSlurmRunPlan
from data_designer.slurm.planning.errors import SlurmConfigResolutionError
from data_designer.slurm.planning.resolution import EffectiveDataDesignerSlurmConfig, resolve_slurm_config


def _authored_with_columns(
    authored_run_single: DataDesignerSlurmConfig, columns: list[dict[str, Any]]
) -> DataDesignerSlurmConfig:
    payload = authored_run_single.model_dump(mode="json")
    payload["array_tasks"]["count"] = 2
    payload["builder"]["inline"]["data_designer"]["columns"] = columns
    return DataDesignerSlurmConfig.model_validate(payload)


def _resolve(
    authored: DataDesignerSlurmConfig,
    dependency_lock: ResolvedDependencyLock,
    expected: ResolvedSlurmRunPlan,
) -> EffectiveDataDesignerSlurmConfig:
    return resolve_slurm_config(
        authored,
        selected_profile=expected.selected_profile,
        client_runtime=expected.client.runtime,
        deployment_images=tuple(deployment.image for deployment in expected.deployments),
        dependency_lock=dependency_lock,
        runtime_bundle=expected.runtime_bundle,
        run_id=expected.run_id,
        package_version=expected.package_version,
        resolved_gpus_per_node=expected.resolved_gpus_per_node,
    )


def test_multi_shard_accepts_pool_choice_with_json_storage(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    authored = _authored_with_columns(
        authored_run_single,
        [{"name": "picked", "column_type": "pool-choice", "source_column": "pool"}],
    )

    resolved = _resolve(authored, dependency_lock_single, single_node_plan)

    assert resolved.authored.array_tasks.count == 2


def test_multi_shard_rejects_pool_choice_with_native_storage(
    authored_run_single: DataDesignerSlurmConfig,
    dependency_lock_single: ResolvedDependencyLock,
    single_node_plan: ResolvedSlurmRunPlan,
) -> None:
    authored = _authored_with_columns(
        authored_run_single,
        [
            {
                "name": "picked",
                "column_type": "pool-choice",
                "source_column": "pool",
                "storage_encoding": None,
            }
        ],
    )

    with pytest.raises(SlurmConfigResolutionError, match="native storage for pool-choice"):
        _resolve(authored, dependency_lock_single, single_node_plan)
