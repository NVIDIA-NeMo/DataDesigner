# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import ClientWorkerCase, FakeDataDesigner

import data_designer.slurm.client.execution as execution_module
from data_designer.config import AgentRolloutSeedSource, LocalFileSeedSource, ModelProvider, PartitionBlock
from data_designer.config.seed_source import SeedSource
from data_designer.slurm.client.environment import PreparedClientEnvironment
from data_designer.slurm.client.execution import ClientWorker
from data_designer.slurm.config import DataDesignerSlurmConfig
from data_designer.slurm.contracts import pretty_json
from data_designer.slurm.planning.compiler import SlurmRunCompiler
from data_designer.slurm.planning.resolution import resolve_slurm_config

pytestmark = pytest.mark.parametrize("external_run", ["hosted-only"], indirect=True)


@pytest.fixture(autouse=True)
def hosted_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "fake-provider-secret")


def prepare_shards(
    case: ClientWorkerCase,
    authored: DataDesignerSlurmConfig,
    providers: tuple[ModelProvider, ...],
    source: SeedSource,
    *,
    column: str,
    num_records: int,
    count: int,
) -> Iterator[PreparedClientEnvironment]:
    """Write a compiled multi-shard plan and yield the client environment of each shard."""
    payload = authored.model_dump(mode="json")
    payload["array_tasks"] = {"count": count}
    payload["invocation"].update(
        num_records=num_records, run_config={"buffer_size": 2}, input_bindings={"seed_path": source.path}
    )
    payload["builder"]["inline"]["data_designer"].update(
        seed_config={"source": source.model_dump(mode="json"), "sampling_strategy": "ordered"},
        columns=[{"column_type": "expression", "name": "copy", "expr": f"{{{{ {column} }}}}"}],
    )
    plan = SlurmRunCompiler.compile(
        resolve_slurm_config(
            DataDesignerSlurmConfig.model_validate(payload),
            hosted_model_providers=providers,
            selected_profile=case.plan.selected_profile,
            client_runtime=case.plan.client.runtime,
            deployment_images=(),
            dependency_lock=case.lock,
            runtime_bundle=case.plan.runtime_bundle,
            run_id=case.plan.run_id,
            package_version=case.plan.package_version,
        )
    )
    case.plan_path.write_text(plan.serialize_json())
    for shard in plan.shards:
        assert shard.input_partition is not None
        partition_path = Path(shard.input_partition.path)
        attempt_dir = partition_path.parent / "attempts" / case.prepared.attempt_id
        attempt_dir.mkdir(parents=True, exist_ok=True)
        partition_path.write_text(
            pretty_json({"record_range": shard.record_range.model_dump(mode="json"), "seed_path": source.path})
        )
        yield replace(case.prepared, shard_id=shard.shard_id, attempt_dir=attempt_dir)


def generate_shards(plan_path: Path, shards: Iterator[PreparedClientEnvironment]) -> list[str]:
    """Run every shard with Data Designer and return the generated values in shard order."""
    worker = ClientWorker(environment={})
    values: list[str] = []
    for prepared in shards:
        worker.preflight(plan_path, prepared=prepared, endpoints={}, plugins=())
        worker.run(plan_path, prepared=prepared, endpoints={}, plugins=())
        values.extend(map(str, pq.read_table(prepared.attempt_dir / "dataset/parquet-files")["copy"].to_pylist()))
    return values


@pytest.mark.parametrize(
    ("seed_size", "num_records", "count"),
    [
        pytest.param(8, 4, 1, id="single-task"),
        pytest.param(8, 4, 2, id="subset"),
        pytest.param(6, 5, 3, id="uneven-subset"),
        pytest.param(6, 10, 2, id="shard-crosses-seed-end"),
        pytest.param(3, 11, 2, id="multiple-cycles"),
        pytest.param(2, 4, 4, id="more-shards-than-rows"),
    ],
)
def test_array_task_count_preserves_ordered_seed_records(
    client_worker_case: ClientWorkerCase,
    external_run: DataDesignerSlurmConfig,
    hosted_model_providers: tuple[ModelProvider, ...],
    tmp_path: Path,
    seed_size: int,
    num_records: int,
    count: int,
) -> None:
    seed_path = tmp_path / "seed.parquet"
    pq.write_table(pa.table({"seed_id": range(seed_size)}), seed_path)
    shards = prepare_shards(
        client_worker_case,
        external_run,
        hosted_model_providers,
        LocalFileSeedSource(path=seed_path.as_posix()),
        column="seed_id",
        num_records=num_records,
        count=count,
    )

    seed_ids = generate_shards(client_worker_case.plan_path, shards)

    assert seed_ids == [str(index % seed_size) for index in range(num_records)]


def test_array_task_count_preserves_ordered_rollout_files(
    client_worker_case: ClientWorkerCase,
    external_run: DataDesignerSlurmConfig,
    hosted_model_providers: tuple[ModelProvider, ...],
    tmp_path: Path,
) -> None:
    seed_path = tmp_path / "rollouts"
    seed_path.mkdir()
    for index in range(4):
        row = {"type": "user", "sessionId": f"session-{index}", "message": {"content": "Hi"}}
        (seed_path / f"{index}.jsonl").write_text(json.dumps(row) + "\n")
    shards = prepare_shards(
        client_worker_case,
        external_run,
        hosted_model_providers,
        AgentRolloutSeedSource(path=seed_path.as_posix(), format="claude_code"),
        column="trace_id",
        num_records=2,
        count=2,
    )

    assert generate_shards(client_worker_case.plan_path, shards) == ["session-0", "session-1"]


def test_plugin_seed_sources_keep_input_partitions(
    client_worker_case: ClientWorkerCase,
    external_run: DataDesignerSlurmConfig,
    hosted_model_providers: tuple[ModelProvider, ...],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Treat the local source as a plugin, whose reader may emit many records per input.
    monkeypatch.setattr(execution_module, "_ONE_RECORD_PER_INDEX_SOURCES", ())
    seed_path = tmp_path / "seed.parquet"
    pq.write_table(pa.table({"seed_id": range(2)}), seed_path)
    shards = prepare_shards(
        client_worker_case,
        external_run,
        hosted_model_providers,
        LocalFileSeedSource(path=seed_path.as_posix()),
        column="seed_id",
        num_records=200,
        count=2,
    )
    designer = FakeDataDesigner()
    worker = ClientWorker(data_designer_factory=lambda **_: designer, environment={})

    seeds = []
    for prepared in shards:
        worker.preflight(client_worker_case.plan_path, prepared=prepared, endpoints={}, plugins=())
        seeds.append(designer.validated_builder.get_seed_config())

    assert [seed.selection_strategy for seed in seeds] == [
        PartitionBlock(index=0, num_partitions=2),
        PartitionBlock(index=1, num_partitions=2),
    ]
    assert [seed.start_offset for seed in seeds] == [0, 0]
