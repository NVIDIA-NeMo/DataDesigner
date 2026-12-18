# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import FakeClientStepBuilder, FakePreflight, FakeStateStore, RuntimeCase, relocate_plan
from slurm_test_fakes import FakeClock

import data_designer.lazy_heavy_imports as lazy
from data_designer.slurm.client import ClientOutcome, ClientResult
from data_designer.slurm.config import DataDesignerSlurmConfig
from data_designer.slurm.contracts import ArtifactReference
from data_designer.slurm.planning import ResolvedSlurmRunPlan
from data_designer.slurm.runtime.controller import OneNodeAllocationController
from data_designer.slurm.runtime.errors import SlurmRuntimeError, SlurmRuntimeErrorCode
from data_designer.slurm.runtime.models import RuntimeStep, RuntimeStepRole
from data_designer.slurm.runtime.signals import TerminationSignalCoordinator
from data_designer.slurm.runtime.supervisor import StepSupervisor
from data_designer.slurm.state import (
    AttemptLifecycleState,
    AttemptReadiness,
    AttemptTerminalClassification,
    CandidateOutcome,
    CandidateOutputFile,
    CandidateOutputManifest,
    DeploymentReadiness,
    EndpointPublicationState,
    ReadinessState,
    RetryPlan,
    RetryShard,
    RunManifest,
    ShardManifest,
    SlurmStateWriter,
)
from data_designer.slurm.state.artifacts import compute_candidate_schema_digest

_ALLOCATION_ENVIRONMENT = {"SLURM_JOB_GPUS": "0"}


def test_independent_controller_rejects_shared_plan_before_startup(
    runtime_case: RuntimeCase,
    shared_node_plan: ResolvedSlurmRunPlan,
) -> None:
    plan = relocate_plan(shared_node_plan, runtime_case.workspace)
    context = replace(runtime_case.context, plan=plan, shard=plan.shards[0])
    clock = FakeClock(runtime_case.created_at)
    runner = _FakeRunner()
    with pytest.raises(SlurmRuntimeError, match="coordinated"):
        OneNodeAllocationController(
            context,
            runtime_proxy_path=context.attempt_directory / "runtime/proxy.py",
            state=FakeStateStore(context.attempt),
            supervisor=_supervisor(runner, clock),
            preflight=FakePreflight(),
            client_steps=FakeClientStepBuilder(),
            prober=_FakeProber(ready=True, clock=clock),
            clock=clock,
            environment=_ALLOCATION_ENVIRONMENT,
        )
    assert not runner.steps


@dataclass(slots=True)
class _FakeProcess:
    pid: int
    returncode: int | None
    fail_terminate: bool = False
    remain_running: bool = False
    terminate_calls: int = 0
    kill_calls: int = 0

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1
        if self.fail_terminate:
            raise OSError("injected termination failure")
        if not self.remain_running:
            self.returncode = -15

    def kill(self) -> None:
        self.kill_calls += 1
        if not self.remain_running:
            self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        if self.returncode is None:
            raise TimeoutError
        return self.returncode


class _FakeRunner:
    def __init__(
        self,
        *,
        generation_hook: Callable[[], None] | None = None,
        server_returncode: int | None = None,
        failed_role: RuntimeStepRole | None = None,
        fail_cleanup: bool = False,
        incomplete_cleanup: bool = False,
    ) -> None:
        self.generation_hook = generation_hook
        self.server_returncode = server_returncode
        self.failed_role = failed_role
        self.fail_cleanup = fail_cleanup
        self.incomplete_cleanup = incomplete_cleanup
        self.steps: list[RuntimeStep] = []
        self.processes: list[_FakeProcess] = []

    def start(self, step: RuntimeStep) -> _FakeProcess:
        self.steps.append(step)
        if step.role is RuntimeStepRole.CLIENT and self.generation_hook is not None:
            self.generation_hook()
        is_managed_service = step.role in {RuntimeStepRole.SERVER, RuntimeStepRole.ENDPOINT}
        if step.role is self.failed_role:
            returncode = 23
        elif step.role is RuntimeStepRole.SERVER:
            returncode = self.server_returncode
        else:
            returncode = None if is_managed_service else 0
        process = _FakeProcess(
            pid=1000 + len(self.processes),
            returncode=returncode,
            fail_terminate=self.fail_cleanup and is_managed_service,
            remain_running=self.incomplete_cleanup and is_managed_service,
        )
        self.processes.append(process)
        return process


class _FakeProber:
    def __init__(self, *, ready: bool, clock: FakeClock, advance_on_failure: float = 0) -> None:
        self.ready = ready
        self.clock = clock
        self.advance_on_failure = advance_on_failure
        self.calls = 0

    def is_ready(self, host: str, port: int, path: str, *, timeout_seconds: float) -> bool:
        del host, port, path, timeout_seconds
        self.calls += 1
        if not self.ready and self.advance_on_failure:
            self.clock.advance(self.advance_on_failure)
        return self.ready


@dataclass(slots=True)
class _RestartAwarePreflight:
    state: FakeStateStore

    def verify(self, context: object, environment: object) -> None:
        del context, environment
        assert self.state.readiness[-1].state is ReadinessState.RESTARTING


def _supervisor(
    runner: _FakeRunner,
    clock: FakeClock,
    *,
    poll_interval_seconds: float = 0.1,
    termination_grace_seconds: float = 10.0,
) -> StepSupervisor:
    return StepSupervisor(
        runner,
        signals=TerminationSignalCoordinator(),
        clock=clock,
        poll_interval_seconds=poll_interval_seconds,
        termination_grace_seconds=termination_grace_seconds,
    )


@pytest.mark.parametrize("external_run", ("hosted-only",), indirect=True)
def test_controller_finishes_hosted_only_run_without_serving_steps(
    runtime_case: RuntimeCase,
    external_plan: ResolvedSlurmRunPlan,
) -> None:
    plan = relocate_plan(external_plan, runtime_case.workspace)
    attempt = runtime_case.context.attempt.model_copy(
        update={
            "resolved_plan": ArtifactReference(
                path=runtime_case.context.attempt.resolved_plan.path,
                sha256=plan.compute_sha256(),
            ),
        }
    )
    context = replace(runtime_case.context, plan=plan, shard=plan.shards[0], attempt=attempt)
    case = replace(runtime_case, context=context)
    clock = FakeClock(case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(context.attempt)
    runner = _FakeRunner(generation_hook=lambda: _write_complete_result(case, clock))
    controller = OneNodeAllocationController(
        context,
        runtime_proxy_path=context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment={},
    )
    result = controller.run()
    assert result.state is AttemptLifecycleState.SUCCEEDED
    assert [step.role for step in runner.steps] == [RuntimeStepRole.CLIENT_PREFLIGHT, RuntimeStepRole.CLIENT]
    assert all(not snapshot.deployments for snapshot in state.readiness)
    assert state.winners[0].attempt_id == result.attempt_id


def test_controller_runs_preflight_servers_endpoint_client_and_cleanup(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)

    def write_result_under_dataset_lease() -> None:
        assert state.dataset_workspace_lease_active
        _write_complete_result(runtime_case, clock)

    runner = _FakeRunner(generation_hook=write_result_under_dataset_lease)
    supervisor = _supervisor(runner, clock, poll_interval_seconds=0.1)
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=supervisor,
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    result = controller.run()

    assert result.state is AttemptLifecycleState.SUCCEEDED
    assert result.terminal_classification is AttemptTerminalClassification.SUCCEEDED
    assert result.candidate_output is not None
    assert state.dataset_workspace_modes == ["never"]
    assert not state.dataset_workspace_lease_active
    assert state.winners[0].attempt_id == result.attempt_id
    assert [step.role for step in runner.steps] == [
        RuntimeStepRole.CLIENT_PREFLIGHT,
        RuntimeStepRole.SERVER,
        RuntimeStepRole.ENDPOINT,
        RuntimeStepRole.CLIENT,
    ]
    assert [item.state for item in state.readiness][0] is ReadinessState.PENDING
    assert ReadinessState.READY in [item.state for item in state.readiness]
    assert state.readiness[-1].state is ReadinessState.STOPPED
    assert state.readiness[-1].deployments[0].endpoint_publication is EndpointPublicationState.PUBLISHED
    assert state.readiness[-1].deployments[0].last_probe is not None
    assert state.readiness[-1].deployments[0].last_probe.reason_code == "endpoint_ready"
    assert state.readiness[0].started_at is not None
    assert {item.started_at for item in state.readiness} == {state.readiness[0].started_at}
    assert all(process.poll() is not None for process in runner.processes)
    assert {step.stdout_path.parent.name for step in runner.steps} == {"execution-00000001"}


def test_controller_publishes_result_before_success_with_real_state_writer(
    runtime_case: RuntimeCase,
    authored_run_single: DataDesignerSlurmConfig,
) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = _initialize_real_state(runtime_case, authored_run_single)
    runner = _FakeRunner(generation_hook=lambda: _write_complete_result(runtime_case, clock))
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    result = controller.run()

    persisted = state.load_attempt(result.shard_id, result.attempt_id)
    assert persisted == result
    assert persisted.state is AttemptLifecycleState.SUCCEEDED
    assert persisted.candidate_output is not None
    assert state.load_winner(result.shard_id).attempt_id == result.attempt_id


def test_winner_finalization_failure_leaves_controller_attempt_retryable(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)

    class FailingState(FakeStateStore):
        def finalize_winner(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("injected finalization failure")

    state = FailingState(runtime_case.context.attempt)
    runner = _FakeRunner(generation_hook=lambda: _write_complete_result(runtime_case, clock))
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="allocation runtime failed"):
        controller.run()

    assert state.attempt.state is AttemptLifecycleState.FAILED
    assert state.attempt.candidate_output is not None
    assert state.winners == []


@pytest.mark.parametrize("automatic, resumed", [(False, False), (False, True), (True, False), (True, True)])
def test_controller_binds_retry_resume_mode_to_client_and_workspace(
    runtime_case: RuntimeCase, automatic: bool, resumed: bool
) -> None:
    context = runtime_case.context
    payload = context.plan.model_dump()
    payload["invocation"]["authored"]["resume"] = "if_possible"
    plan = ResolvedSlurmRunPlan.model_validate(payload)
    reference = context.attempt.resolved_plan.model_copy(update={"sha256": plan.compute_sha256()})
    attempt = context.attempt.model_copy(update={"resolved_plan": reference})
    context = replace(context, plan=plan, attempt=attempt)
    runtime_case = replace(runtime_case, context=context)
    retry = RetryPlan(
        schema_version=1,
        retry_id="retry-0001",
        run_id=context.plan.run_id,
        created_at=runtime_case.created_at,
        resolved_plan=context.attempt.resolved_plan,
        planned_shards=(
            RetryShard(
                shard_id=context.shard.shard_id,
                attempt_id=context.attempt.attempt_id,
                attempt_ordinal=context.attempt.attempt_ordinal,
                array_task_index=context.shard.array_task_index,
            ),
        ),
        effective_resume_mode="never",
        checkpoint_fresh_retry=automatic,
    )
    retry_context = replace(context, retry_plan=retry)
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(context.attempt)
    runner = _FakeRunner(generation_hook=lambda: _write_complete_result(runtime_case, clock, resumed=resumed))
    client_steps = FakeClientStepBuilder()
    controller = OneNodeAllocationController(
        retry_context,
        runtime_proxy_path=context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=client_steps,
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    if resumed and not automatic:
        with pytest.raises(SlurmRuntimeError, match="effective resume mode"):
            controller.run()
    else:
        assert controller.run().state is AttemptLifecycleState.SUCCEEDED
    assert client_steps.retry_resume_modes == [None if automatic else "never"] * 2
    assert state.dataset_workspace_modes == ["if_possible" if automatic else "never"]


def test_preflight_failure_starts_no_process_and_fails_attempt(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner()
    failure = SlurmRuntimeError(SlurmRuntimeErrorCode.PREFLIGHT_FAILED, "injected preflight failure")
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(failure),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="injected preflight failure") as raised:
        controller.run()

    assert raised.value.__cause__ is None
    assert runner.steps == []
    assert state.readiness == []
    assert state.attempt.state is AttemptLifecycleState.FAILED


@pytest.mark.parametrize(
    ("persisted_state", "ready_backends", "endpoint_publication"),
    (
        (ReadinessState.STARTING, 0, EndpointPublicationState.PENDING),
        (ReadinessState.READY, 1, EndpointPublicationState.PUBLISHED),
    ),
)
def test_requeued_running_attempt_publishes_restart_epoch_and_uses_fresh_logs(
    runtime_case: RuntimeCase,
    persisted_state: ReadinessState,
    ready_backends: int,
    endpoint_publication: EndpointPublicationState,
) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    running_attempt = runtime_case.context.attempt.__class__.model_validate(
        runtime_case.context.attempt.model_dump(mode="python")
        | {
            "state": AttemptLifecycleState.RUNNING,
            "updated_at": runtime_case.created_at + timedelta(seconds=2),
        }
    )
    context = replace(runtime_case.context, attempt=running_attempt)
    persisted_readiness = AttemptReadiness(
        schema_version=1,
        run_id=running_attempt.run_id,
        shard_id=running_attempt.shard_id,
        attempt_id=running_attempt.attempt_id,
        revision=7,
        updated_at=runtime_case.created_at + timedelta(seconds=3),
        state=persisted_state,
        deployments=(
            DeploymentReadiness(
                deployment_id=context.plan.deployments[0].deployment_id,
                model_alias=context.plan.deployments[0].authored.model_alias,
                state=persisted_state,
                expected_backends=context.plan.deployments[0].topology.replica_count,
                ready_backends=ready_backends,
                endpoint_publication=endpoint_publication,
            ),
        ),
    )
    state = FakeStateStore(running_attempt, readiness=[persisted_readiness])
    restarted_case = replace(runtime_case, context=context)
    runner = _FakeRunner(generation_hook=lambda: _write_complete_result(restarted_case, clock))
    controller = OneNodeAllocationController(
        context,
        runtime_proxy_path=context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=_RestartAwarePreflight(state),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    result = controller.run()

    assert result.state is AttemptLifecycleState.SUCCEEDED
    assert state.readiness[1].revision == 8
    assert state.readiness[1].state is ReadinessState.RESTARTING
    assert state.readiness[1].deployments[0].state is ReadinessState.RESTARTING
    assert state.readiness[1].deployments[0].ready_backends == 0
    assert state.readiness[1].deployments[0].endpoint_publication is EndpointPublicationState.PENDING
    assert state.readiness[-1].state is ReadinessState.STOPPED
    assert [step.role for step in runner.steps] == [
        RuntimeStepRole.CLIENT_PREFLIGHT,
        RuntimeStepRole.SERVER,
        RuntimeStepRole.ENDPOINT,
        RuntimeStepRole.CLIENT,
    ]
    assert {step.stdout_path.parent.name for step in runner.steps} == {"execution-00000008"}


def test_required_server_exit_fails_and_cleans_partial_start(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner(server_returncode=17)
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="required runtime step"):
        controller.run()

    assert state.attempt.state is AttemptLifecycleState.FAILED
    assert ReadinessState.FAILED in [item.state for item in state.readiness]
    assert state.readiness[-1].state is ReadinessState.STOPPED


def test_interrupted_failed_readiness_write_cannot_bypass_cleanup(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)

    class InterruptingState(FakeStateStore):
        def write_readiness(self, readiness: AttemptReadiness) -> AttemptReadiness:
            if readiness.state is ReadinessState.FAILED:
                raise KeyboardInterrupt("injected readiness interruption")
            return super().write_readiness(readiness)

    state = InterruptingState(runtime_case.context.attempt)
    runner = _FakeRunner(server_returncode=17)
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="required runtime step") as raised:
        controller.run()

    assert any("failed readiness could not be persisted: KeyboardInterrupt" in note for note in raised.value.__notes__)
    assert all(process.poll() is not None for process in runner.processes)
    assert state.attempt.state is AttemptLifecycleState.FAILED


def test_readiness_timeout_fails_and_terminates_server(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner()
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=False, clock=clock, advance_on_failure=10_000),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="readiness timed out"):
        controller.run()

    server = next(
        process
        for step, process in zip(runner.steps, runner.processes, strict=True)
        if step.role is RuntimeStepRole.SERVER
    )
    assert server.terminate_calls == 1
    assert server.poll() == -15
    assert state.attempt.state is AttemptLifecycleState.FAILED


@pytest.mark.parametrize(
    "failed_role",
    (RuntimeStepRole.CLIENT_PREFLIGHT, RuntimeStepRole.ENDPOINT, RuntimeStepRole.CLIENT),
)
def test_managed_step_failure_fails_attempt_and_cleans_started_services(
    runtime_case: RuntimeCase,
    failed_role: RuntimeStepRole,
) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner(failed_role=failed_role)
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="status 23"):
        controller.run()

    assert state.attempt.state is AttemptLifecycleState.FAILED
    assert state.readiness[-1].state is ReadinessState.STOPPED
    services = (
        process
        for step, process in zip(runner.steps, runner.processes, strict=True)
        if step.role in {RuntimeStepRole.SERVER, RuntimeStepRole.ENDPOINT}
    )
    assert all(process.poll() is not None for process in services)


def test_cleanup_failure_prevents_false_success(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner(
        generation_hook=lambda: _write_complete_result(runtime_case, clock),
        fail_cleanup=True,
    )
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(
            runner,
            clock,
            poll_interval_seconds=1,
            termination_grace_seconds=1,
        ),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="cleanup failed"):
        controller.run()

    assert state.attempt.state is AttemptLifecycleState.FAILED
    assert state.attempt.candidate_output is not None
    assert all(process.poll() is not None for process in runner.processes)


def test_cleanup_failure_is_retained_as_a_note_on_the_primary_failure(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner(failed_role=RuntimeStepRole.CLIENT, fail_cleanup=True)
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(
            runner,
            clock,
            poll_interval_seconds=1,
            termination_grace_seconds=1,
        ),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="status 23") as raised:
        controller.run()

    assert any("cleanup also failed" in note for note in raised.value.__notes__)
    assert state.attempt.state is AttemptLifecycleState.FAILED


def test_incomplete_cleanup_does_not_publish_stopped_readiness(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner(
        generation_hook=lambda: _write_complete_result(runtime_case, clock),
        incomplete_cleanup=True,
    )
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(
            runner,
            clock,
            poll_interval_seconds=1,
            termination_grace_seconds=1,
        ),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="cleanup failed"):
        controller.run()

    assert state.attempt.state is AttemptLifecycleState.FAILED
    assert state.readiness[-1].state is ReadinessState.FAILED
    assert ReadinessState.STOPPED not in {readiness.state for readiness in state.readiness}


def test_future_client_timestamp_cannot_push_persisted_state_clock_forward(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)

    def write_future_result() -> None:
        _write_complete_result(runtime_case, clock)
        clock.current_time -= timedelta(milliseconds=500)

    runner = _FakeRunner(generation_hook=write_future_result)
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="later than the allocation clock"):
        controller.run()

    assert state.attempt.state is AttemptLifecycleState.FAILED


def test_partial_client_result_requires_candidate_manifest(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner(generation_hook=lambda: _write_partial_result(runtime_case, clock))
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError) as raised:
        controller.run()

    assert raised.value.code is SlurmRuntimeErrorCode.FINALIZATION_FAILED
    assert not (runtime_case.context.attempt_directory / "output-manifest.json").exists()


def test_nonempty_partial_client_result_completes(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    state = FakeStateStore(runtime_case.context.attempt)
    runner = _FakeRunner(generation_hook=lambda: _write_complete_result(runtime_case, clock, shortfall=1))
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(runner, clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    result = controller.run()

    assert result.state is AttemptLifecycleState.SUCCEEDED
    assert state.winners[0].attempt_id == result.attempt_id


def test_stale_candidate_from_an_earlier_generation_cannot_succeed(runtime_case: RuntimeCase) -> None:
    clock = FakeClock(runtime_case.created_at.replace(second=10), monotonic_time=100)
    _write_complete_result(runtime_case, clock)
    clock.advance(5)
    state = FakeStateStore(runtime_case.context.attempt)
    controller = OneNodeAllocationController(
        runtime_case.context,
        runtime_proxy_path=runtime_case.context.attempt_directory / "runtime/proxy.py",
        state=state,
        supervisor=_supervisor(_FakeRunner(), clock),
        preflight=FakePreflight(),
        client_steps=FakeClientStepBuilder(),
        prober=_FakeProber(ready=True, clock=clock),
        clock=clock,
        environment=_ALLOCATION_ENVIRONMENT,
    )

    with pytest.raises(SlurmRuntimeError, match="predates the current generation"):
        controller.run()

    assert state.attempt.state is AttemptLifecycleState.FAILED


def _write_complete_result(
    runtime_case: RuntimeCase, clock: FakeClock, *, shortfall: int = 0, resumed: bool = False
) -> None:
    context = runtime_case.context
    requested = context.shard.requested_records
    dataset_path = (
        context.shard.resume_workspace.path if resumed else (context.attempt_directory / "dataset").as_posix()
    )
    output_path = Path(dataset_path) / "part-00000.parquet"
    output_path.parent.mkdir(exist_ok=True)
    actual_records = requested - shortfall
    table = lazy.pa.table({"record_id": range(actual_records)})
    lazy.pq.write_table(table, output_path)
    output_bytes = output_path.read_bytes()
    candidate = CandidateOutputManifest(
        schema_version=1,
        run_id=context.plan.run_id,
        shard_id=context.shard.shard_id,
        attempt_id=context.attempt.attempt_id,
        attempt_ordinal=context.attempt.attempt_ordinal,
        created_at=clock.now(),
        dataset_path=dataset_path,
        requested_records=requested,
        actual_records=actual_records,
        outcome=CandidateOutcome.COMPLETE if not shortfall else CandidateOutcome.PARTIAL,
        files=(
            CandidateOutputFile(
                relative_path="part-00000.parquet",
                sha256=hashlib.sha256(output_bytes).hexdigest(),
                byte_size=len(output_bytes),
                record_count=actual_records,
            ),
        ),
        dataset_schema_digest=compute_candidate_schema_digest(table.schema),
        provenance_digest=context.plan.compute_sha256(),
    )
    candidate_path = context.attempt_directory / "output-manifest.json"
    _write_record(candidate_path, candidate.serialize_json())
    clock.advance(1)
    result = ClientResult(
        schema_version=1,
        run_id=context.plan.run_id,
        shard_id=context.shard.shard_id,
        attempt_id=context.attempt.attempt_id,
        completed_at=clock.now(),
        requested_records=requested,
        actual_records=actual_records,
        outcome=ClientOutcome.COMPLETE if not shortfall else ClientOutcome.PARTIAL,
        dataset_path=dataset_path,
        early_shutdown=False,
        requested_resume_mode=context.plan.invocation.authored.resume,
        effective_resume_mode="always" if resumed else "never",
        candidate_output_manifest=ArtifactReference(
            path=candidate_path.as_posix(),
            sha256=candidate.compute_sha256(),
        ),
    )
    _write_record(context.attempt_directory / "client-result.json", result.serialize_json())


def _initialize_real_state(
    runtime_case: RuntimeCase,
    authored_config: DataDesignerSlurmConfig,
) -> SlurmStateWriter:
    context = runtime_case.context
    planned_shard = context.shard
    run = RunManifest(
        schema_version=1,
        run_id=context.plan.run_id,
        created_at=runtime_case.created_at,
        authored_config=context.plan.authored_config,
        resolved_plan=context.attempt.resolved_plan,
        shard_count=len(context.plan.shards),
    )
    shard = ShardManifest(
        schema_version=1,
        run_id=context.plan.run_id,
        shard_id=planned_shard.shard_id,
        shard_index=planned_shard.shard_index,
        record_range=planned_shard.record_range,
        input_partition=planned_shard.input_partition,
        resume_workspace=planned_shard.resume_workspace,
        created_at=runtime_case.created_at,
    )
    state = SlurmStateWriter(runtime_case.workspace, context.plan.run_id)
    state.initialize_run(authored_config, context.plan, run, (shard,))
    state.create_attempt(context.attempt)
    return state


def _write_partial_result(runtime_case: RuntimeCase, clock: FakeClock) -> None:
    context = runtime_case.context
    candidate_path = context.attempt_directory / "output-manifest.json"
    result = ClientResult(
        schema_version=1,
        run_id=context.plan.run_id,
        shard_id=context.shard.shard_id,
        attempt_id=context.attempt.attempt_id,
        completed_at=clock.now(),
        requested_records=context.shard.requested_records,
        actual_records=context.shard.requested_records - 1,
        outcome=ClientOutcome.PARTIAL,
        dataset_path=(context.attempt_directory / "dataset").as_posix(),
        early_shutdown=True,
        requested_resume_mode=context.plan.invocation.authored.resume,
        effective_resume_mode="never",
        candidate_output_manifest=ArtifactReference(
            path=candidate_path.as_posix(),
            sha256="a" * 64,
        ),
    )
    _write_record(context.attempt_directory / "client-result.json", result.serialize_json())


def _write_record(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(0o600)
