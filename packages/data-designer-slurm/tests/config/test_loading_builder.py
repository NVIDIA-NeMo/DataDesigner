# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from data_designer.config import DataDesignerConfigBuilder, LLMTextColumnConfig, ModelConfig
from data_designer.slurm.config import (
    DEFAULT_PROFILE_FILE_NAME,
    PROFILE_FILE_ENVIRONMENT,
    ClientConfig,
    DataDesignerSlurmBenchmarkConfig,
    DataDesignerSlurmConfig,
    DataDesignerSlurmConfigBuilder,
    ProfileSelectionSource,
    SlurmConfigBuilderError,
    SlurmConfigLoadError,
    SlurmProfileCatalog,
    load_benchmark_config,
    load_builder_payload,
    load_profile_catalog,
    load_run_config,
    resolve_profile,
)


def _config_builder(*, prompt: str | None = None) -> DataDesignerSlurmConfigBuilder:
    data_designer = DataDesignerConfigBuilder(
        model_configs=[ModelConfig(alias="generator", model="example/generator", provider="openai")]
    )
    if prompt is not None:
        data_designer.add_column(LLMTextColumnConfig(name="generated", prompt=prompt, model_alias="generator"))
    return (
        DataDesignerSlurmConfigBuilder.from_config_builder(data_designer, name="generated-run")
        .with_invocation(
            num_records=8,
            dataset_name="generated",
            model_concurrency={"generator": 8},
        )
        .with_client()
        .with_deployment(
            {
                "model_alias": "generator",
                "model": "example/generator",
                "server": {"type": "vllm", "image": {"name": "vllm"}},
                "topology": {"tensor_parallel": 8},
            }
        )
    )


def test_builder_builds_without_file_discovery_or_serialization(tmp_path: Path) -> None:
    builder = _config_builder()

    config = builder.build()

    assert config.name == "generated-run"
    assert config.builder.inline is not None
    assert config.deployments[0].model_alias == "generator"
    assert config.client.cpus == 16
    assert not tuple(tmp_path.iterdir())


def test_client_cpu_default_is_16() -> None:
    assert ClientConfig().cpus == 16


def test_builder_requires_complete_authored_intent() -> None:
    builder = DataDesignerSlurmConfigBuilder.from_builder_source("builder.json")

    with pytest.raises(SlurmConfigBuilderError, match="invocation"):
        builder.build()


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
@pytest.mark.parametrize(
    "submission", [{}, {"qos": None}, {"qos": "on"}], ids=["inherit", "clear", "yaml-boolean-name"]
)
def test_builder_write_config_round_trips_supported_formats(
    tmp_path: Path, suffix: str, submission: dict[str, str | None]
) -> None:
    builder = (
        _config_builder()
        .with_submission(**submission)
        .with_array_tasks(count=2, shardable_plugin_column_types=["example-plugin"])
    )
    path = tmp_path / f"run{suffix}"

    builder.write_config(path)

    config = load_run_config(path)
    assert config == builder.build()
    assert config.submission.model_dump(include={"qos"}) == submission


def test_clearing_qos_changes_the_authored_digest() -> None:
    builder = _config_builder()
    inherited = builder.build()
    cleared = builder.with_submission(qos=None).build()

    assert cleared.compute_sha256() != inherited.compute_sha256()


def test_benchmark_loader_round_trips_strict_config(
    tmp_path: Path,
    benchmark_config: DataDesignerSlurmBenchmarkConfig,
) -> None:
    path = tmp_path / "benchmark.json"
    path.write_text(benchmark_config.serialize_json())

    assert load_benchmark_config(path) == benchmark_config


def test_builder_rejects_unsupported_config_file_extension(tmp_path: Path) -> None:
    with pytest.raises(SlurmConfigBuilderError, match="must end"):
        _config_builder().write_config(tmp_path / "run.txt")


@pytest.mark.parametrize(
    ("method", "values"),
    [
        ("with_invocation", {"num_records": 0, "dataset_name": "generated"}),
        ("with_array_tasks", {"count": 1, "max_concurrent": 2}),
        ("with_array_tasks", {"count": 2, "shardable_plugin_column_types": ["custom"]}),
        ("with_array_tasks", {"count": 2, "shardable_plugin_column_types": ["example", "example"]}),
        ("with_array_tasks", {"count": 2, "shardable_plugin_column_types": [""]}),
        ("with_array_tasks", {"count": 2, "shardable_plugin_column_types": "abc"}),
        ("with_submission", {"time_limit": "invalid"}),
    ],
)
def test_builder_normalizes_invalid_authored_values(
    method: str,
    values: dict[str, object],
) -> None:
    with pytest.raises(SlurmConfigBuilderError):
        getattr(_config_builder(), method)(**values)


def test_builder_validation_errors_identify_the_invalid_field() -> None:
    with pytest.raises(SlurmConfigBuilderError, match="num_records: must be greater"):
        _config_builder().with_invocation(num_records=0, dataset_name="generated")


def test_builder_validation_errors_hide_secret_inputs() -> None:
    secret = "super-secret-token"

    with pytest.raises(SlurmConfigBuilderError) as error:
        _config_builder().with_client(cpus=secret)  # type: ignore[arg-type]

    assert secret not in str(error.value)
    assert error.value.__cause__ is None


def test_builder_validation_errors_hide_dynamic_mapping_keys() -> None:
    secret = "sk_live_ABC123XYZ"

    with pytest.raises(SlurmConfigBuilderError) as error:
        _config_builder().with_invocation(
            num_records=1,
            dataset_name="generated",
            model_concurrency={secret: 0},
        )

    assert "model_concurrency" in str(error.value)
    assert secret not in str(error.value)


def test_builder_validation_errors_preserve_discriminated_union_locations() -> None:
    secret = "super-secret-token"

    with pytest.raises(SlurmConfigBuilderError) as error:
        _config_builder().with_invocation(
            num_records=1,
            dataset_name="generated",
            mcp_providers=[
                {
                    "provider_type": "streamable_http",
                    "name": "example",
                    "endpoint": f"https://example.com/?token={secret}",
                }
            ],
        )

    assert "mcp_providers[0].endpoint" in str(error.value)
    assert secret not in str(error.value)


def test_builder_custom_validation_errors_hide_secret_values() -> None:
    secret = "super-secret-token"

    with pytest.raises(SlurmConfigBuilderError) as error:
        _config_builder().with_client(
            dependencies={"requirements": [f"pkg=={secret}"]},
        )

    assert secret not in str(error.value)
    assert error.value.__cause__ is None


def test_builder_normalizes_write_failures(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.mkdir()

    with pytest.raises(SlurmConfigBuilderError, match="cannot write"):
        _config_builder().write_config(path)


@pytest.mark.parametrize(
    ("suffix", "contents", "message"),
    [
        (".json", '{"schema_version": 1, "schema_version": 1}', "duplicate"),
        (".yaml", "schema_version: 1\nschema_version: 1\n", "duplicate"),
        (".yaml", "defaults: &defaults\n  schema_version: 1\nrun: *defaults\n", "anchors"),
        (".yaml", "schema_version: 1\nname: ${RUN_NAME}\n", "interpolation"),
        (".yaml", "schema_version: 1\nbuilder:\n  source: ${HOME}/builder.json\n", "interpolation"),
    ],
)
def test_strict_loader_rejects_ambiguous_yaml_and_json(
    tmp_path: Path,
    suffix: str,
    contents: str,
    message: str,
) -> None:
    path = tmp_path / f"run{suffix}"
    path.write_text(contents)

    with pytest.raises(SlurmConfigLoadError, match=message):
        load_run_config(path)


def test_strict_loader_rejects_non_object_and_unknown_extension(tmp_path: Path) -> None:
    json_path = tmp_path / "run.json"
    json_path.write_text("[]")

    with pytest.raises(SlurmConfigLoadError, match="root must be an object"):
        load_run_config(json_path)
    with pytest.raises(SlurmConfigLoadError, match="must end"):
        load_run_config(tmp_path / "run.toml")


def test_loader_validation_errors_hide_secret_inputs(tmp_path: Path) -> None:
    secret = "super-secret-token"
    payload = _config_builder().build().model_dump(mode="json")
    payload["builder"]["inline"]["data_designer"]["api_key"] = secret
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(SlurmConfigLoadError) as error:
        load_run_config(path)

    assert secret not in str(error.value)
    assert error.value.__cause__ is None


def test_loader_validation_errors_identify_the_invalid_field(tmp_path: Path) -> None:
    payload = _config_builder().build().model_dump(mode="json")
    payload["invocation"]["num_records"] = 0
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(SlurmConfigLoadError, match=r"invocation\.num_records: must be greater"):
        load_run_config(path)


def test_loader_validation_errors_preserve_nested_schema_locations(tmp_path: Path) -> None:
    secret = "super-secret-token"
    payload = _config_builder().build().model_dump(mode="json")
    payload["deployments"][0]["server"]["image"] = {"path": f"/images/{secret}.txt"}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(SlurmConfigLoadError) as error:
        load_run_config(path)

    assert "deployments[0].server.image.path" in str(error.value)
    assert secret not in str(error.value)


def test_loader_parse_errors_hide_source_values(tmp_path: Path) -> None:
    secret = "super-secret-token"
    path = tmp_path / "run.yaml"
    path.write_text(f"api_key: {secret}: x\n")

    with pytest.raises(SlurmConfigLoadError, match="invalid YAML at line 1") as error:
        load_run_config(path)

    assert secret not in str(error.value)
    assert error.value.__cause__ is None


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
def test_loader_preserves_literal_interpolation_inside_builder_payload(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"run{suffix}"
    builder = _config_builder(prompt="Use the literal ${HOME} value")

    builder.write_config(path)

    assert load_run_config(path) == builder.build()


def test_builder_payload_loader_validates_complete_config(tmp_path: Path) -> None:
    payload = _config_builder(prompt="Use the literal ${HOME} value").build().builder.inline
    assert payload is not None
    path = tmp_path / "builder.json"
    path.write_text(json.dumps(payload))

    assert load_builder_payload(path) == payload


def test_builder_payload_loader_rejects_partial_config(tmp_path: Path) -> None:
    path = tmp_path / "builder.json"
    path.write_text('{"library_version":"1.0"}')

    with pytest.raises(SlurmConfigLoadError, match="failed validation"):
        load_builder_payload(path)


def test_profile_source_and_selection_precedence(
    tmp_path: Path,
    profile_catalog: SlurmProfileCatalog,
) -> None:
    explicit_path = tmp_path / "explicit.json"
    environment_path = tmp_path / "environment.yaml"
    default_path = tmp_path / DEFAULT_PROFILE_FILE_NAME
    explicit_path.write_text(profile_catalog.serialize_json())
    environment_path.write_text(yaml.safe_dump(profile_catalog.model_dump(mode="json"), sort_keys=True))
    default_path.write_text(profile_catalog.serialize_json())

    explicit = resolve_profile(
        profile_file=explicit_path,
        cluster="lab",
        hostname_resolver=lambda: pytest.fail("explicit cluster selection must not resolve hostnames"),
        environ={PROFILE_FILE_ENVIRONMENT: str(environment_path)},
    )
    environment = resolve_profile(
        hostname_resolver=lambda: ("LAB-LOGIN-1",),
        environ={PROFILE_FILE_ENVIRONMENT: str(environment_path)},
    )
    default = resolve_profile(
        hostname_resolver=lambda: ("unmatched",),
        environ={},
        home_directory=tmp_path,
    )

    assert (explicit.cluster_name, explicit.selection_source) == ("lab", ProfileSelectionSource.EXPLICIT)
    assert explicit.catalog_path == explicit_path.as_posix()
    assert (environment.cluster_name, environment.selection_source) == (
        "lab",
        ProfileSelectionSource.HOSTNAME,
    )
    assert (default.cluster_name, default.selection_source) == ("primary", ProfileSelectionSource.DEFAULT)
    assert load_profile_catalog(default_path) == profile_catalog


def test_injected_profile_bypasses_catalog_lookup(profile_catalog: SlurmProfileCatalog) -> None:
    selected = resolve_profile(
        profile=profile_catalog.clusters["primary"],
        hostname_resolver=lambda: pytest.fail("hostname lookup must not run"),
        environ={PROFILE_FILE_ENVIRONMENT: "/missing/profile.json"},
    )

    assert selected.selection_source is ProfileSelectionSource.INJECTED
    assert selected.catalog_path is None


def test_profile_resolution_rejects_conflicting_or_empty_sources(
    profile_catalog: SlurmProfileCatalog,
) -> None:
    with pytest.raises(SlurmConfigLoadError, match="mutually exclusive"):
        resolve_profile(catalog=profile_catalog, profile_file="profile.json")
    with pytest.raises(SlurmConfigLoadError, match="must not be empty"):
        resolve_profile(environ={PROFILE_FILE_ENVIRONMENT: ""})
    with pytest.raises(SlurmConfigLoadError, match="cluster selection"):
        resolve_profile(profile=profile_catalog.clusters["primary"], cluster="primary")
    with pytest.raises(SlurmConfigLoadError, match="unknown cluster"):
        resolve_profile(catalog=profile_catalog, cluster="missing")


def test_profile_resolution_normalizes_ambiguous_hostname_errors(
    profile_catalog: SlurmProfileCatalog,
) -> None:
    payload = profile_catalog.model_dump(mode="json")
    payload["clusters"]["lab"]["host_patterns"] = ["*-login-*"]
    catalog = SlurmProfileCatalog.model_validate(payload)

    with pytest.raises(SlurmConfigLoadError, match="multiple clusters"):
        resolve_profile(catalog=catalog, hostnames=("primary-login-1",))


def test_profile_resolution_hides_validation_inputs(profile_catalog: SlurmProfileCatalog) -> None:
    secret = "super-secret-token: x"
    catalog = profile_catalog.model_copy(
        update={
            "clusters": {secret: profile_catalog.clusters["primary"]},
            "default_cluster": secret,
        }
    )

    with pytest.raises(SlurmConfigLoadError, match="profile selection failed validation") as error:
        resolve_profile(catalog=catalog, cluster=secret)

    assert secret not in str(error.value)
    assert error.value.__cause__ is None


def test_json_builder_output_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    builder = _config_builder()

    builder.write_config(path)

    assert path.read_text() == builder.build().serialize_json()
    assert json.loads(path.read_text())["schema_version"] == 1
    assert DataDesignerSlurmConfig.model_validate_json(path.read_text()) == builder.build()
