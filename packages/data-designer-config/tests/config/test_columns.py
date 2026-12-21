# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

import pytest
from pydantic import BaseModel, Field, ValidationError
from pydantic.json_schema import GenerateJsonSchema

from data_designer.config.base import SkipConfig
from data_designer.config.column_configs import (
    EmbeddingColumnConfig,
    ExpressionColumnConfig,
    ImageColumnConfig,
    LLMCodeColumnConfig,
    LLMJudgeColumnConfig,
    LLMStructuredColumnConfig,
    LLMTextColumnConfig,
    SamplerColumnConfig,
    Score,
    SeedDatasetColumnConfig,
    SingleColumnConfig,
    ValidationColumnConfig,
)
from data_designer.config.column_types import (
    DataDesignerColumnType,
    get_column_config_from_kwargs,
    get_column_display_order,
    is_plugin_column_type,
)
from data_designer.config.errors import InvalidConfigError
from data_designer.config.models import AudioContext, ImageContext, ModalityDataType, VideoContext
from data_designer.config.sampler_params import (
    CategorySamplerParams,
    GaussianSamplerParams,
    PersonFromFakerSamplerParams,
    PersonSamplerParams,
    SamplerType,
    UniformSamplerParams,
    UUIDSamplerParams,
)
from data_designer.config.utils.code_lang import CodeLang
from data_designer.config.utils.errors import UserJinjaTemplateSyntaxError
from data_designer.config.utils.trace_type import TraceType
from data_designer.config.utils.type_helpers import DECIMAL_SCHEMA_KEY
from data_designer.config.validator_params import CodeValidatorParams

stub_prompt = "test_prompt {{some_column}}"
stub_system_prompt = "test_system_prompt {{some_other_column}}"
stub_model_alias = "test_model"


def test_data_designer_column_type_get_display_order():
    assert get_column_display_order() == [
        DataDesignerColumnType.SEED_DATASET,
        DataDesignerColumnType.SAMPLER,
        DataDesignerColumnType.LLM_TEXT,
        DataDesignerColumnType.LLM_CODE,
        DataDesignerColumnType.LLM_STRUCTURED,
        DataDesignerColumnType.LLM_JUDGE,
        DataDesignerColumnType.EMBEDDING,
        DataDesignerColumnType.IMAGE,
        DataDesignerColumnType.VALIDATION,
        DataDesignerColumnType.EXPRESSION,
        DataDesignerColumnType.POOL_CHOICE,
        DataDesignerColumnType.CUSTOM,
    ]


@pytest.mark.parametrize("col_type", list(DataDesignerColumnType))
def test_is_plugin_column_type_false_for_builtins(col_type: DataDesignerColumnType) -> None:
    assert is_plugin_column_type(col_type) is False
    assert is_plugin_column_type(col_type.value) is False


def test_sampler_column_config():
    sampler_column_config = SamplerColumnConfig(
        name="test_sampler",
        sampler_type=SamplerType.UUID,
        params=UUIDSamplerParams(prefix="test_", short_form=True),
    )
    assert sampler_column_config.name == "test_sampler"
    assert sampler_column_config.sampler_type == SamplerType.UUID
    assert sampler_column_config.params.prefix == "test_"
    assert sampler_column_config.params.short_form is True
    assert sampler_column_config.column_type == DataDesignerColumnType.SAMPLER
    assert sampler_column_config.required_columns == []
    assert sampler_column_config.side_effect_columns == []


def test_llm_text_column_config():
    llm_text_column_config = LLMTextColumnConfig(
        name="test_llm_text",
        prompt=stub_prompt,
        model_alias=stub_model_alias,
        system_prompt=stub_system_prompt,
    )
    assert llm_text_column_config.name == "test_llm_text"
    assert llm_text_column_config.prompt == stub_prompt
    assert llm_text_column_config.model_alias == stub_model_alias
    assert llm_text_column_config.system_prompt == stub_system_prompt
    assert llm_text_column_config.column_type == DataDesignerColumnType.LLM_TEXT
    assert set(llm_text_column_config.required_columns) == {"some_column", "some_other_column"}
    assert llm_text_column_config.side_effect_columns == []
    assert llm_text_column_config.with_trace == TraceType.NONE
    assert llm_text_column_config.extract_reasoning_content is False

    # invalid prompt
    with pytest.raises(
        UserJinjaTemplateSyntaxError, match="Encountered a syntax error in the provided Jinja2 template"
    ):
        LLMTextColumnConfig(
            name="test_llm_text",
            prompt="test_prompt {{some_column",
            model_alias=stub_model_alias,
            system_prompt=stub_system_prompt,
        )

    # invalid system prompt
    with pytest.raises(
        UserJinjaTemplateSyntaxError, match="Encountered a syntax error in the provided Jinja2 template"
    ):
        LLMTextColumnConfig(
            name="test_llm_text",
            prompt=stub_prompt,
            model_alias=stub_model_alias,
            system_prompt="test_system_prompt {{some_other_column",
        )


def test_llm_text_column_config_required_columns_includes_multi_modal_context():
    config = LLMTextColumnConfig(
        name="test_llm_text",
        prompt="Classify this image: {{ description }}",
        model_alias=stub_model_alias,
        multi_modal_context=[
            ImageContext(column_name="image_base64"),
            AudioContext(column_name="audio_url", data_type=ModalityDataType.URL),
            VideoContext(column_name="video_url", data_type=ModalityDataType.URL),
        ],
    )
    assert set(config.required_columns) == {"description", "image_base64", "audio_url", "video_url"}


def test_llm_text_column_config_required_columns_deduplicates_multi_modal_and_prompt():
    config = LLMTextColumnConfig(
        name="test_llm_text",
        prompt="Classify this: {{ image_col }}",
        model_alias=stub_model_alias,
        multi_modal_context=[ImageContext(column_name="image_col")],
    )
    assert config.required_columns == ["image_col"]


def test_image_column_config_required_columns_includes_multi_modal_context():
    config = ImageColumnConfig(
        name="test_image",
        prompt="Generate based on {{ style }}",
        model_alias=stub_model_alias,
        multi_modal_context=[
            ImageContext(column_name="reference_image"),
            AudioContext(column_name="reference_audio", data_type=ModalityDataType.URL),
            VideoContext(column_name="reference_video", data_type=ModalityDataType.URL),
        ],
    )
    assert set(config.required_columns) == {"style", "reference_image", "reference_audio", "reference_video"}


@pytest.mark.parametrize(
    "config_cls,name",
    [
        (LLMTextColumnConfig, "test_llm_text"),
        (ImageColumnConfig, "test_image"),
    ],
)
def test_multi_modal_context_round_trips_discriminated_union(
    config_cls: type[LLMTextColumnConfig] | type[ImageColumnConfig],
    name: str,
) -> None:
    config = config_cls(
        name=name,
        prompt="Describe the context",
        model_alias=stub_model_alias,
        multi_modal_context=[
            ImageContext(column_name="image_url", data_type=ModalityDataType.URL),
            AudioContext(column_name="audio_url", data_type=ModalityDataType.URL),
            VideoContext(column_name="video_url", data_type=ModalityDataType.URL),
        ],
    )

    round_tripped = config_cls(**config.model_dump())

    assert round_tripped.multi_modal_context is not None
    assert isinstance(round_tripped.multi_modal_context[0], ImageContext)
    assert isinstance(round_tripped.multi_modal_context[1], AudioContext)
    assert isinstance(round_tripped.multi_modal_context[2], VideoContext)


@pytest.mark.parametrize(
    "config_cls,name",
    [
        (LLMTextColumnConfig, "test_llm_text"),
        (ImageColumnConfig, "test_image"),
    ],
)
def test_column_config_accepts_legacy_image_context_dict(
    config_cls: type[LLMTextColumnConfig] | type[ImageColumnConfig],
    name: str,
) -> None:
    with pytest.warns(DeprecationWarning, match="treated as legacy ImageContext configs"):
        config = config_cls(
            name=name,
            prompt="Describe the image",
            model_alias=stub_model_alias,
            multi_modal_context=[{"column_name": "image_url", "data_type": "url"}],
        )

    assert config.multi_modal_context is not None
    assert isinstance(config.multi_modal_context[0], ImageContext)
    assert config.multi_modal_context[0].column_name == "image_url"


@pytest.mark.parametrize(
    "context_dict",
    [
        {"column_name": "audio_url", "data_type": "url"},
        {"column_name": "video_url", "data_type": "url"},
    ],
    ids=["audio-url-shaped", "video-url-shaped"],
)
def test_column_config_warns_modality_less_url_context_is_legacy_image(context_dict: dict[str, str]) -> None:
    with pytest.warns(DeprecationWarning, match="treated as legacy ImageContext configs"):
        config = LLMTextColumnConfig(
            name="test_llm_text",
            prompt="Describe the context",
            model_alias=stub_model_alias,
            multi_modal_context=[context_dict],
        )

    assert config.multi_modal_context is not None
    assert isinstance(config.multi_modal_context[0], ImageContext)


@pytest.mark.parametrize(
    "context_dict",
    [
        {"column_name": "audio_url", "data_type": "url", "audio_format": "mp3"},
        {"column_name": "video_url", "data_type": "url", "video_format": "mp4"},
    ],
    ids=["audio-format", "video-format"],
)
def test_column_config_requires_modality_for_audio_video_specific_dicts(context_dict: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="modality"):
        LLMTextColumnConfig(
            name="test_llm_text",
            prompt="Describe the context",
            model_alias=stub_model_alias,
            multi_modal_context=[context_dict],
        )


def test_llm_text_column_config_with_trace_serialization() -> None:
    """Test that with_trace field serializes and deserializes correctly."""
    config = LLMTextColumnConfig(
        name="test_llm_text",
        prompt=stub_prompt,
        model_alias=stub_model_alias,
        with_trace=TraceType.ALL_MESSAGES,
    )
    assert config.with_trace == TraceType.ALL_MESSAGES
    assert config.side_effect_columns == ["test_llm_text__trace"]

    # Serialize
    serialized = config.model_dump()
    assert serialized["with_trace"] == "all_messages"

    # Deserialize
    deserialized = LLMTextColumnConfig(**serialized)
    assert deserialized.with_trace == TraceType.ALL_MESSAGES

    # Test with LAST_MESSAGE
    config_last = LLMTextColumnConfig(
        name="test_llm_text",
        prompt=stub_prompt,
        model_alias=stub_model_alias,
        with_trace=TraceType.LAST_MESSAGE,
    )
    assert config_last.with_trace == TraceType.LAST_MESSAGE
    assert config_last.model_dump()["with_trace"] == "last_message"


def test_llm_text_column_config_extract_reasoning_content() -> None:
    """Test that extract_reasoning_content controls side_effect_columns."""
    # Default: extract_reasoning_content=False and with_trace=NONE, so no side effects
    config_without_reasoning = LLMTextColumnConfig(
        name="test_col",
        prompt="test",
        model_alias="test_model",
    )
    assert config_without_reasoning.extract_reasoning_content is False
    assert config_without_reasoning.side_effect_columns == []

    # With extract_reasoning_content=True, reasoning_content column is added (independent of trace settings)
    config_with_reasoning = LLMTextColumnConfig(
        name="test_col",
        prompt="test",
        model_alias="test_model",
        extract_reasoning_content=True,
    )
    assert config_with_reasoning.extract_reasoning_content is True
    assert config_with_reasoning.side_effect_columns == ["test_col__reasoning_content"]

    # If both extract_reasoning_content=True and with_trace!=NONE, both side effects are present
    config_with_reasoning_and_trace = LLMTextColumnConfig(
        name="test_col",
        prompt="test",
        model_alias="test_model",
        extract_reasoning_content=True,
        with_trace=TraceType.LAST_MESSAGE,
    )
    assert config_with_reasoning_and_trace.side_effect_columns == ["test_col__trace", "test_col__reasoning_content"]


def test_llm_code_column_config():
    llm_code_column_config = LLMCodeColumnConfig(
        name="test_llm_code",
        prompt=stub_prompt,
        code_lang=CodeLang.PYTHON,
        model_alias=stub_model_alias,
    )
    assert llm_code_column_config.column_type == DataDesignerColumnType.LLM_CODE


def test_llm_structured_column_config():
    llm_structured_column_config = LLMStructuredColumnConfig(
        name="test_llm_structured",
        prompt=stub_prompt,
        output_format={"type": "object", "properties": {"some_property": {"type": "string"}}},
        model_alias=stub_model_alias,
    )
    assert llm_structured_column_config.column_type == DataDesignerColumnType.LLM_STRUCTURED
    with pytest.raises(ValidationError):
        LLMStructuredColumnConfig(
            name="test_llm_structured",
            prompt=stub_prompt,
            output_format="invalid output format",
            model_alias="test_model",
        )


def test_llm_judge_column_config():
    llm_judge_column_config = LLMJudgeColumnConfig(
        name="test_llm_judge",
        prompt=stub_prompt,
        scores=[Score(name="test_score", description="test", options={"0": "Not Good", "1": "Good"})],
        model_alias=stub_model_alias,
    )
    assert llm_judge_column_config.column_type == DataDesignerColumnType.LLM_JUDGE


def test_expression_column_config():
    expression_column_config = ExpressionColumnConfig(
        name="test_expression",
        expr="1 + 1 * {{some_column}}",
        dtype="str",
    )
    assert expression_column_config.column_type == DataDesignerColumnType.EXPRESSION
    assert expression_column_config.expr == "1 + 1 * {{some_column}}"
    assert expression_column_config.dtype == "str"
    assert expression_column_config.required_columns == ["some_column"]
    assert expression_column_config.side_effect_columns == []

    with pytest.raises(
        UserJinjaTemplateSyntaxError, match="Encountered a syntax error in the provided Jinja2 template"
    ):
        ExpressionColumnConfig(
            name="test_expression",
            expr="1 + {{some_column",
            dtype="str",
        )

    with pytest.raises(
        InvalidConfigError, match="Expression column 'test_expression' has an empty or whitespace-only expression"
    ):
        ExpressionColumnConfig(
            name="test_expression",
            expr="",
            dtype="str",
        )


def test_validation_column_config():
    validation_column_config = ValidationColumnConfig(
        name="test_validation",
        target_columns=["test_column"],
        validator_type="code",
        validator_params=CodeValidatorParams(code_lang=CodeLang.PYTHON),
        batch_size=5,
    )
    assert validation_column_config.column_type == DataDesignerColumnType.VALIDATION
    assert validation_column_config.target_columns == ["test_column"]
    assert validation_column_config.required_columns == ["test_column"]
    assert validation_column_config.side_effect_columns == []
    assert validation_column_config.batch_size == 5


def test_validation_column_config_injects_validator_type_into_params_dict() -> None:
    validation_column_config = ValidationColumnConfig(
        name="test_validation",
        target_columns=["test_column"],
        validator_type="code",
        validator_params={"code_lang": "python"},
    )

    assert isinstance(validation_column_config.validator_params, CodeValidatorParams)
    assert validation_column_config.validator_params.validator_type == "code"
    assert validation_column_config.validator_params.code_lang == CodeLang.PYTHON


def test_validation_column_config_schema_uses_validator_discriminator() -> None:
    schema = ValidationColumnConfig.model_json_schema()
    validator_params = schema["properties"]["validator_params"]

    assert validator_params["discriminator"]["propertyName"] == "validator_type"
    assert "code" in validator_params["discriminator"]["mapping"]
    assert "local_callable" in validator_params["discriminator"]["mapping"]
    assert "remote" in validator_params["discriminator"]["mapping"]


def test_embedding_column_config():
    embedding_column_config = EmbeddingColumnConfig(
        name="test_embedding",
        target_column="test_column",
        model_alias=stub_model_alias,
    )

    assert embedding_column_config.column_type == DataDesignerColumnType.EMBEDDING
    assert embedding_column_config.target_column == "test_column"
    assert embedding_column_config.model_alias == stub_model_alias
    assert embedding_column_config.required_columns == ["test_column"]
    assert embedding_column_config.side_effect_columns == []


def test_get_column_config_from_kwargs():
    assert isinstance(
        get_column_config_from_kwargs(
            name="test_llm_text",
            column_type=DataDesignerColumnType.LLM_TEXT,
            prompt=stub_prompt,
            model_alias=stub_model_alias,
            system_prompt=stub_system_prompt,
        ),
        LLMTextColumnConfig,
    )

    assert isinstance(
        get_column_config_from_kwargs(
            name="test_llm_code",
            column_type=DataDesignerColumnType.LLM_CODE,
            prompt=stub_prompt,
            code_lang=CodeLang.PYTHON,
            model_alias=stub_model_alias,
        ),
        LLMCodeColumnConfig,
    )

    assert isinstance(
        get_column_config_from_kwargs(
            name="test_llm_structured",
            column_type=DataDesignerColumnType.LLM_STRUCTURED,
            prompt=stub_prompt,
            output_format={"type": "object", "properties": {"some_property": {"type": "string"}}},
            model_alias=stub_model_alias,
        ),
        LLMStructuredColumnConfig,
    )

    assert isinstance(
        get_column_config_from_kwargs(
            name="test_llm_judge",
            column_type=DataDesignerColumnType.LLM_JUDGE,
            prompt=stub_prompt,
            scores=[Score(name="test_score", description="test", options={"0": "Not Good", "1": "Good"})],
            model_alias=stub_model_alias,
        ),
        LLMJudgeColumnConfig,
    )

    assert isinstance(
        get_column_config_from_kwargs(
            name="test_validation",
            column_type=DataDesignerColumnType.VALIDATION,
            target_columns=["test_column"],
            validator_type="code",
            validator_params=CodeValidatorParams(code_lang=CodeLang.PYTHON),
        ),
        ValidationColumnConfig,
    )

    assert isinstance(
        get_column_config_from_kwargs(
            name="test_expression",
            column_type=DataDesignerColumnType.EXPRESSION,
            expr="1 + 1 * {{some_column}}",
            dtype="str",
        ),
        ExpressionColumnConfig,
    )

    assert isinstance(
        get_column_config_from_kwargs(
            name="test_embedding",
            column_type=DataDesignerColumnType.EMBEDDING,
            target_column="test_column",
            model_alias=stub_model_alias,
        ),
        EmbeddingColumnConfig,
    )

    # sampler params is a dictionary
    assert isinstance(
        get_column_config_from_kwargs(
            name="test_sampler",
            column_type=DataDesignerColumnType.SAMPLER,
            sampler_type=SamplerType.UUID,
            params=dict(prefix="test_", short_form=True),
        ),
        SamplerColumnConfig,
    )

    # sampler params is a concrete object
    assert isinstance(
        get_column_config_from_kwargs(
            name="test_sampler",
            column_type=DataDesignerColumnType.SAMPLER,
            sampler_type=SamplerType.UUID,
            params=UUIDSamplerParams(prefix="test_", short_form=True),
        ),
        SamplerColumnConfig,
    )

    # sampler params is invalid
    with pytest.raises(
        InvalidConfigError,
        match="Invalid params for sampler column 'test_sampler'. Expected a dictionary or an instance",
    ):
        assert isinstance(
            get_column_config_from_kwargs(
                name="test_sampler",
                column_type=DataDesignerColumnType.SAMPLER,
                sampler_type=SamplerType.UUID,
                params="invalid params",
            ),
            SamplerColumnConfig,
        )

    # sampler type is missing
    with pytest.raises(InvalidConfigError, match="`sampler_type` is required for sampler column 'test_sampler'."):
        assert isinstance(
            get_column_config_from_kwargs(
                name="test_sampler",
                column_type=DataDesignerColumnType.SAMPLER,
            ),
            SamplerColumnConfig,
        )

    assert isinstance(
        get_column_config_from_kwargs(
            name="test_seed_dataset",
            column_type=DataDesignerColumnType.SEED_DATASET,
        ),
        SeedDatasetColumnConfig,
    )


def test_sampler_column_config_discriminated_union_with_dict_params():
    """Test that sampler_type field is automatically injected into params dict."""
    config = SamplerColumnConfig(
        name="test_uniform",
        sampler_type=SamplerType.UNIFORM,
        params={"low": 0.0, "high": 1.0, "decimal_places": 2},
    )
    assert config.name == "test_uniform"
    assert config.sampler_type == SamplerType.UNIFORM
    assert isinstance(config.params, UniformSamplerParams)
    assert config.params.sampler_type == SamplerType.UNIFORM
    assert config.params.low == 0.0
    assert config.params.high == 1.0
    assert config.params.decimal_places == 2


def test_sampler_column_config_discriminated_union_with_explicit_sampler_type():
    """Test that explicit sampler_type in params dict is preserved."""
    config = SamplerColumnConfig(
        name="test_category",
        sampler_type=SamplerType.CATEGORY,
        params={"sampler_type": "category", "values": ["A", "B", "C"], "weights": [0.5, 0.3, 0.2]},
    )
    assert config.name == "test_category"
    assert config.sampler_type == SamplerType.CATEGORY
    assert isinstance(config.params, CategorySamplerParams)
    assert config.params.sampler_type == SamplerType.CATEGORY
    assert config.params.values == ["A", "B", "C"]


def test_sampler_column_config_discriminated_union_serialization():
    """Test that discriminated union works correctly with serialization/deserialization."""
    config = SamplerColumnConfig(
        name="test_person",
        sampler_type=SamplerType.PERSON,
        params={"locale": "en_US", "sex": "Female", "age_range": [25, 45]},
    )

    # Serialize
    serialized = config.model_dump()
    assert "sampler_type" in serialized["params"]
    assert serialized["params"]["sampler_type"] == "person"

    # Deserialize
    deserialized = SamplerColumnConfig(**serialized)
    assert isinstance(deserialized.params, PersonSamplerParams)
    assert deserialized.params.locale == "en_US"
    assert deserialized.params.sex == "Female"
    assert deserialized.params.age_range == [25, 45]


def test_sampler_column_config_discriminated_union_person_vs_person_from_faker():
    """Test that discriminated union correctly distinguishes between person and person_from_faker."""
    # Test person sampler (managed datasets)
    person_config = SamplerColumnConfig(
        name="test_person",
        sampler_type=SamplerType.PERSON,
        params={"locale": "en_US", "sex": "Male", "age_range": [30, 50]},
    )
    assert isinstance(person_config.params, PersonSamplerParams)
    assert person_config.params.sampler_type == SamplerType.PERSON
    assert person_config.params.locale == "en_US"

    # Test person_from_faker sampler (Faker-based)
    person_faker_config = SamplerColumnConfig(
        name="test_person_faker",
        sampler_type=SamplerType.PERSON_FROM_FAKER,
        params={"locale": "en_GB", "sex": "Female", "age_range": [20, 40]},
    )
    assert isinstance(person_faker_config.params, PersonFromFakerSamplerParams)
    assert person_faker_config.params.sampler_type == SamplerType.PERSON_FROM_FAKER
    assert person_faker_config.params.locale == "en_GB"

    # Verify they are different types
    assert type(person_config.params) is not type(person_faker_config.params)
    assert isinstance(person_config.params, PersonSamplerParams)
    assert isinstance(person_faker_config.params, PersonFromFakerSamplerParams)


def test_sampler_column_config_discriminated_union_with_conditional_params():
    """Test that sampler_type is injected into conditional_params as well."""
    config = SamplerColumnConfig(
        name="test_gaussian",
        sampler_type=SamplerType.GAUSSIAN,
        params={"mean": 0.0, "stddev": 1.0},
        conditional_params={"age > 21": {"mean": 5.0, "stddev": 2.0}},
    )

    assert isinstance(config.params, GaussianSamplerParams)
    assert config.params.mean == 0.0
    assert config.params.stddev == 1.0

    # Check conditional params
    assert "age > 21" in config.conditional_params
    cond_param = config.conditional_params["age > 21"]
    assert isinstance(cond_param, GaussianSamplerParams)
    assert cond_param.sampler_type == SamplerType.GAUSSIAN
    assert cond_param.mean == 5.0
    assert cond_param.stddev == 2.0


def test_sampler_column_config_discriminated_union_wrong_params_type():
    """Test that discriminated union rejects params that don't match the sampler_type."""
    with pytest.raises(ValidationError):
        SamplerColumnConfig(
            name="test_wrong_params",
            sampler_type=SamplerType.UNIFORM,
            params={"values": ["A", "B"]},  # Category params for uniform sampler
        )


class StubColumnConfig(SingleColumnConfig):
    column_type: Literal["stub"] = "stub"

    @property
    def required_columns(self) -> list[str]:
        return []

    @property
    def side_effect_columns(self) -> list[str]:
        return []


def test_default_column_emoji_for_custom_column_type() -> None:
    """Ensure the base get_column_emoji implementation is used when not overridden."""
    assert StubColumnConfig.get_column_emoji() == "🎨"


def test_removed_allow_resize_field_rejected() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        StubColumnConfig(name="test", allow_resize=True)


def test_get_model_aliases_empty_when_no_model_alias_field() -> None:
    """Configs without a model_alias field return an empty list, not AttributeError."""
    assert StubColumnConfig(name="test").get_model_aliases() == []


def test_get_model_aliases_forwards_empty_string_for_fail_fast() -> None:
    """An empty model_alias is surfaced so run_health_check fails fast at startup.

    Empty strings are accepted by the config model and previously reached
    ``run_health_check``, which raised ``No model config with alias '' found!``.
    Only a truly missing attribute should skip the health check.
    """
    config = LLMTextColumnConfig(name="t", prompt=stub_prompt, model_alias="")
    assert config.get_model_aliases() == [""]


@pytest.mark.parametrize(
    "config",
    [
        LLMTextColumnConfig(name="t", prompt=stub_prompt, model_alias=stub_model_alias),
        LLMCodeColumnConfig(name="c", prompt=stub_prompt, code_lang=CodeLang.PYTHON, model_alias=stub_model_alias),
        EmbeddingColumnConfig(name="e", target_column="text", model_alias=stub_model_alias),
        ImageColumnConfig(name="i", prompt="Generate {{ x }}", model_alias=stub_model_alias),
    ],
    ids=["llm-text", "llm-code", "embedding", "image"],
)
def test_get_model_aliases_returns_primary_alias_for_builtins(config: SingleColumnConfig) -> None:
    """Built-in model-backed configs return their primary model_alias by default."""
    assert config.get_model_aliases() == [stub_model_alias]


def test_get_model_aliases_can_be_overridden_for_multi_model_plugins() -> None:
    """A plugin config with multiple model fields can override get_model_aliases()."""

    class _PairwiseJudgeColumnConfig(SingleColumnConfig):
        column_type: Literal["pairwise-judge-test"] = "pairwise-judge-test"
        model_alias: str
        judge_model_alias: str

        @property
        def required_columns(self) -> list[str]:
            return []

        @property
        def side_effect_columns(self) -> list[str]:
            return []

        def get_model_aliases(self) -> list[str]:
            return [self.model_alias, self.judge_model_alias]

    config = _PairwiseJudgeColumnConfig(name="pj", model_alias="primary", judge_model_alias="judge")
    assert config.get_model_aliases() == ["primary", "judge"]


@pytest.mark.parametrize(
    ("dtype", "raw_value", "expected_value", "expected_type"),
    [
        pytest.param("float", 0, 0.0, float, id="int-to-float"),
        pytest.param("int", 0.0, 0, int, id="float-to-int"),
        pytest.param("str", 0.0, "0.0", str, id="float-to-str"),
        pytest.param("str", 42, "42", str, id="int-to-str"),
        pytest.param("bool", 1, True, bool, id="int-to-bool"),
        pytest.param("float", "3.14", 3.14, float, id="str-to-float"),
    ],
)
def test_expression_column_skip_value_coerced_to_dtype(
    dtype: str, raw_value: object, expected_value: object, expected_type: type
) -> None:
    config = ExpressionColumnConfig(
        name="col",
        expr="{{ price }}",
        dtype=dtype,
        skip=SkipConfig(when="{{ flag }}", value=raw_value),
    )
    assert config.skip.value == expected_value
    assert type(config.skip.value) is expected_type


def test_expression_column_skip_value_none_left_alone() -> None:
    config = ExpressionColumnConfig(
        name="col",
        expr="{{ price }}",
        dtype="float",
        skip=SkipConfig(when="{{ flag }}"),
    )
    assert config.skip.value is None


def test_expression_column_skip_value_incompatible_raises() -> None:
    with pytest.raises(ValidationError, match="cannot be converted"):
        ExpressionColumnConfig(
            name="col",
            expr="{{ price }}",
            dtype="int",
            skip=SkipConfig(when="{{ flag }}", value="not-a-number"),
        )


def test_llm_structured_column_config_preserves_custom_schema_override() -> None:
    class Custom(BaseModel):
        @classmethod
        def model_json_schema(cls) -> dict:
            return {"type": "object", "properties": {"amount": {"type": "string"}}}

    config = LLMStructuredColumnConfig(
        name="order", prompt=stub_prompt, output_format=Custom, model_alias=stub_model_alias
    )
    assert config.output_format == Custom.model_json_schema()


def test_llm_structured_column_config_preserves_inherited_schema_generator() -> None:
    class LimitedSchema(GenerateJsonSchema):
        def int_schema(self, schema: Any) -> dict[str, Any]:
            return {**super().int_schema(schema), "maximum": 10}

    class Custom(BaseModel):
        @classmethod
        def model_json_schema(
            cls, *, schema_generator: type[GenerateJsonSchema] = LimitedSchema, **kwargs: Any
        ) -> dict[str, Any]:
            return super().model_json_schema(schema_generator=schema_generator, **kwargs)

    class Order(Custom):
        quantity: int

    config = LLMStructuredColumnConfig(
        name="order", prompt=stub_prompt, output_format=Order, model_alias=stub_model_alias
    )
    assert config.output_format["properties"]["quantity"]["maximum"] == 10


def test_llm_structured_column_config_tags_decimal_fields() -> None:
    """Decimal fields carry their decimal places in the serializable schema, on every pydantic version."""

    class Item(BaseModel):
        price: Decimal = Field(max_digits=3, decimal_places=2)

    class Order(BaseModel):
        total: Decimal = Field(decimal_places=1)
        tip: Decimal | None = None
        item: Item

    config = LLMStructuredColumnConfig(
        name="order", prompt=stub_prompt, output_format=Order, model_alias=stub_model_alias
    )

    properties = config.output_format["properties"]
    plain = {"max_digits": None, "allow_inf_nan": False}
    assert properties["total"][DECIMAL_SCHEMA_KEY] == {"decimal_places": 1, **plain}
    assert properties["tip"]["anyOf"][0][DECIMAL_SCHEMA_KEY] == {"decimal_places": None, **plain}
    assert config.output_format["$defs"]["Item"]["properties"]["price"][DECIMAL_SCHEMA_KEY] == {
        "decimal_places": 2,
        "max_digits": 3,
        "allow_inf_nan": False,
    }
    # Strings are checked by the engine's bounded parser, so no regex is left in the schema.
    assert "pattern" not in properties["total"]["anyOf"][1]


def test_structured_decimal_precision_above_rounding_limit() -> None:
    class Order(BaseModel):
        price: Decimal = Field(decimal_places=30)

    config = LLMStructuredColumnConfig(name="x", prompt=stub_prompt, output_format=Order, model_alias=stub_model_alias)
    assert config.output_format["properties"]["price"][DECIMAL_SCHEMA_KEY]["decimal_places"] == 30


@pytest.mark.parametrize("places", [-1, 1.5, True])
def test_llm_structured_column_config_rejects_unsupported_decimal_places(places: object) -> None:
    output_format = {
        "type": "object",
        "properties": {
            "x": {"anyOf": [{"type": "number"}, {"type": "string"}], DECIMAL_SCHEMA_KEY: {"decimal_places": places}}
        },
    }

    with pytest.raises(ValueError, match="decimal_places for the Decimal field at #/properties/x"):
        LLMStructuredColumnConfig(
            name="x", prompt=stub_prompt, output_format=output_format, model_alias=stub_model_alias
        )


@pytest.mark.parametrize(
    ("tag", "field"),
    [
        (None, DECIMAL_SCHEMA_KEY),
        ([], DECIMAL_SCHEMA_KEY),
        ("decimal", DECIMAL_SCHEMA_KEY),
        ({"max_digits": -1}, "max_digits"),
        ({"max_digits": True}, "max_digits"),
        ({"max_digits": 2.5}, "max_digits"),
        ({"max_digits": "3"}, "max_digits"),
        ({"allow_inf_nan": "false"}, "allow_inf_nan"),
        ({"allow_inf_nan": 0}, "allow_inf_nan"),
        ({"allow_inf_nan": None}, "allow_inf_nan"),
    ],
)
def test_llm_structured_column_config_rejects_malformed_decimal_tags(tag: object, field: str) -> None:
    schema = {"properties": {"lines": {"items": {DECIMAL_SCHEMA_KEY: tag}}}}
    with pytest.raises(ValueError, match=rf"{field} .*#/properties/lines/items"):
        LLMStructuredColumnConfig(name="x", prompt=stub_prompt, output_format=schema, model_alias=stub_model_alias)


@pytest.mark.parametrize(
    "tag", [{}, {"max_digits": 0}, {"max_digits": None, "decimal_places": None, "allow_inf_nan": False}]
)
def test_llm_structured_column_config_accepts_decimal_tag_defaults(tag: dict) -> None:
    schema = {"anyOf": [{"type": "number"}, {"type": "string"}], DECIMAL_SCHEMA_KEY: tag}
    config = LLMStructuredColumnConfig(name="x", prompt=stub_prompt, output_format=schema, model_alias=stub_model_alias)
    assert config.output_format == schema


def test_llm_structured_column_config_leaves_decimal_tags_in_literals_alone() -> None:
    """A tag inside `const` is literal data the user wants back, not a Decimal declaration."""
    output_format = {"const": {DECIMAL_SCHEMA_KEY: {"decimal_places": "two"}}}

    config = LLMStructuredColumnConfig(
        name="x", prompt=stub_prompt, output_format=output_format, model_alias=stub_model_alias
    )

    assert config.output_format == output_format
