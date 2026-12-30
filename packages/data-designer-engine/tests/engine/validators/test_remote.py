# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from pytest_httpx import HTTPXMock

import data_designer.lazy_heavy_imports as lazy
from data_designer.config.validator_params import RemoteValidatorParams
from data_designer.engine.validators.remote import (
    RemoteEndpointClient,
    RemoteValidator,
)

if TYPE_CHECKING:
    import httpx


@pytest.fixture()
def stub_data() -> list[dict]:
    return [{"text": "Sample text", "id": 1}]


def test_validate_with_remote_endpoint(httpx_mock: HTTPXMock, stub_data: list[dict]):
    # Setup mock response
    httpx_mock.add_response(
        method="POST", url="http://localhost:8080", json={"data": [{"is_valid": True, "confidence": "0.98"}]}
    )

    validator = RemoteValidator(
        RemoteValidatorParams(
            endpoint_url="http://localhost:8080",
        )
    )

    results = validator.run_validation(stub_data)

    # Verify results
    assert len(results) == 1
    assert results[0].is_valid is True
    assert results[0].confidence == "0.98"


def test_remote_endpoint_client(httpx_mock: HTTPXMock):
    # Add custom callback response that tests auth and parses content
    def custom_response_callback(request: httpx.Request):
        content = request.read().decode("utf-8")
        parsed_content = json.loads(content)

        return lazy.httpx.Response(status_code=200, json={"sample_text": parsed_content["sample_content"]["text"]})

    httpx_mock.add_callback(custom_response_callback)

    client = RemoteEndpointClient(
        config=RemoteValidatorParams(
            endpoint_url="http://localhost:8080",
        ),
    )
    response = client.post_to_remote_endpoint({"sample_content": {"text": ["Sample text"]}})
    assert response["sample_text"] == ["Sample text"]


@pytest.fixture()
def no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("httpx_retries.Retry.sleep", lambda self, response: None)


@pytest.mark.usefixtures("no_retry_sleep")
@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
def test_remote_validator_retries_post_on_retryable_status(
    httpx_mock: HTTPXMock, stub_data: list[dict], status_code: int
) -> None:
    httpx_mock.add_response(method="POST", url="http://localhost:8080", status_code=status_code)
    httpx_mock.add_response(method="POST", url="http://localhost:8080", json={"data": [{"is_valid": True}]})

    validator = RemoteValidator(RemoteValidatorParams(endpoint_url="http://localhost:8080", max_retries=3))

    results = validator.run_validation(stub_data)

    assert len(httpx_mock.get_requests()) == 2
    assert results[0].is_valid is True


@pytest.mark.usefixtures("no_retry_sleep")
def test_remote_validator_stops_after_max_retries(httpx_mock: HTTPXMock, stub_data: list[dict]) -> None:
    httpx_mock.add_response(method="POST", url="http://localhost:8080", status_code=503, is_reusable=True)

    validator = RemoteValidator(RemoteValidatorParams(endpoint_url="http://localhost:8080", max_retries=2))

    with pytest.raises(lazy.httpx.HTTPStatusError):
        validator.run_validation(stub_data)

    assert len(httpx_mock.get_requests()) == 3


def test_remote_validator_no_retry_when_max_retries_is_zero(httpx_mock: HTTPXMock, stub_data: list[dict]) -> None:
    httpx_mock.add_response(method="POST", url="http://localhost:8080", status_code=503)

    validator = RemoteValidator(RemoteValidatorParams(endpoint_url="http://localhost:8080", max_retries=0))

    with pytest.raises(lazy.httpx.HTTPStatusError):
        validator.run_validation(stub_data)

    assert len(httpx_mock.get_requests()) == 1


def test_remote_validator_does_not_retry_client_errors(httpx_mock: HTTPXMock, stub_data: list[dict]) -> None:
    httpx_mock.add_response(method="POST", url="http://localhost:8080", status_code=400)

    validator = RemoteValidator(RemoteValidatorParams(endpoint_url="http://localhost:8080", max_retries=3))

    with pytest.raises(lazy.httpx.HTTPStatusError):
        validator.run_validation(stub_data)

    assert len(httpx_mock.get_requests()) == 1
