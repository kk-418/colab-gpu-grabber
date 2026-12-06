"""Unit tests for workflow-console model and credential synchronization."""

import io
import json
import urllib.error
import urllib.request
from email.message import Message
from typing import cast

from colab_grabber.config import WorkflowConsoleConfig
from colab_grabber.workflow_console import (
    HttpOpenerFn,
    HttpResponseProtocol,
    disable_workflow_console_credential,
    sync_workflow_console,
)


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, object], status: int = 200) -> None:
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _make_opener(
    routes: list[tuple[str, str, dict[str, object]]],
    recorded: list[tuple[str, str, dict[str, object] | None]],
) -> HttpOpenerFn:
    def fake_opener(
        request: urllib.request.Request,
        timeout: float = 15.0,
    ) -> HttpResponseProtocol:
        del timeout
        method = request.get_method()
        url = request.full_url
        body = (
            cast(dict[str, object], json.loads(request.data.decode("utf-8")))
            if isinstance(request.data, bytes)
            else None
        )
        recorded.append((method, url, body))
        for expected_method, expected_suffix, resp_payload in routes:
            if method == expected_method and url.endswith(expected_suffix):
                return _FakeHttpResponse(resp_payload)
        raise AssertionError(f"Unexpected request: {method} {url}")

    return fake_opener


def test_sync_workflow_console_creates_model_and_credential() -> None:
    recorded: list[tuple[str, str, dict[str, object] | None]] = []
    routes: list[tuple[str, str, dict[str, object]]] = [
        ("GET", "/api/v1/health", {"ok": True}),
        (
            "PUT",
            "/api/v1/engine-models",
            {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "enabled": True},
        ),
        ("GET", "/api/v1/credentials?engine=qwen", {"items": []}),
        ("POST", "/api/v1/credentials", {"id": "cred-1", "name": "qwen-colab"}),
        ("POST", "/api/v1/credentials/cred-1/clear-cooldown", {"status": "active"}),
        ("POST", "/api/v1/credentials/cred-1/probe", {"ok": True, "error": None}),
    ]
    res = sync_workflow_console(
        WorkflowConsoleConfig(),
        model="Qwen/Qwen4-35B-A3B-FP8",
        api_key="sk-qwen4-secret123",
        local_port=8000,
        hardware_label="A100",
        opener=_make_opener(routes, recorded),
    )

    assert res.ok is True
    assert res.credential_id == "cred-1"
    assert res.credential_name == "qwen-colab"
    assert res.probed is True
    post_cred = next(
        item
        for item in recorded
        if item[0] == "POST" and item[1].endswith("/credentials")
    )
    assert post_cred[2] is not None
    assert post_cred[2]["secret_value"] == "sk-qwen4-secret123"
    assert post_cred[2]["base_url"] == "http://127.0.0.1:8000/v1"


def test_sync_workflow_console_updates_existing_by_base_url_and_preserves_name() -> (
    None
):
    recorded: list[tuple[str, str, dict[str, object] | None]] = []
    existing = {
        "id": "01EXIST",
        "name": "qwen-colab-a100",
        "base_url": "http://127.0.0.1:8000/v1",
        "model_grants": [
            {
                "model_id": "Qwen/Qwen4-35B-A3B-FP8",
                "allowed_efforts": None,
                "enabled": True,
            }
        ],
    }
    routes: list[tuple[str, str, dict[str, object]]] = [
        ("GET", "/api/v1/health", {"ok": True}),
        (
            "PUT",
            "/api/v1/engine-models",
            {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "enabled": True},
        ),
        ("GET", "/api/v1/credentials?engine=qwen", {"items": [existing]}),
        (
            "PUT",
            "/api/v1/credentials/01EXIST",
            {"id": "01EXIST", "name": "qwen-colab-a100"},
        ),
        ("POST", "/api/v1/credentials/01EXIST/clear-cooldown", {"status": "active"}),
        ("POST", "/api/v1/credentials/01EXIST/probe", {"ok": True, "error": None}),
    ]
    res = sync_workflow_console(
        WorkflowConsoleConfig(credential_name="qwen-colab"),
        model="Qwen/Qwen4-35B-A3B-FP8",
        api_key="sk-qwen4-rotated",
        local_port=8000,
        opener=_make_opener(routes, recorded),
    )

    assert res.ok is True
    assert res.credential_id == "01EXIST"
    assert res.credential_name == "qwen-colab-a100"
    put_cred = next(
        item
        for item in recorded
        if item[0] == "PUT" and item[1].endswith("/credentials/01EXIST")
    )
    assert put_cred[2] is not None
    assert put_cred[2]["name"] == "qwen-colab-a100"
    assert put_cred[2]["status"] == "active"
    assert put_cred[2]["secret_value"] == "sk-qwen4-rotated"


def test_sync_workflow_console_redacts_secret_on_http_error() -> None:
    secret = "sk-qwen4-topsecret999"

    def failing_opener(
        request: urllib.request.Request,
        timeout: float = 15.0,
    ) -> HttpResponseProtocol:
        del timeout
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "Internal Server Error",
            Message(),
            io.BytesIO(f"leaked {secret}".encode()),
        )

    res = sync_workflow_console(
        WorkflowConsoleConfig(),
        model="Qwen/Qwen4-35B-A3B-FP8",
        api_key=secret,
        local_port=8000,
        opener=failing_opener,
    )
    assert res.ok is False
    assert secret not in res.detail
    assert "[REDACTED]" in res.detail


def test_disable_workflow_console_credential() -> None:
    recorded: list[tuple[str, str, dict[str, object] | None]] = []
    existing = {
        "id": "01EXIST",
        "name": "qwen-colab-a100",
        "engine": "qwen",
        "auth_mode": "api_key",
        "priority": 100,
        "base_url": "http://127.0.0.1:8000/v1",
        "secret_source": "encrypted_db",
        "secret_ref": None,
        "secret_env_override": None,
        "extra_env": {},
        "extra_settings": {},
        "model_grants": [
            {
                "model_id": "Qwen/Qwen4-35B-A3B-FP8",
                "allowed_efforts": None,
                "enabled": True,
            }
        ],
        "max_concurrency": 4,
        "status": "active",
    }
    routes: list[tuple[str, str, dict[str, object]]] = [
        ("GET", "/api/v1/credentials?engine=qwen", {"items": [existing]}),
        ("PUT", "/api/v1/credentials/01EXIST", {"id": "01EXIST", "status": "disabled"}),
    ]
    ok, detail = disable_workflow_console_credential(
        WorkflowConsoleConfig(),
        local_port=8000,
        opener=_make_opener(routes, recorded),
    )

    assert ok is True
    assert "qwen-colab-a100" in detail
    put_req = recorded[-1]
    assert put_req[0] == "PUT"
    assert put_req[2] is not None
    assert put_req[2]["status"] == "disabled"
    assert put_req[2]["secret_value"] is None
