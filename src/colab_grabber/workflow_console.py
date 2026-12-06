"""HTTP client helpers to sync Colab Qwen4 credentials into workflow-console."""

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

from colab_grabber.config import WorkflowConsoleConfig
from colab_grabber.constants import (
    DEFAULT_QWEN4_DEFAULT_EFFORT,
    DEFAULT_QWEN4_EFFORTS,
    DEFAULT_QWEN4_MODEL,
    DEFAULT_VLLM_PORT,
    DEFAULT_WF_ENGINE,
)


class HttpResponseProtocol(Protocol):
    """Minimal HTTP response protocol returned by `urllib.request.urlopen`."""

    status: int

    def read(self) -> bytes:
        """Read the full response body."""
        ...

    def __enter__(self) -> "HttpResponseProtocol": ...

    def __exit__(self, *args: object) -> object: ...


HttpOpenerFn = Callable[..., HttpResponseProtocol]


class WorkflowConsoleError(RuntimeError):
    """Raised when a workflow-console HTTP API request fails."""


@dataclass(frozen=True)
class WorkflowSyncResult:
    """Outcome of syncing model and credential metadata into workflow-console."""

    ok: bool
    credential_id: str | None
    credential_name: str
    model_id: str
    base_url: str
    probed: bool
    detail: str


def _redact_secret(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _request_json(
    method: str,
    url: str,
    *,
    payload: dict[str, object] | None = None,
    timeout_seconds: float = 15.0,
    secret_to_redact: str | None = None,
    opener: HttpOpenerFn = urllib.request.urlopen,
) -> dict[str, object]:
    data = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener(request, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        safe_body = _redact_secret(err_body, secret_to_redact)
        raise WorkflowConsoleError(
            f"{method} {url} 返回 HTTP {exc.code}: {safe_body[:240]}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        safe_err = _redact_secret(str(exc), secret_to_redact)
        raise WorkflowConsoleError(
            f"无法连接 workflow-console ({url}): {safe_err}"
        ) from exc

    if not raw_bytes:
        return {}
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except ValueError as exc:
        raise WorkflowConsoleError(f"{method} {url} 返回非 JSON 响应") from exc
    if not isinstance(parsed, dict):
        raise WorkflowConsoleError(f"{method} {url} 返回非对象 JSON")
    return cast(dict[str, object], parsed)


def _find_matching_credential(
    items: list[object],
    *,
    credential_name: str,
    target_base_url: str,
) -> tuple[dict[str, object] | None, str]:
    dicts = [cast(dict[str, object], item) for item in items if isinstance(item, dict)]
    for item in dicts:
        if item.get("name") == credential_name:
            return item, credential_name
    for item in dicts:
        if item.get("base_url") == target_base_url:
            existing_name = item.get("name")
            resolved_name = (
                existing_name
                if isinstance(existing_name, str) and existing_name.strip()
                else credential_name
            )
            return item, resolved_name
    return None, credential_name


def _merge_model_grants(
    existing_grants: object,
    model_id: str,
) -> list[dict[str, object]]:
    merged: list[dict[str, object]] = []
    seen_models: set[str] = set()
    if isinstance(existing_grants, list):
        for grant in existing_grants:
            if not isinstance(grant, dict):
                continue
            gid = grant.get("model_id")
            if not isinstance(gid, str) or not gid.strip() or gid in seen_models:
                continue
            seen_models.add(gid)
            if gid == model_id:
                merged.append(
                    {
                        "model_id": gid,
                        "allowed_efforts": grant.get("allowed_efforts"),
                        "enabled": True,
                    }
                )
            else:
                merged.append(
                    {
                        "model_id": gid,
                        "allowed_efforts": grant.get("allowed_efforts"),
                        "enabled": bool(grant.get("enabled", True)),
                    }
                )
    if model_id not in seen_models:
        merged.append(
            {
                "model_id": model_id,
                "allowed_efforts": None,
                "enabled": True,
            }
        )
    return merged


def _build_display_name(model: str, hardware_label: str | None) -> str:
    hw_suffix = f"Colab {hardware_label}" if hardware_label else "Colab"
    if model == DEFAULT_QWEN4_MODEL:
        return f"Qwen4 35B-A3B FP8 ({hw_suffix})"
    return f"{model} ({hw_suffix})"


def sync_workflow_console(
    config: WorkflowConsoleConfig,
    *,
    model: str,
    api_key: str,
    local_port: int,
    hardware_label: str | None = None,
    opener: HttpOpenerFn = urllib.request.urlopen,
) -> WorkflowSyncResult:
    """Register/update the Qwen4 model and encrypted credential in workflow-console."""
    api_root = config.base_url.rstrip("/") + "/api/v1"
    local_v1_url = f"http://127.0.0.1:{local_port}/v1"

    try:
        health = _request_json(
            "GET",
            f"{api_root}/health",
            timeout_seconds=config.timeout_seconds,
            secret_to_redact=api_key,
            opener=opener,
        )
        if health.get("ok") is not True:
            raise WorkflowConsoleError(f"health 检查异常: {health}")

        model_payload: dict[str, object] = {
            "engine": DEFAULT_WF_ENGINE,
            "model_id": model,
            "display_name": _build_display_name(model, hardware_label),
            "effort_mode": "cli_flag",
            "supported_efforts": list(DEFAULT_QWEN4_EFFORTS),
            "default_effort": DEFAULT_QWEN4_DEFAULT_EFFORT,
            "enabled": True,
            "max_concurrency": None,
        }
        _request_json(
            "PUT",
            f"{api_root}/engine-models",
            payload=model_payload,
            timeout_seconds=config.timeout_seconds,
            secret_to_redact=api_key,
            opener=opener,
        )

        creds_resp = _request_json(
            "GET",
            f"{api_root}/credentials?engine={urllib.parse.quote(DEFAULT_WF_ENGINE)}",
            timeout_seconds=config.timeout_seconds,
            secret_to_redact=api_key,
            opener=opener,
        )
        raw_items = creds_resp.get("items")
        items = raw_items if isinstance(raw_items, list) else []
        existing, target_name = _find_matching_credential(
            items,
            credential_name=config.credential_name,
            target_base_url=local_v1_url,
        )

        base_cred_payload: dict[str, object] = {
            "name": target_name,
            "engine": DEFAULT_WF_ENGINE,
            "auth_mode": "api_key",
            "priority": config.priority,
            "base_url": local_v1_url,
            "secret_source": "encrypted_db",
            "secret_ref": None,
            "secret_env_override": None,
            "secret_value": api_key,
            "extra_env": {},
            "extra_settings": {},
            "model_grants": _merge_model_grants(
                existing.get("model_grants") if existing else None,
                model,
            ),
            "max_concurrency": config.max_concurrency,
        }

        if existing is not None and isinstance(existing.get("id"), str):
            cred_id = cast(str, existing["id"])
            cred_view = _request_json(
                "PUT",
                f"{api_root}/credentials/{urllib.parse.quote(cred_id)}",
                payload={**base_cred_payload, "status": "active"},
                timeout_seconds=config.timeout_seconds,
                secret_to_redact=api_key,
                opener=opener,
            )
        else:
            cred_view = _request_json(
                "POST",
                f"{api_root}/credentials",
                payload=base_cred_payload,
                timeout_seconds=config.timeout_seconds,
                secret_to_redact=api_key,
                opener=opener,
            )

        cred_id_raw = cred_view.get("id")
        if not isinstance(cred_id_raw, str) or not cred_id_raw:
            raise WorkflowConsoleError("凭据响应缺少 id 字段")

        try:
            _request_json(
                "POST",
                f"{api_root}/credentials/{urllib.parse.quote(cred_id_raw)}/clear-cooldown",
                payload={},
                timeout_seconds=config.timeout_seconds,
                secret_to_redact=api_key,
                opener=opener,
            )
        except WorkflowConsoleError:
            pass

        probe_resp = _request_json(
            "POST",
            f"{api_root}/credentials/{urllib.parse.quote(cred_id_raw)}/probe",
            payload={},
            timeout_seconds=config.timeout_seconds,
            secret_to_redact=api_key,
            opener=opener,
        )
        probed = probe_resp.get("ok") is True
        probe_err = probe_resp.get("error")
        detail = (
            "已同步并探测就绪"
            if probed
            else f"已同步，但 probe 返回失败: {probe_err or 'unknown'}"
        )
        return WorkflowSyncResult(
            ok=True,
            credential_id=cred_id_raw,
            credential_name=target_name,
            model_id=model,
            base_url=local_v1_url,
            probed=probed,
            detail=detail,
        )
    except WorkflowConsoleError as exc:
        return WorkflowSyncResult(
            ok=False,
            credential_id=None,
            credential_name=config.credential_name,
            model_id=model,
            base_url=local_v1_url,
            probed=False,
            detail=str(exc),
        )


def disable_workflow_console_credential(
    config: WorkflowConsoleConfig,
    *,
    local_port: int = DEFAULT_VLLM_PORT,
    opener: HttpOpenerFn = urllib.request.urlopen,
) -> tuple[bool, str]:
    """Mark the matching Colab Qwen4 credential disabled when stopping a session."""
    api_root = config.base_url.rstrip("/") + "/api/v1"
    local_v1_url = f"http://127.0.0.1:{local_port}/v1"

    try:
        creds_resp = _request_json(
            "GET",
            f"{api_root}/credentials?engine={urllib.parse.quote(DEFAULT_WF_ENGINE)}",
            timeout_seconds=config.timeout_seconds,
            opener=opener,
        )
        raw_items = creds_resp.get("items")
        items = raw_items if isinstance(raw_items, list) else []
        existing, target_name = _find_matching_credential(
            items,
            credential_name=config.credential_name,
            target_base_url=local_v1_url,
        )
        if existing is None or not isinstance(existing.get("id"), str):
            return True, "未发现关联的 workflow-console 凭据，无需禁用"
        if existing.get("status") == "disabled":
            return True, f"凭据 {target_name} 已处于 disabled 状态"

        cred_id = cast(str, existing["id"])
        grants_raw = existing.get("model_grants")
        grants: list[dict[str, object]] = []
        if isinstance(grants_raw, list):
            for grant in grants_raw:
                if isinstance(grant, dict) and isinstance(grant.get("model_id"), str):
                    grants.append(
                        {
                            "model_id": grant["model_id"],
                            "allowed_efforts": grant.get("allowed_efforts"),
                            "enabled": bool(grant.get("enabled", True)),
                        }
                    )

        payload: dict[str, object] = {
            "name": target_name,
            "engine": existing.get("engine", DEFAULT_WF_ENGINE),
            "auth_mode": existing.get("auth_mode", "api_key"),
            "priority": existing.get("priority", config.priority),
            "base_url": existing.get("base_url", local_v1_url),
            "secret_source": existing.get("secret_source", "encrypted_db"),
            "secret_ref": existing.get("secret_ref"),
            "secret_env_override": existing.get("secret_env_override"),
            "secret_value": None,
            "extra_env": existing.get("extra_env") or {},
            "extra_settings": existing.get("extra_settings") or {},
            "model_grants": grants,
            "max_concurrency": existing.get("max_concurrency", config.max_concurrency),
            "status": "disabled",
        }
        _request_json(
            "PUT",
            f"{api_root}/credentials/{urllib.parse.quote(cred_id)}",
            payload=payload,
            timeout_seconds=config.timeout_seconds,
            opener=opener,
        )
        return True, f"已自动禁用 workflow-console 凭据 {target_name} ({cred_id})"
    except WorkflowConsoleError as exc:
        return False, str(exc)
