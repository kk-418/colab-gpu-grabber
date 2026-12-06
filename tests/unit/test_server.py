"""Unit and integration tests for the GPU monitor HTTP API server."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import cast

import pytest
from rich.console import Console

from colab_grabber.config import MonitorConfig
from colab_grabber.constants import DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS
from colab_grabber.enums import ProbeTransportEnum
from colab_grabber.runner import (
    GpuMetricSnapshot,
    GpuMetricsQueryResult,
    SessionInfo,
    UsageInfo,
)
from colab_grabber.server import (
    MonitorApiService,
    MonitorServerConfig,
    create_monitor_http_server,
)


class _FakeLiveRunner:
    def __init__(self) -> None:
        self.usage_calls = 0
        self.fail_live = False
        self.sessions = [
            SessionInfo(
                name="qwen4-a100-hm",
                endpoint="ep-live-1",
                hardware="A100",
                shape="High-RAM",
                variant="GPU",
            )
        ]

    def get_usage(self) -> UsageInfo:
        self.usage_calls += 1
        if self.fail_live:
            raise RuntimeError("colab auth expired")
        return UsageInfo(
            balance_cu=2400.5,
            usage_rate=8.75,
            active_assignments=len(self.sessions),
        )

    def list_sessions(self) -> list[SessionInfo]:
        if self.fail_live:
            raise RuntimeError("colab auth expired")
        return list(self.sessions)

    def query_gpu_metrics(
        self,
        session_name: str,
        *,
        prefer_exec: bool = False,
        timeout: float = DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    ) -> GpuMetricsQueryResult:
        del session_name, timeout
        return GpuMetricsQueryResult(
            ok=True,
            gpus=(
                GpuMetricSnapshot(
                    gpu_index=0,
                    gpu_name="NVIDIA A100-SXM4-80GB",
                    utilization_gpu_pct=62.0,
                    utilization_memory_pct=41.0,
                    memory_used_mib=61440.0,
                    memory_total_mib=81920.0,
                    temperature_c=59.0,
                    power_draw_w=245.0,
                    power_limit_w=400.0,
                ),
            ),
            transport=ProbeTransportEnum.EXEC
            if prefer_exec
            else ProbeTransportEnum.SSH,
        )


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, object] | None = None,
) -> tuple[int, dict[str, str], str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        return int(exc.code), resp_headers, exc.read().decode("utf-8")


def test_monitor_http_server_end_to_end(tmp_path: Path) -> None:
    db_file = tmp_path / "api_metrics.db"
    static_dir = tmp_path / "dist"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>OK</body></html>")

    runner = _FakeLiveRunner()
    cfg = MonitorServerConfig(
        host="127.0.0.1",
        port=8788,
        db_path=db_file,
        collect=False,
        monitor_config=MonitorConfig(session_name="auto", db_path=db_file),
        live_cache_seconds=60.0,
        static_dir=static_dir,
    )
    service = MonitorApiService(runner, cfg, console=Console(quiet=True))
    server = create_monitor_http_server(service, "127.0.0.1", 0, static_dir=static_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    try:
        # 1. Health & CORS preflight
        status, headers, raw = _http_request(f"{base_url}/api/v1/health")
        assert status == 200
        assert headers.get("access-control-allow-origin") == "*"
        health = cast(dict[str, object], json.loads(raw))
        assert health["ok"] is True
        assert health["db_exists"] is False

        opt_status, opt_headers, _ = _http_request(
            f"{base_url}/api/v1/metrics", method="OPTIONS"
        )
        assert opt_status == 204
        assert "POST" in opt_headers.get("access-control-allow-methods", "")

        # 2. Missing DB returns empty payload without creating file
        m_status, _, m_raw = _http_request(f"{base_url}/api/v1/metrics")
        assert m_status == 200
        assert not db_file.exists()
        empty_metrics = cast(dict[str, object], json.loads(m_raw))
        assert empty_metrics["db_exists"] is False
        assert empty_metrics["samples"] == []

        # 3. Trigger sample writes to SQLite and shows up in /metrics
        s_status, _, s_raw = _http_request(
            f"{base_url}/api/v1/sample", method="POST", body={}
        )
        assert s_status == 200
        sample_resp = cast(dict[str, object], json.loads(s_raw))
        assert sample_resp["ok"] is True
        assert sample_resp["written_rows"] == 1
        assert db_file.is_file()

        m2_status, _, m2_raw = _http_request(
            f"{base_url}/api/v1/metrics?session=qwen4-a100-hm&hours=24&limit=10"
        )
        assert m2_status == 200
        m2_payload = cast(dict[str, object], json.loads(m2_raw))
        assert m2_payload["db_exists"] is True
        assert m2_payload["sessions"] == ["qwen4-a100-hm"]
        summary = cast(dict[str, object], m2_payload["summary"])
        assert summary["ok_samples"] == 1
        assert summary["avg_gpu_util_pct"] == pytest.approx(62.0)

        # Invalid limit returns 400
        bad_status, _, _ = _http_request(f"{base_url}/api/v1/metrics?limit=0")
        assert bad_status == 400

        # 4. Live endpoint caching, refresh, and graceful error handling
        l1_status, _, l1_raw = _http_request(f"{base_url}/api/v1/live")
        assert l1_status == 200
        l1 = cast(dict[str, object], json.loads(l1_raw))
        assert l1["ok"] is True
        assert l1["cached"] is False
        assert runner.usage_calls == 1

        l2_status, _, l2_raw = _http_request(f"{base_url}/api/v1/live")
        assert l2_status == 200
        l2 = cast(dict[str, object], json.loads(l2_raw))
        assert l2["cached"] is True
        assert runner.usage_calls == 1

        l3_status, _, l3_raw = _http_request(f"{base_url}/api/v1/live?refresh=1")
        assert l3_status == 200
        l3 = cast(dict[str, object], json.loads(l3_raw))
        assert l3["cached"] is False
        assert runner.usage_calls == 2

        runner.fail_live = True
        l4_status, _, l4_raw = _http_request(f"{base_url}/api/v1/live?refresh=1")
        assert l4_status == 200
        l4 = cast(dict[str, object], json.loads(l4_raw))
        assert l4["ok"] is False
        assert "colab auth expired" in str(l4["error"])

        # 5. Static serving and path traversal guard
        idx_status, _, idx_raw = _http_request(f"{base_url}/")
        assert idx_status == 200
        assert "<body>OK</body>" in idx_raw

        trav_status, _, _ = _http_request(f"{base_url}/..%2F..%2Fetc%2Fpasswd")
        assert trav_status == 403
    finally:
        server.shutdown()
        server.server_close()


def test_rundeck_discovery_manifests_match_contract() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assert not (repo_root / "package.json").exists()
    assert not (repo_root / "pnpm-workspace.yaml").exists()

    expected = [
        ("monitor-api", "colab-monitor-api", "8788"),
        ("web", "colab-monitor-web", "5178"),
    ]
    for folder, service_name, port in expected:
        svc_dir = repo_root / folder
        pkg = json.loads((svc_dir / "package.json").read_text(encoding="utf-8"))
        assert pkg["name"] == service_name
        assert isinstance(pkg["scripts"]["dev"], str)
        assert (svc_dir / "pnpm-lock.yaml").is_file()

        rundeck_text = (svc_dir / ".rundeck.yml").read_text(encoding="utf-8")
        assert f"name: {service_name}" in rundeck_text
        assert "profile: pnpm-dev" in rundeck_text
        assert f"port: '{port}'" in rundeck_text
