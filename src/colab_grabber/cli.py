"""Typer CLI entrypoint for `colab-grab`."""

import json
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from colab_grabber import __version__
from colab_grabber.config import (
    DeployConfig,
    GrabConfig,
    MonitorConfig,
    WorkflowConsoleConfig,
    parse_gpu_targets,
)
from colab_grabber.constants import (
    AUTO_SESSION_KEYWORD,
    DEFAULT_DEPLOY_WAIT_SECONDS,
    DEFAULT_GPU_SPEC,
    DEFAULT_INTERVAL_SECONDS,
    DEFAULT_JITTER_SECONDS,
    DEFAULT_MAX_BACKOFF_SECONDS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_METRICS_HOURS,
    DEFAULT_METRICS_LIMIT,
    DEFAULT_MIN_CU,
    DEFAULT_MONITOR_API_HOST,
    DEFAULT_MONITOR_API_PORT,
    DEFAULT_MONITOR_INTERVAL_SECONDS,
    DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    DEFAULT_QWEN4_MODEL,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_SESSION_NAME,
    DEFAULT_VLLM_PORT,
    DEFAULT_WF_CREDENTIAL_NAME,
    DEFAULT_WORKFLOW_CONSOLE_URL,
    MAX_ALLOWED_CONCURRENCY,
    MIN_MONITOR_INTERVAL_SECONDS,
    TUNNEL_MONITOR_INITIAL_DELAY_SECONDS,
)
from colab_grabber.deployer import deploy_qwen4, generate_api_key, run_ssh_tunnel
from colab_grabber.enums import (
    NVFP4_CAPABLE_ACCELERATORS,
    AcceleratorEnum,
    MonitorSampleStatusEnum,
)
from colab_grabber.grabber import GpuGrabber, GrabReport
from colab_grabber.metrics_store import (
    GpuLoadSample,
    GpuMetricsStore,
    GpuMetricsSummary,
    resolve_metrics_db_path,
)
from colab_grabber.monitor import BackgroundGpuMonitor, GpuMonitor
from colab_grabber.notifier import notify_macos
from colab_grabber.runner import (
    ColabBinaryNotFoundError,
    ColabCliRunner,
    GpuHardwareInfo,
    resolve_active_session,
)
from colab_grabber.server import (
    MonitorServerConfig,
    build_server_monitor_config,
    run_monitor_server,
)
from colab_grabber.workflow_console import (
    disable_workflow_console_credential,
    sync_workflow_console,
)

app = typer.Typer(
    name="colab-grab",
    help="负责任的 Google Colab GPU 自动抢卡与 Qwen4 一键部署工具。",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
_console = Console()


def _create_runner(colab_bin: str | None) -> ColabCliRunner:
    try:
        return ColabCliRunner(colab_binary=colab_bin)
    except ColabBinaryNotFoundError as exc:
        _console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


def _infer_nvfp4_support(
    target_acc: AcceleratorEnum | None,
    hardware: GpuHardwareInfo | None,
) -> bool:
    if hardware is not None:
        hw_upper = hardware.name.upper()
        if any(
            tag in hw_upper for tag in ("H100", "B200", "BLACKWELL", "RTX PRO 6000")
        ):
            return True
        if any(tag in hw_upper for tag in ("A100", "L4", "T4")):
            return False
    if target_acc is not None:
        return target_acc in NVFP4_CAPABLE_ACCELERATORS
    return False


def _print_grab_success(report: GrabReport, port: int) -> None:
    hw_str = (
        f"{report.hardware.name} ({report.hardware.memory_gb:.1f} GB)"
        if report.hardware is not None
        else (report.target.label if report.target is not None else "Unknown")
    )
    status_label = "已复用现有会话" if report.reused else "抢卡成功"
    summary = (
        f"[bold green]{status_label}[/bold green]\n"
        f"会话名: [cyan]{report.session_name}[/cyan]\n"
        f"硬件配置: [yellow]{hw_str}[/yellow]\n"
        f"尝试次数: {report.attempts} | 耗时: {report.elapsed_seconds:.1f}s\n\n"
        "[bold]常用后续命令:[/bold]\n"
        f"  SSH 登录:  colab ssh -s {report.session_name}\n"
        f"  部署 Qwen4: colab-grab deploy-qwen4 -s {report.session_name} -p {port}\n"
        f"  端口转发:  colab-grab tunnel -s {report.session_name} -p {port}\n"
        f"  停止释放:  colab-grab stop -s {report.session_name}"
    )
    _console.print(Panel(summary, title="Colab GPU Ready", border_style="green"))


def _resolve_session_arg(runner: ColabCliRunner, requested: str) -> str:
    req = requested.strip()
    if req and req.lower() != AUTO_SESSION_KEYWORD:
        try:
            sessions = runner.list_sessions()
        except RuntimeError:
            return req
        if not sessions:
            return req
        try:
            return resolve_active_session(sessions, req)
        except ValueError as exc:
            _console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc

    try:
        sessions = runner.list_sessions()
        resolved = resolve_active_session(sessions, req or AUTO_SESSION_KEYWORD)
    except (RuntimeError, ValueError) as exc:
        _console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    _console.print(f"[cyan]自动选中活跃 Colab 会话: {resolved}[/cyan]")
    return resolved


def _print_qwen_code_usage(
    session_name: str,
    model: str,
    port: int,
    api_key: str,
) -> None:
    key_display = api_key if api_key else "local"
    usage_text = (
        "[bold green]Qwen4 vLLM 服务已就绪[/bold green]\n\n"
        "[bold]1) 新开本机终端建立 SSH 端口转发:[/bold]\n"
        f"  colab-grab tunnel -s {session_name} -p {port}\n\n"
        "[bold]2) 在项目目录启动 Qwen Code:[/bold]\n"
        f'  OPENAI_BASE_URL="http://127.0.0.1:{port}/v1" \\\n'
        f'  OPENAI_API_KEY="{key_display}" \\\n'
        f'  OPENAI_MODEL="{model}" \\\n'
        "  qwen\n\n"
        "[bold]3) 用完务必释放 GPU（停止扣算力单元）:[/bold]\n"
        f"  colab-grab stop -s {session_name}"
    )
    _console.print(Panel(usage_text, title="Qwen Code 接入指南", border_style="cyan"))


def _build_tunnel_monitor_config(
    session_name: str,
    *,
    enabled: bool,
    interval_seconds: float,
    db_path: str | None,
) -> MonitorConfig | None:
    if not enabled:
        return None
    return MonitorConfig(
        session_name=session_name,
        interval_seconds=interval_seconds,
        db_path=resolve_metrics_db_path(db_path),
        initial_delay_seconds=TUNNEL_MONITOR_INITIAL_DELAY_SECONDS,
    )


def _run_tunnel_with_optional_monitor(
    runner: ColabCliRunner,
    *,
    session_name: str,
    local_port: int,
    remote_port: int,
    auto_reconnect: bool,
    force: bool,
    monitor_config: MonitorConfig | None,
) -> int:
    if monitor_config is None:
        return run_ssh_tunnel(
            colab_binary=runner.colab_binary,
            session_name=session_name,
            local_port=local_port,
            remote_port=remote_port,
            auto_reconnect=auto_reconnect,
            force=force,
            console=_console,
        )

    resolved_db = resolve_metrics_db_path(monitor_config.db_path)
    store = GpuMetricsStore(resolved_db)
    _console.print(
        f"[dim]后台 GPU 负载监控已启用: 每 {monitor_config.interval_seconds:.0f}s "
        f"采集一次 -> {resolved_db}[/dim]"
    )
    with BackgroundGpuMonitor(runner, store, monitor_config, console=_console):
        return run_ssh_tunnel(
            colab_binary=runner.colab_binary,
            session_name=session_name,
            local_port=local_port,
            remote_port=remote_port,
            auto_reconnect=auto_reconnect,
            force=force,
            console=_console,
        )


def _deploy_and_wire_pipeline(
    runner: ColabCliRunner,
    deploy_cfg: DeployConfig,
    *,
    local_port: int,
    hardware_label: str | None,
    wf_config: WorkflowConsoleConfig | None,
    notify: bool,
    start_tunnel: bool,
    monitor_config: MonitorConfig | None = None,
) -> None:
    _console.print(
        f"[cyan]正在会话 '{deploy_cfg.session_name}' 部署 {deploy_cfg.model} "
        f"(nvfp4_kv={deploy_cfg.enable_nvfp4}, wait={deploy_cfg.wait_ready_seconds}s)，"
        "首次下载约需 5-12 分钟...[/cyan]"
    )
    result = deploy_qwen4(runner, deploy_cfg)
    if result.returncode != 0:
        _console.print(
            f"[red]vLLM 部署失败 (exit={result.returncode}):\n"
            f"{result.combined_output}[/red]"
        )
        raise typer.Exit(code=1)

    if wf_config is not None:
        sync_res = sync_workflow_console(
            wf_config,
            model=deploy_cfg.model,
            api_key=deploy_cfg.api_key,
            local_port=local_port,
            hardware_label=hardware_label,
        )
        if sync_res.ok:
            wf_panel = (
                f"[bold green]workflow-console 已同步[/bold green]\n"
                f"凭据名称: [cyan]{sync_res.credential_name}[/cyan] "
                f"({sync_res.credential_id})\n"
                f"模型: [yellow]{sync_res.model_id}[/yellow]\n"
                f"端点: {sync_res.base_url}\n"
                f"状态: {sync_res.detail}"
            )
            _console.print(
                Panel(wf_panel, title="Workflow Console Sync", border_style="green")
            )
        else:
            _console.print(
                f"[yellow]workflow-console 同步跳过/失败（不影响服务）: "
                f"{sync_res.detail}[/yellow]"
            )

    _print_qwen_code_usage(
        session_name=deploy_cfg.session_name,
        model=deploy_cfg.model,
        port=local_port,
        api_key=deploy_cfg.api_key,
    )

    if notify:
        notify_macos(
            "Qwen4 服务已就绪",
            f"会话 {deploy_cfg.session_name} ({deploy_cfg.model}) "
            f"已启动，端口 {local_port}",
        )

    if start_tunnel:
        code = _run_tunnel_with_optional_monitor(
            runner,
            session_name=deploy_cfg.session_name,
            local_port=local_port,
            remote_port=deploy_cfg.port,
            auto_reconnect=True,
            force=False,
            monitor_config=monitor_config,
        )
        if code != 0:
            raise typer.Exit(code=code)


@app.command()
def grab(
    session: Annotated[
        str,
        typer.Option("-s", "--session", help="Colab 会话名称"),
    ] = DEFAULT_SESSION_NAME,
    gpus: Annotated[
        str,
        typer.Option(
            "-g",
            "--gpus",
            help="逗号分隔 GPU 优先级列表，如 G4,H100,A100:hm,L4",
        ),
    ] = DEFAULT_GPU_SPEC,
    interval: Annotated[
        float,
        typer.Option("-i", "--interval", help="每轮失败后的基础等待秒数 (>= 5s)"),
    ] = DEFAULT_INTERVAL_SECONDS,
    jitter: Annotated[
        float,
        typer.Option("--jitter", help="随机抖动上限秒数"),
    ] = DEFAULT_JITTER_SECONDS,
    max_backoff: Annotated[
        float,
        typer.Option("--max-backoff", help="退避等待上限秒数"),
    ] = DEFAULT_MAX_BACKOFF_SECONDS,
    max_attempts: Annotated[
        int | None,
        typer.Option("--max-attempts", help="最大尝试次数（默认不限）"),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="总超时时间（秒，默认不限）"),
    ] = None,
    min_cu: Annotated[
        float,
        typer.Option("--min-cu", help="最低算力单元余额保护阈值"),
    ] = DEFAULT_MIN_CU,
    min_vram_gb: Annotated[
        int | None,
        typer.Option(
            "--min-vram-gb",
            help="最低显存要求 (GB)；若分到更小显存卡（如 A100 40G）将自动释放重抢",
        ),
    ] = None,
    verify_gpu: Annotated[
        bool,
        typer.Option("--verify-gpu/--no-verify-gpu", help="抢到后通过 nvidia-smi 校验"),
    ] = True,
    reuse: Annotated[
        bool,
        typer.Option("--reuse/--no-reuse", help="若同名会话已在线则直接复用"),
    ] = True,
    notify: Annotated[
        bool,
        typer.Option("--notify/--no-notify", help="抢卡成功后发送 macOS 桌面通知"),
    ] = True,
    webhook_url: Annotated[
        str | None,
        typer.Option("--webhook-url", help="抢卡成功后推送的 Webhook URL"),
    ] = None,
    request_timeout: Annotated[
        float,
        typer.Option("--request-timeout", help="单次 assign HTTP 请求超时秒数"),
    ] = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    concurrent: Annotated[
        bool,
        typer.Option(
            "-c",
            "--concurrent/--no-concurrent",
            help="并发抢多个 GPU 型号以缩短单轮耗时（保留高优先级并自动释放多余实例）",
        ),
    ] = False,
    max_concurrency: Annotated[
        int,
        typer.Option(
            "--max-concurrency",
            min=1,
            max=MAX_ALLOWED_CONCURRENCY,
            help=f"并发模式每批最大并发数 (1-{MAX_ALLOWED_CONCURRENCY})",
        ),
    ] = DEFAULT_MAX_CONCURRENCY,
    auto: Annotated[
        bool,
        typer.Option(
            "--auto",
            help="抢卡后全自动执行：部署 Qwen4 + 同步 workflow-console + 保活 SSH 隧道",
        ),
    ] = False,
    deploy_qwen4_flag: Annotated[
        bool,
        typer.Option("--deploy-qwen4", help="抢到卡后自动安装并启动 Qwen4 vLLM"),
    ] = False,
    tunnel_flag: Annotated[
        bool,
        typer.Option("--tunnel/--no-tunnel", help="部署完成后自动拉起并保活 SSH 隧道"),
    ] = False,
    port: Annotated[
        int,
        typer.Option("-p", "--port", help="远端 vLLM 服务端口"),
    ] = DEFAULT_VLLM_PORT,
    local_port: Annotated[
        int | None,
        typer.Option("--local-port", help="本机隧道端口（默认与 --port 一致）"),
    ] = None,
    max_model_len: Annotated[
        int,
        typer.Option("--max-model-len", help="vLLM 上下文长度上限"),
    ] = DEFAULT_MAX_MODEL_LEN,
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", help="vLLM API Key（开启 --deploy-qwen4 时生效）"),
    ] = None,
    wait_ready: Annotated[
        int,
        typer.Option("--wait-ready", help="等待 vLLM 就绪最长秒数"),
    ] = DEFAULT_DEPLOY_WAIT_SECONDS,
    sync_wf: Annotated[
        bool,
        typer.Option(
            "--sync-workflow-console/--no-sync-workflow-console",
            help="部署完成后自动注册/更新 workflow-console 模型与凭据",
        ),
    ] = True,
    wf_url: Annotated[
        str,
        typer.Option("--wf-url", help="workflow-console API 地址"),
    ] = DEFAULT_WORKFLOW_CONSOLE_URL,
    wf_credential_name: Annotated[
        str,
        typer.Option("--wf-credential-name", help="workflow-console 凭据名称"),
    ] = DEFAULT_WF_CREDENTIAL_NAME,
    monitor_flag: Annotated[
        bool,
        typer.Option(
            "--monitor/--no-monitor",
            help="开启隧道时在后台定时采集 GPU 负载并写入 SQLite",
        ),
    ] = True,
    monitor_interval: Annotated[
        float,
        typer.Option("--monitor-interval", help="后台 GPU 负载采样间隔秒数"),
    ] = DEFAULT_MONITOR_INTERVAL_SECONDS,
    db_path: Annotated[
        str | None,
        typer.Option("--db-path", help="GPU 监控 SQLite 数据库路径"),
    ] = None,
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """按优先级轮询申请 Colab GPU，支持退避、显存校验与全自动部署。"""
    should_deploy = auto or deploy_qwen4_flag or tunnel_flag
    should_tunnel = auto or tunnel_flag
    eff_local_port = local_port if local_port is not None else port
    try:
        targets = parse_gpu_targets(gpus)
        config = GrabConfig(
            session_name=session,
            targets=tuple(targets),
            interval_seconds=interval,
            jitter_seconds=jitter,
            max_backoff_seconds=max_backoff,
            max_attempts=max_attempts,
            timeout_seconds=timeout,
            min_cu=min_cu,
            min_vram_gb=min_vram_gb,
            verify_gpu=verify_gpu,
            reuse_existing=reuse,
            notify=notify,
            webhook_url=webhook_url,
            request_timeout_seconds=request_timeout,
            concurrent=concurrent,
            max_concurrency=max_concurrency,
        )
        wf_config = (
            WorkflowConsoleConfig(base_url=wf_url, credential_name=wf_credential_name)
            if (should_deploy and sync_wf)
            else None
        )
        if not (1 <= eff_local_port <= 65535):
            raise ValueError("local_port must be between 1 and 65535.")
        if should_tunnel and monitor_flag:
            _build_tunnel_monitor_config(
                session,
                enabled=True,
                interval_seconds=monitor_interval,
                db_path=db_path,
            )
    except ValueError as exc:
        _console.print(f"[red]参数错误: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    runner = _create_runner(colab_bin)
    grabber = GpuGrabber(runner, console=_console)
    try:
        report = grabber.run(config)
    except RuntimeError as exc:
        _console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if not report.succeeded:
        _console.print(f"[red]抢卡结束（未成功）: {report.stop_reason}[/red]")
        raise typer.Exit(code=1)

    _print_grab_success(report, port=eff_local_port)

    if should_deploy:
        chosen_key = api_key if api_key is not None else generate_api_key()
        enable_nvfp4 = _infer_nvfp4_support(
            report.target.accelerator if report.target else None,
            report.hardware,
        )
        deploy_cfg = DeployConfig(
            session_name=report.session_name,
            model=DEFAULT_QWEN4_MODEL,
            port=port,
            max_model_len=max_model_len,
            api_key=chosen_key,
            enable_nvfp4=enable_nvfp4,
            wait_ready_seconds=wait_ready,
        )
        hw_label = (
            report.hardware.name
            if report.hardware is not None
            else (report.target.label if report.target is not None else None)
        )
        monitor_cfg = (
            _build_tunnel_monitor_config(
                report.session_name,
                enabled=monitor_flag,
                interval_seconds=monitor_interval,
                db_path=db_path,
            )
            if should_tunnel
            else None
        )
        _deploy_and_wire_pipeline(
            runner,
            deploy_cfg,
            local_port=eff_local_port,
            hardware_label=hw_label,
            wf_config=wf_config,
            notify=notify,
            start_tunnel=should_tunnel,
            monitor_config=monitor_cfg,
        )


@app.command(name="deploy-qwen4")
def deploy_qwen4_cmd(
    session: Annotated[
        str,
        typer.Option(
            "-s",
            "--session",
            help="已运行的 Colab 会话名称（auto 表示自动选择当前活跃 GPU 会话）",
        ),
    ] = AUTO_SESSION_KEYWORD,
    model: Annotated[
        str,
        typer.Option("-m", "--model", help="HuggingFace 模型 ID"),
    ] = DEFAULT_QWEN4_MODEL,
    port: Annotated[
        int,
        typer.Option("-p", "--port", help="远端 vLLM 监听端口"),
    ] = DEFAULT_VLLM_PORT,
    local_port: Annotated[
        int | None,
        typer.Option("--local-port", help="本机隧道端口（默认与 --port 一致）"),
    ] = None,
    max_model_len: Annotated[
        int,
        typer.Option("--max-model-len", help="上下文长度上限"),
    ] = DEFAULT_MAX_MODEL_LEN,
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", help="vLLM Bearer Key（默认自动生成）"),
    ] = None,
    nvfp4: Annotated[
        bool | None,
        typer.Option(
            "--nvfp4/--no-nvfp4",
            help="启用 NVFP4/FP8 KV 缓存（默认按实际 GPU 自动识别）",
        ),
    ] = None,
    wait_ready: Annotated[
        int,
        typer.Option("--wait-ready", help="等待 vLLM 就绪最长秒数"),
    ] = DEFAULT_DEPLOY_WAIT_SECONDS,
    sync_wf: Annotated[
        bool,
        typer.Option(
            "--sync-workflow-console/--no-sync-workflow-console",
            help="部署完成后自动注册/更新 workflow-console 模型与凭据",
        ),
    ] = True,
    wf_url: Annotated[
        str,
        typer.Option("--wf-url", help="workflow-console API 地址"),
    ] = DEFAULT_WORKFLOW_CONSOLE_URL,
    wf_credential_name: Annotated[
        str,
        typer.Option("--wf-credential-name", help="workflow-console 凭据名称"),
    ] = DEFAULT_WF_CREDENTIAL_NAME,
    tunnel_flag: Annotated[
        bool,
        typer.Option("--tunnel/--no-tunnel", help="部署完成后自动拉起并保活 SSH 隧道"),
    ] = False,
    notify: Annotated[
        bool,
        typer.Option("--notify/--no-notify", help="部署完成后发送 macOS 桌面通知"),
    ] = True,
    monitor_flag: Annotated[
        bool,
        typer.Option(
            "--monitor/--no-monitor",
            help="开启隧道时在后台定时采集 GPU 负载并写入 SQLite",
        ),
    ] = True,
    monitor_interval: Annotated[
        float,
        typer.Option("--monitor-interval", help="后台 GPU 负载采样间隔秒数"),
    ] = DEFAULT_MONITOR_INTERVAL_SECONDS,
    db_path: Annotated[
        str | None,
        typer.Option("--db-path", help="GPU 监控 SQLite 数据库路径"),
    ] = None,
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """在已有的 Colab 会话上一键安装并启动 Qwen4 vLLM 服务。"""
    runner = _create_runner(colab_bin)
    resolved_session = _resolve_session_arg(runner, session)
    chosen_key = api_key if api_key is not None else generate_api_key()
    eff_local_port = local_port if local_port is not None else port

    hardware: GpuHardwareInfo | None = None
    if nvfp4 is None:
        hardware = runner.query_gpu_hardware(resolved_session)
        enable_nvfp4 = _infer_nvfp4_support(None, hardware)
    else:
        enable_nvfp4 = nvfp4

    try:
        config = DeployConfig(
            session_name=resolved_session,
            model=model,
            port=port,
            max_model_len=max_model_len,
            api_key=chosen_key,
            enable_nvfp4=enable_nvfp4,
            wait_ready_seconds=wait_ready,
        )
        wf_config = (
            WorkflowConsoleConfig(base_url=wf_url, credential_name=wf_credential_name)
            if sync_wf
            else None
        )
        if not (1 <= eff_local_port <= 65535):
            raise ValueError("local_port must be between 1 and 65535.")
        monitor_cfg = (
            _build_tunnel_monitor_config(
                resolved_session,
                enabled=monitor_flag,
                interval_seconds=monitor_interval,
                db_path=db_path,
            )
            if tunnel_flag
            else None
        )
    except ValueError as exc:
        _console.print(f"[red]参数错误: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    hw_desc = f"{hardware.name} ({hardware.memory_gb:.1f} GB)" if hardware else "未知"
    _console.print(
        f"[cyan]开始在会话 '{resolved_session}' (GPU: {hw_desc}) 部署 {config.model} "
        f"[nvfp4_kv={config.enable_nvfp4}]...[/cyan]"
    )
    _deploy_and_wire_pipeline(
        runner,
        config,
        local_port=eff_local_port,
        hardware_label=hardware.name if hardware is not None else None,
        wf_config=wf_config,
        notify=notify,
        start_tunnel=tunnel_flag,
        monitor_config=monitor_cfg,
    )


@app.command()
def tunnel(
    session: Annotated[
        str,
        typer.Option(
            "-s",
            "--session",
            help="Colab 会话名称（auto 表示自动选择当前活跃 GPU 会话）",
        ),
    ] = AUTO_SESSION_KEYWORD,
    local_port: Annotated[
        int,
        typer.Option("-p", "--port", "--local-port", help="本地转发端口"),
    ] = DEFAULT_VLLM_PORT,
    remote_port: Annotated[
        int,
        typer.Option("--remote-port", help="远端服务端口"),
    ] = DEFAULT_VLLM_PORT,
    reconnect: Annotated[
        bool,
        typer.Option("--reconnect/--no-reconnect", help="断线后自动重连"),
    ] = True,
    force: Annotated[
        bool,
        typer.Option("--force/--no-force", help="首次连接时清理远端僵死 SSH 会话"),
    ] = False,
    monitor_flag: Annotated[
        bool,
        typer.Option(
            "--monitor/--no-monitor",
            help="隧道运行期间在后台每分钟采集一次 GPU 负载并写入 SQLite",
        ),
    ] = True,
    monitor_interval: Annotated[
        float,
        typer.Option("--monitor-interval", help="后台 GPU 负载采样间隔秒数"),
    ] = DEFAULT_MONITOR_INTERVAL_SECONDS,
    db_path: Annotated[
        str | None,
        typer.Option("--db-path", help="GPU 监控 SQLite 数据库路径"),
    ] = None,
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """建立并保活本机到 Colab 的 SSH 端口转发隧道。"""
    try:
        monitor_cfg = _build_tunnel_monitor_config(
            session,
            enabled=monitor_flag,
            interval_seconds=monitor_interval,
            db_path=db_path,
        )
    except ValueError as exc:
        _console.print(f"[red]参数错误: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    runner = _create_runner(colab_bin)
    resolved_session = _resolve_session_arg(runner, session)
    if monitor_cfg is not None:
        monitor_cfg = replace(monitor_cfg, session_name=resolved_session)

    code = _run_tunnel_with_optional_monitor(
        runner,
        session_name=resolved_session,
        local_port=local_port,
        remote_port=remote_port,
        auto_reconnect=reconnect,
        force=force,
        monitor_config=monitor_cfg,
    )
    if code != 0:
        raise typer.Exit(code=code)


@app.command()
def monitor(
    session: Annotated[
        str,
        typer.Option(
            "-s",
            "--session",
            help="目标 Colab 会话名称（auto 表示自动选择当前活跃 GPU 会话）",
        ),
    ] = AUTO_SESSION_KEYWORD,
    all_sessions: Annotated[
        bool,
        typer.Option(
            "--all-sessions/--no-all-sessions",
            help="轮询所有活跃 GPU 会话",
        ),
    ] = False,
    interval: Annotated[
        float,
        typer.Option(
            "-i",
            "--interval",
            help=f"采样间隔秒数 (>= {MIN_MONITOR_INTERVAL_SECONDS:.0f}s，默认 60s)",
        ),
    ] = DEFAULT_MONITOR_INTERVAL_SECONDS,
    once: Annotated[
        bool,
        typer.Option("--once", help="仅采集一次后退出"),
    ] = False,
    db_path: Annotated[
        str | None,
        typer.Option("--db-path", help="SQLite 数据库路径"),
    ] = None,
    retention_days: Annotated[
        int | None,
        typer.Option("--retention-days", help="自动清理 N 天前的历史记录"),
    ] = None,
    probe_timeout: Annotated[
        float,
        typer.Option("--probe-timeout", help="单次远端 nvidia-smi 查询超时秒数"),
    ] = DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """定时查询 Colab GPU 负载并持久化到本地 SQLite 数据库。"""
    resolved_db = resolve_metrics_db_path(db_path)
    try:
        config = MonitorConfig(
            session_name=session,
            all_sessions=all_sessions,
            interval_seconds=interval,
            probe_timeout_seconds=probe_timeout,
            db_path=resolved_db,
            retention_days=retention_days,
        )
    except ValueError as exc:
        _console.print(f"[red]参数错误: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    runner = _create_runner(colab_bin)
    store = GpuMetricsStore(resolved_db)
    gpu_monitor = GpuMonitor(runner, store, console=_console)

    target_desc = "全部 GPU 会话" if config.all_sessions else config.session_name
    _console.print(
        f"[cyan]GPU 负载监控启动[/cyan] | 目标: [yellow]{target_desc}[/yellow] | "
        f"间隔: {config.interval_seconds:.0f}s | 数据库: {resolved_db}"
    )

    if once:
        tick = gpu_monitor.collect_once(config)
        if tick.ok_count == 0:
            err_detail = (
                "; ".join(
                    sample.error_message
                    for sample in tick.samples
                    if sample.error_message
                )
                or "未找到可用的目标 GPU 会话"
            )
            _console.print(f"[red]单次 GPU 负载采集失败: {err_detail}[/red]")
            raise typer.Exit(code=1)
        return

    gpu_monitor.run(config)


def _fmt_opt(value: float | None, fmt: str, suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{format(value, fmt)}{suffix}"


def _format_local_time(recorded_at_ts: int) -> str:
    return (
        datetime.fromtimestamp(recorded_at_ts, tz=UTC)
        .astimezone()
        .strftime("%m-%d %H:%M:%S")
    )


def _format_vram_cell(sample: GpuLoadSample) -> str:
    if sample.memory_used_mib is None or sample.memory_total_mib is None:
        return "-"
    used_gb = sample.memory_used_mib / 1024.0
    total_gb = sample.memory_total_mib / 1024.0
    if sample.memory_used_pct is not None:
        return f"{used_gb:.1f}/{total_gb:.1f}G ({sample.memory_used_pct:.0f}%)"
    return f"{used_gb:.1f}/{total_gb:.1f}G"


def _render_metrics_summary(
    resolved_db: str,
    summary: GpuMetricsSummary,
    *,
    session: str | None,
    hours: float,
) -> None:
    window_label = f"最近 {hours:g} 小时" if hours > 0 else "全部时间"
    session_label = session if session else "全部会话"
    avg_vram = (
        f"{summary.avg_memory_used_mib / 1024.0:.1f} GiB"
        if summary.avg_memory_used_mib is not None
        else "-"
    )
    max_vram = (
        f"{summary.max_memory_used_mib / 1024.0:.1f} GiB"
        if summary.max_memory_used_mib is not None
        else "-"
    )
    total_vram = (
        f"{summary.max_memory_total_mib / 1024.0:.1f} GiB"
        if summary.max_memory_total_mib is not None
        else "-"
    )
    time_span = (
        f"{summary.first_recorded_at} ~ {summary.last_recorded_at}"
        if summary.first_recorded_at and summary.last_recorded_at
        else "-"
    )

    body = (
        f"数据库: [dim]{resolved_db}[/dim]\n"
        f"筛选: 会话=[cyan]{session_label}[/cyan] | 窗口={window_label}\n"
        f"采样数: 总计 {summary.total_samples} | "
        f"[green]成功 {summary.ok_samples}[/green] | "
        f"[red]失败 {summary.error_samples}[/red]\n"
        f"GPU 利用率: 均值 {_fmt_opt(summary.avg_gpu_util_pct, '.1f', '%')} | "
        f"峰值 {_fmt_opt(summary.max_gpu_util_pct, '.1f', '%')} | "
        f"谷值 {_fmt_opt(summary.min_gpu_util_pct, '.1f', '%')}\n"
        f"显存占用: 均值 {avg_vram} | 峰值 {max_vram} / 总量 {total_vram} "
        f"(带宽均值 {_fmt_opt(summary.avg_mem_util_pct, '.1f', '%')})\n"
        f"温度/功耗: 温度均值 {_fmt_opt(summary.avg_temperature_c, '.1f', 'C')} / "
        f"峰值 {_fmt_opt(summary.max_temperature_c, '.1f', 'C')} | "
        f"功耗均值 {_fmt_opt(summary.avg_power_draw_w, '.1f', 'W')} / "
        f"峰值 {_fmt_opt(summary.max_power_draw_w, '.1f', 'W')}\n"
        f"时间范围 (UTC): {time_span}"
    )
    _console.print(Panel(body, title="GPU 负载监控汇总", border_style="cyan"))


@app.command()
def metrics(
    session: Annotated[
        str | None,
        typer.Option("-s", "--session", help="按 Colab 会话名称过滤"),
    ] = None,
    hours: Annotated[
        float,
        typer.Option("--hours", help="查询最近 N 小时（<= 0 表示不限时间）"),
    ] = DEFAULT_METRICS_HOURS,
    limit: Annotated[
        int,
        typer.Option("-n", "--limit", help="最多展示的采样明细条数"),
    ] = DEFAULT_METRICS_LIMIT,
    include_errors: Annotated[
        bool,
        typer.Option(
            "--include-errors/--only-ok",
            help="明细中是否包含失败采样记录",
        ),
    ] = True,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="以 JSON 格式输出聚合汇总与采样明细"),
    ] = False,
    db_path: Annotated[
        str | None,
        typer.Option("--db-path", help="SQLite 数据库路径"),
    ] = None,
) -> None:
    """查询 SQLite 中的历史 GPU 负载统计汇总与最近采样明细。"""
    if limit <= 0:
        _console.print("[red]参数错误: limit must be > 0.[/red]")
        raise typer.Exit(code=2)

    resolved_db = resolve_metrics_db_path(db_path)
    if not resolved_db.exists():
        if json_output:
            empty_summary = GpuMetricsSummary(
                total_samples=0,
                ok_samples=0,
                error_samples=0,
                first_recorded_at=None,
                last_recorded_at=None,
                avg_gpu_util_pct=None,
                max_gpu_util_pct=None,
                min_gpu_util_pct=None,
                avg_mem_util_pct=None,
                avg_memory_used_mib=None,
                max_memory_used_mib=None,
                max_memory_total_mib=None,
                avg_temperature_c=None,
                max_temperature_c=None,
                avg_power_draw_w=None,
                max_power_draw_w=None,
            )
            typer.echo(
                json.dumps(
                    {
                        "db_path": str(resolved_db),
                        "summary": asdict(empty_summary),
                        "samples": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            _console.print(f"[dim]暂无 GPU 监控数据库: {resolved_db}[/dim]")
        return

    since_ts = int(time.time() - hours * 3600.0) if hours > 0 else None
    store = GpuMetricsStore(resolved_db)
    summary = store.summarize(session_name=session, since_ts=since_ts)
    samples = store.list_samples(
        session_name=session,
        since_ts=since_ts,
        limit=limit,
        include_errors=include_errors,
    )

    if json_output:
        typer.echo(
            json.dumps(
                {
                    "db_path": str(resolved_db),
                    "summary": asdict(summary),
                    "samples": [asdict(sample) for sample in samples],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    _render_metrics_summary(
        str(resolved_db),
        summary,
        session=session,
        hours=hours,
    )
    if not samples:
        _console.print("[dim]当前筛选条件下没有采样明细。[/dim]")
        return

    table = Table(title=f"最近 {len(samples)} 条 GPU 负载采样")
    table.add_column("本地时间", style="dim")
    table.add_column("会话", style="cyan")
    table.add_column("GPU", style="yellow")
    table.add_column("算力%", justify="right")
    table.add_column("显存带宽%", justify="right")
    table.add_column("显存 GiB/%", justify="right")
    table.add_column("温度", justify="right")
    table.add_column("功耗", justify="right")
    table.add_column("通道/状态")

    for sample in samples:
        is_ok = sample.status == MonitorSampleStatusEnum.OK.value
        status_cell = (
            f"[green]{sample.transport or 'ok'}[/green]"
            if is_ok
            else f"[red]ERR({sample.transport}): {sample.error_message[:40]}[/red]"
        )
        table.add_row(
            _format_local_time(sample.recorded_at_ts),
            sample.session_name,
            f"#{sample.gpu_index} {sample.gpu_name}".strip(),
            _fmt_opt(sample.utilization_gpu_pct, ".0f", "%"),
            _fmt_opt(sample.utilization_memory_pct, ".0f", "%"),
            _format_vram_cell(sample),
            _fmt_opt(sample.temperature_c, ".0f", "C"),
            _fmt_opt(sample.power_draw_w, ".0f", "W"),
            status_cell,
        )
    _console.print(table)


@app.command()
def status(
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """查看 Colab 算力单元余额与当前活跃会话。"""
    runner = _create_runner(colab_bin)
    try:
        usage = runner.get_usage()
        sessions = runner.list_sessions()
    except RuntimeError as exc:
        _console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    _console.print(
        Panel(
            f"算力余额: [bold green]{usage.balance_cu:.2f} CU[/bold green] | "
            f"当前消耗速率: [yellow]{usage.usage_rate:.2f}/hr[/yellow] | "
            f"活跃分配数: {usage.active_assignments}",
            title=f"colab-grab v{__version__} 状态",
            border_style="cyan",
        )
    )

    if not sessions:
        _console.print("[dim]当前没有活跃的 Colab 会话。[/dim]")
        return

    table = Table(title="活跃 Colab 会话")
    table.add_column("会话名", style="cyan")
    table.add_column("硬件", style="yellow")
    table.add_column("规格", style="green")
    table.add_column("类型")
    table.add_column("Endpoint")
    for sess in sessions:
        table.add_row(
            sess.name,
            sess.hardware,
            sess.shape,
            sess.variant,
            sess.endpoint,
        )
    _console.print(table)


def _discover_web_dist_dir() -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    dist_dir = repo_root / "web" / "dist"
    if (dist_dir / "index.html").is_file():
        return dist_dir
    return None


@app.command()
def serve(
    host: Annotated[
        str,
        typer.Option("--host", help="HTTP 服务绑定地址"),
    ] = DEFAULT_MONITOR_API_HOST,
    port: Annotated[
        int,
        typer.Option("-p", "--port", help="HTTP 服务监听端口"),
    ] = DEFAULT_MONITOR_API_PORT,
    session: Annotated[
        str,
        typer.Option(
            "-s",
            "--session",
            help="后台采集目标会话（auto 表示自动选择当前活跃 GPU 会话）",
        ),
    ] = AUTO_SESSION_KEYWORD,
    all_sessions: Annotated[
        bool,
        typer.Option(
            "--all-sessions/--no-all-sessions",
            help="后台轮询所有活跃 GPU 会话",
        ),
    ] = False,
    interval: Annotated[
        float,
        typer.Option(
            "-i",
            "--interval",
            help=f"后台采集间隔秒数 (>= {MIN_MONITOR_INTERVAL_SECONDS:.0f}s)",
        ),
    ] = DEFAULT_MONITOR_INTERVAL_SECONDS,
    collect: Annotated[
        bool,
        typer.Option(
            "--collect/--no-collect",
            help="是否在后台定时采集 GPU 负载写入 SQLite",
        ),
    ] = True,
    retention_days: Annotated[
        int | None,
        typer.Option("--retention-days", help="自动清理 N 天前的历史记录"),
    ] = None,
    probe_timeout: Annotated[
        float,
        typer.Option("--probe-timeout", help="单次远端 nvidia-smi 查询超时秒数"),
    ] = DEFAULT_MONITOR_PROBE_TIMEOUT_SECONDS,
    db_path: Annotated[
        str | None,
        typer.Option("--db-path", help="SQLite 数据库路径"),
    ] = None,
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """启动本地 GPU 监控 HTTP API 服务（供 Web 面板与 RunDeck 使用）。"""
    resolved_db = resolve_metrics_db_path(db_path)
    try:
        monitor_cfg = (
            build_server_monitor_config(
                session_name=session,
                all_sessions=all_sessions,
                interval_seconds=interval,
                probe_timeout_seconds=probe_timeout,
                db_path=resolved_db,
                retention_days=retention_days,
            )
            if collect
            else None
        )
        server_cfg = MonitorServerConfig(
            host=host,
            port=port,
            db_path=resolved_db,
            collect=collect,
            monitor_config=monitor_cfg,
            static_dir=_discover_web_dist_dir(),
        )
    except ValueError as exc:
        _console.print(f"[red]参数错误: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    runner = _create_runner(colab_bin)
    code = run_monitor_server(runner, server_cfg, console=_console)
    if code != 0:
        raise typer.Exit(code=code)


@app.command()
def stop(
    session: Annotated[
        str,
        typer.Option(
            "-s",
            "--session",
            help="要停止并释放的会话名称（auto 表示自动选择当前活跃 GPU 会话）",
        ),
    ] = AUTO_SESSION_KEYWORD,
    port: Annotated[
        int,
        typer.Option(
            "-p", "--port", help="本地隧道端口（用于匹配并禁用 workflow-console 凭据）"
        ),
    ] = DEFAULT_VLLM_PORT,
    disable_wf: Annotated[
        bool,
        typer.Option(
            "--disable-workflow-console/--no-disable-workflow-console",
            help="停机后自动禁用 workflow-console 中对应的 Colab 凭据",
        ),
    ] = True,
    wf_url: Annotated[
        str,
        typer.Option("--wf-url", help="workflow-console API 地址"),
    ] = DEFAULT_WORKFLOW_CONSOLE_URL,
    wf_credential_name: Annotated[
        str,
        typer.Option("--wf-credential-name", help="workflow-console 凭据名称"),
    ] = DEFAULT_WF_CREDENTIAL_NAME,
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """停止并销毁指定的 Colab 会话以停止扣费。"""
    runner = _create_runner(colab_bin)
    resolved_session = _resolve_session_arg(runner, session)
    result = runner.stop_session(resolved_session)
    if result.returncode != 0:
        _console.print(
            f"[red]停止会话 '{resolved_session}' 失败: {result.combined_output}[/red]"
        )
        raise typer.Exit(code=1)
    _console.print(f"[green]{result.combined_output or '会话已停止并释放。'}[/green]")

    if disable_wf:
        try:
            wf_cfg = WorkflowConsoleConfig(
                base_url=wf_url, credential_name=wf_credential_name
            )
        except ValueError as exc:
            _console.print(
                f"[yellow]workflow-console 参数无效，跳过禁用: {exc}[/yellow]"
            )
            return
        ok, detail = disable_workflow_console_credential(wf_cfg, local_port=port)
        color = "green" if ok else "yellow"
        _console.print(f"[{color}]{detail}[/{color}]")
