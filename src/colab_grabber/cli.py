"""Typer CLI entrypoint for `colab-grab`."""

from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from colab_grabber import __version__
from colab_grabber.config import DeployConfig, GrabConfig, parse_gpu_targets
from colab_grabber.constants import (
    DEFAULT_DEPLOY_WAIT_SECONDS,
    DEFAULT_GPU_SPEC,
    DEFAULT_INTERVAL_SECONDS,
    DEFAULT_JITTER_SECONDS,
    DEFAULT_MAX_BACKOFF_SECONDS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MIN_CU,
    DEFAULT_QWEN4_MODEL,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_SESSION_NAME,
    DEFAULT_VLLM_PORT,
    MAX_ALLOWED_CONCURRENCY,
)
from colab_grabber.deployer import deploy_qwen4, generate_api_key, run_ssh_tunnel
from colab_grabber.enums import NVFP4_CAPABLE_ACCELERATORS, AcceleratorEnum
from colab_grabber.grabber import GpuGrabber, GrabReport
from colab_grabber.runner import (
    ColabBinaryNotFoundError,
    ColabCliRunner,
    GpuHardwareInfo,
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
    deploy_qwen4_flag: Annotated[
        bool,
        typer.Option("--deploy-qwen4", help="抢到卡后自动安装并启动 Qwen4 vLLM"),
    ] = False,
    port: Annotated[
        int,
        typer.Option("-p", "--port", help="远端 vLLM 服务端口"),
    ] = DEFAULT_VLLM_PORT,
    max_model_len: Annotated[
        int,
        typer.Option("--max-model-len", help="vLLM 上下文长度上限"),
    ] = DEFAULT_MAX_MODEL_LEN,
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", help="vLLM API Key（开启 --deploy-qwen4 时生效）"),
    ] = None,
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """按优先级轮询申请 Colab GPU，支持退避、显存校验与提醒。"""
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

    _print_grab_success(report, port=port)

    if deploy_qwen4_flag:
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
        )
        _console.print(
            f"[cyan]正在远端部署 {deploy_cfg.model} "
            f"(nvfp4_kv={deploy_cfg.enable_nvfp4})，首次下载约需 3-6 分钟...[/cyan]"
        )
        result = deploy_qwen4(runner, deploy_cfg)
        if result.returncode != 0:
            _console.print(
                f"[red]vLLM 部署失败 (exit={result.returncode}):\n"
                f"{result.combined_output}[/red]"
            )
            raise typer.Exit(code=1)
        _print_qwen_code_usage(
            session_name=report.session_name,
            model=deploy_cfg.model,
            port=deploy_cfg.port,
            api_key=chosen_key,
        )


@app.command(name="deploy-qwen4")
def deploy_qwen4_cmd(
    session: Annotated[
        str,
        typer.Option("-s", "--session", help="已运行的 Colab 会话名称"),
    ] = DEFAULT_SESSION_NAME,
    model: Annotated[
        str,
        typer.Option("-m", "--model", help="HuggingFace 模型 ID"),
    ] = DEFAULT_QWEN4_MODEL,
    port: Annotated[
        int,
        typer.Option("-p", "--port", help="远端 vLLM 监听端口"),
    ] = DEFAULT_VLLM_PORT,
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
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """在已有的 Colab 会话上一键安装并启动 Qwen4 vLLM 服务。"""
    runner = _create_runner(colab_bin)
    chosen_key = api_key if api_key is not None else generate_api_key()

    hardware: GpuHardwareInfo | None = None
    if nvfp4 is None:
        hardware = runner.query_gpu_hardware(session)
        enable_nvfp4 = _infer_nvfp4_support(None, hardware)
    else:
        enable_nvfp4 = nvfp4

    try:
        config = DeployConfig(
            session_name=session,
            model=model,
            port=port,
            max_model_len=max_model_len,
            api_key=chosen_key,
            enable_nvfp4=enable_nvfp4,
            wait_ready_seconds=wait_ready,
        )
    except ValueError as exc:
        _console.print(f"[red]参数错误: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    hw_desc = f"{hardware.name} ({hardware.memory_gb:.1f} GB)" if hardware else "未知"
    _console.print(
        f"[cyan]开始在会话 '{session}' (GPU: {hw_desc}) 部署 {config.model} "
        f"[nvfp4_kv={config.enable_nvfp4}]...[/cyan]"
    )
    result = deploy_qwen4(runner, config)
    if result.returncode != 0:
        _console.print(
            f"[red]vLLM 部署失败 (exit={result.returncode}):\n"
            f"{result.combined_output}[/red]"
        )
        raise typer.Exit(code=1)

    _print_qwen_code_usage(
        session_name=session,
        model=config.model,
        port=config.port,
        api_key=chosen_key,
    )


@app.command()
def tunnel(
    session: Annotated[
        str,
        typer.Option("-s", "--session", help="Colab 会话名称"),
    ] = DEFAULT_SESSION_NAME,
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
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """建立并保活本机到 Colab 的 SSH 端口转发隧道。"""
    runner = _create_runner(colab_bin)
    code = run_ssh_tunnel(
        colab_binary=runner.colab_binary,
        session_name=session,
        local_port=local_port,
        remote_port=remote_port,
        auto_reconnect=reconnect,
        console=_console,
    )
    if code != 0:
        raise typer.Exit(code=code)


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


@app.command()
def stop(
    session: Annotated[
        str,
        typer.Option("-s", "--session", help="要停止并释放的会话名称"),
    ] = DEFAULT_SESSION_NAME,
    colab_bin: Annotated[
        str | None,
        typer.Option("--colab-bin", help="显式指定 colab CLI 可执行文件路径"),
    ] = None,
) -> None:
    """停止并销毁指定的 Colab 会话以停止扣费。"""
    runner = _create_runner(colab_bin)
    result = runner.stop_session(session)
    if result.returncode != 0:
        _console.print(
            f"[red]停止会话 '{session}' 失败: {result.combined_output}[/red]"
        )
        raise typer.Exit(code=1)
    _console.print(f"[green]{result.combined_output or '会话已停止并释放。'}[/green]")
