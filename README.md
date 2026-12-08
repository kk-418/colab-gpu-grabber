# colab-gpu-grabber

基于官方 `google-colab-cli`（`colab`）封装的负责任 Colab GPU 自动抢卡与 Qwen4 一键部署工具。

## 特性

- **按优先级轮询**：例如 `G4,H100,A100:hm`，自动规避 `G4`/`H100` 误传 `--high-mem` 导致的 HTTP 400。
- **错误分级退避**：区分 `503` 暂缺卡、`429` 限流（指数退避）、`400` 不支持型号（自动剔除）、`412`/`401`（立即停止防止无效请求）。
- **显存与余额保护**：启动前检查 `--min-cu`；抢到卡后可选通过 `nvidia-smi` 校验 `--min-vram-gb`（例如分到 A100 40G 时自动释放重抢）。
- **桌面提醒 & 一键部署**：抢卡成功后触发 macOS 系统通知（支持自定义 Webhook），并支持一键安装 `Qwen/Qwen4-35B-A3B-FP8`（vLLM）与保活 SSH 端口转发。

## 安装

已提前安装官方 `google-colab-cli` 并完成登录，然后克隆仓库并安装：

```bash
git clone <your-repo-url>
cd colab-gpu-grabber
uv tool install --editable .
```

## 常用命令

### 1. 自动抢卡（推荐 G4 优先，其次 H100，再其次 A100 高内存）

```bash
# 串行轮询（默认，最稳妥）
colab-grab grab -s qwen4 -g G4,H100,A100:hm --min-vram-gb 70

# 并发提速模式（每轮 ~30s，同时成功时自动保留高优先级卡并停止释放其余卡）
colab-grab grab -s qwen4 -g G4,H100,A100:hm --min-vram-gb 70 --concurrent
```

> 并发模式会为每个候选生成独立会话名（如 `qwen4-g4`、`qwen4-h100`、`qwen4-a100-hm`），
> 避免多路并发覆盖本地状态；最终胜出的会话名会直接打印并透传给 `--deploy-qwen4`。

只抢 G4 与 H100，并发每轮冷却 5 秒：

```bash
colab-grab grab -s qwen4 -g G4,H100 -c -i 5
```

### 2. 抢到卡后全自动部署 + 同步 workflow-console + 保活隧道

```bash
# 推荐：抢卡 -> 自动校验/生成 Ed25519 SSH 密钥 -> 部署 Qwen4 -> 自动注册 workflow-console 凭据 -> 常驻保活 8000 隧道
colab-grab grab -s qwen4 -g G4,H100,A100:hm --min-vram-gb 70 -c -i 5 --auto
```

也可以仅部署而不拉起隧道，或对已抢到的活跃会话自动识别执行：

```bash
colab-grab grab -s qwen4 -g G4,H100 --deploy-qwen4
colab-grab deploy-qwen4 -s auto -p 8000 --tunnel
```

- `deploy-qwen4` 与 `--auto` 默认会在部署就绪后向 `http://127.0.0.1:5051` 注册 `qwen` / `Qwen/Qwen4-35B-A3B-FP8` 模型及加密凭据（`qwen-colab`，可通过 `--no-sync-workflow-console` 关闭）。
- `A100` 等 Ampere GPU 会自动使用 `--kv-cache-dtype auto --attention-config.indexer_kv_dtype bf16`；`G4` / `H100` 自动启用 `nvfp4`。

### 3. 本地建立 SSH 端口转发并接入 Qwen Code

```bash
# 自动选中当前活跃 GPU 会话（也可显式指定 -s qwen4-a100-hm）
colab-grab tunnel -s auto -p 8000
```

另开终端在你的代码仓库启动 Qwen Code：

```bash
OPENAI_BASE_URL="http://127.0.0.1:8000/v1" \
OPENAI_API_KEY="前面输出生成的 key" \
OPENAI_MODEL="Qwen/Qwen4-35B-A3B-FP8" \
qwen
```

### 4. 查看余额/会话 与 释放 GPU

```bash
colab-grab status
# 释放当前活跃 GPU 会话，并自动禁用 workflow-console 中对应的凭据
colab-grab stop -s auto
```

### 5. GPU 负载监控与 SQLite 查询

`colab-grab tunnel`（以及 `grab --auto`、`deploy-qwen4 --tunnel`）在隧道保活期间**默认每 60 秒**在后台采集一次远端 GPU 负载并写入 SQLite（可通过 `--no-monitor` 关闭，或通过 `--monitor-interval` 调整间隔）。遇到单 SSH 会话 429 限制时会自动回退到 `colab exec` 通道，不会打断当前隧道。

```bash
# 独立运行：每分钟采集一次当前活跃 GPU 会话并存入 SQLite
colab-grab monitor

# 单次采集 / 轮询全部活跃 GPU 会话 / 自定义保留天数
colab-grab monitor --once
colab-grab monitor --all-sessions -i 60 --retention-days 30

# 查询最近 24 小时的聚合统计与明细（支持 JSON 输出）
colab-grab metrics
colab-grab metrics -s qwen4-a100-hm --hours 12 -n 50
colab-grab metrics --json

# 启动本地监控 HTTP API 服务（默认 127.0.0.1:8788，含每分钟后台采集与去重）
colab-grab serve
```

- **HTTP 接口**：`GET /api/v1/health`、`GET /api/v1/metrics`、`GET /api/v1/live`、`POST /api/v1/sample`。
- **Web 监控面板**：进入 `web/` 目录即可启动本地 Vite + React + ECharts 实时 GPU 遥测面板（默认搭配 `colab-grab serve` 的 `:8788` 接口）：
  ```bash
  cd web && pnpm install && pnpm dev
  ```

默认 SQLite 数据库路径为 `~/.local/share/colab-gpu-grabber/gpu_metrics.db`，可通过 `--db-path` 参数或环境变量 `COLAB_GRAB_DB_PATH` 覆盖。

## 免责声明

本工具仅作为官方 `google-colab-cli` 的辅助封装，请在使用时严格遵守 Google Colab 服务条款，合理使用计算配额并保持退避与限流保护机制，切勿进行高频恶意请求或滥用资源。

## License

MIT
