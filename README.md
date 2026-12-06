# colab-gpu-grabber

基于官方 `google-colab-cli`（`colab`）封装的负责任 Colab GPU 自动抢卡与 Qwen4 一键部署工具。

## 特性

- **按优先级轮询**：例如 `G4,H100,A100:hm`，自动规避 `G4`/`H100` 误传 `--high-mem` 导致的 HTTP 400。
- **错误分级退避**：区分 `503` 暂缺卡、`429` 限流（指数退避）、`400` 不支持型号（自动剔除）、`412`/`401`（立即停止防止无效请求）。
- **显存与余额保护**：启动前检查 `--min-cu`；抢到卡后可选通过 `nvidia-smi` 校验 `--min-vram-gb`（例如分到 A100 40G 时自动释放重抢）。
- **桌面提醒 & 一键部署**：抢卡成功后触发 macOS 系统通知（支持自定义 Webhook），并支持一键安装 `Qwen/Qwen4-35B-A3B-FP8`（vLLM）与保活 SSH 端口转发。

## 安装

已提前安装官方 `google-colab-cli` 并完成登录：

```bash
uv tool install --editable /path/to/colab-gpu-grabber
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

### 2. 抢到卡后自动部署 Qwen4 vLLM

```bash
colab-grab grab -s qwen4 -g G4,H100 --deploy-qwen4
```

也可以对已经抢到的会话单独执行部署：

```bash
colab-grab deploy-qwen4 -s qwen4 -p 8000
```

### 3. 本地建立 SSH 端口转发并接入 Qwen Code

```bash
colab-grab tunnel -s qwen4 -p 8000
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
colab-grab stop -s qwen4
```
