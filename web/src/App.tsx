import { useCallback, useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import {
  Activity,
  Cpu,
  Database,
  Flame,
  HardDrive,
  Play,
  RefreshCw,
  Server,
  Zap,
} from "lucide-react";

import { fetchHealth, fetchLive, fetchMetrics, triggerSample } from "./api";
import { TelemetryChart } from "./components/TelemetryChart";
import type {
  GpuLoadSample,
  HealthResponse,
  LiveResponse,
  MetricsResponse,
} from "./types";

const TIME_WINDOWS = [
  { label: "1H", hours: 1 },
  { label: "6H", hours: 6 },
  { label: "24H", hours: 24 },
  { label: "7D", hours: 168 },
  { label: "ALL", hours: 0 },
] as const;

const REFRESH_OPTIONS = [
  { label: "15s", ms: 15_000 },
  { label: "60s", ms: 60_000 },
  { label: "暂停", ms: 0 },
] as const;

function formatNum(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

function formatGiB(mib: number | null | undefined): string {
  if (mib === null || mib === undefined || Number.isNaN(mib)) {
    return "—";
  }
  return (mib / 1024).toFixed(1);
}

function formatLocalTime(epochSec: number, withDate = false): string {
  const date = new Date(epochSec * 1000);
  if (withDate) {
    return date.toLocaleString("zh-CN", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    });
  }
  return date.toLocaleTimeString("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

function thermalLabel(temp: number | null | undefined): string {
  if (temp === null || temp === undefined) return "暂无读数";
  if (temp >= 80) return "高温告警";
  if (temp >= 68) return "高负载温区";
  return "散热正常";
}

export function App() {
  const [selectedSession, setSelectedSession] = useState<string>("");
  const [hours, setHours] = useState<number>(24);
  const [refreshMs, setRefreshMs] = useState<number>(15_000);
  const [includeErrors, setIncludeErrors] = useState<boolean>(true);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [live, setLive] = useState<LiveResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [sampling, setSampling] = useState<boolean>(false);

  const loadAll = useCallback(
    async (forceLive = false) => {
      try {
        const [healthRes, metricsRes, liveRes] = await Promise.all([
          fetchHealth(),
          fetchMetrics({
            session: selectedSession || undefined,
            hours,
            limit: 1440,
            includeErrors,
          }),
          fetchLive(forceLive),
        ]);
        setHealth(healthRes);
        setMetrics(metricsRes);
        setLive(liveRes);
        setApiError(null);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setApiError(`无法连接监控服务 (${msg})`);
      } finally {
        setLoading(false);
      }
    },
    [selectedSession, hours, includeErrors],
  );

  useEffect(() => {
    void loadAll(false);
  }, [loadAll]);

  useEffect(() => {
    if (refreshMs <= 0) return;
    const timer = window.setInterval(() => {
      void loadAll(false);
    }, refreshMs);
    return () => window.clearInterval(timer);
  }, [refreshMs, loadAll]);

  const handleSampleNow = async () => {
    setSampling(true);
    setNotice(null);
    try {
      const res = await triggerSample(
        selectedSession ? { session: selectedSession } : undefined,
      );
      if (res.ok) {
        setNotice(
          `采样完成：写入 ${res.written_rows} 条记录（成功 ${res.ok_count}）`,
        );
      } else if (res.target_sessions === 0) {
        setNotice("当前没有活跃 GPU 会话，未写入新采样");
      } else {
        const errDetail = res.samples
          .map((item) => item.error_message)
          .filter(Boolean)
          .join("; ");
        setNotice(`本次采样未成功：${errDetail || "未知错误"}`);
      }
      await loadAll(true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setApiError(`手动采样失败：${msg}`);
    } finally {
      setSampling(false);
    }
  };

  const sessionOptions = useMemo(() => {
    const names = new Set<string>(metrics?.sessions ?? []);
    for (const sess of live?.sessions ?? []) {
      names.add(sess.name);
    }
    return Array.from(names).sort();
  }, [metrics?.sessions, live?.sessions]);

  const chartSeries = useMemo(() => {
    const okSamples = (metrics?.samples ?? [])
      .filter((s) => s.status === "OK")
      .slice()
      .reverse();
    return {
      labels: okSamples.map((s) => formatLocalTime(s.recorded_at_ts, hours > 24 || hours === 0)),
      gpuUtil: okSamples.map((s) => s.utilization_gpu_pct),
      vramPct: okSamples.map((s) => s.memory_used_pct),
      memBw: okSamples.map((s) => s.utilization_memory_pct),
      tempC: okSamples.map((s) => s.temperature_c),
      powerW: okSamples.map((s) => s.power_draw_w),
    };
  }, [metrics?.samples, hours]);

  const utilChartOption = useMemo<EChartsOption>(
    () => ({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15, 20, 28, 0.96)",
        borderColor: "rgba(148, 163, 184, 0.25)",
        textStyle: { color: "#eef2f6", fontSize: 12 },
      },
      legend: {
        top: 0,
        right: 8,
        textStyle: { color: "#9aa7b8", fontSize: 11 },
      },
      grid: { left: 44, right: 18, top: 34, bottom: 26 },
      xAxis: {
        type: "category",
        boundaryGap: false,
        data: chartSeries.labels,
        axisLine: { lineStyle: { color: "rgba(148, 163, 184, 0.2)" } },
        axisLabel: { color: "#667589", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 100,
        axisLabel: { color: "#667589", fontSize: 11, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "rgba(148, 163, 184, 0.08)" } },
      },
      series: [
        {
          name: "GPU 算力%",
          type: "line",
          smooth: 0.25,
          showSymbol: chartSeries.labels.length <= 2,
          data: chartSeries.gpuUtil,
          lineStyle: { width: 2, color: "#f59e0b" },
          itemStyle: { color: "#f59e0b" },
          areaStyle: {
            color: {
              type: "linear",
              x: 0,
              y: 0,
              x2: 0,
              y2: 1,
              colorStops: [
                { offset: 0, color: "rgba(245, 158, 11, 0.28)" },
                { offset: 1, color: "rgba(245, 158, 11, 0.02)" },
              ],
            },
          },
        },
        {
          name: "显存占用%",
          type: "line",
          smooth: 0.25,
          showSymbol: chartSeries.labels.length <= 2,
          data: chartSeries.vramPct,
          lineStyle: { width: 2, color: "#22d3ee" },
          itemStyle: { color: "#22d3ee" },
        },
        {
          name: "显存带宽%",
          type: "line",
          smooth: 0.25,
          showSymbol: false,
          data: chartSeries.memBw,
          lineStyle: { width: 1.5, type: "dashed", color: "#38bdf8" },
          itemStyle: { color: "#38bdf8" },
        },
      ],
    }),
    [chartSeries],
  );

  const thermalPowerChartOption = useMemo<EChartsOption>(
    () => ({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15, 20, 28, 0.96)",
        borderColor: "rgba(148, 163, 184, 0.25)",
        textStyle: { color: "#eef2f6", fontSize: 12 },
      },
      legend: {
        top: 0,
        right: 8,
        textStyle: { color: "#9aa7b8", fontSize: 11 },
      },
      grid: { left: 44, right: 50, top: 34, bottom: 26 },
      xAxis: {
        type: "category",
        boundaryGap: false,
        data: chartSeries.labels,
        axisLine: { lineStyle: { color: "rgba(148, 163, 184, 0.2)" } },
        axisLabel: { color: "#667589", fontSize: 11 },
      },
      yAxis: [
        {
          type: "value",
          name: "°C",
          nameTextStyle: { color: "#667589", fontSize: 11 },
          axisLabel: { color: "#667589", fontSize: 11 },
          splitLine: { lineStyle: { color: "rgba(148, 163, 184, 0.08)" } },
        },
        {
          type: "value",
          name: "W",
          nameTextStyle: { color: "#667589", fontSize: 11 },
          axisLabel: { color: "#667589", fontSize: 11 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "核心温度 (°C)",
          type: "line",
          yAxisIndex: 0,
          smooth: 0.25,
          showSymbol: chartSeries.labels.length <= 2,
          data: chartSeries.tempC,
          lineStyle: { width: 2, color: "#fb7185" },
          itemStyle: { color: "#fb7185" },
        },
        {
          name: "瞬时功耗 (W)",
          type: "line",
          yAxisIndex: 1,
          smooth: 0.25,
          showSymbol: chartSeries.labels.length <= 2,
          data: chartSeries.powerW,
          lineStyle: { width: 2, color: "#34d399" },
          itemStyle: { color: "#34d399" },
          areaStyle: {
            color: {
              type: "linear",
              x: 0,
              y: 0,
              x2: 0,
              y2: 1,
              colorStops: [
                { offset: 0, color: "rgba(52, 211, 153, 0.22)" },
                { offset: 1, color: "rgba(52, 211, 153, 0.01)" },
              ],
            },
          },
        },
      ],
    }),
    [chartSeries],
  );

  const latest: GpuLoadSample | null = metrics?.latest ?? null;
  const summary = metrics?.summary;
  const powerPct =
    latest?.power_draw_w != null &&
    latest?.power_limit_w != null &&
    latest.power_limit_w > 0
      ? Math.min(100, (latest.power_draw_w / latest.power_limit_w) * 100)
      : 0;
  const successRate =
    summary && summary.total_samples > 0
      ? ((summary.ok_samples / summary.total_samples) * 100).toFixed(1)
      : "—";
  const tableRows = (metrics?.samples ?? []).slice(0, 40);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-mark">
            <Activity size={20} />
          </div>
          <div>
            <h1 className="brand-title">
              Colab GPU 负载遥测面板
              <span
                className={`status-pill ${health?.ok ? "online" : "offline"}`}
              >
                <span className="pulse-dot" />
                {health?.ok
                  ? health.collector_enabled
                    ? `后台采集 ${health.interval_seconds ?? 60}s`
                    : "仅查询模式"
                  : "API 离线"}
              </span>
            </h1>
            <p className="brand-subtitle mono">
              {latest
                ? `${latest.session_name} · ${latest.gpu_name} · 最近采样 ${formatLocalTime(latest.recorded_at_ts, true)}`
                : "等待 SQLite GPU 负载采样数据..."}
            </p>
          </div>
        </div>

        <div className="controls-bar">
          <select
            aria-label="筛选 Colab 会话"
            className="control-select mono"
            value={selectedSession}
            onChange={(event) => setSelectedSession(event.target.value)}
          >
            <option value="">全部会话</option>
            {sessionOptions.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>

          <div className="segmented" role="group" aria-label="时间窗口">
            {TIME_WINDOWS.map((win) => (
              <button
                key={win.label}
                type="button"
                className={`seg-btn mono ${hours === win.hours ? "active" : ""}`}
                onClick={() => setHours(win.hours)}
              >
                {win.label}
              </button>
            ))}
          </div>

          <div className="segmented" role="group" aria-label="自动刷新">
            {REFRESH_OPTIONS.map((opt) => (
              <button
                key={opt.label}
                type="button"
                className={`seg-btn mono ${refreshMs === opt.ms ? "active" : ""}`}
                onClick={() => setRefreshMs(opt.ms)}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="ghost-btn"
            onClick={() => void loadAll(true)}
            disabled={loading}
          >
            <RefreshCw size={14} className={loading ? "spin" : ""} />
            刷新
          </button>

          <button
            type="button"
            className="action-btn"
            onClick={() => void handleSampleNow()}
            disabled={sampling}
          >
            {sampling ? (
              <RefreshCw size={14} className="spin" />
            ) : (
              <Play size={14} />
            )}
            {sampling ? "采集中..." : "立即采样"}
          </button>
        </div>
      </header>

      {apiError ? (
        <div className="banner error">
          <span>{apiError}</span>
          <button
            type="button"
            className="ghost-btn"
            onClick={() => void loadAll(true)}
          >
            重试
          </button>
        </div>
      ) : null}

      {notice ? (
        <div className="banner info">
          <span>{notice}</span>
          <button
            type="button"
            className="ghost-btn"
            onClick={() => setNotice(null)}
          >
            关闭
          </button>
        </div>
      ) : null}

      <section className="kpi-grid">
        <article
          className="kpi-card"
          style={{ "--kpi-accent": "var(--accent-compute)" } as React.CSSProperties}
        >
          <div className="kpi-header">
            <span>GPU 算力利用率</span>
            <span className="kpi-icon">
              <Cpu size={15} />
            </span>
          </div>
          <div className="kpi-value mono">
            {formatNum(latest?.utilization_gpu_pct, 0)}
            <span className="kpi-unit">%</span>
          </div>
          <div className="kpi-meter">
            <div
              className="kpi-meter-fill"
              style={{
                width: `${Math.min(100, Math.max(0, latest?.utilization_gpu_pct ?? 0))}%`,
              }}
            />
          </div>
          <div className="kpi-foot mono">
            <span>均值 {formatNum(summary?.avg_gpu_util_pct)}%</span>
            <span>峰值 {formatNum(summary?.max_gpu_util_pct)}%</span>
          </div>
        </article>

        <article
          className="kpi-card"
          style={{ "--kpi-accent": "var(--accent-vram)" } as React.CSSProperties}
        >
          <div className="kpi-header">
            <span>显存占用 (VRAM)</span>
            <span className="kpi-icon">
              <HardDrive size={15} />
            </span>
          </div>
          <div className="kpi-value mono">
            {formatGiB(latest?.memory_used_mib)}
            <span className="kpi-unit">
              / {formatGiB(latest?.memory_total_mib)} GiB
            </span>
          </div>
          <div className="kpi-meter">
            <div
              className="kpi-meter-fill"
              style={{
                width: `${Math.min(100, Math.max(0, latest?.memory_used_pct ?? 0))}%`,
              }}
            />
          </div>
          <div className="kpi-foot mono">
            <span>占比 {formatNum(latest?.memory_used_pct)}%</span>
            <span>带宽均值 {formatNum(summary?.avg_mem_util_pct)}%</span>
          </div>
        </article>

        <article
          className="kpi-card"
          style={{ "--kpi-accent": "var(--accent-temp)" } as React.CSSProperties}
        >
          <div className="kpi-header">
            <span>核心温度</span>
            <span className="kpi-icon">
              <Flame size={15} />
            </span>
          </div>
          <div className="kpi-value mono">
            {formatNum(latest?.temperature_c, 0)}
            <span className="kpi-unit">°C</span>
          </div>
          <div className="kpi-meter">
            <div
              className="kpi-meter-fill"
              style={{
                width: `${Math.min(100, Math.max(0, latest?.temperature_c ?? 0))}%`,
              }}
            />
          </div>
          <div className="kpi-foot mono">
            <span>{thermalLabel(latest?.temperature_c)}</span>
            <span>
              均值 {formatNum(summary?.avg_temperature_c)}°C / 峰值{" "}
              {formatNum(summary?.max_temperature_c)}°C
            </span>
          </div>
        </article>

        <article
          className="kpi-card"
          style={{ "--kpi-accent": "var(--accent-power)" } as React.CSSProperties}
        >
          <div className="kpi-header">
            <span>瞬时功耗</span>
            <span className="kpi-icon">
              <Zap size={15} />
            </span>
          </div>
          <div className="kpi-value mono">
            {formatNum(latest?.power_draw_w, 1)}
            <span className="kpi-unit">
              / {formatNum(latest?.power_limit_w, 0)} W
            </span>
          </div>
          <div className="kpi-meter">
            <div className="kpi-meter-fill" style={{ width: `${powerPct}%` }} />
          </div>
          <div className="kpi-foot mono">
            <span>均值 {formatNum(summary?.avg_power_draw_w)}W</span>
            <span>峰值 {formatNum(summary?.max_power_draw_w)}W</span>
          </div>
        </article>
      </section>

      <section className="workspace-grid">
        <div className="charts-stack">
          <div className="panel">
            <div className="panel-header">
              <h2 className="panel-title">算力与显存负载趋势</h2>
              <span className="panel-meta mono">
                有效样本 {chartSeries.labels.length} 点
              </span>
            </div>
            <div className="panel-body">
              {chartSeries.labels.length > 0 ? (
                <TelemetryChart option={utilChartOption} height={272} />
              ) : (
                <div className="empty-state">
                  当前时间窗口内暂无有效趋势数据，请点击右上角「立即采样」或等待后台采集。
                </div>
              )}
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <h2 className="panel-title">温度与功耗曲线</h2>
              <span className="panel-meta mono">双轴遥测 (°C / W)</span>
            </div>
            <div className="panel-body">
              {chartSeries.labels.length > 0 ? (
                <TelemetryChart option={thermalPowerChartOption} height={250} />
              ) : (
                <div className="empty-state">暂无温度与功耗曲线数据。</div>
              )}
            </div>
          </div>
        </div>

        <aside className="sidebar-stack">
          <div className="panel">
            <div className="panel-header">
              <h2 className="panel-title">
                <Server size={15} />
                Colab 实时状态
              </h2>
              <span className="panel-meta mono">
                {live?.cached ? "缓存" : "实时"}
              </span>
            </div>
            <div className="panel-body">
              {live?.ok && live.usage ? (
                <>
                  <div className="balance-row">
                    <div className="mini-stat">
                      <div className="mini-stat-label">算力余额</div>
                      <div className="mini-stat-value mono">
                        {live.usage.balance_cu.toFixed(1)} CU
                      </div>
                    </div>
                    <div className="mini-stat">
                      <div className="mini-stat-label">消耗速率</div>
                      <div className="mini-stat-value mono">
                        {live.usage.usage_rate.toFixed(2)} /hr
                      </div>
                    </div>
                  </div>
                  <div className="session-list">
                    {live.sessions.length > 0 ? (
                      live.sessions.map((sess) => (
                        <div className="session-item" key={sess.name}>
                          <div className="session-item-top">
                            <strong className="mono">{sess.name}</strong>
                            <span className="session-badge mono">
                              {sess.hardware} · {sess.shape}
                            </span>
                          </div>
                          <span className="panel-meta mono">{sess.endpoint}</span>
                        </div>
                      ))
                    ) : (
                      <div className="panel-meta">当前无活跃 Colab 会话</div>
                    )}
                  </div>
                </>
              ) : (
                <div className="panel-meta">
                  {live?.error
                    ? `Colab 状态查询失败: ${live.error}`
                    : "正在获取 Colab 账户余额与会话..."}
                </div>
              )}
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <h2 className="panel-title">
                <Database size={15} />
                SQLite 存储与统计
              </h2>
              <span className="panel-meta mono">WAL</span>
            </div>
            <div className="panel-body">
              <div className="meta-kv mono">
                <div className="meta-row">
                  <span>总采样</span>
                  <span>{summary?.total_samples ?? 0}</span>
                </div>
                <div className="meta-row">
                  <span>成功 / 失败</span>
                  <span>
                    {summary?.ok_samples ?? 0} / {summary?.error_samples ?? 0}
                  </span>
                </div>
                <div className="meta-row">
                  <span>采集成功率</span>
                  <span>{successRate}%</span>
                </div>
                <div className="meta-row">
                  <span>窗口起点</span>
                  <span>{summary?.first_recorded_at ?? "—"}</span>
                </div>
                <div className="meta-row">
                  <span>数据库</span>
                  <span className="meta-path">
                    {metrics?.db_path ?? health?.db_path ?? "—"}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </aside>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">最近采样明细</h2>
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${includeErrors ? "active" : ""}`}
              onClick={() => setIncludeErrors(true)}
            >
              全部
            </button>
            <button
              type="button"
              className={`seg-btn ${!includeErrors ? "active" : ""}`}
              onClick={() => setIncludeErrors(false)}
            >
              仅成功
            </button>
          </div>
        </div>
        {tableRows.length > 0 ? (
          <div className="table-wrap">
            <table className="telemetry-table mono">
              <thead>
                <tr>
                  <th>本地时间</th>
                  <th>会话</th>
                  <th>GPU</th>
                  <th className="num-col">算力%</th>
                  <th className="num-col">显存带宽%</th>
                  <th className="num-col">显存 GiB/%</th>
                  <th className="num-col">温度</th>
                  <th className="num-col">功耗</th>
                  <th>通道 / 状态</th>
                </tr>
              </thead>
              <tbody>
                {tableRows.map((row) => {
                  const isOk = row.status === "OK";
                  return (
                    <tr key={`${row.id ?? row.recorded_at_ts}-${row.session_name}-${row.gpu_index}`}>
                      <td>{formatLocalTime(row.recorded_at_ts, true)}</td>
                      <td>{row.session_name}</td>
                      <td>
                        #{row.gpu_index} {row.gpu_name}
                      </td>
                      <td className="num-col">
                        {formatNum(row.utilization_gpu_pct, 0)}%
                      </td>
                      <td className="num-col">
                        {formatNum(row.utilization_memory_pct, 0)}%
                      </td>
                      <td className="num-col">
                        {row.memory_used_mib != null && row.memory_total_mib != null
                          ? `${formatGiB(row.memory_used_mib)}/${formatGiB(row.memory_total_mib)}G (${formatNum(row.memory_used_pct, 0)}%)`
                          : "—"}
                      </td>
                      <td className="num-col">
                        {formatNum(row.temperature_c, 0)}°C
                      </td>
                      <td className="num-col">
                        {formatNum(row.power_draw_w, 1)}W
                      </td>
                      <td>
                        <span className={`tag ${isOk ? "ok" : "err"}`}>
                          {isOk
                            ? row.transport || "ok"
                            : `ERR(${row.transport}): ${row.error_message}`}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">当前筛选条件下暂无采样明细。</div>
        )}
      </section>
    </div>
  );
}
