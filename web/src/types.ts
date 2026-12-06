export interface GpuLoadSample {
  id: number | null;
  recorded_at: string;
  recorded_at_ts: number;
  session_name: string;
  endpoint: string;
  hardware: string;
  gpu_index: number;
  gpu_name: string;
  utilization_gpu_pct: number | null;
  utilization_memory_pct: number | null;
  memory_used_mib: number | null;
  memory_total_mib: number | null;
  memory_used_pct: number | null;
  temperature_c: number | null;
  power_draw_w: number | null;
  power_limit_w: number | null;
  transport: string;
  status: "OK" | "ERROR" | string;
  error_message: string;
}

export interface GpuMetricsSummary {
  total_samples: number;
  ok_samples: number;
  error_samples: number;
  first_recorded_at: string | null;
  last_recorded_at: string | null;
  avg_gpu_util_pct: number | null;
  max_gpu_util_pct: number | null;
  min_gpu_util_pct: number | null;
  avg_mem_util_pct: number | null;
  avg_memory_used_mib: number | null;
  max_memory_used_mib: number | null;
  max_memory_total_mib: number | null;
  avg_temperature_c: number | null;
  max_temperature_c: number | null;
  avg_power_draw_w: number | null;
  max_power_draw_w: number | null;
}

export interface MetricsResponse {
  db_path: string;
  db_exists: boolean;
  sessions: string[];
  summary: GpuMetricsSummary;
  latest: GpuLoadSample | null;
  samples: GpuLoadSample[];
}

export interface UsageInfo {
  balance_cu: number;
  usage_rate: number;
  active_assignments: number;
}

export interface SessionInfo {
  name: string;
  endpoint: string;
  hardware: string;
  shape: string;
  variant: string;
  status: string | null;
}

export interface LiveResponse {
  ok: boolean;
  cached: boolean;
  fetched_at: string;
  error: string | null;
  usage: UsageInfo | null;
  sessions: SessionInfo[];
}

export interface HealthResponse {
  ok: boolean;
  version: string;
  db_path: string;
  db_exists: boolean;
  collector_enabled: boolean;
  interval_seconds: number | null;
  server_time: string;
}

export interface SampleResponse {
  ok: boolean;
  recorded_at: string;
  recorded_at_ts: number;
  target_sessions: number;
  written_rows: number;
  ok_count: number;
  error_count: number;
  samples: GpuLoadSample[];
}
