import type {
  HealthResponse,
  LiveResponse,
  MetricsResponse,
  SampleResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.headers ?? {}),
    },
  });

  const text = await response.text();
  let parsed: unknown;
  try {
    parsed = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(`API 返回非 JSON 内容 (HTTP ${response.status})`);
  }

  if (!response.ok) {
    const errMsg =
      typeof parsed === "object" &&
      parsed !== null &&
      "error" in parsed &&
      typeof (parsed as { error: unknown }).error === "string"
        ? (parsed as { error: string }).error
        : `HTTP ${response.status}`;
    throw new Error(errMsg);
  }

  return parsed as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/v1/health");
}

export function fetchMetrics(params: {
  session?: string;
  hours: number;
  limit: number;
  includeErrors: boolean;
}): Promise<MetricsResponse> {
  const search = new URLSearchParams();
  if (params.session) {
    search.set("session", params.session);
  }
  search.set("hours", String(params.hours));
  search.set("limit", String(params.limit));
  search.set("include_errors", params.includeErrors ? "true" : "false");
  return requestJson<MetricsResponse>(`/api/v1/metrics?${search.toString()}`);
}

export function fetchLive(refresh = false): Promise<LiveResponse> {
  const suffix = refresh ? "?refresh=1" : "";
  return requestJson<LiveResponse>(`/api/v1/live${suffix}`);
}

export function triggerSample(payload?: {
  session?: string;
  all_sessions?: boolean;
}): Promise<SampleResponse> {
  return requestJson<SampleResponse>("/api/v1/sample", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload ?? {}),
  });
}
