export type Percentiles = { p50: number | null; p95: number | null; p99: number | null };

export type BenchmarkSummary = {
  ttft_ms?: Percentiles;
  tpot_ms?: Percentiles;
  e2e_ms?: Percentiles;
  output_tokens_per_sec?: number;
  requests_per_sec?: number;
  goodput_requests_per_sec?: number;
};

export type BenchmarkRun = {
  engine: string;
  concurrency: number;
  workload: string;
  summary: BenchmarkSummary;
};

export type BenchmarkReport = {
  created_at: string;
  title?: string;
  hardware?: { gpu?: string | null };
  workload: {
    workloads?: unknown[];
    concurrency?: number[];
    requests_per_engine_per_level?: number;
  };
  runs: BenchmarkRun[];
  quality?: { exact_output_match_percent_by_workload?: Record<string, number> };
};
