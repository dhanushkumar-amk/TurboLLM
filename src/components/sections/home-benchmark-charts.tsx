"use client";

import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Grid } from "@astryxdesign/core/Grid";
import { HStack } from "@astryxdesign/core/HStack";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import type { BenchmarkRun as Run, BenchmarkSummary } from "@/lib/benchmark-types";
import { CraftedCard } from "@/components/motion/motion-primitives";

const CHART_COLORS = {
  p50: "#f03603",
  p95: "#fb923c",
  p99: "#d6cfcb",
  main: "#f03603",
};

const shortLabel = (run: Run) =>
  `${run.workload.startsWith("short") ? "Short" : "Long"} · C${run.concurrency}`;

function LatencyChart({
  title,
  metric,
  rows,
  caption,
}: {
  title: string;
  metric: "ttft_ms" | "tpot_ms" | "e2e_ms";
  rows: Run[];
  caption: string;
}) {
  const data = rows.map((run) => ({
    label: shortLabel(run),
    p50: run.summary[metric]?.p50 ?? null,
    p95: run.summary[metric]?.p95 ?? null,
    p99: run.summary[metric]?.p99 ?? null,
  }));

  return (
    <CraftedCard padding={5}>
      <VStack gap={4}>
        <HStack justify="between" vAlign="start">
          <VStack gap={1}>
            <Text weight="semibold" size="base">
              {title}
            </Text>
            <Text size="base" color="secondary" className="!text-[12px]">
              {caption}
            </Text>
          </VStack>
          <Text size="base" color="secondary" className="font-mono !text-[12px]">
            ms
          </Text>
        </HStack>

        <article className="h-[220px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data} margin={{ top: 10, right: 12, bottom: 2, left: 0 }}>
              <CartesianGrid stroke="var(--color-border)" vertical={false} />
              <XAxis
                dataKey="label"
                stroke="var(--color-text-secondary)"
                tickLine={false}
                axisLine={false}
                tick={{ fontSize: 11 }}
              />
              <YAxis
                stroke="var(--color-text-secondary)"
                tickLine={false}
                axisLine={false}
                width={52}
                tick={{ fontSize: 11 }}
              />
              <Tooltip
                cursor={{ stroke: "rgba(255,255,255,0.16)", strokeWidth: 1, strokeDasharray: "3 3" }}
                contentStyle={{
                  background: "var(--color-background-popover)",
                  border: "1px solid var(--color-border-emphasized)",
                  borderRadius: 8,
                  color: "var(--color-text-primary)",
                  fontSize: 12,
                }}
              />
              <Line
                type="monotone"
                dataKey="p50"
                name="p50"
                stroke={CHART_COLORS.p50}
                strokeWidth={2.5}
                dot={{ r: 4, fill: CHART_COLORS.p50 }}
                connectNulls
              />
              <Line
                type="monotone"
                dataKey="p95"
                name="p95"
                stroke={CHART_COLORS.p95}
                strokeWidth={1.8}
                strokeDasharray="5 4"
                dot={{ r: 3 }}
                connectNulls
              />
              <Line
                type="monotone"
                dataKey="p99"
                name="p99"
                stroke={CHART_COLORS.p99}
                strokeWidth={1.8}
                strokeDasharray="2 4"
                dot={{ r: 3 }}
                connectNulls
              />
            </LineChart>
          </ResponsiveContainer>
        </article>

        <HStack gap={4} vAlign="center">
          <HStack gap={1.5} vAlign="center">
            <span className="h-[3px] w-3 rounded-full bg-[#f03603]" />
            <Text size="base" color="secondary" className="font-mono !text-[12px]">
              p50
            </Text>
          </HStack>
          <HStack gap={1.5} vAlign="center">
            <span className="h-[3px] w-3 rounded-full bg-[#fb923c]" />
            <Text size="base" color="secondary" className="font-mono !text-[12px]">
              p95
            </Text>
          </HStack>
          <HStack gap={1.5} vAlign="center">
            <span className="h-[3px] w-3 rounded-full bg-[#d6cfcb]" />
            <Text size="base" color="secondary" className="font-mono !text-[12px]">
              p99
            </Text>
          </HStack>
        </HStack>
      </VStack>
    </CraftedCard>
  );
}

function RateChart({
  title,
  metric,
  unit,
  rows,
  note,
}: {
  title: string;
  metric: "output_tokens_per_sec" | "requests_per_sec" | "goodput_requests_per_sec";
  unit: string;
  rows: Run[];
  note: string;
}) {
  const data = rows.map((run) => ({
    label: shortLabel(run),
    value: run.summary[metric] ?? null,
  }));

  return (
    <CraftedCard padding={5}>
      <VStack gap={4}>
        <HStack justify="between" vAlign="start">
          <VStack gap={1}>
            <Text weight="semibold" size="base">
              {title}
            </Text>
            <Text size="base" color="secondary" className="!text-[12px]">
              {note}
            </Text>
          </VStack>
          <Text size="base" color="secondary" className="font-mono !text-[12px]">
            {unit}
          </Text>
        </HStack>

        <article className="h-[220px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data} margin={{ top: 10, right: 12, bottom: 2, left: 0 }}>
              <defs>
                <linearGradient id={`grad-${metric}`} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#f03603" stopOpacity={0.35} />
                  <stop offset="95%" stopColor="#f03603" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="var(--color-border)" vertical={false} />
              <XAxis
                dataKey="label"
                stroke="var(--color-text-secondary)"
                tickLine={false}
                axisLine={false}
                tick={{ fontSize: 11 }}
              />
              <YAxis
                stroke="var(--color-text-secondary)"
                tickLine={false}
                axisLine={false}
                width={52}
                tick={{ fontSize: 11 }}
              />
              <Tooltip
                cursor={{ stroke: "rgba(255,255,255,0.16)", strokeWidth: 1, strokeDasharray: "3 3" }}
                contentStyle={{
                  background: "var(--color-background-popover)",
                  border: "1px solid var(--color-border-emphasized)",
                  borderRadius: 8,
                  color: "var(--color-text-primary)",
                  fontSize: 12,
                }}
              />
              <Area
                type="monotone"
                dataKey="value"
                name={title}
                stroke={CHART_COLORS.main}
                strokeWidth={2.5}
                fillOpacity={1}
                fill={`url(#grad-${metric})`}
                dot={{ r: 4, fill: CHART_COLORS.main }}
                activeDot={{ r: 6 }}
                connectNulls
              />
            </AreaChart>
          </ResponsiveContainer>
        </article>

        <Text size="base" color="secondary" className="font-mono !text-[12px]">
          TurboLLM · measured local series
        </Text>
      </VStack>
    </CraftedCard>
  );
}

export default function HomeBenchmarkCharts({ runs }: { runs: Run[] }) {
  const [group, setGroup] = useState<string>("latency");
  const prefersReduced = useReducedMotion();

  const byMetric = (key: keyof BenchmarkSummary) =>
    runs.some((r) => r.summary[key] != null);

  const latencyCharts = [
    byMetric("ttft_ms") && (
      <LatencyChart
        key="ttft"
        title="Time to first token"
        metric="ttft_ms"
        rows={runs}
        caption="Responsiveness · percentile tails"
      />
    ),
    byMetric("tpot_ms") && (
      <LatencyChart
        key="tpot"
        title="TPOT estimate"
        metric="tpot_ms"
        rows={runs}
        caption="Decode pace · streamed-duration estimate"
      />
    ),
    byMetric("e2e_ms") && (
      <LatencyChart
        key="e2e"
        title="End-to-end latency"
        metric="e2e_ms"
        rows={runs}
        caption="Request start through completion"
      />
    ),
  ].filter(Boolean);

  const throughputCharts = [
    byMetric("output_tokens_per_sec") && (
      <RateChart
        key="tokens"
        title="Output throughput"
        metric="output_tokens_per_sec"
        unit="tok/s"
        rows={runs}
        note="System output tokens per second"
      />
    ),
    byMetric("requests_per_sec") && (
      <RateChart
        key="requests"
        title="Request rate"
        metric="requests_per_sec"
        unit="req/s"
        rows={runs}
        note="Completed requests per second"
      />
    ),
    byMetric("goodput_requests_per_sec") && (
      <RateChart
        key="goodput"
        title="SLO goodput"
        metric="goodput_requests_per_sec"
        unit="req/s"
        rows={runs}
        note="Requests meeting TTFT & ITL SLOs"
      />
    ),
  ].filter(Boolean);

  return (
    <VStack gap={5}>
      <HStack justify="between" vAlign="center" className="flex-wrap gap-3">
        <SegmentedControl
          value={group}
          onChange={setGroup}
          label="Benchmark chart view"
          size="md"
        >
          <SegmentedControlItem value="latency" label="Latency percentiles" />
          <SegmentedControlItem value="throughput" label="Throughput & goodput" />
          <SegmentedControlItem value="table" label="Run table" />
        </SegmentedControl>

        <Text size="base" color="secondary" className="font-mono !text-[13px]">
          {runs.length} recorded local configurations
        </Text>
      </HStack>

      <AnimatePresence mode="wait">
        <motion.section
          key={group}
          initial={prefersReduced ? false : { opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={prefersReduced ? undefined : { opacity: 0, y: -8 }}
          transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
        >
          {group === "table" ? (
            <CraftedCard padding={0}>
              <article className="overflow-x-auto">
                <table className="w-full border-collapse text-left">
                  <thead>
                    <tr className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)]">
                      <th className="px-5 py-3.5 text-xs font-medium text-[color:var(--color-text-secondary)]">
                        Workload
                      </th>
                      <th className="px-5 py-3.5 text-xs font-medium text-[color:var(--color-text-secondary)]">
                        Concurrency
                      </th>
                      <th className="px-5 py-3.5 text-right text-xs font-medium text-[color:var(--color-text-secondary)]">
                        TTFT p50
                      </th>
                      <th className="px-5 py-3.5 text-right text-xs font-medium text-[color:var(--color-text-secondary)]">
                        TPOT p50
                      </th>
                      <th className="px-5 py-3.5 text-right text-xs font-medium text-[color:var(--color-text-secondary)]">
                        E2E p50
                      </th>
                      <th className="px-5 py-3.5 text-right text-xs font-medium text-[color:var(--color-text-secondary)]">
                        Output tok/s
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[color:var(--color-border)]">
                    {runs.map((run) => (
                      <tr
                        key={`${run.workload}-${run.concurrency}`}
                        className="hover:bg-[color:var(--color-background-surface)]"
                      >
                        <td className="px-5 py-3.5 font-mono text-xs text-[color:var(--color-text-primary)]">
                          {run.workload}
                        </td>
                        <td className="px-5 py-3.5 font-mono text-xs text-[color:var(--color-text-secondary)]">
                          C{run.concurrency}
                        </td>
                        <td className="px-5 py-3.5 text-right font-mono text-xs tabular-nums text-[color:var(--color-text-primary)]">
                          {run.summary.ttft_ms?.p50 != null
                            ? `${run.summary.ttft_ms.p50.toFixed(1)} ms`
                            : "—"}
                        </td>
                        <td className="px-5 py-3.5 text-right font-mono text-xs tabular-nums text-[color:var(--color-text-primary)]">
                          {run.summary.tpot_ms?.p50 != null
                            ? `${run.summary.tpot_ms.p50.toFixed(1)} ms`
                            : "—"}
                        </td>
                        <td className="px-5 py-3.5 text-right font-mono text-xs tabular-nums text-[color:var(--color-text-primary)]">
                          {run.summary.e2e_ms?.p50 != null
                            ? `${run.summary.e2e_ms.p50.toFixed(0)} ms`
                            : "—"}
                        </td>
                        <td className="px-5 py-3.5 text-right font-mono text-xs tabular-nums text-[color:var(--color-text-accent)]">
                          {run.summary.output_tokens_per_sec != null
                            ? run.summary.output_tokens_per_sec.toFixed(1)
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </article>
            </CraftedCard>
          ) : (
            <Grid columns={{ minWidth: 280, max: 3 }} gap={5}>
              {group === "latency" ? latencyCharts : throughputCharts}
            </Grid>
          )}
        </motion.section>
      </AnimatePresence>
    </VStack>
  );
}
