"use client";

import { Badge } from "@astryxdesign/core/Badge";
import { Code } from "@astryxdesign/core/Code";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import HomeBenchmarkCharts from "@/components/sections/home-benchmark-charts";
import { CountUpMetric, CraftedCard, ParallaxLayer, ScrollReveal } from "@/components/motion/motion-primitives";
import type { BenchmarkReport, BenchmarkRun } from "@/lib/benchmark-types";

export default function BenchmarkSection({
  report,
  runs,
  gpuName,
  ttftP50,
  tpotP50,
  throughput,
  workloadCount,
}: {
  report: BenchmarkReport | null;
  runs: BenchmarkRun[];
  gpuName: string | null;
  ttftP50: number | null;
  tpotP50: number | null;
  throughput: number | null;
  workloadCount: number;
}) {
  const consistency = report?.quality?.exact_output_match_percent_by_workload;
  const consistencyValues = consistency ? Object.values(consistency) : [];
  const matchRate =
    consistencyValues.length > 0
      ? consistencyValues.reduce((acc, v) => acc + v, 0) / consistencyValues.length
      : null;

  return (
    <section
      id="benchmark"
      aria-labelledby="benchmark-title"
      className="relative py-24 md:py-32"
    >
      <section className="mx-auto max-w-[1160px] px-6 md:px-8">
        <VStack gap={10}>
          <ParallaxLayer offsetY={12}>
            <ScrollReveal>
              <article className="grid grid-cols-1 items-end gap-6 lg:grid-cols-12">
                <VStack gap={2} className="lg:col-span-7">
                  <HStack gap={2} vAlign="center">
                    <Text
                      size="base"
                      color="secondary"
                      weight="medium"
                      className="font-mono !text-[12px] tracking-wider"
                    >
                      04 / BENCHMARKS
                    </Text>
                    {gpuName && <Badge label={gpuName} variant="neutral" />}
                  </HStack>
                  <Heading
                    id="benchmark-title"
                    level={2}
                    className="turbo-display-gradient !text-[clamp(2.1rem,4.2vw,3.2rem)] !leading-[1.06] !tracking-[-0.04em]"
                  >
                    Measured locally.
                  </Heading>
                </VStack>
                <Text color="secondary" className="leading-relaxed lg:col-span-5 lg:text-right">
                  RTX 3050 · <Code>latest.json</Code>
                </Text>
              </article>
            </ScrollReveal>
          </ParallaxLayer>

          {report && runs.length > 0 ? (
            <>
              <ScrollReveal y={16}>
                <CraftedCard padding={0} elevation="none" className="overflow-hidden">
                  <article className="grid grid-cols-1 gap-px bg-[color:var(--color-border)] sm:grid-cols-2 lg:grid-cols-4">
                    <VStack gap={2} className="bg-[color:var(--color-background-card)] p-6">
                      <Text size="base" color="secondary" className="!text-[13px]">
                        Median TTFT (C1)
                      </Text>
                      <Text size="3xl" weight="semibold" className="font-mono tracking-tight tabular-nums">
                        {ttftP50 != null ? (
                          <CountUpMetric value={ttftP50} decimals={1} suffix=" ms" />
                        ) : (
                          "Unavailable"
                        )}
                      </Text>
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        Short prompt · 68 in
                      </Text>
                    </VStack>

                    <VStack gap={2} className="bg-[color:var(--color-background-card)] p-6">
                      <Text size="base" color="secondary" className="!text-[13px]">
                        Output throughput
                      </Text>
                      <Text
                        size="3xl"
                        weight="semibold"
                        color="accent"
                        className="font-mono tracking-tight tabular-nums"
                      >
                        {throughput != null ? (
                          <CountUpMetric value={throughput} decimals={1} suffix=" tok/s" />
                        ) : (
                          "Unavailable"
                        )}
                      </Text>
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        Streamed C1 rate
                      </Text>
                    </VStack>

                    <VStack gap={2} className="bg-[color:var(--color-background-card)] p-6">
                      <Text size="base" color="secondary" className="!text-[13px]">
                        TPOT estimate (p50)
                      </Text>
                      <Text size="3xl" weight="semibold" className="font-mono tracking-tight tabular-nums">
                        {tpotP50 != null ? (
                          <CountUpMetric value={tpotP50} decimals={1} suffix=" ms" />
                        ) : (
                          "Unavailable"
                        )}
                      </Text>
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        Per-token decode pace
                      </Text>
                    </VStack>

                    <VStack gap={2} className="bg-[color:var(--color-background-card)] p-6">
                      <Text size="base" color="secondary" className="!text-[13px]">
                        Greedy consistency
                      </Text>
                      <Text size="3xl" weight="semibold" className="font-mono tracking-tight tabular-nums">
                        {matchRate != null ? (
                          <CountUpMetric value={matchRate} decimals={0} suffix="%" />
                        ) : (
                          `${workloadCount} workloads`
                        )}
                      </Text>
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        {workloadCount} workloads · C1 &amp; C2
                      </Text>
                    </VStack>
                  </article>
                </CraftedCard>
              </ScrollReveal>

              <ScrollReveal y={20}>
                <HomeBenchmarkCharts runs={runs} />
              </ScrollReveal>

              <Text size="base" color="secondary" className="!text-[13px]">
                Preliminary sample · 3 requests/level · TPOT estimated.
              </Text>
            </>
          ) : (
            <CraftedCard padding={6}>
              <Text color="secondary">
                No run has been recorded yet. Start the local server and run{" "}
                <Code>scripts/benchmark_serving.py</Code> to populate this section.
              </Text>
            </CraftedCard>
          )}
        </VStack>
      </section>
      <span aria-hidden="true" className="turbo-hairline-divider absolute inset-x-0 bottom-0" />
    </section>
  );
}
