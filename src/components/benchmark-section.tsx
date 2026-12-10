"use client";

import { Badge } from "@astryxdesign/core/Badge";
import { Code } from "@astryxdesign/core/Code";
import { Grid } from "@astryxdesign/core/Grid";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import HomeBenchmarkCharts from "@/components/home-benchmark-charts";
import { CountUpMetric, CraftedCard, ParallaxLayer, ScrollReveal } from "@/components/motion-primitives";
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
      className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] py-20 md:py-28"
    >
      <section className="mx-auto max-w-[1200px] px-6 md:px-8">
        <VStack gap={8}>
          <ParallaxLayer offsetY={14}>
            <ScrollReveal>
              <article className="grid grid-cols-1 items-end gap-6 lg:grid-cols-12">
                <VStack gap={2} className="lg:col-span-7">
                  <HStack gap={2} vAlign="center">
                    <Text type="label" color="accent" className="font-mono tracking-wider">
                      04 / BENCHMARKS
                    </Text>
                    {gpuName && <Badge label={gpuName} variant="neutral" />}
                  </HStack>
                  <Heading
                    id="benchmark-title"
                    level={2}
                    className="!text-[clamp(2rem,4vw,3.1rem)] !leading-[1.08] !tracking-[-0.035em]"
                  >
                    Measured locally.
                  </Heading>
                </VStack>
                <Text color="secondary" className="leading-relaxed lg:col-span-5 lg:text-right">
                  Real endpoint metrics from <Code>latest.json</Code>.
                </Text>
              </article>
            </ScrollReveal>
          </ParallaxLayer>

          {report && runs.length > 0 ? (
            <>
              <Grid columns={{ minWidth: 210, max: 4 }} gap={4}>
                <ScrollReveal delay={0} y={18}>
                  <CraftedCard padding={5}>
                    <VStack gap={2}>
                      <Text size="xsm" color="secondary">
                        Median TTFT (C1)
                      </Text>
                      <Text size="3xl" weight="semibold" className="font-mono tracking-tight">
                        {ttftP50 != null ? (
                          <CountUpMetric value={ttftP50} decimals={1} suffix=" ms" />
                        ) : (
                          "Unavailable"
                        )}
                      </Text>
                      <Text size="xsm" color="secondary" className="font-mono">
                        Short prompt · 68 in
                      </Text>
                    </VStack>
                  </CraftedCard>
                </ScrollReveal>

                <ScrollReveal delay={0.07} y={18}>
                  <CraftedCard padding={5}>
                    <VStack gap={2}>
                      <Text size="xsm" color="secondary">
                        Output throughput
                      </Text>
                      <Text
                        size="3xl"
                        weight="semibold"
                        color="accent"
                        className="font-mono tracking-tight"
                      >
                        {throughput != null ? (
                          <CountUpMetric value={throughput} decimals={1} suffix=" tok/s" />
                        ) : (
                          "Unavailable"
                        )}
                      </Text>
                      <Text size="xsm" color="secondary" className="font-mono">
                        Streamed C1 rate
                      </Text>
                    </VStack>
                  </CraftedCard>
                </ScrollReveal>

                <ScrollReveal delay={0.14} y={18}>
                  <CraftedCard padding={5}>
                    <VStack gap={2}>
                      <Text size="xsm" color="secondary">
                        TPOT estimate (p50)
                      </Text>
                      <Text size="3xl" weight="semibold" className="font-mono tracking-tight">
                        {tpotP50 != null ? (
                          <CountUpMetric value={tpotP50} decimals={1} suffix=" ms" />
                        ) : (
                          "Unavailable"
                        )}
                      </Text>
                      <Text size="xsm" color="secondary" className="font-mono">
                        Per-token decode pace
                      </Text>
                    </VStack>
                  </CraftedCard>
                </ScrollReveal>

                <ScrollReveal delay={0.21} y={18}>
                  <CraftedCard padding={5}>
                    <VStack gap={2}>
                      <Text size="xsm" color="secondary">
                        Greedy consistency
                      </Text>
                      <Text size="3xl" weight="semibold" className="font-mono tracking-tight">
                        {matchRate != null ? (
                          <CountUpMetric value={matchRate} decimals={0} suffix="%" />
                        ) : (
                          `${workloadCount} workloads`
                        )}
                      </Text>
                      <Text size="xsm" color="secondary" className="font-mono">
                        {workloadCount} workloads · C1 &amp; C2
                      </Text>
                    </VStack>
                  </CraftedCard>
                </ScrollReveal>
              </Grid>

              <ScrollReveal y={20}>
                <HomeBenchmarkCharts runs={runs} />
              </ScrollReveal>

              <Text size="xsm" color="secondary">
                Preliminary local run · 3 requests per workload · TPOT estimated from streamed
                output.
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
    </section>
  );
}
