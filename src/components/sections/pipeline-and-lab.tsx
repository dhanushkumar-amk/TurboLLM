"use client";

import { useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Cpu, Database, Gauge } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Code } from "@astryxdesign/core/Code";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Slider } from "@astryxdesign/core/Slider";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import ForwardPipelineDiagram from "@/components/sections/forward-pipeline-diagram";
import { CraftedCard, ScrollReveal } from "@/components/motion/motion-primitives";

const CONTEXT_STOPS = [512, 1024, 2048, 4096, 8192, 16384, 32768] as const;

export default function PipelineAndLab() {
  const [labTab, setLabTab] = useState<string>("memory");
  const [contextIndex, setContextIndex] = useState<number>(3);
  const [requests, setRequests] = useState<number>(4);
  const prefersReduced = useReducedMotion();

  const contextTokens = CONTEXT_STOPS[contextIndex] ?? 4096;
  // Exact formula from architecture.md: 2 tensors * 24 layers * 2 KV heads * 64 head_dim * 2 bytes (FP16)
  const kvBytesPerToken = 2 * 24 * 2 * 64 * 2;
  const totalBytes = kvBytesPerToken * contextTokens * requests;
  const cacheMiB = totalBytes / (1024 * 1024);
  const cacheGiB = totalBytes / (1024 * 1024 * 1024);
  // Schematic ~1.0 GiB baseline for FP16 0.5B weights inside 8 GiB RTX 3050 VRAM
  const weightsGiB = 1.0;
  const usedPercent = Math.min(((weightsGiB + cacheGiB) / 8) * 100, 100);
  const kvPercent = Math.min((cacheGiB / 8) * 100, 100);

  return (
    <>
      <section
        id="pipeline"
        aria-labelledby="pipeline-title"
        className="relative py-24 md:py-32"
      >
        <section className="mx-auto max-w-[1160px] px-6 md:px-8">
          <VStack gap={10}>
            <ScrollReveal>
              <article className="grid grid-cols-1 items-end gap-6 lg:grid-cols-12">
                <VStack gap={2} className="lg:col-span-7">
                  <Text
                    size="base"
                    color="secondary"
                    weight="medium"
                    className="font-mono !text-[12px] tracking-wider"
                  >
                    02 / PIPELINE
                  </Text>
                  <Heading
                    id="pipeline-title"
                    level={2}
                    className="turbo-display-gradient !text-[clamp(2.1rem,4.2vw,3.2rem)] !leading-[1.06] !tracking-[-0.04em]"
                  >
                    Trace the forward pass.
                  </Heading>
                </VStack>
                <Text color="secondary" className="leading-relaxed lg:col-span-5 lg:text-right">
                  Click a phase to inspect data flow.
                </Text>
              </article>
            </ScrollReveal>

            <ScrollReveal y={20}>
              <ForwardPipelineDiagram />
            </ScrollReveal>
          </VStack>
        </section>
        <span aria-hidden="true" className="turbo-hairline-divider absolute inset-x-0 bottom-0" />
      </section>

      <section
        id="memory-lab"
        aria-labelledby="lab-title"
        className="relative py-24 md:py-32"
      >
        <section className="mx-auto max-w-[1160px] px-6 md:px-8">
          <VStack gap={10}>
            <ScrollReveal>
              <article className="grid grid-cols-1 items-end gap-6 lg:grid-cols-12">
                <VStack gap={2} className="lg:col-span-7">
                  <Text
                    size="base"
                    color="secondary"
                    weight="medium"
                    className="font-mono !text-[12px] tracking-wider"
                  >
                    03 / MEMORY LAB
                  </Text>
                  <Heading
                    id="lab-title"
                    level={2}
                    className="turbo-display-gradient !text-[clamp(2.1rem,4.2vw,3.2rem)] !leading-[1.06] !tracking-[-0.04em]"
                  >
                    Budget the KV cache.
                  </Heading>
                </VStack>
                <Text color="secondary" className="leading-relaxed lg:col-span-5 lg:text-right">
                  12 KB/token FP16 · 8 GB VRAM.
                </Text>
              </article>
            </ScrollReveal>

            <ScrollReveal y={24}>
              <CraftedCard padding={0} elevation="low">
                <header className="flex flex-wrap items-center justify-between gap-4 border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-6 py-4">
                  <HStack gap={2} vAlign="center" className="flex-wrap">
                    <span
                      aria-hidden="true"
                      className="turbo-dot-glow h-2 w-2 rounded-full bg-[color:var(--color-accent)]"
                    />
                    <Text size="base" weight="medium" className="font-mono !text-[13px]">
                      24L × 2KV × 64D × K/V × FP16 = 12,288 B/tok
                    </Text>
                  </HStack>

                  <SegmentedControl
                    value={labTab}
                    onChange={setLabTab}
                    label="Resource lab view"
                    size="sm"
                  >
                    <SegmentedControlItem
                      value="memory"
                      label="Memory map"
                      icon={<Database size={14} />}
                    />
                    <SegmentedControlItem
                      value="scheduler"
                      label="Scheduler lanes"
                      icon={<Gauge size={14} />}
                    />
                  </SegmentedControl>
                </header>

                {labTab === "memory" ? (
                  <article className="grid grid-cols-1 gap-8 p-6 md:grid-cols-12 md:p-8">
                    <VStack gap={6} className="turbo-neutral-controls md:col-span-6">
                      <Slider
                        label="Context tokens per sequence"
                        value={contextIndex}
                        min={0}
                        max={CONTEXT_STOPS.length - 1}
                        step={1}
                        valueDisplay="text"
                        formatValue={(idx) => `${(CONTEXT_STOPS[idx] ?? 4096).toLocaleString()} tok`}
                        marks={CONTEXT_STOPS.map((val, idx) => ({
                          value: idx,
                          label: val >= 1024 ? `${val / 1024}K` : String(val),
                        }))}
                        onChange={(v: number | [number, number]) =>
                          setContextIndex(typeof v === "number" ? v : v[0])
                        }
                      />

                      <Slider
                        label="Concurrent active sequences"
                        value={requests}
                        min={1}
                        max={16}
                        step={1}
                        valueDisplay="text"
                        formatValue={(val) => `${val} ${val === 1 ? "seq" : "seqs"}`}
                        onChange={(v: number | [number, number]) =>
                          setRequests(typeof v === "number" ? v : v[0])
                        }
                      />

                      <Text size="base" color="secondary" className="!text-[13px]">
                        32K seq = <Code>0.375 GiB</Code>.
                      </Text>
                    </VStack>

                    <article className="rounded-[12px] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-6 md:col-span-6">
                      <VStack gap={5}>
                        <HStack justify="between" vAlign="center">
                          <HStack gap={2} vAlign="center">
                            <Cpu size={16} className="text-[color:var(--color-text-secondary)]" />
                            <Text size="base" color="secondary" className="font-mono !text-[12px]">
                              RTX 3050 · 8.0 GiB BUDGET
                            </Text>
                          </HStack>
                          <Badge
                            label={usedPercent > 85 ? "Tight VRAM" : "Healthy headroom"}
                            variant={usedPercent > 85 ? "warning" : "neutral"}
                          />
                        </HStack>

                        <VStack gap={1}>
                          <Text
                            size="4xl"
                            weight="semibold"
                            className="font-mono tabular-nums tracking-tight"
                          >
                            {cacheGiB < 1
                              ? `${cacheMiB.toFixed(0)} MiB`
                              : `${cacheGiB.toFixed(3)} GiB`}
                          </Text>
                          <Text size="base" color="secondary" className="!text-[13px]">
                            Estimated KV-cache allocation across {requests} active{" "}
                            {requests === 1 ? "sequence" : "sequences"}
                          </Text>
                        </VStack>

                        <VStack gap={2}>
                          <article className="flex h-3 w-full overflow-hidden rounded-full border border-[color:var(--color-border)] bg-[color:var(--color-track)]">
                            <span
                              style={{ width: "12.5%" }}
                              className="h-full bg-[color:var(--color-text-disabled)]"
                            />
                            <motion.span
                              animate={{ width: `${Math.min(kvPercent, 87.5)}%` }}
                              transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
                              className="h-full bg-[color:var(--color-accent)]"
                            />
                          </article>
                          <HStack justify="between" vAlign="center">
                            <Text size="base" color="secondary" className="font-mono !text-[12px]">
                              Weights 1.0 GiB + KV {kvPercent.toFixed(1)}%
                            </Text>
                            <Text size="base" weight="semibold" className="font-mono !text-[12px]">
                              {Math.round(usedPercent)}% used
                            </Text>
                          </HStack>
                        </VStack>

                        <article className="grid grid-cols-2 gap-4 border-t border-[color:var(--color-border)] pt-4">
                          <VStack gap={0.5}>
                            <Text size="base" color="secondary" className="!text-[13px]">
                              Per sequence
                            </Text>
                            <Text size="base" weight="semibold" className="font-mono tabular-nums">
                              {(cacheMiB / requests).toFixed(1)} MiB
                            </Text>
                          </VStack>
                          <VStack gap={0.5}>
                            <Text size="base" color="secondary" className="!text-[13px]">
                              KV share of 8 GiB
                            </Text>
                            <Text size="base" weight="semibold" className="font-mono tabular-nums">
                              {kvPercent.toFixed(1)}%
                            </Text>
                          </VStack>
                        </article>
                      </VStack>
                    </article>
                  </article>
                ) : (
                  <article className="grid grid-cols-1 gap-8 p-6 md:grid-cols-12 md:p-8">
                    <VStack gap={5} className="turbo-neutral-controls md:col-span-5">
                      <Slider
                        label="Active sequences in decode batch"
                        value={requests}
                        min={1}
                        max={16}
                        step={1}
                        valueDisplay="text"
                        formatValue={(val) => `${val} lanes`}
                        onChange={(v: number | [number, number]) =>
                          setRequests(typeof v === "number" ? v : v[0])
                        }
                      />
                      <Text color="secondary">
                        Compact caches batched at decode.
                      </Text>
                      <HStack gap={5} className="border-t border-[color:var(--color-border)] pt-4">
                        <VStack gap={0.5}>
                          <Text size="base" color="secondary" className="!text-[13px]">
                            Visible lanes
                          </Text>
                          <Text size="base" weight="semibold" className="font-mono">
                            {Math.min(requests, 8)} / {requests}
                          </Text>
                        </VStack>
                        <VStack gap={0.5}>
                          <Text size="base" color="secondary" className="!text-[13px]">
                            Batch mode
                          </Text>
                          <Text size="base" weight="semibold" color="primary" className="font-mono">
                            Continuous decode
                          </Text>
                        </VStack>
                      </HStack>
                    </VStack>

                    <VStack gap={3} className="md:col-span-7">
                      {Array.from({ length: Math.min(requests, 8) }, (_, index) => {
                        const phase =
                          index % 3 === 0 ? "decode" : index % 3 === 1 ? "prefill" : "admit";
                        return (
                          <article
                            key={index}
                            className="flex items-center gap-3 rounded-[8px] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] px-4 py-2.5"
                          >
                            <Text size="base" color="secondary" className="w-10 font-mono !text-[12px]">
                              R{String(index + 1).padStart(2, "0")}
                            </Text>
                            <article className="relative h-2 flex-1 overflow-hidden rounded-full bg-[color:var(--color-track)]">
                              <motion.span
                                className="absolute inset-y-0 left-0 w-1/3 rounded-full bg-[color:var(--color-accent)]"
                                animate={
                                  prefersReduced
                                    ? undefined
                                    : { x: ["-30%", "230%"] }
                                }
                                transition={{
                                  duration: 2.1,
                                  repeat: Infinity,
                                  delay: index * 0.22,
                                  ease: "linear",
                                }}
                              />
                            </article>
                            <Badge
                              label={phase}
                              variant={phase === "decode" ? "orange" : "neutral"}
                            />
                          </article>
                        );
                      })}
                    </VStack>
                  </article>
                )}
              </CraftedCard>
            </ScrollReveal>
          </VStack>
        </section>
        <span aria-hidden="true" className="turbo-hairline-divider absolute inset-x-0 bottom-0" />
      </section>
    </>
  );
}
