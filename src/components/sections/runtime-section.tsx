"use client";

import { motion, useReducedMotion } from "motion/react";
import { Check, Layers3, Radio, Timer } from "lucide-react";
import { Code } from "@astryxdesign/core/Code";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import {
  CraftedCard,
  ParallaxLayer,
  ScrollReveal,
} from "@/components/motion/motion-primitives";

export default function RuntimeSection() {
  const prefersReduced = useReducedMotion();

  return (
    <section
      id="runtime"
      aria-labelledby="runtime-title"
      className="relative py-24 md:py-32"
    >
      <section className="mx-auto max-w-[1160px] px-6 md:px-8">
        <VStack gap={10}>
          <ParallaxLayer offsetY={10}>
            <ScrollReveal>
              <VStack gap={3} hAlign="center" className="mx-auto max-w-[600px] text-center">
                <Text
                  size="base"
                  color="secondary"
                  weight="medium"
                  className="font-mono !text-[12px] tracking-wider"
                >
                  01 / RUNTIME
                </Text>
                <Heading
                  id="runtime-title"
                  level={2}
                  justify="center"
                  className="turbo-display-gradient !text-[clamp(2.1rem,4.2vw,3.2rem)] !leading-[1.06] !tracking-[-0.04em]"
                >
                  Built to inspect.
                </Heading>
                <Text color="secondary" justify="center">
                  Readable PyTorch. Zero hidden kernels.
                </Text>
              </VStack>
            </ScrollReveal>
          </ParallaxLayer>

          <article className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <ScrollReveal delay={0} y={20} className="lg:col-span-7">
              <CraftedCard enableTilt padding={6}>
                <VStack gap={5} className="h-full justify-between">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center">
                      <Timer size={18} className="text-[color:var(--color-text-secondary)]" />
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        01 · FP16 / INT8 / INT4
                      </Text>
                    </HStack>

                    <article className="rounded-[10px] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-4">
                      <VStack gap={2}>
                        {[
                          { label: "RMSNorm (FP32 accum)", status: "exact" },
                          { label: "RoPE (theta, 64-dim)", status: "exact" },
                          { label: "GQA (14Q / 2KV)", status: "exact" },
                          { label: "SwiGLU (896 -> 4864)", status: "exact" },
                        ].map((row, i) => (
                          <motion.article
                            key={row.label}
                            initial={prefersReduced ? false : { opacity: 0.5, x: -4 }}
                            whileInView={{ opacity: 1, x: 0 }}
                            viewport={{ once: true }}
                            transition={{ delay: 0.08 + i * 0.05, duration: 0.3 }}
                            className="flex items-center justify-between border-b border-[color:var(--color-border)] pb-2 last:border-b-0 last:pb-0"
                          >
                            <Text size="base" color="secondary" className="font-mono !text-[12px]">
                              {row.label}
                            </Text>
                            <HStack gap={1} vAlign="center">
                              <Check size={13} className="text-[#4ADE80]" />
                              <Text size="base" color="primary" className="font-mono !text-[12px]">
                                {row.status}
                              </Text>
                            </HStack>
                          </motion.article>
                        ))}
                      </VStack>
                    </article>

                    <VStack gap={1.5}>
                      <Heading level={3} className="!text-xl !tracking-tight">
                        Execute the model
                      </Heading>
                      <Text color="secondary">
                        Multi-arch decoder with HF parity &amp; quantization.
                      </Text>
                    </VStack>
                  </VStack>

                  <Code color="secondary">turbo_llm/model.py</Code>
                </VStack>
              </CraftedCard>
            </ScrollReveal>

            <ScrollReveal delay={0.08} y={20} className="lg:col-span-5">
              <CraftedCard enableTilt padding={6}>
                <VStack gap={5} className="h-full justify-between">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center">
                      <Layers3 size={18} className="text-[color:var(--color-text-secondary)]" />
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        02 · 0.375 GiB @ 32K
                      </Text>
                    </HStack>

                    <article className="rounded-[10px] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-4">
                      <VStack gap={2}>
                        <HStack justify="between" vAlign="center">
                          <Text size="base" color="secondary" className="font-mono !text-[12px]">
                            KV block pool (24 layers)
                          </Text>
                          <Text size="base" color="primary" weight="medium" className="font-mono !text-[12px]">
                            12 KB/tok
                          </Text>
                        </HStack>
                        <article className="grid grid-cols-8 gap-1.5 py-1">
                          {Array.from({ length: 16 }, (_, idx) => {
                            const kind = idx < 4 ? "weights" : idx < 11 ? "kv" : "free";
                            return (
                              <motion.span
                                key={idx}
                                initial={prefersReduced ? false : { opacity: 0.3, scale: 0.9 }}
                                whileInView={{ opacity: 1, scale: 1 }}
                                animate={
                                  kind === "kv" && !prefersReduced
                                    ? { opacity: [0.75, 1, 0.75] }
                                    : undefined
                                }
                                viewport={{ once: true }}
                                transition={{
                                  delay: 0.025 * idx,
                                  duration: kind === "kv" ? 2.6 : 0.3,
                                  repeat: kind === "kv" ? Infinity : 0,
                                  ease: "easeInOut",
                                }}
                                className={`h-4 rounded-[4px] border ${
                                  kind === "weights"
                                    ? "border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-muted)]"
                                    : kind === "kv"
                                      ? "border-[color:var(--color-border-accent)] bg-[color:var(--color-accent-muted)]"
                                      : "border-[color:var(--color-border)] bg-[color:var(--color-background-card)]"
                                }`}
                              />
                            );
                          })}
                        </article>
                        <Text size="base" color="secondary" className="font-mono !text-[12px]">
                          (layers, 2, blocks, 2, block_sz, 64)
                        </Text>
                      </VStack>
                    </article>

                    <VStack gap={1.5}>
                      <Heading level={3} className="!text-xl !tracking-tight">
                        Own the memory
                      </Heading>
                      <Text color="secondary">
                        Paged KV blocks and automatic prefix reuse.
                      </Text>
                    </VStack>
                  </VStack>

                  <Code color="secondary">turbo_llm/cache.py</Code>
                </VStack>
              </CraftedCard>
            </ScrollReveal>

            <ScrollReveal delay={0.14} y={20} className="lg:col-span-12">
              <CraftedCard enableTilt padding={6}>
                <article className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
                  <VStack gap={4} className="lg:col-span-5">
                    <HStack gap={2} vAlign="center">
                      <Radio size={18} className="text-[color:var(--color-text-secondary)]" />
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        03 · SSE + COMPILE
                      </Text>
                    </HStack>
                    <VStack gap={1.5}>
                      <Heading level={3} className="!text-2xl !tracking-tight">
                        Serve real requests
                      </Heading>
                      <Text color="secondary">
                        Scheduled SSE streams, continuous batching, and compiled decode.
                      </Text>
                    </VStack>
                    <HStack gap={2} className="flex-wrap">
                      <Code color="secondary">turbo_llm/scheduler.py</Code>
                      <Code color="secondary">/v1/chat/completions</Code>
                    </HStack>
                  </VStack>

                  <article className="rounded-[12px] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-5 lg:col-span-7">
                    <VStack gap={3}>
                      {[
                        { id: "R01", state: "decode", pct: 78 },
                        { id: "R02", state: "decode", pct: 52 },
                        { id: "R03", state: "admit", pct: 24 },
                      ].map((lane, idx) => (
                        <HStack key={lane.id} gap={3} vAlign="center">
                          <Text size="base" color="secondary" className="w-9 font-mono !text-[12px]">
                            {lane.id}
                          </Text>
                          <article className="relative h-2 flex-1 overflow-hidden rounded-full bg-[color:var(--color-track)]">
                            <motion.span
                              className="block h-full rounded-full bg-[color:var(--color-accent)]"
                              initial={prefersReduced ? { width: `${lane.pct}%` } : { width: "16%" }}
                              animate={
                                prefersReduced
                                  ? { width: `${lane.pct}%` }
                                  : { width: ["18%", `${lane.pct}%`, "92%", `${lane.pct}%`] }
                              }
                              transition={{
                                duration: 3.4,
                                repeat: Infinity,
                                delay: idx * 0.35,
                                ease: "easeInOut",
                              }}
                            />
                          </article>
                          <Text size="base" color="secondary" className="w-14 text-right font-mono !text-[12px]">
                            {lane.state}
                          </Text>
                        </HStack>
                      ))}
                    </VStack>
                  </article>
                </article>
              </CraftedCard>
            </ScrollReveal>
          </article>
        </VStack>
      </section>
      <span aria-hidden="true" className="turbo-hairline-divider absolute inset-x-0 bottom-0" />
    </section>
  );
}
