"use client";

import { motion, useReducedMotion } from "motion/react";
import { Check, Layers3, Radio, Timer } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Code } from "@astryxdesign/core/Code";
import { Divider } from "@astryxdesign/core/Divider";
import { Grid } from "@astryxdesign/core/Grid";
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
      className="relative border-b border-[color:var(--color-border)] py-20 md:py-28"
    >
      <section className="mx-auto max-w-[1200px] px-6 md:px-8">
        <VStack gap={8}>
          <ParallaxLayer offsetY={12}>
            <ScrollReveal>
              <article className="grid grid-cols-1 items-end gap-6 lg:grid-cols-12">
                <VStack gap={2} className="lg:col-span-7">
                  <Text
                    size="base"
                    color="accent"
                    weight="medium"
                    className="font-mono !text-[12px] tracking-wider"
                  >
                    01 / RUNTIME
                  </Text>
                  <Heading
                    id="runtime-title"
                    level={2}
                    className="!text-[clamp(2rem,4vw,3.1rem)] !leading-[1.08] !tracking-[-0.035em]"
                  >
                    Built to inspect.
                  </Heading>
                </VStack>
                <Text color="secondary" className="leading-relaxed lg:col-span-5 lg:text-right">
                  Readable PyTorch modules. Zero hidden C++ kernels.
                </Text>
              </article>
            </ScrollReveal>
          </ParallaxLayer>

          <Grid columns={{ minWidth: 290, max: 3 }} gap={5}>
            <ScrollReveal delay={0} y={24}>
              <CraftedCard enableTilt padding={6}>
                <VStack gap={5} className="h-full justify-between">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center">
                      <HStack gap={2} vAlign="center">
                        <Timer size={18} className="text-[color:var(--color-icon-accent)]" />
                        <Text size="base" color="secondary" className="font-mono !text-[12px]">
                          01
                        </Text>
                      </HStack>
                      <Badge label="Parity checked" variant="orange" />
                    </HStack>

                    <article className="rounded-[10px] border border-[color:var(--color-border)] bg-[#FAFAFA] p-4">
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
                            transition={{ delay: 0.1 + i * 0.06, duration: 0.35 }}
                            className="flex items-center justify-between border-b border-[color:var(--color-border)] pb-2 last:border-b-0 last:pb-0"
                          >
                            <Text size="base" color="secondary" className="font-mono !text-[12px]">
                              {row.label}
                            </Text>
                            <HStack gap={1} vAlign="center">
                              <Check size={13} className="text-[color:var(--color-icon-accent)]" />
                              <Text size="base" color="accent" className="font-mono !text-[12px]">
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
                        Logit-verified Qwen layers with eager or SDPA attention.
                      </Text>
                    </VStack>
                  </VStack>

                  <VStack gap={3}>
                    <Divider />
                    <HStack justify="between" vAlign="center">
                      <Code color="secondary">scripts/verify_model.py</Code>
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        FP32 / FP16
                      </Text>
                    </HStack>
                  </VStack>
                </VStack>
              </CraftedCard>
            </ScrollReveal>

            <ScrollReveal delay={0.08} y={24}>
              <CraftedCard enableTilt padding={6}>
                <VStack gap={5} className="h-full justify-between">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center">
                      <HStack gap={2} vAlign="center">
                        <Layers3 size={18} className="text-[color:var(--color-icon-accent)]" />
                        <Text size="base" color="secondary" className="font-mono !text-[12px]">
                          02
                        </Text>
                      </HStack>
                      <Badge label="Contiguous + Paged" variant="neutral" />
                    </HStack>

                    <article className="rounded-[10px] border border-[color:var(--color-border)] bg-[#FAFAFA] p-4">
                      <VStack gap={2}>
                        <HStack justify="between" vAlign="center">
                          <Text size="base" color="secondary" className="font-mono !text-[12px]">
                            KV block pool (24 layers)
                          </Text>
                          <Text size="base" color="accent" weight="medium" className="font-mono !text-[12px]">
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
                                viewport={{ once: true }}
                                transition={{ delay: 0.025 * idx, duration: 0.3 }}
                                className={`h-4 rounded-[4px] border ${
                                  kind === "weights"
                                    ? "border-[color:var(--color-border-emphasized)] bg-[#E5E5E5]"
                                    : kind === "kv"
                                      ? "border-[#F03603]/45 bg-[#FFF0EB]"
                                      : "border-[color:var(--color-border)] bg-white"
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
                        Contiguous decode caches and paged VRAM block tables.
                      </Text>
                    </VStack>
                  </VStack>

                  <VStack gap={3}>
                    <Divider />
                    <HStack justify="between" vAlign="center">
                      <Code color="secondary">turbo_llm/cache.py</Code>
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        0.375 GiB @ 32K
                      </Text>
                    </HStack>
                  </VStack>
                </VStack>
              </CraftedCard>
            </ScrollReveal>

            <ScrollReveal delay={0.16} y={24}>
              <CraftedCard enableTilt padding={6}>
                <VStack gap={5} className="h-full justify-between">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center">
                      <HStack gap={2} vAlign="center">
                        <Radio size={18} className="text-[color:var(--color-icon-accent)]" />
                        <Text size="base" color="secondary" className="font-mono !text-[12px]">
                          03
                        </Text>
                      </HStack>
                      <Badge label="Continuous batch" variant="neutral" />
                    </HStack>

                    <article className="rounded-[10px] border border-[color:var(--color-border)] bg-[#FAFAFA] p-4">
                      <VStack gap={3}>
                        {[
                          { id: "R01", state: "decode", pct: 78 },
                          { id: "R02", state: "decode", pct: 52 },
                          { id: "R03", state: "admit", pct: 24 },
                        ].map((lane, idx) => (
                          <HStack key={lane.id} gap={2} vAlign="center">
                            <Text size="base" color="secondary" className="w-9 font-mono !text-[12px]">
                              {lane.id}
                            </Text>
                            <article className="h-2 flex-1 overflow-hidden rounded-full bg-[color:var(--color-track)]">
                              <motion.span
                                className="block h-full rounded-full bg-[color:var(--color-accent)]"
                                initial={prefersReduced ? { width: `${lane.pct}%` } : { width: "12%" }}
                                whileInView={{ width: `${lane.pct}%` }}
                                viewport={{ once: true }}
                                transition={{
                                  duration: 0.85,
                                  delay: 0.15 + idx * 0.1,
                                  ease: [0.22, 1, 0.36, 1],
                                }}
                              />
                            </article>
                            <Text size="base" color="accent" className="w-14 text-right font-mono !text-[12px]">
                              {lane.state}
                            </Text>
                          </HStack>
                        ))}
                      </VStack>
                    </article>

                    <VStack gap={1.5}>
                      <Heading level={3} className="!text-xl !tracking-tight">
                        Serve real requests
                      </Heading>
                      <Text color="secondary">
                        SSE streaming and continuous decode batching over FastAPI.
                      </Text>
                    </VStack>
                  </VStack>

                  <VStack gap={3}>
                    <Divider />
                    <HStack justify="between" vAlign="center">
                      <Code color="secondary">turbo_llm/scheduler.py</Code>
                      <Text size="base" color="secondary" className="font-mono !text-[12px]">
                        SSE + /batch
                      </Text>
                    </HStack>
                  </VStack>
                </VStack>
              </CraftedCard>
            </ScrollReveal>
          </Grid>
        </VStack>
      </section>
    </section>
  );
}
