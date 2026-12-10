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
  GsapParallaxBand,
  ParallaxLayer,
  ScrollReveal,
} from "@/components/motion-primitives";

const MODULES = [
  "rms_norm.py",
  "rope.py",
  "attention.py",
  "mlp.py",
  "decoder.py",
  "model.py",
  "cache.py",
  "sampling.py",
  "scheduler.py",
  "server.py",
] as const;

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
          <ParallaxLayer offsetY={16}>
            <ScrollReveal>
              <article className="grid grid-cols-1 items-end gap-6 lg:grid-cols-12">
                <VStack gap={2} className="lg:col-span-7">
                  <Text type="label" color="accent" className="font-mono tracking-wider">
                    01 / RUNTIME ARCHITECTURE
                  </Text>
                  <Heading
                    id="runtime-title"
                    level={2}
                    className="!text-[clamp(2rem,4vw,3.1rem)] !leading-[1.08] !tracking-[-0.035em]"
                  >
                    The engine is the explanation.
                  </Heading>
                </VStack>
                <Text color="secondary" className="leading-relaxed lg:col-span-5">
                  Every layer, cache tensor, and scheduling step lives in readable PyTorch modules
                  without hidden C++ wrappers. Inspect the math, verify parity, then measure.
                </Text>
              </article>
            </ScrollReveal>
          </ParallaxLayer>

          <Grid columns={{ minWidth: 290, max: 3 }} gap={5}>
            <ScrollReveal delay={0} y={28}>
              <CraftedCard enableTilt padding={6}>
                <VStack gap={5} className="h-full justify-between">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center">
                      <HStack gap={2} vAlign="center">
                        <Timer size={18} className="text-[color:var(--color-icon-accent)]" />
                        <Text size="xsm" color="secondary" className="font-mono">
                          01
                        </Text>
                      </HStack>
                      <Badge label="Parity checked" variant="teal" />
                    </HStack>

                    <article className="rounded-[var(--radius-element)] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-4">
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
                            transition={{ delay: 0.12 + i * 0.08, duration: 0.4 }}
                            className="flex items-center justify-between border-b border-[color:var(--color-border)] pb-1.5 last:border-b-0 last:pb-0"
                          >
                            <Text size="xsm" color="secondary" className="font-mono">
                              {row.label}
                            </Text>
                            <HStack gap={1} vAlign="center">
                              <Check size={12} className="text-[color:var(--color-icon-accent)]" />
                              <Text size="xsm" color="accent" className="font-mono">
                                {row.status}
                              </Text>
                            </HStack>
                          </motion.article>
                        ))}
                      </VStack>
                    </article>

                    <VStack gap={2}>
                      <Heading level={3} className="!text-xl !tracking-tight">
                        Execute the model
                      </Heading>
                      <Text color="secondary" className="leading-relaxed">
                        Verify pinned Qwen2.5-0.5B logits against Hugging Face in FP32 and switch
                        cleanly between eager reference attention and PyTorch SDPA.
                      </Text>
                    </VStack>
                  </VStack>

                  <VStack gap={3}>
                    <Divider />
                    <HStack justify="between" vAlign="center">
                      <Code color="secondary">scripts/verify_model.py</Code>
                      <Text size="xsm" color="secondary" className="font-mono">
                        FP32 / FP16
                      </Text>
                    </HStack>
                  </VStack>
                </VStack>
              </CraftedCard>
            </ScrollReveal>

            <ScrollReveal delay={0.1} y={28}>
              <CraftedCard enableTilt padding={6}>
                <VStack gap={5} className="h-full justify-between">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center">
                      <HStack gap={2} vAlign="center">
                        <Layers3 size={18} className="text-[color:var(--color-icon-accent)]" />
                        <Text size="xsm" color="secondary" className="font-mono">
                          02
                        </Text>
                      </HStack>
                      <Badge label="Contiguous + Paged" variant="cyan" />
                    </HStack>

                    <article className="rounded-[var(--radius-element)] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-4">
                      <VStack gap={2}>
                        <HStack justify="between" vAlign="center">
                          <Text size="xsm" color="secondary" className="font-mono">
                            KV block pool (24 layers)
                          </Text>
                          <Text size="xsm" color="accent" className="font-mono">
                            12 KB/tok
                          </Text>
                        </HStack>
                        <article className="grid grid-cols-8 gap-1.5 pt-1">
                          {Array.from({ length: 16 }, (_, idx) => {
                            const kind = idx < 4 ? "weights" : idx < 11 ? "kv" : "free";
                            return (
                              <motion.span
                                key={idx}
                                initial={prefersReduced ? false : { opacity: 0.3, scale: 0.88 }}
                                whileInView={{ opacity: 1, scale: 1 }}
                                viewport={{ once: true }}
                                transition={{ delay: 0.03 * idx, duration: 0.35 }}
                                className={`h-4 rounded-[3px] border ${
                                  kind === "weights"
                                    ? "border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-muted)]"
                                    : kind === "kv"
                                      ? "border-[color:var(--color-border-teal)] bg-[color:var(--color-accent-muted)]"
                                      : "border-[color:var(--color-border)] bg-transparent"
                                }`}
                              />
                            );
                          })}
                        </article>
                        <Text size="xsm" color="secondary" className="font-mono pt-1">
                          (layers, 2, blocks, 2, block_sz, 64)
                        </Text>
                      </VStack>
                    </article>

                    <VStack gap={2}>
                      <Heading level={3} className="!text-xl !tracking-tight">
                        Own the memory
                      </Heading>
                      <Text color="secondary" className="leading-relaxed">
                        Prefill once, append rotated keys and values per decode step, and inspect
                        how block tables map request tokens onto fixed VRAM pages.
                      </Text>
                    </VStack>
                  </VStack>

                  <VStack gap={3}>
                    <Divider />
                    <HStack justify="between" vAlign="center">
                      <Code color="secondary">turbo_llm/cache.py</Code>
                      <Text size="xsm" color="secondary" className="font-mono">
                        0.375 GiB @ 32K
                      </Text>
                    </HStack>
                  </VStack>
                </VStack>
              </CraftedCard>
            </ScrollReveal>

            <ScrollReveal delay={0.2} y={28}>
              <CraftedCard enableTilt padding={6}>
                <VStack gap={5} className="h-full justify-between">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center">
                      <HStack gap={2} vAlign="center">
                        <Radio size={18} className="text-[color:var(--color-icon-accent)]" />
                        <Text size="xsm" color="secondary" className="font-mono">
                          03
                        </Text>
                      </HStack>
                      <Badge label="Continuous batch" variant="neutral" />
                    </HStack>

                    <article className="rounded-[var(--radius-element)] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-4">
                      <VStack gap={2}>
                        {[
                          { id: "R01", state: "decode", pct: 78 },
                          { id: "R02", state: "decode", pct: 52 },
                          { id: "R03", state: "admit", pct: 24 },
                        ].map((lane, idx) => (
                          <HStack key={lane.id} gap={2} vAlign="center">
                            <Text size="xsm" color="secondary" className="w-8 font-mono">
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
                                  delay: 0.15 + idx * 0.12,
                                  ease: [0.22, 1, 0.36, 1],
                                }}
                              />
                            </article>
                            <Text size="xsm" color="accent" className="w-12 text-right font-mono">
                              {lane.state}
                            </Text>
                          </HStack>
                        ))}
                      </VStack>
                    </article>

                    <VStack gap={2}>
                      <Heading level={3} className="!text-xl !tracking-tight">
                        Serve real requests
                      </Heading>
                      <Text color="secondary" className="leading-relaxed">
                        Stream SSE chunks on OpenAI-compatible routes, pad uneven KV caches into
                        shared decode batches, and admit new requests between token ticks.
                      </Text>
                    </VStack>
                  </VStack>

                  <VStack gap={3}>
                    <Divider />
                    <HStack justify="between" vAlign="center">
                      <Code color="secondary">turbo_llm/scheduler.py</Code>
                      <Text size="xsm" color="secondary" className="font-mono">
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

      <GsapParallaxBand shiftX={48} className="mt-14 border-y border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] py-3.5">
        <HStack gap={4} vAlign="center" className="whitespace-nowrap px-6">
          {MODULES.map((mod) => (
            <HStack key={mod} gap={4} vAlign="center">
              <Code color="secondary" className="text-xs">
                turbo_llm/{mod}
              </Code>
              <Text size="xsm" color="secondary" aria-hidden="true">
                ·
              </Text>
            </HStack>
          ))}
        </HStack>
      </GsapParallaxBand>
    </section>
  );
}
