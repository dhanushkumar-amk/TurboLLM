"use client";

import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { Cpu, Database, Gauge, GitBranch } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Code } from "@astryxdesign/core/Code";
import { Divider } from "@astryxdesign/core/Divider";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { ProgressBar } from "@astryxdesign/core/ProgressBar";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Slider } from "@astryxdesign/core/Slider";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import { CraftedCard, ParallaxLayer, ScrollReveal } from "@/components/motion-primitives";

const PIPELINE_STEPS = [
  {
    id: "embed",
    index: "01",
    title: "Tokenizer & Embedding",
    module: "turbo_llm/model.py",
    shape: "(B, S) -> (B, S, 896)",
    detail:
      "Messages pass through Qwen's chat template and tokenizer into integer token IDs, then look up 896-wide embeddings tied to the output vocabulary.",
    note: "Vocab size: 151,936 tokens · Tied input/output projection weights",
  },
  {
    id: "norm",
    index: "02",
    title: "Pre-Attention RMSNorm",
    module: "turbo_llm/layers/rms_norm.py",
    shape: "(B, S, 896) -> FP32 norm -> FP16",
    detail:
      "Normalizes activations using root-mean-square scaling in FP32 intermediate precision before casting back to the active dtype to preserve numeric stability.",
    note: "Verified element-wise against Qwen2RMSNorm on CUDA",
  },
  {
    id: "gqa",
    index: "03",
    title: "RoPE & Grouped-Query Attention",
    module: "turbo_llm/layers/attention.py",
    shape: "Q: (B, 14, S, 64) · K/V: (B, 2, S, 64)",
    detail:
      "Applies rotary position embeddings to Q and K, broadcasts 2 KV heads across 14 query heads (7:1 ratio), and runs causal attention via eager or SDPA.",
    note: "7x smaller KV state than multi-head attention with 14 KV heads",
  },
  {
    id: "mlp",
    index: "04",
    title: "Residual & SwiGLU MLP",
    module: "turbo_llm/layers/mlp.py",
    shape: "896 -> 4,864 -> 896",
    detail:
      "Residual connection feeds post-attention RMSNorm into gated SiLU up-projection (4864 intermediate channels) and down-projection back to 896.",
    note: "Repeated identically across all 24 transformer decoder blocks",
  },
  {
    id: "kv",
    index: "05",
    title: "KV Cache & Paged Allocator",
    module: "turbo_llm/cache.py",
    shape: "(24, 2, B, 2, S_cached, 64)",
    detail:
      "Stores rotated K/V tensors across layers. Prefill writes S tokens at once; decode computes 1 token per request and appends directly into cache.",
    note: "12,288 bytes per cached token in FP16 (0.375 GiB at 32,768 tokens)",
  },
  {
    id: "sample",
    index: "06",
    title: "Logits, Sampling & Scheduler",
    module: "turbo_llm/scheduler.py",
    shape: "(B, 1, 896) -> (B, 151,936)",
    detail:
      "Final RMSNorm and tied LM head emit vocabulary logits. Greedy, temperature, top-k, top-p, and repetition-penalty sampling pick the next token.",
    note: "Continuous scheduler pads uneven caches to batch active decode steps",
  },
] as const;

const CONTEXT_STOPS = [512, 1024, 2048, 4096, 8192, 16384, 32768] as const;

export default function PipelineAndLab() {
  const [selectedStageId, setSelectedStageId] = useState<string>("gqa");
  const [labTab, setLabTab] = useState<string>("memory");
  const [contextIndex, setContextIndex] = useState<number>(3);
  const [requests, setRequests] = useState<number>(4);
  const prefersReduced = useReducedMotion();

  const activeStage =
    PIPELINE_STEPS.find((item) => item.id === selectedStageId) ?? PIPELINE_STEPS[2];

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
        className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] py-20 md:py-28"
      >
        <section className="mx-auto max-w-[1200px] px-6 md:px-8">
          <VStack gap={8}>
            <ScrollReveal>
              <article className="grid grid-cols-1 items-end gap-6 lg:grid-cols-12">
                <VStack gap={2} className="lg:col-span-7">
                  <Text type="label" color="accent" className="font-mono tracking-wider">
                    02 / FORWARD PASS ANATOMY
                  </Text>
                  <Heading
                    id="pipeline-title"
                    level={2}
                    className="!text-[clamp(2rem,4vw,3.1rem)] !leading-[1.08] !tracking-[-0.035em]"
                  >
                    Trace every shape in the forward pass.
                  </Heading>
                </VStack>
                <Text color="secondary" className="leading-relaxed lg:col-span-5">
                  Select any stage of Qwen2.5-0.5B execution to inspect exact tensor dimensions,
                  precision rules, and the implementing module in <Code>turbo_llm/</Code>.
                </Text>
              </article>
            </ScrollReveal>

            <article className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12 lg:gap-8">
              <ParallaxLayer offsetY={20} className="lg:col-span-5">
                <nav
                  aria-label="Forward pass pipeline stages"
                  className="flex flex-col overflow-hidden rounded-[var(--radius-container)] border border-[color:var(--color-border)] bg-[color:var(--color-background-card)] divide-y divide-[color:var(--color-border)]"
                >
                  {PIPELINE_STEPS.map((item) => {
                    const isSelected = item.id === activeStage.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setSelectedStageId(item.id)}
                        aria-current={isSelected ? "step" : undefined}
                        className={`relative flex items-center justify-between gap-4 px-5 py-4 text-left transition-colors ${
                          isSelected
                            ? "bg-[color:var(--color-background-muted)]"
                            : "hover:bg-[color:var(--color-background-surface)]"
                        }`}
                      >
                        <HStack gap={3} vAlign="center">
                          <Text
                            size="xsm"
                            color={isSelected ? "accent" : "secondary"}
                            className="font-mono"
                          >
                            {item.index}
                          </Text>
                          <Text
                            weight="medium"
                            color={isSelected ? "primary" : "secondary"}
                          >
                            {item.title}
                          </Text>
                        </HStack>

                        {isSelected && (
                          <motion.span
                            layoutId="pipeline-indicator"
                            transition={{ type: "spring", stiffness: 360, damping: 30 }}
                            className="h-5 w-[3px] rounded-full bg-[color:var(--color-accent)]"
                          />
                        )}
                      </button>
                    );
                  })}
                </nav>
              </ParallaxLayer>

              <ParallaxLayer offsetY={-18} className="lg:col-span-7">
                <CraftedCard padding={6} elevation="low">
                  <AnimatePresence mode="wait">
                    <motion.article
                      key={activeStage.id}
                      initial={prefersReduced ? false : { opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={prefersReduced ? undefined : { opacity: 0, y: -8 }}
                      transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
                    >
                      <VStack gap={5}>
                        <HStack justify="between" vAlign="center" className="flex-wrap gap-2">
                          <HStack gap={2} vAlign="center">
                            <GitBranch
                              size={16}
                              className="text-[color:var(--color-icon-accent)]"
                            />
                            <Text size="xsm" color="accent" className="font-mono">
                              STAGE {activeStage.index}
                            </Text>
                          </HStack>
                          <Code color="secondary">{activeStage.module}</Code>
                        </HStack>

                        <Heading level={3} className="!text-2xl !tracking-tight">
                          {activeStage.title}
                        </Heading>

                        <article className="rounded-[var(--radius-element)] border border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-body)] px-4 py-3">
                          <Text size="xsm" color="secondary" className="block font-mono">
                            Tensor transformation
                          </Text>
                          <Text size="lg" color="accent" className="font-mono">
                            {activeStage.shape}
                          </Text>
                        </article>

                        <Text color="secondary" className="leading-relaxed">
                          {activeStage.detail}
                        </Text>

                        <Divider />

                        <HStack justify="between" vAlign="center" className="flex-wrap gap-2">
                          <Text size="xsm" color="secondary" className="font-mono">
                            {activeStage.note}
                          </Text>
                        </HStack>
                      </VStack>
                    </motion.article>
                  </AnimatePresence>
                </CraftedCard>
              </ParallaxLayer>
            </article>
          </VStack>
        </section>
      </section>

      <section
        id="memory-lab"
        aria-labelledby="lab-title"
        className="border-b border-[color:var(--color-border)] py-20 md:py-28"
      >
        <section className="mx-auto max-w-[1200px] px-6 md:px-8">
          <VStack gap={8}>
            <ScrollReveal>
              <article className="grid grid-cols-1 items-end gap-6 lg:grid-cols-12">
                <VStack gap={2} className="lg:col-span-7">
                  <Text type="label" color="accent" className="font-mono tracking-wider">
                    03 / INTERACTIVE RESOURCE LAB
                  </Text>
                  <Heading
                    id="lab-title"
                    level={2}
                    className="!text-[clamp(2rem,4vw,3.1rem)] !leading-[1.08] !tracking-[-0.035em]"
                  >
                    Budget the KV cache before you serve.
                  </Heading>
                </VStack>
                <Text color="secondary" className="leading-relaxed lg:col-span-5">
                  Model-derived KV-cache estimator using TurboLLM&apos;s exact FP16 tensor layout (24
                  layers, 2 KV heads, 64 dims) against an 8 GB RTX 3050 VRAM envelope.
                </Text>
              </article>
            </ScrollReveal>

            <ScrollReveal y={26}>
              <CraftedCard padding={0} elevation="med">
                <header className="flex flex-wrap items-center justify-between gap-4 border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-6 py-4">
                  <HStack gap={2} vAlign="center">
                    <Badge label="MODEL ESTIMATE" variant="cyan" />
                    <Text size="sm" weight="medium" className="font-mono">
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
                    <VStack gap={6} className="md:col-span-6">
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

                      <Text size="xsm" color="secondary" className="leading-relaxed">
                        Try sliding context to 32K at 1 sequence: exact KV storage equals{" "}
                        <Code>0.375 GiB</Code> (<Code>402,653,184 bytes</Code>), matching{" "}
                        <Code>architecture.md</Code>.
                      </Text>
                    </VStack>

                    <article className="rounded-[var(--radius-container)] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-6 md:col-span-6">
                      <VStack gap={5}>
                        <HStack justify="between" vAlign="center">
                          <HStack gap={2} vAlign="center">
                            <Cpu size={16} className="text-[color:var(--color-icon-accent)]" />
                            <Text size="xsm" color="secondary" className="font-mono">
                              RTX 3050 · 8.0 GiB BUDGET
                            </Text>
                          </HStack>
                          <Badge
                            label={usedPercent > 85 ? "Tight VRAM" : "Healthy headroom"}
                            variant={usedPercent > 85 ? "warning" : "teal"}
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
                          <Text size="xsm" color="secondary">
                            Estimated KV-cache allocation across {requests} active{" "}
                            {requests === 1 ? "sequence" : "sequences"}
                          </Text>
                        </VStack>

                        <ProgressBar
                          label="Estimated VRAM utilization including schematic 1.0 GiB weights"
                          value={Math.round(usedPercent)}
                          max={100}
                          hasValueLabel
                          variant={usedPercent > 85 ? "warning" : "accent"}
                        />

                        <article className="grid grid-cols-2 gap-4 border-t border-[color:var(--color-border)] pt-4">
                          <VStack gap={0.5}>
                            <Text size="xsm" color="secondary">
                              Per sequence
                            </Text>
                            <Text weight="semibold" className="font-mono tabular-nums">
                              {(cacheMiB / requests).toFixed(1)} MiB
                            </Text>
                          </VStack>
                          <VStack gap={0.5}>
                            <Text size="xsm" color="secondary">
                              KV share of 8 GiB
                            </Text>
                            <Text weight="semibold" className="font-mono tabular-nums">
                              {kvPercent.toFixed(1)}%
                            </Text>
                          </VStack>
                        </article>
                      </VStack>
                    </article>
                  </article>
                ) : (
                  <article className="grid grid-cols-1 gap-8 p-6 md:grid-cols-12 md:p-8">
                    <VStack gap={5} className="md:col-span-5">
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
                      <Text color="secondary" className="leading-relaxed">
                        In <Code>turbo_llm/scheduler.py</Code>, non-streaming requests keep compact
                        per-request caches and pad/mask uneven sequence lengths into a single decode
                        step, admitting new arrivals at token boundaries.
                      </Text>
                      <HStack gap={4} className="border-t border-[color:var(--color-border)] pt-4">
                        <VStack gap={0.5}>
                          <Text size="xsm" color="secondary">
                            Visible lanes
                          </Text>
                          <Text weight="semibold" className="font-mono">
                            {Math.min(requests, 8)} / {requests}
                          </Text>
                        </VStack>
                        <VStack gap={0.5}>
                          <Text size="xsm" color="secondary">
                            Batch mode
                          </Text>
                          <Text weight="semibold" color="accent" className="font-mono">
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
                            className="flex items-center gap-3 rounded-[var(--radius-element)] border border-[color:var(--color-border)] bg-[color:var(--color-background-body)] px-4 py-2.5"
                          >
                            <Text size="xsm" color="secondary" className="w-9 font-mono">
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
                              variant={phase === "decode" ? "teal" : phase === "prefill" ? "cyan" : "neutral"}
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
      </section>
    </>
  );
}
