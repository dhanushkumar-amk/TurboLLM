"use client";

import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Check, Cpu, Layers3, Pause, Play, Sparkles } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { Code } from "@astryxdesign/core/Code";
import { HStack } from "@astryxdesign/core/HStack";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";

const PHASES = [
  { id: 0, label: "1  TOKENIZE & EMBED" },
  { id: 1, label: "2  24× DECODER" },
  { id: 2, label: "3  KV & DECODE" },
] as const;

const INPUT_NODES = [
  { label: "Prompt -> IDs", done: true },
  { label: "Embed (B, S, 896)", done: false },
  { label: "Chat template", done: true },
  { label: "Mask: causal", done: false },
] as const;

const DECODER_WORKERS = [
  {
    id: "norm",
    title: "RMSNorm + RoPE",
    file: "rms_norm.py · rope.py",
    tags: ["FP32 norm", "64-dim rotary"],
    pct: 100,
    done: true,
  },
  {
    id: "gqa",
    title: "Grouped-Query Attention",
    file: "attention.py",
    tags: ["14 Q heads", "2 KV heads", "SDPA"],
    pct: 72,
    done: false,
  },
  {
    id: "mlp",
    title: "SwiGLU MLP + Residual",
    file: "mlp.py · decoder.py",
    tags: ["896 → 4,864 → 896", "SiLU gate"],
    pct: 44,
    done: false,
  },
] as const;

const OUTPUT_BARS = [28, 42, 35, 58, 49, 76, 62, 88, 70, 94] as const;

const TELEMETRY_NOTES = [
  {
    title: "Tokenizer & Embedding",
    detail: "Maps tokens to (B, S, 896)",
    file: "turbo_llm/model.py",
  },
  {
    title: "24× Transformer Decoder",
    detail: "RMSNorm · RoPE · GQA 14:2 · SwiGLU",
    file: "turbo_llm/layers/decoder.py",
  },
  {
    title: "KV Cache & Decode",
    detail: "(24, 2, B, S, 64) · 12 KB/token",
    file: "turbo_llm/cache.py",
  },
] as const;

export default function ForwardPipelineDiagram() {
  const [phase, setPhase] = useState(1);
  const [playing, setPlaying] = useState(true);
  const prefersReduced = useReducedMotion();

  useEffect(() => {
    if (!playing || prefersReduced) return;
    const timer = window.setInterval(() => {
      setPhase((current) => (current + 1) % PHASES.length);
    }, 2800);
    return () => window.clearInterval(timer);
  }, [playing, prefersReduced]);

  const activeNote = TELEMETRY_NOTES[phase];
  const progressPct = phase === 0 ? 34 : phase === 1 ? 68 : 100;

  return (
    <Card
      padding={0}
      elevation="low"
      className="overflow-hidden rounded-[16px] border border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-card)] shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_28px_70px_-30px_rgba(0,0,0,0.85)]"
    >
      <article className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-5 py-4 md:px-7">
        <HStack justify="between" vAlign="center" className="flex-wrap gap-3 pb-3.5">
          <HStack gap={2} vAlign="center" className="flex-wrap">
            {PHASES.map((item) => {
              const isDone = item.id < phase;
              const isActive = item.id === phase;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setPhase(item.id);
                    setPlaying(false);
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 font-mono text-[12px] font-medium transition-colors ${
                    isDone
                      ? "border-[#22C55E]/35 bg-[#22C55E]/12 text-[#4ADE80]"
                      : isActive
                        ? "border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-muted)] text-[color:var(--color-text-primary)]"
                        : "border-[color:var(--color-border)] bg-[color:var(--color-background-card)] text-[color:var(--color-text-secondary)] hover:border-[color:var(--color-border-emphasized)]"
                  }`}
                >
                  {isDone && <Check size={13} strokeWidth={2.5} />}
                  {item.label}
                </button>
              );
            })}
          </HStack>

          <HStack gap={3} vAlign="center">
            <VStack gap={0} hAlign="end" className="hidden sm:flex">
              <Text size="base" weight="semibold" className="font-mono !text-[12px]">
                MODEL BASELINE
              </Text>
              <Text size="base" color="secondary" className="!text-[12px]">
                Qwen2.5-0.5B · FP16 CUDA
              </Text>
            </VStack>
            <span
              aria-hidden="true"
              className="grid h-9 w-9 place-items-center rounded-[9px] border border-[color:var(--color-border)] bg-[color:var(--color-background-card)] text-[color:var(--color-text-primary)]"
            >
              <Cpu size={16} />
            </span>
          </HStack>
        </HStack>

        <article className="flex items-center gap-3 pt-1">
          <Text size="base" color="secondary" className="shrink-0 font-mono !text-[12px]">
            FORWARD PASS
          </Text>
          <article className="h-1.5 flex-1 overflow-hidden rounded-full bg-[color:var(--color-track)]">
            <motion.span
              className="block h-full rounded-full bg-[color:var(--color-accent)]"
              animate={{ width: `${progressPct}%` }}
              transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
            />
          </article>
          <Text size="base" weight="semibold" className="font-mono !text-[12px]">
            {progressPct}%
          </Text>
        </article>
      </article>

      <article className="p-5 md:p-7">
        <article className="grid grid-cols-1 items-center gap-4 lg:grid-cols-[216px_36px_1fr_36px_138px_32px_224px] lg:gap-0">
          <article className="rounded-[12px] border border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] p-4">
            <VStack gap={3}>
              <Text size="base" color="secondary" className="font-mono !text-[11px] tracking-wide">
                INPUT QUEUE
              </Text>
              <VStack gap={2}>
                {INPUT_NODES.map((node) => (
                  <article
                    key={node.label}
                    className={`flex items-center justify-between gap-2 rounded-[8px] border px-3 py-2.5 font-mono text-[12px] ${
                      node.done
                        ? "border-[#22C55E]/30 bg-[#22C55E]/10 text-[#4ADE80]"
                        : "border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-card)] text-[color:var(--color-text-primary)]"
                    }`}
                  >
                    <span className="truncate">{node.label}</span>
                    {node.done ? (
                      <Check size={13} className="shrink-0 text-[#4ADE80]" />
                    ) : (
                      <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[color:var(--color-accent)]" />
                    )}
                  </article>
                ))}
              </VStack>
            </VStack>
          </article>

          <svg
            viewBox="0 0 36 260"
            className="hidden h-[260px] w-9 lg:block"
            fill="none"
            aria-hidden="true"
          >
            <path
              d="M0 105 C18 105, 18 46, 36 46"
              stroke={phase >= 0 ? "#78706C" : "#3E3634"}
              strokeWidth="1.6"
              strokeOpacity="0.75"
            />
            <motion.path
              d="M0 130 L36 130"
              stroke={phase >= 1 ? "#A39B97" : "#3E3634"}
              strokeWidth="1.8"
              strokeDasharray="4 4"
              animate={
                !prefersReduced && phase >= 1 ? { strokeDashoffset: [16, 0] } : undefined
              }
              transition={{ duration: 1.1, repeat: Infinity, ease: "linear" }}
            />
            <path
              d="M0 155 C18 155, 18 214, 36 214"
              stroke={phase >= 1 ? "#78706C" : "#3E3634"}
              strokeWidth="1.6"
              strokeOpacity="0.75"
            />
          </svg>

          <article className="rounded-[12px] border border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] p-4">
            <VStack gap={3}>
              <HStack justify="between" vAlign="center">
                <Text size="base" color="secondary" className="font-mono !text-[11px] tracking-wide">
                  24× DECODER BLOCKS
                </Text>
                <Text size="base" color="primary" weight="semibold" className="font-mono !text-[12px]">
                  {phase === 0 ? "34%" : phase === 1 ? "72%" : "100%"}
                </Text>
              </HStack>

              <VStack gap={2}>
                {DECODER_WORKERS.map((worker, idx) => {
                  const isActiveRow = phase === 1 && idx === 1;
                  const rowDone = worker.done || phase === 2;
                  const fillWidth = rowDone ? 100 : phase === 0 ? 18 : worker.pct;
                  return (
                    <article
                      key={worker.id}
                      className={`rounded-[10px] border bg-[color:var(--color-background-card)] px-4 py-3.5 transition-all ${
                        isActiveRow
                          ? "border-[color:var(--color-border-emphasized)]"
                          : "border-[color:var(--color-border)]"
                      }`}
                    >
                      <VStack gap={2}>
                        <HStack justify="between" vAlign="center" className="gap-2">
                          <HStack gap={2} vAlign="center">
                            <span
                              className={`grid h-5 w-5 shrink-0 place-items-center rounded-full border ${
                                rowDone
                                  ? "border-[#22C55E] bg-[#22C55E]/15 text-[#4ADE80]"
                                  : isActiveRow
                                    ? "border-[color:var(--color-border-accent)] bg-[color:var(--color-accent-muted)] text-[color:var(--color-accent)]"
                                    : "border-[color:var(--color-border-emphasized)] text-[color:var(--color-text-secondary)]"
                              }`}
                            >
                              {rowDone ? (
                                <Check size={11} strokeWidth={2.5} />
                              ) : (
                                <span className="h-1.5 w-1.5 rounded-full bg-current" />
                              )}
                            </span>
                            <Text size="base" weight="semibold" className="!text-[14px]">
                              {worker.title}
                            </Text>
                          </HStack>
                          <Text
                            size="base"
                            color="secondary"
                            className="hidden font-mono !text-[12px] sm:inline"
                          >
                            {worker.file}
                          </Text>
                        </HStack>

                        <HStack gap={1.5} className="flex-wrap">
                          {worker.tags.map((tag) => (
                            <span
                              key={tag}
                              className={`rounded-[5px] border px-2 py-0.5 font-mono text-[11px] ${
                                isActiveRow
                                  ? "border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-muted)] text-[color:var(--color-text-primary)]"
                                  : "border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] text-[color:var(--color-text-secondary)]"
                              }`}
                            >
                              {tag}
                            </span>
                          ))}
                        </HStack>

                        <article className="h-1.5 w-full overflow-hidden rounded-full bg-[color:var(--color-track)]">
                          <motion.span
                            className={`block h-full rounded-full ${
                              rowDone ? "bg-[#22C55E]" : "bg-[color:var(--color-text-secondary)]"
                            }`}
                            animate={{ width: `${fillWidth}%` }}
                            transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                          />
                        </article>
                      </VStack>
                    </article>
                  );
                })}
              </VStack>
            </VStack>
          </article>

          <svg
            viewBox="0 0 36 260"
            className="hidden h-[260px] w-9 lg:block"
            fill="none"
            aria-hidden="true"
          >
            <path
              d="M0 46 C18 46, 18 124, 36 130"
              stroke={phase >= 1 ? "#78706C" : "#3E3634"}
              strokeWidth="1.6"
              strokeOpacity="0.75"
            />
            <motion.path
              d="M0 130 L36 130"
              stroke={phase >= 1 ? "#A39B97" : "#3E3634"}
              strokeWidth="1.8"
              strokeDasharray="4 4"
              animate={
                !prefersReduced && phase >= 1 ? { strokeDashoffset: [16, 0] } : undefined
              }
              transition={{ duration: 1.1, repeat: Infinity, ease: "linear" }}
            />
            <path
              d="M0 214 C18 214, 18 136, 36 130"
              stroke={phase >= 2 ? "#78706C" : "#3E3634"}
              strokeWidth="1.6"
              strokeOpacity="0.75"
            />
          </svg>

          <article className="flex flex-col items-center justify-center gap-3.5 py-2">
            <Code color="secondary">12 KB / tok</Code>
            <motion.article
              animate={
                phase === 2 && !prefersReduced
                  ? { scale: [1, 1.06, 1] }
                  : { scale: 1 }
              }
              transition={{ duration: 0.6 }}
              className={`grid h-14 w-14 rotate-45 place-items-center rounded-[12px] border bg-[#161414] text-white transition-all ${
                phase === 2
                  ? "border-[color:var(--color-border-accent)] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]"
                  : "border-[#3E3634] shadow-md"
              }`}
            >
              <Layers3
                size={20}
                className={`-rotate-45 ${
                  phase === 2
                    ? "text-[color:var(--color-accent)]"
                    : "text-[color:var(--color-text-secondary)]"
                }`}
              />
            </motion.article>
            <VStack gap={0} hAlign="center" className="text-center">
              <Text size="base" weight="semibold" className="!text-[13px]">
                KV cache gate
              </Text>
              <Text size="base" color="secondary" className="font-mono !text-[12px]">
                (24, 2, S, 64)
              </Text>
            </VStack>
          </article>

          <svg
            viewBox="0 0 32 60"
            className="hidden h-14 w-8 lg:block"
            fill="none"
            aria-hidden="true"
          >
            <path
              d="M0 30 L27 30 M22 25 L28 30 L22 35"
              stroke={phase === 2 ? "#A39B97" : "#706865"}
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>

          <article
            className={`rounded-[12px] border p-5 transition-all ${
              phase === 2
                ? "border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-muted)]"
                : "border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-surface)]"
            }`}
          >
            <VStack gap={3}>
              <HStack justify="between" vAlign="center">
                <Text size="base" weight="semibold" className="!text-[15px]">
                  Streamed Output
                </Text>
                <span
                  aria-hidden="true"
                  className={`h-2 w-2 rounded-full ${
                    phase === 2 ? "bg-[#F03603]" : "bg-[#A3A3A3]"
                  }`}
                />
              </HStack>

              <Text size="base" color="secondary" weight="medium" className="font-mono !text-[12px]">
                151,936 logits · 27.9 tok/s
              </Text>

              <article className="flex h-20 items-end gap-1.5 pt-2">
                {OUTPUT_BARS.map((height, idx) => {
                  const activeCount = phase === 0 ? 3 : phase === 1 ? 6 : 10;
                  const lit = idx < activeCount;
                  const isHead = idx === activeCount - 1;
                  return (
                    <motion.span
                      key={idx}
                      className={`flex-1 rounded-t-[3px] ${
                        isHead
                          ? "bg-[color:var(--color-accent)]"
                          : lit
                            ? "bg-[color:var(--color-text-secondary)]"
                            : "bg-[color:var(--color-track)]"
                      }`}
                      animate={{
                        height: `${height}%`,
                        opacity: lit ? 1 : 0.45,
                      }}
                      transition={{ duration: 0.35, delay: idx * 0.03 }}
                    />
                  );
                })}
              </article>

              <Text size="base" color="secondary" className="font-mono !text-[12px]">
                {phase === 2 ? "TTFT 38.9 ms · greedy 100%" : "Streaming decode step"}
              </Text>
            </VStack>
          </article>
        </article>
      </article>

      <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-5 py-3.5 md:px-7">
        <HStack gap={2} vAlign="center" className="flex-wrap">
          <Sparkles size={14} className="text-[color:var(--color-text-secondary)]" />
          <Text size="base" weight="semibold" color="primary" className="font-mono !text-[13px]">
            {activeNote.title}
          </Text>
          <Text size="base" color="secondary" className="!text-[13px]">
            · {activeNote.detail}
          </Text>
        </HStack>

        <HStack gap={2} vAlign="center">
          <Code color="secondary">{activeNote.file}</Code>
          <Button
            label={playing ? "Pause" : "Play"}
            variant="secondary"
            size="sm"
            icon={playing ? <Pause size={13} /> : <Play size={13} />}
            onClick={() => setPlaying((v) => !v)}
          />
        </HStack>
      </footer>
    </Card>
  );
}
