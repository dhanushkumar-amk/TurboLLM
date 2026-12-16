"use client";

import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { Code } from "@astryxdesign/core/Code";
import { HStack } from "@astryxdesign/core/HStack";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";

type PromptScenario = {
  id: string;
  label: string;
  prompt: string;
  tokens: readonly string[][];
};

const SCENARIOS: readonly PromptScenario[] = [
  {
    id: "kv",
    label: "KV cache",
    prompt: "What does a KV cache do?",
    tokens: [
      ["Tokenizing", "prompt", "into", "Qwen", "IDs…"],
      ["A", "KV", "cache", "stores", "attention"],
      ["A", "KV", "cache", "stores", "attention", "keys", "and", "values", "across", "24", "layers"],
      [
        "A",
        "KV",
        "cache",
        "stores",
        "attention",
        "keys",
        "and",
        "values",
        "so",
        "each",
        "decode",
        "step",
        "runs",
        "only",
        "one",
        "new",
        "token.",
      ],
    ],
  },
  {
    id: "rope",
    label: "RoPE",
    prompt: "How does RoPE encode position?",
    tokens: [
      ["Computing", "rotary", "pairs", "for", "64-dim", "heads…"],
      ["RoPE", "rotates", "query", "and", "key", "pairs"],
      ["RoPE", "rotates", "query", "and", "key", "pairs", "by", "token", "index"],
      [
        "RoPE",
        "rotates",
        "query",
        "and",
        "key",
        "pairs",
        "across",
        "64-dim",
        "heads",
        "so",
        "distance",
        "shapes",
        "attention.",
      ],
    ],
  },
  {
    id: "batch",
    label: "Batching",
    prompt: "Why pad active K/V caches?",
    tokens: [
      ["Aligning", "active", "sequence", "lengths…"],
      ["Active", "requests", "keep", "separate", "caches"],
      ["Active", "requests", "pad", "caches", "at", "decode"],
      [
        "Active",
        "requests",
        "pad",
        "uneven",
        "caches",
        "into",
        "one",
        "batch",
        "so",
        "new",
        "prompts",
        "join",
        "at",
        "token",
        "ticks.",
      ],
    ],
  },
];

const STAGES = [
  { name: "Input", shape: "(1, S)", metric: "0.4 ms" },
  { name: "Prefill", shape: "(1, S, 896)", metric: "38.9 ms" },
  { name: "KV cache", shape: "(24, 2, S, 64)", metric: "12 KB/tok" },
  { name: "Decode", shape: "(1, 151,936)", metric: "27.9 tok/s" },
] as const;

export default function InferenceTrace() {
  const [scenarioId, setScenarioId] = useState("kv");
  const [step, setStep] = useState(3);
  const [playing, setPlaying] = useState(true);
  const prefersReduced = useReducedMotion();

  const scenario = SCENARIOS.find((s) => s.id === scenarioId) ?? SCENARIOS[0];
  const activeStage = STAGES[step];
  const visibleTokens = scenario.tokens[step];
  const progressPercent = ((step + 1) / STAGES.length) * 100;

  useEffect(() => {
    if (!playing || prefersReduced) return;
    const timer = window.setInterval(() => {
      setStep((current) => (current + 1) % STAGES.length);
    }, 2600);
    return () => window.clearInterval(timer);
  }, [playing, prefersReduced]);

  return (
    <Card
      padding={0}
      elevation="low"
      className="mx-auto w-full overflow-hidden rounded-[14px] border border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-card)] shadow-[0_0_85px_-26px_rgba(240,54,3,0.32)]"
    >
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-5 py-3">
        <HStack gap={2} vAlign="center">
          <motion.span
            aria-hidden="true"
            animate={
              playing && !prefersReduced
                ? { scale: [1, 1.35, 1], opacity: [0.85, 1, 0.85] }
                : undefined
            }
            transition={{ duration: 1.8, repeat: Infinity, ease: "easeInOut" }}
            className="turbo-dot-glow h-2 w-2 rounded-full bg-[color:var(--color-accent)]"
          />
          <Text size="sm" weight="medium" className="font-mono">
            Execution trace
          </Text>
        </HStack>

        <HStack gap={1.5} vAlign="center" className="flex-wrap">
          <SegmentedControl
            value={scenarioId}
            onChange={(value) => {
              setScenarioId(value);
              setStep(0);
              setPlaying(true);
            }}
            label="Select prompt scenario"
            size="sm"
          >
            {SCENARIOS.map((item) => (
              <SegmentedControlItem key={item.id} value={item.id} label={item.label} />
            ))}
          </SegmentedControl>

          <Button
            label={playing ? "Pause trace" : "Play trace"}
            variant="ghost"
            size="sm"
            isIconOnly
            icon={playing ? <Pause size={14} /> : <Play size={14} />}
            onClick={() => setPlaying((v) => !v)}
          />
          <Button
            label="Replay trace"
            variant="ghost"
            size="sm"
            isIconOnly
            icon={<RotateCcw size={14} />}
            onClick={() => {
              setStep(0);
              setPlaying(true);
            }}
          />
        </HStack>
      </header>

      <nav
        aria-label="Inference pipeline stages"
        className="relative grid grid-cols-2 border-b border-[color:var(--color-border)] bg-[color:var(--color-background-card)] sm:grid-cols-4"
      >
        {STAGES.map((stage, index) => {
          const isSelected = step === index;
          return (
            <button
              key={stage.name}
              type="button"
              onClick={() => {
                setStep(index);
                setPlaying(false);
              }}
              aria-current={isSelected ? "step" : undefined}
              className={`relative flex flex-col gap-1 border-b border-r border-[color:var(--color-border)] px-5 py-3.5 text-left transition-colors last:border-r-0 sm:border-b-0 ${
                isSelected
                  ? "bg-[color:var(--color-accent-muted)]"
                  : "bg-[color:var(--color-background-card)] hover:bg-[color:var(--color-background-muted)]"
              }`}
            >
              <HStack justify="between" vAlign="center" className="w-full">
                <Text
                  size="sm"
                  color={isSelected ? "accent" : "secondary"}
                  className="font-mono"
                >
                  0{index + 1}
                </Text>
                <Text size="sm" color="secondary" className="font-mono">
                  {stage.metric}
                </Text>
              </HStack>
              <Text
                size="base"
                weight="semibold"
                color={isSelected ? "accent" : "primary"}
              >
                {stage.name}
              </Text>
            </button>
          );
        })}

        <article
          aria-hidden="true"
          className="absolute inset-x-0 bottom-0 h-[2px] bg-[color:var(--color-border)]"
        >
          <motion.span
            className="block h-full bg-[color:var(--color-accent)] shadow-[0_0_12px_rgba(240,54,3,0.8)]"
            animate={{ width: `${progressPercent}%` }}
            transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
          />
        </article>
      </nav>

      <article className="grid grid-cols-1 divide-y divide-[color:var(--color-border)] bg-[color:var(--color-background-card)] md:grid-cols-12 md:divide-x md:divide-y-0">
        <article className="p-6 md:col-span-5">
          <VStack gap={2}>
            <Text size="sm" color="secondary" className="font-mono">
              Prompt
            </Text>
            <Text size="lg" weight="medium" className="leading-snug tracking-tight">
              {scenario.prompt}
            </Text>
            <article className="pt-1">
              <Code color="secondary">{activeStage.shape}</Code>
            </article>
          </VStack>
        </article>

        <article className="p-6 md:col-span-7">
          <VStack gap={2}>
            <HStack justify="between" vAlign="center">
              <Text size="sm" color="secondary" className="font-mono">
                Output
              </Text>
              <Text size="sm" color="accent" className="font-mono">
                {activeStage.name} · {activeStage.metric}
              </Text>
            </HStack>

            <p className="flex min-h-[60px] flex-wrap content-start items-center gap-x-1.5 gap-y-1.5 text-base leading-relaxed">
              {visibleTokens.map((word, idx) => {
                const isLast = idx === visibleTokens.length - 1 && step > 0;
                return (
                  <motion.span
                    key={`${scenario.id}-${step}-${idx}`}
                    initial={prefersReduced ? false : { opacity: 0, y: 4, filter: "blur(3px)" }}
                    animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                    transition={{ duration: 0.22, delay: idx * 0.02 }}
                    className={`rounded-[5px] px-1 py-0.5 transition-colors ${
                      step === 0
                        ? "text-[color:var(--color-text-disabled)]"
                        : isLast
                          ? "bg-[color:var(--color-accent-muted)] text-[color:var(--color-text-primary)] shadow-[0_0_12px_-2px_rgba(240,54,3,0.45)]"
                          : "text-[color:var(--color-text-primary)]"
                    }`}
                  >
                    {word}
                  </motion.span>
                );
              })}
              <span
                aria-hidden="true"
                className={`turbo-caret ${playing ? "" : "turbo-caret-paused"}`}
              />
            </p>
          </VStack>
        </article>
      </article>

      <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-5 py-2.5">
        <Text size="sm" color="secondary" className="font-mono !text-[12px]">
          24 decoder layers
        </Text>
        <article
          aria-label="24-layer execution activity"
          className="flex flex-1 items-center justify-end gap-1 max-w-[340px]"
        >
          {Array.from({ length: 24 }, (_, layerIdx) => {
            const threshold = step === 0 ? 0 : step === 1 ? 24 : step === 2 ? 24 : 24;
            const active = layerIdx < threshold;
            return (
              <motion.span
                key={layerIdx}
                className={`h-3 flex-1 rounded-[2px] ${
                  active
                    ? "bg-[#F03603]"
                    : "bg-[color:var(--color-track)]"
                }`}
                animate={
                  active && playing && !prefersReduced
                    ? {
                        opacity: [0.35, 1, 0.35],
                        scaleY: [0.7, 1, 0.7],
                      }
                    : { opacity: active ? 0.9 : 0.35, scaleY: 0.75 }
                }
                transition={{
                  duration: 1.2,
                  repeat: active && playing && !prefersReduced ? Infinity : 0,
                  delay: layerIdx * 0.04,
                  ease: "easeInOut",
                }}
              />
            );
          })}
        </article>
      </footer>
    </Card>
  );
}
