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
  messages: readonly [string, string, string, string];
};

const SCENARIOS: readonly PromptScenario[] = [
  {
    id: "kv",
    label: "KV cache",
    prompt: "What does a KV cache do?",
    messages: [
      "The tokenizer converts the prompt into token IDs.",
      "The model computes attention keys and values for the prompt.",
      "Each layer saves its keys and values for reuse.",
      "A KV cache lets the model reuse earlier keys and values instead of recomputing them for every new token.",
    ],
  },
  {
    id: "rope",
    label: "RoPE",
    prompt: "How does RoPE encode position?",
    messages: [
      "The model assigns each prompt token a position.",
      "RoPE rotates query and key pairs according to their positions.",
      "The cache stores the rotated keys alongside the values.",
      "RoPE uses rotations so attention scores reflect the relative distance between tokens.",
    ],
  },
  {
    id: "batch",
    label: "Batching",
    prompt: "Why pad active K/V caches?",
    messages: [
      "The tokenizer prepares prompts of different lengths.",
      "Each prompt produces its own set of keys and values.",
      "Padding aligns the caches. A mask hides the padding.",
      "Padding lets requests with different lengths share a single batched decode step.",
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
  const isDecode = step === STAGES.length - 1;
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
      className="mx-auto w-full overflow-hidden rounded-[14px] border border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-card)] shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_32px_90px_-32px_rgba(0,0,0,0.9)]"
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
                  ? "bg-[color:var(--color-background-muted)]"
                  : "bg-[color:var(--color-background-card)] hover:bg-[color:var(--color-background-surface)]"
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
            className="block h-full bg-[color:var(--color-accent)]"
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
                {isDecode ? "Output" : "Status"}
              </Text>
              <Text size="sm" color="secondary" className="font-mono">
                {activeStage.name} · {activeStage.metric}
              </Text>
            </HStack>

            <motion.p
              key={`${scenario.id}-${step}`}
              initial={prefersReduced ? false : { opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.2 }}
              className="min-h-[60px] text-base leading-relaxed"
            >
              {scenario.messages[step]}
            </motion.p>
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
                    ? "bg-[color:var(--color-text-secondary)]"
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
