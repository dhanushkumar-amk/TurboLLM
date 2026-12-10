"use client";

import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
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
  outputs: [string, string, string, string];
};

const SCENARIOS: readonly PromptScenario[] = [
  {
    id: "kv",
    label: "KV cache",
    prompt: "What does a KV cache do?",
    outputs: [
      "Waiting for tokenizer and model execution",
      "A KV cache",
      "A KV cache stores attention keys and values",
      "A KV cache stores attention keys and values so each decode step only runs the newest token.",
    ],
  },
  {
    id: "rope",
    label: "RoPE",
    prompt: "How does RoPE encode position?",
    outputs: [
      "Waiting for rotary frequency pairs",
      "RoPE rotates",
      "RoPE rotates query and key pairs by token index",
      "RoPE rotates query and key pairs across 64-dim heads so relative distance shapes attention directly.",
    ],
  },
  {
    id: "batch",
    label: "Scheduler",
    prompt: "Why pad active K/V caches?",
    outputs: [
      "Waiting for continuous batch step",
      "Active requests",
      "Active requests share one decode batch",
      "Active requests keep separate K/V caches, then pad and mask at decode so new prompts join mid-stream.",
    ],
  },
];

const STAGES = [
  {
    name: "Input",
    detail: "Tokenize prompt",
    tensor: "input_ids: (1, S)",
    op: "QwenTokenizer + chat template",
  },
  {
    name: "Prefill",
    detail: "24 decoder layers",
    tensor: "hidden: (1, S, 896)",
    op: "RMSNorm -> GQA 14:2 -> SwiGLU",
  },
  {
    name: "KV cache",
    detail: "Retain rotated K/V",
    tensor: "kv: (24, 2, S, 64)",
    op: "12,288 bytes / token (FP16)",
  },
  {
    name: "Decode",
    detail: "Next token logits",
    tensor: "logits: (1, 151,936)",
    op: "1-token forward + sampler",
  },
] as const;

export default function InferenceTrace() {
  const [scenarioId, setScenarioId] = useState("kv");
  const [step, setStep] = useState(3);
  const [playing, setPlaying] = useState(true);
  const prefersReduced = useReducedMotion();

  const scenario = SCENARIOS.find((s) => s.id === scenarioId) ?? SCENARIOS[0];
  const activeStage = STAGES[step];

  useEffect(() => {
    if (!playing || prefersReduced) return;
    const timer = window.setInterval(() => {
      setStep((current) => (current + 1) % STAGES.length);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [playing, prefersReduced]);

  return (
    <Card
      padding={0}
      elevation="med"
      className="overflow-hidden border border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-surface)]"
    >
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-[color:var(--color-border)] bg-[color:var(--color-background-card)] px-5 py-3.5">
        <HStack gap={2} vAlign="center">
          <Badge label="LIVE TRACE" variant="teal" />
          <Text size="sm" weight="medium">
            One request inside TurboLLM
          </Text>
        </HStack>

        <HStack gap={2} vAlign="center" className="flex-wrap">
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
            label={playing ? "Pause" : "Play"}
            variant="ghost"
            size="sm"
            icon={playing ? <Pause size={13} /> : <Play size={13} />}
            onClick={() => setPlaying((v) => !v)}
          />
          <Button
            label="Replay"
            variant="ghost"
            size="sm"
            isIconOnly
            icon={<RotateCcw size={13} />}
            onClick={() => {
              setStep(0);
              setPlaying(true);
            }}
          />
        </HStack>
      </header>

      <section className="grid grid-cols-1 border-b border-[color:var(--color-border)] md:grid-cols-12">
        <article className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-body)] p-6 md:col-span-5 md:border-b-0 md:border-r">
          <VStack gap={3}>
            <Text type="label" color="secondary">
              Prompt
            </Text>
            <Text size="xl" weight="medium" className="leading-snug tracking-tight">
              {scenario.prompt}
            </Text>
            <HStack gap={2} className="pt-2 flex-wrap">
              <Code size="inherit" color="secondary" className="text-xs">
                {activeStage.tensor}
              </Code>
            </HStack>
          </VStack>
        </article>

        <article className="bg-[color:var(--color-background-body)] p-6 md:col-span-7">
          <VStack gap={3}>
            <HStack justify="between" vAlign="center">
              <Text type="label" color="secondary">
                Streamed output
              </Text>
              <Text size="xsm" color="accent" className="font-mono">
                {activeStage.op}
              </Text>
            </HStack>

            <motion.p
              key={`${scenario.id}-${step}`}
              initial={prefersReduced ? false : { opacity: 0.25, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
              className={`min-h-[60px] text-base leading-relaxed ${
                step === 0
                  ? "text-[color:var(--color-text-disabled)]"
                  : "text-[color:var(--color-text-primary)]"
              }`}
            >
              {scenario.outputs[step]}
              <span
                aria-hidden="true"
                className={`turbo-caret ${playing ? "" : "turbo-caret-paused"}`}
              />
            </motion.p>
          </VStack>
        </article>
      </section>

      <nav
        aria-label="Inference stages"
        className="grid grid-cols-2 divide-y divide-[color:var(--color-border)] sm:grid-cols-4 sm:divide-x sm:divide-y-0"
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
              className={`relative flex flex-col gap-1.5 px-5 py-4 text-left transition-colors ${
                isSelected
                  ? "bg-[color:var(--color-background-muted)]"
                  : "bg-[color:var(--color-background-surface)] hover:bg-[color:var(--color-background-card)]"
              }`}
            >
              <HStack justify="between" vAlign="center" className="w-full">
                <Text size="xsm" color="secondary" className="font-mono">
                  0{index + 1}
                </Text>
                {isSelected && (
                  <Text size="xsm" color="accent" className="font-mono">
                    active
                  </Text>
                )}
              </HStack>
              <Text
                size="base"
                weight="semibold"
                color={isSelected ? "accent" : "primary"}
              >
                {stage.name}
              </Text>
              <Text size="xsm" color="secondary">
                {stage.detail}
              </Text>

              {isSelected && (
                <motion.span
                  layoutId="trace-active-pill"
                  transition={{ type: "spring", stiffness: 360, damping: 32 }}
                  className="absolute inset-x-0 bottom-0 h-[2px] bg-[color:var(--color-accent)]"
                />
              )}
            </button>
          );
        })}
      </nav>
    </Card>
  );
}
