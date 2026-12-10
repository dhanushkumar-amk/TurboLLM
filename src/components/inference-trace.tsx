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
  outputs: [string, string, string, string];
};

const SCENARIOS: readonly PromptScenario[] = [
  {
    id: "kv",
    label: "KV cache",
    prompt: "What does a KV cache do?",
    outputs: [
      "Tokenizing prompt…",
      "A KV cache",
      "A KV cache stores attention keys and values",
      "Stores K/V tensors so each decode step runs only the newest token.",
    ],
  },
  {
    id: "rope",
    label: "RoPE",
    prompt: "How does RoPE encode position?",
    outputs: [
      "Building rotary frequencies…",
      "RoPE rotates",
      "RoPE rotates query and key pairs",
      "Rotates Q and K pairs across 64-dim heads to encode relative position.",
    ],
  },
  {
    id: "batch",
    label: "Batching",
    prompt: "Why pad active K/V caches?",
    outputs: [
      "Aligning decode batch…",
      "Active requests",
      "Active requests share one decode step",
      "Pads per-request caches at decode so new prompts join mid-stream.",
    ],
  },
];

const STAGES = [
  {
    name: "Input",
    detail: "Tokenize",
    tensor: "input_ids: (1, S)",
    op: "Tokenizer",
  },
  {
    name: "Prefill",
    detail: "24 layers",
    tensor: "hidden: (1, S, 896)",
    op: "GQA + SwiGLU",
  },
  {
    name: "KV cache",
    detail: "Store K/V",
    tensor: "kv: (24, 2, S, 64)",
    op: "12 KB / tok",
  },
  {
    name: "Decode",
    detail: "Next token",
    tensor: "logits: (1, 151,936)",
    op: "Sampler",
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
      elevation="none"
      className="overflow-hidden border border-[color:var(--color-border)] bg-[color:var(--color-background-card)]"
    >
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-5 py-3">
        <HStack gap={2} vAlign="center">
          <span
            aria-hidden="true"
            className="h-2 w-2 rounded-full bg-[color:var(--color-accent)]"
          />
          <Text size="xsm" weight="medium" className="font-mono">
            turbo_llm.trace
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
            icon={playing ? <Pause size={13} /> : <Play size={13} />}
            onClick={() => setPlaying((v) => !v)}
          />
          <Button
            label="Replay trace"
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

      <article className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-body)] px-5 py-4">
        <HStack justify="between" vAlign="center" className="flex-wrap gap-2">
          <VStack gap={0.5}>
            <Text size="xsm" color="secondary" className="font-mono">
              PROMPT
            </Text>
            <Text size="lg" weight="medium" className="tracking-tight">
              {scenario.prompt}
            </Text>
          </VStack>
          <Code color="secondary">{activeStage.tensor}</Code>
        </HStack>
      </article>

      <article className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-card)] px-5 py-5">
        <VStack gap={2}>
          <HStack justify="between" vAlign="center">
            <Text size="xsm" color="secondary" className="font-mono">
              OUTPUT STREAM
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
            className={`min-h-[54px] text-base leading-relaxed ${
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
              className={`relative flex flex-col gap-1 px-4 py-3.5 text-left transition-colors ${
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
                  <span
                    aria-hidden="true"
                    className="h-1.5 w-1.5 rounded-full bg-[color:var(--color-accent)]"
                  />
                )}
              </HStack>
              <Text
                size="sm"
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
