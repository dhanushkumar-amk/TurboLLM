"use client";

import { useEffect, useState } from "react";
import { useReducedMotion } from "motion/react";
import { Activity, Check, Pause, Play, RotateCcw } from "lucide-react";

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
  const prefersReduced = useReducedMotion();
  const [autoplay, setAutoplay] = useState<boolean | null>(null);
  const playing = autoplay ?? !prefersReduced;
  const scenario = SCENARIOS.find((item) => item.id === scenarioId) ?? SCENARIOS[0];
  const activeStage = STAGES[step];

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(
      () => {
        setStep((current) => (current + 1) % STAGES.length);
      },
      step === STAGES.length - 1 ? 5000 : 3000,
    );
    return () => window.clearTimeout(timer);
  }, [playing, scenarioId, step]);

  function replay() {
    setStep(0);
    setAutoplay(true);
  }

  const control =
    "grid size-9 cursor-pointer place-items-center rounded-full text-white/70 hover:bg-white/10 hover:text-white";

  return (
    <section
      aria-label="Execution trace"
      className="w-full overflow-hidden rounded-3xl border border-white/12 bg-[#100f0f] text-left text-white shadow-2xl"
    >
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 px-5 py-4 sm:px-7">
        <h2 className="flex items-center gap-2.5 text-base font-semibold">
          <Activity size={19} className="text-[#ff693d]" />
          Execution trace
        </h2>
        <div
          role="group"
          aria-label="Example prompt"
          className="flex rounded-full border border-white/10 bg-black/40 p-1"
        >
          {SCENARIOS.map((item) => (
            <button
              type="button"
              key={item.id}
              aria-pressed={item.id === scenarioId}
              onClick={() => {
                setScenarioId(item.id);
                setStep(prefersReduced ? STAGES.length - 1 : 0);
                setAutoplay(null);
              }}
              className="cursor-pointer rounded-full px-2.5 py-1.5 text-xs font-medium text-white/65 hover:text-white aria-pressed:bg-white aria-pressed:text-black sm:px-4 sm:text-sm"
            >
              {item.label}
            </button>
          ))}
        </div>
      </header>

      <div className="grid md:grid-cols-[1fr_38%]">
        <div className="flex flex-col justify-center gap-6 bg-[radial-gradient(ellipse_at_top_left,#ff490d12,transparent_70%)] p-6 sm:p-9">
          <div>
            <p className="mb-2 font-mono text-xs uppercase tracking-widest text-white/60">Prompt</p>
            <h3 className="text-balance text-2xl font-medium leading-tight tracking-tight sm:text-3xl">
              {scenario.prompt}
            </h3>
          </div>
          <div>
            <p className="mb-2 font-mono text-xs uppercase tracking-widest text-[#ff8059]">
              {step === STAGES.length - 1 ? "Output" : activeStage.name}
            </p>
            <p className="grid text-base leading-7 text-white/80">
              {scenario.messages.map((message, index) => (
                <span
                  key={message}
                  className={`col-start-1 row-start-1 ${step === index ? "" : "invisible"}`}
                >
                  {message}
                </span>
              ))}
            </p>
          </div>
        </div>
        <nav
          aria-label="Inference stages"
          className="border-t border-white/10 bg-black/20 p-4 md:border-t-0 md:border-l md:p-5"
        >
          {STAGES.map((stage, index) => (
            <button
              type="button"
              key={stage.name}
              aria-current={index === step ? "step" : undefined}
              onClick={() => {
                setStep(index);
                setAutoplay(false);
              }}
              className="relative flex w-full cursor-pointer items-center gap-3 rounded-xl px-3 py-4 text-sm text-white/65 hover:bg-white/5 aria-[current=step]:bg-[#ff501518] aria-[current=step]:text-[#ff8059]"
            >
              {index > 0 && (
                <span
                  aria-hidden="true"
                  className={`absolute left-6 bottom-[calc(50%+12px)] h-8 w-px ${index <= step ? "bg-[#ff693d]" : "bg-white/15"}`}
                />
              )}
              <span
                aria-hidden="true"
                className={`grid size-6 place-items-center rounded-full border font-mono text-xs ${index === step ? "border-[#ff6836] bg-[#ff6836] text-black" : index < step ? "border-[#ff693d] text-[#ff8059]" : "border-white/20"}`}
              >
                {index < step ? <Check size={14} /> : index + 1}
              </span>
              <span className="font-medium">{stage.name}</span>
              <span className="ml-auto font-mono text-xs">{stage.metric}</span>
            </button>
          ))}
        </nav>
      </div>

      <footer className="flex flex-col items-start sm:flex-row sm:items-center justify-between gap-2 border-t border-white/10 px-5 py-3 font-mono text-xs text-white/65 sm:px-7">
        <div className="flex items-center gap-1">
          <button
            type="button"
            className={control}
            aria-label={playing ? "Pause trace" : "Play trace"}
            onClick={() => setAutoplay(!playing)}
          >
            {playing ? <Pause size={16} /> : <Play size={16} />}
          </button>
          <button type="button" className={control} aria-label="Replay trace" onClick={replay}>
            <RotateCcw size={16} />
          </button>
          <span className="ml-2">
            Step {step + 1} / {STAGES.length}
          </span>
        </div>
        <span>
          Shape <code className="text-white/90">{activeStage.shape}</code>
        </span>
      </footer>
    </section>
  );
}
