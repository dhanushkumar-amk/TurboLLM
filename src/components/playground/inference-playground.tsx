"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Play, SlidersHorizontal, Square, Terminal, Trash2 } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Button } from "@astryxdesign/core/Button";
import { Code } from "@astryxdesign/core/Code";
import { Dialog, DialogHeader } from "@astryxdesign/core/Dialog";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Slider } from "@astryxdesign/core/Slider";
import { Switch } from "@astryxdesign/core/Switch";
import { Text } from "@astryxdesign/core/Text";
import { TextArea } from "@astryxdesign/core/TextArea";
import { TextInput } from "@astryxdesign/core/TextInput";
import { VStack } from "@astryxdesign/core/VStack";
import {
  AmbientGlowBeam,
  CraftedCard,
  ScrollReveal,
} from "@/components/motion/motion-primitives";
import TensorField3D from "@/components/motion/tensor-field-3d";

interface EngineStatus {
  connected: boolean;
  engineUrl: string;
  health?: { status: string; model: string; quantize?: string; compile?: boolean };
  metrics?: {
    requests_total: number;
    active_requests: number;
    cuda_memory_allocated_bytes: number | null;
  } | null;
  error?: string;
}

interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
}

interface Telemetry {
  ttftMs: number | null;
  tpotMs: number | null;
  tokPerSec: number | null;
  promptTokens: number | null;
  completionTokens: number;
  finishReason: string | null;
}

const PRESETS = [
  {
    label: "KV Cache",
    prompt: "Explain in 4 concise bullet points how a paged KV cache reduces VRAM fragmentation during LLM decoding.",
  },
  {
    label: "GQA 14:2",
    prompt: "Why does Qwen2.5-0.5B use 14 query heads and 2 key-value heads? Show the KV memory savings.",
  },
  {
    label: "RMSNorm",
    prompt: "Write a clean PyTorch RMSNorm module that accumulates variance in FP32 and casts back to input dtype.",
  },
] as const;

const INITIAL_TELEMETRY: Telemetry = {
  ttftMs: null,
  tpotMs: null,
  tokPerSec: null,
  promptTokens: null,
  completionTokens: 0,
  finishReason: null,
};

function formatMiB(bytes: number | null | undefined): string {
  if (bytes == null) return "CPU";
  return `${(bytes / (1024 * 1024)).toFixed(0)} MiB`;
}

export default function InferencePlayground() {
  const prefersReduced = useReducedMotion();
  const [status, setStatus] = useState<EngineStatus | null>(null);
  const [showSystem, setShowSystem] = useState(false);
  const [systemPrompt, setSystemPrompt] = useState(
    "You are TurboLLM, a concise systems and ML assistant."
  );
  const [prompt, setPrompt] = useState<string>(PRESETS[0].prompt);
  const [streamEnabled, setStreamEnabled] = useState(true);
  const [maxTokens, setMaxTokens] = useState(128);
  const [temperature, setTemperature] = useState(0.0);
  const [topP, setTopP] = useState(0.95);
  const [topK, setTopK] = useState(40);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1.05);
  const [seedInput, setSeedInput] = useState("");
  const [jsonMode, setJsonMode] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [history, setHistory] = useState<ChatTurn[]>([]);
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<Telemetry>(INITIAL_TELEMETRY);
  const abortRef = useRef<AbortController | null>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const res = await fetch("/api/engine/status", { cache: "no-store" });
      const data = (await res.json()) as EngineStatus;
      setStatus(data);
    } catch {
      setStatus({
        connected: false,
        engineUrl: "http://127.0.0.1:8000",
        error: "Status check failed",
      });
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetch("/api/engine/status", { cache: "no-store" })
      .then((res) => res.json() as Promise<EngineStatus>)
      .then((data) => {
        if (active) setStatus(data);
      })
      .catch(() => {
        if (active) {
          setStatus({
            connected: false,
            engineUrl: "http://127.0.0.1:8000",
            error: "Status check failed",
          });
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const stopGeneration = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setRunning(false);
  };

  const clearHistory = () => {
    if (running) stopGeneration();
    setHistory([]);
    setErrorMsg(null);
    setTelemetry(INITIAL_TELEMETRY);
  };

  const runInference = async () => {
    const trimmed = prompt.trim();
    if (!trimmed || running) return;
    setRunning(true);
    setErrorMsg(null);
    setTelemetry(INITIAL_TELEMETRY);

    const userTurn: ChatTurn = { id: `u-${Date.now()}`, role: "user", content: trimmed };
    const assistantId = `a-${Date.now()}`;
    const priorHistory = history;
    setHistory([...priorHistory, userTurn, { id: assistantId, role: "assistant", content: "" }]);
    setPrompt("");

    const controller = new AbortController();
    abortRef.current = controller;

    const messages = [
      ...(systemPrompt.trim() ? [{ role: "system", content: systemPrompt.trim() }] : []),
      ...priorHistory.map((turn) => ({ role: turn.role, content: turn.content })),
      { role: "user", content: trimmed },
    ];

    const activeModel = status?.health?.model ?? "Qwen/Qwen2.5-0.5B-Instruct";
    const parsedSeed = seedInput.trim() ? Number.parseInt(seedInput.trim(), 10) : null;
    const payload = {
      model: activeModel,
      messages,
      max_tokens: maxTokens,
      temperature,
      top_p: topP,
      top_k: topK,
      repetition_penalty: repetitionPenalty,
      ...(parsedSeed !== null && Number.isFinite(parsedSeed) ? { seed: parsedSeed } : {}),
      ...(jsonMode ? { response_format: { type: "json_object" } } : {}),
      stream: streamEnabled,
    };

    const started = performance.now();
    let firstTokenAt: number | null = null;
    let streamedChunks = 0;
    let finalUsage: { prompt_tokens?: number; completion_tokens?: number } | null = null;

    try {
      const res = await fetch("/api/engine/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(errData.detail ?? `Request failed (${res.status})`);
      }

      if (!streamEnabled) {
        const data = await res.json();
        const elapsed = performance.now() - started;
        const text = data.choices?.[0]?.message?.content ?? "";
        const completionTokens = data.usage?.completion_tokens ?? 0;
        const promptTokens = data.usage?.prompt_tokens ?? null;
        const finishReason = data.choices?.[0]?.finish_reason ?? "stop";
        setHistory((prev) =>
          prev.map((turn) => (turn.id === assistantId ? { ...turn, content: text } : turn))
        );
        setTelemetry({
          ttftMs: elapsed,
          tpotMs: completionTokens > 1 ? elapsed / completionTokens : null,
          tokPerSec: completionTokens > 0 ? (completionTokens / elapsed) * 1000 : null,
          promptTokens,
          completionTokens,
          finishReason,
        });
        void refreshStatus();
        return;
      }

      const reader = res.body?.getReader();
      if (!reader) throw new Error("Response stream unavailable");

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() ?? "";

        for (const event of events) {
          const lines = event
            .split("\n")
            .filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).trim());

          for (const raw of lines) {
            if (!raw || raw === "[DONE]") continue;
            const parsed = JSON.parse(raw) as {
              choices?: Array<{ delta?: { content?: string }; finish_reason?: string | null }>;
              usage?: { prompt_tokens?: number; completion_tokens?: number };
            };

            if (parsed.usage) {
              finalUsage = parsed.usage;
            }

            const delta = parsed.choices?.[0]?.delta?.content;
            if (delta !== undefined) {
              const now = performance.now();
              if (firstTokenAt === null) firstTokenAt = now;
              streamedChunks += 1;
              setHistory((prev) =>
                prev.map((turn) =>
                  turn.id === assistantId ? { ...turn, content: turn.content + delta } : turn
                )
              );

              const ttft = firstTokenAt - started;
              const decodeElapsed = Math.max(now - firstTokenAt, 1);
              const tokensSoFar = finalUsage?.completion_tokens ?? streamedChunks;
              setTelemetry({
                ttftMs: ttft,
                tpotMs: tokensSoFar > 1 ? decodeElapsed / (tokensSoFar - 1) : null,
                tokPerSec:
                  tokensSoFar > 1 ? ((tokensSoFar - 1) / decodeElapsed) * 1000 : null,
                promptTokens: finalUsage?.prompt_tokens ?? null,
                completionTokens: tokensSoFar,
                finishReason: parsed.choices?.[0]?.finish_reason ?? null,
              });
            }
          }
        }
      }

      const end = performance.now();
      const totalElapsed = end - started;
      const finalCount = finalUsage?.completion_tokens ?? streamedChunks;
      const decodeMs = firstTokenAt ? Math.max(end - firstTokenAt, 1) : totalElapsed;
      setTelemetry((prev) => ({
        ...prev,
        promptTokens: finalUsage?.prompt_tokens ?? prev.promptTokens,
        completionTokens: finalCount,
        tpotMs: finalCount > 1 ? decodeMs / (finalCount - 1) : prev.tpotMs,
        tokPerSec: finalCount > 1 ? ((finalCount - 1) / decodeMs) * 1000 : prev.tokPerSec,
        finishReason: prev.finishReason ?? (finalCount >= maxTokens ? "length" : "stop"),
      }));
      void refreshStatus();
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        setTelemetry((prev) => ({ ...prev, finishReason: "cancelled" }));
      } else {
        setErrorMsg(err instanceof Error ? err.message : "Inference failed");
      }
    } finally {
      abortRef.current = null;
      setRunning(false);
    }
  };

  return (
    <section className="relative py-12 md:py-16">
      <TensorField3D />
      <AmbientGlowBeam />
      <section className="relative z-10 mx-auto max-w-[1080px] px-6 md:px-8">
        <VStack gap={8}>
          <motion.article
            initial={prefersReduced ? false : { opacity: 0, y: 14, filter: "blur(4px)" }}
            animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
            transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
            className="flex flex-wrap items-end justify-between gap-4"
          >
            <VStack gap={1.5}>
              <Text size="sm" color="secondary" className="font-mono !text-[12px] tracking-wider">
                LIVE RUNTIME
              </Text>
              <Heading
                level={1}
                className="turbo-display-gradient !text-[clamp(2rem,4vw,2.85rem)] !leading-[1.06] !tracking-[-0.04em]"
              >
                Playground.
              </Heading>
            </VStack>

            <button
              type="button"
              onClick={() => void refreshStatus()}
              title="Click to refresh engine status"
              className="turbo-pill-glass inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 transition-colors hover:border-[color:var(--color-border-emphasized)]"
            >
              <span
                aria-hidden="true"
                className={`h-2 w-2 rounded-full ${
                  status?.connected ? "bg-[#4ADE80]" : "bg-[color:var(--color-accent)]"
                }`}
              />
              <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                {status?.connected
                  ? `${(status.health?.model ?? "Qwen2.5-0.5B").split("/").pop()}${
                      status.health?.quantize && status.health.quantize !== "none"
                        ? ` · ${status.health.quantize}`
                        : ""
                    } · ${formatMiB(status.metrics?.cuda_memory_allocated_bytes)}`
                  : "Engine offline · Click to retry"}
              </Text>
            </button>
          </motion.article>

          <article className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
            <VStack gap={5} className="lg:col-span-8">
              <ScrollReveal delay={0.04} y={16}>
                <CraftedCard padding={6} elevation="none">
                  <VStack gap={4}>
                    <HStack justify="between" vAlign="center" className="flex-wrap gap-2">
                      <HStack gap={2} className="flex-wrap">
                        {PRESETS.map((item) => (
                          <Button
                            key={item.label}
                            label={item.label}
                            variant="secondary"
                            size="sm"
                            onClick={() => setPrompt(item.prompt)}
                          />
                        ))}
                      </HStack>
                      <Button
                        label={showSystem ? "Hide system" : "System prompt"}
                        variant="ghost"
                        size="sm"
                        onClick={() => setShowSystem((v) => !v)}
                      />
                    </HStack>

                    {showSystem && (
                      <TextArea
                        label="System prompt"
                        value={systemPrompt}
                        onChange={setSystemPrompt}
                        rows={2}
                        width="100%"
                      />
                    )}

                    <TextArea
                      label="Prompt"
                      value={prompt}
                      onChange={setPrompt}
                      rows={4}
                      placeholder="Ask TurboLLM anything..."
                      width="100%"
                    />

                    <HStack justify="between" vAlign="center" className="flex-wrap gap-3 pt-1">
                      <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                        /v1/chat/completions
                      </Text>
                      {running ? (
                        <Button
                          label="Stop"
                          variant="secondary"
                          size="md"
                          icon={<Square size={14} />}
                          onClick={stopGeneration}
                        />
                      ) : (
                        <Button
                          label="Run"
                          variant="primary"
                          size="md"
                          icon={<Play size={14} />}
                          isDisabled={!prompt.trim()}
                          onClick={() => void runInference()}
                        />
                      )}
                    </HStack>
                  </VStack>
                </CraftedCard>
              </ScrollReveal>

              <ScrollReveal delay={0.08} y={16}>
                <CraftedCard padding={0} elevation="none" className="overflow-hidden">
                  <header className="flex items-center justify-between gap-3 border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-5 py-3">
                    <HStack gap={2} vAlign="center">
                      <Terminal size={14} className="text-[color:var(--color-text-secondary)]" />
                      <Text size="sm" weight="medium" className="font-mono">
                        Conversation
                      </Text>
                    </HStack>
                    <HStack gap={2} vAlign="center">
                      {telemetry.finishReason && (
                        <Badge label={telemetry.finishReason} variant="neutral" />
                      )}
                      <Code color="secondary">{telemetry.completionTokens} tok</Code>
                      {history.length > 0 && (
                        <Button
                          label="Clear"
                          variant="ghost"
                          size="sm"
                          icon={<Trash2 size={13} />}
                          onClick={clearHistory}
                        />
                      )}
                    </HStack>
                  </header>

                  <article className="max-h-[380px] min-h-[160px] overflow-y-auto p-6">
                    {errorMsg ? (
                      <VStack gap={2}>
                        <Text color="accent" weight="medium">
                          {errorMsg}
                        </Text>
                        <Text size="sm" color="secondary" className="font-mono">
                          turbollm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000
                        </Text>
                      </VStack>
                    ) : history.length > 0 ? (
                      <VStack gap={4}>
                        {history.map((turn, idx) => {
                          const isStreamingTurn =
                            running && turn.role === "assistant" && idx === history.length - 1;
                          return (
                            <article
                              key={turn.id}
                              className={`rounded-[10px] border px-4 py-3 ${
                                turn.role === "user"
                                  ? "border-[color:var(--color-border)] bg-[color:var(--color-background-surface)]"
                                  : "border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-body)]"
                              }`}
                            >
                              <VStack gap={1.5}>
                                <Text
                                  size="sm"
                                  color={turn.role === "assistant" ? "accent" : "secondary"}
                                  className="font-mono !text-[11px] uppercase tracking-wider"
                                >
                                  {turn.role}
                                </Text>
                                <Text className="whitespace-pre-wrap leading-relaxed">
                                  {turn.content || (isStreamingTurn ? "" : "…")}
                                  {isStreamingTurn && (
                                    <span
                                      aria-hidden="true"
                                      className="turbo-caret ml-1 align-middle"
                                    />
                                  )}
                                </Text>
                              </VStack>
                            </article>
                          );
                        })}
                      </VStack>
                    ) : (
                      <Text color="secondary">
                        Send a message to start a multi-turn conversation with prefix KV caching.
                      </Text>
                    )}
                  </article>

                  <footer className="flex flex-wrap items-center justify-between gap-4 border-t border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-5 py-3">
                    <HStack gap={4} className="flex-wrap">
                      <Text size="sm" color="secondary" className="font-mono !text-[12px] tabular-nums">
                        TTFT {telemetry.ttftMs != null ? `${telemetry.ttftMs.toFixed(0)} ms` : "—"}
                      </Text>
                      <Text size="sm" color="secondary" className="font-mono !text-[12px] tabular-nums">
                        TPOT {telemetry.tpotMs != null ? `${telemetry.tpotMs.toFixed(1)} ms` : "—"}
                      </Text>
                    </HStack>
                    <Text
                      size="sm"
                      weight="semibold"
                      color="accent"
                      className="font-mono !text-[12px] tabular-nums"
                    >
                      {telemetry.tokPerSec != null ? `${telemetry.tokPerSec.toFixed(1)} tok/s` : "— tok/s"}
                    </Text>
                  </footer>
                </CraftedCard>
              </ScrollReveal>
            </VStack>

            <article className="lg:col-span-4">
              <ScrollReveal delay={0.1} y={16}>
                <CraftedCard padding={6} elevation="none">
                  <article className="turbo-neutral-controls">
                    <VStack gap={5}>
                      <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                        PARAMETERS
                      </Text>

                      <Switch
                        label="Stream tokens"
                        value={streamEnabled}
                        onChange={setStreamEnabled}
                        labelPosition="start"
                        labelSpacing="spread"
                        width="100%"
                      />

                      <Slider
                        label="Max tokens"
                        value={maxTokens}
                        min={16}
                        max={512}
                        step={16}
                        valueDisplay="text"
                        formatValue={(v) => `${v}`}
                        onChange={(v: number | [number, number]) =>
                          setMaxTokens(typeof v === "number" ? v : v[0])
                        }
                      />

                      <Slider
                        label="Temperature"
                        value={temperature}
                        min={0}
                        max={1.5}
                        step={0.05}
                        valueDisplay="text"
                        formatValue={(v) => v.toFixed(2)}
                        onChange={(v: number | [number, number]) =>
                          setTemperature(typeof v === "number" ? v : v[0])
                        }
                      />

                      <HStack
                        justify="between"
                        vAlign="center"
                        className="border-t border-[color:var(--color-border)] pt-4"
                      >
                        <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                          top_p {topP.toFixed(2)} · top_k {topK === 0 ? "off" : topK}
                        </Text>
                        <Button
                          label="Advanced"
                          variant="secondary"
                          size="sm"
                          icon={<SlidersHorizontal size={13} />}
                          onClick={() => setAdvancedOpen(true)}
                        />
                      </HStack>
                    </VStack>
                  </article>
                </CraftedCard>
              </ScrollReveal>
            </article>
          </article>
        </VStack>
      </section>

      <Dialog
        isOpen={advancedOpen}
        onOpenChange={setAdvancedOpen}
        width={480}
        padding={6}
        purpose="form"
      >
        <VStack gap={5}>
          <DialogHeader
            title="Additional settings"
            subtitle="Configure sampling cutoffs, repetition penalty, seed, and system prompt."
            onOpenChange={setAdvancedOpen}
          />

          <TextArea
            label="System prompt"
            value={systemPrompt}
            onChange={setSystemPrompt}
            rows={2}
            width="100%"
          />

          <Slider
            label="Top-p (nucleus sampling)"
            value={topP}
            min={0.1}
            max={1}
            step={0.05}
            valueDisplay="text"
            formatValue={(v) => v.toFixed(2)}
            onChange={(v: number | [number, number]) =>
              setTopP(typeof v === "number" ? v : v[0])
            }
          />

          <Slider
            label="Top-k"
            value={topK}
            min={0}
            max={100}
            step={5}
            valueDisplay="text"
            formatValue={(v) => (v === 0 ? "off" : `${v}`)}
            onChange={(v: number | [number, number]) =>
              setTopK(typeof v === "number" ? v : v[0])
            }
          />

          <Slider
            label="Repetition penalty"
            value={repetitionPenalty}
            min={1}
            max={1.5}
            step={0.05}
            valueDisplay="text"
            formatValue={(v) => v.toFixed(2)}
            onChange={(v: number | [number, number]) =>
              setRepetitionPenalty(typeof v === "number" ? v : v[0])
            }
          />

          <TextInput
            label="Seed"
            value={seedInput}
            onChange={setSeedInput}
            placeholder="Random (leave blank) or e.g. 42"
            inputMode="numeric"
            isOptional
            hasClear
            width="100%"
          />

          <Switch
            label="JSON object mode"
            value={jsonMode}
            onChange={setJsonMode}
            labelPosition="start"
            labelSpacing="spread"
            width="100%"
          />

          <HStack justify="between" vAlign="center" className="pt-2">
            <Button
              label="Reset defaults"
              variant="ghost"
              size="sm"
              onClick={() => {
                setTopP(0.95);
                setTopK(40);
                setRepetitionPenalty(1.05);
                setSeedInput("");
                setJsonMode(false);
                setSystemPrompt("You are TurboLLM, a concise systems and ML assistant.");
              }}
            />
            <Button
              label="Done"
              variant="primary"
              size="sm"
              onClick={() => setAdvancedOpen(false)}
            />
          </HStack>
        </VStack>
      </Dialog>
    </section>
  );
}
