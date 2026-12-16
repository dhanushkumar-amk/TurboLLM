"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Play, RefreshCw, Square, Terminal } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Button } from "@astryxdesign/core/Button";
import { Code } from "@astryxdesign/core/Code";
import { CodeBlock } from "@astryxdesign/core/CodeBlock";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Slider } from "@astryxdesign/core/Slider";
import { Switch } from "@astryxdesign/core/Switch";
import { Text } from "@astryxdesign/core/Text";
import { TextArea } from "@astryxdesign/core/TextArea";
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
  health?: { status: string; model: string };
  metrics?: {
    requests_total: number;
    errors_total: number;
    active_requests: number;
    completion_tokens_total: number;
    prompt_tokens_total: number;
    request_latency_seconds_p50: number | null;
    cuda_memory_allocated_bytes: number | null;
  } | null;
  error?: string;
}

interface Telemetry {
  ttftMs: number | null;
  tpotMs: number | null;
  tokPerSec: number | null;
  totalMs: number | null;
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
  totalMs: null,
  promptTokens: null,
  completionTokens: 0,
  finishReason: null,
};

function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return "CPU / n/a";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(0)} MiB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

export default function InferencePlayground() {
  const prefersReduced = useReducedMotion();
  const [status, setStatus] = useState<EngineStatus | null>(null);
  const [checkingStatus, setCheckingStatus] = useState(false);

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

  const [output, setOutput] = useState("");
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<Telemetry>(INITIAL_TELEMETRY);
  const abortRef = useRef<AbortController | null>(null);

  const refreshStatus = useCallback(async () => {
    setCheckingStatus(true);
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
    } finally {
      setCheckingStatus(false);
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

  const runInference = async () => {
    if (!prompt.trim() || running) return;
    setRunning(true);
    setOutput("");
    setErrorMsg(null);
    setTelemetry(INITIAL_TELEMETRY);

    const controller = new AbortController();
    abortRef.current = controller;

    const messages = [
      ...(systemPrompt.trim() ? [{ role: "system", content: systemPrompt.trim() }] : []),
      { role: "user", content: prompt.trim() },
    ];

    const payload = {
      model: "Qwen/Qwen2.5-0.5B-Instruct",
      messages,
      max_tokens: maxTokens,
      temperature,
      top_p: topP,
      top_k: topK,
      repetition_penalty: repetitionPenalty,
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
        setOutput(text);
        setTelemetry({
          ttftMs: elapsed,
          tpotMs: completionTokens > 1 ? elapsed / completionTokens : null,
          tokPerSec: completionTokens > 0 ? (completionTokens / elapsed) * 1000 : null,
          totalMs: elapsed,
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
              setOutput((prev) => prev + delta);

              const ttft = firstTokenAt - started;
              const decodeElapsed = Math.max(now - firstTokenAt, 1);
              const tokensSoFar = finalUsage?.completion_tokens ?? streamedChunks;
              setTelemetry({
                ttftMs: ttft,
                tpotMs: tokensSoFar > 1 ? decodeElapsed / (tokensSoFar - 1) : null,
                tokPerSec:
                  tokensSoFar > 1 ? ((tokensSoFar - 1) / decodeElapsed) * 1000 : null,
                totalMs: now - started,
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
        totalMs: totalElapsed,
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

  const kvFootprintMiB =
    telemetry.promptTokens != null
      ? (((telemetry.promptTokens + telemetry.completionTokens) * 12288) / (1024 * 1024)).toFixed(2)
      : ((telemetry.completionTokens * 12288) / (1024 * 1024)).toFixed(2);

  const curlSnippet = `curl -N http://127.0.0.1:8000/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify({
    model: "Qwen/Qwen2.5-0.5B-Instruct",
    messages: [{ role: "user", content: prompt.slice(0, 48) + (prompt.length > 48 ? "..." : "") }],
    max_tokens: maxTokens,
    temperature,
    top_p: topP,
    top_k: topK,
    stream: streamEnabled,
  })}'`;

  return (
    <section className="relative py-12 md:py-16">
      <TensorField3D />
      <AmbientGlowBeam />
      <section className="relative z-10 mx-auto max-w-[1160px] px-6 md:px-8">
        <VStack gap={8}>
          <motion.article
            initial={prefersReduced ? false : { opacity: 0, y: 14, filter: "blur(4px)" }}
            animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
            transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
            className="flex flex-wrap items-end justify-between gap-4"
          >
            <VStack gap={2}>
              <Text size="base" color="secondary" className="font-mono !text-[12px] tracking-wider">
                LIVE RUNTIME · /v1/chat/completions
              </Text>
              <Heading
                level={1}
                className="turbo-display-gradient !text-[clamp(2rem,4vw,3rem)] !leading-[1.06] !tracking-[-0.04em]"
              >
                Inference Playground.
              </Heading>
            </VStack>

            <HStack gap={2} vAlign="center" className="flex-wrap">
              <HStack
                gap={2}
                vAlign="center"
                className="turbo-pill-glass rounded-full px-3.5 py-1.5"
              >
                <span
                  aria-hidden="true"
                  className={`h-2 w-2 rounded-full ${
                    status?.connected
                      ? "bg-[#4ADE80]"
                      : "bg-[color:var(--color-accent)]"
                  }`}
                />
                <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                  {status?.connected
                    ? `Connected · ${status.health?.status ?? "ok"}`
                    : "Local engine offline"}
                </Text>
              </HStack>
              <Button
                label="Refresh"
                variant="secondary"
                size="sm"
                icon={<RefreshCw size={13} />}
                isLoading={checkingStatus}
                onClick={() => void refreshStatus()}
              />
            </HStack>
          </motion.article>

          <ScrollReveal y={14}>
            <CraftedCard
              padding={4}
              elevation="none"
              className="border-[color:var(--color-border)] bg-[color:var(--color-background-surface)]"
            >
            <article className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <VStack gap={0.5}>
                <Text size="sm" color="secondary" className="!text-[12px]">
                  Checkpoint
                </Text>
                <Text size="sm" weight="medium" className="font-mono truncate">
                  {status?.health?.model ?? "Qwen/Qwen2.5-0.5B-Instruct"}
                </Text>
              </VStack>
              <VStack gap={0.5}>
                <Text size="sm" color="secondary" className="!text-[12px]">
                  CUDA VRAM allocated
                </Text>
                <Text size="sm" weight="medium" className="font-mono tabular-nums">
                  {formatBytes(status?.metrics?.cuda_memory_allocated_bytes)}
                </Text>
              </VStack>
              <VStack gap={0.5}>
                <Text size="sm" color="secondary" className="!text-[12px]">
                  Active / Total requests
                </Text>
                <Text size="sm" weight="medium" className="font-mono tabular-nums">
                  {status?.metrics
                    ? `${status.metrics.active_requests} / ${status.metrics.requests_total}`
                    : "0 / 0"}
                </Text>
              </VStack>
              <VStack gap={0.5}>
                <Text size="sm" color="secondary" className="!text-[12px]">
                  Median latency (p50)
                </Text>
                <Text size="sm" weight="medium" className="font-mono tabular-nums">
                  {status?.metrics?.request_latency_seconds_p50 != null
                    ? `${(status.metrics.request_latency_seconds_p50 * 1000).toFixed(0)} ms`
                    : "—"}
                </Text>
              </VStack>
            </article>
          </CraftedCard>
          </ScrollReveal>

          <article className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
            <VStack gap={5} className="lg:col-span-8">
              <ScrollReveal delay={0.05} y={18}>
              <CraftedCard padding={6} elevation="none">
                <VStack gap={5}>
                  <HStack justify="between" vAlign="center" className="flex-wrap gap-2">
                    <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                      PRESETS
                    </Text>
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
                  </HStack>

                  <TextArea
                    label="System prompt"
                    value={systemPrompt}
                    onChange={setSystemPrompt}
                    rows={2}
                    width="100%"
                  />

                  <TextArea
                    label="User prompt"
                    value={prompt}
                    onChange={setPrompt}
                    rows={4}
                    placeholder="Ask TurboLLM anything..."
                    width="100%"
                  />

                  <HStack justify="between" vAlign="center" className="flex-wrap gap-3">
                    <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                      {streamEnabled
                        ? "Scheduled SSE via ContinuousBatchScheduler"
                        : "Single-response JSON completion"}
                    </Text>
                    <HStack gap={2}>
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
                          label="Run inference"
                          variant="primary"
                          size="md"
                          icon={<Play size={14} />}
                          isDisabled={!prompt.trim()}
                          onClick={() => void runInference()}
                        />
                      )}
                    </HStack>
                  </HStack>
                </VStack>
              </CraftedCard>
              </ScrollReveal>

              <ScrollReveal delay={0.1} y={18}>
              <CraftedCard padding={0} elevation="none" className="overflow-hidden">
                <header className="flex flex-wrap items-center justify-between gap-3 border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-5 py-3">
                  <HStack gap={2} vAlign="center">
                    <Terminal size={15} className="text-[color:var(--color-text-secondary)]" />
                    <Text size="sm" weight="medium" className="font-mono">
                      Streamed output
                    </Text>
                  </HStack>
                  <HStack gap={2} vAlign="center">
                    {telemetry.finishReason && (
                      <Badge label={telemetry.finishReason} variant="neutral" />
                    )}
                    <Code color="secondary">{telemetry.completionTokens} tok</Code>
                  </HStack>
                </header>

                <article className="min-h-[160px] p-6">
                  {errorMsg ? (
                    <VStack gap={2}>
                      <Text color="accent" weight="medium">
                        {errorMsg}
                      </Text>
                      <Text size="sm" color="secondary" className="font-mono">
                        Start the FastAPI backend in this repo:
                        <br />
                        .venv\Scripts\python.exe -m uvicorn turbo_llm.server:app --host 127.0.0.1 --port 8000
                      </Text>
                    </VStack>
                  ) : output ? (
                    <Text className="whitespace-pre-wrap leading-relaxed">
                      {output}
                      {running && (
                        <span aria-hidden="true" className="turbo-caret ml-1 align-middle" />
                      )}
                    </Text>
                  ) : (
                    <Text color="secondary">
                      Run a prompt to inspect live token streaming and per-request telemetry.
                    </Text>
                  )}
                </article>

                <footer className="grid grid-cols-2 gap-px border-t border-[color:var(--color-border)] bg-[color:var(--color-border)] sm:grid-cols-4">
                  <VStack gap={0.5} className="bg-[color:var(--color-background-surface)] px-4 py-3">
                    <Text size="sm" color="secondary" className="!text-[12px]">
                      TTFT
                    </Text>
                    <Text size="base" weight="semibold" className="font-mono tabular-nums">
                      {telemetry.ttftMs != null ? `${telemetry.ttftMs.toFixed(1)} ms` : "—"}
                    </Text>
                  </VStack>
                  <VStack gap={0.5} className="bg-[color:var(--color-background-surface)] px-4 py-3">
                    <Text size="sm" color="secondary" className="!text-[12px]">
                      TPOT
                    </Text>
                    <Text size="base" weight="semibold" className="font-mono tabular-nums">
                      {telemetry.tpotMs != null ? `${telemetry.tpotMs.toFixed(1)} ms` : "—"}
                    </Text>
                  </VStack>
                  <VStack gap={0.5} className="bg-[color:var(--color-background-surface)] px-4 py-3">
                    <Text size="sm" color="secondary" className="!text-[12px]">
                      Throughput
                    </Text>
                    <Text
                      size="base"
                      weight="semibold"
                      color="accent"
                      className="font-mono tabular-nums"
                    >
                      {telemetry.tokPerSec != null ? `${telemetry.tokPerSec.toFixed(1)} tok/s` : "—"}
                    </Text>
                  </VStack>
                  <VStack gap={0.5} className="bg-[color:var(--color-background-surface)] px-4 py-3">
                    <Text size="sm" color="secondary" className="!text-[12px]">
                      Est. KV cache
                    </Text>
                    <Text size="base" weight="semibold" className="font-mono tabular-nums">
                      {kvFootprintMiB} MiB
                    </Text>
                  </VStack>
                </footer>
              </CraftedCard>
              </ScrollReveal>
            </VStack>

            <VStack gap={5} className="lg:col-span-4">
              <ScrollReveal delay={0.12} y={18}>
              <CraftedCard padding={6} elevation="none" className="turbo-neutral-controls">
                <VStack gap={5}>
                  <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                    SAMPLING &amp; RUNTIME
                  </Text>

                  <Switch
                    label="Stream tokens (SSE)"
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

                  <Slider
                    label="Top-p"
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
                </VStack>
              </CraftedCard>
              </ScrollReveal>

              <ScrollReveal delay={0.16} y={18}>
              <CodeBlock
                title="Equivalent API call"
                language="bash"
                code={curlSnippet}
                hasCopyButton
                width="100%"
              />
              </ScrollReveal>
            </VStack>
          </article>
        </VStack>
      </section>
    </section>
  );
}
