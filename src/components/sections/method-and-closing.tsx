"use client";

import { useState } from "react";
import { ArrowUp, ArrowUpRight, CheckCircle2 } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { CodeBlock, createCodeLanguage } from "@astryxdesign/core/CodeBlock";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Link } from "@astryxdesign/core/Link";
import { List, ListItem } from "@astryxdesign/core/List";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import { CraftedCard, ParallaxLayer, ScrollReveal } from "@/components/motion/motion-primitives";
import { TurboLogo } from "@/components/brand/turbo-logo";

const VERIFIERS = [
  {
    script: "scripts/verify_rms_norm.py",
    desc: "RMSNorm FP32 parity against Qwen",
  },
  {
    script: "scripts/verify_rope.py",
    desc: "Rotary 14Q / 2KV head shapes",
  },
  {
    script: "scripts/verify_attention.py",
    desc: "Causal GQA output match",
  },
  {
    script: "scripts/verify_model.py",
    desc: "24-layer full logit parity",
  },
  {
    script: "scripts/verify_cache.py",
    desc: "Contiguous & paged KV allocator",
  },
  {
    script: "scripts/smoke_server.py",
    desc: "Live /health and SSE streaming",
  },
] as const;

// Keep quoted payloads, model IDs and URLs intact in these shell examples.
const deployShell = createCodeLanguage({
  name: "bash",
  identifiers: ["bash"],
  tokenize(code) {
    const tokens = [];
    let expectCommand = true;
    for (const match of code.matchAll(/"[^"]*"|'[^']*'|\n|\S+/g)) {
      const [word] = match;
      if (word === "\n") {
        expectCommand = code[match.index - 1] !== "\\";
        continue;
      }

      let type = "string";
      if (word === "&&" || word === "\\") type = "operator";
      else if (expectCommand) type = "function";
      else if (word.startsWith("-")) type = "keyword";
      else if (/^\d+(:\d+)?$/.test(word)) type = "number";

      tokens.push({ type, start: match.index, end: match.index + word.length });
      expectCommand = word === "&&";
    }
    return tokens;
  },
});

const DEPLOY_SNIPPETS = {
  cli: {
    title: "turbollm serve (CLI)",
    code: `pip install -r requirements-ml.txt && pip install -e .
turbollm serve Qwen/Qwen2.5-0.5B-Instruct \\
  --quantize int8 --compile --max-concurrent 4`,
  },
  docker: {
    title: "Self-host with Docker",
    code: `docker build -t turbollm .
docker run --gpus all -p 8000:8000 turbollm \\
  Qwen/Qwen2.5-0.5B-Instruct --port 8000`,
  },
  client: {
    title: "OpenAI-compatible SSE client",
    code: `curl -N http://127.0.0.1:8000/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","stream":true,"messages":[{"role":"user","content":"Explain KV cache"}]}'`,
  },
} as const;

export default function MethodAndClosing() {
  const [deployMode, setDeployMode] = useState<string>("cli");
  const activeSnippet =
    DEPLOY_SNIPPETS[deployMode as keyof typeof DEPLOY_SNIPPETS] ?? DEPLOY_SNIPPETS.cli;
  return (
    <>
      <section
        id="method"
        aria-labelledby="method-title"
        className="relative py-24 md:py-32"
      >
        <section className="mx-auto max-w-[1160px] px-6 md:px-8">
          <article className="grid grid-cols-1 items-start gap-10 lg:grid-cols-12 lg:gap-12">
            <ParallaxLayer offsetY={20} className="lg:col-span-5">
              <ScrollReveal>
                <VStack gap={4}>
                  <Text
                    size="base"
                    color="secondary"
                    weight="medium"
                    className="font-mono !text-[12px] tracking-wider"
                  >
                    05 / METHOD
                  </Text>
                  <Heading
                    id="method-title"
                    level={2}
                    className="turbo-display-gradient !text-[clamp(2.1rem,4vw,3rem)] !leading-[1.06] !tracking-[-0.04em]"
                  >
                    Verified step by step.
                  </Heading>
                  <Text color="secondary" className="leading-relaxed">
                    Checked against Hugging Face.
                  </Text>
                  <HStack gap={3} className="pt-2">
                    <Button
                      label="Inspect benchmark JSON"
                      variant="secondary"
                      size="md"
                      href="https://github.com/dhanushkumar-amk/TurboLLM/blob/main/benchmarks/results/latest.json"
                      target="_blank"
                      rel="noreferrer"
                      endContent={<ArrowUpRight size={15} />}
                    />
                  </HStack>
                </VStack>
              </ScrollReveal>
            </ParallaxLayer>

            <ParallaxLayer offsetY={-16} className="lg:col-span-7">
              <ScrollReveal delay={0.1}>
                <CraftedCard padding={2}>
                  <List hasDividers density="balanced">
                    {VERIFIERS.map((item) => (
                      <ListItem
                        key={item.script}
                        label={
                          <Text weight="medium" className="font-mono text-sm">
                            {item.script}
                          </Text>
                        }
                        description={
                          <Text type="supporting" color="secondary">
                            {item.desc}
                          </Text>
                        }
                        startContent={
                          <CheckCircle2
                            size={16}
                            className="text-[#4ADE80]"
                          />
                        }
                      />
                    ))}
                  </List>
                </CraftedCard>
              </ScrollReveal>
            </ParallaxLayer>
          </article>
        </section>
        <span aria-hidden="true" className="turbo-hairline-divider absolute inset-x-0 bottom-0" />
      </section>

      <section aria-labelledby="closing-title" className="py-24 md:py-32">
        <section className="mx-auto max-w-[1160px] px-6 md:px-8">
          <ScrollReveal y={26}>
            <CraftedCard
              padding={8}
              elevation="low"
              className="border-[color:var(--color-border-emphasized)]"
            >
              <article className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12">
                <ParallaxLayer offsetY={12} className="lg:col-span-6">
                  <VStack gap={4}>
                    <Text
                      size="base"
                      color="secondary"
                      weight="medium"
                      className="font-mono !text-[12px] tracking-wider"
                    >
                      SELF-HOSTING · VLLM-STYLE SERVE
                    </Text>
                    <Heading
                      id="closing-title"
                      level={2}
                      className="turbo-display-gradient !text-[clamp(2.1rem,3.8vw,2.9rem)] !leading-[1.06] !tracking-[-0.04em]"
                    >
                      Serve it yourself.
                    </Heading>
                    <Text color="secondary" className="max-w-[38ch]">
                      Serve Qwen2.5, Qwen3, Llama, Mistral, Gemma 2, or Phi-3 in one command, then test live in the Playground.
                    </Text>
                    <HStack gap={3} className="pt-2 flex-wrap">
                      <Button
                        label="Open playground"
                        variant="primary"
                        size="lg"
                        href="/playground"
                        endContent={<ArrowUpRight size={17} />}
                        className="shadow-[0_0_20px_-4px_rgba(240,54,3,0.4)]"
                      />
                      <Button
                        label="GitHub"
                        variant="secondary"
                        size="lg"
                        href="https://github.com/dhanushkumar-amk/TurboLLM"
                        target="_blank"
                        rel="noreferrer"
                      />
                    </HStack>
                  </VStack>
                </ParallaxLayer>

                <ParallaxLayer offsetY={-12} className="lg:col-span-6">
                  <VStack gap={3}>
                    <SegmentedControl
                      value={deployMode}
                      onChange={setDeployMode}
                      label="Self-hosting mode"
                      size="sm"
                    >
                      <SegmentedControlItem value="cli" label="turbollm serve" />
                      <SegmentedControlItem value="docker" label="Docker" />
                      <SegmentedControlItem value="client" label="API curl" />
                    </SegmentedControl>
                    <CodeBlock
                      title={activeSnippet.title}
                      language={deployShell}
                      code={activeSnippet.code}
                      hasLineNumbers
                      hasCopyButton
                      width="100%"
                    />
                  </VStack>
                </ParallaxLayer>
              </article>
            </CraftedCard>
          </ScrollReveal>
        </section>
      </section>

      <footer className="relative py-10">
        <span aria-hidden="true" className="turbo-hairline-divider absolute inset-x-0 top-0" />
        <section className="mx-auto flex max-w-[1160px] flex-wrap items-center justify-between gap-4 px-6 md:px-8">
          <HStack gap={2} vAlign="center">
            <TurboLogo size="sm" />
            <Text size="base" color="secondary" className="hidden !text-[13px] sm:inline">
              · Built to understand LLM inference.
            </Text>
          </HStack>

          <HStack gap={5} vAlign="center">
            <Link
              href="https://github.com/dhanushkumar-amk/TurboLLM"
              target="_blank"
              rel="noreferrer"
              color="secondary"
              hasUnderline
            >
              GitHub
            </Link>
            <Button
              label="Back to top"
              variant="ghost"
              size="sm"
              href="#top"
              endContent={<ArrowUp size={14} />}
            />
          </HStack>
        </section>
      </footer>
    </>
  );
}
