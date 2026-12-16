"use client";

import { ArrowUp, ArrowUpRight, CheckCircle2 } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { CodeBlock } from "@astryxdesign/core/CodeBlock";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Link } from "@astryxdesign/core/Link";
import { List, ListItem } from "@astryxdesign/core/List";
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

const QUICKSTART_CODE = `python -m pip install -r requirements-ml.txt
python scripts/verify_model.py
uvicorn turbo_llm.server:app --host 127.0.0.1 --port 8000
python scripts/benchmark_serving.py`;

export default function MethodAndClosing() {
  return (
    <>
      <section
        id="method"
        aria-labelledby="method-title"
        className="border-b border-[color:var(--color-border)] py-20 md:py-28"
      >
        <section className="mx-auto max-w-[1200px] px-6 md:px-8">
          <article className="grid grid-cols-1 items-start gap-10 lg:grid-cols-12 lg:gap-12">
            <ParallaxLayer offsetY={20} className="lg:col-span-5">
              <ScrollReveal>
                <VStack gap={4}>
                  <Text
                    size="base"
                    color="accent"
                    weight="medium"
                    className="font-mono !text-[12px] tracking-wider"
                  >
                    05 / METHOD
                  </Text>
                  <Heading
                    id="method-title"
                    level={2}
                    className="!text-[clamp(2rem,3.8vw,2.9rem)] !leading-[1.08] !tracking-[-0.035em]"
                  >
                    Verified step by step.
                  </Heading>
                  <Text color="secondary" className="leading-relaxed">
                    Every layer is checked against Hugging Face before benchmarking.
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
                            className="text-[color:var(--color-icon-accent)]"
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
      </section>

      <section aria-labelledby="closing-title" className="py-20 md:py-24">
        <section className="mx-auto max-w-[1200px] px-6 md:px-8">
          <ScrollReveal y={26}>
            <CraftedCard
              padding={8}
              elevation="low"
              className="border-[color:var(--color-border-emphasized)] shadow-[0_0_90px_-34px_rgba(240,54,3,0.3)]"
            >
              <article className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12">
                <ParallaxLayer offsetY={12} className="lg:col-span-6">
                  <VStack gap={4}>
                    <Text
                      size="base"
                      color="accent"
                      weight="medium"
                      className="font-mono !text-[12px] tracking-wider"
                    >
                      START EXPLORING
                    </Text>
                    <Heading
                      id="closing-title"
                      level={2}
                      className="!text-[clamp(2rem,3.6vw,2.75rem)] !leading-[1.08] !tracking-[-0.035em]"
                    >
                      Run it locally.
                    </Heading>
                    <Text color="secondary" className="max-w-[38ch]">
                      Model, KV cache, scheduler, and FastAPI server in one small repo.
                    </Text>
                    <HStack gap={3} className="pt-2 flex-wrap">
                      <Button
                        label="Explore TurboLLM on GitHub"
                        variant="primary"
                        size="lg"
                        href="https://github.com/dhanushkumar-amk/TurboLLM"
                        target="_blank"
                        rel="noreferrer"
                        endContent={<ArrowUpRight size={17} />}
                        className="shadow-[0_0_28px_-4px_rgba(240,54,3,0.55)]"
                      />
                    </HStack>
                  </VStack>
                </ParallaxLayer>

                <ParallaxLayer offsetY={-12} className="lg:col-span-6">
                  <CodeBlock
                    title="Local setup & server"
                    language="bash"
                    code={QUICKSTART_CODE}
                    hasLineNumbers
                    hasCopyButton
                    width="100%"
                  />
                </ParallaxLayer>
              </article>
            </CraftedCard>
          </ScrollReveal>
        </section>
      </section>

      <footer className="border-t border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] py-8">
        <section className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-4 px-6 md:px-8">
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
