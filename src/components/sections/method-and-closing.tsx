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
                      START EXPLORING
                    </Text>
                    <Heading
                      id="closing-title"
                      level={2}
                      className="turbo-display-gradient !text-[clamp(2.1rem,3.8vw,2.9rem)] !leading-[1.06] !tracking-[-0.04em]"
                    >
                      Run it locally.
                    </Heading>
                    <Text color="secondary" className="max-w-[34ch]">
                      Model, cache, scheduler, and server.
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
                        className="shadow-[0_0_20px_-4px_rgba(240,54,3,0.4)]"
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
