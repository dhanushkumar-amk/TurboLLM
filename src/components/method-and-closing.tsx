"use client";

import { ArrowUp, ArrowUpRight, CheckCircle2, Zap } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { CodeBlock } from "@astryxdesign/core/CodeBlock";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Link } from "@astryxdesign/core/Link";
import { List, ListItem } from "@astryxdesign/core/List";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import { CraftedCard, ParallaxLayer, ScrollReveal } from "@/components/motion-primitives";

const VERIFIERS = [
  {
    script: "scripts/verify_rms_norm.py",
    desc: "Checks FP32-accumulated RMSNorm output against Qwen2RMSNorm on CUDA.",
  },
  {
    script: "scripts/verify_rope.py",
    desc: "Validates rotary query (14 heads) and key (2 heads) shapes and frequencies.",
  },
  {
    script: "scripts/verify_attention.py",
    desc: "Compares causal grouped-query attention against Hugging Face eager output.",
  },
  {
    script: "scripts/verify_model.py",
    desc: "Verifies full-model forward logits across all 24 decoder layers.",
  },
  {
    script: "scripts/verify_cache.py",
    desc: "Tests contiguous decode cache parity and paged block table allocation.",
  },
  {
    script: "scripts/smoke_server.py",
    desc: "Exercises /health, /v1/chat/completions, and SSE streaming end-to-end.",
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
                  <Text type="label" color="accent" className="font-mono tracking-wider">
                    05 / METHOD &amp; VERIFICATION
                  </Text>
                  <Heading
                    id="method-title"
                    level={2}
                    className="!text-[clamp(2rem,3.8vw,2.9rem)] !leading-[1.08] !tracking-[-0.035em]"
                  >
                    Read the numbers. See the limits.
                  </Heading>
                  <Text color="secondary" className="leading-relaxed">
                    Model revision, workload shapes, hardware environment, and measurement caveats
                    are recorded alongside every benchmark artifact. Correctness comes before speed.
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
            <CraftedCard padding={8} elevation="low">
              <article className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12">
                <ParallaxLayer offsetY={12} className="lg:col-span-6">
                  <VStack gap={4}>
                    <Text type="label" color="accent" className="font-mono tracking-wider">
                      START EXPLORING
                    </Text>
                    <Heading
                      id="closing-title"
                      level={2}
                      className="!text-[clamp(2rem,3.6vw,2.75rem)] !leading-[1.08] !tracking-[-0.035em]"
                    >
                      Run it. Break it down. Make it faster.
                    </Heading>
                    <Text color="secondary" className="max-w-[44ch] leading-relaxed">
                      Follow the model, cache allocator, continuous scheduler, and FastAPI server in
                      one compact PyTorch repository.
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
            <span
              className="grid h-7 w-7 place-items-center rounded-[var(--radius-element)] border border-[color:var(--color-accent)] text-[color:var(--color-accent)]"
              aria-hidden="true"
            >
              <Zap size={13} strokeWidth={2.4} />
            </span>
            <Text weight="semibold">TurboLLM</Text>
            <Text size="xsm" color="secondary" className="hidden sm:inline">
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
