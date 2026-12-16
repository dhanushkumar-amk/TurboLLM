"use client";

import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import { CountUpMetric, ScrollReveal } from "@/components/motion/motion-primitives";

const FACTS = [
  { value: 24, suffix: "", label: "Decoder layers" },
  { value: 14, suffix: " / 2", label: "Query / KV heads (GQA)" },
  { value: 896, suffix: "", label: "Hidden model width" },
  { value: 151936, suffix: "", label: "Vocabulary logits" },
] as const;

export default function ProofBand() {
  return (
    <section
      aria-label="Model architecture baseline"
      className="relative py-8 md:py-10"
    >
      <section className="mx-auto max-w-[1160px] px-6 md:px-8">
        <article className="grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-[color:var(--color-border)] bg-[color:var(--color-border)] shadow-[inset_0_1px_0_rgba(255,255,255,0.05)] sm:grid-cols-4">
          {FACTS.map((fact, idx) => (
            <ScrollReveal
              key={fact.label}
              delay={idx * 0.05}
              y={10}
              className="bg-[color:var(--color-background-surface)]"
            >
              <VStack gap={1} className="px-5 py-6 sm:px-6">
                <Text
                  size="2xl"
                  weight="semibold"
                  className="font-mono tracking-tight tabular-nums text-[color:var(--color-text-primary)]"
                >
                  <CountUpMetric value={fact.value} suffix={fact.suffix} />
                </Text>
                <Text size="base" color="secondary" className="!text-[13px]">
                  {fact.label}
                </Text>
              </VStack>
            </ScrollReveal>
          ))}
        </article>
      </section>
    </section>
  );
}
