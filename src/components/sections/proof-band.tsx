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
      className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)]"
    >
      <section className="mx-auto max-w-[1200px] px-6 md:px-8">
        <article className="grid grid-cols-2 divide-y divide-[color:var(--color-border)] sm:grid-cols-4 sm:divide-x sm:divide-y-0">
          {FACTS.map((fact, idx) => (
            <ScrollReveal key={fact.label} delay={idx * 0.05} y={10}>
              <VStack gap={1} className="px-4 py-7 sm:px-6 first:pl-0">
                <Text
                  size="2xl"
                  weight="semibold"
                  className="font-mono tracking-tight text-[color:var(--color-text-primary)]"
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
