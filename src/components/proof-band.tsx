"use client";

import { Grid } from "@astryxdesign/core/Grid";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import { CountUpMetric, ScrollReveal } from "@/components/motion-primitives";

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
      className="border-b border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] py-8"
    >
      <section className="mx-auto max-w-[1200px] px-6 md:px-8">
        <Grid columns={{ minWidth: 200, max: 4 }} gap={5}>
          {FACTS.map((fact, idx) => (
            <ScrollReveal key={fact.label} delay={idx * 0.06} y={14}>
              <VStack
                gap={1}
                className="border-l border-[color:var(--color-border)] pl-4"
              >
                <Text
                  size="2xl"
                  weight="semibold"
                  className="font-mono tracking-tight text-[color:var(--color-text-primary)]"
                >
                  <CountUpMetric value={fact.value} suffix={fact.suffix} />
                </Text>
                <Text size="xsm" color="secondary">
                  {fact.label}
                </Text>
              </VStack>
            </ScrollReveal>
          ))}
        </Grid>
      </section>
    </section>
  );
}
