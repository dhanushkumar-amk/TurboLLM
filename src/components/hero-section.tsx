"use client";

import { motion, useReducedMotion } from "motion/react";
import { ArrowRight } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import InferenceTrace from "@/components/inference-trace";
import { ParallaxLayer } from "@/components/motion-primitives";

const EASE_OUT_EXPO: [number, number, number, number] = [0.22, 1, 0.36, 1];

export default function HeroSection() {
  const prefersReduced = useReducedMotion();

  return (
    <section
      id="top"
      aria-labelledby="hero-title"
      className="relative overflow-hidden border-b border-[color:var(--color-border)] py-14 md:py-20 lg:py-24"
    >
      <ParallaxLayer
        offsetY={44}
        className="turbo-grid-backdrop pointer-events-none absolute inset-0"
      >
        <span className="sr-only">Architectural coordinate background</span>
      </ParallaxLayer>

      <section className="relative z-10 mx-auto max-w-[1200px] px-6 md:px-8">
        <article className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12 lg:gap-12">
          <ParallaxLayer offsetY={14} className="lg:col-span-5">
            <VStack gap={6}>
              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, ease: EASE_OUT_EXPO }}
              >
                <HStack gap={2} vAlign="center">
                  <span
                    aria-hidden="true"
                    className="h-2 w-2 rounded-full bg-[color:var(--color-accent)]"
                  />
                  <Text size="xsm" color="secondary" className="font-mono">
                    Qwen2.5-0.5B · FP16 · rev 7ae5576
                  </Text>
                </HStack>
              </motion.article>

              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 18 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.58, delay: 0.06, ease: EASE_OUT_EXPO }}
              >
                <Heading
                  id="hero-title"
                  level={1}
                  className="!text-[clamp(2.75rem,4.5vw,4.25rem)] !leading-[1.02] !tracking-[-0.045em]"
                >
                  Understand
                  <br />
                  every <span className="text-[color:var(--color-accent)]">token.</span>
                </Heading>
              </motion.article>

              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.56, delay: 0.12, ease: EASE_OUT_EXPO }}
              >
                <Text size="lg" color="secondary" className="max-w-[36ch] leading-relaxed">
                  Open PyTorch inference. Follow every tensor, own the KV cache, and measure real
                  local serving.
                </Text>
              </motion.article>

              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.54, delay: 0.18, ease: EASE_OUT_EXPO }}
              >
                <HStack gap={3} vAlign="center" className="flex-wrap">
                  <Button
                    label="Get the code"
                    variant="primary"
                    size="lg"
                    href="https://github.com/dhanushkumar-amk/TurboLLM"
                    target="_blank"
                    rel="noreferrer"
                    endContent={<ArrowRight size={17} />}
                  />
                  <Button
                    label="Explore engine"
                    variant="secondary"
                    size="lg"
                    href="#runtime"
                  />
                </HStack>
              </motion.article>
            </VStack>
          </ParallaxLayer>

          <ParallaxLayer offsetY={-18} className="lg:col-span-7">
            <motion.article
              initial={prefersReduced ? false : { opacity: 0, y: 24, scale: 0.985 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.65, delay: 0.14, ease: EASE_OUT_EXPO }}
              className="rounded-[16px] border border-[color:var(--color-border-emphasized)] bg-[color:var(--color-background-surface)] p-2 shadow-[0_20px_50px_-24px_var(--color-shadow)]"
            >
              <InferenceTrace />
            </motion.article>
          </ParallaxLayer>
        </article>
      </section>
    </section>
  );
}
