"use client";

import { motion, useReducedMotion } from "motion/react";
import { ArrowRight } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import InferenceTrace from "@/components/sections/inference-trace";
import { ParallaxLayer } from "@/components/motion/motion-primitives";

const EASE_OUT_EXPO: [number, number, number, number] = [0.22, 1, 0.36, 1];

export default function HeroSection() {
  const prefersReduced = useReducedMotion();

  return (
    <section
      id="top"
      aria-labelledby="hero-title"
      className="relative overflow-hidden border-b border-[color:var(--color-border)] pt-20 pb-24 md:pt-28 md:pb-32"
    >
      <ParallaxLayer
        offsetY={40}
        className="turbo-grid-backdrop pointer-events-none absolute inset-0"
      >
        <span className="sr-only">Architectural coordinate background</span>
      </ParallaxLayer>

      <section className="relative z-10 mx-auto max-w-[1000px] px-6 md:px-8">
        <VStack gap={10} hAlign="center" className="gap-14 md:gap-16">
          <ParallaxLayer offsetY={10} className="w-full">
            <VStack gap={6} hAlign="center" className="text-center">
              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, ease: EASE_OUT_EXPO }}
              >
                <HStack gap={2} vAlign="center" justify="center">
                  <span
                    aria-hidden="true"
                    className="h-2 w-2 rounded-full bg-[color:var(--color-accent)]"
                  />
                  <Text size="sm" color="secondary" className="font-mono">
                    Qwen2.5-0.5B-Instruct · PyTorch CUDA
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
                  justify="center"
                  className="!text-[clamp(2.75rem,5.4vw,4.5rem)] !leading-[1.06] !tracking-[-0.04em]"
                >
                  LLM inference,
                  <br />
                  down to the <span className="text-[color:var(--color-accent)]">tensor.</span>
                </Heading>
              </motion.article>

              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.56, delay: 0.12, ease: EASE_OUT_EXPO }}
              >
                <Text
                  size="lg"
                  color="secondary"
                  justify="center"
                  className="max-w-[44ch] leading-[1.65]"
                >
                  Inspect every layer from prompt to stream, budget KV-cache memory, and measure
                  real local serving.
                </Text>
              </motion.article>

              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.54, delay: 0.18, ease: EASE_OUT_EXPO }}
                className="pt-2"
              >
                <HStack gap={4} vAlign="center" justify="center" className="flex-wrap">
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

          <ParallaxLayer offsetY={-12} className="mx-auto w-full max-w-[880px]">
            <motion.article
              initial={prefersReduced ? false : { opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6, delay: 0.22, ease: EASE_OUT_EXPO }}
            >
              <InferenceTrace />
            </motion.article>
          </ParallaxLayer>
        </VStack>
      </section>
    </section>
  );
}
