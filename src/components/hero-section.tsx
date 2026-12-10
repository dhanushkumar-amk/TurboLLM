"use client";

import { motion, useReducedMotion } from "motion/react";
import { ArrowRight, Cpu, Layers3, Terminal } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Button } from "@astryxdesign/core/Button";
import { Code } from "@astryxdesign/core/Code";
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
      className="relative overflow-hidden border-b border-[color:var(--color-border)] py-16 md:py-24"
    >
      <ParallaxLayer
        offsetY={56}
        className="turbo-grid-backdrop pointer-events-none absolute inset-0"
      >
        <span className="sr-only">Architectural coordinate background</span>
      </ParallaxLayer>

      <ParallaxLayer
        offsetY={-28}
        className="turbo-dot-matrix pointer-events-none absolute inset-x-0 top-12 h-[420px]"
      >
        <span className="sr-only">Precision matrix overlay</span>
      </ParallaxLayer>

      <section className="relative z-10 mx-auto max-w-[1200px] px-6 md:px-8">
        <VStack gap={8}>
          <article className="grid grid-cols-1 items-end gap-8 lg:grid-cols-12 lg:gap-12">
            <ParallaxLayer offsetY={16} className="lg:col-span-7">
              <VStack gap={5}>
                <motion.article
                  initial={prefersReduced ? false : { opacity: 0, y: 14 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.5, ease: EASE_OUT_EXPO }}
                >
                  <HStack gap={2} vAlign="center" className="flex-wrap">
                    <Badge label="Qwen2.5-0.5B-Instruct" variant="teal" />
                    <Code color="secondary">rev 7ae5576</Code>
                    <Text size="xsm" color="secondary" className="font-mono">
                      PyTorch · CUDA FP16
                    </Text>
                  </HStack>
                </motion.article>

                <motion.article
                  initial={prefersReduced ? false : { opacity: 0, y: 22 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.62, delay: 0.08, ease: EASE_OUT_EXPO }}
                >
                  <Heading
                    id="hero-title"
                    level={1}
                    className="!text-[clamp(2.85rem,6.5vw,5.35rem)] !leading-[0.98] !tracking-[-0.045em]"
                  >
                    Understand every
                    <br />
                    <span className="text-[color:var(--color-accent)]">token of it.</span>
                  </Heading>
                </motion.article>
              </VStack>
            </ParallaxLayer>

            <ParallaxLayer offsetY={-12} className="lg:col-span-5">
              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.6, delay: 0.16, ease: EASE_OUT_EXPO }}
              >
                <VStack gap={5}>
                  <Text size="lg" color="secondary" className="leading-relaxed">
                    An open PyTorch inference engine built from scratch. Follow every tensor, own
                    the KV-cache budget, and measure real local serving from prompt to stream.
                  </Text>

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
                      label="Explore the engine"
                      variant="secondary"
                      size="lg"
                      href="#runtime"
                    />
                  </HStack>

                  <HStack
                    gap={4}
                    className="border-t border-[color:var(--color-border)] pt-4 flex-wrap"
                  >
                    <HStack gap={1.5} vAlign="center">
                      <Layers3 size={14} className="text-[color:var(--color-icon-accent)]" />
                      <Text size="xsm" color="secondary" className="font-mono">
                        24 layers · 14Q / 2KV
                      </Text>
                    </HStack>
                    <HStack gap={1.5} vAlign="center">
                      <Cpu size={14} className="text-[color:var(--color-icon-accent)]" />
                      <Text size="xsm" color="secondary" className="font-mono">
                        RTX 3050 · 8 GB VRAM
                      </Text>
                    </HStack>
                    <HStack gap={1.5} vAlign="center">
                      <Terminal size={14} className="text-[color:var(--color-icon-accent)]" />
                      <Text size="xsm" color="secondary" className="font-mono">
                        FastAPI + SSE
                      </Text>
                    </HStack>
                  </HStack>
                </VStack>
              </motion.article>
            </ParallaxLayer>
          </article>

          <ParallaxLayer offsetY={-22}>
            <motion.article
              initial={prefersReduced ? false : { opacity: 0, y: 28, scale: 0.985 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.7, delay: 0.22, ease: EASE_OUT_EXPO }}
            >
              <InferenceTrace />
            </motion.article>
          </ParallaxLayer>
        </VStack>
      </section>
    </section>
  );
}
