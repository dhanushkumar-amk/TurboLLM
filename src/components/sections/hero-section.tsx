"use client";

import { motion, useReducedMotion } from "motion/react";
import { ArrowRight } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { HStack } from "@astryxdesign/core/HStack";
import { Heading } from "@astryxdesign/core/Heading";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";
import InferenceTrace from "@/components/sections/inference-trace";
import {
  AmbientGlowBeam,
  ParallaxLayer,
  PerspectiveStage3D,
} from "@/components/motion/motion-primitives";
import TensorField3D from "@/components/motion/tensor-field-3d";

const EASE_OUT_EXPO: [number, number, number, number] = [0.22, 1, 0.36, 1];

export default function HeroSection() {
  const prefersReduced = useReducedMotion();

  return (
    <section
      id="top"
      aria-labelledby="hero-title"
      className="relative overflow-hidden pt-16 pb-20 md:pt-24 md:pb-28"
    >
      <TensorField3D />
      <AmbientGlowBeam />

      <section className="relative z-10 mx-auto max-w-[1000px] px-6 md:px-8">
        <VStack gap={10} hAlign="center" className="gap-14 md:gap-16">
          <ParallaxLayer offsetY={12} className="w-full">
            <VStack gap={5} hAlign="center" className="text-center">
              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 12, filter: "blur(4px)" }}
                animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                transition={{ duration: 0.5, ease: EASE_OUT_EXPO }}
              >
                <HStack
                  gap={2}
                  vAlign="center"
                  justify="center"
                  className="turbo-pill-glass rounded-full px-3.5 py-1.5"
                >
                  <motion.span
                    aria-hidden="true"
                    animate={
                      prefersReduced
                        ? undefined
                        : { scale: [1, 1.3, 1], opacity: [0.75, 1, 0.75] }
                    }
                    transition={{ duration: 2.6, repeat: Infinity, ease: "easeInOut" }}
                    className="turbo-dot-glow h-1.5 w-1.5 rounded-full bg-[color:var(--color-accent)]"
                  />
                  <Text size="sm" color="secondary" className="font-mono !text-[12px]">
                    Qwen · Llama · Mistral · Gemma · Phi-3
                  </Text>
                </HStack>
              </motion.article>

              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 20, filter: "blur(6px)" }}
                animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                transition={{ duration: 0.62, delay: 0.07, ease: EASE_OUT_EXPO }}
              >
                <Heading
                  id="hero-title"
                  level={1}
                  justify="center"
                  className="turbo-display-gradient !text-[clamp(2.9rem,6vw,4.9rem)] !leading-[1.02] !tracking-[-0.045em]"
                >
                  LLM inference,
                  <br />
                  down to the <span className="text-[color:var(--color-accent)]">tensor.</span>
                </Heading>
              </motion.article>

              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 14, filter: "blur(4px)" }}
                animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                transition={{ duration: 0.56, delay: 0.14, ease: EASE_OUT_EXPO }}
              >
                <Text
                  size="lg"
                  color="secondary"
                  justify="center"
                  className="max-w-[38ch]"
                >
                  7 open-weight families. Inspect every layer. Own the cache.
                </Text>
              </motion.article>

              <motion.article
                initial={prefersReduced ? false : { opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.52, delay: 0.2, ease: EASE_OUT_EXPO }}
                className="pt-2"
              >
                <HStack gap={4} vAlign="center" justify="center" className="flex-wrap">
                  <motion.span
                    whileHover={prefersReduced ? undefined : { scale: 1.03, y: -1 }}
                    whileTap={prefersReduced ? undefined : { scale: 0.98 }}
                  >
                    <Button
                      label="Open playground"
                      variant="primary"
                      size="lg"
                      href="/playground"
                      endContent={<ArrowRight size={17} />}
                      className="shadow-[0_0_20px_-4px_rgba(240,54,3,0.45)]"
                    />
                  </motion.span>
                  <motion.span
                    whileHover={prefersReduced ? undefined : { scale: 1.02, y: -1 }}
                    whileTap={prefersReduced ? undefined : { scale: 0.98 }}
                  >
                    <Button
                      label="Get the code"
                      variant="secondary"
                      size="lg"
                      href="https://github.com/dhanushkumar-amk/TurboLLM"
                      target="_blank"
                      rel="noreferrer"
                    />
                  </motion.span>
                </HStack>
              </motion.article>
            </VStack>
          </ParallaxLayer>

          <PerspectiveStage3D className="mx-auto w-full max-w-[920px]">
            <motion.article
              initial={prefersReduced ? false : { opacity: 0, y: 28, rotateX: 8 }}
              animate={{ opacity: 1, y: 0, rotateX: 0 }}
              transition={{ duration: 0.75, delay: 0.24, ease: EASE_OUT_EXPO }}
              style={{ transformPerspective: 1200 }}
            >
              <InferenceTrace />
            </motion.article>
          </PerspectiveStage3D>
        </VStack>
      </section>
      <span aria-hidden="true" className="turbo-hairline-divider absolute inset-x-0 bottom-0" />
    </section>
  );
}
