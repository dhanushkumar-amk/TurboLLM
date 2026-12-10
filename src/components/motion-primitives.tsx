"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  animate,
  motion,
  useInView,
  useMotionValue,
  useReducedMotion,
  useScroll,
  useSpring,
  useTransform,
} from "motion/react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { Card } from "@astryxdesign/core/Card";

if (typeof window !== "undefined") {
  gsap.registerPlugin(ScrollTrigger);
}

const EASE_OUT_EXPO: [number, number, number, number] = [0.22, 1, 0.36, 1];

export function ScrollProgressRail() {
  const prefersReduced = useReducedMotion();
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, {
    stiffness: 180,
    damping: 30,
    restDelta: 0.001,
  });

  if (prefersReduced) return null;

  return (
    <motion.aside
      aria-hidden="true"
      className="fixed inset-x-0 top-0 z-50 h-[2px] origin-left pointer-events-none"
      style={{
        scaleX,
        backgroundColor: "var(--color-accent)",
      }}
    />
  );
}

export function ParallaxLayer({
  children,
  offsetY = 48,
  offsetX = 0,
  scaleRange,
  className = "",
}: {
  children: ReactNode;
  offsetY?: number;
  offsetX?: number;
  scaleRange?: [number, number];
  className?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const prefersReduced = useReducedMotion();
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ["start end", "end start"],
  });
  const smooth = useSpring(scrollYProgress, {
    stiffness: 110,
    damping: 26,
    mass: 0.35,
  });

  const y = useTransform(smooth, [0, 1], [offsetY, -offsetY]);
  const x = useTransform(smooth, [0, 1], [offsetX, -offsetX]);
  const scale = useTransform(
    smooth,
    [0, 1],
    scaleRange ?? [1, 1],
  );

  if (prefersReduced) {
    return <section className={className}>{children}</section>;
  }

  return (
    <motion.section
      ref={ref as React.RefObject<HTMLElement>}
      className={className}
      style={{ y, x, scale: scaleRange ? scale : undefined }}
    >
      {children}
    </motion.section>
  );
}

export function ScrollReveal({
  children,
  delay = 0,
  y = 24,
  className = "",
  as = "article",
}: {
  children: ReactNode;
  delay?: number;
  y?: number;
  className?: string;
  as?: "article" | "section" | "li";
}) {
  const prefersReduced = useReducedMotion();
  const Component =
    as === "section"
      ? motion.section
      : as === "li"
        ? motion.li
        : motion.article;

  if (prefersReduced) {
    if (as === "section") return <section className={className}>{children}</section>;
    if (as === "li") return <li className={className}>{children}</li>;
    return <article className={className}>{children}</article>;
  }

  return (
    <Component
      className={className}
      initial={{ opacity: 0, y }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.14 }}
      transition={{ duration: 0.62, delay, ease: EASE_OUT_EXPO }}
    >
      {children}
    </Component>
  );
}

export function CraftedCard({
  children,
  className = "",
  padding = 6,
  variant = "default",
  elevation = "none",
  enableTilt = false,
}: {
  children: ReactNode;
  className?: string;
  padding?: 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 5 | 6 | 8 | 10;
  variant?: "default" | "transparent" | "muted";
  elevation?: "none" | "low" | "med" | "high";
  enableTilt?: boolean;
}) {
  const cardRef = useRef<HTMLDivElement>(null);
  const prefersReduced = useReducedMotion();
  const rotateX = useMotionValue(0);
  const rotateY = useMotionValue(0);
  const smoothRotateX = useSpring(rotateX, { stiffness: 220, damping: 24 });
  const smoothRotateY = useSpring(rotateY, { stiffness: 220, damping: 24 });

  const handlePointerMove = (event: React.PointerEvent<HTMLElement>) => {
    const el = cardRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    el.style.setProperty("--mx", `${px}px`);
    el.style.setProperty("--my", `${py}px`);

    if (enableTilt && !prefersReduced && event.pointerType === "mouse") {
      const nx = (px / rect.width - 0.5) * 2;
      const ny = (py / rect.height - 0.5) * 2;
      rotateY.set(nx * 2.4);
      rotateX.set(-ny * 2.4);
    }
  };

  const handlePointerLeave = () => {
    rotateX.set(0);
    rotateY.set(0);
  };

  return (
    <motion.article
      ref={cardRef as React.RefObject<HTMLElement>}
      onPointerMove={handlePointerMove}
      onPointerLeave={handlePointerLeave}
      style={
        enableTilt && !prefersReduced
          ? {
              transformPerspective: 1100,
              rotateX: smoothRotateX,
              rotateY: smoothRotateY,
            }
          : undefined
      }
      className="h-full"
    >
      <Card
        variant={variant}
        padding={padding}
        elevation={elevation}
        className={`crafted-card h-full overflow-hidden ${className}`}
      >
        {children}
      </Card>
    </motion.article>
  );
}

export function CountUpMetric({
  value,
  decimals = 0,
  suffix = "",
  prefix = "",
}: {
  value: number;
  decimals?: number;
  suffix?: string;
  prefix?: string;
}) {
  const ref = useRef<HTMLElement>(null);
  const isInView = useInView(ref, { once: true, amount: 0.4 });
  const prefersReduced = useReducedMotion();
  const formattedTarget =
    decimals === 0 ? Math.round(value).toLocaleString() : value.toFixed(decimals);
  const [display, setDisplay] = useState(formattedTarget);

  useEffect(() => {
    if (!isInView || prefersReduced) return;
    const controls = animate(0, value, {
      duration: 1.05,
      ease: EASE_OUT_EXPO,
      onUpdate: (latest) => {
        setDisplay(
          decimals === 0
            ? Math.round(latest).toLocaleString()
            : latest.toFixed(decimals),
        );
      },
    });
    return () => controls.stop();
  }, [isInView, prefersReduced, value, decimals]);

  return (
    <strong ref={ref as React.RefObject<HTMLElement>} className="tabular-nums">
      {prefix}
      {prefersReduced ? formattedTarget : isInView ? display : "0"}
      {suffix}
    </strong>
  );
}

export function GsapParallaxBand({
  children,
  className = "",
  shiftX = -40,
}: {
  children: ReactNode;
  className?: string;
  shiftX?: number;
}) {
  const containerRef = useRef<HTMLElement>(null);
  const trackRef = useRef<HTMLElement>(null);

  useEffect(() => {
    const container = containerRef.current;
    const track = trackRef.current;
    if (!container || !track) return;

    const mm = gsap.matchMedia();
    mm.add("(prefers-reduced-motion: no-preference)", () => {
      const ctx = gsap.context(() => {
        gsap.fromTo(
          track,
          { x: -shiftX },
          {
            x: shiftX,
            ease: "none",
            scrollTrigger: {
              trigger: container,
              start: "top bottom",
              end: "bottom top",
              scrub: 0.65,
            },
          },
        );
      }, container);
      return () => ctx.revert();
    });

    return () => mm.revert();
  }, [shiftX]);

  return (
    <section ref={containerRef} className={`overflow-x-clip ${className}`}>
      <article ref={trackRef}>{children}</article>
    </section>
  );
}
