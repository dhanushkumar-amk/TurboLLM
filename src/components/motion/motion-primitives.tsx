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
import { Card } from "@astryxdesign/core/Card";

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

export function AmbientGlowBeam({ className = "" }: { className?: string }) {
  const prefersReduced = useReducedMotion();

  if (prefersReduced) {
    return (
      <article
        aria-hidden="true"
        className={`turbo-hero-glow pointer-events-none absolute inset-0 ${className}`}
      />
    );
  }

  return (
    <motion.article
      aria-hidden="true"
      className={`turbo-hero-glow pointer-events-none absolute inset-0 ${className}`}
      animate={{ opacity: [0.45, 0.72, 0.45], scale: [0.98, 1.03, 0.98] }}
      transition={{ duration: 8, repeat: Infinity, ease: "easeInOut" }}
    />
  );
}

export function PerspectiveStage3D({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const prefersReduced = useReducedMotion();
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ["start end", "end start"],
  });
  const smoothScroll = useSpring(scrollYProgress, {
    stiffness: 100,
    damping: 26,
    mass: 0.4,
  });

  const scrollRotateX = useTransform(smoothScroll, [0, 0.45, 1], [8, 0, -5]);
  const scrollY = useTransform(smoothScroll, [0, 1], [24, -28]);
  const scrollScale = useTransform(smoothScroll, [0, 0.45, 1], [0.96, 1, 0.98]);

  const pointerRotateX = useMotionValue(0);
  const pointerRotateY = useMotionValue(0);
  const smoothPointerX = useSpring(pointerRotateX, { stiffness: 160, damping: 24 });
  const smoothPointerY = useSpring(pointerRotateY, { stiffness: 160, damping: 24 });

  if (prefersReduced) {
    return <section className={className}>{children}</section>;
  }

  return (
    <motion.section
      ref={ref as React.RefObject<HTMLElement>}
      onPointerMove={(e) => {
        const el = ref.current;
        if (!el || e.pointerType !== "mouse") return;
        const rect = el.getBoundingClientRect();
        const nx = (e.clientX - rect.left) / rect.width - 0.5;
        const ny = (e.clientY - rect.top) / rect.height - 0.5;
        pointerRotateY.set(nx * 3.5);
        pointerRotateX.set(-ny * 2.5);
      }}
      onPointerLeave={() => {
        pointerRotateX.set(0);
        pointerRotateY.set(0);
      }}
      style={{
        transformPerspective: 1300,
        rotateX: scrollRotateX,
        rotateY: smoothPointerY,
        y: scrollY,
        scale: scrollScale,
      }}
      className={className}
    >
      <motion.article style={{ rotateX: smoothPointerX }}>{children}</motion.article>
    </motion.section>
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
  y = 22,
  blur = true,
  className = "",
  as = "article",
}: {
  children: ReactNode;
  delay?: number;
  y?: number;
  blur?: boolean;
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
      initial={{
        opacity: 0,
        y,
        rotateX: 4,
        filter: blur ? "blur(6px)" : "blur(0px)",
      }}
      whileInView={{
        opacity: 1,
        y: 0,
        rotateX: 0,
        filter: "blur(0px)",
      }}
      viewport={{ once: true, amount: 0.14 }}
      transition={{ duration: 0.65, delay, ease: EASE_OUT_EXPO }}
      style={{ transformPerspective: 1000 }}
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
      rotateY.set(nx * 4.5);
      rotateX.set(-ny * 4.5);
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
      whileHover={enableTilt && !prefersReduced ? { y: -4 } : undefined}
      transition={{ duration: 0.24, ease: EASE_OUT_EXPO }}
      style={
        enableTilt && !prefersReduced
          ? {
              transformPerspective: 1000,
              transformStyle: "preserve-3d",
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
