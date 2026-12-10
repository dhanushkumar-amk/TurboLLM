"use client";

import { useState } from "react";
import { motion, useMotionValueEvent, useScroll } from "motion/react";
import { ArrowUpRight, Menu, X, Zap } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { HStack } from "@astryxdesign/core/HStack";
import { Link } from "@astryxdesign/core/Link";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";

const NAV_ITEMS = [
  { href: "#runtime", label: "Engine" },
  { href: "#pipeline", label: "Pipeline" },
  { href: "#memory-lab", label: "Memory lab" },
  { href: "#benchmark", label: "Benchmarks" },
  { href: "#method", label: "Method" },
] as const;

export default function SiteHeader() {
  const { scrollY } = useScroll();
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  useMotionValueEvent(scrollY, "change", (latest) => {
    const next = latest > 24;
    if (next !== scrolled) setScrolled(next);
  });

  return (
    <motion.header
      className={`sticky top-0 z-40 transition-colors duration-200 ${
        scrolled
          ? "border-b border-[color:var(--color-border)] bg-[color:var(--color-overlay)] backdrop-blur-xl"
          : "border-b border-transparent bg-transparent"
      }`}
      initial={{ y: -12, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
    >
      <section className="mx-auto flex h-16 max-w-[1200px] items-center justify-between gap-6 px-6 md:h-20 md:px-8">
        <Link
          href="#top"
          hasUnderline={false}
          className="inline-flex items-center gap-2.5 no-underline"
        >
          <span
            className="grid h-8 w-8 place-items-center rounded-[var(--radius-element)] border border-[color:var(--color-accent)] bg-[color:var(--color-accent-muted)] text-[color:var(--color-accent)]"
            aria-hidden="true"
          >
            <Zap size={16} strokeWidth={2.2} />
          </span>
          <Text weight="semibold" size="lg" className="tracking-tight text-[color:var(--color-text-primary)]">
            TurboLLM
          </Text>
        </Link>

        <nav aria-label="Primary navigation" className="hidden items-center gap-7 md:flex">
          {NAV_ITEMS.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              hasUnderline={false}
              color="secondary"
              className="text-sm transition-colors hover:text-[color:var(--color-text-primary)]"
            >
              {item.label}
            </Link>
          ))}
        </nav>

        <HStack gap={2} vAlign="center">
          <Button
            label="Explore code"
            variant="secondary"
            size="sm"
            href="https://github.com/dhanushkumar-amk/TurboLLM"
            target="_blank"
            rel="noreferrer"
            endContent={<ArrowUpRight size={14} />}
            className="hidden sm:inline-flex"
          />
          <Button
            label={mobileOpen ? "Close menu" : "Open menu"}
            variant="ghost"
            size="sm"
            isIconOnly
            icon={mobileOpen ? <X size={18} /> : <Menu size={18} />}
            onClick={() => setMobileOpen((open) => !open)}
            className="md:hidden"
          />
        </HStack>
      </section>

      {mobileOpen && (
        <section className="border-t border-[color:var(--color-border)] bg-[color:var(--color-background-surface)] px-6 py-4 md:hidden">
          <VStack gap={3}>
            {NAV_ITEMS.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                hasUnderline={false}
                color="secondary"
                onClick={() => setMobileOpen(false)}
              >
                {item.label}
              </Link>
            ))}
            <Button
              label="Explore code on GitHub"
              variant="primary"
              size="sm"
              href="https://github.com/dhanushkumar-amk/TurboLLM"
              target="_blank"
              rel="noreferrer"
              endContent={<ArrowUpRight size={14} />}
              onClick={() => setMobileOpen(false)}
            />
          </VStack>
        </section>
      )}
    </motion.header>
  );
}
