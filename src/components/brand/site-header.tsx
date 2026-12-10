"use client";

import { useState } from "react";
import { motion, useMotionValueEvent, useScroll } from "motion/react";
import { ArrowUpRight, Menu, X } from "lucide-react";
import { Button } from "@astryxdesign/core/Button";
import { HStack } from "@astryxdesign/core/HStack";
import { Link } from "@astryxdesign/core/Link";
import { VStack } from "@astryxdesign/core/VStack";
import { TurboLogo } from "@/components/brand/turbo-logo";

const NAV_ITEMS = [
  { href: "#runtime", label: "Engine" },
  { href: "#pipeline", label: "Pipeline" },
  { href: "#memory-lab", label: "Memory" },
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
      className={`sticky top-0 z-40 transition-all duration-200 ${
        scrolled ? "px-4 pt-3 md:px-6" : "border-b border-[color:var(--color-border)] bg-[color:var(--color-background-body)]"
      }`}
      initial={{ y: -10, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
    >
      <section
        className={`mx-auto flex items-center justify-between gap-4 transition-all duration-200 ${
          scrolled
            ? "h-14 max-w-[1160px] rounded-full border border-[color:var(--color-border-emphasized)] bg-[color:var(--color-overlay)] px-5 shadow-[0_10px_30px_-14px_var(--color-shadow)] backdrop-blur-xl"
            : "h-16 max-w-[1200px] px-6 md:px-8"
        }`}
      >
        <a href="#top" className="inline-flex shrink-0 items-center no-underline">
          <TurboLogo />
        </a>

        <nav
          aria-label="Primary navigation"
          className="hidden items-center gap-1 rounded-full border border-[color:var(--color-border)] bg-[color:var(--color-background-muted)] px-1.5 py-1 md:flex"
        >
          {NAV_ITEMS.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              hasUnderline={false}
              color="secondary"
              size="sm"
              className="rounded-full px-3.5 py-1.5 transition-colors hover:bg-[color:var(--color-background-card)] hover:text-[color:var(--color-text-primary)]"
            >
              {item.label}
            </Link>
          ))}
        </nav>

        <HStack gap={2} vAlign="center" className="shrink-0">
          <Button
            label="GitHub"
            variant="primary"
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
        <section className="mx-auto mt-2 max-w-[1160px] rounded-[var(--radius-container)] border border-[color:var(--color-border)] bg-[color:var(--color-background-card)] px-6 py-4 shadow-lg md:hidden">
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
              label="Explore on GitHub"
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
