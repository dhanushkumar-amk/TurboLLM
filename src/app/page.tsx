import fs from "node:fs/promises";
import path from "node:path";
import SiteHeader from "@/components/brand/site-header";
import { ScrollProgressRail } from "@/components/motion/motion-primitives";
import BenchmarkSection from "@/components/sections/benchmark-section";
import HeroSection from "@/components/sections/hero-section";
import MethodAndClosing from "@/components/sections/method-and-closing";
import PipelineAndLab from "@/components/sections/pipeline-and-lab";
import ProofBand from "@/components/sections/proof-band";
import RuntimeSection from "@/components/sections/runtime-section";
import type { BenchmarkReport } from "@/lib/benchmark-types";

export const instant = false;

async function getReport(): Promise<BenchmarkReport | null> {
  try {
    const file = path.join(process.cwd(), "benchmarks", "results", "latest.json");
    return JSON.parse(await fs.readFile(file, "utf8")) as BenchmarkReport;
  } catch {
    return null;
  }
}

export default async function Home() {
  const report = await getReport();
  const runs = report?.runs?.filter((run) => run.engine === "TurboLLM") ?? [];
  const latest = runs.find((run) => run.concurrency === 1) ?? runs[0];

  return (
    <main className="min-h-screen bg-[color:var(--color-background-body)] text-[color:var(--color-text-primary)]">
      <ScrollProgressRail />
      <SiteHeader />
      <HeroSection />
      <ProofBand />
      <RuntimeSection />
      <PipelineAndLab />
      <BenchmarkSection
        report={report}
        runs={runs}
        gpuName={report?.hardware?.gpu ?? null}
        ttftP50={latest?.summary.ttft_ms?.p50 ?? null}
        tpotP50={latest?.summary.tpot_ms?.p50 ?? null}
        throughput={latest?.summary.output_tokens_per_sec ?? null}
        workloadCount={report?.workload.workloads?.length ?? 0}
      />
      <MethodAndClosing />
    </main>
  );
}
