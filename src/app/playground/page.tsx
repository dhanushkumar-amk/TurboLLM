import SiteHeader from "@/components/brand/site-header";
import { ScrollProgressRail } from "@/components/motion/motion-primitives";
import InferencePlayground from "@/components/playground/inference-playground";

export const metadata = {
  title: "TurboLLM Playground — Live Local Inference",
  description: "Stream tokens and measure TTFT, TPOT, and KV cache usage against the local TurboLLM FastAPI server.",
};

export default function PlaygroundPage() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-[color:var(--color-background-body)] text-[color:var(--color-text-primary)]">
      <ScrollProgressRail />
      <SiteHeader />
      <InferencePlayground />
    </main>
  );
}
