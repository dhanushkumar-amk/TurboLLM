import fs from "node:fs/promises";
import path from "node:path";
import { ArrowRight, ArrowUpRight, Layers3, Radio, Timer, Zap } from "lucide-react";
import HomeBenchmarkCharts from "@/components/home-benchmark-charts";
import InferenceTrace from "@/components/inference-trace";
import type { BenchmarkReport } from "@/lib/benchmark-types";
import "./home-v2.css";

export const instant = false;

async function getReport(): Promise<BenchmarkReport | null> {
  try {
    const file = path.join(process.cwd(), "benchmarks", "results", "latest.json");
    return JSON.parse(await fs.readFile(file, "utf8")) as BenchmarkReport;
  } catch { return null; }
}

export default async function Home() {
  const report = await getReport();
  const runs = report?.runs?.filter(run => run.engine === "TurboLLM") ?? [];
  const latest = runs.find(run => run.concurrency === 1) ?? runs[0];
  const ttft = latest?.summary.ttft_ms?.p50;
  const throughput = latest?.summary.output_tokens_per_sec;

  return <main className="turbo-page">
    <header className="site-header shell">
      <a className="wordmark" href="#top" aria-label="TurboLLM home"><span className="wordmark-mark"><Zap size={16} strokeWidth={2.6}/></span>TurboLLM</a>
      <nav aria-label="Primary navigation"><a href="#runtime">The engine</a><a href="#benchmark">Benchmarks</a><a href="#method">Method</a></nav>
      <a className="header-link" href="https://github.com/dhanushkumar-amk/TurboLLM" target="_blank" rel="noreferrer">Explore the code <ArrowUpRight size={15}/></a>
    </header>

    <section className="hero shell" id="top" aria-labelledby="hero-title">
      <article className="hero-copy">
        <h1 id="hero-title">Inference you can <span>actually see.</span></h1>
        <p className="hero-description">A compact PyTorch engine that makes every step from prompt to token clear, measurable, and open.</p>
        <nav className="hero-actions" aria-label="Explore TurboLLM"><a className="action-primary" href="https://github.com/dhanushkumar-amk/TurboLLM" target="_blank" rel="noreferrer">Get the code <ArrowRight size={18}/></a><a className="action-secondary" href="#runtime">Explore the engine</a></nav>
      </article>
      <InferenceTrace />
    </section>

    <section className="proof-band" aria-label="Project facts"><ul className="shell proof-list"><li><strong>24</strong><span>decoder layers</span></li><li><strong>14 / 2</strong><span>query / KV heads</span></li><li><strong>0.5B</strong><span>Qwen baseline</span></li><li><strong>FP16</strong><span>local CUDA runs</span></li></ul></section>

    <section className="runtime-section shell" id="runtime" aria-labelledby="runtime-title"><header className="section-intro"><p className="section-number">01 / Runtime</p><h2 id="runtime-title">The engine is the explanation.</h2></header><ol className="runtime-steps"><li><span>01</span><Timer size={22}/><h3>Execute the model</h3><p>Verify pinned Qwen logits against Hugging Face.</p></li><li><span>02</span><Layers3 size={22}/><h3>Own the memory</h3><p>Prefill, decode, and track KV cache allocation.</p></li><li><span>03</span><Radio size={22}/><h3>Serve real requests</h3><p>Stream tokens and batch concurrent requests.</p></li></ol></section>

    <section className="benchmark-section" id="benchmark" aria-labelledby="benchmark-title"><article className="shell"><header className="section-intro benchmark-intro"><p className="section-number">02 / Benchmarks</p><h2 id="benchmark-title">Measured on a real machine.</h2><p>Local endpoint measurements from the recorded RTX 3050 run. Explore latency and throughput without invented comparisons.</p></header>{report && runs.length ? <><section className="benchmark-summary" aria-label="Latest benchmark snapshot"><p><span>Median time to first token</span><strong>{typeof ttft === "number" ? `${ttft.toFixed(0)} ms` : "Unavailable"}</strong></p><p><span>Output throughput</span><strong>{typeof throughput === "number" ? `${throughput.toFixed(1)} tok/s` : "Unavailable"}</strong></p><p><span>Recorded workloads</span><strong>{report.workload.workloads?.length ?? 0}</strong></p></section><HomeBenchmarkCharts runs={runs}/><p className="benchmark-disclaimer">Preliminary local run. The report includes three measured requests per workload and load level; TPOT is estimated from streamed output. GPU, bandwidth, and cache telemetry were not collected.</p></> : <p className="benchmark-empty">No run has been recorded yet. Start the local server and run <code>scripts/benchmark_serving.py</code> to populate this section.</p>}</article></section>

    <section className="method-section shell" id="method" aria-labelledby="method-title"><article><p className="section-number">03 / Method</p><h2 id="method-title">Read the numbers. See the limits.</h2></article><article><p>The model revision, workload, environment, and caveats are recorded alongside each result. TurboLLM is a learning engine, and the current benchmarks are short local samples.</p><a href="/benchmark">Open benchmark details <ArrowUpRight size={16}/></a></article></section>

    <section className="closing-section shell" aria-labelledby="closing-title"><article><p className="section-number">Start exploring</p><h2 id="closing-title">Run it. Break it down. Make it faster.</h2><p>Follow the model, cache, scheduler, and serving code in one small project.</p><a className="action-primary" href="https://github.com/dhanushkumar-amk/TurboLLM" target="_blank" rel="noreferrer">Explore TurboLLM on GitHub <ArrowUpRight size={17}/></a></article><pre aria-label="Start the local API"><code>python -m pip install -r requirements-ml.txt{"\n"}uvicorn turbo_llm.server:app --port 8000</code></pre></section>

    <footer className="site-footer shell"><a className="wordmark" href="#top"><span className="wordmark-mark"><Zap size={14}/></span>TurboLLM</a><p>Built to understand inference.</p><a href="#top">Back to top ↑</a></footer>
  </main>;
}
