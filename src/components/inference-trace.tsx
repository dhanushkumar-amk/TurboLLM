"use client";

import { useEffect, useState } from "react";
import { Pause, Play } from "lucide-react";

const stages = [
  { name: "Prompt", detail: "Tokens enter the model", code: "[ 15496, 374, 264, 3480 ]" },
  { name: "Prefill", detail: "Attention runs across the prompt", code: "Q × Kᵀ → softmax → V" },
  { name: "KV cache", detail: "Keys and values stay in memory", code: "K₀…ₙ  |  V₀…ₙ" },
  { name: "Decode", detail: "One new token joins the sequence", code: "tₙ₊₁ ← sample(logits)" },
] as const;

export default function InferenceTrace() {
  const [active, setActive] = useState(0);
  const [playing, setPlaying] = useState(true);

  useEffect(() => {
    const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (preference.matches || !playing) return;
    const interval = window.setInterval(() => setActive(value => (value + 1) % stages.length), 2200);
    return () => window.clearInterval(interval);
  }, [playing]);

  return <figure className={`trace-visual${playing ? " is-playing" : ""}`} data-stage={active} aria-label="Interactive diagram of prompt, prefill, KV cache, and decode">
    <header className="trace-header"><figcaption>Inference trace <span>Illustrative sequence</span></figcaption><button type="button" className="trace-control" aria-label={playing ? "Pause animation" : "Play animation"} onClick={() => setPlaying(value => !value)}>{playing ? <Pause size={15}/> : <Play size={15}/>}<span>{playing ? "Pause" : "Play"}</span></button></header>
    <section className="trace-stage" aria-label={stages[active].name}>
      <span className="trace-axis trace-axis-top">model / Qwen2.5-0.5B</span>
      <span className="trace-orbit trace-orbit-one" aria-hidden="true"/>
      <span className="trace-orbit trace-orbit-two" aria-hidden="true"/>
      <span className="trace-orbit trace-orbit-three" aria-hidden="true"/>
      <span className="trace-core" aria-hidden="true"><span className="trace-core-inner"/></span>
      <span className="trace-axis trace-axis-bottom">{stages[active].code}</span>
    </section>
    <nav className="trace-steps" aria-label="Inference stages">{stages.map((stage, index) => <button type="button" key={stage.name} className={active === index ? "is-active" : ""} onClick={() => setActive(index)} aria-current={active === index ? "step" : undefined}><span>0{index + 1}</span><strong>{stage.name}</strong></button>)}</nav>
    <p className="trace-description"><span>{stages[active].name}</span>{stages[active].detail}</p>
  </figure>;
}
