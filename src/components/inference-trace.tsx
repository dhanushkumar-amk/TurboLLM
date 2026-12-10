"use client";

import { useEffect, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";

const steps = [
  { name: "Input", detail: "Tokenize the prompt" },
  { name: "Prefill", detail: "Process the full prompt" },
  { name: "KV cache", detail: "Keep attention state" },
  { name: "Decode", detail: "Generate the next token" },
] as const;

export default function InferenceTrace() {
  const [step, setStep] = useState(3);
  const [playing, setPlaying] = useState(true);

  useEffect(() => {
    if (!playing || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const timer = window.setInterval(() => setStep(current => (current + 1) % steps.length), 2400);
    return () => window.clearInterval(timer);
  }, [playing]);

  return <figure className="product-demo" data-step={step} data-playing={playing} aria-label="Illustration of a prompt moving through TurboLLM inference">
    <header className="demo-top"><figcaption>One request, inside the engine</figcaption><button type="button" onClick={() => setPlaying(value => !value)} aria-label={playing ? "Pause animation" : "Play animation"}>{playing ? <Pause size={14}/> : <Play size={14}/>} {playing ? "Pause" : "Play"}</button></header>
    <section className="demo-prompt" aria-label="Example prompt"><span className="demo-label">Prompt</span><p>What does a KV cache do?</p></section>
    <nav className="demo-flow" aria-label="Inference stages">{steps.map((item, index) => <button type="button" key={item.name} className={step === index ? "selected" : ""} aria-current={step === index ? "step" : undefined} onClick={() => setStep(index)}><span className="demo-index">0{index + 1}</span><strong>{item.name}</strong><small>{item.detail}</small></button>)}</nav>
    <section className="demo-response" aria-label="Illustrative response"><span className="demo-label">Streamed output</span><p><span key={step} className={step === 0 ? "demo-placeholder demo-answer" : "demo-answer"}>{step === 0 ? "Waiting for model execution" : step === 1 ? "A KV cache" : step === 2 ? "A KV cache stores attention keys and values" : "A KV cache stores attention keys and values so each new token can reuse earlier work."}</span><span className="demo-caret" aria-hidden="true"/></p></section>
    <footer className="demo-bottom"><span>Illustrative flow, based on the implemented engine</span><button type="button" onClick={() => { setStep(0); setPlaying(true); }}><RotateCcw size={13}/> Replay</button></footer>
  </figure>;
}
