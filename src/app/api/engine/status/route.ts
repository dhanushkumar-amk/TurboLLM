import { NextResponse } from "next/server";

const ENGINE_URL = process.env.TURBOLLM_API_URL ?? "http://127.0.0.1:8000";

export async function GET() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1500);

  try {
    const [healthRes, metricsRes] = await Promise.all([
      fetch(`${ENGINE_URL}/health`, { cache: "no-store", signal: controller.signal }),
      fetch(`${ENGINE_URL}/metrics`, { cache: "no-store", signal: controller.signal }),
    ]);

    if (!healthRes.ok) {
      return NextResponse.json({
        connected: false,
        engineUrl: ENGINE_URL,
        error: `Engine returned HTTP ${healthRes.status}`,
      });
    }

    const health = await healthRes.json();
    const metrics = metricsRes.ok ? await metricsRes.json() : null;

    return NextResponse.json({
      connected: true,
      engineUrl: ENGINE_URL,
      health,
      metrics,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unable to reach TurboLLM engine";
    return NextResponse.json({
      connected: false,
      engineUrl: ENGINE_URL,
      error: message,
    });
  } finally {
    clearTimeout(timer);
  }
}
