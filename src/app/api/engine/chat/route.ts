import { NextRequest, NextResponse } from "next/server";

const ENGINE_URL = process.env.TURBOLLM_API_URL ?? "http://127.0.0.1:8000";

export async function POST(req: NextRequest) {
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ detail: "Invalid JSON request body" }, { status: 400 });
  }

  try {
    const apiKey = process.env.TURBOLLM_API_KEY;
    const upstream = await fetch(`${ENGINE_URL}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      body: JSON.stringify(body),
      signal: req.signal,
    });

    if (!upstream.ok) {
      const text = await upstream.text();
      return new NextResponse(text, {
        status: upstream.status,
        headers: { "Content-Type": upstream.headers.get("content-type") ?? "application/json" },
      });
    }

    const contentType = upstream.headers.get("content-type") ?? "";
    if (contentType.includes("text/event-stream") && upstream.body) {
      return new NextResponse(upstream.body, {
        status: 200,
        headers: {
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache, no-transform",
          Connection: "keep-alive",
        },
      });
    }

    const data = await upstream.json();
    return NextResponse.json(data);
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to reach TurboLLM server";
    return NextResponse.json(
      {
        detail: `Local inference server unreachable at ${ENGINE_URL}: ${message}`,
        hint: "Start the backend with: .venv\\Scripts\\python.exe -m uvicorn turbo_llm.server:app --host 127.0.0.1 --port 8000",
      },
      { status: 503 }
    );
  }
}
