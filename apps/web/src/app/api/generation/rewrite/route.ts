const backendBaseUrl = () =>
  (process.env.FASTAPI_BASE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

function publicError(status: number): string {
  if (status === 422) return "Check the draft and sample details, then try again.";
  if (status === 429) return "Generation is temporarily rate limited. Please wait and try again.";
  if (status === 504) return "The rewrite took too long. Please try again.";
  if (status === 502 || status === 503) {
    return "The writing service is temporarily unavailable. Please try again shortly.";
  }
  return "The rewrite could not be completed. Please try again.";
}

export async function POST(request: Request) {
  let payload: unknown;
  try {
    payload = await request.json();
  } catch {
    return Response.json({ error: "The request body must be valid JSON." }, { status: 400 });
  }

  try {
    const upstream = await fetch(`${backendBaseUrl()}/api/v1/generation/rewrite`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(payload),
      cache: "no-store",
      signal: AbortSignal.timeout(70_000),
    });

    if (!upstream.ok) {
      return Response.json({ error: publicError(upstream.status) }, { status: upstream.status });
    }

    const response = await upstream.json();
    return Response.json(response, { status: upstream.status });
  } catch {
    return Response.json(
      { error: "Could not connect to the writing service. Check that the API is running." },
      { status: 502 },
    );
  }
}
