"use client";

import { useRef, useState } from "react";

const MAX_SAMPLES = 10;
const MAX_SAMPLE_CHARACTERS = 100_000;
const MAX_DRAFT_CHARACTERS = 20_000;

type WritingSample = {
  id: number;
  text: string;
  language: string;
  context: string;
};

type GenerationWarning = {
  code: string;
  message: string;
};

type RewriteResponse = {
  rewritten_text: string;
  profile_readiness: "insufficient" | "provisional" | "supported";
  profile_readiness_reason?: string | null;
  model: string;
  warnings: GenerationWarning[];
};

type ApiError = { error?: string };

function readinessLabel(readiness: RewriteResponse["profile_readiness"]) {
  if (readiness === "supported") return "Profile supported";
  if (readiness === "provisional") return "Provisional profile";
  return "Insufficient profile";
}

export default function WritingWorkspace() {
  const [samples, setSamples] = useState<WritingSample[]>([]);
  const [draft, setDraft] = useState("");
  const [result, setResult] = useState<RewriteResponse | null>(null);
  const [error, setError] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [copyMessage, setCopyMessage] = useState("");
  const [nextId, setNextId] = useState(1);
  const submitting = useRef(false);

  function addSample() {
    if (samples.length >= MAX_SAMPLES) return;
    setSamples((current) => [
      ...current,
      { id: nextId, text: "", language: "", context: "" },
    ]);
    setNextId((current) => current + 1);
  }

  function updateSample(id: number, field: "text" | "language" | "context", value: string) {
    setSamples((current) =>
      current.map((sample) => (sample.id === id ? { ...sample, [field]: value } : sample)),
    );
  }

  function removeSample(id: number) {
    setSamples((current) => current.filter((sample) => sample.id !== id));
  }

  async function rewrite() {
    if (submitting.current || !draft.trim()) return;
    submitting.current = true;
    setIsGenerating(true);
    setError("");
    setResult(null);
    setCopyMessage("");

    const requestSamples = samples.length > 0
      ? samples
      : [{ text: "", language: "", context: "" }];
    const payload = {
      draft,
      samples: requestSamples.map((sample) => ({
        text: sample.text,
        ...(sample.language.trim() ? { language: sample.language.trim() } : {}),
        ...(sample.context.trim() ? { context: sample.context.trim() } : {}),
      })),
    };

    try {
      const response = await fetch("/api/generation/rewrite", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body: RewriteResponse | ApiError = await response.json();
      if (!response.ok) {
        throw new Error((body as ApiError).error ?? "The rewrite could not be completed.");
      }
      setResult(body as RewriteResponse);
    } catch {
      setError("We couldn’t reach the writing service. Check that it is running, then try again.");
    } finally {
      submitting.current = false;
      setIsGenerating(false);
    }
  }

  async function copyResult() {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.rewritten_text);
      setCopyMessage("Copied to clipboard");
    } catch {
      setCopyMessage("Copy is unavailable in this browser");
    }
  }

  const canRewrite = Boolean(draft.trim()) && draft.length <= MAX_DRAFT_CHARACTERS;
  const workspaceState = isGenerating
    ? "Generating"
    : error
      ? "Needs attention"
      : result
        ? "Rewrite ready"
        : canRewrite
          ? "Ready to rewrite"
          : "Empty workspace";

  return (
    <main className="studio-shell">
      <header className="studio-header">
        <a className="brand-lockup" href="#top" aria-label="Personal Voice Studio home">
          <span className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span className="brand-name">Personal Voice Studio</span>
        </a>
        <p className="header-tagline">Your words, with your point of view.</p>
        <span className={`workspace-state ${isGenerating ? "state-working" : ""}`}>
          <span className="state-dot" />
          {workspaceState}
        </span>
      </header>

      <section className="workspace-intro" id="top">
        <p className="eyebrow">A quieter way to write</p>
        <h1>Make it sound like you.</h1>
        <p className="intro-copy">
          Share a few examples, then shape a draft in the voice you already have.
        </p>
      </section>

      <div className="workspace-grid">
        <section className="panel samples-panel" aria-labelledby="samples-heading">
          <div className="panel-heading">
            <div>
              <p className="section-kicker">01 / Your voice</p>
              <h2 id="samples-heading">Writing samples</h2>
            </div>
            <span className="sample-count">{samples.length} <span>/ {MAX_SAMPLES}</span></span>
          </div>
          <p className="panel-description">
            Add writing that feels like you. A mix of contexts is welcome.
          </p>

          {samples.length === 0 ? (
            <div className="empty-samples">
              <span className="empty-icon" aria-hidden="true">✳</span>
              <p>Your examples will live here.</p>
              <span>Start with an email, a note, or a paragraph you like.</span>
              <button
                className="text-action"
                type="button"
                onClick={addSample}
                disabled={isGenerating}
              >
                <span aria-hidden="true">＋</span> Add your first sample
              </button>
            </div>
          ) : (
            <div className="sample-list">
              {samples.map((sample, index) => (
                <article className="sample-card" key={sample.id}>
                  <div className="sample-card-top">
                    <label className="sample-label" htmlFor={`sample-${sample.id}`}>
                      <span className="sample-index">{String(index + 1).padStart(2, "0")}</span>
                      Sample {index + 1}
                    </label>
                    <button
                      className="icon-button remove-button"
                      type="button"
                      aria-label={`Remove sample ${index + 1}`}
                      onClick={() => removeSample(sample.id)}
                      disabled={isGenerating}
                    >
                      <span aria-hidden="true">×</span>
                    </button>
                  </div>
                  <textarea
                    id={`sample-${sample.id}`}
                    className="sample-textarea writing-surface"
                    value={sample.text}
                    onChange={(event) => updateSample(sample.id, "text", event.target.value)}
                    placeholder="Paste a piece of your writing…"
                    maxLength={MAX_SAMPLE_CHARACTERS}
                    rows={5}
                    disabled={isGenerating}
                  />
                  <div className="sample-meta-grid">
                    <label>
                      <span>Language <span className="optional-label">optional</span></span>
                      <input
                        value={sample.language}
                        onChange={(event) => updateSample(sample.id, "language", event.target.value)}
                        placeholder="e.g. en, hi"
                        maxLength={50}
                        disabled={isGenerating}
                      />
                    </label>
                    <label>
                      <span>Context <span className="optional-label">optional</span></span>
                      <input
                        value={sample.context}
                        onChange={(event) => updateSample(sample.id, "context", event.target.value)}
                        placeholder="e.g. email, notes"
                        maxLength={100}
                        disabled={isGenerating}
                      />
                    </label>
                  </div>
                </article>
              ))}
            </div>
          )}

          {samples.length > 0 && (
            <button
              className="add-sample-button"
              type="button"
              onClick={addSample}
              disabled={samples.length >= MAX_SAMPLES || isGenerating}
            >
              <span aria-hidden="true">＋</span>
              Add another sample
              <span className="add-limit">{samples.length}/{MAX_SAMPLES}</span>
            </button>
          )}
          <p className="privacy-note">
            <span className="lock-icon" aria-hidden="true">◈</span>
            Samples are used for this rewrite and aren’t saved.
          </p>
        </section>

        <section className="writing-column" aria-label="Draft and rewrite">
          <section className="panel draft-panel" aria-labelledby="draft-heading">
            <div className="panel-heading draft-heading-row">
              <div>
                <p className="section-kicker">02 / The draft</p>
                <h2 id="draft-heading">What are we working on?</h2>
              </div>
              <span className="draft-step">Original</span>
            </div>
            <textarea
              className="draft-textarea writing-surface"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder="Paste your draft here. The meaning stays yours; we’ll help it find your voice."
              maxLength={MAX_DRAFT_CHARACTERS}
              aria-label="Original draft"
              disabled={isGenerating}
            />
            <div className="draft-footer">
              <span className="draft-hint">Your original stays here for comparison.</span>
              <span className={draft.length >= MAX_DRAFT_CHARACTERS ? "count-limit" : ""}>
                {draft.length.toLocaleString()} / {MAX_DRAFT_CHARACTERS.toLocaleString()}
              </span>
            </div>
            <div className="rewrite-row">
              <div className="rewrite-guidance">
                <span className="sparkle" aria-hidden="true">✳</span>
                <span>Keep the meaning. Find your voice.</span>
              </div>
              <button
                className="rewrite-button"
                type="button"
                onClick={rewrite}
                disabled={!canRewrite || isGenerating}
              >
                {isGenerating ? (
                  <><span className="spinner" aria-hidden="true" /> Rewriting…</>
                ) : (
                  <>Rewrite in my voice <span aria-hidden="true">↗</span></>
                )}
              </button>
            </div>
          </section>

          {isGenerating && (
            <section className="result-panel loading-panel" aria-live="polite" aria-busy="true">
              <div className="loading-mark"><span /><span /><span /></div>
              <div>
                <p className="section-kicker">A moment for your words</p>
                <h2>Finding your rhythm…</h2>
                <p>Reading your examples and shaping the draft around them.</p>
              </div>
            </section>
          )}

          {error && !isGenerating && (
            <section className="result-panel error-panel" role="alert">
              <div className="result-heading">
                <div>
                  <p className="section-kicker">Something interrupted the rewrite</p>
                  <h2>Let’s try that again.</h2>
                </div>
                <span className="error-symbol" aria-hidden="true">!</span>
              </div>
              <p className="error-copy">{error}</p>
              <button className="retry-button" type="button" onClick={rewrite}>
                Try again <span aria-hidden="true">↗</span>
              </button>
            </section>
          )}

          {result && !isGenerating && (
            <section className="result-panel success-panel" aria-labelledby="result-heading">
              <div className="result-heading">
                <div>
                  <p className="section-kicker">03 / Your voice, in this draft</p>
                  <h2 id="result-heading">A version that sounds like you.</h2>
                </div>
                <button className="copy-button" type="button" onClick={copyResult}>
                  <span aria-hidden="true">□</span> Copy
                </button>
              </div>
              <p className="result-text writing-surface">{result.rewritten_text}</p>
              {copyMessage && <p className="copy-feedback" role="status">{copyMessage}</p>}
              <div className={`readiness-card readiness-${result.profile_readiness}`}>
                <span className="readiness-icon" aria-hidden="true">
                  {result.profile_readiness === "supported" ? "✓" : "i"}
                </span>
                <div>
                  <strong>{readinessLabel(result.profile_readiness)}</strong>
                  {result.profile_readiness_reason && <p>{result.profile_readiness_reason}</p>}
                  {result.warnings.map((warning) => (
                    <p className="warning-copy" key={`${warning.code}-${warning.message}`}>
                      {warning.message}
                    </p>
                  ))}
                </div>
                <span className="model-label">{result.model}</span>
              </div>
            </section>
          )}
        </section>
      </div>

      <footer className="studio-footer">
        <span>Personal Voice Studio</span>
        <span>Thoughtful words, still your own.</span>
      </footer>
    </main>
  );
}
