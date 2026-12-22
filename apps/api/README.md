# Personal Voice Studio API

## Local generation smoke test

The smoke test sends fictional writing samples and a fictional draft to the actual FastAPI
`POST /api/v1/generation/rewrite` endpoint in-process. The endpoint then calls Gemini, so the
script requires an explicit `--live` flag before it loads credentials or sends a request.

From the repository root, configure a local environment file:

```powershell
Copy-Item apps/api/.env.example apps/api/.env
notepad apps/api/.env
```

Set `GEMINI_API_KEY` in `apps/api/.env`. `GEMINI_MODEL` is optional and defaults to
`gemini-3.5-flash-lite` when unset or empty. The `.env` file is ignored by Git; keep the key local.

Run the smoke test from `apps/api`:

```powershell
uv sync --extra dev
uv run python scripts/smoke_test_generation.py --live
```

The script prints the HTTP status, model name, rewritten text, and warnings. Running it without
`--live` exits before loading credentials or making a request.

Run automated backend checks without a live provider call:

```powershell
uv run pytest
uv run ruff check .
```
