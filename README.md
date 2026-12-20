# Personal Voice Studio

Personal Voice Studio is an AI writing assistant that learns an individual's writing style from writing samples and generates personalized content while preserving the original meaning. The current project is the initial application scaffold; style learning and AI integrations are not implemented yet.

## Project structure

```text
apps/
  api/       FastAPI backend (Python 3.12, managed with uv)
  web/       Next.js frontend
docs/        Project documentation
experiments/ Prototyping workspace
```

The frontend and backend have independent dependency management.

## Frontend setup

Requirements: Node.js and npm.

```powershell
cd apps/web
npm ci
npm run dev
```

Open http://localhost:3000. Run frontend checks with:

```powershell
npm run lint
npm run build
```

## Backend setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
cd apps/api
uv sync --extra dev
uv run uvicorn app.main:app --reload
```

The API listens at http://127.0.0.1:8000. Its health endpoint is `GET /health` and returns `{"status":"ok"}`.

## Tests and lint

Run backend tests and lint from `apps/api`:

```powershell
uv run pytest
uv run ruff check .
```

Run frontend lint and production build from `apps/web` using the commands above.
