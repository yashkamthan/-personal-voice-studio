# Personal Voice Studio

## Purpose

Personal Voice Studio is an AI writing assistant that learns a person's writing style from samples and generates personalized content while preserving the original meaning.

## Technology stack

- Frontend: Next.js, React, TypeScript, npm (`apps/web`)
- Backend: Python 3.12, FastAPI, Pydantic, managed with uv (`apps/api`)
- Backend quality tools: pytest, httpx, and Ruff

Keep the frontend and backend independently installable. Declare project dependencies in their respective manifests; do not rely on globally installed packages.

## Coding conventions

- Prefer small, focused changes that fit the existing framework conventions.
- Use TypeScript for frontend application code and type Python code where practical.
- Keep API routes and tests organized in their existing app directories.
- Do not introduce infrastructure or external services without a task requiring them.
- Never commit secrets. Preserve `.env.example` files when adjusting ignore rules.

## Testing requirements

- Run the relevant checks for changed code before reporting completion.
- Backend changes should be checked with pytest and Ruff.
- Frontend changes should be checked with the available lint and production build scripts when feasible.
- Report checks that could not run and their reason; do not claim unrun checks passed.

## Git safety

- Do not commit, push, reset, or rewrite history unless explicitly requested.
- Review `git status` before and after changes.
- Do not delete or overwrite unrelated user work. Keep changes scoped to the requested task.
