# Personal Voice Studio web app

## Run locally

Start the FastAPI backend from `apps/api` with `uv run uvicorn app.main:app --reload --port 8000`,
then start the frontend from `apps/web`:

```powershell
npm install
npm run dev
```

Open <http://localhost:3000>. The Next.js server proxies rewrite requests to
`http://127.0.0.1:8000` by default. To use another backend address, copy `.env.example` to `.env.local`
and set `FASTAPI_BASE_URL`. This variable is read only by the server-side route handler; do not add
the `NEXT_PUBLIC_` prefix.

```powershell
Copy-Item .env.example .env.local
```

## Checks

```powershell
npm run lint
npm run build
```
