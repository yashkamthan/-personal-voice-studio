"""FastAPI application entry point."""

from fastapi import FastAPI

from app.api.routes.samples import router as samples_router

app = FastAPI(title="Personal Voice Studio API")
app.include_router(samples_router, prefix="/api/v1")


@app.get("/health")
def health() -> dict[str, str]:
    """Return the service health status."""
    return {"status": "ok"}
