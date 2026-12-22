"""FastAPI application entry point."""

from fastapi import FastAPI

from app.api.routes.generation import router as generation_router
from app.api.routes.profiles import router as profiles_router
from app.api.routes.samples import router as samples_router

app = FastAPI(title="Personal Voice Studio API")
app.include_router(samples_router, prefix="/api/v1")
app.include_router(profiles_router, prefix="/api/v1")
app.include_router(generation_router, prefix="/api/v1")


@app.get("/health")
def health() -> dict[str, str]:
    """Return the service health status."""
    return {"status": "ok"}
