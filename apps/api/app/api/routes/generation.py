"""HTTP routes for personalized text generation."""

from fastapi import APIRouter

from app.schemas.generation import RewriteRequest, RewriteResponse
from app.services.generation.processor import rewrite_draft

router = APIRouter(prefix="/generation", tags=["generation"])


@router.post("/rewrite", response_model=RewriteResponse)
def rewrite(request: RewriteRequest) -> RewriteResponse:
    """Rewrite a draft using a transient writing profile and Gemini."""
    return rewrite_draft(request)
