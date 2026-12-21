"""HTTP route for deterministic writing-profile extraction."""

from fastapi import APIRouter

from app.schemas.profiles import ProfileExtractionRequest, WritingProfile
from app.services.profile_extraction.processor import extract_writing_profile

router = APIRouter(prefix="/profiles", tags=["profiles"])


@router.post("/extract", response_model=WritingProfile)
def extract_profile(request: ProfileExtractionRequest) -> WritingProfile:
    """Extract deterministic measurements and coverage from pasted samples."""
    return extract_writing_profile(request)
