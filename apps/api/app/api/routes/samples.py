"""HTTP routes for processing writing samples."""

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.samples import ProcessBatchRequest, ProcessBatchResponse, SampleInput
from app.services.sample_processing.extractor import MAX_FILE_BYTES, decode_text_file
from app.services.sample_processing.processor import process_samples

router = APIRouter(prefix="/samples", tags=["samples"])
MAX_SAMPLES_PER_BATCH = 10


@router.post("/process", response_model=ProcessBatchResponse)
def process_pasted_samples(request: ProcessBatchRequest) -> ProcessBatchResponse:
    """Process a batch of pasted text samples without storing them."""
    return ProcessBatchResponse(samples=process_samples(request.samples))


@router.post("/upload", response_model=ProcessBatchResponse)
async def upload_text_samples(
    files: list[UploadFile] = File(..., description="One to ten plain .txt files"),
) -> ProcessBatchResponse:
    """Decode and process a batch of UTF-8 plain-text files."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one .txt file.")
    if len(files) > MAX_SAMPLES_PER_BATCH:
        raise HTTPException(status_code=422, detail="A batch may contain at most 10 files.")

    samples: list[SampleInput] = []
    try:
        for upload in files:
            filename = upload.filename or ""
            if Path(filename).suffix.lower() != ".txt":
                raise HTTPException(
                    status_code=415,
                    detail=(
                        f"Unsupported file format for '{filename or 'unnamed file'}'; "
                        "upload .txt files only."
                    ),
                )

            content = await upload.read(MAX_FILE_BYTES + 1)
            if len(content) > MAX_FILE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{filename}' exceeds the 1 MiB upload limit.",
                )
            try:
                text = decode_text_file(content)
            except UnicodeDecodeError as error:
                raise HTTPException(
                    status_code=400,
                    detail=f"File '{filename}' is not valid UTF-8 text.",
                ) from error
            samples.append(SampleInput(text=text, source_name=filename))
    finally:
        for upload in files:
            await upload.close()

    return ProcessBatchResponse(samples=process_samples(samples))
