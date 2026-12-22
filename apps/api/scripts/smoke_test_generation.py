"""Run an explicitly opted-in local live smoke test against the rewrite endpoint."""

import argparse
import asyncio
import os
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.services.generation.gemini import DEFAULT_GEMINI_MODEL

API_DIRECTORY = Path(__file__).resolve().parents[1]
ENV_FILE = API_DIRECTORY / ".env"
ENDPOINT = "/api/v1/generation/rewrite"

PAYLOAD: dict[str, object] = {
    "draft": (
        "Our team should move the planning meeting to Thursday. The updated schedule gives "
        "everyone more time to review the proposal before we decide."
    ),
    "samples": [
        {
            "sample_ref": "fictional-email-1",
            "context": "professional_email",
            "language": "en",
            "text": (
                "Hi Maya, I suggest we share the outline on Tuesday. That gives everyone a little "
                "time to read it before the meeting. Thanks for helping us keep this "
                "straightforward."
            ),
        },
        {
            "sample_ref": "fictional-note-2",
            "context": "casual_message",
            "language": "en-US",
            "text": (
                "I like to keep plans simple. We can send the details early, answer questions, "
                "and make a decision once everyone has had a chance to look."
            ),
        },
        {
            "sample_ref": "fictional-update-3",
            "context": "professional_email",
            "language": "en-GB",
            "text": (
                "The first version is ready for review. Please send any changes by Friday so we "
                "can prepare the final copy next week. I appreciate the careful feedback."
            ),
        },
    ],
}


async def _send_request() -> int:
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://personal-voice-studio.local",
        timeout=75,
    ) as client:
        response = await client.post(ENDPOINT, json=PAYLOAD)

    print(f"HTTP status: {response.status_code}")
    try:
        body = response.json()
    except ValueError:
        print("The API returned a non-JSON response.")
        return 1

    if response.is_error:
        detail = body.get("detail", "The API returned an error.")
        print(f"Error: {detail}")
        return 1

    print(f"Model: {body.get('model', DEFAULT_GEMINI_MODEL)}")
    print("Rewritten text:")
    print(body.get("rewritten_text", ""))
    print("Warnings:")
    warnings = body.get("warnings", [])
    if warnings:
        for warning in warnings:
            print(f"- {warning.get('message', warning)}")
    else:
        print("- None")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow the endpoint to make a real Gemini API request.",
    )
    arguments = parser.parse_args(argv)
    if not arguments.live:
        print("Live request blocked. Pass --live to allow a real Gemini API request.")
        return 2

    if not ENV_FILE.is_file():
        print(f"Credentials file not found: {ENV_FILE}")
        print("Copy .env.example to .env and set GEMINI_API_KEY before using --live.")
        return 2

    load_dotenv(ENV_FILE, override=True)
    if not os.getenv("GEMINI_API_KEY", "").strip():
        print(f"GEMINI_API_KEY is missing or empty in {ENV_FILE}.")
        return 2

    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    print(f"Sending one live rewrite request using model: {model}")
    try:
        return asyncio.run(_send_request())
    except Exception:
        # Provider and transport exceptions may contain request details; keep output sanitized.
        print("The local rewrite request failed. Check the API status and provider configuration.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
