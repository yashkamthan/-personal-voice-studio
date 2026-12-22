"""Safety checks for the opt-in local generation smoke test."""

from app.schemas.generation import RewriteRequest
from scripts import smoke_test_generation


def test_smoke_payload_matches_generation_request_schema() -> None:
    request = RewriteRequest.model_validate(smoke_test_generation.PAYLOAD)
    assert len(request.samples) == 3
    assert request.draft


def test_smoke_script_blocks_requests_without_live_flag(capsys) -> None:
    assert smoke_test_generation.main([]) == 2
    assert "Pass --live" in capsys.readouterr().out


def test_smoke_script_reports_missing_credentials_without_request(
    tmp_path, monkeypatch, capsys
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_MODEL=gemini-3.5-flash-lite\n", encoding="utf-8")
    monkeypatch.setattr(smoke_test_generation, "ENV_FILE", env_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert smoke_test_generation.main(["--live"]) == 2
    assert "GEMINI_API_KEY is missing or empty" in capsys.readouterr().out
