import asyncio

from httpx import ASGITransport, AsyncClient

from app.main import app


async def _get_health() -> tuple[int, dict[str, str]]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    return response.status_code, response.json()


def test_health_returns_ok() -> None:
    status_code, body = asyncio.run(_get_health())

    assert status_code == 200
    assert body == {"status": "ok"}
