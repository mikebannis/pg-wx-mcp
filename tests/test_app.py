"""Tests for the HTTP and MCP interfaces."""

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import app as app_module
from forecast import ForecastError, ModelWind, Outlook, Wind, WindReport

REPORT = WindReport("It's windy.", "Lookout", "2026-12-24T12:00:00-07:00", 6800,
                    [ModelWind("HRRR", Wind(296, "west-northwest", 28, 6800))])


class FakeForecaster:
    """Stands in for the real forecaster."""

    async def report(self, requested_day=None):
        """Return a canned report.

        :param requested_day: "bad" triggers an error.
        :return: The canned report.
        """
        if requested_day == "bad":
            raise ForecastError("I need a date.")
        return REPORT

    async def outlook(self):
        """Return a canned outlook.

        :return: The canned outlook.
        """
        return Outlook("Friday is flyable.", "Lookout", [])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "forecaster", FakeForecaster())
    with TestClient(app_module.create_app(), base_url="http://localhost:8787") as test_client:
        yield test_client


def call_tool(client, arguments, **headers):
    """Call the wind tool over raw MCP JSON-RPC.

    :param client: Test client.
    :param arguments: Tool arguments.
    :param headers: Extra request headers.
    :return: The HTTP response.
    """
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "get_launch_wind", "arguments": arguments}}
    accept = {"accept": "application/json, text/event-stream"}
    return client.post("/pg-wx-mcp/mcp", json=body, headers=accept | headers)


def test_wind_text_and_json(client):
    assert client.get("/pg-wx-mcp/wind").text == "Friday is flyable."
    assert client.get("/pg-wx-mcp/wind?format=json").json()["days"] == []
    assert client.get("/pg-wx-mcp/wind?date=today").text == "It's windy."
    body = client.get("/pg-wx-mcp/wind?date=today&format=json").json()
    assert body["winds"][0]["launch"]["direction_deg"] == 296


def test_wind_error_is_speakable(client):
    response = client.get("/pg-wx-mcp/wind?date=bad")
    assert (response.status_code, response.text) == (400, "I need a date.")


def test_mcp_tool(client):
    result = call_tool(client, {}).json()["result"]
    assert result["structuredContent"]["summary"] == "It's windy."


def test_mcp_tool_error_reaches_the_user(client):
    result = call_tool(client, {"date": "bad"}).json()["result"]
    assert result["isError"] and "I need a date." in result["content"][0]["text"]


def test_mcp_rejects_unknown_host(client):
    assert call_tool(client, {}, host="evil.example").status_code == 421


def test_rate_limit():
    inner = Starlette(routes=[Route("/", lambda request: PlainTextResponse("ok"))])
    client = TestClient(app_module.RateLimit(inner, per_minute=2))
    assert [client.get("/").status_code for _ in range(3)] == [200, 200, 429]
