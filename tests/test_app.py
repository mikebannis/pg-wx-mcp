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

    async def report(self, site, requested_day=None):
        """Return a canned report.

        :param site: Ignored.
        :param requested_day: "bad" triggers an error.
        :return: The canned report.
        """
        if requested_day == "bad":
            raise ForecastError("I need a date.")
        return REPORT

    async def outlook(self, site):
        """Return a canned outlook.

        :param site: Ignored.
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
            "params": {"name": "get_launch_wind", "arguments": {"site": "lookout-golden"} | arguments}}
    accept = {"accept": "application/json, text/event-stream"}
    return client.post("/pg-wx-mcp/mcp", json=body, headers=accept | headers)


def test_wind_text_and_json(client):
    assert client.get("/pg-wx-mcp/flyable?site=lookout-golden").text == "Friday is flyable."
    assert client.get("/pg-wx-mcp/flyable?site=lookout-golden&format=json").json()["days"] == []
    assert client.get("/pg-wx-mcp/flyable?site=lookout-golden&date=today").text == "It's windy."
    body = client.get("/pg-wx-mcp/flyable?site=lookout-golden&date=today&format=json").json()
    assert body["winds"][0]["launch"]["direction_deg"] == 296


def test_wind_error_is_speakable(client):
    response = client.get("/pg-wx-mcp/flyable?site=lookout-golden&date=bad")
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


def test_unknown_or_missing_site(client):
    missing = client.get("/pg-wx-mcp/flyable")
    assert (missing.status_code, missing.text) == (
        400, "I need a site. Choose from: lookout-golden."
    )
    assert "I don't know that site" in client.get("/pg-wx-mcp/flyable?site=nope").text
    result = call_tool(client, {"site": "nope"}).json()["result"]
    assert result["isError"] and "lookout-golden" in result["content"][0]["text"]


def test_list_sites_covers_every_site(client):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "list_sites", "arguments": {}}}
    accept = {"accept": "application/json, text/event-stream"}
    result = client.post("/pg-wx-mcp/mcp", json=body, headers=accept).json()["result"]
    sites = result["structuredContent"]["result"]
    assert [site["key"] for site in sites] == list(app_module.SITES)
    assert sites[0] == {
        "key": "lookout-golden", "name": "Lookout Mountain", "latitude": 39.746229,
        "longitude": -105.240379, "altitude_ft": 6800, "hour": 12, "timezone": "America/Denver",
        "limits": {
            "good_directions": ["northeast", "east", "southeast"],
            "maybe_directions": ["north", "south"],
            "max_sustained_mph": 20,
            "aloft_warning_directions": ["southwest", "west", "northwest"],
            "aloft_warning_mph": 20,
            "aloft_altitudes_ft": [7000, 8000, 9000, 10000, 11000, 12000],
            "gusty_spread_mph": 7,
        },
    }


def test_server_reports_its_version(client):
    body = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "1"}}}
    accept = {"accept": "application/json, text/event-stream"}
    result = client.post("/pg-wx-mcp/mcp", json=body, headers=accept).json()["result"]
    assert result["serverInfo"]["version"] == app_module.VERSION
