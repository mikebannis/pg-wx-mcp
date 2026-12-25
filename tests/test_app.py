"""Tests for the HTTP and MCP interfaces."""

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import app as app_module
from forecast import ForecastError, ModelWind, Nearby, Outlook, Wind, WindReport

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

    async def nearby(self, latitude, longitude, radius_miles):
        """Return an empty search that repeats what was asked.

        :param latitude: Latitude searched around.
        :param longitude: Longitude searched around.
        :param radius_miles: Search radius.
        :return: The empty result.
        """
        if radius_miles > 500:
            raise ForecastError("Too far.")
        return Nearby(f"{latitude} {longitude} {radius_miles:g}", [])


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
        400, f"I need a site. Choose from: {', '.join(app_module.SITES)}."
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
    lookout = sites[0]
    assert (lookout["altitude_ft"], lookout["hour"], lookout["timezone"]) == (
        6800, 12, "America/Denver"
    )
    assert lookout["info_url"].endswith("golden---lookout-mountain")
    assert lookout["limits"]["max_sustained_mph"] == 15
    north = lookout["limits"]["launches"][0]
    assert (north["name"], north["good_directions"]) == ("North", [{"start_deg": 45, "end_deg": 90}])


def test_find_sites_nearby(client):
    def search(**arguments):
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "find_sites_nearby", "arguments": {"latitude": 40, "longitude": -105.5} | arguments,
        }}
        accept = {"accept": "application/json, text/event-stream"}
        return client.post("/pg-wx-mcp/mcp", json=body, headers=accept).json()["result"]

    assert search()["structuredContent"]["summary"] == "40.0 -105.5 50"
    assert search(radius_miles=20)["structuredContent"]["summary"] == "40.0 -105.5 20"
    result = search(radius_miles=900)
    assert result["isError"] and "Too far." in result["content"][0]["text"]


def test_server_reports_its_version(client):
    body = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "1"}}}
    accept = {"accept": "application/json, text/event-stream"}
    result = client.post("/pg-wx-mcp/mcp", json=body, headers=accept).json()["result"]
    assert result["serverInfo"]["version"] == app_module.VERSION


def test_instructions_reach_clients_whole(client):
    body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    }}
    headers = {"accept": "application/json, text/event-stream"}
    result = client.post("/pg-wx-mcp/mcp", json=body, headers=headers).json()["result"]
    assert "one past-day call at a time" in result["instructions"]
    assert all(key in result["instructions"] for key in app_module.SITES)
    # Some clients cut instructions off around here.
    assert len(result["instructions"]) < 2000
