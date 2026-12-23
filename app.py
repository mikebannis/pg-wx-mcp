"""Web app exposing the launch wind forecast two ways.

- `/pg-wx-mcp/mcp`: an MCP server (streamable HTTP) for Claude and other assistants.
- `/pg-wx-mcp/flyable?site=...`: plain text for a Siri Shortcut to speak, or JSON with
  `format=json`. Lists the flyable days, or details one day when given a `date`.

Both call the same `Forecaster`, so they share its cache and always agree. Paths include the
public prefix, so a reverse proxy can pass them through unchanged.

Environment variables: `PG_WX_HOST` and `PG_WX_PORT` set the listening address, and
`PG_WX_ALLOWED_HOSTS` is a comma-separated list of public hostnames allowed to reach MCP.
"""

import os
import time
import tomllib
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from forecast import SITES, Forecaster, ForecastError, History, Outlook, WindReport, find_site

PREFIX = "/pg-wx-mcp"
REQUESTS_PER_MINUTE = 60
# Every merge to main raises this, so it identifies exactly which code is running.
VERSION = tomllib.loads((Path(__file__).parent / "pyproject.toml").read_text())["project"]["version"]

forecaster = Forecaster()
mcp = MCPServer(
    "pg-wx-mcp",
    version=VERSION,
    instructions="Forecast wind for paragliding launches. Sites: "
    + ", ".join(f"{site.key} ({site.name})" for site in SITES.values()),
)


@dataclass(frozen=True)
class SiteInfo:
    """Where a site is and when it is judged.

    :param key: Site key to pass to the other tools.
    :param name: Launch name.
    :param latitude: Launch latitude in degrees.
    :param longitude: Launch longitude in degrees.
    :param altitude_ft: Altitude above sea level that launch wind is reported at.
    :param hour: Local hour (0-23) that days are judged on.
    :param timezone: IANA timezone of the launch.
    """

    key: str
    name: str
    latitude: float
    longitude: float
    altitude_ft: int
    hour: int
    timezone: str


@mcp.tool()
async def list_sites() -> list[SiteInfo]:
    """List every paragliding launch the other tools can forecast.

    :return: Each site's key, name, location, and the local hour it is judged on.
    """
    return [
        SiteInfo(**{field.name: getattr(site, field.name) for field in fields(SiteInfo)})
        for site in SITES.values()
    ]


@mcp.tool()
async def get_launch_wind(site: str, date: str | None = None) -> WindReport:
    """Get one day's wind forecast for a paragliding launch, at the hour that site is judged on.

    Compares the HRRR and RRFS models. Each has surface wind and gust, wind at launch altitude, and
    winds aloft. Directions are where the wind blows from. "Surface" is 10 m above the model's
    smoothed ground, often hundreds of feet below launch (see its altitude_ft). None of these show
    thermals or upslope flow on launch.

    :param site: Site key from list_sites, such as "lookout-golden".
    :param date: YYYY-MM-DD, "yesterday", "today" or "tomorrow". Omit for today, or tomorrow after
        sunset. Past dates show what the models said, not what was measured.
    :return: Wind from each model, plus a plain-language summary.
    """
    try:
        return await forecaster.report(find_site(site), date)
    except ForecastError as error:
        raise ToolError(str(error)) from error


@mcp.tool()
async def get_flyable_days(site: str) -> Outlook:
    """List which coming days may be flyable at a paragliding launch.

    Covers every day the HRRR and RRFS models reach, about three to four. The verdict uses the
    site's own limits on wind direction and sustained speed. It does not judge gusts, storms or
    clouds, so point out gusty days. `aloft_warning` is the lowest wind above launch that the site
    warns about, if any; it doesn't change the verdict.

    :param site: Site key from list_sites, such as "lookout-golden".
    :return: A verdict and the winds for each day, plus a plain-language summary.
    """
    try:
        return await forecaster.outlook(find_site(site))
    except ForecastError as error:
        raise ToolError(str(error)) from error


@mcp.tool()
async def get_past_days(site: str, start: str, end: str | None = None) -> History:
    """List which past days were flyable at a paragliding launch, by the site's own limits.

    Uses archived model forecasts from shortly before each day, not measurements, so say so when
    it matters. HRRR goes back to March 2021 and RRFS to September 2026. For more detail on one
    day, use get_launch_wind.

    :param site: Site key from list_sites, such as "lookout-golden".
    :param start: First day, YYYY-MM-DD.
    :param end: Last day, YYYY-MM-DD, at most 92 days in all. Omit for yesterday.
    :return: A verdict and brief winds for each day, oldest first.
    """
    try:
        return await forecaster.history(find_site(site), start, end)
    except ForecastError as error:
        raise ToolError(str(error)) from error


@mcp.custom_route(f"{PREFIX}/flyable", methods=["GET"])
async def flyable(request: Request) -> Response:
    """Serve the forecast over plain HTTP.

    :param request: Request with a `site` and optional `date` and `format` query parameters.
    :return: Spoken-style text, or JSON when `format=json`.
    """
    query = request.query_params
    as_json = query.get("format") == "json"
    try:
        site, day = find_site(query.get("site")), query.get("date")
        report = await (forecaster.report(site, day) if day else forecaster.outlook(site))
    except ForecastError as error:
        # The message is still speakable, so Siri reads out the problem instead of failing.
        if as_json:
            return JSONResponse({"error": str(error)}, status_code=400)
        return PlainTextResponse(str(error), status_code=400)
    return JSONResponse(asdict(report)) if as_json else PlainTextResponse(report.summary)


class RateLimit:
    """ASGI middleware capping requests per client address."""

    def __init__(self, app: ASGIApp, per_minute: int = REQUESTS_PER_MINUTE):
        """Wrap an app.

        :param app: App to protect.
        :param per_minute: Requests allowed per client in any 60 seconds.
        """
        self.app = app
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = {}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI event stream.

        :param scope: ASGI connection scope.
        :param receive: ASGI receive callable.
        :param send: ASGI send callable.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        now = time.monotonic()
        # Forget idle clients so the table can't grow without bound.
        self.hits = {ip: hits for ip, hits in self.hits.items() if now - hits[-1] < 60}
        client = scope["client"][0] if scope.get("client") else "unknown"
        hits = self.hits.setdefault(client, deque())
        while hits and now - hits[0] >= 60:
            hits.popleft()
        if len(hits) >= self.per_minute:
            response = PlainTextResponse("Too many requests. Try again in a minute.", 429)
            await response(scope, receive, send)
            return
        hits.append(now)
        await self.app(scope, receive, send)


def create_app() -> ASGIApp:
    """Build the ASGI app.

    :return: App serving MCP and plain HTTP.
    """
    extra = [h.strip() for h in os.environ.get("PG_WX_ALLOWED_HOSTS", "").split(",") if h.strip()]
    # MCP checks the Host header so a malicious web page can't reach a server on localhost
    # through DNS tricks. Public hostnames therefore have to be listed explicitly.
    allowed = ["127.0.0.1:*", "localhost:*", *extra]
    app = mcp.streamable_http_app(
        streamable_http_path=f"{PREFIX}/mcp",
        # The tool keeps nothing between calls, so skip sessions: restarts never strand a client.
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(allowed_hosts=allowed),
    )
    app.add_middleware(RateLimit)
    return app


if __name__ == "__main__":
    # Localhost only by default. Set PG_WX_HOST=0.0.0.0 to reach it from a phone on the same Wi-Fi.
    uvicorn.run(
        create_app(),
        host=os.environ.get("PG_WX_HOST", "127.0.0.1"),
        port=int(os.environ.get("PG_WX_PORT", "8787")),
        # By default uvicorn waits without limit for open connections to finish on Ctrl+C.
        timeout_graceful_shutdown=1,
    )
