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
from dataclasses import asdict, dataclass
from pathlib import Path

import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from forecast import (
    GUSTY_SPREAD_MPH, SITES, Arc, DayTimeline, Forecaster, ForecastError, History, Launch, Nearby, Outlook,
    Site, WindReport, find_site,
)

PREFIX = "/pg-wx-mcp"
REQUESTS_PER_MINUTE = 60
# Every merge to main raises this, so it identifies exactly which code is running.
VERSION = tomllib.loads((Path(__file__).parent / "pyproject.toml").read_text())["project"]["version"]

forecaster = Forecaster()
# Clients receive this on connecting. Some cut it off around 2,000 characters, and some never show
# it to the model, so rules that matter most are repeated in tool descriptions and errors.
INSTRUCTIONS = f"""Wind forecasts for paragliding launches, from the HRRR and RRFS weather models.

Sites: {", ".join(SITES)}.

Choosing a tool:
- Upcoming days: get_flyable_days. It covers every day there is, so call it once per site.
- Sites near a place, with their coming days: find_sites_nearby. Prefer it to checking many sites.
- When a site turns on and off during a day: get_day_timeline.
- One day with winds aloft: get_launch_wind.
- Past days: get_past_days. Ask for a range, not one call per day.
- A site's limits, launches, notes and club page: list_sites.

Past days come from a slow archive that refuses simultaneous requests:
- Make one past-day call at a time and wait for the answer. It can take 50 seconds.
- If it says it is busy, stop. Other sites and dates will fail too. Tell the user, and wait at least
  a minute before trying again.

Answering:
- A day gets its best period's verdict, so say when: "flyable in the morning and west in the afternoon".
- Verdicts cover only wind direction and sustained speed, so mention strong gusts and any
  aloft_warning. Thermals and storms aren't covered.
- If the direction is wrong, say just that, as in "light west" or "strong west". Don't cite the speed
  limit, which implies less wind would work.
- Name the launch when only some suit the day, and say when one is for experts only.
- Say how old the forecast is and when a newer run is due, from `freshness`. If a model is marked
  stale, lead with that: the weather service is down and the numbers are an old copy.
- Say when the models disagree. Past days are what the models said, not measurements.
- Pass on a site's notes when they matter. This helps with planning and doesn't replace checking
  conditions at launch, so never tell someone it is safe to fly.
"""

mcp = MCPServer(
    "pg-wx-mcp",
    version=VERSION,
    instructions=INSTRUCTIONS,
)


@dataclass(frozen=True)
class SiteLimits:
    """What makes a day flyable at a site. Directions are where the wind blows from.

    :param launches: Each launch's good and maybe directions, as clockwise ranges in degrees. Good
        wins where they overlap, and any direction in neither rules that launch out.
    :param max_sustained_mph: Sustained wind above this rules a day out.
    :param aloft_warning_directions: Directions above launch that earn a warning.
    :param aloft_warning_mph: Speed at or above which those directions earn a warning.
    :param aloft_altitudes_ft: Altitudes above sea level checked for that warning.
    :param gusty_spread_mph: Surface gusts more than this above the surface wind count as gusty.
    """

    launches: list[Launch]
    max_sustained_mph: int
    aloft_warning_directions: list[Arc]
    aloft_warning_mph: int
    aloft_altitudes_ft: list[int]
    gusty_spread_mph: int


@dataclass(frozen=True)
class SiteInfo:
    """Where a site is, when it is usually flown, and by what limits it is judged.

    :param key: Site key to pass to the other tools.
    :param name: Launch name.
    :param latitude: Launch latitude in degrees.
    :param longitude: Launch longitude in degrees.
    :param altitude_ft: Altitude above sea level that launch wind is reported at.
    :param hour: Local hour (0-23) the site is usually flown. It never decides a verdict.
    :param timezone: IANA timezone of the launch.
    :param limits: The limits its verdicts use.
    :param info_url: The local club's page about the site.
    :param notes: What a pilot should know that the verdict doesn't cover.
    """

    key: str
    name: str
    latitude: float
    longitude: float
    altitude_ft: int
    hour: int
    timezone: str
    limits: SiteLimits
    info_url: str
    notes: str


def describe_site(site: Site) -> SiteInfo:
    """Collect what a client needs to know about a site.

    :param site: Site to describe.
    :return: Its location, usual hour and limits.
    """
    return SiteInfo(
        key=site.key,
        name=site.name,
        latitude=site.latitude,
        longitude=site.longitude,
        altitude_ft=site.altitude_ft,
        hour=site.hour,
        timezone=site.timezone,
        limits=SiteLimits(
            launches=list(site.launches),
            max_sustained_mph=site.max_mph,
            aloft_warning_directions=list(site.aloft_warning_directions),
            aloft_warning_mph=site.aloft_warning_mph,
            aloft_altitudes_ft=list(site.aloft_altitudes_ft),
            gusty_spread_mph=GUSTY_SPREAD_MPH,
        ),
        info_url=site.info_url,
        notes=site.notes,
    )


@mcp.tool()
async def list_sites() -> list[SiteInfo]:
    """List every paragliding launch the other tools can forecast, and the limits each is judged by.

    Every daylight hour is judged, and a day is as good as its best hour and launch. Each model is
    judged on the worse of its surface and launch-altitude winds. If one model rules a launch out and another doesn't, it is a maybe.
    Gusts and wind aloft only add warnings. Pass on a site's `notes` when they matter, and point to its `info_url` for access and local rules.

    :return: Each site's key, name, location, usual hour, limits, notes and club page.
    """
    return [describe_site(site) for site in SITES.values()]


@mcp.tool()
async def get_launch_wind(site: str, date: str | None = None) -> WindReport:
    """Get one day's wind forecast for a paragliding launch, with winds aloft at one of its best hours.

    `periods` covers the morning, midday and afternoon or evening, and `verdict` is the best of them.
    The rest describes the hour in `valid_time`: of the best ones, the nearest to when the site is
    usually flown. For today, only the hours left count. Compares the HRRR and RRFS models. Each has surface wind and gust, wind at launch altitude, and
    winds aloft. Directions are where the wind blows from. "Surface" is 10 m above the model's
    smoothed ground, often hundreds of feet below launch (see its altitude_ft). None of these show
    thermals or upslope flow on launch.

    :param site: Site key from list_sites, such as "lookout-golden".
    :param date: YYYY-MM-DD, "yesterday", "today" or "tomorrow". Omit for today, or tomorrow after
        sunset. Past dates show what the models said, not what was measured.
    :return: Wind from each model, plus a plain-language summary. Tell the user the `freshness`: how
        old the numbers are and when newer ones are expected.
    """
    try:
        return await forecaster.report(find_site(site), date)
    except ForecastError as error:
        raise ToolError(str(error)) from error


@mcp.tool()
async def get_flyable_days(site: str) -> Outlook:
    """List which coming days may be flyable at a paragliding launch.

    Covers every day the HRRR and RRFS models reach, about three to four. Every daylight hour is
    judged. `periods` has a verdict for the morning, midday and afternoon or evening, and the day
    takes the best one. So say when a day is flyable and what the rest is like, as in "flyable in
    the morning and west in the afternoon". Winds, `reasons` and `launches` describe one of the best
    hours, given in `hour`. For today, only the hours left count. The verdict uses the
    site's own limits on wind direction and sustained speed, which list_sites returns, and `reasons`
    says which model, height and limit kept a day from being flyable. `launches` says which launch
    suits each day. When the direction is wrong, give only that as the reason, such as "strong
    west", and not the speed limit. It does not judge gusts, storms or
    clouds, so point out gusty days. `aloft_warning` is the lowest wind above launch that the site
    warns about, if any; it doesn't change the verdict.

    :param site: Site key from list_sites, such as "lookout-golden".
    :return: A verdict and the winds for each day, plus a plain-language summary. Tell the user the
        `freshness`: how old the numbers are and when newer ones are expected.
    """
    try:
        return await forecaster.outlook(find_site(site))
    except ForecastError as error:
        raise ToolError(str(error)) from error


@mcp.tool()
async def get_day_timeline(site: str, date: str | None = None) -> DayTimeline:
    """Show how one day develops at a launch, hour by hour from sunrise to sunset.

    Use this for "when does it turn on?", "when does it blow out?" or "how long is the window?".
    Lookout, for example, usually turns east in the morning and west in the afternoon. For each
    model, `windows` lists the stretches that are flyable or maybe, and `ended_by` is the wind that
    ended each one. `interrupted` means the wind turned bad and then good again. Point that out,
    because it is a bad sign even if both stretches look good.

    Each model is judged on its own, so say when they disagree about the times. Values are hourly,
    so a time can be off by an hour, and a short switch between hours won't show. Gusts and wind
    aloft don't change verdicts, so mention strong gusts and any `aloft_warning`.

    :param site: Site key from list_sites, such as "lookout-golden".
    :param date: YYYY-MM-DD, "yesterday", "today" or "tomorrow". Omit for today, or tomorrow after
        sunset. Past dates show what the models said, not what was measured.
    :return: Each model's windows, every hour's winds, and a plain-language summary. Tell the user
        the `freshness`: how old the numbers are and when newer ones are expected.
    """
    try:
        return await forecaster.timeline(find_site(site), date)
    except ForecastError as error:
        raise ToolError(str(error)) from error


@mcp.tool()
async def find_sites_nearby(
    latitude: float, longitude: float, radius_miles: float = 50
) -> Nearby:
    """Find the paragliding sites near a place and which coming days may be flyable at each.

    Use this for questions such as "what's flyable within 50 miles of Boulder?". Work out the
    place's coordinates yourself. Distances are straight lines, so for a drive time, guess about 40
    miles per hour of driving in the mountains and say it is a guess.

    It only knows the sites in list_sites. Verdicts follow the same rules as get_flyable_days,
    which has the full detail for one site. `when` and `periods` say which parts of the day. They don't cover gusts or wind aloft, so mention strong
    gusts and any `aloft_warning`, and pass on a site's `notes` when they matter.

    :param latitude: Latitude to search around, in degrees.
    :param longitude: Longitude to search around, in degrees. Negative in the US.
    :param radius_miles: How far to look, up to 500 miles.
    :return: Sites nearest first, each with a brief verdict per day, plus a plain-language summary.
        Tell the user the `freshness`: how old the numbers are and when newer ones are expected.
    """
    try:
        return await forecaster.nearby(latitude, longitude, radius_miles)
    except ForecastError as error:
        raise ToolError(str(error)) from error


@mcp.tool()
async def get_past_days(site: str, start: str, end: str | None = None) -> History:
    """List which past days were flyable at a paragliding launch, by the site's own limits.

    Every daylight hour is judged, and `periods` says how each part of the day looked.
    Uses archived model forecasts from shortly before each day, not measurements, so say so when
    it matters. HRRR goes back to March 2021 and RRFS to September 2026. For more detail on one
    day, use get_launch_wind.

    The archive is slow and refuses simultaneous requests. Make one call at a time, with a range
    instead of a call per day. If it says it is busy, stop and tell the user, because other sites
    and dates will fail too.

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
