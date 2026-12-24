"""Wind at a fixed altitude above a launch, from the HRRR and RRFS models.

Data comes from Open-Meteo, which serves both models as JSON. The flow for one request is:

1. Fetch a few days of hourly wind for each model (cached briefly).
2. Pick the day: the one asked for, else today, else tomorrow once the sun has set at launch.
3. For each model, build a vertical wind profile at the target hour and interpolate to the
   target altitude.
4. Return a `WindReport`, which carries both the numbers and a sentence suitable for speech.

Past days come from Open-Meteo's archive of the same models. They show what the models said shortly
beforehand, not what was measured.

A model that fails or doesn't reach the requested hour is reported as unavailable, so one bad
model never hides the other.
"""

import asyncio
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import NamedTuple
from zoneinfo import ZoneInfo

import httpx

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HISTORY_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
META_URL = "https://api.open-meteo.com/data/{model}/static/meta.json"
MODELS = {"HRRR": "ncep_hrrr_conus", "RRFS": "ncep_rrfs_conus"}
PRESSURE_LEVELS_HPA = (
    1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 725, 700, 650, 600, 550, 500, 450,
)
# How to say model names that a speech engine would otherwise mangle.
SPOKEN_NAMES = {"HRRR": "H-triple-R"}
SURFACE_HEIGHTS_M = (10, 80)
GUSTY_SPREAD_MPH = 7
STRONG_MPH = 15
FORECAST_DAYS = 5
CACHE_SECONDS = 600
# HRRR winds above the surface start here in the archive. RRFS only starts in September 2026.
HISTORY_START = date(2021, 3, 23)
MAX_HISTORY_DAYS = 92
# Each distinct past range is its own entry, so cap them to keep memory bounded.
MAX_HISTORY_CACHED = 16
TIMEOUT_SECONDS = 15
# The archive takes about 20 seconds for a full range, longer when it is cold.
HISTORY_TIMEOUT_SECONDS = 50
FEET_PER_METER = 3.28084
COMPASS = (
    "north", "north-northeast", "northeast", "east-northeast",
    "east", "east-southeast", "southeast", "south-southeast",
    "south", "south-southwest", "southwest", "west-southwest",
    "west", "west-northwest", "northwest", "north-northwest",
)


class ForecastError(Exception):
    """A problem whose message is safe and useful to show to the user."""


@dataclass(frozen=True)
class Arc:
    """A range of wind directions, clockwise and inclusive.

    :param start_deg: First direction in degrees.
    :param end_deg: Last direction in degrees. Less than the start if the range crosses north.
    """

    start_deg: int
    end_deg: int


def in_arcs(degrees: float, arcs: tuple[Arc, ...]) -> bool:
    """Check whether a direction falls in any of several ranges.

    :param degrees: Direction in degrees.
    :param arcs: Ranges to check.
    :return: True if at least one range contains the direction.
    """
    for arc in arcs:
        # Measure clockwise from the start, so ranges that cross north work like any other.
        width = arc.end_deg - arc.start_deg
        if width < 0:
            width += 360
        if (degrees - arc.start_deg) % 360 <= width:
            return True
    return False


@dataclass(frozen=True)
class Site:
    """A launch, when to look at it, and what makes it flyable.

    Directions are where the wind blows from. One that is neither good nor maybe rules a day out.

    :param key: Short name used in addresses and tool calls.
    :param name: Human-readable launch name.
    :param latitude: Launch latitude in degrees.
    :param longitude: Launch longitude in degrees.
    :param timezone: IANA timezone of the launch.
    :param altitude_ft: Altitude above sea level to report wind at, near launch height.
    :param hour: Local hour (0-23) to report wind for.
    :param good_directions: Wind directions that suit launch.
    :param maybe_directions: Wind directions that might work. Good wins where they overlap.
    :param max_mph: Sustained wind above this rules a day out. Gusts are reported, never judged.
    :param aloft_altitudes_ft: Altitudes above launch to report, lowest first.
    :param aloft_warning_directions: Directions aloft that deserve a warning.
    :param aloft_warning_mph: Speed aloft at which those directions deserve a warning.
    :param info_url: The local club's page about the site.
    :param notes: What a pilot should know that the verdict doesn't cover.
    """

    key: str
    name: str
    latitude: float
    longitude: float
    timezone: str
    altitude_ft: int
    hour: int
    good_directions: tuple[Arc, ...]
    maybe_directions: tuple[Arc, ...]
    max_mph: int
    aloft_altitudes_ft: tuple[int, ...]
    aloft_warning_directions: tuple[Arc, ...]
    aloft_warning_mph: int
    info_url: str
    notes: str


# Limits follow each site's page at rmhpa.org, using the paraglider speeds. Where a page names
# compass points instead of degrees, each point covers its 45 degree sector.
ANY_DIRECTION = (Arc(0, 360),)
# Along the Front Range, west wind comes over the mountains behind launch and can rotor.
FRONT_RANGE_LEE = (Arc(203, 337),)

LOOKOUT = Site(
    key="lookout-golden",
    name="Lookout Mountain",
    latitude=39.746229,
    longitude=-105.240379,
    timezone="America/Denver",
    altitude_ft=6800,
    hour=12,
    good_directions=(Arc(23, 112),),
    # North can be turbulent just after takeoff. Southeast is poor, and dangerous when strong.
    maybe_directions=(Arc(338, 22), Arc(113, 157)),
    max_mph=15,
    aloft_altitudes_ft=(7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000),
    aloft_warning_directions=FRONT_RANGE_LEE,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/golden---lookout-mountain",
    notes="The club calls strong southeast wind, and any south or west wind, critically dangerous "
    "here. Midday is strongly thermic, with frequent thunderstorms from May to August.",
)

BOULDER = Site(
    key="boulder",
    name="Boulder Wonderland",
    latitude=40.0562,
    longitude=-105.3000,
    timezone="America/Denver",
    altitude_ft=6300,
    hour=12,
    good_directions=(Arc(34, 157),),
    # A tree on Upper launch can cause rotor in north-northeast wind.
    maybe_directions=(Arc(11, 33),),
    max_mph=15,
    aloft_altitudes_ft=(7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000),
    aloft_warning_directions=FRONT_RANGE_LEE,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/boulder---wonderland",
    notes="Judged at noon, when the club says only advanced pilots should launch. Mornings and "
    "late afternoons are gentler. Thunderstorms are common in flying season.",
)

MT_HERMAN = Site(
    key="mt-herman",
    name="Mt. Herman",
    latitude=39.0814,
    longitude=-104.9259,
    timezone="America/Denver",
    altitude_ft=9000,
    hour=12,
    # The club page gives two ranges for the north launch. Both call 40-75 ideal, so the rest of
    # the wider one, which reaches into the experts-only south launch's range, is a maybe.
    good_directions=(Arc(40, 75),),
    maybe_directions=(Arc(20, 160),),
    max_mph=10,
    aloft_altitudes_ft=(10000, 11000, 12000, 13000, 14000),
    aloft_warning_directions=FRONT_RANGE_LEE,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/mt.-herman",
    notes="Do not use the north launch in south wind. The south launch is only for pilots very "
    "experienced here. Midday can be very turbulent in spring and summer, and is for P3 and up.",
)

KENOSHA = Site(
    key="kenosha-pass",
    name="Kenosha Pass",
    latitude=39.4144,
    longitude=-105.7730,
    timezone="America/Denver",
    altitude_ft=10400,
    hour=12,
    good_directions=(Arc(147, 213),),
    # The club likes southwest wind aloft but lists only south-southeast to south-southwest slopes.
    maybe_directions=(Arc(214, 247),),
    max_mph=10,
    aloft_altitudes_ft=(11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/kenosha-pass",
    notes="The club wants light winds up to at least 18,000 ft and at least 3 mph on launch. "
    "Valley wind can build very quickly and thunderstorms are a serious concern. Private land "
    "borders the landing zone.",
)

LOVELAND = Site(
    key="loveland-pass",
    name="Loveland Pass",
    latitude=39.6675,
    longitude=-105.8647,
    timezone="America/Denver",
    altitude_ft=12850,
    hour=12,
    good_directions=(Arc(220, 320),),
    maybe_directions=(Arc(190, 340),),
    max_mph=10,
    aloft_altitudes_ft=(13000, 14000, 15000, 16000, 17000, 18000),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/loveland-pass",
    notes="Judged at noon, but most often flown around sunset. The club says to consider it only "
    "when winds aloft are very low.",
)

SITES = {site.key: site for site in (LOOKOUT, BOULDER, MT_HERMAN, KENOSHA, LOVELAND)}


def find_site(key: str | None) -> Site:
    """Look up a site by key.

    :param key: Site key such as "lookout-golden".
    :return: The matching site.
    """
    site = SITES.get((key or "").strip().lower())
    if site is None:
        # No default: a typo should never get a confident answer for the wrong hill.
        problem = "I don't know that site" if key else "I need a site"
        raise ForecastError(f"{problem}. Choose from: {', '.join(SITES)}.")
    return site


class Level(NamedTuple):
    """Wind at one height in a model's vertical profile.

    :param height_m: Height above sea level in meters.
    :param direction_deg: Direction the wind blows from, in degrees.
    :param speed_mph: Wind speed in mph.
    """

    height_m: float
    direction_deg: float
    speed_mph: float


@dataclass(frozen=True)
class ModelData:
    """Raw data fetched for one model.

    :param forecast: Decoded Open-Meteo forecast response.
    :param latest_run: Start time of the model's newest run, or None if unknown.
    :param archived: Whether this is past data from the archive.
    """

    forecast: dict
    latest_run: datetime | None
    archived: bool = False


@dataclass(frozen=True)
class Wind:
    """Wind at one height, rounded for display.

    :param direction_deg: Direction the wind blows from (1-360).
    :param direction: Compass name of the direction.
    :param speed_mph: Wind speed in mph.
    :param altitude_ft: Altitude above sea level in feet.
    """

    direction_deg: int
    direction: str
    speed_mph: int
    altitude_ft: int


@dataclass(frozen=True)
class ModelWind:
    """One model's answer.

    :param model: Model name, such as "HRRR".
    :param launch: Wind at the site's altitude, or None if the model has no forecast.
    :param surface: Wind 10 m above the model's own ground, which is usually well below launch.
    :param surface_gust_mph: Gust at the same height as `surface`, in mph.
    :param aloft: Winds at higher altitudes, lowest first.
    :param latest_run: ISO local time of the newest run on the server, if known.
    :param problem: Why there is no forecast, if there isn't one.
    """

    model: str
    launch: Wind | None = None
    surface: Wind | None = None
    surface_gust_mph: int | None = None
    aloft: list[Wind] = field(default_factory=list)
    latest_run: str | None = None
    problem: str | None = None


@dataclass(frozen=True)
class WindReport:
    """The full answer for one site and day.

    :param summary: Plain sentences suitable for reading aloud.
    :param site: Launch name.
    :param valid_time: ISO local time the forecast is for.
    :param altitude_ft: Altitude above sea level in feet.
    :param winds: One entry per model.
    :param verdict: "flyable", "maybe" or "not flyable", or None if no model has data.
    :param reasons: Which model, height and limit kept the day from being flyable.
    """

    summary: str
    site: str
    valid_time: str
    altitude_ft: int
    winds: list[ModelWind] = field(default_factory=list)
    verdict: str | None = None
    reasons: list[str] = field(default_factory=list)


class Problem(NamedTuple):
    """One of a site's limits that a wind misses.

    :param verdict: What it makes the day: "maybe" or "not flyable".
    :param reason: Phrase that follows "the wind", such as "is 24 mph, over the 20 mph limit".
    """

    verdict: str
    reason: str


@dataclass(frozen=True)
class DayOutlook:
    """Whether one day looks flyable.

    :param date: Local date, YYYY-MM-DD.
    :param verdict: "flyable", "maybe" or "not flyable", judged on direction and sustained speed.
    :param models_disagree: Whether one model rules the day out and another doesn't.
    :param winds: One entry per model.
    :param aloft_warning: Lowest wind above launch that meets the site's warning rule in any model,
        or None. It doesn't change the verdict.
    :param reasons: Which model, height and limit kept the day from being flyable.
    """

    date: str
    verdict: str
    models_disagree: bool
    winds: list[ModelWind]
    aloft_warning: Wind | None = None
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Outlook:
    """Flyability of every day the models reach.

    :param summary: Plain sentences suitable for reading aloud.
    :param site: Launch name.
    :param days: One entry per day, soonest first.
    """

    summary: str
    site: str
    days: list[DayOutlook]


@dataclass(frozen=True)
class PastDay:
    """One past day, kept brief so a long range stays readable.

    :param date: Local date, YYYY-MM-DD.
    :param verdict: "flyable", "maybe", "not flyable" or "no data".
    :param winds: Short phrase per model name.
    :param aloft_warning: Lowest wind above launch that meets the site's warning rule, if any.
    :param reasons: Which model, height and limit kept the day from being flyable.
    """

    date: str
    verdict: str
    winds: dict[str, str]
    aloft_warning: str | None = None
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class History:
    """Flyability of a range of past days.

    :param summary: Plain sentence counting the verdicts.
    :param site: Launch name.
    :param days: One entry per day, oldest first.
    """

    summary: str
    site: str
    days: list[PastDay]


@dataclass(frozen=True)
class Snapshot:
    """Everything needed to answer a question right now.

    :param now: Current local time at the launch.
    :param sunset: Today's sunset at the launch.
    :param fetched: Data per model in `MODELS` order, None where the fetch failed.
    """

    now: datetime
    sunset: datetime
    fetched: list[ModelData | None]


def compass_name(degrees: float, points: int = 16) -> str:
    """Name the nearest compass point.

    :param degrees: Direction in degrees.
    :param points: Compass precision, 8 or 16.
    :return: Name such as "west-northwest" (16 points) or "northwest" (8 points).
    """
    return COMPASS[:: 16 // points][round(degrees * points / 360) % points]


def build_profile(forecast: dict, index: int) -> list[Level]:
    """Collect the above-ground winds for one hour.

    :param forecast: Decoded Open-Meteo forecast response.
    :param index: Position of the hour in the hourly arrays.
    :return: Levels sorted by height; empty if the model has no data for the hour.
    """
    hourly = forecast["hourly"]
    ground_m = forecast["elevation"]
    candidates = [(f"{h}m", ground_m + h) for h in SURFACE_HEIGHTS_M]
    for pressure in PRESSURE_LEVELS_HPA:
        height = hourly[f"geopotential_height_{pressure}hPa"][index]
        # Models still publish numbers for pressure levels that are inside the hill. They are
        # extrapolated rather than forecast, so drop everything under the lowest real level.
        if height is not None and height > ground_m + SURFACE_HEIGHTS_M[0]:
            candidates.append((f"{pressure}hPa", height))

    levels = []
    for suffix, height in candidates:
        direction = hourly[f"wind_direction_{suffix}"][index]
        speed = hourly[f"wind_speed_{suffix}"][index]
        if direction is not None and speed is not None:
            levels.append(Level(height, direction, speed))
    return sorted(levels, key=lambda level: level.height_m)


def interpolate(levels: list[Level], height_m: float) -> Level | None:
    """Estimate the wind at a height from the levels around it.

    :param levels: Profile sorted by height.
    :param height_m: Target height above sea level in meters.
    :return: Wind at the target height, or None if the profile doesn't reach it.
    """
    if not levels or height_m > levels[-1].height_m:
        return None
    # A target at or under the model's lowest level gets the near-surface wind, the closest
    # thing the model has to an answer there.
    if height_m <= levels[0].height_m:
        return levels[0]

    upper_index = next(i for i, level in enumerate(levels) if level.height_m >= height_m)
    lower, upper = levels[upper_index - 1], levels[upper_index]
    weight = (height_m - lower.height_m) / (upper.height_m - lower.height_m)

    # Blend east/north components, not angles: averaging 350 and 10 degrees as numbers gives
    # 180, the exact opposite of the right answer.
    def blend(component) -> float:
        low = lower.speed_mph * component(math.radians(lower.direction_deg))
        high = upper.speed_mph * component(math.radians(upper.direction_deg))
        return low + weight * (high - low)

    east, north = blend(math.sin), blend(math.cos)
    return Level(height_m, math.degrees(math.atan2(east, north)) % 360, math.hypot(east, north))


def to_wind(level: Level) -> Wind:
    """Round a profile level for display.

    :param level: Wind at one height.
    :return: The same wind in feet and whole numbers.
    """
    return Wind(
        direction_deg=round(level.direction_deg) % 360 or 360,
        direction=compass_name(level.direction_deg),
        speed_mph=round(level.speed_mph),
        altitude_ft=round(level.height_m * FEET_PER_METER),
    )


def read_wind(name: str, data: ModelData | None, site: Site, day: date) -> ModelWind:
    """Turn one model's raw data into an answer.

    :param name: Model name.
    :param data: Fetched data, or None if the fetch failed.
    :param site: Launch, altitude and hour of interest.
    :param day: Local day of interest.
    :return: The model's winds, with `problem` set if there is no forecast.
    """
    if data is None:
        return ModelWind(name, problem="could not be reached")

    run = data.latest_run.isoformat() if data.latest_run else None
    problem = "has no data for that day" if data.archived else "has no forecast for that time yet"
    no_forecast = ModelWind(name, latest_run=run, problem=problem)
    target = f"{day.isoformat()}T{site.hour:02d}:00"
    hourly = data.forecast["hourly"]
    if target not in hourly["time"]:
        return no_forecast
    index = hourly["time"].index(target)
    profile = build_profile(data.forecast, index)
    launch = interpolate(profile, site.altitude_ft / FEET_PER_METER)
    if launch is None:
        return no_forecast

    # The 10 m level can be missing on its own, so check that the lowest level really is it.
    has_surface = profile[0].height_m == data.forecast["elevation"] + SURFACE_HEIGHTS_M[0]
    gust = hourly["wind_gusts_10m"][index]
    aloft = [interpolate(profile, altitude / FEET_PER_METER) for altitude in site.aloft_altitudes_ft]
    return ModelWind(
        model=name,
        launch=to_wind(launch),
        surface=to_wind(profile[0]) if has_surface else None,
        surface_gust_mph=None if gust is None else round(gust),
        aloft=[to_wind(level) for level in aloft if level],
        latest_run=run,
    )


def parse_day(text: str, today: date) -> date:
    """Read a day the user typed or said.

    :param text: "yesterday", "today", "tomorrow" or a YYYY-MM-DD date.
    :param today: Current local date at the launch.
    :return: The day, no earlier than the archive reaches.
    """
    text = text.strip().lower()
    offsets = {"yesterday": -1, "today": 0, "tomorrow": 1}
    if text in offsets:
        return today + timedelta(days=offsets[text])
    try:
        day = date.fromisoformat(text)
    except ValueError:
        raise ForecastError(
            "I need a date like 2027-05-14, or yesterday, today or tomorrow."
        ) from None
    if day < HISTORY_START:
        raise ForecastError(f"The records only go back to {HISTORY_START:%B %-d, %Y}.")
    return day


def choose_day(requested: str | None, now: datetime, sunset: datetime) -> date:
    """Work out which day the user means.

    :param requested: Anything `parse_day` accepts, or None/blank for the default.
    :param now: Current local time at the launch.
    :param sunset: Today's sunset at the launch.
    :return: The chosen day.
    """
    today = now.date()
    text = (requested or "").strip().lower()
    if not text:
        return today + timedelta(days=1) if now >= sunset else today
    day = parse_day(text, today)
    if day >= today + timedelta(days=FORECAST_DAYS):
        raise ForecastError("That's too far out. These models only reach about two to three days.")
    return day


def describe_wind(wind: Wind) -> str:
    """Phrase one wind briefly.

    :param wind: Wind to describe.
    :return: 8-point direction and speed, such as "northwest 16", or "calm".
    """
    if wind.speed_mph == 0:
        return "calm"
    return f"{compass_name(wind.direction_deg, points=8)} {wind.speed_mph}"


def describe_overall(winds: list[ModelWind]) -> str | None:
    """Boil the models down to a phrase such as "strong northwest, gusty".

    :param winds: One entry per model.
    :return: Strength and 8-point direction at launch altitude, plus "gusty" if any model is, or
        None if no model has a forecast.
    """
    launches = [wind.launch for wind in winds if wind.launch]
    if not launches:
        return None
    # Follow the windiest model rather than an average, so a strong forecast is never hidden by
    # a mild one.
    strongest = max(launches, key=lambda wind: wind.speed_mph)
    speed = strongest.speed_mph
    if speed == 0:
        phrase = "calm"
    else:
        strength = "light" if speed < 7 else "medium" if speed <= STRONG_MPH else "strong"
        phrase = f"{strength} {compass_name(strongest.direction_deg, points=8)}"
    # Compare the gust with the surface wind, not the launch wind: both are at the same height,
    # so the gap shows gustiness rather than the change in wind with altitude.
    gusty = any(
        wind.surface
        and wind.surface_gust_mph is not None
        and wind.surface_gust_mph - wind.surface.speed_mph > GUSTY_SPREAD_MPH
        for wind in winds
    )
    return f"{phrase}, gusty" if gusty else phrase


def describe_model(wind: ModelWind) -> str:
    """Phrase one model's forecast, surface first and then launch altitude.

    :param wind: A model that has a forecast.
    :return: Phrase such as "surface northwest 7 gusting 10, 6800 northwest 16".
    """
    parts = []
    if wind.surface:
        surface = f"surface {describe_wind(wind.surface)}"
        if wind.surface_gust_mph is not None and wind.surface_gust_mph > wind.surface.speed_mph:
            surface += f" gusting {wind.surface_gust_mph}"
        parts.append(surface)
    parts.append(f"{wind.launch.altitude_ft} {describe_wind(wind.launch)}")
    return ", ".join(parts)


def summarize(site: Site, day: date, now: datetime, winds: list[ModelWind]) -> str:
    """Write the spoken answer, kept short because Siri reads all of it.

    :param site: Launch, altitude and hour of interest.
    :param day: Local day the forecast is for.
    :param now: Current local time at the launch.
    :param winds: One entry per model.
    :return: Plain sentences with no symbols a speech engine would stumble on.
    """
    days_out = (day - now.date()).days
    if days_out < -1:
        # A weekday alone is ambiguous in the past, so give the date.
        day_name = day.strftime("%B %-d" if day.year == now.year else "%B %-d, %Y")
    else:
        names = {-1: "Yesterday", 0: "Today", 1: "Tomorrow"}
        day_name = names.get(days_out, day.strftime("%A"))
    hour = "noon" if site.hour == 12 else datetime(2000, 1, 1, site.hour).strftime("%-I %p")
    # The day stays in because the default switches at sunset, so it isn't always obvious.
    overall = describe_overall(winds)
    parts = [f"{day_name} at {hour}: {overall}." if overall else f"{day_name} at {hour}."]
    if days_out < 0 and overall:
        verdict = judge_day(day, winds, site).verdict
        parts.insert(0, f"{day_name} was {'a maybe' if verdict == 'maybe' else verdict}.")
    for wind in winds:
        name = SPOKEN_NAMES.get(wind.model, wind.model)
        if wind.launch is None:
            parts.append(f"{name} {wind.problem}.")
        else:
            parts.append(f"{name}: {describe_model(wind)}.")
    return " ".join(parts)


def find_problems(wind: Wind, site: Site) -> list[Problem]:
    """List each of the site's limits that a wind misses.

    :param wind: Wind to check.
    :param site: Launch whose rules apply.
    :return: One entry per missed limit; empty if the wind is flyable.
    """
    problems = []
    if wind.speed_mph > site.max_mph:
        reason = f"is {wind.speed_mph} mph, over the {site.max_mph} mph limit"
        problems.append(Problem("not flyable", reason))
    # A calm wind has no meaningful direction, so it can't rule a day out.
    if wind.speed_mph > 0 and not in_arcs(wind.direction_deg, site.good_directions):
        direction = compass_name(wind.direction_deg, points=8)
        described = f"is {direction} ({wind.direction_deg} degrees)"
        if in_arcs(wind.direction_deg, site.maybe_directions):
            problems.append(Problem("maybe", f"{described}, which is only a maybe"))
        else:
            problems.append(Problem("not flyable", f"{described}, which is not flyable"))
    return problems


def judge_wind(wind: Wind, site: Site) -> str:
    """Rate one wind by direction and sustained speed.

    :param wind: Wind to rate.
    :param site: Launch whose rules apply.
    :return: "flyable", "maybe" or "not flyable".
    """
    verdicts = {problem.verdict for problem in find_problems(wind, site)}
    return next((v for v in ("not flyable", "maybe") if v in verdicts), "flyable")


def explain_verdict(winds: list[ModelWind], site: Site) -> list[str]:
    """Say which model, height and limit kept a day from being flyable.

    :param winds: One entry per model.
    :param site: Launch whose rules apply.
    :return: Reasons such as "HRRR surface wind is 24 mph, over the 20 mph limit"; empty if every
        model says flyable.
    """
    return [
        f"{model.model} {height} wind {problem.reason}"
        for model in winds
        if model.launch
        for height, wind in (("surface", model.surface), (f"{site.altitude_ft} ft", model.launch))
        if wind
        for problem in find_problems(wind, site)
    ]


def judge_model(wind: ModelWind, site: Site) -> str:
    """Rate one model's forecast.

    :param wind: A model that has a forecast.
    :param site: Launch whose rules apply.
    :return: "flyable", "maybe" or "not flyable".
    """
    # Take the worse of surface and launch altitude. A good surface wind under an opposing wind
    # higher up can put launch in the lee, and the launch-altitude wind is the nearer of the two
    # to where people actually fly.
    verdicts = {judge_wind(w, site) for w in (wind.surface, wind.launch) if w}
    return next(v for v in ("not flyable", "maybe", "flyable") if v in verdicts)


def find_aloft_warning(winds: list[ModelWind], site: Site) -> Wind | None:
    """Find the lowest wind above launch that the site warns about.

    :param winds: One entry per model.
    :param site: Launch whose rules apply.
    :return: The lowest such wind in any model, the stronger one if two models tie, or None.
    """
    matches = [
        wind
        for model in winds
        for wind in model.aloft
        if wind.speed_mph >= site.aloft_warning_mph
        and in_arcs(wind.direction_deg, site.aloft_warning_directions)
    ]
    return min(matches, key=lambda w: (w.altitude_ft, -w.speed_mph), default=None)


def judge_day(day: date, winds: list[ModelWind], site: Site) -> DayOutlook:
    """Combine the models into one verdict.

    :param day: Local day.
    :param winds: One entry per model, at least one with a forecast.
    :param site: Launch whose rules apply.
    :return: The day's outlook.
    """
    verdicts = {judge_model(wind, site) for wind in winds if wind.launch}
    disagree = "not flyable" in verdicts and len(verdicts) > 1
    verdict = verdicts.pop() if len(verdicts) == 1 else "maybe"
    warning = find_aloft_warning(winds, site)
    reasons = explain_verdict(winds, site)
    return DayOutlook(day.isoformat(), verdict, disagree, winds, warning, reasons)


def describe_flying_wind(wind: ModelWind, site: Site) -> str:
    """Phrase one model's wind for the outlook, such as "northeast 5 gusting 12".

    :param wind: A model that has a forecast.
    :param site: Launch whose rules apply.
    :return: Surface wind and gust, plus the launch-altitude wind when it changes the picture.
    """
    if wind.surface is None:
        return f"{describe_wind(wind.launch)} at {wind.launch.altitude_ft}"
    phrase = describe_wind(wind.surface)
    if wind.surface_gust_mph is not None and wind.surface_gust_mph > wind.surface.speed_mph:
        phrase += f" gusting {wind.surface_gust_mph}"
    # Mention the higher wind only when the surface numbers would mislead without it.
    differs = judge_wind(wind.launch, site) != judge_wind(wind.surface, site)
    if differs or wind.launch.speed_mph > STRONG_MPH:
        phrase += f", with {describe_wind(wind.launch)} at {wind.launch.altitude_ft}"
    return phrase


def join_words(words: list[str]) -> str:
    """Join words as in speech.

    :param words: At least one word.
    :return: Text such as "Friday, Saturday and Sunday".
    """
    return " and ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


def summarize_outlook(days: list[DayOutlook], now: datetime, site: Site) -> str:
    """Write the spoken outlook.

    :param days: Outlook per day, soonest first; at least one.
    :param now: Current local time at the launch.
    :param site: Launch whose rules apply.
    :return: Plain sentences listing the possible days and their winds.
    """

    def name(outlook: DayOutlook) -> str:
        day = date.fromisoformat(outlook.date)
        return {0: "today", 1: "tomorrow"}.get((day - now.date()).days, day.strftime("%A"))

    def sentence(text: str) -> str:
        return text[0].upper() + text[1:] + "."

    flyable = [day for day in days if day.verdict == "flyable"]
    maybe = [day for day in days if day.verdict == "maybe"]
    parts = []
    if flyable:
        verb = "is" if len(flyable) == 1 else "are"
        parts.append(sentence(f"{join_words([name(day) for day in flyable])} {verb} flyable"))
    elif len(days) == 1:
        parts.append(sentence(f"{name(days[0])} is not {'clearly ' if maybe else ''}flyable"))
    else:
        clearly = "clearly " if maybe else ""
        parts.append(f"None of the next {len(days)} days are {clearly}flyable.")
    if maybe:
        verb = "is a maybe" if len(maybe) == 1 else "are maybes"
        parts.append(sentence(f"{join_words([name(day) for day in maybe])} {verb}"))

    for day in days:
        if day.verdict == "not flyable":
            continue
        warning = ""
        if day.aloft_warning:
            altitude = f"{day.aloft_warning.altitude_ft // 1000}k"
            warning = f", but wind at {altitude} is {describe_wind(day.aloft_warning)}"
        usable = [wind for wind in day.winds if wind.launch]
        if day.models_disagree:
            views = [
                f"{SPOKEN_NAMES.get(w.model, w.model)} {describe_flying_wind(w, site)}"
                for w in usable
            ]
            parts.append(sentence(f"{name(day)}, models disagree: {'; '.join(views)}{warning}"))
        else:
            # Quote the windiest model, so a mild forecast never hides a strong one.
            windiest = max(
                usable,
                key=lambda w: max(
                    w.launch.speed_mph,
                    w.surface.speed_mph if w.surface else 0,
                    w.surface_gust_mph or 0,
                ),
            )
            parts.append(sentence(f"{name(day)} is {describe_flying_wind(windiest, site)}{warning}"))
    return " ".join(parts)


def local_now(site: Site, now: datetime | None) -> datetime:
    """Get the current time at a launch.

    :param site: Launch whose timezone applies.
    :param now: Time to use instead of the clock, for tests.
    :return: Time in the launch's timezone.
    """
    zone = ZoneInfo(site.timezone)
    return (now or datetime.now(zone)).astimezone(zone)


class Forecaster:
    """Fetches, caches and answers."""

    def __init__(self, client: httpx.AsyncClient | None = None):
        """Set up an empty cache.

        :param client: HTTP client to use; a default one is created if omitted.
        """
        self._client = client or httpx.AsyncClient(timeout=TIMEOUT_SECONDS)
        self._cache: dict[tuple[Site, str], tuple[float, ModelData]] = {}
        self._history: dict[tuple[Site, str, date, date], ModelData] = {}
        self._lock = asyncio.Lock()

    async def _get_json(
        self, url: str, params: dict | None = None, timeout: float = TIMEOUT_SECONDS
    ) -> dict:
        """Fetch and decode one JSON document.

        :param url: Address to fetch.
        :param params: Query parameters.
        :param timeout: Seconds to wait before giving up.
        :return: Decoded body.
        """
        response = await self._client.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        return response.json()

    async def _latest_run(self, model_id: str, timezone: str) -> datetime | None:
        """Look up when the model's newest run started.

        :param model_id: Open-Meteo model identifier.
        :param timezone: IANA timezone to express the time in.
        :return: Run start time, or None if it can't be determined.
        """
        # This is the newest run on the server. A forecast hour beyond that run's range is
        # filled from an earlier, longer run, so treat it as "how current", not provenance.
        try:
            meta = await self._get_json(META_URL.format(model=model_id))
            stamp = meta["last_run_initialisation_time"]
            return datetime.fromtimestamp(stamp, ZoneInfo(timezone))
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

    async def _fetch(self, site: Site, model_id: str) -> ModelData | None:
        """Get one model's data, from cache when fresh.

        :param site: Launch to fetch for.
        :param model_id: Open-Meteo model identifier.
        :return: Fetched data, or None if Open-Meteo failed.
        """
        cached = self._cache.get((site, model_id))
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1]

        params = self._params(site, model_id) | {"forecast_days": FORECAST_DAYS}
        try:
            forecast, run = await asyncio.gather(
                self._get_json(FORECAST_URL, params), self._latest_run(model_id, site.timezone)
            )
        except (httpx.HTTPError, ValueError):
            return None
        data = ModelData(forecast, run)
        self._cache[(site, model_id)] = (time.monotonic(), data)
        return data

    async def _fetch_past(
        self, site: Site, model_id: str, start: date, end: date
    ) -> ModelData | None:
        """Get one model's archived data.

        :param site: Launch to fetch for.
        :param model_id: Open-Meteo model identifier.
        :param start: First local day.
        :param end: Last local day, inclusive.
        :return: Fetched data, or None if Open-Meteo failed.
        """
        key = (site, model_id, start, end)
        if key in self._history:
            return self._history[key]
        params = self._params(site, model_id) | {
            "start_date": start.isoformat(), "end_date": end.isoformat(),
        }
        try:
            forecast = await self._get_json(HISTORY_URL, params, HISTORY_TIMEOUT_SECONDS)
        except (httpx.HTTPError, ValueError):
            return None
        data = ModelData(forecast, None, archived=True)
        while len(self._history) >= MAX_HISTORY_CACHED:
            self._history.pop(next(iter(self._history)))
        self._history[key] = data
        return data

    @staticmethod
    def _params(site: Site, model_id: str) -> dict:
        """Build the query shared by live and archived requests.

        :param site: Launch to fetch for.
        :param model_id: Open-Meteo model identifier.
        :return: Query parameters, without the dates.
        """
        suffixes = [f"{h}m" for h in SURFACE_HEIGHTS_M]
        suffixes += [f"{p}hPa" for p in PRESSURE_LEVELS_HPA]
        variables = [f"wind_{kind}_{s}" for s in suffixes for kind in ("speed", "direction")]
        variables.append("wind_gusts_10m")
        variables += [f"geopotential_height_{p}hPa" for p in PRESSURE_LEVELS_HPA]
        return {
            "latitude": site.latitude,
            "longitude": site.longitude,
            "timezone": site.timezone,
            "models": model_id,
            "hourly": ",".join(variables),
            "daily": "sunset",
            "wind_speed_unit": "mph",
            # The default picks a cell of similar elevation, which can be miles from launch.
            "cell_selection": "nearest",
            # "nan" turns off Open-Meteo's terrain correction, so `elevation` in the response is
            # the model's own ground height. The 10 m and 80 m winds are relative to that.
            "elevation": "nan",
        }

    async def _snapshot(self, site: Site, now: datetime | None) -> Snapshot:
        """Load every model along with the local time and sunset.

        :param site: Launch to load.
        :param now: Current time, or None to use the clock.
        :return: The loaded data.
        """
        now = local_now(site, now)
        # The lock makes simultaneous first requests share one fetch instead of each hitting
        # Open-Meteo.
        async with self._lock:
            fetched = await asyncio.gather(*(self._fetch(site, m) for m in MODELS.values()))

        for data in fetched:
            if data:
                daily = data.forecast["daily"]
                sunset = dict(zip(daily["time"], daily["sunset"])).get(now.date().isoformat())
                if sunset:
                    sunset_time = datetime.fromisoformat(sunset).replace(tzinfo=now.tzinfo)
                    return Snapshot(now, sunset_time, fetched)
        raise ForecastError("The weather service isn't responding. Try again in a few minutes.")

    async def _past(self, site: Site, start: date, end: date) -> list[ModelData | None]:
        """Load archived data for every model.

        :param site: Launch to load.
        :param start: First local day.
        :param end: Last local day, inclusive.
        :return: Data per model in `MODELS` order.
        """
        fetched = await asyncio.gather(
            *(self._fetch_past(site, m, start, end) for m in MODELS.values())
        )
        if not any(fetched):
            raise ForecastError("The weather service isn't responding. Try again in a few minutes.")
        return fetched

    async def report(
        self, site: Site, requested_day: str | None = None, now: datetime | None = None
    ) -> WindReport:
        """Answer "what's the wind at launch height?" for one day.

        :param site: Launch, altitude and hour of interest.
        :param requested_day: Anything `parse_day` accepts, or None for the default.
        :param now: Current time, overridable for tests.
        :return: Winds from every model plus a spoken summary.
        """
        now = local_now(site, now)
        day = parse_day(requested_day, now.date()) if (requested_day or "").strip() else None
        if day and day < now.date():
            fetched = await self._past(site, day, day)
        else:
            snapshot = await self._snapshot(site, now)
            day = choose_day(requested_day, now, snapshot.sunset)
            fetched = snapshot.fetched
        winds = [read_wind(name, data, site, day) for name, data in zip(MODELS, fetched)]
        has_data = any(wind.launch for wind in winds)
        return WindReport(
            summary=summarize(site, day, now, winds),
            site=site.name,
            valid_time=datetime(
                day.year, day.month, day.day, site.hour, tzinfo=now.tzinfo
            ).isoformat(),
            altitude_ft=site.altitude_ft,
            winds=winds,
            verdict=judge_day(day, winds, site).verdict if has_data else None,
            reasons=explain_verdict(winds, site),
        )

    async def outlook(self, site: Site, now: datetime | None = None) -> Outlook:
        """Answer "which days may be flyable?" as far out as the models reach.

        :param site: Launch, altitude and hour of interest.
        :param now: Current time, overridable for tests.
        :return: A verdict per day plus a spoken summary.
        """
        snapshot = await self._snapshot(site, now)
        first = choose_day(None, snapshot.now, snapshot.sunset)
        days = []
        for offset in range(FORECAST_DAYS):
            day = first + timedelta(days=offset)
            winds = [
                read_wind(name, data, site, day) for name, data in zip(MODELS, snapshot.fetched)
            ]
            # RRFS reaches furthest, so in practice this stops where RRFS does.
            if not any(wind.launch for wind in winds):
                break
            days.append(judge_day(day, winds, site))
        if not days:
            raise ForecastError("The models have no forecast yet. Try again later.")
        return Outlook(summarize_outlook(days, snapshot.now, site), site.name, days)

    async def history(
        self, site: Site, start: str, end: str | None = None, now: datetime | None = None
    ) -> History:
        """Answer "which past days were flyable?".

        :param site: Launch, altitude and hour of interest.
        :param start: First day, in any form `parse_day` accepts.
        :param end: Last day, inclusive; yesterday if omitted.
        :param now: Current time, overridable for tests.
        :return: A brief verdict per day.
        """
        today = local_now(site, now).date()
        first, last = parse_day(start, today), parse_day(end or "yesterday", today)
        if last >= today:
            raise ForecastError("Past days have to end by yesterday.")
        if first > last:
            raise ForecastError("The first day has to come before the last day.")
        if (last - first).days >= MAX_HISTORY_DAYS:
            raise ForecastError(f"I can look at up to {MAX_HISTORY_DAYS} days at a time.")

        fetched = await self._past(site, first, last)
        days = []
        for offset in range((last - first).days + 1):
            day = first + timedelta(days=offset)
            winds = [read_wind(name, data, site, day) for name, data in zip(MODELS, fetched)]
            phrases = {
                wind.model: describe_model(wind) if wind.launch else wind.problem for wind in winds
            }
            if not any(wind.launch for wind in winds):
                days.append(PastDay(day.isoformat(), "no data", phrases))
                continue
            outlook = judge_day(day, winds, site)
            aloft = outlook.aloft_warning
            warning = f"{describe_wind(aloft)} at {aloft.altitude_ft}" if aloft else None
            days.append(PastDay(outlook.date, outlook.verdict, phrases, warning, outlook.reasons))

        counts = Counter(day.verdict for day in days)
        verdicts = ("flyable", "maybe", "not flyable", "no data")
        tally = ", ".join(f"{counts[v]} {v}" for v in verdicts if counts[v])
        return History(f"{first} to {last}: {tally}.", site.name, days)
