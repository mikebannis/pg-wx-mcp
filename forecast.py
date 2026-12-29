"""Wind at a fixed altitude above a launch, from the HRRR and RRFS models.

Data comes from Open-Meteo, which serves both models as JSON. The flow for one request is:

1. Fetch a few days of hourly wind for each model. Copies are reused for half an hour, or for a few
   hours, labeled as old, if Open-Meteo is down.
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
import logging
import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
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
# Wind under the first is light, and over the second is strong.
MEDIUM_MPH = 7
STRONG_MPH = 15
# Best to worst.
VERDICTS = ("flyable", "maybe", "not flyable")
FORECAST_DAYS = 5
CACHE_SECONDS = 1800
# How old a saved forecast can get and still be used, labeled as old, when Open-Meteo is down.
STALE_SECONDS = 3 * 3600
# While serving a saved forecast, how long to wait between attempts to replace it.
RETRY_SECONDS = 60
# Open-Meteo's license requires credit.
SOURCE = "Weather data by Open-Meteo.com (CC BY 4.0), from NOAA's HRRR and RRFS models"
# When winds above the surface start in the archive. Asking for earlier days returns only blanks,
# and can still take 20 seconds.
HISTORY_STARTS = {"ncep_hrrr_conus": date(2021, 3, 23), "ncep_rrfs_conus": date(2026, 9, 26)}
HISTORY_START = min(HISTORY_STARTS.values())
MAX_HISTORY_DAYS = 92
# Each distinct past range is its own entry, so cap them to keep memory bounded.
MAX_HISTORY_CACHED = 16
TIMEOUT_SECONDS = 15
# The archive takes about 20 seconds for a full range, longer when it is cold.
HISTORY_TIMEOUT_SECONDS = 50
# How long to leave the archive alone after it times out or refuses a request.
HISTORY_PAUSE_SECONDS = 60
FEET_PER_METER = 3.28084
EARTH_RADIUS_MILES = 3958.8
MAX_RADIUS_MILES = 500
# Sites loaded at once in a search. Each one takes several requests to Open-Meteo.
MAX_SITES_AT_ONCE = 5
COMPASS = (
    "north", "north-northeast", "northeast", "east-northeast",
    "east", "east-southeast", "southeast", "south-southeast",
    "south", "south-southwest", "southwest", "west-southwest",
    "west", "west-northwest", "northwest", "north-northwest",
)

logger = logging.getLogger(__name__)
# httpx logs whole addresses, which run to thousands of characters here. `_get_json` logs instead.
logging.getLogger("httpx").setLevel(logging.WARNING)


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
class Launch:
    """One place to take off from at a site.

    Directions are where the wind blows from. One that is neither good nor maybe rules it out.

    :param name: Name without the word "launch", such as "North".
    :param good_directions: Wind directions that suit it.
    :param maybe_directions: Wind directions that might work. Good wins where they overlap.
    :param experts_only: Whether the club reserves it for pilots very experienced there. It then
        never counts as better than a maybe.
    """

    name: str
    good_directions: tuple[Arc, ...]
    maybe_directions: tuple[Arc, ...] = ()
    experts_only: bool = False


@dataclass(frozen=True)
class Site:
    """A launch, when to look at it, and what makes it flyable.

    A day is as good as its best launch. All launches share one forecast, because they sit closer
    together than the models' 3 km grid can tell apart.

    :param key: Short name used in addresses and tool calls.
    :param name: Human-readable launch name.
    :param latitude: Launch latitude in degrees.
    :param longitude: Launch longitude in degrees.
    :param timezone: IANA timezone of the launch.
    :param altitude_ft: Altitude above sea level to report wind at, near launch height.
    :param hour: Local hour (0-23) to report wind for.
    :param launches: Places to take off from, most used first.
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
    launches: tuple[Launch, ...]
    max_mph: int
    aloft_altitudes_ft: tuple[int, ...]
    aloft_warning_directions: tuple[Arc, ...]
    aloft_warning_mph: int
    info_url: str
    notes: str


# Limits follow each site's page at rmhpa.org, using the paraglider speeds. "Ideal" there is good
# here, and "okay" is maybe. Where a page names compass points, each covers its 45 degree sector.
# Altitudes a page leaves out are the USGS ground elevation at its launch coordinates.
ANY_DIRECTION = (Arc(0, 360),)
# Along the Front Range, west wind comes over the mountains behind launch and can rotor.
FRONT_RANGE_LEE = (Arc(203, 337),)


def up_to_18k(altitude_ft: int) -> tuple[int, ...]:
    """List every 1,000 ft above a launch, up to the 18,000 ft the club uses for mountain sites.

    :param altitude_ft: Launch altitude in feet.
    :return: Altitudes in feet, lowest first.
    """
    return tuple(range(altitude_ft // 1000 * 1000 + 1000, 19000, 1000))


LOOKOUT = Site(
    key="lookout-golden",
    name="Lookout Mountain",
    latitude=39.746229,
    longitude=-105.240379,
    timezone="America/Denver",
    altitude_ft=6800,
    hour=12,
    launches=(
        Launch("North", (Arc(45, 90),), (Arc(360, 135),)),
        Launch("South", (Arc(55, 100),), (Arc(45, 145),)),
        Launch("Mid", (Arc(55, 100),), (Arc(45, 100),), experts_only=True),
    ),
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
    launches=(
        # A tree here can cause rotor in north-northeast wind.
        Launch("Upper", (Arc(34, 157),), (Arc(11, 33),)),
        Launch("Three-Quarter", (Arc(23, 157),)),
        Launch("Halfway Bench", (Arc(23, 157),)),
        Launch("South", (Arc(23, 112),)),
    ),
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
    launches=(
        # The club page gives two ranges for this launch. Both call 40-75 ideal, so the rest of the
        # wider one is a maybe.
        Launch("North", (Arc(40, 75),), (Arc(20, 160),)),
        Launch("South", (Arc(130, 150),), (Arc(120, 160),), experts_only=True),
    ),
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
    # The club likes southwest wind aloft but lists only south-southeast to south-southwest slopes.
    launches=(Launch("Main", (Arc(147, 213),), (Arc(214, 247),)),),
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
    launches=(Launch("Main", (Arc(220, 320),), (Arc(190, 340),)),),
    max_mph=10,
    aloft_altitudes_ft=(13000, 14000, 15000, 16000, 17000, 18000),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/loveland-pass",
    notes="Judged at noon, but most often flown around sunset. The club says to consider it only "
    "when winds aloft are very low.",
)

COPPER = Site(
    key="copper-mountain",
    name="Copper Mountain",
    latitude=39.4734,
    longitude=-106.1574,
    timezone="America/Denver",
    altitude_ft=12210,
    hour=12,
    launches=(
        # The page gives no wind directions, only that launch faces west, so nothing beats a maybe.
        Launch("Hallelujah Ridge", (), (Arc(248, 292),)),
    ),
    max_mph=12,
    aloft_altitudes_ft=up_to_18k(12210),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/copper-mountain",
    notes="Open only on limited days, mostly in winter, with ski patrol and a site "
    "coordinator. P4 and up. The club gives no wind directions, only that launch "
    "faces west, so no day is better than a maybe.",
)

GLENWOOD_LOOKOUT = Site(
    key="glenwood-lookout",
    name="Glenwood Lookout Mountain",
    latitude=39.5428,
    longitude=-107.3003,
    timezone="America/Denver",
    altitude_ft=7920,
    hour=16,
    launches=(
        Launch("North", (Arc(250, 285),), (Arc(240, 285),)),
        Launch("Middle", (Arc(220, 270),), (Arc(180, 270),)),
        Launch("South", (Arc(180, 230),), (Arc(120, 270),)),
    ),
    max_mph=15,
    aloft_altitudes_ft=up_to_18k(7920),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/glenwood---lookout-mtn",
    notes="Not the Lookout Mountain in Golden. Judged at 4 PM, since the club favors late "
    "afternoon and evening. P3 and up. Thunderstorms are common after noon, and "
    "valley wind can cut an already long glide to the only landing zone.",
)

CRESTED_BUTTE = Site(
    key="crested-butte",
    name="Crested Butte",
    latitude=38.8897,
    longitude=-106.9455,
    timezone="America/Denver",
    altitude_ft=11300,
    hour=12,
    launches=(
        Launch("Brown's", (Arc(270, 310),), (Arc(250, 325),)),
    ),
    max_mph=20,
    aloft_altitudes_ft=up_to_18k(11300),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/crested-butte",
    notes="Needs a local guide pilot, site paperwork and usually P4. The club says any "
    "southerly wind is not good.",
)

BELLYACHE = Site(
    key="bellyache",
    name="Bellyache",
    latitude=39.6600,
    longitude=-106.6576,
    timezone="America/Denver",
    altitude_ft=8680,
    hour=9,
    launches=(
        # The page says launch works from southeast through north to north-northwest, but calls
        # anything outside southeast through north unfavorable.
        Launch("Main", (Arc(338, 157),), (Arc(326, 337),)),
    ),
    max_mph=15,
    aloft_altitudes_ft=up_to_18k(8680),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/bellyache",
    notes="A morning site, judged at 9 AM. West wind usually mixes down by noon. Private "
    "property, open only through the club's relationship with the landowner. Wind at "
    "the landing zone can be west when launch is east.",
)

PEAK_6 = Site(
    key="peak-6",
    name="Peak 6",
    latitude=39.4957,
    longitude=-106.1120,
    timezone="America/Denver",
    altitude_ft=12380,
    hour=9,
    launches=(
        Launch("Main", (Arc(240, 300),), (Arc(250, 310),)),
    ),
    max_mph=10,
    aloft_altitudes_ft=up_to_18k(12380),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/peak-6",
    notes="Judged at 9 AM, since mornings are the usual time. Wind can build quickly by 10 "
    "AM. High altitude. Check the club page for landing rules at the Far East lot.",
)

GLENWOOD_RED = Site(
    key="glenwood-red-mountain",
    name="Glenwood Red Mountain",
    latitude=39.5331,
    longitude=-107.3417,
    timezone="America/Denver",
    altitude_ft=7460,
    hour=9,
    launches=(
        Launch("Main", (Arc(60, 120),), (Arc(30, 130),)),
    ),
    max_mph=10,
    aloft_altitudes_ft=up_to_18k(7460),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/glenwood---red-mtn",
    notes="Judged at 9 AM, since the club says it is usually best until about 10 AM. Access "
    "is a private road, by the Glenwood Paragliding truck or on foot. Landing wind "
    "can switch without warning.",
)

WILLIAMS = Site(
    key="williams-peak",
    name="Williams Peak",
    latitude=39.9189,
    longitude=-106.2861,
    timezone="America/Denver",
    altitude_ft=9450,
    hour=16,
    launches=(
        # The page gives one ideal direction per launch. Each covers its 45 degree sector here.
        Launch("Lower", (Arc(228, 272),), (Arc(200, 300),)),
        Launch("Upper", (Arc(178, 222),), (Arc(160, 225),)),
        Launch("Dinosaur", (Arc(293, 337),), (Arc(270, 340),)),
    ),
    max_mph=15,
    aloft_altitudes_ft=up_to_18k(9450),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/williams-peak",
    notes="Judged at 4 PM and at Lower launch's 9,450 ft. Upper launch, at 10,400 ft, is "
    "better early in the morning. West or northwest wind causes rotor at Upper. Best "
    "from April to October, when the road is dry. Don't fly if Green Mountain "
    "Reservoir has whitecaps.",
)

MT_VICTORIA = Site(
    key="mt-victoria",
    name="Mt. Victoria",
    latitude=39.5543,
    longitude=-106.1152,
    timezone="America/Denver",
    altitude_ft=11640,
    hour=9,
    launches=(
        Launch("East", (Arc(15, 60),), (Arc(10, 75),)),
        Launch("West", (Arc(225, 250),), (Arc(200, 260),), experts_only=True),
    ),
    max_mph=10,
    aloft_altitudes_ft=up_to_18k(11640),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/mt.-victoria",
    notes="Judged at 9 AM, before the west wind usually takes over. The club says not to "
    "fly on strong north or south days because of rotor. West launch is only for "
    "pilots very experienced here. Steep hike up.",
)

STOVEPIPE = Site(
    key="stovepipe",
    name="Stovepipe",
    latitude=39.3933,
    longitude=-108.7727,
    timezone="America/Denver",
    altitude_ft=6550,
    hour=16,
    launches=(
        Launch("Main", (Arc(170, 220),), (Arc(140, 240),)),
    ),
    max_mph=17,
    aloft_altitudes_ft=up_to_18k(6550),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/stovepipe",
    notes="Judged at 4 PM, which suits December to February. In summer the club says to "
    "launch at 6 PM or later and strongly discourages midday, so this verdict is too "
    "early in the day then. Launch leaves little room to abort.",
)

VILLA_GROVE = Site(
    key="villa-grove",
    name="Villa Grove",
    latitude=38.2916,
    longitude=-105.8822,
    timezone="America/Denver",
    altitude_ft=9760,
    hour=10,
    launches=(
        Launch("Main", (Arc(220, 250),), (Arc(200, 260),)),
        Launch("Upper", (Arc(200, 260),), (Arc(200, 280),)),
    ),
    max_mph=18,
    aloft_altitudes_ft=up_to_18k(9760),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=15,
    info_url="https://www.rmhpa.org/flying-sites/villa-grove",
    notes="Judged at 10 AM. The club favors mornings or evenings in summer and early "
    "afternoon in winter, and advises against midday paragliding in warm months. It "
    "wants wind at 18,000 ft below 5 to 15 mph. Needs a high-clearance 4WD road and a "
    "briefing from a local.",
)

THE_DUCK = Site(
    key="the-duck",
    name="The Duck",
    latitude=39.5859,
    longitude=-106.0410,
    timezone="America/Denver",
    altitude_ft=9680,
    hour=15,
    launches=(
        # The page gives 270 as ideal. It covers its 45 degree sector here.
        Launch("Main", (Arc(248, 292),), (Arc(230, 300),)),
    ),
    max_mph=15,
    aloft_altitudes_ft=up_to_18k(9680),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/the-duck",
    notes="Judged at 3 PM. The club wants at least 5 mph, which the verdict doesn't check. "
    "It also needs sun all day. Landing on the shoreline works only when the lake is "
    "low, usually late summer and fall, and the club urges flying only then.",
)

DOUGLAS_PASS = Site(
    key="douglas-pass",
    name="Douglas Pass",
    latitude=39.5989,
    longitude=-108.7963,
    timezone="America/Denver",
    altitude_ft=8800,
    hour=15,
    launches=(
        Launch("Main", (Arc(180, 270),), (Arc(160, 280),)),
    ),
    max_mph=15,
    aloft_altitudes_ft=up_to_18k(8800),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/douglas-pass",
    notes="Judged at 3 PM. Afternoons bring big air, and evenings are for ridge soaring. "
    "Private land used with permission. Landing wind can switch unexpectedly, "
    "especially in the evening.",
)

OTTOS_RIDGE = Site(
    key="ottos-ridge",
    name="Otto's Ridge",
    latitude=39.2777,
    longitude=-108.9943,
    timezone="America/Denver",
    altitude_ft=5050,
    hour=9,
    launches=(
        Launch("Main", (Arc(40, 120),), (Arc(20, 140),)),
    ),
    max_mph=15,
    aloft_altitudes_ft=up_to_18k(5050),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/otto's-ridge",
    notes="Judged at 9 AM, since typical flying is dawn to late morning. The club lists "
    "this site for information only and doesn't maintain it. Watch for vehicles in "
    "the open desert.",
)

ASPEN = Site(
    key="aspen",
    name="Aspen",
    latitude=39.1642,
    longitude=-106.8273,
    timezone="America/Denver",
    altitude_ft=10570,
    hour=12,
    launches=(
        # The page gives no wind directions, only which way each launch faces.
        Launch("Walsh's", (), (Arc(68, 112),)),
        Launch("Ruthie's", (), (Arc(248, 292),)),
    ),
    max_mph=12,
    aloft_altitudes_ft=up_to_18k(10570),
    aloft_warning_directions=ANY_DIRECTION,
    aloft_warning_mph=20,
    info_url="https://www.rmhpa.org/flying-sites/aspen",
    notes="Needs permission from Parapente Aspen, whose rules come before the club page. P3 "
    "and up. The club gives no wind directions, only that Walsh's faces east and "
    "Ruthie's west, so no day is better than a maybe. It says southerly wind is "
    "normally not good, and to stay out of gusts over 18 mph.",
)

SITES = {
    site.key: site
    for site in (
        LOOKOUT, BOULDER, MT_HERMAN, KENOSHA, LOVELAND, COPPER, GLENWOOD_LOOKOUT, CRESTED_BUTTE,
        BELLYACHE, PEAK_6, GLENWOOD_RED, WILLIAMS, MT_VICTORIA, STOVEPIPE, VILLA_GROVE,
        THE_DUCK, DOUGLAS_PASS, OTTOS_RIDGE, ASPEN,
    )
}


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


def distance_miles(site: Site, latitude: float, longitude: float) -> float:
    """Measure how far a site is from a point, in a straight line.

    :param site: Site to measure to.
    :param latitude: Latitude of the point in degrees.
    :param longitude: Longitude of the point in degrees.
    :return: Distance in miles.
    """
    lat1, lat2 = math.radians(latitude), math.radians(site.latitude)
    half_lat = (lat2 - lat1) / 2
    half_lon = math.radians(site.longitude - longitude) / 2
    a = math.sin(half_lat) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(half_lon) ** 2
    return 2 * EARTH_RADIUS_MILES * math.asin(math.sqrt(min(a, 1)))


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
class ModelRun:
    """The newest run of a model on Open-Meteo.

    :param started: When the run started, which is when its weather observations are from.
    :param available: When its results arrived on Open-Meteo.
    :param interval: Time between runs.
    """

    started: datetime
    available: datetime
    interval: timedelta


@dataclass(frozen=True)
class RunTiming:
    """Which run a forecast hour comes from.

    :param started: When that run started, or None if unknown.
    :param next_expected: Roughly when a newer run covering the hour should arrive, or None if
        unknown or if no newer run will cover it.
    """

    started: datetime | None = None
    next_expected: datetime | None = None


@dataclass(frozen=True)
class ModelData:
    """Raw data fetched for one model.

    :param forecast: Decoded Open-Meteo forecast response.
    :param latest_run: The model's newest run, or None if unknown.
    :param archived: Whether this is past data from the archive.
    :param fetched_minutes_ago: Age of this copy.
    :param stale: Whether this is an old copy used because Open-Meteo failed.
    """

    forecast: dict
    latest_run: ModelRun | None
    archived: bool = False
    fetched_minutes_ago: int = 0
    stale: bool = False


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
    :param run_started: ISO local time the model run behind these numbers started, if known.
    :param next_run_expected: ISO local time a newer run should arrive, roughly. None if unknown or
        if no newer run will cover this hour.
    :param fetched_minutes_ago: How long ago the numbers were downloaded; None for past days.
    :param stale: Whether this is an old copy, used because the weather service isn't responding.
    :param problem: Why there is no forecast, if there isn't one.
    """

    model: str
    launch: Wind | None = None
    surface: Wind | None = None
    surface_gust_mph: int | None = None
    aloft: list[Wind] = field(default_factory=list)
    run_started: str | None = None
    next_run_expected: str | None = None
    fetched_minutes_ago: int | None = None
    stale: bool = False
    problem: str | None = None


@dataclass(frozen=True)
class LaunchOutlook:
    """How one launch looks on one day.

    :param name: Launch name.
    :param verdict: "flyable", "maybe" or "not flyable".
    :param models_disagree: Whether one model rules it out and another doesn't.
    :param reasons: Which model, height and limit kept it from being flyable.
    """

    name: str
    verdict: str
    models_disagree: bool
    reasons: list[str]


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
    :param launches: One entry per launch, or empty if no model has data.
    :param freshness: How old each model's numbers are and when newer ones are expected. Empty for
        past days.
    :param source: Credit for the data.
    """

    summary: str
    site: str
    valid_time: str
    altitude_ft: int
    winds: list[ModelWind] = field(default_factory=list)
    verdict: str | None = None
    reasons: list[str] = field(default_factory=list)
    launches: list[LaunchOutlook] = field(default_factory=list)
    freshness: str = ""
    source: str = SOURCE


class Problem(NamedTuple):
    """One of a launch's limits that a wind misses.

    :param verdict: What it makes the day: "maybe" or "not flyable".
    :param reason: Phrase that follows "the wind", such as "is 24 mph, over the 20 mph limit".
    """

    verdict: str
    reason: str


@dataclass(frozen=True)
class DayOutlook:
    """Whether one day looks flyable.

    :param date: Local date, YYYY-MM-DD.
    :param verdict: The best launch's verdict: "flyable", "maybe" or "not flyable".
    :param models_disagree: Whether one model rules out every launch with that verdict and another
        doesn't.
    :param winds: One entry per model.
    :param aloft_warning: Lowest wind above launch that meets the site's warning rule in any model,
        or None. It doesn't change the verdict.
    :param reasons: Which model, height and limit kept the day from being flyable.
    :param launches: One entry per launch.
    """

    date: str
    verdict: str
    models_disagree: bool
    winds: list[ModelWind]
    aloft_warning: Wind | None = None
    reasons: list[str] = field(default_factory=list)
    launches: list[LaunchOutlook] = field(default_factory=list)


@dataclass(frozen=True)
class Outlook:
    """Flyability of every day the models reach.

    :param summary: Plain sentences suitable for reading aloud.
    :param site: Launch name.
    :param days: One entry per day, soonest first.
    :param freshness: How old each model's numbers are for the first day and when newer ones are
        expected. Later days can come from an older run; see each day's `winds`.
    :param source: Credit for the data.
    """

    summary: str
    site: str
    days: list[DayOutlook]
    freshness: str = ""
    source: str = SOURCE


@dataclass(frozen=True)
class BriefDay:
    """One day, kept brief so a long list stays readable.

    :param date: Local date, YYYY-MM-DD.
    :param verdict: "flyable", "maybe", "not flyable" or "no data".
    :param winds: Short phrase per model name.
    :param aloft_warning: Lowest wind above launch that meets the site's warning rule, if any.
    :param reasons: Which model, height and limit kept the day from being flyable.
    :param best_launches: Launches behind a flyable or maybe verdict.
    """

    date: str
    verdict: str
    winds: dict[str, str]
    aloft_warning: str | None = None
    reasons: list[str] = field(default_factory=list)
    best_launches: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class History:
    """Flyability of a range of past days.

    :param summary: Plain sentence counting the verdicts.
    :param site: Launch name.
    :param days: One entry per day, oldest first.
    :param source: Credit for the data.
    """

    summary: str
    site: str
    days: list[BriefDay]
    source: str = SOURCE


@dataclass(frozen=True)
class NearbySite:
    """One site found by a search, with a brief outlook.

    :param key: Site key to pass to the other tools.
    :param name: Launch name.
    :param distance_miles: Straight-line distance from the search point.
    :param altitude_ft: Launch altitude above sea level in feet.
    :param hour: Local hour (0-23) that days are judged on.
    :param days: One entry per day, soonest first. Empty if there is no forecast.
    :param stale: Whether any numbers are an old copy because the weather service is down.
    :param problem: Why there is no forecast, if there isn't one.
    :param info_url: The local club's page about the site.
    :param notes: What a pilot should know that the verdict doesn't cover.
    """

    key: str
    name: str
    distance_miles: int
    altitude_ft: int
    hour: int
    days: list[BriefDay]
    stale: bool
    problem: str | None
    info_url: str
    notes: str


@dataclass(frozen=True)
class Nearby:
    """Every known site within some distance of a point.

    :param summary: Plain sentences suitable for reading aloud.
    :param sites: Sites found, nearest first.
    :param freshness: How old the numbers are at the nearest site with a forecast, for its first
        day. Sites judged at other hours can use a different model run.
    :param source: Credit for the data.
    """

    summary: str
    sites: list[NearbySite]
    freshness: str = ""
    source: str = SOURCE


@dataclass(frozen=True)
class HourOutlook:
    """One hour of a day, kept brief.

    :param time: Local time, HH:MM.
    :param verdict: The verdict with every model combined, or "no data".
    :param model_verdicts: Each model's own verdict, or "no data".
    :param winds: Short phrase per model name.
    :param best_launches: Launches behind a flyable or maybe verdict.
    :param aloft_warning: Lowest wind above launch that meets the site's warning rule, if any.
    """

    time: str
    verdict: str
    model_verdicts: dict[str, str]
    winds: dict[str, str]
    best_launches: list[str]
    aloft_warning: str | None = None


@dataclass(frozen=True)
class Window:
    """A run of hours that one model calls flyable or maybe.

    :param start: First such hour, HH:MM local.
    :param end: Last such hour, HH:MM local.
    :param flyable_hours: Hours in the window that are flyable, not just maybe.
    :param ended_by: The wind in the next hour that ended it, such as "west 8". None if it lasts to
        the end of the day or of the model's forecast.
    """

    start: str
    end: str
    flyable_hours: list[str]
    ended_by: str | None = None


@dataclass(frozen=True)
class ModelDay:
    """When one model says a site turns on and off.

    :param model: Model name.
    :param windows: Usable stretches, earliest first.
    :param interrupted: Whether the wind turned bad and then good again, which is a bad sign.
    :param last_hour: Last hour the model covers, HH:MM local, or None if it covers none.
    """

    model: str
    windows: list[Window]
    interrupted: bool
    last_hour: str | None


@dataclass(frozen=True)
class DayTimeline:
    """How one day develops from sunrise to sunset.

    :param summary: Plain sentences suitable for reading aloud.
    :param site: Launch name.
    :param date: Local date, YYYY-MM-DD.
    :param sunrise: Local time, HH:MM.
    :param sunset: Local time, HH:MM.
    :param models: When each model turns on and off.
    :param hours: Every whole hour from sunrise to sunset.
    :param freshness: How old each model's numbers are and when newer ones are expected.
    :param source: Credit for the data.
    """

    summary: str
    site: str
    date: str
    sunrise: str
    sunset: str
    models: list[ModelDay]
    hours: list[HourOutlook]
    freshness: str = ""
    source: str = SOURCE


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


def find_run(name: str, latest: ModelRun | None, target: datetime) -> RunTiming:
    """Work out which run supplies one forecast hour, and when a newer one should replace it.

    :param name: Model name.
    :param latest: The model's newest run, or None if unknown.
    :param target: Forecast hour.
    :return: The run's timing.
    """
    if latest is None:
        return RunTiming()

    def covers(started: datetime) -> bool:
        # HRRR runs hourly, but only every sixth run goes past 18 hours. Open-Meteo fills the
        # hours a short run lacks from the last long one.
        long_run = name != "HRRR" or started.astimezone(UTC).hour % 6 == 0
        reach = {"HRRR": 48, "RRFS": 84}[name] if long_run else 18
        return started <= target <= started + timedelta(hours=reach)

    # Two days of runs is as far back as any hour still being forecast can come from.
    steps = range(int(timedelta(days=2) / latest.interval) + 1)
    older = (latest.started - latest.interval * n for n in steps)
    newer = (latest.started + latest.interval * n for n in steps if n)
    following = next(filter(covers, newer), None)
    return RunTiming(
        started=next(filter(covers, older), None),
        # Assume the next run takes as long to arrive as the last one did.
        next_expected=following and latest.available + (following - latest.started),
    )


def find_launch_level(data: ModelData, site: Site, day: date, hour: int) -> Level | None:
    """Find a model's wind at launch altitude for one hour.

    :param data: Fetched data.
    :param site: Launch and altitude of interest.
    :param day: Local day of interest.
    :param hour: Local hour (0-23).
    :return: The wind, or None if the model has no forecast for that hour.
    """
    target = f"{day.isoformat()}T{hour:02d}:00"
    times = data.forecast["hourly"]["time"]
    if target not in times:
        return None
    profile = build_profile(data.forecast, times.index(target))
    return interpolate(profile, site.altitude_ft / FEET_PER_METER)


def describe_gap(data: ModelData, site: Site, day: date, judged_hour: bool) -> str:
    """Say why a model has nothing for an hour.

    :param data: Fetched data that lacks that hour.
    :param site: Launch, altitude and hour of interest.
    :param day: Local day of interest.
    :param judged_hour: Whether the hour is the one the site is judged on.
    :return: Phrase that follows the model's name.
    """
    if data.archived:
        return "has no data for that day"

    def covers(hour: int) -> bool:
        return find_launch_level(data, site, day, hour) is not None

    last = next(filter(covers, reversed(range(24))), None) if judged_hour else None
    # Hours on both sides mean a hole in the data, not a forecast that stops early.
    if last is None or last > site.hour:
        return "has no forecast for that time yet"
    judged = say_time(f"{site.hour:02d}:00")
    return f"reaches {say_time(f'{last:02d}:00')}, short of the {judged} hour this site is judged on"


def read_wind(
    name: str, data: ModelData | None, site: Site, day: date, judged_hour: bool = True
) -> ModelWind:
    """Turn one model's raw data into an answer.

    :param name: Model name.
    :param data: Fetched data, or None if the fetch failed.
    :param site: Launch, altitude and hour of interest.
    :param day: Local day of interest.
    :param judged_hour: Whether the site's hour is the one it is judged on, and not just one of many
        in a timeline.
    :return: The model's winds, with `problem` set if there is no forecast.
    """
    if data is None:
        return ModelWind(name, problem="could not be reached")

    launch = find_launch_level(data, site, day, site.hour)
    if launch is None:
        return ModelWind(name, problem=describe_gap(data, site, day, judged_hour))
    hourly = data.forecast["hourly"]
    index = hourly["time"].index(f"{day.isoformat()}T{site.hour:02d}:00")
    profile = build_profile(data.forecast, index)

    # The 10 m level can be missing on its own, so check that the lowest level really is it.
    has_surface = profile[0].height_m == data.forecast["elevation"] + SURFACE_HEIGHTS_M[0]
    gust = hourly["wind_gusts_10m"][index]
    aloft = [interpolate(profile, altitude / FEET_PER_METER) for altitude in site.aloft_altitudes_ft]
    zone = ZoneInfo(site.timezone)
    hour = datetime(day.year, day.month, day.day, site.hour, tzinfo=zone)
    run = find_run(name, data.latest_run, hour)
    return ModelWind(
        model=name,
        launch=to_wind(launch),
        surface=to_wind(profile[0]) if has_surface else None,
        surface_gust_mph=None if gust is None else round(gust),
        aloft=[to_wind(level) for level in aloft if level],
        run_started=run.started and run.started.astimezone(zone).isoformat(),
        next_run_expected=run.next_expected and run.next_expected.astimezone(zone).isoformat(),
        fetched_minutes_ago=None if data.archived else data.fetched_minutes_ago,
        stale=data.stale,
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


def describe_strength(speed_mph: int) -> str:
    """Put a wind speed into words.

    :param speed_mph: Speed in mph.
    :return: "light", "medium" or "strong".
    """
    if speed_mph < MEDIUM_MPH:
        return "light"
    return "medium" if speed_mph <= STRONG_MPH else "strong"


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
        phrase = f"{describe_strength(speed)} {compass_name(strongest.direction_deg, points=8)}"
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


def describe_age(minutes: float) -> str:
    """Phrase a length of time.

    :param minutes: Length in minutes.
    :return: Text such as "45 minutes" or "3 hours".
    """
    if minutes < 90:
        return f"{round(minutes)} minute{'' if round(minutes) == 1 else 's'}"
    return f"{round(minutes / 60)} hours"


def describe_freshness(day: date, now: datetime, winds: list[ModelWind]) -> str:
    """Say how old each model's numbers are and when newer ones are expected.

    :param day: Local day the winds are for.
    :param now: Current local time at the launch.
    :param winds: One entry per model.
    :return: Plain sentences, or an empty string if no model has a forecast.
    """

    def clock(time: datetime) -> str:
        return time.strftime("%-I:%M %p" if time.date() == now.date() else "%-I:%M %p %A")

    parts = []
    for wind in winds:
        if wind.launch is None:
            continue
        text = f"{wind.model} for {day:%A}: "
        if wind.run_started:
            started = datetime.fromisoformat(wind.run_started)
            age = describe_age((now - started).total_seconds() / 60)
            text += f"from the run started at {clock(started)}, {age} ago"
        else:
            text += "run time unknown"
        if wind.next_run_expected:
            expected = datetime.fromisoformat(wind.next_run_expected)
            due = f"around {clock(expected)}" if expected > now else "any time now"
            text += f"; newer run expected {due}"
        elif wind.run_started:
            text += "; no newer run will cover this hour"
        if wind.stale:
            text += (
                f". OLD COPY, downloaded {describe_age(wind.fetched_minutes_ago)} ago, because the"
                " weather service isn't responding"
            )
        parts.append(f"{text}.")
    return " ".join(parts)


def warn_if_stale(summary: str, winds: list[ModelWind]) -> str:
    """Put a spoken warning ahead of a summary built on old data.

    :param summary: Spoken summary.
    :param winds: One entry per model.
    :return: The summary, with a warning first if any model's numbers are an old copy.
    """
    stale = [wind for wind in winds if wind.stale]
    if not stale:
        return summary
    age = describe_age(max(wind.fetched_minutes_ago for wind in stale))
    if len(stale) == len(winds):
        subject = "this forecast is"
    else:
        names = [SPOKEN_NAMES.get(wind.model, wind.model) for wind in stale]
        subject = f"{join_words(names)} is"
    return f"The weather service isn't responding, so {subject} from {age} ago. {summary}"


def find_problems(wind: Wind, site: Site, launch: Launch) -> list[Problem]:
    """List each limit that a wind misses.

    A wrong direction is the only problem listed for a wind that has one. Adding the speed limit
    would suggest that a lighter wind from there could work.

    :param wind: Wind to check.
    :param site: Site whose speed limit applies.
    :param launch: Launch whose directions apply.
    :return: One entry per missed limit; empty if the wind is flyable.
    """
    direction = f"{compass_name(wind.direction_deg, points=8)} ({wind.direction_deg} degrees)"
    # A calm wind has no meaningful direction, so it can't rule a day out.
    good = wind.speed_mph == 0 or in_arcs(wind.direction_deg, launch.good_directions)
    if not good and not in_arcs(wind.direction_deg, launch.maybe_directions):
        reason = f"is {describe_strength(wind.speed_mph)} {direction}, the wrong direction"
        return [Problem("not flyable", reason)]

    problems = []
    if wind.speed_mph > site.max_mph:
        reason = f"is {wind.speed_mph} mph, over the {site.max_mph} mph limit"
        problems.append(Problem("not flyable", reason))
    if not good:
        problems.append(Problem("maybe", f"is {direction}, which is only a maybe"))
    return problems


def judge_wind(wind: Wind, site: Site, launch: Launch) -> str:
    """Rate one wind by direction and sustained speed.

    :param wind: Wind to rate.
    :param site: Site whose speed limit applies.
    :param launch: Launch whose directions apply.
    :return: "flyable", "maybe" or "not flyable".
    """
    return worst(problem.verdict for problem in find_problems(wind, site, launch))


def worst(verdicts: Iterable[str]) -> str:
    """Pick the least flyable verdict.

    :param verdicts: Verdicts to compare.
    :return: The worst one, or "flyable" if there are none.
    """
    return max(verdicts, key=VERDICTS.index, default="flyable")


def judge_launch(winds: list[ModelWind], site: Site, launch: Launch) -> LaunchOutlook:
    """Combine the models into one verdict for a launch.

    :param winds: One entry per model, at least one with a forecast.
    :param site: Site whose speed limit applies.
    :param launch: Launch to judge.
    :return: The launch's outlook.
    """
    verdicts = set()
    reasons = []
    for model in winds:
        if model.launch is None:
            continue
        # Take the worse of surface and launch altitude. A good surface wind under an opposing wind
        # higher up can put launch in the lee, and the launch-altitude wind is the nearer of the
        # two to where people actually fly.
        heights = (("surface", model.surface), (f"{site.altitude_ft} ft", model.launch))
        problems = [
            (height, problem)
            for height, wind in heights
            if wind
            for problem in find_problems(wind, site, launch)
        ]
        verdicts.add(worst(problem.verdict for _, problem in problems))
        reasons += [f"{model.model} {height} wind {p.reason}" for height, p in problems]

    disagree = "not flyable" in verdicts and len(verdicts) > 1
    verdict = verdicts.pop() if len(verdicts) == 1 else "maybe"
    if launch.experts_only and verdict != "not flyable":
        verdict = "maybe"
        reasons.append(f"{launch.name} launch is only for pilots very experienced at this site")
    return LaunchOutlook(launch.name, verdict, disagree, reasons)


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
    """Judge every launch and take the best.

    :param day: Local day.
    :param winds: One entry per model, at least one with a forecast.
    :param site: Site whose rules apply.
    :return: The day's outlook.
    """
    launches = [judge_launch(winds, site, launch) for launch in site.launches]
    verdict = min((launch.verdict for launch in launches), key=VERDICTS.index)
    disagree = all(launch.models_disagree for launch in launches if launch.verdict == verdict)

    reasons = []
    if verdict != "flyable":
        for launch in launches:
            for reason in launch.reasons:
                # Most reasons apply to every launch. Name the launch only for those that don't.
                shared = all(reason in other.reasons for other in launches)
                text = reason if shared or reason.startswith(launch.name) else (
                    f"{launch.name} launch: {reason}"
                )
                if text not in reasons:
                    reasons.append(text)
    warning = find_aloft_warning(winds, site)
    return DayOutlook(day.isoformat(), verdict, disagree, winds, warning, reasons, launches)


def best_launches(day: DayOutlook) -> list[str]:
    """Name the launches behind a day's verdict.

    :param day: The day's outlook.
    :return: Launch names, or an empty list if none are usable.
    """
    if day.verdict == "not flyable":
        return []
    return [launch.name for launch in day.launches if launch.verdict == day.verdict]


def describe_launches(day: DayOutlook, site: Site) -> str:
    """Say which launches suit a day, when that narrows it down.

    :param day: The day's outlook.
    :param site: Site whose launches are named.
    :return: Phrase such as ", from North or South launch", or an empty string.
    """
    best = best_launches(day)
    # Leave experts-only launches out unless nothing else works, and then say what they are.
    names = [x.name for x in site.launches if x.name in best and not x.experts_only]
    if not names:
        return f", from {join_words(best, 'or')} launch, which is for experts only"
    if len(names) == sum(not x.experts_only for x in site.launches):
        return ""
    return f", from {join_words(names, 'or')} launch"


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
    differs = any(
        judge_wind(wind.launch, site, launch) != judge_wind(wind.surface, site, launch)
        for launch in site.launches
    )
    # Two winds can round to the same words, and repeating them would only confuse.
    sounds_same = describe_wind(wind.launch) == describe_wind(wind.surface)
    if (differs and not sounds_same) or wind.launch.speed_mph > STRONG_MPH:
        phrase += f", with {describe_wind(wind.launch)} at {wind.launch.altitude_ft}"
    return phrase


def join_words(words: list[str], conjunction: str = "and") -> str:
    """Join words as in speech.

    :param words: At least one word.
    :param conjunction: Word before the last one.
    :return: Text such as "Friday, Saturday and Sunday".
    """
    return f" {conjunction} ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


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
        ending = describe_launches(day, site)
        if day.aloft_warning:
            altitude = f"{day.aloft_warning.altitude_ft // 1000}k"
            ending += f", but wind at {altitude} is {describe_wind(day.aloft_warning)}"
        usable = [wind for wind in day.winds if wind.launch]
        if day.models_disagree:
            views = [
                f"{SPOKEN_NAMES.get(w.model, w.model)} {describe_flying_wind(w, site)}"
                for w in usable
            ]
            parts.append(sentence(f"{name(day)}, models disagree: {'; '.join(views)}{ending}"))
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
            wind = describe_flying_wind(windiest, site)
            parts.append(sentence(f"{name(day)} is {wind}{ending}"))
    return " ".join(parts)


def brief_day(outlook: DayOutlook) -> BriefDay:
    """Shorten a day's outlook.

    :param outlook: Outlook to shorten.
    :return: The same verdict with each model's wind as a short phrase.
    """
    aloft = outlook.aloft_warning
    return BriefDay(
        outlook.date,
        outlook.verdict,
        {w.model: describe_model(w) if w.launch else w.problem for w in outlook.winds},
        f"{describe_wind(aloft)} at {aloft.altitude_ft}" if aloft else None,
        outlook.reasons,
        best_launches(outlook),
    )


def summarize_nearby(sites: list[NearbySite], radius_miles: float, today: date) -> str:
    """Write the spoken answer to a search.

    :param sites: Sites found, nearest first; at least one.
    :param radius_miles: Search radius.
    :param today: Current local date.
    :return: Plain sentences naming the possible sites for each day.
    """
    count = "1 site" if len(sites) == 1 else f"{len(sites)} sites"
    parts = [f"{count} within {radius_miles:g} miles."]
    for day in sorted({day.date for site in sites for day in site.days}):
        names = {
            verdict: [s.name for s in sites for d in s.days if (d.date, d.verdict) == (day, verdict)]
            for verdict in ("flyable", "maybe")
        }
        phrases = [
            f"{label} at {join_words(names[verdict])}"
            for verdict, label in (("flyable", "flyable"), ("maybe", "a maybe"))
            if names[verdict]
        ]
        if phrases:
            when = date.fromisoformat(day)
            name = {0: "Today", 1: "Tomorrow"}.get((when - today).days, when.strftime("%A"))
            parts.append(f"{name}: {', '.join(phrases)}.")
            windy = [
                s.name
                for s in sites
                for d in s.days
                if d.date == day and d.aloft_warning and d.verdict in ("flyable", "maybe")
            ]
            if windy:
                parts.append(f"Strong wind aloft at {join_words(windy)}.")
    if len(parts) == 1:
        parts.append("None look flyable on the days the models reach.")
    if missing := [site.name for site in sites if site.problem]:
        parts.append(f"No forecast for {join_words(missing)}.")
    if any(site.stale for site in sites):
        parts.insert(0, "The weather service is down, so some of these numbers are an old copy.")
    return " ".join(parts)


def find_sun(fetched: list[ModelData | None], day: date) -> tuple[datetime, datetime]:
    """Look up a day's sunrise and sunset.

    :param fetched: Data per model.
    :param day: Local day.
    :return: Local sunrise and sunset, without a timezone.
    """
    for data in fetched:
        daily = data.forecast.get("daily", {}) if data else {}
        if day.isoformat() in daily.get("time", []):
            index = daily["time"].index(day.isoformat())
            times = daily["sunrise"][index], daily["sunset"][index]
            if all(times):
                return datetime.fromisoformat(times[0]), datetime.fromisoformat(times[1])
    raise ForecastError("The models have no forecast for that day yet.")


def describe_bad_wind(wind: ModelWind, site: Site) -> str:
    """Name the wind that rules an hour out at every launch.

    :param wind: One model's wind for an hour that isn't flyable.
    :param site: Site whose rules apply.
    :return: Phrase such as "west 8", or "west 8 at 6800" when only the wind at launch is bad.
    """
    if wind.surface and all(
        judge_wind(wind.surface, site, launch) == "not flyable" for launch in site.launches
    ):
        return describe_wind(wind.surface)
    return f"{describe_wind(wind.launch)} at {wind.launch.altitude_ft}"


def find_windows(model: str, hours: list[tuple[str, ModelWind]], site: Site) -> ModelDay:
    """Find when one model says a site turns on and off.

    :param model: Model name.
    :param hours: Local time and that model's wind, in order.
    :param site: Site whose rules apply.
    :return: The usable stretches.
    """
    windows: list[Window] = []
    open_window = False
    interrupted = False
    last_hour = None
    for time_text, wind in hours:
        if wind.launch is None:
            # A missing hour isn't a change of wind, so it ends a window without a reason.
            open_window = False
            continue
        last_hour = time_text
        verdict = best_verdict(wind, site)
        if verdict == "not flyable":
            if open_window:
                windows[-1] = replace(windows[-1], ended_by=describe_bad_wind(wind, site))
            open_window = False
            continue
        good = [time_text] if verdict == "flyable" else []
        if open_window:
            last = windows[-1]
            windows[-1] = replace(last, end=time_text, flyable_hours=last.flyable_hours + good)
        else:
            interrupted = interrupted or bool(windows and windows[-1].ended_by)
            windows.append(Window(time_text, time_text, good))
            open_window = True
    return ModelDay(model, windows, interrupted, last_hour)


def best_verdict(wind: ModelWind, site: Site) -> str:
    """Rate one model's hour by its best launch.

    :param wind: A model that has a forecast.
    :param site: Site whose rules apply.
    :return: "flyable", "maybe" or "not flyable".
    """
    verdicts = [judge_launch([wind], site, launch).verdict for launch in site.launches]
    return min(verdicts, key=VERDICTS.index)


def say_time(time_text: str) -> str:
    """Turn a whole hour into speech.

    :param time_text: HH:MM.
    :return: Text such as "9 AM" or "noon".
    """
    hour = int(time_text[:2])
    return "noon" if hour == 12 else f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def describe_model_day(day: ModelDay, final_hour: str) -> str:
    """Phrase when one model says a site turns on and off.

    :param day: One model's day.
    :param final_hour: Last hour of the day, HH:MM.
    :return: One or two sentences.
    """
    name = SPOKEN_NAMES.get(day.model, day.model)
    if day.last_hour is None:
        return f"{name}: no forecast."
    if not day.windows:
        return f"{name}: never on."
    phrases = []
    for window in day.windows:
        span = f"{say_time(window.start)} to {say_time(window.end)}"
        phrase = f"at {say_time(window.start)} only" if window.start == window.end else span
        if window.flyable_hours == []:
            phrase += ", only a maybe"
        if window.ended_by:
            phrase += f", then {window.ended_by}"
        phrases.append(phrase)
    text = f"{name}: on {'; on again '.join(phrases)}."
    if day.interrupted:
        text += " It switches off partway through, which is a bad sign."
    if day.last_hour < final_hour:
        text += f" Its forecast ends at {say_time(day.last_hour)}."
    return text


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
        self._retry_at: dict[tuple[Site, str], float] = {}
        # One per site, so a slow fetch for one never holds up another.
        self._locks: defaultdict[Site, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._history_lock = asyncio.Lock()
        self._history_paused_until = 0.0

    async def _get_json(
        self, url: str, params: dict | None = None, timeout: float = TIMEOUT_SECONDS
    ) -> dict:
        """Fetch and decode one JSON document.

        :param url: Address to fetch.
        :param params: Query parameters.
        :param timeout: Seconds to wait before giving up.
        :return: Decoded body.
        """
        query = params or {}
        parts = [str(query[k]) for k in ("models", "latitude", "longitude", "start_date", "end_date")
                 if k in query]
        label = " ".join([url.removeprefix("https://"), *parts])
        started = time.monotonic()
        # Stays this way if the caller's own deadline cancels the request.
        outcome = "gave up waiting"
        try:
            response = await self._client.get(url, params=params, timeout=timeout)
            outcome = str(response.status_code)
            if response.is_error:
                # Open-Meteo explains refusals here, such as which limit was reached.
                outcome += f" {response.text[:200]}"
            response.raise_for_status()
            return response.json()
        except httpx.RequestError as error:
            outcome = type(error).__name__
            raise
        finally:
            level = logging.INFO if outcome == "200" else logging.WARNING
            logger.log(level, "%s: %s in %.1fs", label, outcome, time.monotonic() - started)

    async def _latest_run(self, model_id: str) -> ModelRun | None:
        """Look up the model's newest run.

        :param model_id: Open-Meteo model identifier.
        :return: The run, or None if it can't be determined.
        """
        try:
            meta = await self._get_json(META_URL.format(model=model_id))
            interval = timedelta(seconds=meta["update_interval_seconds"])
            if interval <= timedelta(0):
                return None
            return ModelRun(
                started=datetime.fromtimestamp(meta["last_run_initialisation_time"], UTC),
                available=datetime.fromtimestamp(meta["last_run_availability_time"], UTC),
                interval=interval,
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

    async def _fetch(self, site: Site, model_id: str) -> ModelData | None:
        """Get one model's data, from cache when fresh or when Open-Meteo is down.

        :param site: Launch to fetch for.
        :param model_id: Open-Meteo model identifier.
        :return: The data, marked stale if it is an old copy, or None if there is nothing usable.
        """
        key = (site, model_id)

        def saved(max_age: float, stale: bool = False) -> ModelData | None:
            if key not in self._cache:
                return None
            fetched_at, data = self._cache[key]
            age = time.monotonic() - fetched_at
            if age >= max_age:
                return None
            return replace(data, fetched_minutes_ago=round(age / 60), stale=stale)

        if fresh := saved(CACHE_SECONDS):
            return fresh
        # Each failed attempt can take 15 seconds, so don't make every caller wait for one.
        if time.monotonic() < self._retry_at.get(key, 0) and (old := saved(STALE_SECONDS, True)):
            return old

        params = self._params(site, model_id) | {"forecast_days": FORECAST_DAYS}
        try:
            forecast, run = await asyncio.gather(
                self._get_json(FORECAST_URL, params), self._latest_run(model_id)
            )
        except (httpx.HTTPError, ValueError):
            self._retry_at[key] = time.monotonic() + RETRY_SECONDS
            return saved(STALE_SECONDS, stale=True)
        data = ModelData(forecast, run)
        self._cache[key] = (time.monotonic(), data)
        return data

    async def _fetch_past(
        self, site: Site, model_id: str, start: date, end: date, deadline: float
    ) -> ModelData | None:
        """Get one model's archived data, waiting for any other archive request to finish first.

        :param site: Launch to fetch for.
        :param model_id: Open-Meteo model identifier.
        :param start: First local day.
        :param end: Last local day, inclusive.
        :param deadline: Event loop time to give up at.
        :return: Fetched data, or None if Open-Meteo failed or is being left alone.
        """
        if end < HISTORY_STARTS[model_id]:
            return ModelData({"hourly": {"time": []}}, None, archived=True)
        key = (site, model_id, start, end)
        if key in self._history:
            return self._history[key]
        params = self._params(site, model_id) | {
            "start_date": start.isoformat(), "end_date": end.isoformat(),
        }
        sent = False
        try:
            # Open-Meteo refuses simultaneous archive requests, and seems to count ones we gave up
            # on. So send one at a time, and pause after trouble instead of adding to it.
            async with asyncio.timeout_at(deadline), self._history_lock:
                if key in self._history:
                    return self._history[key]
                if time.monotonic() < self._history_paused_until:
                    return None
                sent = True
                forecast = await self._get_json(HISTORY_URL, params, HISTORY_TIMEOUT_SECONDS)
        except (httpx.HTTPError, ValueError, TimeoutError) as error:
            refused = isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 429
            timed_out = isinstance(error, (httpx.TimeoutException, TimeoutError))
            if sent and (refused or timed_out):
                self._history_paused_until = time.monotonic() + HISTORY_PAUSE_SECONDS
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
            "daily": "sunrise,sunset",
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
        async with self._locks[site]:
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
        # The models share one deadline, so a slow archive can't keep the caller waiting twice.
        deadline = asyncio.get_running_loop().time() + HISTORY_TIMEOUT_SECONDS
        fetched = [
            await self._fetch_past(site, model_id, start, end, deadline)
            for model_id in MODELS.values()
        ]
        # A model whose archive starts later has no hours. That alone mustn't hide a failure.
        if None in fetched and not any(data and data.forecast["hourly"]["time"] for data in fetched):
            if time.monotonic() < self._history_paused_until:
                raise ForecastError(
                    "The weather archive is busy. Wait a minute before asking about past days at"
                    " any site. Upcoming days still work."
                )
            raise ForecastError(
                "The weather archive isn't responding. Try past days again in a few minutes."
            )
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
        outlook = judge_day(day, winds, site) if has_data else None
        return WindReport(
            summary=warn_if_stale(summarize(site, day, now, winds), winds),
            site=site.name,
            valid_time=datetime(
                day.year, day.month, day.day, site.hour, tzinfo=now.tzinfo
            ).isoformat(),
            altitude_ft=site.altitude_ft,
            winds=winds,
            verdict=outlook.verdict if outlook else None,
            reasons=outlook.reasons if outlook else [],
            launches=outlook.launches if outlook else [],
            freshness="" if day < now.date() else describe_freshness(day, now, winds),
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
        winds = days[0].winds
        return Outlook(
            summary=warn_if_stale(summarize_outlook(days, snapshot.now, site), winds),
            site=site.name,
            days=days,
            freshness=describe_freshness(first, snapshot.now, winds),
        )

    async def timeline(
        self, site: Site, requested_day: str | None = None, now: datetime | None = None
    ) -> DayTimeline:
        """Answer "when does it turn on, and when does it blow out?" for one day.

        :param site: Launch and altitude of interest.
        :param requested_day: Anything `parse_day` accepts, or None for the default.
        :param now: Current time, overridable for tests.
        :return: Each model's usable stretches, plus every hour from sunrise to sunset.
        """
        now = local_now(site, now)
        day = parse_day(requested_day, now.date()) if (requested_day or "").strip() else None
        past = day is not None and day < now.date()
        if past:
            fetched = await self._past(site, day, day)
        else:
            snapshot = await self._snapshot(site, now)
            day = choose_day(requested_day, now, snapshot.sunset)
            fetched = snapshot.fetched
        sunrise, sunset = find_sun(fetched, day)
        first = sunrise.hour + (sunrise.minute > 0)

        hours, by_model = [], {name: [] for name in MODELS}
        for hour in range(first, sunset.hour + 1):
            time_text = f"{hour:02d}:00"
            # Everything that reads or judges a wind goes by the site's hour.
            at_hour = replace(site, hour=hour)
            winds = [
                read_wind(name, data, at_hour, day, judged_hour=False)
                for name, data in zip(MODELS, fetched)
            ]
            for wind in winds:
                by_model[wind.model].append((time_text, wind))
            covered = any(wind.launch for wind in winds)
            brief = brief_day(judge_day(day, winds, site)) if covered else None
            hours.append(
                HourOutlook(
                    time_text,
                    brief.verdict if brief else "no data",
                    {w.model: best_verdict(w, site) if w.launch else "no data" for w in winds},
                    {w.model: describe_model(w) if w.launch else w.problem for w in winds},
                    brief.best_launches if brief else [],
                    brief.aloft_warning if brief else None,
                )
            )
        if all(hour.verdict == "no data" for hour in hours):
            raise ForecastError("The models have no forecast for that day.")

        models = [find_windows(name, entries, site) for name, entries in by_model.items()]
        when = {0: "Today", 1: "Tomorrow", -1: "Yesterday"}.get(
            (day - now.date()).days, f"{day:%A, %B %-d}"
        )
        phrases = [describe_model_day(model, hours[-1].time) for model in models]
        summary = f"{when} at {site.name}. {' '.join(phrases)}"
        # Freshness describes one hour, so use the site's usual one.
        winds = [read_wind(name, data, site, day) for name, data in zip(MODELS, fetched)]
        return DayTimeline(
            summary=warn_if_stale(summary, winds),
            site=site.name,
            date=day.isoformat(),
            sunrise=f"{sunrise:%H:%M}",
            sunset=f"{sunset:%H:%M}",
            models=models,
            hours=hours,
            freshness="" if past else describe_freshness(day, now, winds),
        )

    async def nearby(
        self,
        latitude: float,
        longitude: float,
        radius_miles: float,
        now: datetime | None = None,
    ) -> Nearby:
        """Answer "which sites near here may be flyable?".

        :param latitude: Latitude to search around, in degrees.
        :param longitude: Longitude to search around, in degrees.
        :param radius_miles: How far to look, in a straight line.
        :param now: Current time, overridable for tests.
        :return: The sites found, nearest first, with a brief outlook for each.
        """
        # Written so that NaN fails too.
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ForecastError("I need a latitude from -90 to 90 and a longitude from -180 to 180.")
        if not 0 < radius_miles <= MAX_RADIUS_MILES:
            raise ForecastError(f"I can search from 1 to {MAX_RADIUS_MILES} miles.")

        ranked = sorted(
            ((distance_miles(site, latitude, longitude), site) for site in SITES.values()),
            key=lambda pair: pair[0],
        )
        found = [(miles, site) for miles, site in ranked if miles <= radius_miles]
        if not found:
            miles, site = ranked[0]
            return Nearby(
                f"I don't know any sites within {radius_miles:g} miles. The nearest is {site.name},"
                f" {round(miles)} miles away.",
                [],
            )

        slots = asyncio.Semaphore(MAX_SITES_AT_ONCE)

        async def look(site: Site) -> Outlook | ForecastError:
            async with slots:
                try:
                    return await self.outlook(site, now)
                except ForecastError as error:
                    # One site without a forecast mustn't hide the others.
                    return error

        results = await asyncio.gather(*(look(site) for _, site in found))
        outlooks = [result for result in results if isinstance(result, Outlook)]
        if not outlooks:
            raise results[0]
        sites = []
        for (miles, site), result in zip(found, results):
            days = result.days if isinstance(result, Outlook) else []
            sites.append(
                NearbySite(
                    key=site.key,
                    name=site.name,
                    distance_miles=round(miles),
                    altitude_ft=site.altitude_ft,
                    hour=site.hour,
                    days=[brief_day(day) for day in days],
                    stale=any(wind.stale for day in days for wind in day.winds),
                    problem=str(result) if isinstance(result, ForecastError) else None,
                    info_url=site.info_url,
                    notes=site.notes,
                )
            )
        today = local_now(found[0][1], now).date()
        return Nearby(summarize_nearby(sites, radius_miles, today), sites, outlooks[0].freshness)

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
            if not any(wind.launch for wind in winds):
                phrases = {wind.model: wind.problem for wind in winds}
                days.append(BriefDay(day.isoformat(), "no data", phrases))
                continue
            days.append(brief_day(judge_day(day, winds, site)))

        counts = Counter(day.verdict for day in days)
        verdicts = ("flyable", "maybe", "not flyable", "no data")
        tally = ", ".join(f"{counts[v]} {v}" for v in verdicts if counts[v])
        return History(f"{first} to {last}: {tally}.", site.name, days)
