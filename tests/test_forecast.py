"""Tests for the forecast logic, using saved Open-Meteo responses from 2026-12-23."""

import asyncio
import copy
import dataclasses
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from forecast import (
    LOOKOUT, MODELS, SITES, Arc, BriefDay, DayOutlook, Forecaster, ForecastError, Launch, Level, ModelData, ModelRun, ModelWind, NearbySite, Wind, best_launches, brief_day,
    build_profile, choose_day, compass_name, describe_model, describe_overall, describe_periods, distance_miles, find_aloft_warning, find_run, find_site, find_windows, describe_model_day, in_arcs, interpolate,
    judge_day, judge_whole_day, read_wind, split_day, summarize_nearby, summarize_outlook,
)

DENVER = ZoneInfo("America/Denver")
MORNING = datetime(2026, 12, 23, 9, 0, tzinfo=DENVER)
SUNSET = datetime(2026, 12, 23, 16, 40, tzinfo=DENVER)
FIXTURES = {
    model: json.loads((Path(__file__).parent / "fixtures" / f"{model}.json").read_text())
    for model in MODELS.values()
}
# The saved responses predate gusts, so add a recognizable value for the hour the tests check.
for _fixture in FIXTURES.values():
    _hourly = _fixture["hourly"]
    # They predate sunrise too.
    _fixture["daily"]["sunrise"] = [f"{day}T07:18" for day in _fixture["daily"]["time"]]
    # They also predate the highest levels, which the models can leave empty anyway.
    for _level in (550, 500, 450):
        for _name in ("wind_speed", "wind_direction", "geopotential_height"):
            _hourly[f"{_name}_{_level}hPa"] = [None] * len(_hourly["time"])
    _hourly["wind_gusts_10m"] = [
        25.1 if t == "2026-12-24T12:00" else 1.0 for t in _hourly["time"]
    ]


def model_wind(launch, surface=None, gust=None) -> ModelWind:
    """Build a model's answer from (degrees, mph) pairs.

    :param launch: Wind at 6800 ft.
    :param surface: Surface wind, if any.
    :param gust: Surface gust in mph, if any.
    :return: The model's answer.
    """
    return ModelWind(
        "M",
        Wind(launch[0], "", launch[1], 6800),
        Wind(surface[0], "", surface[1], 6000) if surface else None,
        gust,
    )


def past_fixture(model: str, start: str) -> dict:
    """Relabel a saved response so it begins on another date.

    :param model: Open-Meteo model identifier.
    :param start: First date, YYYY-MM-DD.
    :return: The response with shifted hourly times.
    """
    forecast = copy.deepcopy(FIXTURES[model])
    times = forecast["hourly"]["time"]
    shift = datetime.fromisoformat(start) - datetime.fromisoformat(times[0])
    forecast["hourly"]["time"] = [
        (datetime.fromisoformat(t) + shift).isoformat(timespec="minutes") for t in times
    ]
    daily = forecast["daily"]
    daily["time"] = [str(date.fromisoformat(day) + shift) for day in daily["time"]]
    for name in ("sunrise", "sunset"):
        daily[name] = [
            (datetime.fromisoformat(t) + shift).isoformat(timespec="minutes") for t in daily[name]
        ]
    return forecast


def make_forecaster(down=(), calls=None) -> Forecaster:
    """Build a forecaster that reads fixtures instead of the network.

    :param down: Model identifiers that should fail.
    :param calls: Optional list that collects each requested URL.
    :return: The forecaster.
    """

    def handle(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
        if request.url.path.endswith("meta.json"):
            stamp = int(datetime(2026, 12, 23, 9, tzinfo=DENVER).timestamp())
            return httpx.Response(200, json={
                "last_run_initialisation_time": stamp,
                "last_run_availability_time": stamp + 5400,
                "update_interval_seconds": 3600 if "hrrr" in request.url.path else 21600,
            })
        model = request.url.params["models"]
        if request.url.host.startswith("historical"):
            # Serve the saved days under whatever dates were asked for.
            return httpx.Response(200, json=past_fixture(model, request.url.params["start_date"]))
        if model in down:
            return httpx.Response(503)
        return httpx.Response(200, json=FIXTURES[model])

    return Forecaster(httpx.AsyncClient(transport=httpx.MockTransport(handle)))


def test_default_day_switches_at_sunset():
    assert choose_day(None, SUNSET.replace(minute=39), SUNSET) == date(2026, 12, 23)
    assert choose_day(None, SUNSET, SUNSET) == date(2026, 12, 24)
    assert choose_day(" ", MORNING, SUNSET) == date(2026, 12, 23)


def test_explicit_days():
    evening = SUNSET.replace(hour=20)
    assert choose_day("today", evening, SUNSET) == date(2026, 12, 23)
    assert choose_day("Tomorrow", MORNING, SUNSET) == date(2026, 12, 24)
    assert choose_day("2026-12-25", MORNING, SUNSET) == date(2026, 12, 25)


@pytest.mark.parametrize("bad", ["someday", "2021-03-22", "2026-12-28"])
def test_unusable_days_are_rejected(bad):
    with pytest.raises(ForecastError):
        choose_day(bad, MORNING, SUNSET)


def test_interpolation_wraps_through_north():
    wind = interpolate([Level(0, 350, 10), Level(100, 10, 10)], 50)
    assert min(wind.direction_deg, 360 - wind.direction_deg) == pytest.approx(0, abs=1e-6)
    assert wind.speed_mph == pytest.approx(9.85, abs=0.01)


def test_interpolation_outside_profile():
    levels = [Level(100, 90, 5), Level(200, 90, 10)]
    assert interpolate(levels, 50) == levels[0]
    assert interpolate(levels, 201) is None
    assert interpolate([], 50) is None


def test_compass_names():
    assert compass_name(359) == "north"
    assert compass_name(296) == "west-northwest"
    assert compass_name(296, points=8) == "northwest"
    assert compass_name(275, points=8) == "west"
    assert compass_name(350, points=8) == "north"


def test_profile_skips_underground_levels():
    forecast = FIXTURES["ncep_rrfs_conus"]
    index = forecast["hourly"]["time"].index("2026-12-23T12:00")
    # The 800 hPa level sits at 1924 m in this hour, inside RRFS's 1941 m terrain.
    assert forecast["hourly"]["geopotential_height_800hPa"][index] < forecast["elevation"]
    heights = [level.height_m for level in build_profile(forecast, index)]
    assert heights[:3] == [1951, 2021, 2170]


def test_report_uses_both_models():
    report = asyncio.run(make_forecaster().report(LOOKOUT, "tomorrow", now=MORNING))
    hrrr, rrfs = report.winds
    # At 2073 m, HRRR lies between 800 hPa (297 at 25.0) and 775 hPa (296 at 30.3), and RRFS
    # between its 80 m wind (273 at 29.8) and 775 hPa (279 at 36.0).
    assert hrrr.launch == Wind(296, "west-northwest", 28, 6800)
    assert rrfs.launch == Wind(275, "west", 31, 6800)
    assert hrrr.surface == Wind(213, "south-southwest", 5, 6014)
    assert hrrr.surface_gust_mph == 25
    assert [wind.altitude_ft for wind in hrrr.aloft] == [
        7000, 8000, 9000, 10000, 11000, 12000, 13000
    ]
    assert report.valid_time == "2026-12-24T12:00:00-07:00"
    assert report.summary == (
        "Tomorrow is not flyable: strong northwest in the morning and strong west at midday and in"
        " the afternoon. Tomorrow at noon: strong west, gusty."
        " H-triple-R: surface southwest 5 gusting 25, 6800 northwest 28."
        " RRFS: surface west 18 gusting 25, 6800 west 31."
    )


def test_hour_beyond_one_models_range():
    report = asyncio.run(make_forecaster().report(LOOKOUT, "2026-12-25", now=MORNING))
    assert [wind.launch is not None for wind in report.winds] == [False, True]
    assert "H-triple-R ends at 5 AM." in report.summary
    assert "Friday at noon" in report.summary


def cut_fixture(model: str, last: str, skip: str | None = None) -> ModelData:
    """End a saved response early.

    :param model: Open-Meteo model identifier.
    :param last: Last hour that keeps its numbers, as YYYY-MM-DDTHH:MM.
    :param skip: Another hour to blank out, if any.
    :return: The shortened data.
    """
    forecast = copy.deepcopy(FIXTURES[model])
    hourly = forecast["hourly"]
    for index, time_text in enumerate(hourly["time"]):
        if time_text > last or time_text == skip:
            # Open-Meteo pads the hours past a model's reach with nulls.
            for name in hourly:
                if name != "time":
                    hourly[name][index] = None
    return ModelData(forecast, None)


@pytest.mark.parametrize(
    ("last", "skip", "problem"),
    [
        ("2026-12-24T11:00", None, "ends at 11 AM"),
        ("2026-12-23T23:00", None, "has no forecast for that time yet"),
        # A hole in the data isn't an early end.
        ("2026-12-24T15:00", "2026-12-24T12:00", "has no forecast for that time yet"),
        ("2026-12-24T12:00", None, None),
    ],
)
def test_partly_covered_day_says_when_the_model_ends(last, skip, problem):
    data = cut_fixture("ncep_rrfs_conus", last, skip)
    assert read_wind("RRFS", data, LOOKOUT, date(2026, 12, 24)).problem == problem


def test_one_model_down():
    report = asyncio.run(make_forecaster(down=["ncep_hrrr_conus"]).report(LOOKOUT, now=MORNING))
    assert [wind.launch is not None for wind in report.winds] == [False, True]
    assert "H-triple-R could not be reached." in report.summary


def test_everything_down():
    with pytest.raises(ForecastError, match="isn't responding"):
        asyncio.run(make_forecaster(down=MODELS.values()).report(LOOKOUT, now=MORNING))


def test_repeat_requests_use_cache():
    calls = []

    async def ask_three_times():
        forecaster = make_forecaster(calls=calls)
        await asyncio.gather(*(forecaster.report(LOOKOUT, now=MORNING) for _ in range(3)))

    asyncio.run(ask_three_times())
    assert len(calls) == 4  # One forecast and one metadata request per model.


def test_calm_wind_has_no_direction_in_summary():
    calm = copy.deepcopy(FIXTURES["ncep_hrrr_conus"])
    for key, values in calm["hourly"].items():
        if key.startswith("wind_speed"):
            calm["hourly"][key] = [0 for _ in values]
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=calm))
    forecaster = Forecaster(httpx.AsyncClient(transport=transport))
    assert "H-triple-R: surface calm gusting 1, 6800 calm." in asyncio.run(forecaster.report(LOOKOUT, now=MORNING)).summary


@pytest.mark.parametrize(
    ("winds", "expected"),
    [
        ([(90, 6), (90, 6)], "light east"),
        ([(90, 7), (90, 7)], "medium east"),
        ([(90, 15), (90, 15)], "medium east"),
        ([(90, 16), (90, 16)], "strong east"),
        ([(90, 5), (270, 21)], "strong west"),
        ([(270, 21), (90, 5)], "strong west"),
        ([(90, 0), (270, 0)], "calm"),
        ([], None),
    ],
)
def test_overall_phrase(winds, expected):
    models = [model_wind(launch) for launch in winds]
    assert describe_overall([*models, ModelWind("X")]) == expected


def test_model_phrase():
    full = model_wind((315, 16), surface=(300, 7), gust=10)
    assert describe_model(full) == "surface northwest 7 gusting 10, 6800 northwest 16"
    steady = model_wind((315, 16), surface=(300, 7), gust=7)
    assert describe_model(steady) == "surface northwest 7, 6800 northwest 16"
    assert describe_model(model_wind((315, 16))) == "6800 northwest 16"


def test_gusty_compares_gust_with_surface_wind():
    steady = model_wind((360, 5), surface=(360, 10), gust=17)
    gusty = model_wind((360, 28), surface=(210, 5), gust=13)
    assert describe_overall([steady]) == "light north"
    assert describe_overall([steady, gusty]) == "strong north, gusty"


# Suits both of Lookout's everyday launches.
GOOD = model_wind((60, 8), surface=(60, 5), gust=12)
MAYBE = model_wind((360, 4), surface=(360, 3), gust=6)
BAD = model_wind((290, 28), surface=(270, 10), gust=30)
NO_DATA = ModelWind("X", problem="has no forecast for that time yet")


@pytest.mark.parametrize(
    ("degrees", "verdict"),
    [(0, "maybe"), (45, "flyable"), (90, "flyable"), (135, "maybe"), (180, "not flyable"),
     (225, "not flyable"), (270, "not flyable"), (315, "not flyable")],
)
def test_verdict_by_direction(degrees, verdict):
    winds = [model_wind((degrees, 5), surface=(degrees, 5))]
    assert judge_day(date(2026, 12, 25), winds, LOOKOUT).verdict == verdict


def test_west_wind_aloft_rules_out_a_good_surface_wind():
    winds = [model_wind((270, 20), surface=(90, 5))]
    assert judge_day(date(2026, 12, 25), winds, LOOKOUT).verdict == "not flyable"


@pytest.mark.parametrize(
    ("surface", "launch", "gust", "verdict"),
    [(15, 15, 45, "flyable"), (16, 10, 25, "not flyable"), (10, 16, 15, "not flyable")],
)
def test_verdict_by_sustained_speed(surface, launch, gust, verdict):
    winds = [model_wind((90, launch), surface=(90, surface), gust=gust)]
    assert judge_day(date(2026, 12, 25), winds, LOOKOUT).verdict == verdict


def outlook_text(*days, site=LOOKOUT) -> str:
    """Summarize days starting tomorrow (Thursday, December 24).

    :param days: Model winds for each day.
    :param site: Launch whose rules apply.
    :return: Spoken outlook.
    """
    outlooks = [judge_day(date(2026, 12, 24 + i), list(winds), site) for i, winds in enumerate(days)]
    return summarize_outlook(outlooks, MORNING, site)


def test_outlook_wording():
    assert outlook_text([BAD], [BAD], [BAD]) == "None of the next 3 days are flyable."
    assert outlook_text([BAD], [GOOD, NO_DATA], [BAD], [GOOD]) == (
        "Friday and Sunday are flyable."
        " Friday is northeast 5 gusting 12. Sunday is northeast 5 gusting 12."
    )
    assert outlook_text([GOOD], [MAYBE]) == (
        "Tomorrow is flyable. Friday is a maybe."
        " Tomorrow is northeast 5 gusting 12. Friday is north 3 gusting 6, from North launch."
    )
    assert outlook_text([BAD], [MAYBE]) == (
        "None of the next 2 days are clearly flyable. Friday is a maybe."
        " Friday is north 3 gusting 6, from North launch."
    )


def test_outlook_reports_model_disagreement():
    assert "Friday, models disagree: M northeast 5 gusting 12; M west 10 gusting 30" in (
        outlook_text([BAD], [GOOD, BAD])
    )


def test_outlook_mentions_strong_wind_at_launch_altitude():
    windy = model_wind((60, 18), surface=(60, 5), gust=12)
    assert "northeast 5 gusting 12, with northeast 18 at 6800." in (
        outlook_text([windy], site=dataclasses.replace(LOOKOUT, max_mph=20))
    )


def test_outlook_covers_days_until_rrfs_ends():
    outlook = asyncio.run(make_forecaster().outlook(LOOKOUT, now=MORNING))
    assert [day.date for day in outlook.days] == [
        "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-26"
    ]
    # RRFS stops at 11 AM on the last day, which still leaves a morning.
    assert [period.verdict == "no data" for period in outlook.days[-1].periods] == [
        False, False, True
    ]
    after_sunset = asyncio.run(make_forecaster().outlook(LOOKOUT, now=SUNSET))
    assert after_sunset.days[0].date == "2026-12-24"


def with_aloft(wind, *aloft) -> ModelWind:
    """Add winds aloft to a model's answer.

    :param wind: The model's answer.
    :param aloft: (altitude in feet, degrees, mph) for each level.
    :return: A copy with the winds aloft.
    """
    levels = [Wind(degrees, "", speed, altitude) for altitude, degrees, speed in aloft]
    return dataclasses.replace(wind, aloft=levels)


def test_aloft_warning_uses_lowest_altitude_that_qualifies():
    # 8k is too slow and 9k is not west, so 10k is the first to qualify.
    wind = with_aloft(GOOD, (8000, 270, 19), (9000, 360, 30), (10000, 270, 21), (12000, 270, 50))
    assert outlook_text([wind]).endswith("northeast 5 gusting 12, but wind at 10k is west 21.")


def test_aloft_warning_looks_across_models():
    high = with_aloft(GOOD, (10000, 270, 40))
    low = with_aloft(GOOD, (8000, 225, 20))
    assert find_aloft_warning([high, low], LOOKOUT).altitude_ft == 8000
    tied = with_aloft(GOOD, (8000, 315, 25))
    assert find_aloft_warning([low, tied], LOOKOUT).speed_mph == 25


def test_aloft_warning_absent():
    assert find_aloft_warning([with_aloft(GOOD, (8000, 90, 30)), NO_DATA], LOOKOUT) is None
    assert "but wind" not in outlook_text([GOOD])


def test_aloft_warning_with_disagreement():
    text = outlook_text([with_aloft(GOOD, (9000, 270, 22)), BAD])
    assert text.endswith("with west 28 at 6800, but wind at 9k is west 22.")


def test_rules_come_from_the_site():
    west_site = dataclasses.replace(LOOKOUT, launches=(Launch("Main", (Arc(260, 300),)),), max_mph=30)
    assert judge_day(date(2026, 12, 25), [BAD], west_site).verdict == "flyable"
    assert judge_day(date(2026, 12, 25), [GOOD], west_site).verdict == "not flyable"


def test_past_day():
    calls = []
    forecaster = make_forecaster(calls=calls)
    report = asyncio.run(forecaster.report(LOOKOUT, "2026-06-15", now=MORNING))
    assert report.summary.startswith("June 15 was not flyable: northwest in the morning")
    assert (report.verdict, report.valid_time) == ("not flyable", "2026-06-15T12:00:00-06:00")
    assert all("historical" in url for url in calls)


def test_past_day_names():
    def opening(day):
        summary = asyncio.run(make_forecaster().report(LOOKOUT, day, now=MORNING)).summary
        return summary.split(" was ")[0]

    assert opening("yesterday") == "Yesterday"
    assert opening("2025-06-15") == "June 15, 2025"


def test_past_day_without_one_model():
    forecaster = make_forecaster(down=["ncep_rrfs_conus"])
    empty = {"elevation": 1941.0, "hourly": {"time": []}}
    forecaster._history[(LOOKOUT, "ncep_rrfs_conus", date(2026, 6, 15), date(2026, 6, 15))] = (
        ModelData(empty, None, archived=True)
    )
    report = asyncio.run(forecaster.report(LOOKOUT, "2026-06-15", now=MORNING))
    assert report.summary.endswith("RRFS has no data for that day.")


def test_history_range():
    history = asyncio.run(
        make_forecaster().history(LOOKOUT, "2026-12-18", "2026-12-22", now=MORNING)
    )
    # The saved data covers three days (HRRR for two) and the next morning, then nothing.
    assert [day.verdict for day in history.days] == [
        "maybe", "not flyable", "maybe", "not flyable", "no data"
    ]
    assert history.summary == "2026-12-18 to 2026-12-22: 2 maybe, 2 not flyable, 1 no data."
    assert history.days[2].winds["HRRR"] == "has no data for that day"


@pytest.mark.parametrize(
    ("start", "end"),
    [("2026-12-20", "today"), ("2026-12-20", "2026-12-19"), ("2026-01-01", None), ("junk", None)],
)
def test_bad_history_ranges(start, end):
    with pytest.raises(ForecastError):
        asyncio.run(make_forecaster().history(LOOKOUT, start, end, now=MORNING))


def test_history_cache_is_bounded():
    forecaster = make_forecaster()

    async def ask():
        for day in range(1, 21):
            await forecaster.report(LOOKOUT, f"2026-06-{day:02d}", now=MORNING)

    asyncio.run(ask())
    assert len(forecaster._history) == 16


def test_reasons_name_the_model_height_and_limit():
    outlook = judge_day(date(2026, 12, 25), [BAD, GOOD], LOOKOUT)
    assert outlook.verdict == "maybe"
    assert outlook.reasons == [
        "M surface wind is medium west (270 degrees), the wrong direction",
        "M 6800 ft wind is strong west (290 degrees), the wrong direction",
        "Mid launch is only for pilots very experienced at this site",
    ]


def test_speed_limit_is_only_a_reason_when_the_direction_could_work():
    wrong = judge("lookout-golden", 270, speed=21)
    assert wrong.verdict == "not flyable"
    assert not any("limit" in reason for reason in wrong.reasons)
    good = judge("lookout-golden", 75, speed=21)
    assert good.verdict == "not flyable"
    assert "M 6800 ft wind is 21 mph, over the 15 mph limit" in good.reasons
    # Southeast is a maybe from South launch but wrong for North, so only South cites the speed.
    mixed = {launch.name: launch.reasons for launch in judge("lookout-golden", 140, 21).launches}
    assert "M 6800 ft wind is 21 mph, over the 15 mph limit" in mixed["South"]
    assert not any("limit" in reason for reason in mixed["North"])


def test_reasons_for_maybe_and_flyable_days():
    maybe = judge_day(date(2026, 12, 25), [model_wind((135, 4), surface=(90, 3))], LOOKOUT)
    assert maybe.reasons == [
        "North launch: M 6800 ft wind is southeast (135 degrees), which is only a maybe",
        "South launch: M 6800 ft wind is southeast (135 degrees), which is only a maybe",
        "Mid launch: M 6800 ft wind is light southeast (135 degrees), the wrong direction",
    ]
    assert judge_day(date(2026, 12, 25), [GOOD, NO_DATA], LOOKOUT).reasons == []


def test_every_answer_carries_reasons():
    forecaster = make_forecaster()
    report = asyncio.run(forecaster.report(LOOKOUT, "tomorrow", now=MORNING))
    outlook = asyncio.run(forecaster.outlook(LOOKOUT, now=MORNING))
    history = asyncio.run(forecaster.history(LOOKOUT, "2026-12-19", "2026-12-20", now=MORNING))
    for day in (report, *outlook.days, *history.days):
        assert bool(day.reasons) == (day.verdict != "flyable")
    assert "HRRR 6800 ft wind is strong northwest (296 degrees), the wrong direction" in report.reasons
    assert "limit" not in outlook.summary


def test_arcs_are_inclusive_and_cross_north():
    north = (Arc(338, 22),)
    assert [in_arcs(d, north) for d in (337, 338, 360, 0, 22, 23)] == [
        False, True, True, True, True, False
    ]
    assert in_arcs(360, (Arc(0, 360),)) and in_arcs(180, (Arc(0, 360),))
    assert not in_arcs(90, ())


@pytest.mark.parametrize(
    ("key", "degrees", "verdict"),
    [
        ("lookout-golden", 180, "not flyable"),
        ("boulder", 135, "flyable"), ("boulder", 20, "maybe"), ("boulder", 270, "not flyable"),
        ("mt-herman", 60, "flyable"), ("mt-herman", 100, "maybe"),
        ("mt-herman", 180, "not flyable"),
        ("kenosha-pass", 180, "flyable"), ("kenosha-pass", 225, "maybe"),
        ("kenosha-pass", 0, "not flyable"),
        ("loveland-pass", 270, "flyable"), ("loveland-pass", 200, "maybe"),
        ("loveland-pass", 90, "not flyable"),
        # The club gives only a facing for these two, so they never beat a maybe.
        ("copper-mountain", 270, "maybe"), ("copper-mountain", 180, "not flyable"),
        ("aspen", 90, "maybe"), ("aspen", 270, "maybe"), ("aspen", 180, "not flyable"),
        ("glenwood-lookout", 200, "flyable"), ("glenwood-lookout", 130, "maybe"),
        ("glenwood-lookout", 60, "not flyable"),
        ("crested-butte", 290, "flyable"), ("crested-butte", 255, "maybe"),
        ("crested-butte", 200, "not flyable"),
        ("bellyache", 20, "flyable"), ("bellyache", 330, "maybe"),
        ("bellyache", 250, "not flyable"),
        ("peak-6", 270, "flyable"), ("peak-6", 305, "maybe"), ("peak-6", 90, "not flyable"),
        ("glenwood-red-mountain", 90, "flyable"), ("glenwood-red-mountain", 40, "maybe"),
        ("glenwood-red-mountain", 270, "not flyable"),
        ("williams-peak", 200, "flyable"), ("williams-peak", 165, "maybe"),
        ("williams-peak", 30, "not flyable"),
        ("mt-victoria", 40, "flyable"), ("mt-victoria", 240, "maybe"),
        ("mt-victoria", 180, "not flyable"),
        ("stovepipe", 200, "flyable"), ("stovepipe", 150, "maybe"),
        ("stovepipe", 0, "not flyable"),
        ("villa-grove", 230, "flyable"), ("villa-grove", 275, "maybe"),
        ("villa-grove", 90, "not flyable"),
        ("the-duck", 270, "flyable"), ("the-duck", 235, "maybe"), ("the-duck", 90, "not flyable"),
        ("douglas-pass", 225, "flyable"), ("douglas-pass", 165, "maybe"),
        ("douglas-pass", 0, "not flyable"),
        ("ottos-ridge", 80, "flyable"), ("ottos-ridge", 130, "maybe"),
        ("ottos-ridge", 270, "not flyable"),
    ],
)
def test_each_site_judges_direction(key, degrees, verdict):
    winds = [model_wind((degrees, 5), surface=(degrees, 5))]
    assert judge_day(date(2026, 12, 25), winds, find_site(key)).verdict == verdict


@pytest.mark.parametrize("site", SITES.values(), ids=SITES)
def test_site_settings_make_sense(site):
    assert site.altitude_ft < site.aloft_altitudes_ft[0]
    assert list(site.aloft_altitudes_ft) == sorted(site.aloft_altitudes_ft)
    assert site.notes
    assert 4000 < site.altitude_ft < 14000
    assert all(launch.good_directions or launch.maybe_directions for launch in site.launches)
    assert len({launch.name for launch in site.launches}) == len(site.launches)
    assert site.info_url.startswith("https://")


def judge(key, degrees, speed=5) -> DayOutlook:
    """Judge a day with one wind everywhere.

    :param key: Site key.
    :param degrees: Wind direction.
    :param speed: Wind speed in mph.
    :return: The day's outlook.
    """
    winds = [model_wind((degrees, speed), surface=(degrees, speed))]
    return judge_day(date(2026, 12, 25), winds, find_site(key))


@pytest.mark.parametrize(
    ("key", "degrees", "verdict", "names"),
    [
        ("lookout-golden", 75, "flyable", ["North", "South"]),
        ("lookout-golden", 50, "flyable", ["North"]),
        ("lookout-golden", 95, "flyable", ["South"]),
        ("lookout-golden", 10, "maybe", ["North"]),
        ("lookout-golden", 140, "maybe", ["South"]),
        ("lookout-golden", 270, "not flyable", []),
        ("boulder", 25, "flyable", ["Three-Quarter", "Halfway Bench", "South"]),
        ("mt-herman", 60, "flyable", ["North"]),
        ("mt-herman", 140, "maybe", ["North", "South"]),
    ],
)
def test_day_takes_its_best_launch(key, degrees, verdict, names):
    outlook = judge(key, degrees)
    assert (outlook.verdict, best_launches(outlook)) == (verdict, names)


def test_models_must_agree_on_the_same_launch():
    # One model suits only North and the other only South, so neither launch is a sure thing.
    winds = [model_wind((20, 5), surface=(20, 5)), model_wind((140, 5), surface=(140, 5))]
    outlook = judge_day(date(2026, 12, 25), winds, LOOKOUT)
    assert (outlook.verdict, outlook.models_disagree) == ("maybe", True)


def test_launch_is_spoken_only_when_it_narrows_things_down():
    def text(degrees):
        return outlook_text([model_wind((degrees, 5), surface=(degrees, 5))])

    assert text(75) == "Tomorrow is flyable. Tomorrow is east 5."
    assert text(50) == "Tomorrow is flyable. Tomorrow is northeast 5, from North launch."
    assert "from Three-Quarter, Halfway Bench or South launch" in outlook_text(
        [model_wind((25, 5), surface=(25, 5))], site=find_site("boulder")
    )


def test_reasons_name_a_launch_only_when_they_differ():
    assert judge("lookout-golden", 270).reasons == [
        "M surface wind is light west (270 degrees), the wrong direction",
        "M 6800 ft wind is light west (270 degrees), the wrong direction",
    ]
    southeast = judge("lookout-golden", 140).reasons
    assert "North launch: M surface wind is light southeast (140 degrees), the wrong direction" in southeast
    assert "South launch: M surface wind is southeast (140 degrees), which is only a maybe" in southeast


def test_experts_only_launch_is_never_suggested_without_saying_so():
    south_only = dataclasses.replace(
        find_site("mt-herman"), launches=find_site("mt-herman").launches[1:]
    )
    text = outlook_text([model_wind((140, 5), surface=(140, 5))], site=south_only)
    assert "is not clearly flyable" in text
    assert text.endswith("from South launch, which is for experts only.")
    # At a site with another choice, only that one is spoken.
    assert "South" not in outlook_text(
        [model_wind((140, 5), surface=(140, 5))], site=find_site("mt-herman")
    )


def test_matching_winds_are_spoken_once():
    wind = model_wind((106, 4), surface=(95, 4))
    assert "at 6800" not in outlook_text([wind])


def archive_forecaster(handle) -> Forecaster:
    """Build a forecaster with a custom archive.

    :param handle: Async function that answers each request.
    :return: The forecaster.
    """
    return Forecaster(httpx.AsyncClient(transport=httpx.MockTransport(handle)))


def test_models_are_not_asked_about_days_before_their_archive():
    calls = []
    history = asyncio.run(
        make_forecaster(calls=calls).history(LOOKOUT, "2026-04-04", "2026-04-04", now=MORNING)
    )
    assert len(calls) == 1 and "ncep_hrrr_conus" in calls[0]
    assert history.days[0].winds["RRFS"] == "has no data for that day"
    # A range that reaches into the archive still asks both.
    asyncio.run(
        make_forecaster(calls=calls).history(LOOKOUT, "2026-09-20", "2026-09-30", now=MORNING)
    )
    assert len(calls) == 3


def test_archive_requests_go_one_at_a_time():
    running = most = 0

    async def handle(request):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1
        params = request.url.params
        return httpx.Response(200, json=past_fixture(params["models"], params["start_date"]))

    async def ask():
        forecaster = archive_forecaster(handle)
        await asyncio.gather(
            *(forecaster.history(site, "2026-12-19", "2026-12-20", now=MORNING)
              for site in SITES.values())
        )

    asyncio.run(ask())
    assert most == 1


@pytest.mark.parametrize("trouble", ["refused", "timeout", "deadline"])
@pytest.mark.parametrize("day", ["2026-04-04", "2026-12-19"])
def test_archive_trouble_pauses_requests(monkeypatch, trouble, day):
    calls = []
    if trouble == "deadline":
        monkeypatch.setattr("forecast.HISTORY_TIMEOUT_SECONDS", 0.05)

    async def handle(request):
        calls.append(request)
        if trouble == "refused":
            return httpx.Response(429, json={"reason": "Too many concurrent requests"})
        if trouble == "timeout":
            raise httpx.ReadTimeout("slow")
        await asyncio.sleep(5)

    async def ask():
        forecaster = archive_forecaster(handle)
        for site in (LOOKOUT, find_site("boulder")):
            with pytest.raises(ForecastError, match="archive is busy"):
                await forecaster.history(site, day, day, now=MORNING)
        assert len(calls) == 1
        # Once the pause is over, it asks again.
        forecaster._history_paused_until = 0
        with pytest.raises(ForecastError):
            await forecaster.history(LOOKOUT, day, day, now=MORNING)
        assert len(calls) == 2

    asyncio.run(ask())


def test_other_archive_failures_do_not_pause():
    async def handle(request):
        return httpx.Response(503)

    with pytest.raises(ForecastError, match="archive isn't responding"):
        asyncio.run(
            archive_forecaster(handle).history(LOOKOUT, "2026-04-04", "2026-04-04", now=MORNING)
        )


def test_failures_are_logged_briefly(caplog):
    async def handle(request):
        return httpx.Response(429, json={"reason": "Too many concurrent requests"})

    with caplog.at_level("INFO"), pytest.raises(ForecastError):
        asyncio.run(
            archive_forecaster(handle).history(LOOKOUT, "2026-04-04", "2026-04-04", now=MORNING)
        )
    (record,) = caplog.records
    assert "ncep_hrrr_conus" in record.message and "Too many concurrent" in record.message
    assert "hPa" not in record.message and len(record.message) < 400


def utc(day, hour, minute=0) -> datetime:
    """Build a December 2026 time.

    :param day: Day of the month.
    :param hour: Hour in UTC.
    :param minute: Minute.
    :return: The time.
    """
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


@pytest.mark.parametrize(
    ("name", "latest", "target", "started", "expected"),
    [
        # Within 18 hours, the newest hourly run counts and the next one replaces it.
        ("HRRR", utc(23, 23), utc(24, 17), utc(23, 23), utc(24, 1, 31)),
        # Past that, only the 00, 06, 12 and 18Z runs do.
        ("HRRR", utc(23, 23), utc(24, 19), utc(23, 18), utc(24, 1, 31)),
        ("HRRR", utc(24, 1), utc(25, 19), utc(24, 0), utc(24, 7, 31)),
        # Once the hour has started, no later run forecasts it.
        ("HRRR", utc(23, 23), utc(23, 19), utc(23, 19), None),
        ("RRFS", utc(23, 18), utc(26, 19), utc(23, 18), utc(24, 1, 31)),
    ],
)
def test_run_behind_each_hour(name, latest, target, started, expected):
    interval = timedelta(hours=1 if name == "HRRR" else 6)
    # Results arrive 91 minutes after each run starts.
    run = ModelRun(latest, latest + timedelta(minutes=91), interval)
    timing = find_run(name, run, target)
    if name == "RRFS":
        expected = latest + interval + timedelta(minutes=91)
    assert (timing.started, timing.next_expected) == (started, expected)


def test_freshness_is_reported():
    forecaster = make_forecaster()
    report = asyncio.run(forecaster.report(LOOKOUT, "tomorrow", now=MORNING))
    outlook = asyncio.run(forecaster.outlook(LOOKOUT, now=MORNING))
    for answer in (report, outlook):
        assert "HRRR for" in answer.freshness and "RRFS for" in answer.freshness
        assert "newer run expected around" in answer.freshness
        assert "OLD COPY" not in answer.freshness and "isn't responding" not in answer.summary
        assert "Open-Meteo" in answer.source
    past = asyncio.run(forecaster.report(LOOKOUT, "2026-12-19", now=MORNING))
    assert past.freshness == "" and past.winds[0].fetched_minutes_ago is None


def age_cache(forecaster, minutes, model_ids=tuple(MODELS.values())):
    """Make saved forecasts look older.

    :param forecaster: Forecaster whose cache to change.
    :param minutes: Minutes to add.
    :param model_ids: Models to change.
    """
    for key, (fetched_at, data) in forecaster._cache.items():
        if key[1] in model_ids:
            forecaster._cache[key] = (fetched_at - minutes * 60, data)


def test_old_copy_is_used_and_labeled_when_service_is_down():
    down, calls = [], []
    forecaster = make_forecaster(down=down, calls=calls)

    async def ask():
        await forecaster.outlook(LOOKOUT, now=MORNING)
        age_cache(forecaster, 29)
        assert "isn't responding" not in (await forecaster.outlook(LOOKOUT, now=MORNING)).summary
        assert len(calls) == 4

        down.extend(MODELS.values())
        age_cache(forecaster, 11)
        old = await forecaster.outlook(LOOKOUT, now=MORNING)
        assert old.summary.startswith(
            "The weather service isn't responding, so this forecast is from 40 minutes ago. "
        )
        assert "OLD COPY, downloaded 40 minutes ago" in old.freshness
        assert old.days[0].winds[0].stale
        # The next caller gets the old copy straight away instead of waiting for another failure.
        attempts = len(calls)
        await forecaster.report(LOOKOUT, now=MORNING)
        assert len(calls) == attempts

        # Recovery replaces it.
        down.clear()
        forecaster._retry_at.clear()
        assert "isn't responding" not in (await forecaster.outlook(LOOKOUT, now=MORNING)).summary

        down.extend(MODELS.values())
        age_cache(forecaster, 181)
        with pytest.raises(ForecastError, match="isn't responding"):
            await forecaster.outlook(LOOKOUT, now=MORNING)

    asyncio.run(ask())


def test_only_the_failed_model_is_labeled_old():
    down = []
    forecaster = make_forecaster(down=down)

    async def ask():
        await forecaster.outlook(LOOKOUT, now=MORNING)
        down.append("ncep_hrrr_conus")
        age_cache(forecaster, 120)
        return await forecaster.report(LOOKOUT, "tomorrow", now=MORNING)

    report = asyncio.run(ask())
    assert "so H-triple-R is from 2 hours ago." in report.summary
    assert [wind.stale for wind in report.winds] == [True, False]


def test_slow_site_does_not_hold_up_another():
    async def ask():
        release = asyncio.Event()
        finished = []
        normal = make_forecaster()

        async def handle(request):
            if request.url.params.get("latitude") == str(LOOKOUT.latitude):
                await release.wait()
            return await normal._client._transport.handle_async_request(request)

        forecaster = Forecaster(httpx.AsyncClient(transport=httpx.MockTransport(handle)))

        async def outlook(site):
            await forecaster.outlook(site, now=MORNING)
            finished.append(site.key)

        slow = asyncio.create_task(outlook(LOOKOUT))
        await asyncio.sleep(0.01)
        await asyncio.wait_for(outlook(find_site("boulder")), 2)
        release.set()
        await slow
        return finished

    assert asyncio.run(ask()) == ["boulder", "lookout-golden"]


GOLDEN = (39.7555, -105.2211)


def test_distance():
    # One degree of latitude is about 69 miles.
    assert distance_miles(LOOKOUT, LOOKOUT.latitude + 1, LOOKOUT.longitude) == pytest.approx(69.1, abs=0.1)
    assert distance_miles(LOOKOUT, LOOKOUT.latitude, LOOKOUT.longitude) == 0


def test_nearby_sorts_by_distance_and_matches_the_full_outlook():
    async def ask():
        forecaster = make_forecaster()
        nearby = await forecaster.nearby(*GOLDEN, 25, now=MORNING)
        return nearby, await forecaster.outlook(LOOKOUT, now=MORNING)

    nearby, outlook = asyncio.run(ask())
    assert [(site.key, site.distance_miles) for site in nearby.sites] == [
        ("lookout-golden", 1), ("boulder", 21)
    ]
    assert [(day.date, day.verdict) for day in nearby.sites[0].days] == [
        (day.date, day.verdict) for day in outlook.days
    ]
    assert nearby.summary.startswith("2 sites within 25 miles.")
    assert nearby.freshness == outlook.freshness


def test_nearby_with_no_sites_names_the_nearest():
    calls = []
    nearby = asyncio.run(make_forecaster(calls=calls).nearby(35.08, -106.65, 100, now=MORNING))
    assert (nearby.sites, calls) == ([], [])
    assert "within 100 miles. The nearest is Villa Grove, 2" in nearby.summary


@pytest.mark.parametrize(
    "place", [(91, 0, 50), (0, 181, 50), (*GOLDEN, 0), (*GOLDEN, 501), (float("nan"), 0, 50)]
)
def test_nearby_rejects_bad_searches(place):
    with pytest.raises(ForecastError):
        asyncio.run(make_forecaster().nearby(*place, now=MORNING))


def test_nearby_survives_one_site_failing(monkeypatch):
    forecaster = make_forecaster()
    outlook = forecaster.outlook

    async def flaky(site, now=None):
        if site.key == "boulder":
            raise ForecastError("Nothing here.")
        return await outlook(site, now)

    monkeypatch.setattr(forecaster, "outlook", flaky)
    nearby = asyncio.run(forecaster.nearby(*GOLDEN, 25, now=MORNING))
    lookout, boulder = nearby.sites
    assert lookout.days and lookout.problem is None
    assert (boulder.days, boulder.problem) == ([], "Nothing here.")
    assert "No forecast for Boulder Wonderland." in nearby.summary


def test_nearby_fails_when_everything_is_down():
    with pytest.raises(ForecastError, match="isn't responding"):
        asyncio.run(make_forecaster(down=MODELS.values()).nearby(*GOLDEN, 25, now=MORNING))


def test_nearby_limits_how_many_sites_load_at_once(monkeypatch):
    forecaster = make_forecaster()
    outlook, running, most = forecaster.outlook, 0, 0

    async def counted(site, now=None):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1
        return await outlook(site, now)

    monkeypatch.setattr(forecaster, "outlook", counted)
    nearby = asyncio.run(forecaster.nearby(*GOLDEN, 500, now=MORNING))
    assert (len(nearby.sites), most) == (len(SITES), 5)


def test_nearby_wording():
    def site(name, *verdicts, stale=False):
        days = [BriefDay(f"2026-12-{23 + i}", verdict, {}) for i, verdict in enumerate(verdicts)]
        return NearbySite(name, name, 1, 6000, 12, days, stale, None, "", "")

    sites = [site("A", "flyable", "maybe"), site("B", "flyable", "not flyable")]
    assert summarize_nearby(sites, 50, MORNING.date()) == (
        "2 sites within 50 miles. Today: flyable at A and B. Tomorrow: a maybe at A."
    )
    assert summarize_nearby([site("A", "not flyable", stale=True)], 7.5, MORNING.date()) == (
        "The weather service is down, so some of these numbers are an old copy."
        " 1 site within 7.5 miles. None look flyable on the days the models reach."
    )
    windy = site("A", "maybe", "not flyable")
    windy = dataclasses.replace(
        windy, days=[dataclasses.replace(day, aloft_warning="west 30 at 12000") for day in windy.days]
    )
    assert summarize_nearby([windy], 50, MORNING.date()) == (
        "1 site within 50 miles. Today: a maybe at A. Strong wind aloft at A."
    )


def windows_for(*winds, site=LOOKOUT):
    """Find the windows in a run of hours starting at 8 AM.

    :param winds: One wind per hour as (degrees, mph), or None for a missing hour.
    :param site: Site whose rules apply.
    :return: The model's day.
    """
    hours = [
        (f"{8 + i:02d}:00", model_wind(w, surface=w) if w else NO_DATA) for i, w in enumerate(winds)
    ]
    return find_windows("RRFS", hours, site)


WEST, EAST, EDGE = (280, 8), (70, 6), (120, 6)


def test_windows_normal_day():
    day = windows_for(WEST, EDGE, EAST, EAST, WEST)
    window, = day.windows
    assert (window.start, window.end, window.ended_by) == ("09:00", "11:00", "west 8")
    assert window.flyable_hours == ["10:00", "11:00"]
    assert not day.interrupted
    assert describe_model_day(day, "12:00") == "RRFS: on 9 AM to 11 AM, then west 8."


def test_windows_flag_a_midday_switch():
    day = windows_for(EAST, WEST, EAST, EAST)
    assert [(w.start, w.end, w.ended_by) for w in day.windows] == [
        ("08:00", "08:00", "west 8"), ("10:00", "11:00", None)
    ]
    assert day.interrupted
    assert describe_model_day(day, "11:00") == (
        "RRFS: on at 8 AM only, then west 8; on again 10 AM to 11 AM."
        " It switches off partway through, which is a bad sign."
    )


def test_windows_too_strong_ends_a_window():
    assert windows_for(EAST, (90, 25)).windows[0].ended_by == "east 25"


def test_windows_missing_hours_are_not_a_switch():
    day = windows_for(EAST, None, EAST, None)
    assert len(day.windows) == 2 and not day.interrupted
    assert describe_model_day(day, "11:00").endswith("Its forecast ends at 10 AM.")


def test_windows_never_on_or_no_forecast():
    assert describe_model_day(windows_for(WEST, WEST), "09:00") == "RRFS: never on."
    assert describe_model_day(windows_for(None, None), "09:00") == "RRFS: no forecast."


def test_timeline_covers_daylight_and_agrees_with_the_report():
    async def ask():
        calls = []
        forecaster = make_forecaster(calls=calls)
        outlook = await forecaster.outlook(LOOKOUT, now=MORNING)
        before = len(calls)
        timeline = await forecaster.timeline(LOOKOUT, "tomorrow", now=MORNING)
        # Every hour is already downloaded, so this costs no more requests.
        assert len(calls) == before
        return outlook, timeline

    outlook, timeline = asyncio.run(ask())
    assert (timeline.sunrise, timeline.sunset) == ("07:18", "16:41")
    assert [hour.time for hour in timeline.hours] == [f"{h:02d}:00" for h in range(8, 17)]
    noon = next(hour for hour in timeline.hours if hour.time == "12:00")
    assert noon.verdict == outlook.days[1].verdict
    assert timeline.summary.startswith("Tomorrow at Lookout Mountain. H-triple-R:")


def test_timeline_past_day():
    timeline = asyncio.run(make_forecaster().timeline(LOOKOUT, "2026-12-23", now=MORNING + timedelta(days=9)))
    assert timeline.date == "2026-12-23" and len(timeline.hours) == 9
    assert timeline.freshness == ""


def test_timeline_hours_past_a_models_reach():
    timeline = asyncio.run(make_forecaster().timeline(LOOKOUT, "2026-12-25", now=MORNING))
    assert {hour.winds["HRRR"] for hour in timeline.hours} == {"ends at 5 AM"}


def test_timeline_survives_one_model_down():
    timeline = asyncio.run(
        make_forecaster(down=["ncep_hrrr_conus"]).timeline(LOOKOUT, "tomorrow", now=MORNING)
    )
    assert "H-triple-R: no forecast. RRFS:" in timeline.summary


def day_data(winds: dict[int, tuple], sunrise="06:30", sunset="16:42", gust=None) -> ModelData:
    """Build a model's data for December 24 with the same wind at every height.

    :param winds: (degrees, mph) for each hour covered.
    :param sunrise: Local time, HH:MM.
    :param sunset: Local time, HH:MM.
    :param gust: Surface gust in mph at every hour, if any.
    :return: The data.
    """
    forecast = copy.deepcopy(FIXTURES["ncep_rrfs_conus"])
    hourly, blank = forecast["hourly"], (None, None)
    for index, time_text in enumerate(hourly["time"]):
        on_day = time_text.startswith("2026-12-24")
        degrees, speed = winds.get(int(time_text[11:13]), blank) if on_day else blank
        for name in hourly:
            if name.startswith("wind_direction"):
                hourly[name][index] = degrees
            elif name.startswith("wind_speed"):
                hourly[name][index] = speed
            elif name == "wind_gusts_10m":
                hourly[name][index] = gust if speed is not None else None
    forecast["daily"] = {
        "time": ["2026-12-24"],
        "sunrise": [f"2026-12-24T{sunrise}"], "sunset": [f"2026-12-24T{sunset}"],
    }
    return ModelData(forecast, None)


def whole_day(winds, now=MORNING, site=LOOKOUT, **options) -> DayOutlook:
    """Judge December 24 with both models agreeing.

    :param winds: As for `day_data`.
    :param now: Current time.
    :param site: Site to judge.
    :param options: Passed to `day_data`.
    :return: The day's outlook.
    """
    data = day_data(winds, **options)
    return judge_whole_day(date(2026, 12, 24), [data, data], site, now)


EASTERLY, WESTERLY = (75, 6), (270, 20)


def test_good_morning_counts_even_when_midday_is_bad():
    day = whole_day({hour: EASTERLY if hour < 11 else WESTERLY for hour in range(24)})
    assert (day.verdict, day.hour) == ("flyable", "10:00")
    assert [(p.name, p.start, p.end, p.verdict, p.summary) for p in day.periods] == [
        ("morning", "07:00", "10:00", "flyable", "flyable"),
        ("midday", "11:00", "13:00", "not flyable", "strong west"),
        ("afternoon", "14:00", "16:00", "not flyable", "strong west"),
    ]
    assert summarize_outlook([day], MORNING, LOOKOUT) == (
        "Tomorrow is flyable in the morning and strong west at midday and in the afternoon."
        " Tomorrow at 10 AM is east 6."
    )
    brief = brief_day(day)
    assert brief.when == "in the morning"
    assert brief.periods == {
        "morning": "flyable", "midday": "strong west", "afternoon": "strong west"
    }


@pytest.mark.parametrize(
    ("winds", "expected"),
    [
        ({h: EASTERLY for h in range(24)}, "flyable all day"),
        ({h: WESTERLY for h in range(24)}, "strong west all day"),
        ({h: (270, 10) for h in range(24)}, "west all day"),
        ({h: (75, 25) for h in range(24)}, "too windy from the east all day"),
        ({h: EASTERLY if h in (8, 9) else WESTERLY for h in range(24)},
         "flyable for part of the morning and strong west at midday and in the afternoon"),
        ({h: EASTERLY for h in range(12)},
         "flyable in the morning and for part of midday and no data in the afternoon"),
    ],
)
def test_day_phrases(winds, expected):
    assert describe_periods(whole_day(winds).periods) == expected


def test_partial_period_lists_its_hours():
    morning = whole_day({h: EASTERLY if h in (8, 9) else WESTERLY for h in range(24)}).periods[0]
    assert (morning.summary, morning.usable_hours) == ("flyable 8 AM to 9 AM", ["08:00", "09:00"])
    single = whole_day({h: EASTERLY if h == 9 else WESTERLY for h in range(24)}, gust=20).periods[0]
    assert (single.summary, single.max_gust_mph) == ("flyable at 9 AM only, gusty", 20)


def test_today_leaves_out_hours_that_have_passed():
    winds = {hour: EASTERLY if hour < 11 else WESTERLY for hour in range(24)}
    noon = datetime(2026, 12, 24, 12, 30, tzinfo=DENVER)
    day = whole_day(winds, now=noon)
    assert day.verdict == "not flyable"
    assert [(p.name, p.start) for p in day.periods] == [("midday", "12:00"), ("afternoon", "14:00")]
    assert describe_periods(day.periods) == "strong west for the rest of the day"


def test_last_period_follows_the_sun():
    hours = list(range(6, 21))
    assert [name for name, _ in split_day(hours, 17)] == ["morning", "midday", "afternoon"]
    late = split_day(hours, 20)
    assert late[1:] == [("midday", [11, 12, 13, 14, 15]), ("evening", [16, 17, 18, 19, 20])]


def test_later_hours_use_the_model_that_covers_them():
    short = day_data({hour: EASTERLY for hour in range(12)})
    long = day_data({hour: EASTERLY for hour in range(24)})
    day = judge_whole_day(date(2026, 12, 24), [short, long], LOOKOUT, MORNING)
    assert describe_periods(day.periods) == "flyable all day"
    assert day.hour == "12:00" and day.winds[0].problem == "ends at 11 AM"


def test_usual_hour_only_breaks_ties():
    allday = {hour: EASTERLY for hour in range(24)}
    assert whole_day(allday, site=dataclasses.replace(LOOKOUT, hour=9)).hour == "09:00"
    assert whole_day(allday).hour == "12:00"


def test_nearby_says_when():
    day = brief_day(whole_day({hour: EASTERLY if hour < 11 else WESTERLY for hour in range(24)}))
    site = NearbySite("a", "A", 1, 6000, 12, [day], False, None, "", "")
    assert summarize_nearby([site], 50, MORNING.date()) == (
        "1 site within 50 miles. Tomorrow: flyable at A in the morning."
    )
