"""Run with `python -m pytest` from the project folder."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demand  # noqa: E402


@pytest.fixture(scope="module")
def half_hourly():
    return demand.load()


@pytest.fixture(scope="module")
def daily(half_hourly):
    return demand.to_daily(half_hourly)


def test_data_is_complete(half_hourly, daily):
    """Three full years, no gaps, and clock changes give 46 or 50 half-hours."""
    assert half_hourly.notna().all().all()
    assert (half_hourly.index.to_series().diff().dropna() == pd.Timedelta("30min")).all()
    assert len(daily) == 366 + 365 + 365
    sizes = half_hourly.groupby(half_hourly.index.date).size().value_counts()
    assert sizes.to_dict() == {48: 1090, 46: 3, 50: 3}


def test_lags_point_to_the_past(daily):
    d = demand.make_features(daily)
    day = pd.Timestamp("2013-06-20")
    assert d.loc[day, "peak_lag1"] == daily.loc["2013-06-19", "peak"]
    assert d.loc[day, "peak_lag7"] == daily.loc["2013-06-13", "peak"]
    assert d.loc[day, "peak_mean7"] == pytest.approx(daily.loc["2013-06-13":"2013-06-19", "peak"].mean())


def test_features_do_not_see_the_forecast_day(daily):
    """Changing a day's own demand and weather must not change its no-weather features."""
    day = pd.Timestamp("2014-01-16")
    changed = daily.copy()
    changed.loc[day:, ["peak", "tmax", "tmin", "tmean"]] = 1.0
    columns = demand.SETS["no_weather"]
    before = demand.make_features(daily).loc[day, columns]
    after = demand.make_features(changed).loc[day, columns]
    pd.testing.assert_series_equal(before, after)


def test_forecasts_do_not_use_later_demand(daily):
    """Scrambling demand from July on must leave forecasts up to 1 July unchanged."""
    changed = daily.copy()
    changed.loc["2014-07-01":, "peak"] = 0.0
    args = (demand.SETS["weather"], lambda: demand.linear(1), 2014)
    a = demand.rolling_forecast(demand.make_features(daily), *args)[:"2014-07-01"]
    b = demand.rolling_forecast(demand.make_features(changed), *args)[:"2014-07-01"]
    np.testing.assert_allclose(a, b)


def test_forecast_covers_every_day_once(daily):
    d = demand.make_features(daily)
    f = demand.rolling_forecast(d, demand.SETS["no_weather"], lambda: demand.linear(1), 2014)
    assert f.index.equals(pd.date_range("2014-01-01", "2014-12-31"))


def test_score_on_known_errors():
    days = pd.date_range("2014-01-01", periods=12)
    actual = pd.Series(np.arange(100.0, 112.0), index=days)
    tmax = pd.Series([40.0] * 2 + [20.0] * 10, index=days)
    s = demand.score(actual, actual - 2, tmax)
    assert (s["mae"], s["rmse"], s["bias_hot"], s["top10_found"]) == (2, 2, -2, 10)
