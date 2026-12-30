import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metro


def station(name, entry_peak, exit_peak, size=1.0, dates=("2025-09-01", "2025-09-02")):
    """A small made-up station with one entry peak and one exit peak (test input only)."""
    hours = np.arange(24)
    return pd.concat(pd.DataFrame({
        "date": pd.Timestamp(d), "hour": hours, "station": name,
        "entries": np.round(size * (10 + 500 * (hours == entry_peak))).astype(int),
        "exits": np.round(size * (10 + 500 * (hours == exit_peak))).astype(int),
    }) for d in dates)


@pytest.fixture
def network():
    parts = []
    for i in range(3):
        parts += [station(f"home{i}", 9, 18, 1 + i), station(f"work{i}", 18, 9, 1 + i),
                  station(f"mixed{i}", 13, 13, 1 + i)]
    return pd.concat(parts, ignore_index=True)


def test_shape_sums_to_one_and_ignores_station_size(network):
    shape = metro.daily_shape(network)
    np.testing.assert_allclose(shape["entries"].sum(axis=1), 1)
    np.testing.assert_allclose(shape["exits"].sum(axis=1), 1)
    np.testing.assert_allclose(shape.loc["home0"], shape.loc["home2"])


def test_groups_are_found_and_named_by_direction(network):
    shape = metro.daily_shape(network)
    model = metro.fit_groups(shape)
    groups = metro.assign(model, metro.name_groups(model, shape), shape)
    assert set(groups[["home0", "home1", "home2"]]) == {"Home-end"}
    assert set(groups[["work0", "work1", "work2"]]) == {"Work-end"}
    assert set(groups[["mixed0", "mixed1", "mixed2"]]) == {"Mixed"}


def test_working_days_drop_weekends_and_holidays():
    df = pd.DataFrame({"date": pd.date_range("2025-09-01", "2025-09-08")})
    kept = metro.working_days(df, "2025-09-01", "2025-09-08")["date"].dt.day.tolist()
    assert kept == [1, 2, 3, 4, 8]


def test_own_shape_is_exact_when_days_repeat(network):
    shape = metro.daily_shape(network)
    model = metro.fit_groups(shape)
    groups = metro.assign(model, metro.name_groups(model, shape), shape)
    errors = metro.shape_errors(network, network, groups)["All stations"]
    assert errors["Station's own shape"] == pytest.approx(0, abs=1e-9)
    assert errors["Group shape"] < errors["Network average shape"]


def test_group_shape_leaves_out_the_station_being_predicted(network):
    """If a station is unlike its group, the group forecast must not contain its own data."""
    odd = pd.concat([network[network["station"].isin(["home0", "home1"])],
                     station("work0", 18, 9), station("work1", 18, 9),
                     station("mixed0", 13, 13), station("mixed1", 6, 6)])
    shape = metro.daily_shape(odd)
    groups = pd.Series({"home0": "Home-end", "home1": "Home-end", "work0": "Work-end",
                        "work1": "Work-end", "mixed0": "Mixed", "mixed1": "Mixed"}).reindex(shape.index)
    errors = metro.shape_errors(odd, odd, groups).loc["Group shape"]
    # mixed0 is predicted only from mixed1 (and the reverse), so both peaks are missed twice.
    per_station_error, total = 2 * 500, 500 + 10 * len(metro.HOURS)
    assert errors["Mixed"] == pytest.approx(per_station_error / total)


def test_real_data_is_complete_and_periods_do_not_overlap():
    df = metro.load()
    assert not df.duplicated(["date", "hour", "station"]).any()
    assert (df[["entries", "exits"]] >= 0).all().all()
    train = metro.working_days(df, "2025-09-01", metro.SPLIT)
    test = metro.working_days(df, "2025-09-16", "2025-09-30")
    assert train["date"].max() < test["date"].min()
    assert train.groupby("date")["station"].nunique().eq(83).all()
