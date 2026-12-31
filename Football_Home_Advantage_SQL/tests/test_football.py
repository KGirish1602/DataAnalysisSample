"""Tests on tiny hand-made examples, so they run without downloading anything."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import football as fb


def make_raw(rows):
    cols = ["date", "home_team", "away_team", "home_score", "away_score", "neutral"]
    return pd.DataFrame(rows, columns=cols).assign(tournament="Cup", city="X", country="X")


def fixtures_from(rows):
    con = fb.build_database(make_raw(rows))
    return pd.read_sql("SELECT * FROM return_fixtures ORDER BY first_date", con)


def test_strength_gap_cancels_out():
    # A is 2 goals better than B, and being at home is worth 1 goal.
    f = fixtures_from([("2001-01-01", "A", "B", 3, 0, False), ("2001-06-01", "B", "A", 0, 1, False)])
    assert f["home_advantage_goals"].tolist() == [1.0]


def test_each_match_is_used_once():
    # Four alternating matches make two pairs, not three overlapping ones.
    f = fixtures_from([
        ("2001-01-01", "A", "B", 1, 0, False), ("2001-04-01", "B", "A", 1, 0, False),
        ("2001-07-01", "A", "B", 1, 0, False), ("2001-10-01", "B", "A", 1, 0, False)])
    used = f["first_match_id"].tolist() + f["second_match_id"].tolist()
    assert len(f) == 2 and len(set(used)) == 4


@pytest.mark.parametrize("second", [
    ("2001-06-01", "A", "B", 1, 0, False),   # same host twice
    ("2002-01-02", "B", "A", 1, 0, False),   # 366 days later
    ("2001-06-01", "B", "A", 1, 0, True),    # neutral venue
])
def test_matches_that_are_not_return_fixtures(second):
    assert fixtures_from([("2001-01-01", "A", "B", 1, 0, False), second]).empty


def test_ratings_use_only_earlier_matches():
    rows = [("2001-01-01", "A", "B", 2, 0, False), ("2001-02-01", "B", "A", 1, 1, False)]
    changed = rows[:1] + [("2001-02-01", "B", "A", 9, 0, False)]
    first, second = (fb.add_ratings(fb.build_database(make_raw(r))) for r in (rows, changed))
    cols = ["home_rating", "away_rating"]
    pd.testing.assert_frame_equal(first[cols], second[cols])
    assert first.loc[0, cols].tolist() == [1500, 1500]
    assert first.loc[1, "away_rating"] > 1500 > first.loc[1, "home_rating"]


def test_same_day_matches_do_not_affect_each_other():
    m = fb.add_ratings(fb.build_database(make_raw([
        ("2001-01-01", "A", "B", 5, 0, False), ("2001-01-01", "A", "C", 5, 0, False)])))
    assert (m["home_rating"] == 1500).all()


def test_neutral_swap_keeps_rating_and_result_consistent():
    m = pd.DataFrame({"neutral": [1] * 50 + [0] * 50, "rating_diff": 2.0, "goal_diff": 3})
    out = fb.shuffle_neutral_sides(m)
    assert (np.sign(out["rating_diff"]) == np.sign(out["goal_diff"])).all()
    assert (out["goal_diff"][50:] == 3).all()
    assert (out["goal_diff"][:50] == -3).any()


def test_training_years_come_before_test_years():
    train, test = fb.split(pd.DataFrame({"year": range(1980, 2027)}))
    assert train["year"].max() < test["year"].min()


def test_log_loss_of_even_guess():
    assert fb.match_losses(np.full((3, 3), 1 / 3), pd.Series([0, 1, 2])) == pytest.approx(np.log(3))
