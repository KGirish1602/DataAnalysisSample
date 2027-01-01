"""Run with `python -m pytest` from the project folder."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trial  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return trial.load()


def table(drug_sick, drug_n, placebo_sick, placebo_n):
    """Build a tiny trial with known counts."""
    return pd.DataFrame({
        "drug": [1] * drug_n + [0] * placebo_n,
        "sick": [1] * drug_sick + [0] * (drug_n - drug_sick)
                + [1] * placebo_sick + [0] * (placebo_n - placebo_sick),
        "site": "A"})


def test_data_matches_published_paper(df):
    """Counts printed in the 2012 New England Journal of Medicine paper."""
    r = trial.effect(df)
    assert (r["drug_sick"], r["drug_n"]) == (27, 295)
    assert (r["placebo_sick"], r["placebo_n"]) == (52, 307)
    assert round(r["p_fisher"], 3) == 0.005
    assert df["id"].is_unique


def test_effect_direction_and_size():
    r = trial.effect(table(10, 100, 20, 100))
    assert r["diff"] == pytest.approx(-0.10)
    assert r["diff_low"] < r["diff"] < r["diff_high"]
    assert trial.relative_risk(r)[0] == pytest.approx(0.5)


def test_shuffle_test_finds_real_gaps_only():
    assert trial.shuffle_test(table(10, 100, 10, 100), rounds=500) == 1
    assert trial.shuffle_test(table(5, 100, 50, 100), rounds=500) < 0.01


def test_model_inputs_hold_no_outcome_information():
    assert not {"sick", "bleed", "id", "drug"} & set(trial.MODEL_FEATURES)
    assert len(trial.MODEL_FEATURES) == 23


def test_subgroups_cover_every_patient_once(df):
    sizes = trial.subgroups(df).groupby("split")["n"].sum()
    assert (sizes == len(df)).all()


def test_early_limits_are_strict_and_control_false_alarms():
    limits = trial.obf_boundary(rounds=100_000)
    assert limits[0] < limits[1] < limits[2] < 0.05
    strict = trial.peeking(0.15, 0.15, limits)["wins"]
    loose = trial.peeking(0.15, 0.15, [0.05] * 3)["wins"]
    assert strict < 0.06 < loose


def test_gain_interval_is_zero_for_identical_models():
    losses = pd.DataFrame({"a": np.arange(5.0), "b": np.arange(5.0)})
    assert trial.gain_interval(losses, "a", "b", rounds=50)["gain"] == 0
