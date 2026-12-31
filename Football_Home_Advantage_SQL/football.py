"""How much is playing at home worth in international football, and is it shrinking?

Run `python football.py` to download the data, run the SQL and rebuild every
table and chart. SQL (in sql/) does the data preparation and summaries. Python does
the team ratings, the confidence intervals, the forecasting model and the charts.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import urllib.request
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
DATA, SQL, IMAGES, OUTPUTS = (HERE / name for name in ("data", "sql", "images", "outputs"))

# The version is fixed so that the results can be reproduced exactly.
COMMIT = "ca84241bb3eed854a1956a2fab442fe4daad40dd"
URL = f"https://raw.githubusercontent.com/martj42/international_results/{COMMIT}/results.csv"
SHA256 = "c1773d3e75629ceaa8215f09173f00a9053c04ecfb6bd1beb0b76080b1528dfb"

FIRST_DECADE = 1960
TRAIN_YEARS = (1990, 2017)
TEST_START = 2018
OUTCOMES = ["Away win", "Draw", "Home win"]  # coded 0, 1, 2

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------- data and SQL

def download() -> Path:
    """Download the results file once and check that it is the expected version."""
    path = DATA / "results.csv"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the expected version. Delete it and run again.")
    return path


def read_sql_file(name: str) -> str:
    return (SQL / name).read_text(encoding="utf-8")


def build_database(raw: pd.DataFrame) -> sqlite3.Connection:
    """Load raw results into SQLite, then create `matches` and `return_fixtures`."""
    raw = raw.assign(neutral=raw["neutral"].astype(int), source_row=range(len(raw)))
    con = sqlite3.connect(":memory:")
    raw.to_sql("raw_results", con, index=False)
    con.executescript(read_sql_file("01_clean_matches.sql"))
    con.executescript(read_sql_file("03_return_fixtures.sql"))
    return con


def query(con: sqlite3.Connection, name: str) -> pd.DataFrame:
    return pd.read_sql(read_sql_file(name), con)


# ---------------------------------------------------------------- team ratings

def add_ratings(con: sqlite3.Connection, home_points: float = 100) -> pd.DataFrame:
    """Give both teams an Elo rating as it stood BEFORE each match.

    Ratings are updated one date at a time, so a match never affects its own rating
    or that of another match on the same day. The settings follow common Elo
    practice and were not tuned on this data.
    """
    matches = pd.read_sql("SELECT * FROM matches ORDER BY match_id", con)
    rating: dict[str, float] = {}
    rows = []
    for _, day in matches.groupby("date", sort=True):
        change: dict[str, float] = {}
        for m in day.itertuples():
            home, away = rating.get(m.home_team, 1500.0), rating.get(m.away_team, 1500.0)
            rows.append((m.match_id, home, away))
            edge = home - away + (0 if m.neutral else home_points)
            expected = 1 / (1 + 10 ** (-edge / 400))
            actual = (np.sign(m.goal_diff) + 1) / 2
            margin = abs(m.goal_diff)
            weight = 1 if margin < 2 else 1.5 if margin == 2 else (11 + margin) / 8
            k = 20 if m.match_type == "Friendly" else 40
            points = k * weight * (actual - expected)
            change[m.home_team] = change.get(m.home_team, 0) + points
            change[m.away_team] = change.get(m.away_team, 0) - points
        for team, points in change.items():
            rating[team] = rating.get(team, 1500.0) + points

    ratings = pd.DataFrame(rows, columns=["match_id", "home_rating", "away_rating"])
    ratings.to_sql("ratings", con, index=False, if_exists="replace")

    matches = matches.merge(ratings, on="match_id", validate="one_to_one")
    matches["rating_diff"] = (matches["home_rating"] - matches["away_rating"]) / 100
    matches["at_home"] = 1 - matches["neutral"]
    return shuffle_neutral_sides(matches)


def shuffle_neutral_sides(matches: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """At neutral venues neither side is at home, so choose the 'first' team at random."""
    out = matches.copy()
    swap = (np.random.default_rng(seed).random(len(out)) < 0.5) & (out["neutral"] == 1).to_numpy()
    out.loc[swap, ["rating_diff", "goal_diff"]] *= -1
    out["outcome"] = np.sign(out["goal_diff"]).astype(int) + 1
    return out


# ------------------------------------------------- measuring the home advantage

def bootstrap_means(fixtures: pd.DataFrame, draws: int = 4000, seed: int = 0) -> np.ndarray:
    """Resample whole pairs of opponents, because their fixtures are not independent."""
    groups = fixtures.groupby("opponents")["home_advantage_goals"].agg(["sum", "size"])
    picks = np.random.default_rng(seed).integers(len(groups), size=(draws, len(groups)))
    return groups["sum"].to_numpy()[picks].sum(1) / groups["size"].to_numpy()[picks].sum(1)


def fair_advantage(fixtures: pd.DataFrame) -> dict:
    low, high = np.percentile(bootstrap_means(fixtures), [2.5, 97.5])
    return {"return_fixtures": len(fixtures), "goals": fixtures["home_advantage_goals"].mean(),
            "low": low, "high": high}


def fair_advantage_by_decade(fixtures: pd.DataFrame) -> pd.DataFrame:
    recent = fixtures[fixtures["decade"] >= FIRST_DECADE]
    return pd.DataFrame({d: fair_advantage(g) for d, g in recent.groupby("decade")}).T.rename_axis("decade")


def rating_adjusted_by_decade(matches: pd.DataFrame) -> pd.DataFrame:
    """Second method: goal difference explained by rating gap plus a home effect."""
    rows = {}
    for decade, g in matches[matches["decade"] >= FIRST_DECADE].groupby("decade"):
        fit = sm.OLS(g["goal_diff"], g[["rating_diff", "at_home"]]).fit(cov_type="HC1")
        low, high = fit.conf_int().loc["at_home"]
        rows[decade] = {"matches": len(g), "goals": fit.params["at_home"], "low": low, "high": high}
    return pd.DataFrame(rows).T.rename_axis("decade")


def compare_periods(fixtures: pd.DataFrame, early: int = 2000, late: int = 2020) -> dict:
    a, b = (fixtures[fixtures["decade"] == d] for d in (early, late))
    change = bootstrap_means(b, seed=1) - bootstrap_means(a, seed=2)
    low, high = np.percentile(change, [2.5, 97.5])
    return {"early": a["home_advantage_goals"].mean(), "late": b["home_advantage_goals"].mean(),
            "change": b["home_advantage_goals"].mean() - a["home_advantage_goals"].mean(),
            "low": low, "high": high}


def robustness_checks(con: sqlite3.Connection, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Does the fall from the 2000s to the 2020s survive other ways of cutting the data?"""
    names = pd.read_sql("SELECT match_id, tournament FROM matches", con).set_index("match_id")["tournament"]
    first, second = fixtures["first_match_id"].map(names), fixtures["second_match_id"].map(names)
    wc = "FIFA World Cup qualification"
    strength_gap = (fixtures["first_home_goal_diff"] - fixtures["second_home_goal_diff"]).abs() / 2
    subsets = {
        "All return fixtures": fixtures,
        "World Cup qualifiers only": fixtures[(first == wc) & (second == wc)],
        "Evenly matched teams (gap of 1 goal or less)": fixtures[strength_gap <= 1],
        "Leaving out fixtures from 2020 and 2021":
            fixtures[~(fixtures["first_date"].str[:4].isin(["2020", "2021"])
                       | fixtures["second_date"].str[:4].isin(["2020", "2021"]))],
    }
    return pd.DataFrame({k: compare_periods(v) for k, v in subsets.items()}).T.rename_axis("check")


# ----------------------------------------------------------------- forecasting

FEATURES = {
    "Past averages only": [],
    "Venue only": ["at_home"],
    "Team ratings only": ["rating_diff"],
    "Team ratings and venue": ["rating_diff", "at_home"],
}


def split(matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on earlier years and test on later years."""
    return matches[matches["year"].between(*TRAIN_YEARS)], matches[matches["year"] >= TEST_START]


def forecast(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Win/draw/loss probabilities for the test matches from each model."""
    out = {}
    for name, cols in FEATURES.items():
        if cols:
            model = LogisticRegression(C=1e6, max_iter=1000).fit(train[cols], train["outcome"])
            out[name] = model.predict_proba(test[cols])
        else:
            share = train["outcome"].value_counts(normalize=True).sort_index().to_numpy()
            out[name] = np.tile(share, (len(test), 1))
    return out


def match_losses(probs: np.ndarray, outcome: pd.Series) -> np.ndarray:
    return -np.log(probs[np.arange(len(probs)), outcome.to_numpy()])


def score(probs: dict[str, np.ndarray], test: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        name: {"log_loss": match_losses(p, test["outcome"]).mean(),
               "accuracy_pct": 100 * (p.argmax(1) == test["outcome"]).mean()}
        for name, p in probs.items()
    }).T.rename_axis("model")


def venue_gain(probs: dict[str, np.ndarray], test: pd.DataFrame, draws: int = 4000) -> dict:
    """Drop in log loss from adding venue to ratings; resamples whole months."""
    gain = match_losses(probs["Team ratings only"], test["outcome"]) \
        - match_losses(probs["Team ratings and venue"], test["outcome"])
    months = pd.DataFrame({"m": test["date"].str[:7].to_numpy(), "g": gain}).groupby("m")["g"].agg(["sum", "size"])
    picks = np.random.default_rng(0).integers(len(months), size=(draws, len(months)))
    sims = months["sum"].to_numpy()[picks].sum(1) / months["size"].to_numpy()[picks].sum(1)
    low, high = np.percentile(sims, [2.5, 97.5])
    return {"gain": gain.mean(), "low": low, "high": high}


def calibration(probs: np.ndarray, test: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """For matches with a host: forecast chance of a home win against what happened."""
    hosted = (test["at_home"] == 1).to_numpy()
    df = pd.DataFrame({"forecast": probs[hosted, 2], "won": (test["outcome"].to_numpy()[hosted] == 2)})
    groups = df.groupby(pd.qcut(df["forecast"], bins, labels=range(1, bins + 1)), observed=True)
    out = groups.agg(matches=("won", "size"), forecast_pct=("forecast", "mean"), actual_pct=("won", "mean"))
    out[["forecast_pct", "actual_pct"]] *= 100
    return out.rename_axis("group")


# ---------------------------------------------------------------------- charts

def _axes(title: str, subtitle: str, size=(8, 4.6)):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=size, facecolor="white")
    fig.subplots_adjust(top=0.80, left=0.10, right=0.95, bottom=0.14)
    fig.text(0.02, 0.945, title, fontsize=14, fontweight="bold")
    fig.text(0.02, 0.885, subtitle, fontsize=10.5, color=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    return fig, ax


def _save(fig, name: str):
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / name, dpi=160)
    return fig


def _decade_labels(decades) -> list[str]:
    return [f"{int(d)}s" for d in decades]


def plot_simple_vs_fair(by_decade: pd.DataFrame, fair: pd.DataFrame):
    fig, ax = _axes("The simple average hides a falling home advantage",
                    "Average goals gained by playing at home, by decade")
    x = np.arange(len(by_decade))
    ax.fill_between(x, fair["low"], fair["high"], color=BLUE, alpha=0.12, linewidth=0)
    for values, color, label in [
        (by_decade["simple_goals"], ORANGE, "Simple average of all home matches"),
        (fair["goals"], BLUE, "Same two teams, home and away (band: 95% interval)"),
    ]:
        ax.plot(x, values, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=label)
        ax.annotate(f"{values.iloc[-1]:.2f}", (x[-1], values.iloc[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center", fontweight="bold")
    ax.set_xticks(x, _decade_labels(by_decade["decade"]))
    ax.set_xlim(-0.2, len(x) - 0.55)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Goals per match")
    ax.legend(frameon=False, loc="lower left", fontsize=10, labelcolor=MUTED)
    return _save(fig, "simple_vs_fair.png")


def plot_two_methods(fair: pd.DataFrame, adjusted: pd.DataFrame):
    fig, ax = _axes("Two separate methods show the same fall",
                    "Home advantage in goals per match, with 95% intervals")
    x = np.arange(len(fair))
    for shift, df, color, label in [(-0.1, fair, BLUE, "Same two teams, home and away"),
                                    (0.1, adjusted, ORANGE, "All matches, adjusted for team ratings")]:
        ax.vlines(x + shift, df["low"], df["high"], color=color, linewidth=2)
        ax.plot(x + shift, df["goals"], "o", color=color, markersize=9,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_xticks(x, _decade_labels(fair.index))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Goals per match")
    ax.legend(frameon=False, loc="lower left", fontsize=10, labelcolor=MUTED)
    return _save(fig, "two_methods.png")


def plot_host_strength(strength: pd.DataFrame):
    fig, ax = _axes("Hosts now tend to be the stronger team",
                    "Average rating lead of the home team over its visitor, before the match (Elo points)")
    x = np.arange(len(strength))
    values = strength["avg_host_rating_edge"]
    ax.bar(x, values, width=0.42, color=BLUE)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.spines["bottom"].set_visible(False)
    for xi, v in zip(x, values):
        ax.annotate(f"{v:+.0f}", (xi, v), xytext=(0, 5 if v >= 0 else -5), textcoords="offset points",
                    ha="center", va="bottom" if v >= 0 else "top")
    ax.set_xticks(x, _decade_labels(strength["decade"]))
    ax.set_ylim(min(values) - 10, max(values) + 10)
    ax.set_ylabel("Elo points")
    return _save(fig, "host_strength.png")


def plot_calibration(table: pd.DataFrame):
    fig, ax = _axes("Forecasts are close, but slightly too kind to hosts",
                    "Matches with a host, 2018 to 2026, in ten equal groups by forecast chance of a home win",
                    size=(8, 5.4))
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.annotate("Perfect forecast", (10, 10), xytext=(14, -6), textcoords="offset points", color=MUTED)
    ax.plot(table["forecast_pct"], table["actual_pct"], "o", color=BLUE, markersize=10,
            markeredgecolor="white", markeredgewidth=2)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Forecast home wins (%)")
    ax.set_ylabel("Actual home wins (%)")
    return _save(fig, "calibration.png")


# -------------------------------------------------------------------- run it all

def run() -> dict:
    """Run the full analysis and return every table and chart."""
    con = build_database(pd.read_csv(download()))
    matches = add_ratings(con)
    fixtures = pd.read_sql("SELECT * FROM return_fixtures", con)
    train, test = split(matches)
    probs = forecast(train, test)
    best = probs["Team ratings and venue"]
    hosted = (test["at_home"] == 1).to_numpy()

    r = {
        "venue_summary": query(con, "02_venue_summary.sql"),
        "by_decade": query(con, "04_advantage_by_decade.sql"),
        "host_strength": query(con, "05_host_strength.sql"),
        "fair_by_decade": fair_advantage_by_decade(fixtures),
        "adjusted_by_decade": rating_adjusted_by_decade(matches),
        "robustness": robustness_checks(con, fixtures),
        "model_scores": score(probs, test),
        "calibration": calibration(best, test),
    }
    r["metrics"] = {
        "matches": len(matches),
        "first_date": matches["date"].min(),
        "last_date": matches["date"].max(),
        "return_fixtures": len(fixtures),
        "return_fixtures_since_1960": int((fixtures["decade"] >= FIRST_DECADE).sum()),
        "train_matches": len(train),
        "test_matches": len(test),
        "test_hosted_matches": int(hosted.sum()),
        "fair_2022_onwards": fair_advantage(fixtures[fixtures["year"] >= 2022]),
        "venue_gain_log_loss": venue_gain(probs, test),
        "forecast_home_win_pct": 100 * best[hosted, 2].mean(),
        "actual_home_win_pct": 100 * (test["outcome"].to_numpy()[hosted] == 2).mean(),
        "draws_predicted_as_most_likely": int((best.argmax(1) == 1).sum()),
        "actual_draw_pct_test": 100 * (test["outcome"] == 1).mean(),
    }
    # The rating system assumes a 100-point home edge. Does that choice matter?
    for points in (0, 50):
        alt = rating_adjusted_by_decade(add_ratings(con, home_points=points))
        r["metrics"][f"adjusted_goals_if_elo_home_edge_{points}"] = {
            str(d): alt.loc[d, "goals"] for d in (2000, 2020)}
    r["figures"] = [
        plot_simple_vs_fair(r["by_decade"], r["fair_by_decade"]),
        plot_two_methods(r["fair_by_decade"], r["adjusted_by_decade"]),
        plot_host_strength(r["host_strength"]),
        plot_calibration(r["calibration"]),
    ]
    con.close()
    return r


def save(r: dict) -> None:
    OUTPUTS.mkdir(exist_ok=True)
    for name, table in r.items():
        if isinstance(table, pd.DataFrame):
            table.round(4).to_csv(OUTPUTS / f"{name}.csv", index=not isinstance(table.index, pd.RangeIndex))
    text = json.dumps(r["metrics"], indent=2, default=float)
    (OUTPUTS / "metrics.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    matplotlib.use("Agg")
    results = run()
    save(results)
    for key, value in results.items():
        if key != "figures":
            print(f"\n{key}\n{json.dumps(value, indent=2, default=float) if isinstance(value, dict) else value.round(3).to_string()}")
