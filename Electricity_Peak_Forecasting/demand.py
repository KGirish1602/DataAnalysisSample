"""Forecast tomorrow's peak electricity demand in Victoria, Australia.

Each forecast is made at midnight, at the start of the day being forecast.
It may use demand and weather up to the end of the day before, plus the calendar.
One set of models also gets the day's actual temperature, standing in for a
perfect weather forecast.

2012 and 2013 are used to build and choose the models. 2014 is used once, at the end.

Run `python demand.py` to download the data and rebuild every table and chart.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rdata
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA, IMAGES, OUTPUTS = HERE / "data", HERE / "images", HERE / "outputs"

# One fixed version of the file, so results can be reproduced exactly.
COMMIT = "b0aac10158b87a317dbf31288a74651d5190a9d4"
URL = f"https://raw.githubusercontent.com/tidyverts/tsibbledata/{COMMIT}/data/vic_elec.rda"
SHA256 = "82e38b6532879f880fd19d911ccf37fcb896018100606e412f26f98a9a16f7f8"
SEED = 7
HOT = 35  # degrees C; a "hot day" throughout this project

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9b9b9"

CALENDAR = ["tue", "wed", "thu", "fri", "sat", "sun", "holiday", "summer_break",
            "sin1", "cos1", "sin2", "cos2"]
HISTORY = ["peak_lag1", "peak_lag7", "peak_mean7", "working_lag1", "working_lag7",
           "tmax_lag1", "tmean_lag1", "heat_lag1", "cold_lag1"]
WEATHER = ["tmax", "tmin", "tmean", "warm", "heat", "extreme", "cold", "heat_working"]
SETS = {"no_weather": CALENDAR + HISTORY, "weather": CALENDAR + HISTORY + WEATHER}


# ---------------------------------------------------------------- data

def load() -> pd.DataFrame:
    """Half-hourly demand and temperature, indexed by local time."""
    path = DATA / "vic_elec.rda"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the expected file. Delete it and run again.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # rdata does not know the R 'tsibble' class
        raw = pd.DataFrame(rdata.read_rda(path)["vic_elec"])
    time = pd.to_datetime(raw["Time"], unit="s", utc=True).dt.tz_convert("Australia/Melbourne")
    return pd.DataFrame({
        "demand": raw["Demand"].to_numpy(float),
        "temp": raw["Temperature"].to_numpy(float),
        "holiday": raw["Holiday"].to_numpy(bool),
    }, index=pd.DatetimeIndex(time, name="time"))


def to_daily(half_hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per local calendar day."""
    day = half_hourly.index.tz_localize(None).normalize().rename("date")
    return half_hourly.groupby(day).agg(
        peak=("demand", "max"), tmax=("temp", "max"), tmin=("temp", "min"),
        tmean=("temp", "mean"), holiday=("holiday", "max"))


def add_weather(d: pd.DataFrame) -> pd.DataFrame:
    """Degrees above or below set points, so a straight-line model can bend."""
    d = d.copy()
    d["warm"] = (d["tmax"] - 22).clip(lower=0)
    d["heat"] = (d["tmax"] - 28).clip(lower=0)
    d["extreme"] = (d["tmax"] - HOT).clip(lower=0)
    d["cold"] = (18 - d["tmean"]).clip(lower=0)
    d["heat_working"] = d["heat"] * d["working"]
    return d


def make_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Features for each day. Everything named *_lag or *_mean uses earlier days only."""
    d = daily.copy()
    dow = d.index.dayofweek
    d["holiday"] = d["holiday"].astype(float)
    for i, name in enumerate(["tue", "wed", "thu", "fri", "sat", "sun"], start=1):
        d[name] = (dow == i).astype(float)
    d["working"] = ((dow < 5) & (d["holiday"] == 0)).astype(float)
    md = d.index.month * 100 + d.index.day
    d["summer_break"] = ((md >= 1224) | (md <= 110)).astype(float)  # 24 Dec to 10 Jan
    angle = 2 * np.pi * d.index.dayofyear / 365.25
    for k in (1, 2):
        d[f"sin{k}"], d[f"cos{k}"] = np.sin(k * angle), np.cos(k * angle)
    d = add_weather(d)
    for lag in (1, 7):
        d[f"peak_lag{lag}"] = d["peak"].shift(lag)
        d[f"working_lag{lag}"] = d["working"].shift(lag)
    d["peak_mean7"] = d["peak"].shift(1).rolling(7).mean()
    for name in ("tmax", "tmean", "heat", "cold"):
        d[f"{name}_lag1"] = d[name].shift(1)
    return d.dropna()


# ---------------------------------------------------------------- models

def linear(alpha: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def boosted(depth: int, trees: int):
    return GradientBoostingRegressor(max_depth=depth, n_estimators=trees, learning_rate=0.05,
                                     subsample=0.7, min_samples_leaf=5, random_state=SEED)


CANDIDATES = {
    "linear": {f"alpha={a}": (linear, (a,)) for a in (0.1, 1, 10, 30)},
    "boosted": {f"depth={k}, trees={n}": (boosted, (k, n)) for k in (2, 3) for n in (150, 400)},
}


def rolling_forecast(d: pd.DataFrame, columns: list[str], build, year: int,
                     weather: pd.DataFrame | None = None) -> pd.Series:
    """Forecast each day of `year`, refitting every month on all earlier days.

    `weather` can replace the forecast days' features, for example with an imperfect
    weather forecast. Training always uses what really happened.
    """
    source = d if weather is None else weather
    out = []
    for start in pd.date_range(f"{year}-01-01", periods=12, freq="MS"):
        train = d[d.index < start]
        test = source[(source.index >= start) & (source.index < start + pd.offsets.MonthBegin(1))]
        model = build().fit(train[columns], train["peak"])
        out.append(pd.Series(model.predict(test[columns]), index=test.index))
    return pd.concat(out)


def baselines(d: pd.DataFrame) -> dict[str, pd.Series]:
    return {"Same as yesterday": d["peak_lag1"], "Same day last week": d["peak_lag7"]}


def choose(d: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Pick the settings for each model type using 2013 only."""
    actual, rows, best = d.loc["2013", "peak"], [], {}
    for set_name, columns in SETS.items():
        for kind, options in CANDIDATES.items():
            for label, (maker, args) in options.items():
                f = rolling_forecast(d, columns, lambda: maker(*args), 2013)
                rows.append({"features": set_name, "model": kind, "settings": label,
                             "mae_2013": (f - actual).abs().mean()})
            part = [r for r in rows if r["features"] == set_name and r["model"] == kind]
            win = min(part, key=lambda r: r["mae_2013"])
            best[set_name, kind] = (win["settings"], *options[win["settings"]])
    return best, pd.DataFrame(rows)


# ---------------------------------------------------------------- scoring

def score(actual: pd.Series, forecast: pd.Series, tmax: pd.Series) -> dict:
    error = forecast.reindex(actual.index) - actual
    hot = tmax.reindex(actual.index) >= HOT
    top = set(actual.nlargest(10).index)
    return {"mae": error.abs().mean(), "mape": (error.abs() / actual).mean() * 100,
            "rmse": float(np.sqrt((error**2).mean())), "worst_miss": error.abs().max(),
            "mae_hot": error[hot].abs().mean(), "bias_hot": error[hot].mean(),
            "top10_found": len(top & set(forecast.reindex(actual.index).nlargest(10).index))}


def gain_interval(actual, a, b, block=7, draws=5000) -> tuple[float, float]:
    """95% interval for how much lower b's average error is than a's (weekly blocks)."""
    gain = ((a - actual).abs() - (b - actual).abs()).to_numpy()
    rng = np.random.default_rng(SEED)
    n = len(gain)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    return tuple(np.percentile(gain[index].mean(axis=1), [2.5, 97.5]))


def weather_error(d, build, sizes=(0, 1, 2, 3), repeats=20) -> pd.DataFrame:
    """Simulate imperfect temperature forecasts: shift each day by a random error."""
    rng = np.random.default_rng(SEED)
    actual, rows = d.loc["2014", "peak"], []
    for sd in sizes:
        for r in range(repeats if sd else 1):
            shifted = d.copy()
            noise = rng.normal(0, sd, len(d)) if sd else 0.0
            for c in ("tmax", "tmin", "tmean"):
                shifted[c] = d[c] + noise
            f = rolling_forecast(d, SETS["weather"], build, 2014, add_weather(shifted))
            s = score(actual, f, d["tmax"])
            rows.append({"error_sd": sd, "repeat": r, "mae": s["mae"], "mae_hot": s["mae_hot"],
                         "top10_found": s["top10_found"]})
    return pd.DataFrame(rows).groupby("error_sd")[["mae", "mae_hot", "top10_found"]].mean()


def describe(half_hourly: pd.DataFrame, daily: pd.DataFrame) -> dict:
    h = half_hourly["demand"]
    top1 = h.quantile(0.99)
    hot = daily["tmax"] >= HOT
    peak_days = daily["peak"].nlargest(20).index
    time_of_peak = half_hourly.groupby(half_hourly.index.date)["demand"].idxmax().dt.hour
    return {"half_hours": len(h), "days": len(daily), "mean_demand": h.mean(), "max_demand": h.max(),
            "max_time": str(h.idxmax()), "level_99": top1, "share_above_99": 1 - top1 / h.max(),
            "hot_days": int(hot.sum()), "hot_days_2014": int(hot.loc["2014"].sum()),
            "peak_mild": daily.loc[daily["tmax"].between(20, 25), "peak"].mean(),
            "peak_hot": daily.loc[hot, "peak"].mean(),
            "top20_hot": int((daily.loc[peak_days, "tmax"] >= 30).sum()),
            "top20_min_tmax": daily.loc[peak_days, "tmax"].min(),
            "median_peak_hour": float(time_of_peak.median()),
            "max_peak_before_2014": daily.loc[:"2013", "peak"].max()}


# ---------------------------------------------------------------- charts

def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 11, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "figure.facecolor": "white", "savefig.dpi": 160})


def finish(fig, title, subtitle, name):
    fig.suptitle(title, x=0.02, y=0.985, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.02, 0.915, subtitle, ha="left", va="top", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9), pad=0.6)
    fig.savefig(IMAGES / name)
    plt.close(fig)


def thousands(axis):
    axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def plot_temperature(d):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    p = d.sample(frac=1, random_state=SEED)  # mixed order, so neither group hides the other
    ax.scatter(p["tmax"], p["peak"], s=34, c=np.where(p["working"] == 1, BLUE, ORANGE),
               edgecolor="white", lw=0.7)
    for colour, label in ((BLUE, "Working day"), (ORANGE, "Weekend or holiday")):
        ax.scatter([], [], s=34, color=colour, label=label)
    ax.set_xlabel("Highest temperature of the day, Melbourne (°C)")
    ax.set_ylabel("Peak demand (MW)")
    thousands(ax.yaxis)
    ax.legend(loc="upper left")
    finish(fig, "Heat drives the biggest peaks",
           "Each dot is one day, 2012 to 2014. Demand rises gently in the cold and steeply in the heat.",
           "temperature.png")


def plot_models(table):
    t = table.sort_values("mae", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    colours = [BLUE if "weather" in s and "no weather" not in s else PALE for s in t["forecast"]]
    ax.barh(t["forecast"], t["mae"], height=0.5, color=colours)
    for y, v in enumerate(t["mae"]):
        ax.text(v + 5, y, f"{v:,.0f}", va="center")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(0, t["mae"].max() * 1.1)
    ax.set_xlabel("Average error in 2014 (MW), lower is better")
    finish(fig, "Knowing tomorrow's temperature matters more than the model",
           "Blue bars use the day's actual temperature, as if the weather forecast were perfect.",
           "model_errors.png")


def plot_heatwave(actual, without, with_weather, earlier_max):
    w = slice("2014-01-08", "2014-02-05")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.axhline(earlier_max, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.text(pd.Timestamp("2014-01-22 12:00"), earlier_max + 60, f"Highest before 2014: {earlier_max:,.0f}",
            ha="center", va="bottom", color=MUTED, fontsize=10)
    for s, colour, label in ((without, ORANGE, "Forecast without weather"),
                             (with_weather, BLUE, "Forecast with actual temperature"),
                             (actual, INK, "Actual peak")):
        ax.plot(s[w].index, s[w], color=colour, lw=2, label=label, solid_capstyle="round")
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=7))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.set_ylabel("Peak demand (MW)")
    ax.set_ylim(3500, 10400)
    thousands(ax.yaxis)
    ax.legend(loc="upper center", ncol=3, fontsize=9.5, columnspacing=1.4)
    finish(fig, "The January 2014 heatwave set records the models had never seen",
           "Daily peaks, 8 January to 5 February 2014. Both forecasts are the linear model.",
           "heatwave.png")


def plot_weather_error(table, no_weather):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 5.2), sharey=True)
    for ax, col, title in zip(axes, ("mae", "mae_hot"), ("All days", f"Days of {HOT}°C or more")):
        ax.axhline(no_weather[col], color=MUTED, lw=1.5, ls=(0, (4, 2.7)))
        ax.text(3.15, no_weather[col] + 15, f"No weather: {no_weather[col]:,.0f}", ha="right",
                va="bottom", color=MUTED, fontsize=10)
        ax.plot(table.index, table[col], color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.5)
        for x, shift in ((table.index[0], 7), (table.index[-1], -19)):
            ax.annotate(f"{table.loc[x, col]:,.0f}", (x, table.loc[x, col]), (0, shift),
                        textcoords="offset points", ha="center")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks(table.index)
        ax.set_xlim(-0.25, 3.25)
        ax.set_xlabel("Typical temperature forecast error (°C)")
    axes[0].set_ylabel("Average error in 2014 (MW)")
    axes[0].set_ylim(0)
    thousands(axes[0].yaxis)
    finish(fig, "Weather forecasts pay off most on very hot days",
           "Linear model. The temperature errors are simulated; demand and weather are real.",
           "weather_error.png")


# ---------------------------------------------------------------- run

NAMES = {("no_weather", "linear"): "Linear, no weather", ("no_weather", "boosted"): "Boosted trees, no weather",
         ("weather", "linear"): "Linear + weather", ("weather", "boosted"): "Boosted trees + weather"}


def main() -> dict:
    for folder in (IMAGES, OUTPUTS):
        folder.mkdir(exist_ok=True)
    style()
    half_hourly = load()
    daily = to_daily(half_hourly)
    d = make_features(daily)
    best, tuning = choose(d)

    def builder(key):
        _, maker, args = best[key]
        return lambda: maker(*args)

    forecasts = {name: f.loc["2014"] for name, f in baselines(d).items()}
    for key, name in NAMES.items():
        forecasts[name] = rolling_forecast(d, SETS[key[0]], builder(key), 2014)
    actual = d.loc["2014", "peak"]
    table = pd.DataFrame([{"forecast": n, **score(actual, f, d["tmax"])} for n, f in forecasts.items()])

    # Ranges: take the spread of the 2013 rolling errors and check it on 2014.
    key = ("weather", "linear")
    past = (rolling_forecast(d, SETS["weather"], builder(key), 2013) - d.loc["2013", "peak"])
    width = float(past.abs().quantile(0.9))
    inside = (forecasts["Linear + weather"] - actual).abs() <= width
    hot = d.loc["2014", "tmax"] >= HOT

    noise = weather_error(d, builder(key))
    L, N = forecasts["Linear + weather"], forecasts["Linear, no weather"]
    metrics = {
        "data": describe(half_hourly, daily),
        "settings": {NAMES[k]: v[0] for k, v in best.items()},
        "range_width": width, "range_coverage": float(inside.mean()),
        "range_coverage_hot": float(inside[hot].mean()),
        "gain_weather": [float(x) for x in gain_interval(actual, N, L)],
        "gain_no_weather_vs_last_week": [float(x) for x in gain_interval(
            actual, forecasts["Same day last week"], N)],
        "gain_linear_vs_boosted": [float(x) for x in gain_interval(
            actual, forecasts["Boosted trees + weather"], L)],
        "gain_linear_vs_boosted_no_weather": [float(x) for x in gain_interval(
            actual, forecasts["Boosted trees, no weather"], N)],
        "record_days": [{"date": str(i.date()), "tmax": d.loc[i, "tmax"], "actual": actual[i],
                         **{n: float(f[i]) for n, f in forecasts.items()}}
                        for i in actual.nlargest(5).index],
    }
    tuning.round(1).to_csv(OUTPUTS / "tuning_2013.csv", index=False)
    table.round(2).to_csv(OUTPUTS / "scores_2014.csv", index=False)
    noise.round(2).to_csv(OUTPUTS / "weather_error_simulation.csv")
    pd.DataFrame({"actual": actual, "tmax": d.loc["2014", "tmax"], **forecasts}).round(1).to_csv(
        OUTPUTS / "forecasts_2014.csv")
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")

    plot_temperature(d)
    plot_models(table)
    plot_heatwave(actual, N, L, metrics["data"]["max_peak_before_2014"])
    plot_weather_error(noise, table.set_index("forecast").loc["Linear, no weather"])
    return metrics


if __name__ == "__main__":
    main()
    print(pd.read_csv(OUTPUTS / "scores_2014.csv").to_string(index=False))
