"""Group Namma Metro (Bengaluru) stations by the daily rhythm of their passengers.

Run `python metro.py` to download the data and rebuild every table and chart.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

HERE = Path(__file__).parent
DATA, IMAGES, OUTPUTS = HERE / "data", HERE / "images", HERE / "outputs"

BASE_URL = "https://raw.githubusercontent.com/Vonter/bmrcl-ridership-hourly/main/data/"
FILES = {  # file name -> SHA-256 of the version used for the published results
    "station-hourly.parquet": "35d78c7be83cc0d6d07a156f82bbbbb9c61c694bbede29573a4c0aa51aead555",
    "station-hourly-exits.parquet": "959dc9b98a525429b91f8e66edc05835a606f4e1bba3aa7df2f603a0709d7faa",
}

HOURS = list(range(5, 24))  # hours used for the daily shape
MORNING = [7, 8, 9, 10]  # 7:00 to 10:59
EVENING = [17, 18, 19, 20]  # 17:00 to 20:59
HOLIDAYS = {"2025-09-05"}  # Eid-e-Milad, the one weekday public holiday in the period
SPLIT = "2025-09-15"  # last training day; everything later is held out
N_GROUPS = 3
GROUPS = ["Home-end", "Mixed", "Work-end"]


# ---------------------------------------------------------------- data

def download() -> None:
    """Download the two source files once, and warn if they have changed."""
    DATA.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        path = DATA / name
        if not path.exists():
            urllib.request.urlretrieve(BASE_URL + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            warnings.warn(f"{name} differs from the version used in the README; numbers may change.")


def load() -> pd.DataFrame:
    """One row per date, hour and station, with passenger entries and exits."""
    download()
    keys = ["Date", "Hour", "Station"]
    entries, exits = (pd.read_parquet(DATA / name) for name in FILES)
    df = entries.rename(columns={"Ridership": "entries"}).merge(
        exits.rename(columns={"Ridership": "exits"}), on=keys, how="outer", validate="1:1"
    )
    # Rows missing from the entries file are Yellow Line stations before opening.
    df[["entries", "exits"]] = df[["entries", "exits"]].fillna(0).astype(int)
    df.columns = df.columns.str.lower()
    df["date"] = pd.to_datetime(df["date"])
    return df


def working_days(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Rows for Monday to Friday between two dates, without public holidays."""
    d = df["date"]
    keep = d.between(start, end) & (d.dt.dayofweek < 5) & ~d.isin(pd.to_datetime(sorted(HOLIDAYS)))
    return df[keep]


# ---------------------------------------------------------------- features and grouping

def daily_shape(df: pd.DataFrame) -> pd.DataFrame:
    """Share of a station's daily entries, and of its exits, in each hour.

    Shares remove station size, so a small and a large station can be compared.
    """
    parts = {}
    for flow in ["entries", "exits"]:
        table = df[df["hour"].isin(HOURS)].pivot_table(
            index="station", columns="hour", values=flow, aggfunc="sum", fill_value=0
        )
        parts[flow] = table.div(table.sum(axis=1), axis=0)
    return pd.concat(parts, axis=1)


def fit_groups(shape: pd.DataFrame, k: int = N_GROUPS) -> KMeans:
    return KMeans(n_clusters=k, n_init=50, random_state=0).fit(shape.to_numpy())


def compare_k(train: pd.DataFrame, ks=range(2, 8), repeats: int = 20) -> pd.DataFrame:
    """Separation and stability for several numbers of groups (training days only).

    Stability: re-draw the training days with replacement, regroup, and measure
    agreement with the original groups (adjusted Rand index, 1 = identical).
    """
    shape = daily_shape(train)
    days = train["date"].unique()
    by_day = {d: g for d, g in train.groupby("date")}
    resampled = []
    for seed in range(repeats):
        draw = np.random.default_rng(seed).choice(days, len(days))
        resampled.append(daily_shape(pd.concat([by_day[pd.Timestamp(d)] for d in draw])))
    rows = []
    for k in ks:
        labels = fit_groups(shape, k).labels_
        agreement = [adjusted_rand_score(labels, fit_groups(s, k).labels_) for s in resampled]
        rows.append({"k": k, "silhouette": silhouette_score(shape, labels),
                     "stability": np.mean(agreement), "smallest_group": np.bincount(labels).min()})
    return pd.DataFrame(rows).set_index("k")


def peak_shares(shape: pd.DataFrame) -> pd.DataFrame:
    """Share of daily entries and exits that fall in the morning and evening peaks."""
    return pd.DataFrame({
        "morning_entry_share": shape["entries"][MORNING].sum(axis=1),
        "morning_exit_share": shape["exits"][MORNING].sum(axis=1),
        "evening_entry_share": shape["entries"][EVENING].sum(axis=1),
        "evening_exit_share": shape["exits"][EVENING].sum(axis=1),
    })


def name_groups(model: KMeans, shape: pd.DataFrame) -> dict[int, str]:
    """Name groups by their morning flow: mostly entries = home-end, mostly exits = work-end."""
    centres = pd.DataFrame(model.cluster_centers_, columns=shape.columns)
    peaks = peak_shares(centres)
    order = (peaks["morning_exit_share"] - peaks["morning_entry_share"]).sort_values().index
    return dict(zip(order, GROUPS))


def assign(model: KMeans, names: dict[int, str], shape: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(shape.to_numpy()), index=shape.index).map(names)


# ---------------------------------------------------------------- held-out check

def shape_errors(train: pd.DataFrame, test: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """How well does each shape predict hourly entries on the held-out days?

    Every method uses the station's own average daily entries from training and
    differs only in how that total is spread over the day. The network and group
    shapes leave out the station being predicted.
    Error = sum of absolute errors / sum of actual entries (WAPE).
    """
    shape = daily_shape(train)["entries"]
    in_hours = train[train["hour"].isin(HOURS)]
    level = in_hours.groupby("station")["entries"].sum() / train["date"].nunique()
    flat = pd.DataFrame(1 / len(HOURS), index=shape.index, columns=shape.columns)
    network = (shape.sum() - shape) / (len(shape) - 1)
    own_group = shape.groupby(groups)
    size = groups.map(groups.value_counts())
    group = (own_group.transform("sum") - shape).div(size - 1, axis=0)

    actual = test[test["hour"].isin(HOURS)].set_index(["date", "station", "hour"])["entries"]
    station = actual.index.get_level_values("station")
    hour = actual.index.get_level_values("hour")
    member = groups.reindex(station).to_numpy()
    rows = {}
    for name, table in {"Flat across the day": flat, "Network average shape": network,
                        "Group shape": group, "Station's own shape": shape}.items():
        forecast = table.mul(level, axis=0).stack().reindex(pd.MultiIndex.from_arrays([station, hour]))
        error = np.abs(actual.to_numpy() - forecast.to_numpy())
        rows[name] = {"All stations": error.sum() / actual.sum()} | {
            g: error[member == g].sum() / actual.to_numpy()[member == g].sum() for g in GROUPS
        }
    return pd.DataFrame(rows).T


def weekend_ratio(df: pd.DataFrame) -> pd.Series:
    """Average Sunday traffic divided by average working-day traffic, September only."""
    september = df[df["date"].between("2025-09-01", "2025-09-30")]
    total = september.assign(total=september["entries"] + september["exits"])
    sundays = total[total["date"].dt.dayofweek == 6]
    weekdays = working_days(total, "2025-09-01", "2025-09-30")

    def average(d):
        return d.groupby("station")["total"].sum() / d["date"].nunique()

    return average(sundays) / average(weekdays)


# ---------------------------------------------------------------- charts

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLOURS = {"Home-end": "#257de0", "Mixed": "#00b894", "Work-end": "#f47230"}
FLOW_COLOURS = {"entries": "#257de0", "exits": "#f47230"}
SHORT = {
    "Nadaprabhu Kempegowda Station, Majestic": "Majestic",
    "Dr. B. R. Ambedkar Station, Vidhana Soudha": "Vidhana Soudha",
    "Mahatma Gandhi Road": "MG Road",
    "Infosys Foundation Konappana Agrahara": "Konappana Agrahara",
    "Sir M. Visvesvaraya Stn., Central College": "Central College",
    "Pattandur Agrahara": "Pattandur Agrahara (ITPL)",
}


def _style(ax, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, title, subtitle):
    fig.text(0.02, 0.975, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.905, subtitle, fontsize=10.5, color=MUTED, va="top")


def _save(fig, name):
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / name, dpi=160, facecolor="white")
    return fig


def plot_group_shapes(shape, groups):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.13, wspace=0.08)
    for ax, group in zip(axes, GROUPS):
        members = shape[groups == group]
        for flow, colour in FLOW_COLOURS.items():
            ax.plot(HOURS, members[flow].mean() * 100, color=colour, linewidth=2, label=flow.capitalize())
        _style(ax)
        ax.set_title(f"{group} ({len(members)} stations)", fontsize=11, color=INK, loc="left")
        ax.set_xticks([6, 9, 12, 15, 18, 21], ["6am", "9am", "12pm", "3pm", "6pm", "9pm"])
    axes[0].set_ylim(0, 1.08 * 100 * shape.groupby(groups).mean().to_numpy().max())
    axes[0].yaxis.set_major_formatter("{x:.0f}%")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.012, 0.865),
               ncols=2, frameon=False, fontsize=10, labelcolor=MUTED)
    _title(fig, "Three kinds of station, three daily rhythms",
           "Average share of a station's daily entries and exits in each hour, working days 1-15 September 2025")
    return _save(fig, "group_shapes.png")


def plot_station_map(peaks, groups, labels):
    fig, ax = plt.subplots(figsize=(9, 6.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.81, bottom=0.1)
    for group in GROUPS:
        p = peaks[groups == group] * 100
        ax.scatter(p["morning_entry_share"], p["morning_exit_share"], s=62, color=COLOURS[group],
                   edgecolor="white", linewidth=1.2, label=group, zorder=3)
    for station, (dx, dy, ha) in labels.items():
        x, y = peaks.loc[station, ["morning_entry_share", "morning_exit_share"]] * 100
        ax.annotate(SHORT.get(station, station), (x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, color=INK, ha=ha, va="center")
    _style(ax, "both")
    ax.set_xlim(0)
    ax.set_ylim(0)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.set_xlabel("Share of daily entries between 7 and 11am", color=MUTED)
    ax.set_ylabel("Share of daily exits between 7 and 11am", color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.875), ncols=3,
               frameon=False, fontsize=10, labelcolor=MUTED, handletextpad=0.2)
    _title(fig, "The groups shade into each other rather than forming separate islands",
           "Each dot is one of 83 stations, working days 1-15 September 2025")
    return _save(fig, "station_map.png")


def plot_weekend(ratio, groups):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.78, bottom=0.15)
    rng = np.random.default_rng(1)
    for i, group in enumerate(GROUPS[::-1]):
        values = ratio[groups == group] * 100
        ax.scatter(values, i + rng.uniform(-0.17, 0.17, len(values)), s=48, color=COLOURS[group],
                   edgecolor="white", linewidth=1, zorder=3)
        median = values.median()
        ax.plot([median, median], [i - 0.3, i + 0.3], color=INK, linewidth=2, zorder=4)
        ax.text(median, i + 0.35, f"median {median:.0f}%", ha="center", va="bottom", fontsize=9.5, color=INK)
        if group == "Mixed":
            ax.text(values.max(), i + 0.12, SHORT.get(values.idxmax(), values.idxmax()), ha="center",
                    va="bottom", fontsize=9.5, color=INK)
    _style(ax, "x")
    ax.set_yticks(range(3), GROUPS[::-1])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=11)
    ax.set_ylim(-0.5, 2.75)
    ax.set_xlim(0)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.set_xlabel("Sunday passengers as a share of a working day", color=MUTED)
    _title(fig, "Work-end stations empty out most on Sundays",
           "Entries plus exits, September 2025. Sundays were not used to form the groups. One dot = one station")
    return _save(fig, "sunday_traffic.png")


def plot_errors(errors):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    fig.subplots_adjust(left=0.22, right=0.95, top=0.76, bottom=0.08)
    values = errors["All stations"][::-1] * 100
    ax.barh(values.index, values, height=0.5,
            color=["#257de0" if n == "Group shape" else "#b9bec5" for n in values.index])
    for i, v in enumerate(values):
        ax.text(v + 0.7, i, f"{v:.1f}%", va="center", fontsize=10.5, color=INK)
    _style(ax, "x")
    ax.grid(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10.5)
    _title(fig, "A station's group is a better guide than the network average",
           "Error in predicted hourly entries on unseen working days, 16-30 September 2025 (lower is better)")
    return _save(fig, "heldout_error.png")


CHART_LABELS = {  # station -> label offset in points and alignment
    "Trinity": (8, 0, "left"),
    "Sri Sathya Sai Hospital": (8, 0, "left"),
    "Lalbagh": (8, 0, "left"),
    "Chickpete": (8, 0, "left"),
    "Nadaprabhu Kempegowda Station, Majestic": (0, -12, "center"),
    "Peenya Industry": (8, 0, "left"),
    "Chikkabidarakallu": (4, -11, "right"),
}


# ---------------------------------------------------------------- pipeline

def analyse() -> dict:
    """Run the whole analysis and return every table used in the notebook and README."""
    df = load()
    train = working_days(df, "2025-09-01", SPLIT)
    test = working_days(df, "2025-09-16", "2025-09-30")
    august = working_days(df, "2025-08-11", "2025-08-14")

    shape = daily_shape(train)
    model = fit_groups(shape)
    names = name_groups(model, shape)
    groups = assign(model, names, shape)
    peaks = peak_shares(shape)

    test_shape = daily_shape(test)
    refit = fit_groups(test_shape).labels_
    ratio = weekend_ratio(df)
    errors = shape_errors(train, test, groups)

    # Morning flows on training days: how one-sided is each station in passengers per day?
    morning = train[train["hour"].isin(MORNING)].groupby("station")[["entries", "exits"]].sum()
    morning = morning / train["date"].nunique()
    daily = train.groupby("station")[["entries", "exits"]].sum() / train["date"].nunique()

    stations = peaks.assign(
        group=groups, group_16_30_sep=assign(model, names, test_shape),
        daily_entries=daily["entries"], daily_exits=daily["exits"],
        morning_entries=morning["entries"], morning_exits=morning["exits"],
        sunday_ratio=ratio,
    )
    summary = stations.groupby("group").agg(
        stations=("group", "size"), daily_entries=("daily_entries", "sum"),
        morning_entry_share=("morning_entry_share", "mean"), morning_exit_share=("morning_exit_share", "mean"),
        evening_entry_share=("evening_entry_share", "mean"), evening_exit_share=("evening_exit_share", "mean"),
        sunday_ratio_median=("sunday_ratio", "median"),
    ).reindex(GROUPS)
    summary.insert(2, "share_of_entries", summary["daily_entries"] / summary["daily_entries"].sum())

    gap = errors["All stations"]
    span = gap["Network average shape"] - gap["Station's own shape"]
    outside = df[~df["hour"].isin(HOURS)]
    metrics = {
        "train_days": int(train["date"].nunique()), "test_days": int(test["date"].nunique()),
        "stations": len(shape),
        "same_group_heldout": float((stations["group"] == stations["group_16_30_sep"]).mean()),
        "changed_group_heldout": stations.index[stations["group"] != stations["group_16_30_sep"]].tolist(),
        "refit_agreement_ari": float(adjusted_rand_score(groups, refit)),
        "same_group_august": float((assign(model, names, daily_shape(august)) == groups).mean()),
        "share_of_gap_closed": float((gap["Network average shape"] - gap["Group shape"]) / span),
        "entries_outside_hours": float(outside["entries"].sum() / df["entries"].sum()),
        "exits_outside_hours": float(outside["exits"].sum() / df["exits"].sum()),
        "total_entries": int(df["entries"].sum()), "days_in_data": int(df["date"].nunique()),
    }
    return {"df": df, "train": train, "test": test, "shape": shape, "peaks": peaks, "groups": groups,
            "k_table": compare_k(train), "stations": stations, "summary": summary,
            "errors": errors, "ratio": ratio, "metrics": metrics}


def make_charts(r: dict) -> list:
    return [plot_group_shapes(r["shape"], r["groups"]),
            plot_station_map(r["peaks"], r["groups"], CHART_LABELS),
            plot_weekend(r["ratio"], r["groups"]), plot_errors(r["errors"])]


def main() -> None:
    r = analyse()
    OUTPUTS.mkdir(exist_ok=True)
    r["stations"].sort_values(["group", "daily_entries"], ascending=[True, False]).round(4).to_csv(OUTPUTS / "station_groups.csv")
    r["summary"].round(4).to_csv(OUTPUTS / "group_summary.csv")
    r["k_table"].round(4).to_csv(OUTPUTS / "number_of_groups.csv")
    r["errors"].round(4).to_csv(OUTPUTS / "heldout_error.csv")
    (OUTPUTS / "metrics.json").write_text(json.dumps(r["metrics"], indent=2) + "\n")
    for fig in make_charts(r):
        plt.close(fig)
    for key in ["summary", "k_table", "errors"]:
        print(f"\n{key}\n{r[key].round(3).to_string()}")
    print("\n" + json.dumps(r["metrics"], indent=2))


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
