"""Analysis of a real randomised trial, treated as an A/B test.

Question: does one dose of rectal indomethacin, given right after an ERCP
(a bile duct procedure), lower the chance of pancreatitis?

Run `python trial.py` to download the data and rebuild every table and chart.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rdata
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

HERE = Path(__file__).resolve().parent
DATA, IMAGES, OUTPUTS = HERE / "data", HERE / "images", HERE / "outputs"

# One fixed version of the file, so results can be reproduced exactly.
COMMIT = "cf7eea82dad7c30ea6d62efc7bad7d01158e2bf7"
URL = f"https://raw.githubusercontent.com/higgi13425/medicaldata/{COMMIT}/data/indo_rct.rda"
SHA256 = "3e35e92e9ad36c09996b788b9a83e99ad3c0013df96ab1cfa55e80b72a32f5fa"
SEED = 7

# Yes/no facts known before the drug was given (it was given just after the ERCP).
YES_NO = {
    "sod": "Sphincter of Oddi dysfunction",
    "pep": "Earlier post-ERCP pancreatitis",
    "recpanc": "Recurrent pancreatitis",
    "psphinc": "Pancreatic sphincterotomy",
    "precut": "Pre-cut needed",
    "difcan": "Difficult cannulation",
    "pneudil": "Balloon dilation",
    "amp": "Ampullectomy",
    "paninj": "Contrast injected in pancreas",
    "acinar": "Acinarisation",
    "brush": "Duct brushing",
    "asa": "Takes aspirin",
    "pdstent": "Pancreatic stent placed",
    "sodsom": "Pressure test (manometry)",
    "bsphinc": "Biliary sphincterotomy",
    "bstent": "Biliary stent",
    "chole": "Bile duct stones",
    "pbmal": "Cancer of duct or pancreas",
    "train": "Trainee took part",
}


# ---------------------------------------------------------------- data

def download() -> Path:
    """Download the trial file once and check that it is the expected version."""
    DATA.mkdir(exist_ok=True)
    path = DATA / "indo_rct.rda"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the expected file. Delete it and run again.")
    return path


def load() -> pd.DataFrame:
    """One row per patient, with 0/1 columns. `drug` is the arm, `sick` the outcome."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # notes about R table classes, harmless here
        raw = rdata.read_rda(download())["indo_rct"]
    df = pd.DataFrame({
        "id": raw["id"].astype(int),
        "site": raw["site"].astype(str).str.split("_").str[1],
        "age": raw["age"].astype(float),
        "risk": raw["risk"].astype(float),
        "female": (raw["gender"].astype(str) == "1_female").astype(int),
        "outpatient": (raw["status"].astype(str) == "1_outpatient").astype(int),
        "drug": (raw["rx"].astype(str) == "1_indomethacin").astype(int),
        "sick": (raw["outcome"].astype(str) == "1_yes").astype(int),
    })
    for col in YES_NO:
        text = raw[col].astype(str)
        df[col] = np.where(text == "1_yes", 1.0, np.where(text == "0_no", 0.0, np.nan))
    # Two sites have only 25 patients between them, so they are grouped.
    df["site_group"] = df["site"].where(df["site"].isin(["UM", "IU"]), "Other")
    return df.reset_index(drop=True)


# ------------------------------------------------- was the split fair?

def split_check(df: pd.DataFrame) -> float:
    """p-value that a fair 50/50 split gives group sizes at least this uneven."""
    return stats.binomtest(int(df["drug"].sum()), len(df), 0.5).pvalue


def balance(df: pd.DataFrame) -> pd.DataFrame:
    """Standardised difference between arms for everything known beforehand."""
    names = {"age": "Age", "female": "Female", "outpatient": "Outpatient",
             "risk": "Trial risk score", **YES_NO}
    rows = []
    for col, name in names.items():
        a, b = df.loc[df.drug == 1, col].dropna(), df.loc[df.drug == 0, col].dropna()
        spread = math.sqrt((a.var() + b.var()) / 2)
        rows.append({"feature": name, "drug_mean": a.mean(), "placebo_mean": b.mean(),
                     "std_difference": (a.mean() - b.mean()) / spread})
    return pd.DataFrame(rows).sort_values("std_difference", key=abs, ascending=False,
                                          ignore_index=True)


# ------------------------------------------------------- main effect

def effect(df: pd.DataFrame) -> dict:
    """Rates, risk difference (drug minus placebo) and exact test for one table."""
    x1, n1 = int(df.loc[df.drug == 1, "sick"].sum()), int((df.drug == 1).sum())
    x0, n0 = int(df.loc[df.drug == 0, "sick"].sum()), int((df.drug == 0).sum())
    low, high = confint_proportions_2indep(x1, n1, x0, n0, method="newcomb", compare="diff")
    return {"n": n1 + n0, "drug_n": n1, "placebo_n": n0, "drug_sick": x1, "placebo_sick": x0,
            "drug_rate": x1 / n1, "placebo_rate": x0 / n0, "diff": x1 / n1 - x0 / n0,
            "diff_low": low, "diff_high": high,
            "p_fisher": stats.fisher_exact([[x1, n1 - x1], [x0, n0 - x0]]).pvalue}


def relative_risk(result: dict) -> tuple[float, float, float]:
    """Relative risk with a 95% interval (log method)."""
    rr = result["drug_rate"] / result["placebo_rate"]
    se = math.sqrt(1 / result["drug_sick"] - 1 / result["drug_n"]
                   + 1 / result["placebo_sick"] - 1 / result["placebo_n"])
    return rr, rr * math.exp(-1.96 * se), rr * math.exp(1.96 * se)


def shuffle_test(df: pd.DataFrame, rounds: int = 20_000, seed: int = SEED) -> float:
    """Re-deal the real arm labels inside each site and see how often chance
    gives a gap at least as large as the real one."""
    rng = np.random.default_rng(seed)
    drug, sick = df["drug"].to_numpy(), df["sick"].to_numpy()
    groups = [np.flatnonzero(df["site"].to_numpy() == s) for s in df["site"].unique()]
    n1, n0, total = drug.sum(), (1 - drug).sum(), sick.sum()

    def gap(d):
        cases = (d * sick).sum()
        return cases / n1 - (total - cases) / n0

    real, hits = abs(gap(drug)), 0
    for _ in range(rounds):
        fake = drug.copy()
        for idx in groups:
            fake[idx] = rng.permutation(drug[idx])
        hits += abs(gap(fake)) >= real - 1e-12
    return (hits + 1) / (rounds + 1)


ADJUST = "sick ~ drug + age + female + risk + pdstent + bstent + chole + C(site_group)"


def adjusted_effect(df: pd.DataFrame) -> dict:
    """Risk difference after adjusting for patient mix.

    A linear model with robust errors gives the risk difference directly. A logistic
    model is unstable here because few patients had bile duct stones."""
    fit = smf.ols(ADJUST, df).fit(cov_type="HC3")
    low, high = fit.conf_int().loc["drug"]
    return {"diff": fit.params["drug"], "diff_low": low, "diff_high": high,
            "p": fit.pvalues["drug"]}


# ------------------------------------------------- cost of peeking

LOOKS = (400, 600, 948)


def obf_boundary(looks=LOOKS, alpha: float = 0.05, rounds: int = 400_000, seed: int = SEED):
    """Strict p-value limit at each look (O'Brien-Fleming shape), found numerically
    so that the chance of any false alarm over all looks is `alpha`."""
    share = np.array(looks) / looks[-1]
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(rounds, len(looks))) * np.sqrt(np.diff(share, prepend=0))
    z = steps.cumsum(axis=1) / np.sqrt(share)
    limit = np.quantile(np.abs(z * np.sqrt(share)).max(axis=1), 1 - alpha)
    return 2 * stats.norm.sf(limit / np.sqrt(share))


def peeking(rate_placebo: float, rate_drug: float, limits, rounds: int = 20_000,
            seed: int = SEED) -> dict:
    """SIMULATION: run many made-up trials with known true rates, looking three times.
    Returns how often a trial 'wins' and the average drop it then reports."""
    rng = np.random.default_rng(seed)
    per_arm = np.array(LOOKS) // 2
    batch = np.diff(per_arm, prepend=0)
    c1 = rng.binomial(batch, rate_drug, (rounds, len(batch))).cumsum(axis=1)
    c0 = rng.binomial(batch, rate_placebo, (rounds, len(batch))).cumsum(axis=1)
    diff = (c1 - c0) / per_arm
    pooled = (c1 + c0) / (2 * per_arm)
    z = diff / np.sqrt(np.maximum(pooled * (1 - pooled), 1e-12) * 2 / per_arm)
    win = 2 * stats.norm.sf(np.abs(z)) < np.asarray(limits)
    any_win, first = win.any(axis=1), win.argmax(axis=1)
    reported = diff[np.arange(rounds), first][any_win]
    return {"wins": any_win.mean(), "reported_diff": reported.mean()}


def peeking_table(df: pd.DataFrame) -> pd.DataFrame:
    """False alarms under three rules when the drug truly does nothing."""
    rate = df["sick"].mean()
    rules = {"One look at the end, p < 0.05": [0, 0, 0.05],
             "Three looks, p < 0.05 each time": [0.05] * 3,
             "Three looks, strict early limits": obf_boundary()}
    return pd.DataFrame([{"rule": name, "limit_400": lim[0], "limit_600": lim[1],
                          "limit_948": lim[2], "false_alarm_rate": peeking(rate, rate, lim)["wins"]}
                         for name, lim in rules.items()])


# ------------------------------------------------------- subgroups

def subgroups(df: pd.DataFrame) -> pd.DataFrame:
    """Effect inside each subgroup, plus a test of whether the effect differs."""
    splits = [
        ("Trial risk score", df["risk"] >= 2.5, "2.5 or more", "Under 2.5"),
        ("Age", df["age"] >= 50, "50 or older", "Under 50"),
        ("Sex", df["female"] == 1, "Female", "Male"),
        ("Pancreatic stent", df["pdstent"] == 1, "Placed", "Not placed"),
        ("Sphincter of Oddi dysfunction", df["sod"] == 1, "Yes", "No"),
        ("Earlier post-ERCP pancreatitis", df["pep"] == 1, "Yes", "No"),
        ("Difficult cannulation", df["difcan"] == 1, "Yes", "No"),
    ]
    rows = []
    for name, mask, yes, no in splits:
        # Linear model on the risk scale: the interaction is a difference of differences.
        fit = smf.ols("sick ~ drug * g", df.assign(g=mask.astype(int))).fit(cov_type="HC3")
        for part, label in ((mask, yes), (~mask, no)):
            rows.append({"split": name, "group": label, **effect(df[part]),
                         "p_interaction": fit.pvalues["drug:g"]})
    table = pd.DataFrame(rows)
    one_each = table.drop_duplicates("split")
    fixed = dict(zip(one_each["split"], multipletests(one_each["p_interaction"], method="holm")[1]))
    table["p_interaction_holm"] = table["split"].map(fixed)
    return table


# ------------------------------------------- who is at risk? (held out)

MODEL_FEATURES = ["age", "female", "outpatient", "site_group", *YES_NO]


def _search(columns: list[str], seed: int) -> GridSearchCV:
    words = [c for c in columns if c == "site_group"]
    numbers = [c for c in columns if c != "site_group"]
    prep = ColumnTransformer([("num", StandardScaler(), numbers),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), words)])
    return GridSearchCV(make_pipeline(prep, LogisticRegression(max_iter=5000)),
                        {"logisticregression__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]},
                        scoring="neg_log_loss",
                        cv=StratifiedKFold(5, shuffle=True, random_state=seed))


def risk_models(df: pd.DataFrame, repeats: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeated 10-fold cross-validation. Every patient is scored only by models
    that never saw them; penalty strength is chosen inside the training part.

    Returns the average scores, and each patient's average held-out log loss."""
    # One patient has no aspirin record: treat as not taking it.
    df = df.assign(asa=df["asa"].fillna(0))
    sets = {"Arm only": ["drug"],
            "Arm and trial risk score": ["drug", "risk"],
            "Arm and all 23 patient facts": ["drug", *MODEL_FEATURES]}
    names = ["Same risk for everyone", *sets]
    y, scores = df["sick"].to_numpy(), []
    losses = pd.DataFrame(0.0, index=df.index, columns=names)
    for rep in range(repeats):
        preds = {name: np.zeros(len(df)) for name in names}
        for train, test in StratifiedKFold(10, shuffle=True, random_state=SEED + rep).split(df, y):
            preds["Same risk for everyone"][test] = y[train].mean()
            for name, cols in sets.items():
                model = _search(cols, SEED + rep).fit(df.iloc[train][cols], y[train])
                preds[name][test] = model.predict_proba(df.iloc[test][cols])[:, 1]
        for name, p in preds.items():
            losses[name] += -np.log(np.where(y == 1, p, 1 - p)) / repeats
            auc = 0.5 if name == "Same risk for everyone" else roc_auc_score(y, p)
            scores.append({"model": name, "log_loss": log_loss(y, p),
                           "brier": brier_score_loss(y, p), "auc": auc})
    return pd.DataFrame(scores).groupby("model", sort=False).mean().reset_index(), losses


def gain_interval(losses: pd.DataFrame, better: str, base: str, rounds: int = 10_000,
                  seed: int = SEED) -> dict:
    """Held-out log loss saved by `better` over `base`, resampling patients."""
    gain = (losses[base] - losses[better]).to_numpy()
    rng = np.random.default_rng(seed)
    means = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(rounds)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {"gain": gain.mean(), "low": low, "high": high}


def score_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Effect by the trial's own risk score, in three groups."""
    bands = pd.cut(df["risk"], [0, 1.5, 2.5, 6], labels=["1 to 1.5", "2 to 2.5", "3 or more"])
    return pd.DataFrame([{"risk_score": b, **effect(df[bands == b])} for b in bands.cat.categories])


# ---------------------------------------------------------- charts

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DRUG, PLACEBO = "#257de0", "#f47230"


def _style(ax, grid="x"):
    for side in ("top", "right", "left" if grid == "x" else "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, title, subtitle):
    fig.text(0.02, 0.975, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.975 - 0.36 / fig.get_figheight(), subtitle, fontsize=10, color=MUTED, va="top")


def _save(fig, name):
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / name, dpi=160, facecolor="white")
    return fig


def plot_main(result: dict):
    fig, ax = plt.subplots(figsize=(8, 3.3))
    fig.subplots_adjust(left=0.19, right=0.96, top=0.74, bottom=0.18)
    for y, arm, color in ((1, "placebo", PLACEBO), (0, "drug", DRUG)):
        x, n = result[f"{arm}_sick"], result[f"{arm}_n"]
        low, high = proportion_confint(x, n, method="wilson")
        ax.plot([low * 100, high * 100], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.scatter(x / n * 100, y, s=90, color=color, edgecolor="white", lw=2, zorder=3)
        ax.text(x / n * 100, y + 0.2, f"{x / n:.1%}", ha="center", color=INK,
                fontsize=12, fontweight="bold")
    ax.set_yticks([1, 0], [f"Placebo\n{result['placebo_sick']} of {result['placebo_n']}",
                           f"Indomethacin\n{result['drug_sick']} of {result['drug_n']}"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(0, 25)
    _style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Patients who got pancreatitis (%)", color=MUTED)
    _title(fig, "Pancreatitis was almost half as common with the drug",
           "Share of patients in each arm. Lines show 95% intervals.")
    return _save(fig, "main_result.png")


def plot_balance(table: pd.DataFrame, chance: float):
    t = table.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    fig.subplots_adjust(left=0.33, right=0.96, top=0.88, bottom=0.09)
    ax.axvspan(-chance, chance, color="#f3f3f3", lw=0, zorder=0)
    ax.axvline(0, color=AXIS, lw=1)
    ax.scatter(t["std_difference"], t.index, s=55, color=DRUG, edgecolor="white", lw=1, zorder=3)
    ax.set_yticks(t.index, t["feature"])
    ax.set_xlim(-0.3, 0.3)
    _style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Difference between arms, in standard deviations\n"
                  "(left: higher with placebo, right: higher with drug)", color=MUTED)
    fig.subplots_adjust(bottom=0.11)
    _title(fig, "The two arms were alike before treatment",
           "Grey band: where 95% of differences should fall by chance alone.")
    return _save(fig, "balance.png")


def plot_subgroups(table: pd.DataFrame, overall: dict):
    fig, ax = plt.subplots(figsize=(8.6, 8))
    fig.subplots_adjust(left=0.27, right=0.84, top=0.88, bottom=0.08)
    y, ticks, labels = 0.0, [], []

    def draw(row, y, size=60):
        ax.plot([row["diff_low"] * 100, row["diff_high"] * 100], [y, y], color=DRUG, lw=2,
                solid_capstyle="round")
        ax.scatter(row["diff"] * 100, y, s=size, color=DRUG, edgecolor="white", lw=1.5, zorder=3)
        ax.text(1.02, y, f"{row['n']} patients", transform=ax.get_yaxis_transform(),
                va="center", color=MUTED, fontsize=9.5)

    draw(overall, y, 110)
    ticks.append(y); labels.append("Everyone")
    for name, part in table.groupby("split", sort=False):
        y -= 1.3
        ax.text(-0.02, y, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, fontweight="bold", color=INK)
        for _, row in part.iterrows():
            y -= 0.85
            draw(row, y)
            ticks.append(y); labels.append(row["group"])
    ax.axvline(0, color=AXIS, lw=1)
    ax.plot([overall["diff"] * 100] * 2, [y - 0.7, 0.55], color=MUTED, lw=1.5,
            ls=(0, (4, 2.7)), zorder=1)
    ax.text(overall["diff"] * 100, 0.75, f"Overall {overall['diff'] * 100:.1f}".replace("-", "\u2212"),
            ha="center", color=MUTED, fontsize=9.5)
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.7, 1.3)
    _style(ax)
    ax.set_xlabel("Change in pancreatitis with the drug (percentage points)", color=MUTED)
    _title(fig, "No subgroup clearly responds differently",
           "Drug minus placebo, with 95% intervals. Left of zero favours the drug.")
    return _save(fig, "subgroups.png")


def plot_score_groups(table: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.76, bottom=0.17)
    for shift, arm, color, name in ((-0.13, "placebo", PLACEBO, "Placebo"),
                                    (0.13, "drug", DRUG, "Indomethacin")):
        for i, row in table.iterrows():
            low, high = proportion_confint(row[f"{arm}_sick"], row[f"{arm}_n"], method="wilson")
            ax.plot([i + shift] * 2, [low * 100, high * 100], color=color, lw=2,
                    solid_capstyle="round")
            ax.text(i + shift + (-0.05 if shift < 0 else 0.05), row[f"{arm}_rate"] * 100,
                    f"{row[f'{arm}_rate']:.0%}", va="center", color=INK, fontsize=10.5,
                    ha="right" if shift < 0 else "left")
        ax.scatter(table.index + shift, table[f"{arm}_rate"] * 100, s=80, color=color,
                   edgecolor="white", lw=2, zorder=3, label=name)
    ax.set_xticks(table.index, [f"Score {r.risk_score}\n{r.n} patients" for r in table.itertuples()])
    ax.set_xlim(-0.5, len(table) - 0.5)
    ax.set_ylim(0, 40)
    _style(ax, "y")
    ax.tick_params(axis="x", labelcolor=INK)
    ax.set_ylabel("Got pancreatitis (%)", color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.865),
               ncol=2, frameon=False, labelcolor=INK, fontsize=10)
    _title(fig, "The drug arm had fewer cases at every risk level",
           "Share of patients by the trial's risk score. Lines show 95% intervals.")
    return _save(fig, "risk_score.png")


# ------------------------------------------------------------- run

def main() -> dict:
    OUTPUTS.mkdir(exist_ok=True)
    df = load()
    result = effect(df)
    rr = relative_risk(result)
    bal = balance(df)
    chance = 1.96 * math.sqrt(1 / result["drug_n"] + 1 / result["placebo_n"])
    sub, bands, peek = subgroups(df), score_groups(df), peeking_table(df)
    models, losses = risk_models(df)
    # If the drug truly cut risk by less, what would a trial stopped early report?
    limits = obf_boundary()
    true_drop = 0.05
    curse = peeking(result["placebo_rate"], result["placebo_rate"] - true_drop, limits)
    metrics = {
        "patients": len(df), "split_p": split_check(df), "main": result,
        "relative_risk": rr, "nnt": 1 / -result["diff"],
        "nnt_range": [1 / -result["diff_low"], 1 / -result["diff_high"]],
        "shuffle_p": shuffle_test(df), "adjusted": adjusted_effect(df),
        "balance_chance_limit": chance,
        "balance_outside": int((bal["std_difference"].abs() > chance).sum()),
        "early_stop_simulation": {"true_diff": -true_drop, **curse},
        "score_gain_over_arm_only": gain_interval(losses, "Arm and trial risk score", "Arm only"),
        "score_gain_over_same_risk": gain_interval(losses, "Arm and trial risk score",
                                                   "Same risk for everyone"),
    }
    for name, table in {"balance": bal, "subgroups": sub, "risk_score_groups": bands,
                        "peeking_simulation": peek, "risk_model_scores": models}.items():
        table.to_csv(OUTPUTS / f"{name}.csv", index=False, float_format="%.5f")
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")
    plot_main(result); plot_balance(bal, chance); plot_subgroups(sub, result)
    plot_score_groups(bands)
    plt.close("all")
    return metrics


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=float))
