"""Customer retention analysis on the UCI Online Retail dataset.

Run `python retention.py` to download the data and rebuild every chart and table.
"""
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "online_retail.csv"
URL = ("https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/"
       "master/data/retail-data/all/online-retail-dataset.csv")
HORIZON = 90  # days in which we want to know if a customer buys again
FEATURES = ["recency", "orders", "revenue", "avg_order", "products",
            "tenure", "orders_last_90d"]
BLUE, GREY, INK, MUTED = "#257de0", "#b5b5b5", "#191919", "#666666"
SEGMENTS = ["Champions", "Loyal", "New", "Developing", "At risk", "Lapsed"]


# ---------- 1. Load and clean ----------
def load_raw():
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        print("Downloading dataset (about 45 MB)...")
        urlretrieve(URL, RAW)
    df = pd.read_csv(RAW, dtype={"InvoiceNo": str, "StockCode": str},
                     encoding_errors="replace")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M")
    return df


def clean(df):
    """Return (clean sales, row count after each step)."""
    log = [("Raw rows", len(df))]
    df = df.drop_duplicates()
    log.append(("Remove exact duplicates", len(df)))
    df = df.dropna(subset=["CustomerID"]).astype({"CustomerID": int})
    log.append(("Remove rows without a customer ID", len(df)))
    # Real products start with 5 digits; the rest is postage, fees, manual entries
    df = df[df["StockCode"].str.match(r"^\d{5}")]
    log.append(("Remove postage, fees and manual entries", len(df)))

    # Cancel out orders that were later cancelled in full (same customer, item, qty)
    is_cancel = df["InvoiceNo"].str.startswith("C")
    keys = ["CustomerID", "StockCode", "qty"]
    cancels = df[is_cancel].assign(qty=lambda d: -d["Quantity"])
    sales = df[~is_cancel & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    sales = sales.assign(qty=sales["Quantity"], row=np.arange(len(sales)))
    pairs = pd.merge_asof(
        cancels[keys + ["InvoiceDate"]].sort_values("InvoiceDate"),
        sales[keys + ["InvoiceDate", "row"]].sort_values("InvoiceDate"),
        on="InvoiceDate", by=keys, direction="backward")
    sales = sales[~sales["row"].isin(pairs["row"].dropna())]
    log.append(("Remove cancellations and the sales they reverse", len(sales)))

    sales = sales.assign(Revenue=sales["Quantity"] * sales["UnitPrice"])
    return (sales.drop(columns=["qty", "row"]).reset_index(drop=True),
            pd.DataFrame(log, columns=["step", "rows"]))


# ---------- 2. RFM segments ----------
def rfm_segments(sales):
    now = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    g = sales.groupby("CustomerID")
    rfm = pd.DataFrame({
        "recency": (now - g["InvoiceDate"].max()).dt.days,
        "frequency": g["InvoiceNo"].nunique(),
        "monetary": g["Revenue"].sum(),
        "tenure": (now - g["InvoiceDate"].min()).dt.days,
    })
    r, f = rfm["recency"], rfm["frequency"]
    rfm["segment"] = np.select(
        [(r <= 60) & (f >= 6), (r <= 90) & (f >= 3),
         (rfm["tenure"] <= 90) & (f <= 2), (r <= 90), (f >= 3)],
        ["Champions", "Loyal", "New", "Developing", "At risk"], "Lapsed")
    return rfm


def segment_summary(rfm):
    s = rfm.groupby("segment").agg(
        customers=("recency", "size"), revenue=("monetary", "sum"),
        median_recency=("recency", "median"), median_orders=("frequency", "median"),
        median_spend=("monetary", "median")).reindex(SEGMENTS)
    s.insert(1, "customer_share", s["customers"] / s["customers"].sum())
    s.insert(3, "revenue_share", s["revenue"] / s["revenue"].sum())
    return s


# ---------- 3. Cohort retention ----------
def cohort_retention(sales):
    """Share of each first-purchase cohort active N months later (full months only)."""
    d = sales[["CustomerID", "InvoiceDate"]].copy()
    d["month"] = d["InvoiceDate"].dt.to_period("M")
    d["cohort"] = d.groupby("CustomerID")["month"].transform("min")
    d = d[d["month"] < d["InvoiceDate"].max().to_period("M")]  # last month is partial
    d["age"] = (d["month"].dt.year - d["cohort"].dt.year) * 12 + (
        d["month"].dt.month - d["cohort"].dt.month)
    counts = d.groupby(["cohort", "age"])["CustomerID"].nunique().unstack()
    return counts.div(counts[0], axis=0), counts[0].astype(int)


# ---------- 4. Repeat-purchase model ----------
def snapshot(sales, cutoff):
    """Features use only data before `cutoff`; the label uses the next 90 days."""
    cutoff = pd.Timestamp(cutoff)
    past = sales[sales["InvoiceDate"] < cutoff]
    end = cutoff + pd.Timedelta(days=HORIZON)
    future = sales[(sales["InvoiceDate"] >= cutoff) & (sales["InvoiceDate"] < end)]
    g = past.groupby("CustomerID")
    X = pd.DataFrame({
        "recency": (cutoff - g["InvoiceDate"].max()).dt.days,
        "orders": g["InvoiceNo"].nunique(),
        "revenue": g["Revenue"].sum(),
        "products": g["StockCode"].nunique(),
        "tenure": (cutoff - g["InvoiceDate"].min()).dt.days,
    })
    X["avg_order"] = X["revenue"] / X["orders"]
    recent = past[past["InvoiceDate"] >= cutoff - pd.Timedelta(days=90)]
    X["orders_last_90d"] = recent.groupby("CustomerID")["InvoiceNo"].nunique()
    X["orders_last_90d"] = X["orders_last_90d"].fillna(0)
    return X[FEATURES], X.index.isin(future["CustomerID"]).astype(int)


def model_data(sales):
    """Train on older snapshots whose label windows end before the test cutoff."""
    test_cut = sales["InvoiceDate"].max().normalize() - pd.Timedelta(days=HORIZON - 1)
    cuts = [test_cut - pd.Timedelta(days=HORIZON + 30 * i) for i in range(3)]
    parts = [snapshot(sales, c) for c in cuts]
    X_train = pd.concat([p[0] for p in parts])
    y_train = np.concatenate([p[1] for p in parts])
    return X_train, y_train, *snapshot(sales, test_cut), cuts, test_cut


def candidates():
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    return {
        "Baseline (average rate)": DummyClassifier(),
        "Logistic regression": make_pipeline(
            log, StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(
            400, min_samples_leaf=20, random_state=42, n_jobs=-1),
    }


def evaluate(sales):
    X_train, y_train, X_test, y_test, cuts, test_cut = model_data(sales)
    rows, fitted = [], {}
    for name, m in candidates().items():
        # The same customer appears in several snapshots, so keep them in one fold
        cv = cross_val_score(m, X_train, y_train, groups=X_train.index,
                             cv=GroupKFold(5), scoring="roc_auc").mean()
        p = m.fit(X_train, y_train).predict_proba(X_test)[:, 1]
        fitted[name] = (m, p)
        rows.append((name, cv, roc_auc_score(y_test, p),
                     average_precision_score(y_test, p), brier_score_loss(y_test, p)))
    rows.append(("Rule: most recent buyer first", np.nan,
                 roc_auc_score(y_test, -X_test["recency"]),
                 average_precision_score(y_test, -X_test["recency"]), np.nan))
    table = pd.DataFrame(rows, columns=["model", "cv_auc", "test_auc", "test_pr_auc",
                                        "test_brier"]).set_index("model")
    best = table["cv_auc"].idxmax()  # chosen on training data only
    model, p = fitted[best]
    scored = X_test.assign(probability=p, bought=y_test)
    scored["decile"] = 10 - pd.qcut(scored["probability"].rank(method="first"),
                                    10, labels=False)
    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=42)
    return {"table": table, "best": best, "scored": scored,
            "importance": pd.Series(imp.importances_mean, FEATURES).sort_values(),
            "train_cutoffs": cuts, "test_cutoff": test_cut,
            "train_rate": y_train.mean(), "test_rate": y_test.mean()}


# ---------- 5. Charts ----------
def _style():
    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#d0d0d0", "axes.titlesize": 14, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 14, "text.color": INK,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "savefig.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, name):
    (ROOT / "images").mkdir(exist_ok=True)
    fig.savefig(ROOT / "images" / name)
    return fig


def plot_monthly(sales):
    _style()
    m = sales.set_index("InvoiceDate")["Revenue"].resample("MS").sum()[:-1] / 1e3
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(m.index, m, color=BLUE, lw=2)
    ax.annotate(f"£{m.max():,.0f}k", (m.idxmax(), m.max()), (0, 8),
                textcoords="offset points", ha="center")
    ax.set(ylim=(0, m.max() * 1.15), ylabel="Revenue (£ thousand)",
           title=f"Monthly revenue peaked in {m.idxmax():%B %Y}")
    ax.grid(axis="y", color="#ececec")
    return _save(fig, "monthly_revenue.png")


def plot_segments(summary):
    _style()
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(summary))[::-1]
    for off, col, color, label in [(.2, "customer_share", GREY, "Share of customers"),
                                   (-.2, "revenue_share", BLUE, "Share of revenue")]:
        bars = ax.barh(y + off, summary[col] * 100, .36, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f%%", padding=4)
    top = summary.loc["Champions"]
    ax.set_yticks(y, summary.index, color=INK)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"Champions are {top.customer_share:.0%} of customers "
                 f"but {top.revenue_share:.0%} of revenue")
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, "segments.png")


def plot_cohorts(ret, sizes):
    _style()
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#338ced", "#0e3d7e"])
    v = ret.drop(columns=0) * 100
    v = v.dropna(how="all")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.imshow(v, cmap=cmap, vmin=0, vmax=55, aspect="auto")
    for (i, j), x in np.ndenumerate(v.values):
        if not np.isnan(x):
            ax.text(j, i, f"{x:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if x > 27 else INK)
    ax.set_xticks(range(v.shape[1]), v.columns)
    ax.set_yticks(range(len(v)), [f"{c.strftime('%b %Y')}  (n={sizes[c]})" for c in v.index])
    ax.set(xlabel="Months after first purchase",
           title="Customers buying again in each later month (% of cohort)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    return _save(fig, "cohort_retention.png")


def plot_deciles(res):
    _style()
    d = res["scored"].groupby("decile")["bought"].mean() * 100
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar_label(ax.bar(d.index, d, .75, color=BLUE), fmt="%.0f%%", padding=3)
    ax.set_xticks(range(1, 11))
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set(xlabel="Customers ranked by predicted probability (1 = most likely)",
           title=f"Share who bought in the next 90 days (average {res['test_rate']:.0%})")
    return _save(fig, "model_deciles.png")


def plot_importance(res):
    _style()
    imp = res["importance"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(imp.index, imp, .6, color=BLUE)
    for i, x in enumerate(imp):
        ax.text(max(x, 0) + .0008, i, f"{x + 0.0:.3f}".replace("-0.000", "0.000"), va="center")
    ax.set_yticks(range(len(imp)), [i.replace("_", " ") for i in imp.index], color=INK)
    ax.set(xlabel="Drop in test ROC AUC when the feature is shuffled",
           title="What the model relies on")
    return _save(fig, "feature_importance.png")


def main():
    matplotlib.use("Agg")
    sales, log = clean(load_raw())
    rfm = rfm_segments(sales)
    summary = segment_summary(rfm)
    ret, sizes = cohort_retention(sales)
    res = evaluate(sales)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    rfm.round(2).to_csv(out / "customer_segments.csv")
    summary.round(3).to_csv(out / "segment_summary.csv")
    ret.round(3).to_csv(out / "cohort_retention.csv")
    res["table"].round(3).to_csv(out / "model_comparison.csv")
    plot_monthly(sales); plot_segments(summary); plot_cohorts(ret, sizes)
    plot_deciles(res); plot_importance(res)
    print(log.to_string(index=False), "\n")
    print(f"{sales.CustomerID.nunique():,} customers, {sales.InvoiceNo.nunique():,} orders,"
          f" £{sales.Revenue.sum():,.0f}\n")
    print(summary.round(3).to_string(), "\n")
    print("Mean month-1 retention:", round(ret[1].mean(), 3), "\n")
    print(res["table"].round(3).to_string())
    print("Chosen:", res["best"], "| train rate", round(res["train_rate"], 3),
          "| test rate", round(res["test_rate"], 3), "| test cutoff", res["test_cutoff"],
          "| train cutoffs", [f"{c:%F}" for c in res["train_cutoffs"]])
    print(res["scored"].groupby("decile")[["probability", "bought"]].mean().round(3))


if __name__ == "__main__":
    main()
