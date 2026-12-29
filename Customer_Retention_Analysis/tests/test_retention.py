import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retention import clean, cohort_retention, snapshot


def rows(*r):
    df = pd.DataFrame(r, columns=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate",
                                  "UnitPrice", "CustomerID"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def test_clean_removes_cancelled_sale_and_postage():
    df = rows(("1", "12345", 10, "2011-01-01", 2.0, 1), ("C2", "12345", -10, "2011-01-02", 2.0, 1),
              ("3", "12345", 4, "2011-01-03", 2.0, 1), ("4", "POST", 1, "2011-01-03", 9.0, 1),
              ("5", "12345", 1, "2011-01-03", 2.0, None))
    sales, _ = clean(df)
    assert list(sales["InvoiceNo"]) == ["3"] and sales["Revenue"].sum() == 8


def test_snapshot_does_not_use_future_data():
    s = rows(("1", "12345", 1, "2011-01-01", 5.0, 1), ("2", "12345", 1, "2011-02-10", 99.0, 1),
             ("3", "12345", 1, "2011-01-05", 5.0, 2)).assign(Revenue=lambda d: d.UnitPrice)
    X, y = snapshot(s, "2011-02-01")
    assert X.loc[1, "revenue"] == 5 and X.loc[1, "recency"] == 31 and list(y) == [1, 0]


def test_cohort_retention():
    s = rows(("1", "12345", 1, "2011-01-01", 1, 1), ("2", "12345", 1, "2011-01-02", 1, 2),
             ("3", "12345", 1, "2011-02-02", 1, 1), ("4", "12345", 1, "2011-03-02", 1, 1))
    r, n = cohort_retention(s)
    assert r.iloc[0, 1] == 0.5 and n.iloc[0] == 2
