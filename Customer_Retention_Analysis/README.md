# Customer Retention Analysis

An analysis of 541,909 real transactions from a UK online gift retailer (December 2010 to December 2011). It answers three questions:

1. Which customers bring in the most revenue?
2. How many customers come back after their first purchase?
3. Can we predict who will buy again in the next 90 days?

**Tools:** Python, pandas, scikit-learn, Matplotlib

## Key findings

- **Revenue is concentrated.** "Champions" are 18% of customers but bring in 66% of revenue.
- **Most new customers do not return the next month.** On average, 21% of a monthly cohort buys again one month later.
- **275 regular customers are at risk.** They ordered at least three times but have not bought for over 90 days. Together they have spent about £355,000.
- **Repeat purchases are partly predictable.** The model reaches a ROC AUC of 0.74 on a later period, against 0.68 for simply ranking customers by most recent purchase. Of the top 10% of customers it ranked, 96% bought within 90 days (average: 57%).

![Customer segments](images/segments.png)

![Cohort retention](images/cohort_retention.png)

![Model score groups](images/model_deciles.png)

## What the business could do

| Group | Suggested action |
|---|---|
| Champions | Protect with early access and good service. They rarely need discounts. |
| New | Send a follow-up offer in the first month to encourage a second order. |
| At risk | Run a win-back campaign, starting with the highest past spenders. |
| Lapsed | Use low-cost email only. |

These are ideas to test, for example with an A/B test. The data shows who buys again, not what makes them buy.

## Method

- **Cleaning:** removed duplicates, rows without a customer ID, postage and fees, and sales that were later cancelled in full. This leaves 388,345 rows and 4,324 customers.
- **Segments:** simple rules based on recency and number of orders (see `rfm_segments`).
- **Model:** logistic regression, compared with a random forest and two baselines. Features only use data from before each cutoff date, and the test period (from 11 September 2011) comes after all training data.

| Model | Cross-validated AUC | Test AUC |
|---|---|---|
| Logistic regression (chosen) | 0.743 | 0.741 |
| Random forest | 0.737 | 0.736 |
| Rule: most recent buyer first | – | 0.684 |

## Limitations

- The data covers one year, so seasonal effects cannot be separated from growth.
- The test period falls before Christmas, when more customers buy.
- About 25% of rows have no customer ID and were left out.
- Partly cancelled orders are still counted at full value.
- Many customers are wholesalers, so the results may not apply to ordinary shoppers.

## Run it

```bash
pip install -r requirements.txt
python retention.py     # downloads the data (45 MB), rebuilds charts and tables
python -m pytest        # runs the tests
```

Or open [`Customer_Retention_Analysis.ipynb`](Customer_Retention_Analysis.ipynb).

## Data

[Online Retail, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail) (Daqing Chen, 2015), CC BY 4.0. Downloaded from a copy in Databricks' *Spark: The Definitive Guide* repository.
