# Football Home Advantage with SQL

How much is playing at home worth in international football, and is it shrinking?

This project uses 50,093 real men's international results, from 1872 to November 2026. The main steps are written in SQL.

**Tools:** SQL (SQLite), Python, pandas, statsmodels, scikit-learn, Matplotlib

## Key findings

- **Home advantage has fallen by almost half since the 2000s.** When the same two teams play once at each home, being at home was worth 0.66 goals per match in the 2000s and 0.37 in the 2020s. The fall is 0.29 goals (95% interval: 0.21 to 0.38).
- **The simple average misses this completely.** Home teams won 51% of home matches in the 2000s and 51% in the 2020s, so nothing seems to have changed.
- **The main reason is that hosts have become the stronger side.** In the 2000s, home teams were rated 11 points above their visitors on average. In the 2020s it is 44 points. That extra strength hides most of the fall.
- **Empty stadiums during the pandemic do not explain it all.** Return fixtures that began in 2022 or later still show only 0.39 goals.
- **Venue adds little to a forecast.** Team ratings predict 60.1% of results in 2018 to 2026, against 46.9% for always picking a home win. Adding venue gives 60.2%, a gain small enough to be chance.

![Simple average against fair comparison](images/simple_vs_fair.png)

![Average rating lead of hosts](images/host_strength.png)

## Suggested actions

| Who | Idea |
|---|---|
| Forecasters and analysts | Do not use one fixed home advantage from old data. Re-estimate it on recent matches. The model here learned from 1990 to 2017 and expected 53.2% home wins in later matches with a host; the real figure was 51.0%. |
| Team planners | Treat a home match as a smaller edge than it used to be, about 0.4 goals. |
| Anyone comparing averages | Check whether the groups being compared have changed. Here, a flat average hid a large fall. |

## Method

1. **Prepare (SQL):** add goal difference, decade and match type to each result.
2. **Find return fixtures (SQL):** A hosts B, then B hosts A within 365 days. Averaging the two home goal differences cancels the gap in team strength. The query uses window functions to solve a "gaps and islands" problem, so no match is used twice. This gives 8,623 pairs.
3. **Check with a second method:** give each team an Elo rating from its earlier results only, then use regression to separate the rating gap from the home effect. This uses every match, not just return fixtures.
4. **Forecast:** win, draw or loss, using logistic regression. Trained on 24,166 matches from 1990 to 2017, tested on 8,808 matches from 2018 to 2026.

Intervals come from resampling whole pairs of opponents, because their matches are not independent.

**Both methods show the fall.** The second method gives a smaller drop, from 0.67 to 0.44 goals.

![Two methods compared](images/two_methods.png)

**The fall also holds in other cuts of the data.**

| Return fixtures used | 2000s | 2020s | Change (95% interval) |
|---|---|---|---|
| All | 0.66 | 0.37 | -0.29 (-0.38 to -0.21) |
| World Cup qualifiers only | 0.71 | 0.38 | -0.33 (-0.46 to -0.20) |
| Evenly matched teams only | 0.56 | 0.33 | -0.23 (-0.33 to -0.13) |
| Leaving out 2020 and 2021 | 0.66 | 0.39 | -0.27 (-0.37 to -0.18) |

**Forecast results on unseen matches.** Lower log loss is better.

| Model | Log loss | Correct results |
|---|---|---|
| Past averages only | 1.054 | 46.9% |
| Venue only | 1.047 | 46.5% |
| Team ratings only | 0.876 | 60.1% |
| Team ratings and venue | 0.872 | 60.2% |

Venue improves log loss by 0.004 (95% interval: -0.0003 to 0.0075), which just includes zero.

![Forecast against actual home wins](images/calibration.png)

## Limitations

- **This shows that home advantage fell, not why.** The data has no attendance, travel, referee or video review information.
- **Return fixtures are not a random sample.** Most come from qualifiers and leagues. Friendlies and final tournaments are often one-off matches.
- **Teams can change between the two matches.** The gap can be up to a year. Any such changes should mostly average out.
- **Scores include extra time**, which slightly affects some second legs.
- **The Elo settings are common defaults, not tuned.** They assume a home edge of 100 points. Changing that to 0 or 50 still shows a similar fall (0.65 to 0.42, and 0.66 to 0.43).
- **The model never predicts a draw as the most likely result**, although 22.8% of test matches were draws. Its probabilities are more useful than its single best guess.
- **The 2020s are not finished.** The data ends on 17 November 2026.

## Run it

```bash
pip install -r requirements.txt
python football.py    # downloads the data (under 4 MB), rebuilds charts and tables
python -m pytest      # runs the tests
```

- `sql/`: the queries, numbered in order
- `football.py`: ratings, intervals, forecasts and charts
- `Football_Home_Advantage_SQL.ipynb`: the same analysis, step by step, with results
- `outputs/`: every table as a CSV file

## Data source and licence

[International football results from 1872](https://github.com/martj42/international_results) by Mart Jürisoo, released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (public domain). The script downloads one fixed version, so results can be reproduced exactly.
