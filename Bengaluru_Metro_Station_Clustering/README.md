# Bengaluru Metro Station Clustering

What role does each Namma Metro station play in the city? This project groups all 83 stations using only one thing: the hours at which passengers enter and leave.

It uses real hourly data for 48 days in August and September 2025, covering 33.8 million station entries. The metro operator (BMRCL) released the data under a Right to Information request.

**Tools:** Python, pandas, scikit-learn, Matplotlib

## Key findings

- **Stations fall into three types.** 41 are *home-end* (people leave in the morning and return in the evening), 13 are *work-end* (the reverse), and 29 are *mixed*.
- **Work-end stations are few but busy.** They are 16% of stations but take 21% of working-day entries. On average, 54% of their daily exits happen between 7 and 11am.
- **MG Road has the most one-sided morning.** From 7 to 11am on a working day, about 11,060 people get off there and 1,410 get on. Benniganahalli is the opposite: about 12,060 get on and 5,200 get off.
- **The groups hold up on Sundays, which were not used to build them.** The typical work-end station keeps 39% of its working-day traffic on a Sunday, against 63% for home-end and 77% for mixed stations.
- **The groups hold up on later days too, but they are not the best forecast.** On unseen days, using a station's group cuts the error in hourly entries from 37.6% (network average) to 21.9%. The station's own past pattern does better still, at 10.7%.

![Daily rhythm of each group](images/group_shapes.png)

![Sunday traffic by group](images/sunday_traffic.png)

![Error on unseen days](images/heldout_error.png)

## Suggested actions

| Group | Idea |
|---|---|
| Home-end | Put more entry gates and security lanes to use before 10am. Focus feeder buses on the morning trip in and the evening trip back. |
| Work-end | Set more gates to exit in the morning and to entry in the evening. Consider lighter Sunday staffing, after checking each station: MG Road and Lalbagh stay busy. |
| Mixed | Plan each station on its own numbers. This group ranges from interchanges to markets. |

These are ideas to test. The data shows passenger counts, not queues, gate capacity or staffing.

## Method

1. **Prepare:** join entries and exits by date, hour and station. Keep Monday to Friday and leave out the 5 September public holiday.
2. **Describe each station by shape, not size:** the share of its daily entries and exits in each hour from 5am to midnight.
3. **Group:** k-means on 1 to 15 September (10 working days). Groups are named by whether mornings are mostly entries or mostly exits.
4. **Check on unseen data:** 16 to 30 September (11 working days), plus Sundays.

**Choosing three groups.** Two groups separate slightly better, but only split stations into "more home" and "more work". Three is almost as stable and adds a useful middle type. This is a judgement call.

| Groups | Separation (silhouette) | Stability (1 = identical when days are re-drawn) |
|---|---|---|
| 2 | 0.48 | 0.99 |
| **3 (chosen)** | **0.43** | **0.99** |
| 4 | 0.29 | 0.92 |
| 5 | 0.23 | 0.84 |

**Prediction check.** Every method starts from the station's own average daily entries and differs only in how it spreads them over the day. The network and group shapes leave out the station being predicted. Error is the sum of absolute errors divided by total entries.

| Shape used | Error on 16 to 30 September |
|---|---|
| Flat across the day | 59.2% |
| Network average | 37.6% |
| Group average | 21.9% |
| Station's own | 10.7% |

81 of 83 stations stay in the same group in the second half of September. Madavara and Silk Institute change.

## Limitations

- **The groups are a simplification.** Stations sit along a continuous range (chart below), and some fit no group well. Chickpete is placed in "mixed" but is almost twice as busy on Sundays as on working days.
- **Group names are guesses from passenger flow.** They were not checked against land-use or job data.
- **The period is short.** Two months cannot show seasonal change. The second half of September also includes the start of the Dasara festival season.
- **The Yellow Line was new.** Its stations opened to passengers in August 2025, so their patterns may still be settling.
- **Some station counts do not balance.** Majestic records 34% more exits than entries, and Kengeri 49% fewer. The source does not explain this. Using shares reduces the effect on the groups, but treat passenger counts at these stations with care.

![Morning entries and exits for every station](images/station_map.png)

## Run it

```bash
pip install -r requirements.txt
python metro.py       # downloads the data (under 1 MB), rebuilds charts and tables
python -m pytest      # runs the tests
```

- `metro.py`: all the analysis code
- `Bengaluru_Metro_Station_Clustering.ipynb`: the same analysis, step by step, with results
- `outputs/station_groups.csv`: the group and main figures for every station

## Data source and licence

[bmrcl-ridership-hourly](https://github.com/Vonter/bmrcl-ridership-hourly) by Vonter, from BMRCL's response to a Right to Information request. The database is available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Some individual contents are under copyright by BMRCL. The tables in `outputs/` are derived from this database and are shared under the same licence.
