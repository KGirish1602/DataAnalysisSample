# Forecasting Peak Electricity Demand

How well can we forecast tomorrow's highest electricity demand, and how much does the weather matter?

Power systems have to be ready for the single busiest moment of the day. This project uses three years of real half-hourly demand from Victoria, Australia (2012 to 2014) to forecast each day's peak. Every forecast is made at midnight, at the start of the day.

**Tools:** Python, pandas, scikit-learn, Matplotlib

## Key findings

- **Extreme heat drives the biggest peaks.** The average peak is 7,771 MW on days of 35°C or more, against 5,105 MW on mild days of 20 to 25°C. Of the 20 highest peaks, 19 came on days of 30°C or more.
- **Without any weather information, a simple model beats the obvious guesses.** Its average error in 2014 is 296 MW (5.2%). Repeating yesterday's peak misses by 443 MW, and repeating last week's by 497 MW.
- **Knowing the day's temperature cuts the error almost in half,** to 156 MW (2.8%). This assumes a perfect weather forecast, so it is a best case.
- **The simpler model won.** A linear model beat boosted trees by a small margin overall. On hot days the gap was wide: 358 MW against 684 MW.
- **Very hot days are still the hardest.** A range built to hold 90% of days held 92% overall, but only 5 of the 10 days of 35°C or more.

![Peak demand against temperature](images/temperature.png)

![Forecast errors](images/model_errors.png)

## Suggested actions

These are ideas from the data, for a team that plans supply.

| Finding | Idea |
|---|---|
| The busiest 1% of half-hours use the top 25% of maximum demand | Look at paying large users to cut demand on a few hot afternoons, before building supply for them. |
| Weather information matters more than the type of model | Spend effort on good temperature forecasts first, and on complex models second. |
| The usual error range fails in extreme heat | Keep a wider safety margin on days forecast at 35°C or more. |
| Without weather, the model was too low on all ten of the hottest days | Do not rely on past demand alone in summer. |

## The January 2014 heatwave

Five days in January 2014 went above anything in the two earlier years. Boosted trees average past values, so they struggle to forecast a new record. The linear model can extend the trend, and with the temperature known it came within 430 MW on all five days.

![January 2014 heatwave](images/heatwave.png)

## Method

1. **Prepare the data.** Turn 52,608 half-hours into 1,096 days in local time, allowing for clock changes.
2. **Build features.** Calendar, holidays, earlier peaks and earlier weather. A second set adds the day's own temperature.
3. **Choose settings on 2013 only.** Every month, the model is refitted on all earlier days and forecasts the next month.
4. **Test once on 2014,** with the same monthly refits.

| Forecast | Average error (MW) | Error % | Average error at 35°C or more (MW) | Top 10 days found |
|---|---|---|---|---|
| Same day last week | 497 | 8.7% | 2,533 | 0 |
| Same as yesterday | 443 | 8.0% | 893 | 6 |
| Boosted trees, no weather | 329 | 5.8% | 1,794 | 4 |
| Linear, no weather | 296 | 5.2% | 1,492 | 6 |
| Boosted trees + weather | 174 | 3.1% | 684 | 7 |
| **Linear + weather** | **156** | **2.8%** | **358** | **8** |

"Top 10 days found" counts how many of the year's 10 highest peaks are also in the forecast's own top 10. Without weather, the linear model is better on average but worse than "same as yesterday" on very hot days, because hot days often come in a row.

Adding weather lowers the linear model's error by 140 MW (95% interval: 90 to 198). Its lead over boosted trees with weather is 18 MW (95% interval: 2 to 37).

5. **Check what an imperfect weather forecast does.** I added **simulated** random errors to the real temperatures. This is the only simulated part of the project.

| Typical temperature error (standard deviation) | Average error (MW) | Average error at 35°C or more (MW) |
|---|---|---|
| None | 156 | 358 |
| 1°C | 177 | 391 |
| 2°C | 232 | 487 |
| 3°C | 300 | 576 |

At 3°C the weather adds nothing on an average day, but it still helps a lot on very hot days.

![Effect of weather forecast errors](images/weather_error.png)

## Limitations

- **The weather results are a best case.** The data has the real temperature, not the forecast issued the day before. The simulated errors are only a rough guide.
- **There are few extreme days.** 2014 has only 10 days of 35°C or more, so results for them are uncertain.
- **The data is old.** It ends in 2014. Rooftop solar and batteries have changed demand since then, so the model would need new data before any use today.
- **One weather station stands for the whole state.** Humidity, wind and cloud are not included.
- **Some demand is missing.** The data leaves out some very large industrial users and power that homes make and use themselves.
- **Units.** The source labels demand as MWh. The values only make sense as average MW in each half-hour (about 41 TWh a year), so this project uses MW.

## Run it

```bash
pip install -r requirements.txt
python demand.py      # downloads the data (about 0.5 MB), rebuilds charts and tables (about 1 minute)
python -m pytest      # runs the tests
```

- `demand.py`: all the analysis and charts
- `Electricity_Peak_Forecasting.ipynb`: the same analysis, step by step, with results
- `outputs/`: every table, and each 2014 forecast, as CSV files

## Data source and licence

The `vic_elec` table from the [tsibbledata](https://github.com/tidyverts/tsibbledata) R package by Mitchell O'Hara-Wild, Rob Hyndman, Earo Wang and Rakshitha Godahewa, released under the [GPL-3 licence](https://github.com/tidyverts/tsibbledata/blob/master/DESCRIPTION). Demand comes from the Australian Energy Market Operator, and temperature from the Bureau of Meteorology's Melbourne station. The script downloads one fixed version. The data file is not stored in this repository.
