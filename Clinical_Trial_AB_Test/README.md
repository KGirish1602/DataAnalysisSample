# Clinical Trial as an A/B Test

Does a single dose of a common anti-inflammatory drug prevent a serious complication? And how sure can we be?

ERCP is a procedure on the bile ducts. Its most common serious complication is pancreatitis, a painful inflammation of the pancreas. This project re-analyses a real randomised trial of 602 patients who got either indomethacin or a placebo right after the procedure. A randomised trial is an A/B test, so the same checks apply.

**Tools:** Python, pandas, SciPy, statsmodels, scikit-learn, Matplotlib

## Key findings

- **The drug arm had far fewer cases.** 9.2% got pancreatitis with the drug (27 of 295), against 16.9% with placebo (52 of 307). The p-value is 0.005.
- **The size of the benefit is uncertain.** The drop is 7.8 percentage points, but the 95% interval runs from 2.4 to 13.2. That means treating about 13 patients to prevent one case, or anywhere from 8 to 42.
- **The split was fair.** None of 23 patient features differed between the arms by more than chance would allow.
- **No subgroup clearly responds differently.** In 5 of 14 subgroups the interval includes zero, but none of the seven tests for a real difference in effect comes close to significance.
- **Predicting who will get ill works only weakly.** The best model scores an AUC of 0.64 on unseen patients, where 0.5 is guessing.

![Main result](images/main_result.png)

![Effect in each subgroup](images/subgroups.png)

## Suggested actions

These are lessons from the data, not medical advice.

| Who | Idea |
|---|---|
| Anyone running A/B tests | Decide the number of looks before starting. Checking three times at p < 0.05 doubles the false alarm rate, from about 5% to 10%. |
| Readers of this trial | Plan around the low end of the interval as well as the average, because trials stopped early tend to overstate the benefit. |
| Analysts | Do not drop a subgroup because its own p-value is above 0.05. Test whether the effect really differs. |
| Trial teams | For patients like these, the data gives no reason to treat only the highest-risk ones. Cases were fewer with the drug at every risk level. |

![Cases by risk score](images/risk_score.png)

## Method

1. **Check the split.** Test the group sizes against 50/50, then compare 23 features known before the drug was given.
2. **Measure the effect three ways.** All three agree.

| Method | Change in pancreatitis | 95% interval | p-value |
|---|---|---|---|
| Simple difference, exact test | -7.8 points | -13.2 to -2.4 | 0.005 |
| Shuffling the arm labels within each hospital | -7.8 points | | 0.006 |
| Adjusted for patient mix | -7.9 points | -13.2 to -2.5 | 0.004 |

3. **Study early stopping.** The trial planned 948 patients and stopped at 602 because the drug was doing well. I **simulated** trials with known answers to see what early looks do. This is the only simulated part of the project.

| Rule, when the drug truly does nothing | False alarms |
|---|---|
| One look at the end, p < 0.05 | 4.7% |
| Three looks, p < 0.05 each time | 10.0% |
| Three looks, strict early limits | 4.7% |

   The trial's p-value of 0.005 also beats the strict limit at 600 patients, which is 0.012. But if the true drop were 5 points, trials that "won" under these rules would report 7.2 points on average.

4. **Test subgroups properly.** Compare the effect between groups, and correct for making seven comparisons. The smallest p-value before correction is 0.19.
5. **Predict risk on unseen patients.** Logistic regression with 10-fold cross-validation, repeated 10 times. Model settings are chosen inside the training part only.

| Model | Log loss (lower is better) | AUC |
|---|---|---|
| Same risk for everyone | 0.389 | 0.50 |
| Arm only | 0.384 | 0.54 |
| Arm and trial risk score | 0.376 | 0.64 |
| Arm and all 23 patient facts | 0.379 | 0.62 |

Using every patient fact did no better than the trial's simple risk score. Adding the score to the arm improves log loss by 0.008 (95% interval: -0.002 to 0.018), which includes zero.

![Balance between arms](images/balance.png)

## Limitations

- **This is one trial of mostly high-risk patients.** 82% had suspected sphincter of Oddi dysfunction, a strong risk factor. A [later trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC4808426) of 449 mostly average-risk patients found no benefit (7.2% with the drug, 4.9% with placebo, p = 0.33).
- **With only 79 cases, subgroup tests are weak.** "No clear difference" does not prove the effect is the same for everyone.
- **The early stopping simulation is simplified.** It uses three fixed looks. The real trial used a different rule for when to look.
- **The risk score was designed by the trial's authors after the trial was planned**, so its results here are exploratory.
- **Side effects are not analysed.** The bleeding column is blank for 575 of 602 patients.
- **The main result is a re-analysis.** It matches the [published paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC3339271). The simulation, shuffle test and prediction model are additions.

## Run it

```bash
pip install -r requirements.txt
python trial.py       # downloads the data (under 5 KB), rebuilds charts and tables (1 to 2 minutes)
python -m pytest      # runs the tests
```

- `trial.py`: all the analysis and charts
- `Clinical_Trial_AB_Test.ipynb`: the same analysis, step by step, with results
- `outputs/`: every table as a CSV file

## Data source and licence

The `indo_rct` table from the [medicaldata](https://github.com/higgi13425/medicaldata) R package, released under the [MIT licence](https://github.com/higgi13425/medicaldata/blob/master/LICENSE.md). It was shared by the trial's authors and has no names or dates. The script downloads one fixed version, so results can be reproduced exactly.

Original study: Elmunzer BJ and others, "A Randomized Trial of Rectal Indomethacin to Prevent Post-ERCP Pancreatitis", New England Journal of Medicine, 2012, 366:1414-1422.
