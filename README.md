# Foundation models on M5: beyond the leaderboard

**When does a zero-shot forecasting foundation model beat a simple baseline on retail demand, and how sure can we be?**

One Jupyter notebook tests two time-series foundation models, Chronos-3 (Amazon) and TimesFM 3.0 (Google), against two simple baselines on a year of Walmart sales. A benchmark scores M5 on a single 28-day window; this project looks at the same data across levels, months and error bars.

![Graphical abstract: the four steps of the analysis and the five findings](figures/0_graphical_abstract.png)

## What the notebook does

| Step | What |
|---|---|
| Data | Walmart M5 daily unit sales, 2011–2016, at three levels: 3,000 products (item × store), 10 stores, company total |
| Models | Chronos-3-small and TimesFM 3.0, zero-shot, each seeing only a series' own history |
| Baselines | seasonal naive (last week repeated) and weekday quantiles (same weekday over the last 8 weeks) |
| Backtest | 13 back-to-back 28-day windows, June 2015 to June 2016; the last is the official M5 test month |
| Score | WQL skill, 80% interval coverage, 95% bootstrap over series and windows, a fill-rate vs leftover-stock test |

M5 is only the example. The method fits any hierarchy of series, such as meters → grid or pages → sites: replace the one data cell and run the rest as is (notebook, section 8).

## Results

1. **Where:** the gain grows with volume. Against weekday quantiles, Chronos-3 improves WQL by 11.8% for single products, 30.3% for stores and 36.5% for the total (TimesFM: 10.7%, 28.3%, 32.6%).
2. **When:** one month is an anecdote. Chronos-3's total-level skill over seasonal naive ranges from 29% to 67% across the 13 months, and the official M5 month alone reverses the ranking of the two models.
3. **Which:** Chronos-3 has the lower WQL at every level, clearly so at product and total level; TimesFM has the better-calibrated intervals (its 80% intervals hold 80% of store-level actuals, Chronos-3's hold 86%).
4. **How sure:** resampling only series would name Chronos-3 the winner at store level. Resampling the months as well shows a tie.
5. **So what:** at an 80% fill rate, both models need about a quarter less leftover stock than weekday quantiles.

Figures and tables for each finding are in [the notebook](m5_beyond_the_leaderboard.ipynb); every number is in [`results/`](results/).

## Requirements

- Python 3.12 and the packages in [`requirements.txt`](requirements.txt): `datasetsforecast` and `statsforecast` (Nixtla) for the data and the baselines, `chronos-forecasting` (Amazon) and `timesfm` (Google) for the models, plus pandas, matplotlib and Jupyter.
- Internet on the first run: the notebook downloads M5 (about 0.5 GB unpacked) and both models' weights from Hugging Face.
- About 45 minutes for the first run on an Apple M5 laptop. Forecasts are then cached in `cache/`, and later runs take about a minute.
- No GPU needed. A CUDA GPU is used automatically; on Apple silicon TimesFM uses the GPU through MLX, and Chronos-3 runs on the CPU.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
caffeinate -i .venv/bin/jupyter lab m5_beyond_the_leaderboard.ipynb   # caffeinate keeps a Mac awake; drop it elsewhere
```

## Caveats

- **Zero-shot and univariate on purpose.** No prices, events or other series, so the results show what pretraining alone adds.
- **Not comparable with the M5 leaderboard,** which used different metrics (WRMSSE, WSPL) over 12 levels.
- **Seasonal-naive intervals are too wide** (statsforecast assumes normal errors), which flatters skill against it. Weekday quantiles is the stricter reference.
- **Training-data leakage:** both model cards say the fev-bench datasets, which include M5, were excluded from training. This was not verified here.
- **Products launched during the test year are left out** of the product sample.

## Licences

- Code: Apache-2.0 ([LICENSE](LICENSE)). The repository contains no data or model weights.
- TimesFM 3.0 weights: non-commercial use only. Chronos-3: Apache-2.0. M5 data: research use.

## Files

```
m5_beyond_the_leaderboard.ipynb   the analysis, with all outputs
figures/                          the graphical abstract and the five finding figures
results/                          every number behind the figures, as CSV
requirements.txt                  dependencies, with the versions it was tested on
```
