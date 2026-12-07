# From Weather to Dollars: Electricity Load Forecasting for a Utility Trading Desk

Hourly electricity demand forecasting for a US utility, built for a team forecasting competition: a day-ahead model that forecasts every day of 2005 using only information available the evening before, a year-ahead planning model for 2006, and a procurement analysis that turns forecast errors into dollars and a buying rule.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oliviacai210/electricity-load-forecasting/blob/main/notebooks/load_forecasting_competition.ipynb)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-gradient%20boosting-brightgreen)
![statsmodels](https://img.shields.io/badge/statsmodels-SARIMAX-orange)

*DSO 522 Applied Time Series Forecasting, USC Marshall MSBA (Fall 2026). Team: Sri Vaishnavi Arza, Supraja Sridharan, Olivia Cai, Brinda Swayamprakasam.*

---

## Executive summary

A utility buys most of tomorrow's electricity today, in the day-ahead market, and settles any miss at real-time prices that can spike to $1,000/MWh on a hot afternoon. Every forecast error costs money, and the same percentage error can cost 30 times more in one hour than in another.

We built a **regression + LightGBM ensemble** that forecasts tomorrow's 24 hourly loads, refit every day on data through yesterday only:

| 2005 day-ahead backtest | Our model | Utility's benchmark (same hour last week) |
|---|---|---|
| Hourly load error, MAPE (Goal 1) | **3.46%** | 13.41% |
| Daily peak error, MAPE (Goal 2) | **4.26%** | 13.51% |
| Peak-hour error (Goal 3) | **1.28 h** | 3.17 h |
| Procurement cost vs. a perfect forecast (Goal 7) | **$11.8M** | $32.3M |

That is **$20.5M saved** in 2005 against the utility's current method, better in all 12 months, and statistically significant (Diebold-Mariano p < 0.001). Every modeling choice was locked on a 2004 validation year before 2005 was scored.

Three findings drive the recommendations:

1. **Heat build-up matters as much as today's temperature.** Adding the previous hours' and day's temperatures (the "recency effect") cut validation error from 7.7% to 5.8%, the single biggest modeling gain.
2. **The money is concentrated.** 59% of the extra cost falls in hot afternoons, only 17% of hours. The costly mistake is under-forecasting a summer peak and buying the shortfall at spiking real-time prices.
3. **The utility should not buy exactly its forecast.** On summer afternoons a shortfall costs about twice as much per MWh as a surplus ($25 vs. $13), so buying ~4% above the forecast in those hours cut 2005 extra cost from $11.8M to $10.0M (**$1.8M more saved**).

For 2006 planning, the annual model scored 2.7% to 3.6% hourly error in two practice runs set up exactly like the real task (benchmark: 15% to 16%).

## The business problem

The competition puts the team on the load forecasting and energy procurement desk of a US utility serving one metropolitan area (undisclosed). The desk has two jobs:

- **Operations:** every evening, forecast tomorrow's hourly demand, its peak, and the hour of the peak. The utility buys tomorrow's energy based on these numbers.
- **Planning:** forecast next year's hourly demand, for budgeting, contracts and making sure there is capacity for the peaks.

Peaks and their timing matter on their own: a sharp 6 PM peak may require starting an expensive peaking plant or calling a demand-response event, and both decisions are made the day before.

### Eight scored goals

| Goal | What we forecast | Metric | Leaderboard weight |
|---|---|---|---|
| 1 | 2005 hourly load, one day at a time (8,760 values) | MAPE | 20% |
| 2 | 2005 daily peak load (365) | MAPE | 10% |
| 3 | 2005 daily peak hour (365) | MAE in hours | 10% |
| 4 | 2006 hourly load, the whole year at once (8,760) | MAPE | 30% |
| 5 | 2006 daily peak load (365) | MAPE | 10% |
| 6 | 2006 daily peak hour (365) | MAE in hours | 10% |
| 7 | 2005 procurement savings vs. benchmark | $ saved | 5% |
| 8 | 2006 procurement savings vs. benchmark | $ saved | 5% |

### The rules that shape everything

- **Strict information cutoff for 2005.** The forecast for day D may use only actual load, temperature and prices through day D-1, the temperature forecast for day D (issued the morning before), and the calendar. One violation disqualifies the team from four goals, so the notebook must produce all 365 forecasts in date order and make the cutoff visible.
- **2006 is scored blind.** Planning forecasts may use everything through 2005 plus the actual 2006 temperatures, but no 2006 load or prices.
- **Dual-price settlement.** A shortfall is bought at the higher of the day-ahead and real-time prices plus a $5/MWh fee; a surplus is sold back at the lower price minus $5. Under-forecasting a hot afternoon is far more expensive than over-forecasting a quiet night.

## Data

Hourly data for 2002 to 2006 from the [course data repository](https://github.com/robertasgabrys/ForecastingData), included in [`data/`](data/):

| File | Contents |
|---|---|
| `Competition_Data_2002-2005_Load_and_2002-2006_Temperature.xlsx` | Hourly load (kWh) for 2002 to 2005 and hourly temperatures (°F) for 2002 to 2006 |
| `Day_Ahead_Temperature_Forecasts_2002-2005.csv` | The temperature forecast for each hour, issued the morning before |
| `Historical_Market_Prices_2002-2005.csv` | Hourly day-ahead and real-time prices ($/MWh) |

![What drives demand](figures/demand_drivers.png)

Load is strongly non-linear in temperature (a mild heating branch on the left, a much steeper cooling branch on the right) and grows about 5% a year. The day-ahead temperature forecast misses by 1.76 °F on average, which is the main reason a day-ahead forecast is less accurate than one run with the weather that actually happened.

## Industry research: how utilities actually forecast load

Before modeling, we compared our plan with forecasting competitions (GEFCom 2012, 2014, 2017 and M5), what grid operators and their software vendors run, and recent benchmark studies. The short version: the standard is a well-specified weather regression, upgraded with lagged temperatures and combined with a machine learning model.

| Industry practice | What it says | How we used it |
|---|---|---|
| **Tao Hong's "vanilla" regression** | Temperature polynomials interacted with hour, weekday and month. The benchmark in GEFCom 2012, 2014 and 2017. | The base of our MLR |
| **Recency effect** | Demand depends on the temperatures of the preceding hours, not just the current one. Adding lagged and moving-average temperatures beat the benchmark by 12% to 15%. | Lagged hourly temperatures and previous-day averages |
| **Gradient boosting in competitions** | GBMs and additive models win competitions. In the M5, all 50 top methods were ML-based and LightGBM was the most used. Itron calls regression "the workhorse" and neural nets a short-term complement. | LightGBM as a second model |
| **Combining forecasts** | On GEFCom2014 data, averaging four "sister" forecasts beat each one by 2% to 10%. EDF also aggregates expert forecasts. | 70/30 and 50/50 ensembles |
| **One model per time slot** | EDF runs 48 half-hourly models; Monash models each half-hour separately. | The hour-slice SARIMAX in the ARIMA study |
| **ARIMA as "regression with ARIMA errors"** | Pure ARIMA is rarely the main model for hourly load. Weather and calendar terms do the work, ARIMA mops up leftover autocorrelation. | Daily ARIMAX benchmark and the error-correction tests |
| **Monte Carlo peak timing** | Coincident-peak tools simulate load scenarios to estimate the probability that each hour is the peak. | Median-of-simulations peak hour |
| **Cost-based buying** | Error costs are neither symmetric nor quadratic; the cost-minimizing purchase is a quantile set by the over/under cost ratio, not the mean. | The summer-afternoon purchase margin |
| **Rigorous comparison** | Price-forecasting guidelines call for statistical tests of whether one model really beats another. | Diebold-Mariano tests and block bootstrap intervals |

The research also flagged the gaps we did not close: humidity as an extra weather input, and weather-scenario simulation for the 2006 range.

## Approach

### Part A: the day-ahead engine (Goals 1 to 3, 7)

`forecast_day(target, known, state)` is the only place a 2005 forecast is made. It receives rows dated **strictly before** the target day, plus the target day's calendar and temperature forecast; the target day's load, actual temperature and prices are set to NaN before the call so they cannot be used even by accident. After each forecast is stored, the day is "revealed" and added to training. The regression is effectively refit every day (incremental normal equations), LightGBM every 14 days, and a ledger records for every target date exactly which data the model saw.

The model ladder on the 2004 validation year, run with exactly the same day-by-day protocol:

| Step | 2004 hourly MAPE |
|---|---|
| Benchmark: same hour last week (the utility's method) | 15.5% |
| Benchmark: same hour yesterday | 9.3% |
| MLR 1: vanilla regression (weather + calendar) | 7.7% |
| MLR 2: + past hours' and days' temperatures (recency) | 5.8% |
| MLR 3: + yesterday's and last week's load | 5.0% |
| MLR 4: + trained on forecast temperatures | 4.0% |
| **Final: 0.7 × MLR 4 + 0.3 × LightGBM** | **3.8%** |

Training on the *forecast* temperatures (the input the model actually gets) was a large gain: the regression learns a shrunken response to a noisy forecast instead of over-reacting to forecast error. LightGBM (target: log load minus log load at the same hour yesterday) is weaker alone at 4.6%, but its errors only partly overlap with the regression's, so the blend wins.

![Hottest week of 2005](figures/hottest_week_forecast.png)

### Part B: the annual planning model (Goals 4 to 6, 8)

With no 2006 load to lean on, the planning model is driven by the 2006 temperatures, the calendar and a growth trend: a 50/50 blend of the recency regression and a detrended LightGBM, trained on actual temperatures. It was validated with two practice runs built exactly like the real task (train through 2003 and forecast 2004; train through 2004 and forecast 2005):

| Practice run | Benchmark (same hour, 52 weeks earlier) | Our annual model |
|---|---|---|
| Forecast 2004 | 16.44% | **3.62%** |
| Forecast 2005 | 15.38% | **2.74%** |

### What we tried, and what we kept

Every idea was tested on 2004 (or both practice runs for Part B) and kept only if it improved the target metric by more than noise (Diebold-Mariano test). 2005 was looked at only after the decision.

| Experiment | Result | Decision |
|---|---|---|
| End-to-end leakage test: scramble all data from a cutoff onward, rerun, require identical earlier forecasts | Passed | Built into the pipeline |
| Holiday, bridge-day and Christmas-week flags | Hourly MAPE unchanged (3.830% both ways, p ≈ 0.97) | Not kept |
| Hot-day bias correction | No hot-day bias to fix; expensive misses come from scatter, not bias | Not needed |
| Direct daily-peak model | 5.8% vs. 4.3% peak MAPE for the max of the hourly forecast | Not kept |
| Peak hour as the median of simulated days (not the argmax) | Peak-hour error 1.17 h → 1.07 h on 2004 | **Kept** for Goals 3 and 6 |
| Regression with ARIMA errors (daily) | 8.76%: a big step over naive, well behind the hourly models | Benchmark only |
| Ensemble weights by hour block and season | 3.836% vs. 3.830% for one global weight | Not kept |
| Remove 2004 hurricane outage days from annual training | 2005 practice run: 2.92% → 2.74% hourly, 3.32% → 3.02% peak | **Kept** |
| Growth rule (flat, damped, linear, accelerated) | Linear lowest in both practice runs | **Kept linear** (~5%/yr) |

The hurricane finding came from error analysis: the worst 2004 forecast days (13 to 14 Aug, 5 to 7 Sep, 26 to 27 Sep) line up with Hurricanes Charley, Frances and Jeanne, when load fell by up to half at normal temperatures. A weather model cannot forecast an outage, so for planning those days are noise.

![Median peak hour](figures/median_peak_hour.png)

*Why a median: peak hour is scored by absolute error, and the median minimizes expected absolute error. On days with two near-equal humps, the argmax jumps between them.*

## Answering the business questions

**1. What drives this utility's demand?** Temperature (a steep cooling response, a weaker heating response), heat that builds up over the previous day, the weekday/holiday × hour pattern, and ~5% annual growth. In the day-ahead model, recent load and recent temperatures carry the most signal:

![Feature importance](figures/feature_importance.png)

**2. How accurate is tomorrow's forecast, and does it hold up when it matters?** 3.46% hourly error in 2005, better than the benchmark in all 12 months (2.8% to 4.6% each month). Most of the extra cost lands between noon and 9 PM:

![Monthly accuracy and cost by hour](figures/monthly_mape_and_cost_by_hour.png)

On the most extreme days of 2005:

| 10 most extreme days | Our model | Benchmark |
|---|---|---|
| Hottest (mid-August, up to 92 °F) | **2.5%** | 8.9% |
| Coldest (includes the Jan 24 annual peak) | **3.6%** | 24.5% |
| Highest peak (late-July heat wave) | **2.7%** | 8.3% |

**3. Where is the money lost?** In 2005, our extra cost versus a perfect forecast was $11.8M (benchmark: $32.3M). 19 days (5% of the year) carried 41% of it, almost all July and August days where the peak came in above forecast and met a real-time price spike.

![Cost by hour and temperature](figures/cost_heatmap_hour_temperature.png)

**4. Should the utility buy exactly its forecast?** No, not on summer afternoons. Using 2004 prices only:

| | Summer afternoons (Jun to Sep, noon to 9 PM) | All other hours |
|---|---|---|
| Average penalty per MWh, short vs. long | $25 vs. $13 | $9 vs. $10 |
| Cost-minimizing purchase | ~67th percentile of the load forecast → buy ~4% above | ~median → buy the forecast |

The margin was chosen on 2004, then confirmed on 2005: extra cost fell from $11.8M to $10.0M for only +0.09 points of MAPE. We kept the *submitted* Goal 1 forecast unbiased (MAPE carries 20% of the score vs. 5% for cost) and presented the margin as the desk's buying rule. **Forecast for accuracy, buy for cost.**

**5. What should the 2006 plan expect?** About 3% hourly error (2.7% to 3.6% in the practice runs) and 3.0% to 3.3% peak error, if growth stays near 5% a year. Forecast 2006 energy is 13,205 GWh with an annual peak of 3,293 MW. The main risk is the level of the whole year: each point of growth error moves 2006 energy by ~0.5% (~1% by December), so we recommended re-leveling the plan against actual load every quarter.

![2006 forecast with uncertainty](figures/forecast_2006_uncertainty.png)

**6. Are the gains real?** Yes. Against the week-ago benchmark, the 2005 MAPE gap is -9.9 points (block bootstrap 95% CI -11.0 to -7.8, DM p < 0.001). The ensemble also beats each of its own members: MLR 4 alone by 0.23 points and LightGBM alone by 0.52 points, both significant.

## Second opinion: a full ARIMA / SARIMA / SARIMAX study (my section)

The course toolkit raises two questions the main pipeline did not answer: **is anything left in our forecast errors that a time-series model could use**, and **how well does the ARIMA family do on its own?** I built Part 3 of the notebook (Sections 28 to 29) to answer both under the same day-ahead rules.

**Residual diagnostics of the team ensemble.** Ljung-Box tests, ACF/PACF and bias by hour and temperature. The within-day correlation is large (lag-1 ACF ~0.93, an AR(2) signature from the temperature-forecast miss persisting through the afternoon), but cross-day carryover is small (daily lag-1 ACF 0.09). Prediction: ARIMA can add at most a small correction. The diagnostics also found a slight evening under-forecast (~1% at HE20 to HE24) and fat tails (excess kurtosis 1.7).

![Residual diagnostics](figures/residual_diagnostics.png)

**Box-Jenkins workflow.** ADF and KPSS tests on three training windows (log load in levels fails, one seasonal difference at lag 24 passes, an extra difference over-differences), order identification from ACF/PACF, and candidate orders compared on AIC, BIC and residual whiteness. The hour-slice design's chosen SARIMAX(2,0,1)(0,1,1)7 has genuinely white residuals.

**A 14-model rolling backtest on 2004**, every engine refit on a window ending the day before the target, with a Kalman-filter state update after each forecast and its own leakage ledger:

![ARIMA leaderboard](figures/arima_leaderboard.png)

- **No ARIMA model beats the team ensemble.** Best standalone: a 24 hour-slice SARIMAX with temperature, calendar and yesterday's load (B3) at 4.83% vs. 3.83%.
- **Lagged demand is the biggest single ingredient** (6.60% → 4.83%). Temperature helps only on the daily-index design; in hourly models the ARMA terms soak up the temperature signal because maximum likelihood rewards the 1-hour-ahead fit, not the 24-hour-ahead forecast we are scored on.
- **Each SARIMAX anchored on a seasonal lag (yesterday, last week, last year) beats the seasonal naive forecast with the same anchor** by 35% to 53%.
- **Error correction on top of the ensemble does not help**, exactly as the diagnostics predicted.
- **A 15% blend of B3 gives a small hourly gain** (2005: 3.465% → 3.434%, DM p = 0.048) but slightly hurts peak MAPE and savings and adds a 12-minute model run per forecast, so I recommended keeping the submitted forecast. The blend passed the same scramble-based leakage test.

I also presented the 2006 expectations, where the money goes, and the buying rule (slides 7 to 9) in the final presentation.

## Recommendations

1. **Day-ahead buying:** switch to the blended model, refit every day. 3.5% hourly error vs. 13.4% today, and $20.5M saved in 2005.
2. **Bid ~4% above the forecast on summer afternoons** (noon to 9 PM, June to September), when shortfalls are expensive: about $1.8M more saved in 2005.
3. **2006 plan:** use the annual model, expect ~3% error, and watch whether growth stays near 5% a year.

## Repository structure

```
electricity-load-forecasting/
├── notebooks/
│   └── load_forecasting_competition.ipynb   # full pipeline, executed with outputs
├── data/                                    # competition data (load, temperatures, forecasts, prices)
├── figures/                                 # charts used in this README, exported from the notebook
├── submission/
│   └── SubmissionTemplate_final.xlsx        # submitted forecasts for all six goals
├── presentation/
│   ├── Team_Deck.pdf                        # 10-minute executive presentation
│   └── Team_Deck.pptx
└── requirements.txt
```

Notebook map: Sections 1 to 7 build and evaluate the main pipeline; Sections 8 to 27 cover the experiments, final forecasts (Section 18) and presentation evidence; Sections 28 and 29 are the residual diagnostics and ARIMA study.

## How to run

Use the **Open in Colab** badge above and choose *Runtime > Run all*. When the repository's `data/` folder is not available (as in Colab), the notebook reads the same files from the course data repository on GitHub.

To run locally:

```bash
git clone https://github.com/oliviacai210/electricity-load-forecasting.git
cd electricity-load-forecasting
pip install -r requirements.txt
jupyter notebook notebooks/load_forecasting_competition.ipynb
```

No GPU is needed. The slow step is the rolling ARIMA backtest in Section 29.5 (about 45 minutes).

## Team

Sri Vaishnavi Arza, Supraja Sridharan, Olivia Cai and Brinda Swayamprakasam. Olivia Cai built the residual diagnostics and ARIMA family study (notebook Part 3, Sections 28 to 29).

## References

- Hong, T. (2010). *Short Term Electric Load Forecasting.* PhD dissertation, North Carolina State University (the "vanilla" benchmark model).
- Wang, P., Liu, B., & Hong, T. (2016). Electric load forecasting with recency effect: A big data approach. *International Journal of Forecasting*, 32(3), 585-597.
- Hong, T., Pinson, P., Fan, S., Zareipour, H., Troccoli, A., & Hyndman, R. J. (2016). Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond. *International Journal of Forecasting*, 32(3), 896-913.
- Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed.), OTexts (dynamic regression with ARIMA errors).
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
