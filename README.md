# ⚡🏢 AI-Powered Renewable Energy & Green Building

**🔴 Live demo: [Open the dashboard](https://ai-renewable-green-building-wkuj3xyze2v2x25tordned.streamlit.app/)**

An end-to-end Python project that uses **machine learning** to answer one practical question:

> *How much of a building's electricity can solar power cover — and how much more can we save if the building is made "greener"?*

Everything runs with one command, and every result is saved as a chart you can see right here.

---

## 🎯 What this project does (in simple words)

| # | Step | What happens | File |
|---|------|--------------|------|
| 1 | **Get data** | Simulates one year of hourly weather, solar-panel output and building electricity use (or loads your own CSV) | `src/data_generator.py` |
| 2 | **Predict solar power** | An AI model (Random Forest) learns how sunlight, clouds and heat change solar output | `src/solar_forecast.py` |
| 3 | **Predict building energy** | An AI model (Gradient Boosting) learns when and why the building uses electricity | `src/building_energy.py` |
| 4 | **Test fairly** | Every month is predicted by a model that never saw it, and compared with simple baselines | `src/evaluation.py` |
| 5 | **Balance energy & savings** | Compares solar power with demand → money and CO₂ saved | `src/green_optimizer.py` |
| 6 | **Green upgrades** | Tests LED lights, smart thermostat, insulation, cool roof — alone and together | `src/green_optimizer.py` |
| 7 | **Show results** | Draws clear charts into `outputs/` | `src/visualize.py` |

`main.py` runs all of these in order.

---

## 📊 Results

> **Read this first:** the data is **simulated** (we wrote the formulas ourselves), so these results show that the pipeline works. They do **not** show how accurate it would be on a real building. See "Honest notes" below.

### How accurate are the AI models?

Scores are for the whole year, 365 days. Each of the 12 months was predicted by a model that was trained on the *other* months only (6 folds of 2 months).

Because we wrote the simulator, we can also compute the **best possible score**: what a model gets if it knows the exact formula, so only the random noise we added is left. Nothing can beat that line.

![Accuracy vs baselines](outputs/5_accuracy_vs_baselines.png)

| Model | R² (1.0 = perfect) | Average error |
|---|---|---|
| **Solar** — always guess the average | -0.01 | 9.44 kW |
| **Solar** — straight line on sunlight only | 0.9960 | 0.53 kW |
| **Solar** — Random Forest | **0.9961** | **0.53 kW** |
| **Solar** — best possible on this data | 0.9966 | 0.50 kW |
| **Building** — always guess the average | -0.04 | 12.70 kW |
| **Building** — average for each hour of the week | 0.724 | 5.76 kW |
| **Building** — straight line on schedule + temperature | 0.870 | 4.33 kW |
| **Building** — Gradient Boosting | **0.989** | **1.25 kW** |
| **Building** — best possible on this data | 0.990 | 1.20 kW |

**How to read this:**
- **Solar: the AI adds almost nothing here.** A straight line through the amount of sunlight scores 0.9960, the Random Forest 0.9961, and the ceiling is 0.9966. In the simulator, output is sunlight times a constant, so there is little to learn. Real panels are messier (shading, dirt, inverter limits, aging), which is where a model could earn its keep.
- **Building: the AI does add real value.** The best simple baseline reaches 0.870 and Gradient Boosting reaches 0.989, within 0.001 of the ceiling. It learns that air conditioning only matters in office hours, an interaction a straight line cannot express. That interaction is a rule *we* wrote into the simulator, so this shows the model can find such patterns, not that real buildings follow it.
- **R² depends on the test window.** The same kinds of model scored 0.993 (solar) and 0.977 (building) in an earlier version of this README that tested only the last 73 days (Oct to Dec). R² divides by how much the data varies, and the data varies less in autumn than over the whole year (building power: standard deviation 10.1 kW in Oct to Dec vs 15.2 kW for the year), while the random noise stays the same. Compare a score to the best possible score for the same window, not to other R² values.

### What does the building model rely on?

![Building energy](outputs/2_building_energy.png)

The weekly schedule (hour of day, weekday, office hours) accounts for **89%** of the model's accuracy, temperature (air conditioning) **10%**, and sunlight through windows **1%**. These three schedule inputs describe the same thing, so they are judged together. Judged one at a time, each looks unimportant because the model can read the schedule from the others. Note that `office_hours` is a Monday–Friday 8–18 flag, **not measured occupancy**.

### Solar power: AI prediction vs reality
One week, predicted by a model that never saw that month.

![Solar forecast](outputs/1_solar_forecast.png)

### An average day: solar vs building demand
Solar peaks at noon but never fully covers the building. At night solar is zero, so the grid supplies everything.

![Daily balance](outputs/3_daily_energy_balance.png)

### Energy balance, whole year (365 days, 50 kW solar plant, 1 building)

| | From AI forecasts | From actual (simulated) data |
|---|---|---|
| Building demand | 211,155 kWh | 211,200 kWh |
| Covered by solar | 72,070 kWh (**34.1%**) | 71,972 kWh (**34.1%**) |
| Bought from grid | 139,084 kWh | 139,228 kWh |
| Money saved by solar | ₹576,564 | ₹575,775 |
| CO₂ avoided | 51,170 kg | 51,100 kg |

The forecasts and the actual data agree to within 0.2%, so the forecast errors cancel out over a year. Surplus solar (about 3,700 kWh) is not credited: the calculation assumes no export payment and no battery.

### Green upgrades: what if the building becomes greener?

![Green upgrades](outputs/4_green_upgrades.png)

| Scenario | Energy cut | Grid kWh | Solar share | If savings are ×0.5 / ×1.5 |
|---|---|---|---|---|
| Current building | 0% | 139,084 | 34.1% | 34.1% / 34.1% |
| LED lighting | 8% | 123,129 | 36.6% | 35.3% / 38.0% |
| Smart AI thermostat | 12% | 115,200 | 38.0% | 36.0% / 40.3% |
| Better insulation | 10% | 119,159 | 37.3% | 35.6% / 39.1% |
| Cool reflective roof | 5% | 129,097 | 35.6% | 34.9% / 36.5% |
| **All upgrades** | **30.8%** | **79,107** | **45.9%** | **39.7% / 52.0%** |

**These are assumptions, not predictions.** The percentage each upgrade saves is typed into `src/green_optimizer.py`. The AI models were never trained on a building before and after an upgrade, so they cannot say how much an upgrade really saves. What the project computes is *given* these savings, how much more of the remaining demand solar covers. The last column and the whiskers on the chart show how much the answer moves if every assumed saving is half or 1.5 times as large: for all upgrades, between about 40% and 52%.

---

## 🖥️ Interactive dashboard

```bash
python main.py            # creates outputs/hourly_forecasts.csv (needed by the dashboard)
streamlit run app.py
```

Move the sliders (plant size, electricity price, CO₂ factor, upgrade savings) and watch the
solar share, savings and CO₂ change. Live demo: [Open the dashboard](https://ai-renewable-green-building-wkuj3xyze2v2x25tordned.streamlit.app/).

## 🚀 How to run it yourself

```bash
# 1. Get the code
git clone https://github.com/punithakandra/ai-renewable-green-building.git
cd ai-renewable-green-building

# 2. Install the libraries
pip install -r requirements.txt

# 3. Run the project
python main.py
```

You will see each step printed in the terminal, and charts appear in the `outputs/` folder.

### Use your own data

```bash
python main.py --data my_building.csv
```

The CSV needs one row per hour and these columns:

| Column | Meaning |
|---|---|
| `time` | timestamp, e.g. `2025-03-01 14:00` |
| `temperature_c` | outdoor air temperature (°C) |
| `cloud_cover` | 0 (clear) to 1 (overcast) |
| `irradiance_wm2` | sunlight on the panels (W/m²) |
| `solar_kw` | measured solar plant output (kW) |
| `building_kw` | measured building electricity use (kW) |
| `office_hours` *(optional)* | 1 during working hours, else 0. If missing, Monday–Friday 8–18 is assumed. Use real occupancy if you have it. |

You need at least 6 calendar months of data. On real data there is no "best possible" line, so judge the models against the baselines. If the Random Forest does not clearly beat the straight line on sunlight, the simple model is the better choice.

---

## 🧠 How it works (step by step)

**Step 1 – Data.** Weather has a daily rhythm (sun rises and sets), a yearly rhythm (summer vs winter) and randomness (clouds). We simulate this so the project works without any private data. Solar panels produce less when they are very hot, and buildings use more cooling on hot days and during office hours. A little random noise is added to both outputs.

**Step 2 – Solar AI.** A *Random Forest* is a group of many decision trees that vote. We give it hour, temperature, cloud cover and sunlight, and it learns to predict solar kW.

**Step 3 – Building AI.** A *Gradient Boosting* model learns the building's electricity use from the hour, weekday, office-hours flag, temperature and sunlight.

**Step 4 – Fair testing.** Hourly data from neighbouring hours looks almost identical, so shuffling hours into train and test sets would let a model "peek". Instead, whole months are held out: the model predicts each month after training on the other ones. Results are put next to simple baselines and, for simulated data, the best possible score.

**Step 5 – Energy balance.** For every hour: `solar used = min(solar generated, building demand)`. Anything above that is surplus; anything below is bought from the grid. Savings use ₹8/kWh and 0.71 kg CO₂/kWh (editable in `src/green_optimizer.py`).

**Step 6 – Upgrades.** Each upgrade reduces demand by an assumed percentage. We re-run the balance to see how much more of the (now smaller) demand solar can cover.

---

## ⚠️ Honest notes

- **The data is simulated.** High scores mean the pipeline works and the models can learn the patterns in the simulator. Real data is noisier, has faults and gaps, and the real accuracy is unknown. This is why the project can now load your own CSV.
- **Solar ML is not needed on this data.** The straight-line baseline is as good. Do not read the 0.996 as skill.
- **Upgrade savings are assumptions** (8%, 12%, 10%, 5%), not measured values and not learned by the AI. Combining them by multiplying assumes they do not overlap, which real upgrades (insulation and a cool roof both reduce cooling) usually do.
- **`office_hours` is a schedule flag**, not occupancy.
- **Prices and CO₂ factor are assumptions:** ₹8/kWh is treated as the avoided grid price and 0.71 kg/kWh as the grid emissions. No export revenue, battery, demand charges or panel cost is included, so this is **not a payback calculation**.
- **Forecast inputs:** the models are given the weather that actually happened. A real forecasting system would use forecast weather, which is less accurate, so expect lower accuracy.

## 🔧 Make it your own

- **Use real data:** `python main.py --data your.csv` (see above).
- **Change prices / region:** edit `GRID_PRICE_PER_KWH` and `GRID_CO2_KG_PER_KWH` in `src/green_optimizer.py`.
- **Change the upgrade savings:** edit `UPGRADES` in `src/green_optimizer.py`.
- **Bigger solar plant:** change `panel_kw` in `add_solar_output`.
- **Try other models:** edit `get_models()` in `src/solar_forecast.py` / `src/building_energy.py` (e.g. XGBoost, LSTM). Baselines stay in the table so you can see whether a new model really helps.

## 📁 Project structure

```
ai-renewable-green-building/
├── app.py                  # Streamlit dashboard (streamlit run app.py)
├── main.py                 # run everything (python main.py [--data file.csv])
├── requirements.txt
├── src/
│   ├── data_generator.py   # Step 1: simulated year, or load_csv for your data
│   ├── solar_forecast.py   # Step 2
│   ├── building_energy.py  # Step 3
│   ├── evaluation.py       # Step 4: month-blocked testing, baselines, importance
│   ├── green_optimizer.py  # Steps 5 & 6
│   └── visualize.py        # charts
└── outputs/                # charts + scores (shown above)
```

## 📜 License
MIT – free to use and learn from.
