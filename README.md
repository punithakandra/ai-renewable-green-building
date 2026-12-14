# ⚡🏢 AI-Powered Renewable Energy & Green Building

An end-to-end Python project that uses **machine learning** to answer one practical question:

> *How much of a building's electricity can solar power cover — and how much more can we save if the building is made "greener"?*

Everything runs with one command, and every result is saved as a chart you can see right here.

---

## 🎯 What this project does (in simple words)

| # | Step | What happens | File |
|---|------|--------------|------|
| 1 | **Create data** | Simulates one year of hourly weather, solar-panel output and building electricity use | `src/data_generator.py` |
| 2 | **Predict solar power** | An AI model (Random Forest) learns how sunlight, clouds and heat change solar output | `src/solar_forecast.py` |
| 3 | **Predict building energy** | An AI model (Gradient Boosting) learns when and why the building uses electricity | `src/building_energy.py` |
| 4 | **Balance energy & savings** | Compares predicted solar power with predicted demand → money and CO₂ saved | `src/green_optimizer.py` |
| 5 | **Green upgrades** | Tests LED lights, smart thermostat, insulation, cool roof — alone and together | `src/green_optimizer.py` |
| 6 | **Show results** | Draws clear charts into `outputs/` | `src/visualize.py` |

`main.py` runs all of these in order.

---

## 📊 Results

> Results below come from the real run of this project (73-day test period, 50 kW solar plant, 1 building).

### Headline numbers

| Metric | Result |
|---|---|
| Solar AI accuracy (R²) | **0.993** (average error 0.53 kW) |
| Building AI accuracy (R²) | **0.977** (average error 1.22 kW) |
| Building demand (73 days) | 34,142 kWh |
| Covered by solar | 10,858 kWh (**31.8%**) |
| Money saved by solar | **₹86,864** |
| CO₂ avoided | **7,709 kg** |
| Solar share after **all** green upgrades | **43.2%** (up from 31.8%) |

### 1️⃣ Solar power: AI prediction vs reality
The dashed line (AI) follows the real solar output almost perfectly.

![Solar forecast](outputs/1_solar_forecast.png)

### 2️⃣ Building energy: what drives it?
Left: AI prediction vs reality. Right: the biggest reason for energy use is **occupancy** (office hours), then **temperature** (air conditioning).

![Building energy](outputs/2_building_energy.png)

### 3️⃣ An average day: solar vs building demand
Solar peaks at noon but never fully covers the building. At night solar is zero, so the grid supplies everything.

![Daily balance](outputs/3_daily_energy_balance.png)

### 4️⃣ Green upgrades: what if the building becomes greener?
Each upgrade helps; together they raise the solar share from **31.8% → 43.2%** and save **9,863 kWh** of grid electricity in 73 days.

![Green upgrades](outputs/4_green_upgrades.png)

| Scenario | Energy cut | Grid kWh | Solar share |
|---|---|---|---|
| Current building | 0% | 23,284 | 31.8% |
| LED lighting | 8% | 20,678 | 34.2% |
| Smart AI thermostat | 12% | 19,380 | 35.5% |
| Better insulation | 10% | 20,028 | 34.8% |
| Cool reflective roof | 5% | 21,654 | 33.2% |
| **All upgrades** | **30.8%** | **13,421** | **43.2%** |

---

## 🚀 How to run it yourself

```bash
# 1. Get the code
git clone https://github.com/<punithakandra>/ai-renewable-green-building.git
cd ai-renewable-green-building

# 2. Install the libraries
pip install -r requirements.txt

# 3. Run the project
python main.py
```

You will see each step printed in the terminal, and charts appear in the `outputs/` folder.

---

## 🧠 How it works (step by step)

**Step 1 – Data.** Weather has a daily rhythm (sun rises and sets), a yearly rhythm (summer vs winter) and randomness (clouds). We simulate this so the project works without any private data. Solar panels produce less when they are very hot, and buildings use more cooling on hot days and during office hours.

**Step 2 – Solar AI.** A *Random Forest* is a group of many decision trees that vote. We give it hour, day of year, temperature, cloud cover and sunlight, and it learns to predict solar kW. We train on the first 80% of the year and test on the last 20% — data the model has never seen.

**Step 3 – Building AI.** A *Gradient Boosting* model learns the building's electricity use from time, temperature, sunlight and occupancy. It also tells us which factors matter most.

**Step 4 – Energy balance.** For every hour: `solar used = min(solar generated, building demand)`. Anything above that is surplus; anything below is bought from the grid. Savings use ₹8/kWh and 0.71 kg CO₂/kWh (editable in `src/green_optimizer.py`).

**Step 5 – Upgrades.** Each upgrade reduces demand by a fixed percentage. We re-run the balance to see how much more of the (now smaller) demand solar can cover.

---

## 🔧 Make it your own

- **Use real data:** replace the functions in `src/data_generator.py` with `pd.read_csv(...)` of your own weather/meter data, keeping the same column names.
- **Change prices / region:** edit `GRID_PRICE_PER_KWH` and `GRID_CO2_KG_PER_KWH` in `src/green_optimizer.py`.
- **Bigger solar plant:** change `panel_kw` in `add_solar_output`.
- **Try other models:** swap the models in `solar_forecast.py` / `building_energy.py` (e.g. XGBoost, LSTM).

## ⚠️ Honest note

The data is **simulated**, so the high accuracy shows that the pipeline works, not that it will be this accurate on a real building. Real data is noisier. Upgrade savings percentages are typical assumptions, not measured values.

## 📁 Project structure

```
ai-renewable-green-building/
├── main.py                 # run everything
├── requirements.txt
├── src/
│   ├── data_generator.py   # Step 1
│   ├── solar_forecast.py   # Step 2
│   ├── building_energy.py  # Step 3
│   ├── green_optimizer.py  # Steps 4 & 5
│   └── visualize.py        # charts
└── outputs/                # charts + results (shown above)
```

## 📜 License
MIT – free to use and learn from.
