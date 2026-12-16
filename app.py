"""Streamlit dashboard: how much of a building can solar cover, and what do upgrades change?

Run:  streamlit run app.py     (run `python main.py` first to create the files in outputs/)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.green_optimizer import GRID_CO2_KG_PER_KWH, GRID_PRICE_PER_KWH, UPGRADES, energy_balance

OUT = Path(__file__).parent / "outputs"
BASE_PANEL_KW = 50.0  # size of the simulated solar plant in main.py

st.set_page_config(page_title="AI Renewable Energy & Green Building", page_icon="⚡", layout="wide")


@st.cache_data
def load():
    hourly = pd.read_csv(OUT / "hourly_forecasts.csv", parse_dates=["time"], index_col="time")
    summary = json.loads((OUT / "results_summary.json").read_text())
    solar_scores = pd.read_csv(OUT / "solar_model_scores.csv", index_col=0)
    building_scores = pd.read_csv(OUT / "building_model_scores.csv", index_col=0)
    return hourly, summary, solar_scores, building_scores


st.title("⚡🏢 AI Renewable Energy & Green Building")
st.markdown(
    "How much of a building's electricity can **solar power** cover, and how much more "
    "after **green upgrades**? Change the numbers on the left and watch the answer move."
)
st.warning(
    "**The data is simulated** (one year, one 50 kW solar plant, one office building). "
    "The results show that the method works, not how a real building would behave. "
    "Upgrade savings are assumptions you set below; the AI did not learn them."
)

try:
    hourly, summary, solar_scores, building_scores = load()
except FileNotFoundError:
    st.error("Results not found. Run `python main.py` once to create the files in `outputs/`.")
    st.stop()

# ---------------------------------------------------------------- controls
st.sidebar.header("What if...?")
basis = st.sidebar.radio("Calculate from", ["AI forecasts", "Actual (simulated) data"],
                         help="Over a year the two agree to within 0.2%, so this barely changes the answer.")
panel_kw = st.sidebar.slider("Solar plant size (kW)", 10, 150, int(BASE_PANEL_KW), step=5,
                             help="Scales the solar output up or down in proportion.")
price = st.sidebar.number_input("Grid price (INR per kWh)", 1.0, 30.0, float(GRID_PRICE_PER_KWH), step=0.5)
co2 = st.sidebar.number_input("Grid CO2 (kg per kWh)", 0.0, 1.5, float(GRID_CO2_KG_PER_KWH), step=0.01)
st.sidebar.subheader("Energy each upgrade saves (assumed)")
cuts = {name: st.sidebar.slider(name, 0, 40, int(round(v * 100)), format="%d%%") / 100 for name, v in UPGRADES.items()}
st.sidebar.caption("Typical-looking guesses, not measurements. The defaults are 8%, 12%, 10% and 5%.")

key = "forecast" if basis == "AI forecasts" else "actual"
solar = hourly[f"solar_{key}"].to_numpy() * (panel_kw / BASE_PANEL_KW)
demand = hourly[f"building_{key}"].to_numpy()
all_cut = 1 - np.prod([1 - c for c in cuts.values()])

bal = energy_balance(solar, demand)
bal_up = energy_balance(solar, demand * (1 - all_cut))

# ---------------------------------------------------------------- headline
st.subheader("Today's building, whole year")
a, b, c, d = st.columns(4)
a.metric("Covered by solar", f"{bal['solar_share_pct']:.1f}%")
b.metric("Solar energy used", f"{bal['solar_used_kwh']:,.0f} kWh")
c.metric("Money saved by solar", f"₹{bal['solar_used_kwh'] * price:,.0f}")
d.metric("CO₂ avoided", f"{bal['solar_used_kwh'] * co2 / 1000:,.1f} tonnes")
st.caption(
    f"Building demand {bal['demand_kwh']:,.0f} kWh, bought from grid {bal['grid_kwh']:,.0f} kWh. "
    f"Surplus solar ({bal['surplus_kwh']:,.0f} kWh) earns nothing here: no export payment, no battery. "
    "Not a payback calculation."
)

# ---------------------------------------------------------------- upgrades
st.subheader("With all four upgrades")
a, b, c = st.columns(3)
a.metric("Energy cut", f"{all_cut * 100:.1f}%")
b.metric("Covered by solar", f"{bal_up['solar_share_pct']:.1f}%", f"{bal_up['solar_share_pct'] - bal['solar_share_pct']:+.1f} points")
c.metric("Grid electricity saved", f"{bal['grid_kwh'] - bal_up['grid_kwh']:,.0f} kWh",
         f"₹{(bal['grid_kwh'] - bal_up['grid_kwh']) * price:,.0f} a year", delta_color="off")

rows = [{"Scenario": "Current building", "Energy cut %": 0.0, "Solar share %": bal["solar_share_pct"],
         "Grid kWh": bal["grid_kwh"]}]
for name, cut in cuts.items():
    r = energy_balance(solar, demand * (1 - cut))
    rows.append({"Scenario": name, "Energy cut %": cut * 100, "Solar share %": r["solar_share_pct"], "Grid kWh": r["grid_kwh"]})
rows.append({"Scenario": "All upgrades", "Energy cut %": all_cut * 100, "Solar share %": bal_up["solar_share_pct"],
             "Grid kWh": bal_up["grid_kwh"]})
scen = pd.DataFrame(rows)
left, right = st.columns(2)
left.bar_chart(scen, x="Scenario", y="Solar share %", sort=False, y_label="Solar share (%)")
right.dataframe(
    scen,
    hide_index=True,
    width="stretch",
    column_config={
        "Energy cut %": st.column_config.NumberColumn(format="%.1f"),
        "Solar share %": st.column_config.NumberColumn(format="%.1f"),
        "Grid kWh": st.column_config.NumberColumn(format="%d"),
    },
)
st.caption(
    "The upgrades are combined by multiplying, which assumes they do not overlap. Real upgrades "
    "(insulation and a cool roof, for example) usually overlap, so 'all upgrades' is likely optimistic."
)

# ---------------------------------------------------------------- balance charts
st.subheader("How solar and demand line up")
left, right = st.columns(2)
profile = pd.DataFrame({"Solar generation": solar, "Building demand": demand}, index=hourly.index)
left.markdown("**Average day (kW)**")
left.line_chart(profile.groupby(profile.index.hour).mean())
monthly = {
    m: energy_balance(solar[idx], demand[idx])["solar_share_pct"]
    for m, idx in ((m, np.where(hourly.index.month == m)[0]) for m in range(1, 13))
}
right.markdown("**Share covered by solar, month by month (%)**")
right.bar_chart(pd.Series(monthly, name="Solar share %"))

# ---------------------------------------------------------------- accuracy
st.subheader("How good are the AI models?")
st.markdown(
    "Every month was predicted by a model that never saw it. Scores are shown next to simple "
    "baselines and, because the data is simulated, the **best possible score** (what a model "
    "that knows the exact formula would get)."
)
for tab, table in zip(st.tabs(["Solar model", "Building model"]), [solar_scores, building_scores]):
    tab.dataframe(
        table[["R2", "MAE"]].rename(columns={"R2": "R² (1 = perfect)", "MAE": "Average error (kW)"}),
        width="stretch",
        column_config={
            "R² (1 = perfect)": st.column_config.NumberColumn(format="%.4f"),
            "Average error (kW)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
st.image(str(OUT / "5_accuracy_vs_baselines.png"))
st.info(
    "**Solar:** the Random Forest does no better than a straight line on sunlight, because the "
    "simulator makes output almost proportional to sunlight. **Building:** Gradient Boosting clearly "
    "beats the simple baselines (0.989 against 0.870) and sits within 0.001 of the best possible score, "
    "but it is learning rules written into the simulator."
)

with st.expander("Honest notes"):
    st.markdown(
        "- The data is simulated; real data is noisier and the real accuracy is unknown.\n"
        "- `office_hours` is a Monday to Friday, 8 to 18 flag, not measured occupancy.\n"
        "- The solar size slider scales the forecast in proportion; it does not re-simulate the plant.\n"
        "- The models are given the weather that actually happened. A real forecast would use predicted "
        "weather and be less accurate.\n"
        "- You can run the same pipeline on your own hourly data: `python main.py --data your.csv`."
    )
