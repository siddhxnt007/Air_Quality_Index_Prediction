import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path

SRC = "data/city_day.csv"          # put the Kaggle file in your project data/ folder
POLL = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
Path("reports").mkdir(exist_ok=True)   # charts are saved here

# ---------- 1. Audit ----------
df = pd.read_csv(SRC, parse_dates=["Date"]).sort_values(["City", "Date"])
print(df.isna().mean().mul(100).round(1))            # % missing per column

# ---------- 2. Keep cities with enough usable data ----------
stats = df.groupby("City").agg(rows=("Date", "size"), aqi_missing=("AQI", lambda s: s.isna().mean()))
keep = stats[(stats.rows >= 1400) & (stats.aqi_missing < 0.30)].index
df = df[df.City.isin(keep)][["City", "Date", *POLL, "AQI"]]
print("Cities kept:", list(keep))

# ---------- 3. Outliers: remove impossible values, keep real spikes ----------
df.loc[df.AQI > 500, "AQI"] = np.nan                  # AQI scale ends at 500
df[POLL] = df[POLL].mask(df[POLL] < 0)
df.loc[df.CO > 50, "CO"] = np.nan                     # CO of 175 mg/m3 = sensor error
# look before deleting anything else
df.melt(id_vars="City", value_vars=POLL).pipe(
    lambda m: sns.boxplot(data=m, x="variable", y="value")); plt.yscale("log")
plt.title("Pollutant spread (log scale)"); plt.savefig("reports/outliers_box.png", dpi=120); plt.close()

# ---------- 4. Missing values: full daily calendar, then time interpolation ----------
def fill_city(city, g):
    g = g.drop(columns="City").set_index("Date").asfreq("D")   # insert the missing calendar days
    cols = POLL + ["AQI"]
    g[cols] = g[cols].interpolate(method="time", limit=5, limit_area="inside")
    g.insert(0, "City", city)
    return g.reset_index()

df = pd.concat([fill_city(c, g) for c, g in df.groupby("City")], ignore_index=True)
df = df.dropna(subset=["AQI"])                        # rows still empty = long gaps; drop
print("Rows after cleaning:", len(df), "| remaining NaNs:\n", df[POLL].isna().sum())
df.to_csv("data/air_quality_clean.csv", index=False)

# ---------- 5. EDA plots ----------
sns.set_theme(style="whitegrid")

# (a) Delhi winter spike: average AQI by month
delhi = df[df.City == "Delhi"].assign(Month=lambda d: d.Date.dt.month)
m = delhi.groupby("Month").AQI.mean()
plt.figure(figsize=(8, 4)); m.plot(marker="o"); plt.xticks(range(1, 13))
plt.title("Delhi: average AQI by month"); plt.ylabel("AQI"); plt.tight_layout()
plt.savefig("reports/delhi_monthly.png", dpi=130); plt.close()
print("Delhi monthly AQI:\n", m.round(0).to_string())

# (b) Delhi time series with 30-day trend
s = delhi.set_index("Date").AQI
plt.figure(figsize=(11, 4)); s.plot(alpha=.35, lw=.8, label="Daily"); s.rolling(30).mean().plot(lw=2, label="30-day average")
plt.legend(); plt.title("Delhi AQI 2015-2020"); plt.tight_layout()
plt.savefig("reports/delhi_timeseries.png", dpi=130); plt.close()

# (c) City comparison
order = df.groupby("City").AQI.median().sort_values(ascending=False).index
plt.figure(figsize=(9, 4.5)); sns.boxplot(data=df, x="City", y="AQI", order=order, showfliers=False)
plt.xticks(rotation=30); plt.title("AQI by city"); plt.tight_layout()
plt.savefig("reports/city_comparison.png", dpi=130); plt.close()

# (d) Season x city heatmap
mm = df.assign(Month=df.Date.dt.month).pivot_table(index="City", columns="Month", values="AQI").loc[order]
plt.figure(figsize=(9, 4.5)); sns.heatmap(mm, cmap="YlOrRd", annot=True, fmt=".0f", cbar_kws={"label": "AQI"})
plt.title("Average AQI: city x month"); plt.tight_layout()
plt.savefig("reports/city_month_heatmap.png", dpi=130); plt.close()

# (e) Correlation heatmap
plt.figure(figsize=(6, 5)); sns.heatmap(df[POLL + ["AQI"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation of pollutants and AQI"); plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png", dpi=130); plt.close()
print(df[POLL + ["AQI"]].corr()["AQI"].round(2).to_string())
