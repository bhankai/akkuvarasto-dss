import os
import pandas as pd
import plotly.express as px

os.makedirs("figures", exist_ok=True)

df = pd.read_parquet("data/processed/market_hourly.parquet")
df.index = df.index.tz_convert("Europe/Helsinki")

monthly = df[["fcrd_up", "fcrd_down"]].resample("ME").agg(["mean", "median"])
monthly.columns = [f"{c} {s}" for c, s in monthly.columns]

fig = px.line(
    monthly,
    labels={"value": "€/MW,h", "startTime": "", "variable": ""},
    title="FCR-D-reservihinnat kuukausittain, keskiarvo ja mediaani",
)
fig.write_html("figures/fcrd_monthly.html")
fig.show()

print(df.groupby(df.index.year)[["fcrd_up", "fcrd_down"]].agg(["mean", "median"]).round(1))
