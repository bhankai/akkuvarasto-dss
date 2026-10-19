import os
import time
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
FINGRID_KEY = os.environ["FINGRID_API_KEY"]
ENTSOE_KEY = os.environ.get("ENTSOE_API_KEY")

START = pd.Timestamp("2023-01-01", tz="Europe/Helsinki")
END = pd.Timestamp("2026-01-01", tz="Europe/Helsinki")

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

FINGRID_URL = "https://data.fingrid.fi/api/datasets/{id}/data"
FINGRID_DATASETS = {"fcrd_up": 318, "fcrd_down": 283}


def fetch_fingrid(name, dataset_id):
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    rows, page = [], 1
    while True:
        r = requests.get(
            FINGRID_URL.format(id=dataset_id),
            headers={"x-api-key": FINGRID_KEY},
            params={
                "startTime": START.tz_convert("UTC").strftime(fmt),
                "endTime": END.tz_convert("UTC").strftime(fmt),
                "format": "json",
                "pageSize": 20000,
                "page": page,
                "sortOrder": "asc",
            },
            timeout=60,
        )
        r.raise_for_status()
        js = r.json()
        rows += js["data"]
        last = js.get("pagination", {}).get("lastPage", page)
        print(f"{name}: sivu {page}/{last}")
        if page >= last:
            break
        page += 1
        time.sleep(7)
    df = pd.DataFrame(rows)
    df["startTime"] = pd.to_datetime(df["startTime"], utc=True)
    s = df.set_index("startTime")["value"].rename(name)
    s.to_csv(f"data/raw/{name}.csv")
    return s


def fetch_spot():
    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=ENTSOE_KEY)
    parts = []
    for year in range(START.year, END.year):
        s = pd.Timestamp(f"{year}-01-01", tz="Europe/Helsinki")
        e = pd.Timestamp(f"{year + 1}-01-01", tz="Europe/Helsinki")
        parts.append(client.query_day_ahead_prices("FI", start=s, end=e))
        print(f"spot {year} haettu")
    spot = pd.concat(parts)
    spot = spot[~spot.index.duplicated()]
    spot.to_csv("data/raw/spot_fi.csv")
    return spot


def to_hourly(s):
    s = s.copy()
    s.index = s.index.tz_convert("UTC")
    return s.sort_index().resample("h").mean()


if __name__ == "__main__":
    series = {}
    for name, ds_id in FINGRID_DATASETS.items():
        series[name] = to_hourly(fetch_fingrid(name, ds_id))
        time.sleep(7)

    if ENTSOE_KEY:
        series["spot"] = to_hourly(fetch_spot())
    else:
        print("ENTSO-E-avainta ei vielä ole, spot-hinnat ohitetaan")

    df = pd.DataFrame(series)
    df.to_parquet("data/processed/market_hourly.parquet")
    print(df.describe())
    print("Puuttuvat arvot:\n", df.isna().sum())
    