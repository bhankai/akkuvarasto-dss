import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
FINGRID_AVAIN = os.environ["FINGRID_API_KEY"]
ENTSOE_AVAIN = os.environ.get("ENTSOE_API_KEY")

ALKU = pd.Timestamp("2023-01-01", tz="Europe/Helsinki")
LOPPU = pd.Timestamp("2026-10-01", tz="Europe/Helsinki")

FINGRID_URL = "https://data.fingrid.fi/api/datasets/{id}/data"
FINGRID_AINEISTOT = {"fcrd_ylos": 318, "fcrd_alas": 283}

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)


def hae_fingrid(nimi, aineisto_id):
    aikamuoto = "%Y-%m-%dT%H:%M:%SZ"
    rivit = []
    sivu = 1

    while True:
        vastaus = requests.get(
            FINGRID_URL.format(id=aineisto_id),
            headers={"x-api-key": FINGRID_AVAIN},
            params={
                "startTime": ALKU.tz_convert("UTC").strftime(aikamuoto),
                "endTime": LOPPU.tz_convert("UTC").strftime(aikamuoto),
                "format": "json",
                "pageSize": 20000,
                "page": sivu,
                "sortOrder": "asc",
            },
            timeout=60,
        )
        vastaus.raise_for_status()
        sisalto = vastaus.json()
        rivit += sisalto["data"]

        viimeinen = sisalto.get("pagination", {}).get("lastPage", sivu)
        print(f"{nimi}: sivu {sivu}/{viimeinen}")
        if sivu >= viimeinen:
            break
        sivu += 1
        time.sleep(7)

    df = pd.DataFrame(rivit)
    df["startTime"] = pd.to_datetime(df["startTime"], utc=True)
    sarja = df.set_index("startTime")["value"].rename(nimi)
    sarja.to_csv(f"data/raw/{nimi}.csv")
    return sarja


def hae_spot():
    from entsoe import EntsoePandasClient

    asiakas = EntsoePandasClient(api_key=ENTSOE_AVAIN)
    osat = []
    for vuosi in range(ALKU.year, LOPPU.year + 1):
        alku = pd.Timestamp(f"{vuosi}-01-01", tz="Europe/Helsinki")
        loppu = min(pd.Timestamp(f"{vuosi + 1}-01-01", tz="Europe/Helsinki"), LOPPU)
        if alku >= loppu:
            break
        osat.append(asiakas.query_day_ahead_prices("FI", start=alku, end=loppu))
        print(f"spot {vuosi} haettu")

    sarja = pd.concat(osat)
    sarja = sarja[~sarja.index.duplicated()].rename("spot")
    sarja.to_csv("data/raw/spot.csv")
    return sarja


def tuntitasolle(sarja):
    sarja = sarja.copy()
    sarja.index = sarja.index.tz_convert("UTC")
    return sarja.sort_index().resample("h").mean()


if __name__ == "__main__":
    data = {}

    for nimi, aineisto_id in FINGRID_AINEISTOT.items():
        data[nimi] = tuntitasolle(hae_fingrid(nimi, aineisto_id))
        time.sleep(7)

    if ENTSOE_AVAIN:
        data["spot"] = tuntitasolle(hae_spot())
    else:
        print("ENTSO-E-avainta ei löytynyt, spot-hinnat ohitetaan")

    df = pd.DataFrame(data)
    df = df[df.index < LOPPU]
    df.to_parquet("data/processed/market_hourly.parquet")

    print(df.describe())
    print("Puuttuvat arvot:\n", df.isna().sum())
    