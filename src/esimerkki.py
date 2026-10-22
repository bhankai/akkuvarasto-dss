import os

import numpy as np
import pandas as pd

AJOT = 100
VUODET = 15
STRATEGIAT = ["vain_spot", "vain_reservit", "molemmat"]
SKENAARIOT = {
    "hidas": {"spot": 0.0, "reservit": -0.05},
    "nopea": {"spot": 0.0, "reservit": -0.20},
    "vaihtelu": {"spot": 0.03, "reservit": -0.10},
}

rng = np.random.default_rng(42)

pohjat = {}
for strategia in STRATEGIAT:
    paivat = pd.read_parquet(f"../data/processed/paivatulot_{strategia}.parquet")
    vuosi_2025 = paivat[paivat.index.year == 2025].sum()
    pohjat[strategia] = {
        "spot": vuosi_2025["spot_tulo"],
        "reservit": vuosi_2025["fcrd_ylos_tulo"] + vuosi_2025["fcrd_alas_tulo"],
        "kuluminen": -vuosi_2025["kuluminen"],
    }

rivit = []
for ajo in range(1, AJOT + 1):
    for skenaario, muutos in SKENAARIOT.items():
        satunnaisuus = rng.normal(1.0, 0.15, VUODET).clip(0.3)
        for strategia in STRATEGIAT:
            pohja = pohjat[strategia]
            for vuosi in range(1, VUODET + 1):
                kerroin = satunnaisuus[vuosi - 1]
                spot = pohja["spot"] * (1 + muutos["spot"]) ** vuosi * kerroin
                reservit = pohja["reservit"] * (1 + muutos["reservit"]) ** vuosi * kerroin
                rivit.append({
                    "ajo": ajo,
                    "skenaario": skenaario,
                    "strategia": strategia,
                    "vuosi": vuosi,
                    "tulo_eur": round(spot + reservit),
                    "kuluminen_eur": round(pohja["kuluminen"]),
                })

os.makedirs("../data/tulokset", exist_ok=True)
df = pd.DataFrame(rivit)
df.to_csv("../data/tulokset/esimerkki_vuositulot.csv", index=False)
print(df.head(6).to_string(index=False))
print(f"Rivejä {len(df)}")
