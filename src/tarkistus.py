import numpy as np
import pandas as pd

from battery_model import Akku, optimoi_paiva

TOLERANSSI = 1e-4

df = pd.read_parquet("../data/processed/market_hourly.parquet").tz_convert("Europe/Helsinki")
paivat = {p: t for p, t in df.groupby(df.index.date) if len(t) == 24}

halvimmat = pd.Series({p: t["spot"].min() for p, t in paivat.items()}).nsmallest(20).index
kalleimmat = pd.Series({p: t["spot"].max() for p, t in paivat.items()}).nlargest(10).index
rng = np.random.default_rng(1)
valitut = set(rng.choice(list(paivat), 100, replace=False)) | set(halvimmat) | set(kalleimmat)

strategiat = {
    "vain_spot": Akku(reservit_kaytossa=False),
    "vain_reservit": Akku(spot_kaytossa=False),
    "molemmat": Akku(),
}


def tarkista(ajo, akku):
    eta = np.sqrt(akku.hyotysuhde)
    kapasiteetti = akku.kapasiteetti_mwh
    alku = akku.alkuvaraus * kapasiteetti
    loppu = ajo["varaus"].to_numpy()
    alussa = np.concatenate([[alku], loppu[:-1]])
    lataus, purku = ajo["lataus"].to_numpy(), ajo["purku"].to_numpy()
    ylos, alas = ajo["fcrd_ylos"].to_numpy(), ajo["fcrd_alas"].to_numpy()
    kesto = akku.reservin_kesto_h
    t = TOLERANSSI
    return {
        "varaus_rajoissa": ((loppu < -t) | (loppu > kapasiteetti + t)).sum(),
        "energiatase": (np.abs(loppu - alussa - eta * lataus + purku / eta) > t).sum(),
        "teho_ylos": (purku + ylos + akku.tehovara * alas > akku.teho_mw + t).sum(),
        "teho_alas": (lataus + alas + akku.tehovara * ylos > akku.teho_mw + t).sum(),
        "energiavara_ylos": (np.minimum(alussa, loppu) < ylos * kesto - t).sum(),
        "energiavara_alas": (np.maximum(alussa, loppu) > kapasiteetti - alas * kesto + t).sum(),
        "loppuvaraus": int(abs(loppu[-1] - alku) > t),
        "syklit": int(purku.sum() > akku.sykleja_paivassa * kapasiteetti + t),
        "samanaikainen": ((lataus > t) & (purku > t)).sum(),
    }


yhteenveto = {}
esimerkit = []
for nimi, akku in strategiat.items():
    summat = {}
    for paiva in sorted(valitut):
        tunnit = paivat[paiva]
        ajo = optimoi_paiva(
            tunnit["spot"].values, tunnit["fcrd_ylos"].values, tunnit["fcrd_alas"].values, akku
        )["ajo"]
        for avain, maara in tarkista(ajo, akku).items():
            summat[avain] = summat.get(avain, 0) + int(maara)
        samaan_aikaan = (ajo["lataus"] > TOLERANSSI) & (ajo["purku"] > TOLERANSSI)
        for tunti in np.where(samaan_aikaan)[0]:
            esimerkit.append({
                "strategia": nimi,
                "paiva": paiva,
                "tunti": tunti,
                "spot": tunnit["spot"].iloc[tunti],
                "lataus": ajo["lataus"].iloc[tunti],
                "purku": ajo["purku"].iloc[tunti],
            })
    yhteenveto[nimi] = summat

print(f"Tarkistettu {len(valitut)} päivää, rikkomuksia")
print(pd.DataFrame(yhteenveto).to_string())
if esimerkit:
    print("\nSamanaikainen lataus ja purku")
    print(pd.DataFrame(esimerkit).round(2).head(15).to_string(index=False))
    