import os

import numpy as np
import pandas as pd

AJOT = 10_000
VUODET = 15
HISTORIA = [2023, 2024, 2025, 2026]
TASOVUOSI = 2026
STRATEGIAT = ["vain_spot", "vain_reservit", "molemmat"]
TAITOTASO = (0.3, 0.6, 0.9)
RESERVITASO = (0.7, 1.0, 1.3)
SKENAARIOT = {
    "perus": {
        "hyppy": (1.0, 1.0, 1.0),
        "reservit": (-0.05, 0.0, 0.05),
        "lattia": (0.0, 0.0, 0.0),
        "spot": (-0.02, 0.0, 0.02),
    },
    "hidas": {
        "hyppy": (1.0, 1.0, 1.0),
        "reservit": (-0.15, -0.10, -0.05),
        "lattia": (0.4, 0.5, 0.6),
        "spot": (-0.02, 0.0, 0.02),
    },
    "nopea": {
        "hyppy": (1.0, 1.0, 1.0),
        "reservit": (-0.30, -0.25, -0.20),
        "lattia": (0.2, 0.3, 0.4),
        "spot": (-0.05, -0.03, -0.01),
    },
    "romahdus": {
        "hyppy": (0.3, 0.5, 0.7),
        "reservit": (0.0, 0.0, 0.0),
        "lattia": (0.0, 0.0, 0.0),
        "spot": (-0.07, -0.05, -0.03),
    },
    "vaihtelu": {
        "hyppy": (1.0, 1.0, 1.0),
        "reservit": (-0.15, -0.10, -0.05),
        "lattia": (0.4, 0.5, 0.6),
        "spot": (0.01, 0.03, 0.05),
    },
}
SARAKKEET = ["spot_tulo", "reservit", "kulu"]


def kolmio(u, vali):
    pienin, perus, suurin = vali
    if pienin == suurin:
        return np.full_like(u, pienin)
    raja = (perus - pienin) / (suurin - pienin)
    return np.where(
        u < raja,
        pienin + np.sqrt(u * (suurin - pienin) * (perus - pienin)),
        suurin - np.sqrt((1 - u) * (suurin - pienin) * (suurin - perus)),
    )


def lue(strategia, paate=""):
    paivat = pd.read_parquet(f"../data/processed/paivatulot_{strategia}{paate}.parquet")
    return paivat[paivat.index.year.isin(HISTORIA)]


def kuukausittain(paivat):
    paivat = paivat.assign(
        reservit=paivat["fcrd_ylos_tulo"] + paivat["fcrd_alas_tulo"],
        kulu=-paivat["kuluminen"],
    )
    keskiarvot = paivat.groupby([paivat.index.year, paivat.index.month])[SARAKKEET].mean()
    paivia = [pd.Period(f"{v}-{k:02d}").days_in_month for v, k in keskiarvot.index]
    summat = keskiarvot.mul(paivia, axis=0)
    return {
        sarake: summat[sarake].unstack().reindex(index=HISTORIA, columns=range(1, 13)).to_numpy()
        for sarake in SARAKKEET
    }


taulut = {}
for strategia in STRATEGIAT:
    taydellinen = lue(strategia)
    naiivi = lue(strategia, "_eilinen")
    yhteiset = taydellinen.index.intersection(naiivi.index)
    taulut[strategia] = {
        "taydellinen": kuukausittain(taydellinen.loc[yhteiset]),
        "naiivi": kuukausittain(naiivi.loc[yhteiset]),
    }

viite = taulut["vain_reservit"]["taydellinen"]["reservit"][:, :9].sum(axis=1)
tasokerroin = viite[HISTORIA.index(TASOVUOSI)] / viite
for strategia in STRATEGIAT:
    for tieto in ("taydellinen", "naiivi"):
        taulut[strategia][tieto]["reservit"] = taulut[strategia][tieto]["reservit"] * tasokerroin[:, None]

rng = np.random.default_rng(42)
valinnat = np.empty((AJOT, VUODET, 12), dtype=int)
for kk in range(12):
    mahdolliset = np.where(~np.isnan(taulut["vain_spot"]["taydellinen"]["spot_tulo"][:, kk]))[0]
    valinnat[:, :, kk] = rng.choice(mahdolliset, size=(AJOT, VUODET))

satunnaiset = {nimi: rng.random(AJOT) for nimi in ["taitotaso", "taso", "hyppy", "reservit", "lattia", "spot"]}
taitotaso = kolmio(satunnaiset["taitotaso"], TAITOTASO)
taso = kolmio(satunnaiset["taso"], RESERVITASO)

kuukaudet = np.arange(12)
vuosi = np.arange(1, VUODET + 1)[None, :, None]
muoto = lambda x: x[:, None, None]

osat_df = []
parametrit_df = []
for skenaario, valit in SKENAARIOT.items():
    p = {nimi: kolmio(satunnaiset[nimi], vali) for nimi, vali in valit.items()}
    reservikerroin = muoto(taso) * np.maximum(
        muoto(p["lattia"]), muoto(p["hyppy"]) * (1 + muoto(p["reservit"])) ** vuosi
    )
    spotkerroin = (1 + muoto(p["spot"])) ** vuosi

    osat = {}
    for strategia in STRATEGIAT:
        arvot = {}
        for sarake in SARAKKEET:
            naiivi = taulut[strategia]["naiivi"][sarake][valinnat, kuukaudet]
            taydellinen = taulut[strategia]["taydellinen"][sarake][valinnat, kuukaudet]
            arvot[sarake] = naiivi + muoto(taitotaso) * (taydellinen - naiivi)
        tulo = arvot["spot_tulo"] * spotkerroin + arvot["reservit"] * reservikerroin
        osat[strategia] = (tulo, arvot["kulu"])

    tulo, kulu = osat["molemmat"]
    spot_tulo, spot_kulu = osat["vain_spot"]
    parempi = (spot_tulo - spot_kulu) > (tulo - kulu)
    osat["molemmat"] = (np.where(parempi, spot_tulo, tulo), np.where(parempi, spot_kulu, kulu))

    for strategia, (tulo, kulu) in osat.items():
        osat_df.append(pd.DataFrame({
            "ajo": np.repeat(np.arange(1, AJOT + 1), VUODET),
            "skenaario": skenaario,
            "strategia": strategia,
            "vuosi": np.tile(np.arange(1, VUODET + 1), AJOT),
            "tulo_eur": tulo.sum(axis=2).round().ravel(),
            "kuluminen_eur": kulu.sum(axis=2).round().ravel(),
            "taitotaso": np.repeat(taitotaso, VUODET).round(3),
        }))

    parametrit_df.append(pd.DataFrame({
        "ajo": np.arange(1, AJOT + 1),
        "skenaario": skenaario,
        "taitotaso": taitotaso,
        "reservitaso": taso,
        **{f"{nimi}": arvo for nimi, arvo in p.items()},
    }).round(4))

df = pd.concat(osat_df, ignore_index=True)
os.makedirs("../data/tulokset", exist_ok=True)
df.to_csv("../data/tulokset/vuositulot.csv", index=False)
pd.concat(parametrit_df, ignore_index=True).to_csv("../data/tulokset/ajojen_parametrit.csv", index=False)

print("Tasokertoimet:", {v: round(float(k), 2) for v, k in zip(HISTORIA, tasokerroin)})
netto = df.assign(netto=df["tulo_eur"] - df["kuluminen_eur"])
yhteensa = netto.groupby(["skenaario", "strategia", "ajo"])["netto"].sum() / 1e6
tiivistelma = yhteensa.groupby(["skenaario", "strategia"]).describe(percentiles=[0.05, 0.5, 0.95])
print("\n15 vuoden nettotulot yhteensä, M€ (ennen investointia ja diskonttausta)")
print(tiivistelma[["mean", "5%", "50%", "95%"]].round(1).to_string())
print(f"\nRivejä {len(df)}")
