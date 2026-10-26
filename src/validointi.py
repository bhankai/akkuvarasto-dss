import numpy as np
import pandas as pd

AJOT = 10_000
HISTORIA = [2023, 2024, 2025]
TASOVUOSI = 2025
STRATEGIAT = ["vain_spot", "vain_reservit", "molemmat"]
SKENAARIOT = {
    "perus": {"spot": 0.0, "reservit": 0.0},
    "hidas": {"spot": 0.0, "reservit": -0.05},
    "nopea": {"spot": 0.0, "reservit": -0.20},
    "vaihtelu": {"spot": 0.03, "reservit": -0.10},
}


def lue(strategia):
    paivat = pd.read_parquet(f"../data/processed/paivatulot_{strategia}.parquet")
    paivat = paivat[paivat.index.month <= 9]
    paivat["reservit"] = paivat["fcrd_ylos_tulo"] + paivat["fcrd_alas_tulo"]
    paivat["kulu"] = -paivat["kuluminen"]
    return paivat


taulut = {}
toteutunut = {}
for strategia in STRATEGIAT:
    paivat = lue(strategia)
    vuosi_2026 = paivat[paivat.index.year == 2026]
    toteutunut[strategia] = (vuosi_2026["spot_tulo"] + vuosi_2026["reservit"]).sum()
    historia = paivat[paivat.index.year.isin(HISTORIA)]
    summat = historia.groupby([historia.index.year, historia.index.month])[["spot_tulo", "reservit", "kulu"]].sum()
    taulut[strategia] = {
        sarake: summat[sarake].unstack().reindex(index=HISTORIA, columns=range(1, 10)).to_numpy()
        for sarake in summat.columns
    }

viite = taulut["vain_reservit"]["reservit"].sum(axis=1)
tasokerroin = viite[HISTORIA.index(TASOVUOSI)] / viite
for strategia in STRATEGIAT:
    taulut[strategia]["reservit"] = taulut[strategia]["reservit"] * tasokerroin[:, None]

rng = np.random.default_rng(42)
valinnat = rng.integers(0, len(HISTORIA), size=(AJOT, 9))
kuukaudet = np.arange(9)

rivit = []
for skenaario, muutos in SKENAARIOT.items():
    osat = {}
    for strategia in STRATEGIAT:
        t = taulut[strategia]
        tulo = (
            t["spot_tulo"][valinnat, kuukaudet] * (1 + muutos["spot"])
            + t["reservit"][valinnat, kuukaudet] * (1 + muutos["reservit"])
        )
        osat[strategia] = (tulo, t["kulu"][valinnat, kuukaudet])

    tulo, kulu = osat["molemmat"]
    spot_tulo, spot_kulu = osat["vain_spot"]
    parempi = (spot_tulo - spot_kulu) > (tulo - kulu)
    osat["molemmat"] = (np.where(parempi, spot_tulo, tulo), kulu)

    for strategia, (tulo, _) in osat.items():
        summa = tulo.sum(axis=1)
        rivit.append({
            "skenaario": skenaario,
            "strategia": strategia,
            "5%": np.percentile(summa, 5) / 1000,
            "50%": np.percentile(summa, 50) / 1000,
            "95%": np.percentile(summa, 95) / 1000,
            "toteutunut": toteutunut[strategia] / 1000,
            "persentiili": (summa < toteutunut[strategia]).mean() * 100,
        })

print("Tammi–syyskuu 2026, k€")
print(pd.DataFrame(rivit).round(1).to_string(index=False))
