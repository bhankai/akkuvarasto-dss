from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp


@dataclass
class Akku:
    teho_mw: float = 10.0
    kapasiteetti_mwh: float = 20.0
    hyotysuhde: float = 0.88
    alkuvaraus: float = 0.5
    sykleja_paivassa: float = 1.5
    kuluminen_eur_mwh: float = 5.0
    reservi_max_mw: float = 10.0
    reservin_kesto_h: float = 1 / 3
    spot_kaytossa: bool = True
    reservit_kaytossa: bool = True


def optimoi_paiva(spot, fcrd_ylos, fcrd_alas, akku: Akku):
    tunnit = range(len(spot))
    eta = np.sqrt(akku.hyotysuhde)
    teho = akku.teho_mw
    kapasiteetti = akku.kapasiteetti_mwh
    spot_raja = teho if akku.spot_kaytossa else 0.0
    reservi_raja = min(akku.reservi_max_mw, teho) if akku.reservit_kaytossa else 0.0

    malli = pulp.LpProblem("akku", pulp.LpMaximize)
    lataus = pulp.LpVariable.dicts("lataus", tunnit, 0, spot_raja)
    purku = pulp.LpVariable.dicts("purku", tunnit, 0, spot_raja)
    ylos = pulp.LpVariable.dicts("ylos", tunnit, 0, reservi_raja)
    alas = pulp.LpVariable.dicts("alas", tunnit, 0, reservi_raja)
    varaus = pulp.LpVariable.dicts("varaus", range(len(spot) + 1), 0, kapasiteetti)

    malli += pulp.lpSum(
        spot[t] * (purku[t] - lataus[t])
        + fcrd_ylos[t] * ylos[t]
        + fcrd_alas[t] * alas[t]
        - akku.kuluminen_eur_mwh * purku[t]
        for t in tunnit
    )

    malli += varaus[0] == akku.alkuvaraus * kapasiteetti
    malli += varaus[len(spot)] == akku.alkuvaraus * kapasiteetti
    for t in tunnit:
        malli += varaus[t + 1] == varaus[t] + eta * lataus[t] - purku[t] / eta
        malli += purku[t] + ylos[t] <= teho
        malli += lataus[t] + alas[t] <= teho
        malli += lataus[t] + purku[t] <= teho
        malli += varaus[t + 1] >= ylos[t] * akku.reservin_kesto_h
        malli += varaus[t + 1] <= kapasiteetti - alas[t] * akku.reservin_kesto_h
    malli += pulp.lpSum(purku[t] for t in tunnit) <= akku.sykleja_paivassa * kapasiteetti

    malli.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[malli.status] != "Optimal":
        raise RuntimeError(f"Optimointi epäonnistui: {pulp.LpStatus[malli.status]}")

    arvot = lambda muuttuja: np.array([muuttuja[t].value() for t in tunnit])
    lataus, purku, ylos, alas = arvot(lataus), arvot(purku), arvot(ylos), arvot(alas)
    spot, fcrd_ylos, fcrd_alas = map(np.asarray, (spot, fcrd_ylos, fcrd_alas))

    return {
        "spot_tulo": float(np.sum(spot * (purku - lataus))),
        "fcrd_ylos_tulo": float(np.sum(fcrd_ylos * ylos)),
        "fcrd_alas_tulo": float(np.sum(fcrd_alas * alas)),
        "kuluminen": float(-akku.kuluminen_eur_mwh * purku.sum()),
        "purettu_mwh": float(purku.sum()),
        "ajo": pd.DataFrame({
            "lataus": lataus,
            "purku": purku,
            "fcrd_ylos": ylos,
            "fcrd_alas": alas,
            "varaus": [varaus[t + 1].value() for t in tunnit],
        }),
    }


def aja_paivat(df, akku: Akku):
    df = df.tz_convert("Europe/Helsinki")
    rivit = []
    for paiva, tunnit in df.groupby(df.index.date):
        if len(tunnit) < 23 or tunnit[["spot", "fcrd_ylos", "fcrd_alas"]].isna().any().any():
            continue
        tulos = optimoi_paiva(
            tunnit["spot"].values, tunnit["fcrd_ylos"].values, tunnit["fcrd_alas"].values, akku
        )
        tulos.pop("ajo")
        tulos["paiva"] = pd.Timestamp(paiva)
        rivit.append(tulos)

    tulokset = pd.DataFrame(rivit).set_index("paiva")
    tulokset["yhteensa"] = tulokset[["spot_tulo", "fcrd_ylos_tulo", "fcrd_alas_tulo", "kuluminen"]].sum(axis=1)
    return tulokset
