from datetime import timedelta

import numpy as np
import pandas as pd

from battery_model import Akku


def saantopohjainen(suunnittelu, toteutunut, akku, tunteja=2):
    eta = np.sqrt(akku.hyotysuhde)
    kapasiteetti = akku.kapasiteetti_mwh
    jarjestys = np.argsort(suunnittelu)
    halvat, kalliit = set(jarjestys[:tunteja]), set(jarjestys[-tunteja:])
    varaus = akku.alkuvaraus * kapasiteetti
    tulo = 0.0
    purettu = 0.0
    for t, hinta in enumerate(toteutunut):
        if t in halvat:
            maara = min(akku.teho_mw, (kapasiteetti - varaus) / eta)
            varaus += eta * maara
            tulo -= hinta * maara
        elif t in kalliit:
            maara = min(akku.teho_mw, varaus * eta)
            varaus -= maara / eta
            tulo += hinta * maara
            purettu += maara
    tulo += (varaus - akku.alkuvaraus * kapasiteetti) * np.mean(toteutunut)
    return tulo - akku.kuluminen_eur_mwh * purettu


df = pd.read_parquet("../data/processed/market_hourly.parquet").tz_convert("Europe/Helsinki")
paivat = dict(list(df.groupby(df.index.date)))
akku = Akku(reservit_kaytossa=False)

rivit = []
for paiva, tunnit in paivat.items():
    if len(tunnit) < 23 or tunnit["spot"].isna().any():
        continue
    hinnat = tunnit["spot"].to_numpy()
    rivi = {"paiva": pd.Timestamp(paiva), "saanto": saantopohjainen(hinnat, hinnat, akku)}
    eilinen = paivat.get(paiva - timedelta(days=1))
    if eilinen is not None and len(eilinen) == len(tunnit):
        rivi["saanto_eilinen"] = saantopohjainen(eilinen["spot"].to_numpy(), hinnat, akku)
    rivit.append(rivi)

saanto = pd.DataFrame(rivit).set_index("paiva")
lp = pd.read_parquet("../data/processed/paivatulot_vain_spot.parquet")["yhteensa"].rename("optimointi")
lp_eilinen = pd.read_parquet("../data/processed/paivatulot_vain_spot_eilinen.parquet")["yhteensa"].rename("optimointi_eilinen")

vertailu = pd.concat([lp, saanto["saanto"], lp_eilinen, saanto["saanto_eilinen"]], axis=1).dropna()
print("Arbitraasitulot, k€ (vain päivät, jotka löytyvät kaikista)")
print((vertailu.groupby(vertailu.index.year).sum() / 1000).round(0).to_string())
