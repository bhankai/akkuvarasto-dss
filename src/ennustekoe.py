import pandas as pd

from battery_model import Akku, aja_ennusteella

df = pd.read_parquet("../data/processed/market_hourly.parquet")

strategiat = {
    "vain_spot": Akku(reservit_kaytossa=False),
    "vain_reservit": Akku(spot_kaytossa=False),
    "molemmat": Akku(),
}
ennusteet = {"eilinen": 1, "viikko": 7}

rivit = []
for nimi, akku in strategiat.items():
    taydellinen = pd.read_parquet(f"../data/processed/paivatulot_{nimi}.parquet")
    for ennuste, viive in ennusteet.items():
        paivat = aja_ennusteella(df, akku, viive)
        paivat.to_parquet(f"../data/processed/paivatulot_{nimi}_{ennuste}.parquet")
        yhteiset = paivat.index.intersection(taydellinen.index)
        for vuosi in sorted(set(yhteiset.year)):
            valitut = yhteiset[yhteiset.year == vuosi]
            rivit.append({
                "strategia": nimi,
                "ennuste": ennuste,
                "vuosi": vuosi,
                "taydellinen": taydellinen.loc[valitut, "yhteensa"].sum() / 1000,
                "ennusteella": paivat.loc[valitut, "yhteensa"].sum() / 1000,
            })

tulos = pd.DataFrame(rivit)
tulos["osuus_%"] = 100 * tulos["ennusteella"] / tulos["taydellinen"]
print("Tulot, k€")
print(tulos.round(1).to_string(index=False))
