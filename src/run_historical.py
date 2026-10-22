import pandas as pd

from battery_model import Akku, aja_paivat

df = pd.read_parquet("../data/processed/market_hourly.parquet")

strategiat = {
    "vain_spot": Akku(reservit_kaytossa=False),
    "vain_reservit": Akku(spot_kaytossa=False),
    "molemmat": Akku(),
}

sarakkeet = ["spot_tulo", "fcrd_ylos_tulo", "fcrd_alas_tulo", "kuluminen", "yhteensa"]

for nimi, akku in strategiat.items():
    paivat = aja_paivat(df, akku)
    paivat.to_parquet(f"../data/processed/paivatulot_{nimi}.parquet")

    vuodet = paivat.groupby(paivat.index.year)[sarakkeet].sum() / 1000
    tammi_syys = paivat[paivat.index.month <= 9]
    vertailu = tammi_syys.groupby(tammi_syys.index.year)[sarakkeet].sum() / 1000

    print(f"\n{nimi}, koko vuosi (k€)")
    print(vuodet.round(0).to_string())
    print(f"\n{nimi}, tammi–syyskuu (k€)")
    print(vertailu.round(0).to_string())
    