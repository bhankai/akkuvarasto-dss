import pandas as pd

from battery_model import Akku

df = pd.read_parquet("../data/processed/market_hourly.parquet")
utc = df.index.tz_convert("UTC")
odotettu = pd.date_range(utc.min(), utc.max(), freq="h")

print(f"Aikaväli {utc.min()} – {utc.max()}")
print(f"Rivejä {len(df)}, odotettu {len(odotettu)}")
print(f"Puuttuvat tunnit {len(odotettu.difference(utc))}")
print(f"Tuplatunnit {utc.duplicated().sum()}")
print("\nTyhjät arvot sarakkeittain")
print(df.isna().sum().to_string())

paikallinen = df.index.tz_convert("Europe/Helsinki")
tunteja = pd.Series(1, index=paikallinen).groupby(paikallinen.date).sum()
print("\nPäivät, joissa ei ole 24 tuntia")
print(tunteja[tunteja != 24].to_string())

paivat = pd.read_parquet("../data/processed/paivatulot_molemmat.parquet")
kaikki = pd.Index(sorted(set(paikallinen.date)))
optimoidut = pd.Index(paivat.index.date)
print("\nPäivät, joita ei optimoitu")
print([str(p) for p in kaikki.difference(optimoidut)])

akku = Akku()
print("\nAkun parametrit")
print(f"Teho {akku.teho_mw} MW, kapasiteetti {akku.kapasiteetti_mwh} MWh")
print(f"Hyötysuhde {akku.hyotysuhde}, alkuvaraus {akku.alkuvaraus}")
print(f"Syklejä päivässä {akku.sykleja_paivassa}, reservin kesto {akku.reservin_kesto_h} h")
print(f"Kulumiskustannus {akku.kuluminen_eur_mwh} €/MWh")
