"""Talousmalli: laskee akkuvaraston NPV:n simulointitulosten pohjalta.

Kailashin simulointi antaa markkinatulot (tulo_eur) vuosittain kullekin ajolle.
Tämä tiedosto lisää kustannukset, kapasiteetin heikkenemisen ja diskonttauksen
ja laskee jokaiselle ajolle NPV:n.

Tulostiedoston sarakkeet (sovittu): ajo, skenaario, strategia, vuosi, tulo_eur
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

# Sarakkeiden nimet yhdessä paikassa: muuta tässä, jos tiedoston sarakkeet eroavat.
SARAKE_AJO = "ajo"
SARAKE_SKENAARIO = "skenaario"
SARAKE_STRATEGIA = "strategia"
SARAKE_VUOSI = "vuosi"
SARAKE_TULO = "tulo_eur"
SARAKE_KULUMINEN = "kuluminen_eur"

# Case: 10 MW / 20 MWh akku
TEHO_KW = 10_000
KAPASITEETTI_KWH = 20_000


@dataclass
class Parametrit:
    """Talousmallin lähtöluvut. Oletusarvot ovat vain esimerkkejä, ei lähteistettyjä lukuja."""

    investointi_eur_per_kwh: float = 250.0      # akkujärjestelmän hinta
    lisakustannus_eur: float = 0.0              # rakennus, verkkoliityntä yms. yhteensä
    kayttokustannus_eur_per_kw_vuosi: float = 10.0
    diskonttokorko: float = 0.07                # reaalinen, vuodessa
    heikkeneminen: float = 0.02                 # kapasiteetin heikkeneminen vuodessa

    @property
    def investointi_eur(self) -> float:
        return self.investointi_eur_per_kwh * KAPASITEETTI_KWH + self.lisakustannus_eur

    @property
    def kayttokustannus_eur_vuosi(self) -> float:
        return self.kayttokustannus_eur_per_kw_vuosi * TEHO_KW


def lataa_tulot(polku, skenaario: str, strategia: str) -> pd.DataFrame:
    """Lukee tulostiedoston ja palauttaa taulukon: rivi = ajo, sarake = vuosi."""
    df = pd.read_csv(polku)
    rajattu = df[(df[SARAKE_SKENAARIO] == skenaario) & (df[SARAKE_STRATEGIA] == strategia)]
    taulu = rajattu.pivot(index=SARAKE_AJO, columns=SARAKE_VUOSI, values=SARAKE_TULO)
    return taulu.sort_index().sort_index(axis=1)


def laske_npv(tulot, p: Parametrit) -> np.ndarray:
    """NPV jokaiselle ajolle. tulot: taulukko (ajot x vuodet), euroa vuodessa."""
    tulot = np.asarray(tulot, dtype=float)
    vuodet = np.arange(1, tulot.shape[1] + 1)
    heikkenemiskerroin = (1 - p.heikkeneminen) ** (vuodet - 1)
    diskonttaus = (1 + p.diskonttokorko) ** vuodet
    nettotulot = tulot * heikkenemiskerroin - p.kayttokustannus_eur_vuosi
    return (nettotulot / diskonttaus).sum(axis=1) - p.investointi_eur


def deterministinen_npv(tulot, p: Parametrit) -> float:
    """Perinteinen yhden oletuksen laskelma.

    Oletus: ensimmäisen vuoden keskimääräinen tulotaso pysyy samana koko käyttöiän
    (markkinan kyllästymistä ei huomioida). Voidaan vaihtaa, jos tiimi sopii toisin.
    """
    tulot = np.asarray(tulot, dtype=float)
    vuosi1 = tulot[:, 0].mean()
    tasainen = np.full((1, tulot.shape[1]), vuosi1)
    return float(laske_npv(tasainen, p)[0])


def yhteenveto(npv, cvar_taso: float = 0.05) -> dict:
    """Tunnusluvut NPV-jakaumasta."""
    npv = np.asarray(npv, dtype=float)
    raja = np.quantile(npv, cvar_taso)
    return {
        "odotusarvo": float(npv.mean()),
        "mediaani": float(np.median(npv)),
        "tappion_todennakoisyys": float((npv < 0).mean()),
        "p5": float(np.quantile(npv, 0.05)),
        "p95": float(np.quantile(npv, 0.95)),
        "cvar": float(npv[npv <= raja].mean()),   # huonoimman 5 % keskiarvo
        "evpi": float(np.maximum(npv, 0).mean() - max(npv.mean(), 0)),
    }

# Herkkyysanalyysin vaihteluvälit
HERKKYYSVALIT = {
    "Investointikustannus (150–350 €/kWh)": ("investointi_eur_per_kwh", 150, 350),
    "Diskonttokorko (4–12 %)": ("diskonttokorko", 0.04, 0.12),
    "Käyttökustannus (5–15 €/kW/v)": ("kayttokustannus_eur_per_kw_vuosi", 5, 15),
    "Heikkeneminen (1–3 %/v)": ("heikkeneminen", 0.01, 0.03),
}


def herkkyys(tulot, p: Parametrit) -> pd.DataFrame:
    """Odotettu NPV, kun yhtä parametria vaihdetaan kerrallaan ja muut pidetään ennallaan."""
    rivit = []
    for nimi, (kentta, pieni, suuri) in HERKKYYSVALIT.items():
        npv_pieni = laske_npv(tulot, replace(p, **{kentta: pieni})).mean()
        npv_suuri = laske_npv(tulot, replace(p, **{kentta: suuri})).mean()
        rivit.append(
            {
                "Parametri": nimi,
                "alin": min(npv_pieni, npv_suuri) / 1e6,
                "ylin": max(npv_pieni, npv_suuri) / 1e6,
            }
        )
    df = pd.DataFrame(rivit)
    df["vaikutus"] = df["ylin"] - df["alin"]
    return df.sort_values("vaikutus", ascending=False).reset_index(drop=True)
