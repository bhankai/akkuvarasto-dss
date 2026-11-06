"""Akkuvaraston päätöstyökalu (Streamlit).

Aja: streamlit run app.py
"""
from pathlib import Path

import numpy as np
import altair as alt
import pandas as pd
import streamlit as st

import talous

POLKU = Path(__file__).parent / "data" / "tulokset" / "vuositulot.csv"


def meur(x: float) -> str:
    """Muotoilee euromäärän miljooniksi euroiksi suomalaisittain."""
    return f"{x / 1e6:.2f}".replace(".", ",") + " M€"


@st.cache_data
def lue(polku: Path) -> pd.DataFrame:
    return pd.read_csv(polku)


st.set_page_config(page_title="Akkuvaraston päätöstyökalu", layout="wide")
st.title("Akkuvaraston päätöstyökalu")
st.caption("10 MW / 20 MWh akku · Suomen sähkömarkkinat · simulointipohjainen päätöksentuki")

if not POLKU.exists():
    st.error(f"Tulostiedostoa ei löytynyt: {POLKU}")
    st.stop()

data = lue(POLKU)

# --- Sivupalkki: oletukset ---
st.sidebar.header("Oletukset")
skenaario = st.sidebar.selectbox("Skenaario", sorted(data[talous.SARAKE_SKENAARIO].unique()))
strategiat = sorted(data[talous.SARAKE_STRATEGIA].unique())
strategia = st.sidebar.selectbox(
    "Strategia",
    strategiat,
    index=strategiat.index("molemmat") if "molemmat" in strategiat else 0,
)
invest = st.sidebar.slider("Investointikustannus (€/kWh)", 100, 500, 250, 10)
lisa = st.sidebar.slider("Rakennus ja verkkoliityntä (k€)", 0, 3000, 0, 50)
opex = st.sidebar.slider("Käyttökustannus (€/kW vuodessa)", 0, 40, 10)
korko = st.sidebar.slider("Diskonttokorko, reaalinen (%)", 1.0, 15.0, 7.0, 0.5)
heikk = st.sidebar.slider("Kapasiteetin heikkeneminen (% vuodessa)", 0.0, 6.0, 2.0, 0.5)
raja = st.sidebar.slider("Suurin hyväksyttävä tappion todennäköisyys (%)", 0, 50, 20, 5)

p = talous.Parametrit(
    investointi_eur_per_kwh=invest,
    lisakustannus_eur=lisa * 1000,
    kayttokustannus_eur_per_kw_vuosi=opex,
    diskonttokorko=korko / 100,
    heikkeneminen=heikk / 100,
)

# --- Laskenta ---
tulot = talous.lataa_tulot(POLKU, skenaario, strategia)
npv = talous.laske_npv(tulot.to_numpy(), p)
y = talous.yhteenveto(npv)
perinteinen = talous.deterministinen_npv(tulot.to_numpy(), p)

# --- Tulokset ---
a, b, c, d, e = st.columns(5)
a.metric("Perinteinen NPV (yksi oletus)", meur(perinteinen))
b.metric("Simuloitu NPV, odotusarvo", meur(y["odotusarvo"]))
c.metric("Tappion todennäköisyys", f"{y['tappion_todennakoisyys'] * 100:.0f} %")
d.metric("Huonoin 5 % keskimäärin (CVaR)", meur(y["cvar"]))
e.metric("Tiedon arvo (EVPI)", meur(y["evpi"]), help="Paljonko enemmän investoinnista saisi keskimäärin, jos tietäisit etukäteen, mikä tulevaisuus toteutuu, ja investoisit vain hyvissä tapauksissa.",)

st.subheader("Suositus")
tn = y["tappion_todennakoisyys"] * 100
if y["odotusarvo"] > 0 and tn <= raja:
    st.success(
        f"Investointi näyttää kannattavalta: odotettu NPV on positiivinen ja tappion "
        f"todennäköisyys ({tn:.0f} %) on enintään sallittu {raja} %."
    )
elif y["odotusarvo"] > 0:
    st.warning(
        f"Odotettu NPV on positiivinen, mutta tappion todennäköisyys ({tn:.0f} %) "
        f"ylittää sallitun {raja} %. Riski on suurempi kuin päättäjä hyväksyy."
    )
else:
    st.error("Odotettu NPV on negatiivinen: investointi ei näytä kannattavalta näillä oletuksilla.")

st.subheader("NPV:n jakauma")
laskuri, rajat = np.histogram(npv / 1e6, bins=40)
hist = pd.DataFrame({"ajoja": laskuri}, index=np.round(rajat[:-1], 2))
hist.index.name = "NPV (M€)"
st.bar_chart(hist)
st.caption(
    f"{len(npv):,} simulointikierrosta".replace(",", " ")
    + f" · 5 %: {meur(y['p5'])} · mediaani: {meur(y['mediaani'])} · 95 %: {meur(y['p95'])}"
)

st.subheader("Strategioiden vertailu (valitussa skenaariossa)")
rivit = []
for s in sorted(data[talous.SARAKE_STRATEGIA].unique()):
    t = talous.lataa_tulot(POLKU, skenaario, s)
    yy = talous.yhteenveto(talous.laske_npv(t.to_numpy(), p))
    rivit.append(
        {
            "Strategia": s,
            "Odotettu NPV (M€)": round(yy["odotusarvo"] / 1e6, 2),
            "Tappion todennäköisyys (%)": round(yy["tappion_todennakoisyys"] * 100),
            "CVaR 5 % (M€)": round(yy["cvar"] / 1e6, 2),
        }
    )
st.dataframe(pd.DataFrame(rivit), hide_index=True)

st.subheader("Herkkyys: mitkä oletukset vaikuttavat NPV:hen eniten")
h = talous.herkkyys(tulot.to_numpy(), p)
perus_npv = y["odotusarvo"] / 1e6
palkit = (
    alt.Chart(h)
    .mark_bar()
    .encode(
        y=alt.Y("Parametri:N", sort=list(h["Parametri"]), title=None, axis=alt.Axis(labelLimit=400)),
        x=alt.X("alin:Q", title="Odotettu NPV (M€)"),
        x2="ylin:Q",
        tooltip=["Parametri", alt.Tooltip("alin:Q", format=".2f"), alt.Tooltip("ylin:Q", format=".2f")],
    )
)
viiva = alt.Chart(pd.DataFrame({"x": [perus_npv]})).mark_rule(color="red").encode(x="x:Q")
st.altair_chart(palkit + viiva, use_container_width=True)
st.caption(
    "Palkki näyttää odotetun NPV:n vaihteluvälin, kun yhtä oletusta muutetaan ja muut pidetään sivupalkin arvoissa. "
    "Punainen viiva on nykyinen odotettu NPV."
)

with st.expander("Oletukset ja rajaukset"):
    st.markdown(
        "- Perinteinen NPV olettaa, että ensimmäisen vuoden keskimääräinen tulotaso pysyy samana koko käyttöiän.\n"
        "- Tulot perustuvat Fingridin ja ENTSO-E:n markkinadataan 1/2023–9/2026 ja 10 000 simulointikierrokseen.\n"
        "- Tulot ovat ennen kapasiteetin heikkenemistä. Talousmalli vähentää heikkenemisen (perusarvo 2 %/v), ja optimoinnin kulumiskustannus on jo vähennetty tuloista.\n"
        "- Investointikustannus (perusarvo 250 €/kWh) on kaiken sisältävä hinta, joten rakennus ja verkkoliityntä -liuku on oletuksena nolla.\n"
        "- Tulot ovat vakiohinnoin, ja diskonttokorko on reaalinen (perusarvo 7 %). Tulojen epävarmuus mallinnetaan simuloinnilla, joten korkoon ei lisätä erillistä riskipreemiota.\n"
        "- Verot ja tuet on jätetty pois.\n"
        "- Parametrien lähteet ja vaihteluvälit: data/parametrit.csv."
    )
