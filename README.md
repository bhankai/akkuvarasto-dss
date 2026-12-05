# Akkuvaraston investoinnin päätöksentukityökalu (DSS)

Simulointipohjainen päätöksentukityökalu 10 MW / 20 MWh akkuvaraston
investoinnin arviointiin Suomen sähkömarkkinoilla. Tehty LUT-yliopiston
kurssin Päätöksenteko ja päätösanalyysi seminaarityönä 2026.

Tekijät: Aleksi Leskijärvi, Théo Olivès, Kailash Bhandari

## Asennus

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Datan hakuun tarvitaan ENTSO-E:n ja Fingridin API-avaimet.
API avaimet on tallennettu juurikansion .env-tiedostoon sisään, eikä niitä ole julkaistu GitHubiin.

## Käyttö

Laskenta ajetaan src-kansiossa tässä järjestyksessä (TARKISTA):

    python fetch_data.py
    python run_historical.py
    python simulointi.py

Käyttöliittymä käynnistetään juurikansiossa:

    streamlit run app.py

## Tiedostot

| Tiedosto | Tehtävä |
|---|---|
| src/fetch_data.py | Hakee hinnat ENTSO-E:ltä ja Fingridiltä |
| src/aineisto_tarkistus.py | Tarkistaa aineiston puuttuvat arvot |
| src/explore_reserves.py | Laskee aineiston tunnusluvut |
| src/battery_model.py | Operatiivinen optimointimalli (PuLP) |
| src/run_historical.py | Ajaa mallin jokaiselle historialliselle päivälle |
| src/tarkistus.py | Mallin tarkistus 129 päivällä |
| src/vertailu.py | Optimoinnin vertailu yksinkertaiseen sääntöön |
| src/ennustekoe.py | Ennustekoe edellisen päivän hinnoilla |
| src/simulointi.py | Bootstrap-simulointi ja skenaariot |
| src/validointi.py | Takautuva validointi vuodelle 2026 |
| src/herkkyys.py | Herkkyysanalyysi |
| talous.py | NPV, tappion todennäköisyys, CVaR ja EVPI |
| app.py | Streamlit-käyttöliittymä |
| data/parametrit.csv | Talousmallin perusarvot |

Aineisto: ENTSO-E Transparency Platform ja Fingridin avoin data, 1/2023–9/2026.
